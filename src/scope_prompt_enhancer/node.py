"""Prompt Enhancer node — rewrites a short prompt into a richer one.

Uses a very small local LLM so the enhancement is quick and cheap. The node
sits at the front of a graph, accepts a base prompt (either as a widget param
or as an upstream ``in`` edge) and emits the enhanced prompt on its ``out``
output port. Downstream pipelines that declare a ``prompts`` string input
(e.g. LongLive) consume it as a runtime kwarg.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, ClassVar

from scope.core.config import get_model_file_path
from scope.core.nodes.base import BaseNode, NodeDefinition, NodeParam, NodePort
from scope.core.pipelines.artifacts import Artifact, HuggingfaceRepoArtifact

logger = logging.getLogger(__name__)
# Scope configures the root logger at WARNING; surface enhancement events at
# the info level so users can see when the LLM loads and when prompts are
# rewritten without tweaking the server's log config.
logger.setLevel(logging.INFO)

# Small, fast, instruction-tuned models that run comfortably next to a
# 20GB video diffusion pipeline. Qwen2.5-0.5B-Instruct is the default:
# ~500M params, loads in a few seconds, a single enhancement completes in
# well under a second on a modern GPU.
MODEL_OPTIONS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
]
DEFAULT_MODEL = MODEL_OPTIONS[0]

SYSTEM_PROMPT = (
    "You rewrite short prompts into rich, cinematic video-generation prompts. "
    "Describe subject, setting, lighting, camera framing, mood and motion in "
    "a single vivid paragraph. Output ONLY the enhanced prompt — no preamble, "
    "no quotes, no markdown, no trailing explanation."
)


class PromptEnhancerNode(BaseNode):
    """Rewrites a short prompt into a richer prompt via a small local LLM."""

    node_type_id: ClassVar[str] = "prompt-enhancer"

    def __init__(self, node_id: str = "", config: dict[str, Any] | None = None):
        super().__init__(node_id, config)
        self._model = None
        self._tokenizer = None
        self._model_id: str | None = None
        self._device: str | None = None
        self._load_lock = threading.Lock()
        # Cache of base_prompt -> enhanced prompt so we don't re-run the LLM
        # every tick while the node is ``continuous=True``.
        self._cache: dict[tuple[str, str, int], str] = {}
        # Track the last input we emitted on so we can stay quiet on repeat
        # ticks but still re-emit when the cycle returns to a known prompt.
        self._last_emitted_key: tuple[str, str, int] | None = None

    @classmethod
    def get_definition(cls) -> NodeDefinition:
        return NodeDefinition(
            node_type_id=cls.node_type_id,
            display_name="Prompt Enhancer",
            category="text",
            description=(
                "Rewrites a short prompt into a richer, more detailed video "
                "prompt using a small local LLM."
            ),
            continuous=True,
            inputs=[
                NodePort(
                    name="base_prompt",
                    port_type="string",
                    required=False,
                    description="Base prompt (optional override for param)",
                ),
            ],
            outputs=[
                NodePort(
                    name="out",
                    port_type="string",
                    description="Enhanced prompt",
                ),
            ],
            params=[
                NodeParam(
                    name="base_prompt",
                    param_type="string",
                    default="a panda eating bamboo in a forest",
                    description="Prompt",
                ),
                NodeParam(
                    name="model_id",
                    param_type="select",
                    default=DEFAULT_MODEL,
                    description="Model",
                    ui={"options": MODEL_OPTIONS},
                ),
                NodeParam(
                    name="max_new_tokens",
                    param_type="number",
                    default=120,
                    description="Tokens",
                    ui={"min": 16, "max": 512, "step": 1},
                ),
            ],
        )

    @classmethod
    def get_artifacts(cls) -> list[Artifact]:
        """Artifacts surfaced by the Download Dialog.

        Only the default model is declared — it's the one the node uses out
        of the box and keeps the download small (~1GB). Users who switch to
        a non-default model via the ``model_id`` param fall back to
        HuggingFace's download-on-first-use path through
        ``from_pretrained(repo_id)`` (see ``_ensure_model``).
        """
        return [
            HuggingfaceRepoArtifact(
                repo_id=DEFAULT_MODEL,
                files=[
                    "config.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                    "generation_config.json",
                ],
            ),
        ]

    def _ensure_model(self, model_id: str) -> None:
        """Load the LLM on first use (thread-safe, lazy).

        Prefers the local copy fetched by Scope's Download Dialog when
        present (``<models_dir>/<repo_last_segment>/``) and falls back to
        the repo id, which triggers HuggingFace's own cache-and-download.
        """
        if self._model is not None and self._model_id == model_id:
            return
        with self._load_lock:
            if self._model is not None and self._model_id == model_id:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            local_dir = get_model_file_path(model_id.split("/")[-1])
            source = str(local_dir) if local_dir.is_dir() else model_id
            logger.info("PromptEnhancer: loading %s on %s (%s)", source, device, dtype)
            tokenizer = AutoTokenizer.from_pretrained(source)
            # Avoid passing dtype/torch_dtype to from_pretrained: it
            # toggles torch.set_default_dtype globally during loading and
            # races with concurrent loads (two PromptEnhancer instances,
            # or another model loading at the same time), which can leak
            # fp16 as the process-wide default and break unrelated
            # plugins like kokoro-tts.
            model = AutoModelForCausalLM.from_pretrained(source)
            model = model.to(device=device, dtype=dtype)
            model.eval()
            self._tokenizer = tokenizer
            self._model = model
            self._model_id = model_id
            self._device = device
            logger.info("PromptEnhancer: model ready")

    def _enhance(self, base_prompt: str, model_id: str, max_new_tokens: int) -> str:
        import torch

        self._ensure_model(model_id)
        assert self._tokenizer is not None and self._model is not None

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": base_prompt.strip()},
        ]
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = outputs[0, inputs["input_ids"].shape[1] :]
        enhanced = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        # Strip common wrapping artifacts the model sometimes adds.
        enhanced = enhanced.strip("\"'` \n")
        if not enhanced:
            enhanced = base_prompt
        return enhanced

    def execute(self, inputs: dict[str, Any], **kwargs) -> dict[str, Any]:
        base_prompt = inputs.get("base_prompt") or kwargs.get("base_prompt") or ""
        if not isinstance(base_prompt, str):
            base_prompt = str(base_prompt)
        base_prompt = base_prompt.strip()
        if not base_prompt:
            return {}

        model_id = kwargs.get("model_id") or DEFAULT_MODEL
        try:
            max_new_tokens = int(kwargs.get("max_new_tokens", 120))
        except (TypeError, ValueError):
            max_new_tokens = 120

        cache_key = (base_prompt, model_id, max_new_tokens)

        # Same input as last emission — stay silent so we don't spam
        # downstream every tick while the prompt is held steady.
        if cache_key == self._last_emitted_key:
            return {}

        cached = self._cache.get(cache_key)
        if cached is not None:
            # Cycled back to a previously-enhanced prompt; re-emit the
            # cached value so downstream switches off the previous prompt.
            self._last_emitted_key = cache_key
            return {"out": cached}

        logger.info(
            "PromptEnhancer: enhancing prompt (model=%s, tokens=%d): %r",
            model_id,
            max_new_tokens,
            base_prompt,
        )
        enhanced = self._enhance(base_prompt, model_id, max_new_tokens)
        self._cache[cache_key] = enhanced
        self._last_emitted_key = cache_key
        logger.info("PromptEnhancer: enhanced -> %r", enhanced)
        return {"out": enhanced}

    def shutdown(self) -> None:
        self._model = None
        self._tokenizer = None
        self._cache.clear()
