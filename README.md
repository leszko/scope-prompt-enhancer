# scope-prompt-enhancer

A Daydream Scope plugin that adds a **Prompt Enhancer** node. It takes a short
text prompt and rewrites it into a richer, more visually descriptive prompt
that works better with video-generation pipelines such as LongLive.

The node uses a small local LLM (`Qwen2.5-0.5B-Instruct` by default) so it is
fast and only consumes a few hundred MB of VRAM.

## Usage

Install in editable mode during development:

```
uv pip install --editable /path/to/scope-prompt-enhancer
```

Then wire the node into a graph:

```
Prompt Enhancer (base_prompt="a panda")  ─►  LongLive (prompts port)  ─►  Sink
```

The enhanced prompt is pushed to the downstream pipeline's `prompts` input
port once it has been generated; the pipeline receives it as a runtime
parameter.

## Parameters

- `base_prompt` (string): the seed prompt to enhance.
- `model_id` (select): HuggingFace repo id of the LLM to use.
- `max_new_tokens` (number): maximum number of tokens in the enhanced prompt.

## Ports

- Input: `text` (string, optional — overrides `base_prompt` when connected).
- Output: `text` (string) — the enhanced prompt.
