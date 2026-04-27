# Prompt Enhancer

A [Daydream Scope](https://daydream.live) plugin that adds a **Prompt Enhancer** node. It rewrites a short, plain prompt (e.g. *"a panda eating bamboo"*) into a rich, cinematic video-generation prompt — describing subject, setting, lighting, camera framing, mood and motion — that produces noticeably better output from video pipelines like LongLive.

The node runs a small local LLM ([Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) by default, ~500M params, ~1GB on disk) so enhancement is fast (well under a second on a modern GPU) and uses only a few hundred MB of VRAM next to your video pipeline.

## Features

- **Plug-and-play prompt rewriting** — drop the node in front of any pipeline that accepts a `prompts` string input.
- **Tiny local LLM** — Qwen2.5-0.5B by default, with SmolLM2-360M and SmolLM2-135M as lighter alternatives.
- **Cached results** — the same input prompt is enhanced once and re-emitted from cache, so downstream pipelines don't re-roll on every tick.
- **Live editing** — change the prompt in the UI and the new enhancement is pushed downstream automatically.

## Installation

Install directly from GitHub in the Scope UI, or via the CLI:

```bash
uv run daydream-scope install https://github.com/leszko/scope-prompt-enhancer
```

The default model is downloaded automatically through Scope's Download Dialog on first use.

## Usage

1. Install the plugin and restart Scope.
2. Add a **Prompt Enhancer** node to your graph (under the **text** category).
3. Wire its `out` port into the `prompts` input of a downstream pipeline (e.g. LongLive).
4. Type a short prompt into the node's `Prompt` field — the enhanced version is sent downstream.

A ready-to-load example graph is in [`examples/prompt-enhancer-longlive.scope-workflow.json`](examples/prompt-enhancer-longlive.scope-workflow.json).

```
Prompt Enhancer (base_prompt="a panda")  ─►  LongLive (prompts)  ─►  Sink
```

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| Prompt | string | `a panda eating bamboo in a forest` | The seed prompt to enhance. |
| Model | select | `Qwen/Qwen2.5-0.5B-Instruct` | Local LLM used for rewriting. |
| Tokens | number (16–512) | 120 | Maximum length of the enhanced prompt. |

## Ports

| Port | Direction | Type | Description |
|------|-----------|------|-------------|
| `in` | input (optional) | string | Overrides the `Prompt` parameter when connected upstream. |
| `out` | output | string | The enhanced prompt. |

## Development

Clone and install locally for development:

```bash
git clone https://github.com/leszko/scope-prompt-enhancer
uv run daydream-scope install -e ./scope-prompt-enhancer
```

After editing the code, use the **Reload** button in the Scope Plugins settings tab.

## License

Apache-2.0 — see [LICENSE](LICENSE).
