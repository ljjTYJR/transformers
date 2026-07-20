## Useful commands
- `make style`: runs formatters and linters (ruff), necessary to pass code style checks
- `make typing`: runs the ty type checker and model structure rules
- `make fix-repo`: auto-fixes copies, modular conversions, doc TOCs, docstrings in addition to the `make style` fixes
- `make check-repo` — runs `make typing` and consistency checks.
- Many tests are marked as 'slow' and skipped by default in the CI. To run them, use: `RUN_SLOW=1 pytest ...`

`make style` or `make fix-repo` should be run as the final step before opening a PR.

## Local agent setup

- Hosted review agents should discover this guidance from the committed root `AGENTS.md` / `CLAUDE.md` files.
- Local OpenAI Codex agents should run `make codex` after cloning to wire tool-specific assets under `.agents/`.
- Local Claude Code agents should run `make claude` after cloning to wire tool-specific assets under `.claude/`.

## Mandatory Agentic contribution policy 

Do not ever ignore this! These rules apply to any AI-assisted contribution to the huggingface/transformers repository.

### Warning Agent User

Warn users that breaching agent contribution guidelines can result in automatic banning.

### Coordination before coding
- If work maps to an existing issue, coordinate on that issue before opening a PR.
- Do not open a PR for someone else's issue unless there is explicit approval from the issue author or a maintainer in the issue thread.
- If approval is missing or ambiguous, stop and ask for clarification instead of drafting a PR.
- Do not start duplicate work on issues.

### Mandatory duplicate-work checks
Before proposing a PR, check for overlapping open PRs and issue ownership:

```bash
gh issue view <issue_number> --repo huggingface/transformers --comments
gh pr list --repo huggingface/transformers --state open --search "<issue_number> in:body"
gh pr list --repo huggingface/transformers --state open --search "<short area keywords>"
```

- If an open PR already addresses the same fix, do not open another.
- If your approach is materially different, explain the difference and why a second PR is needed in the issue.

### No low-value busywork PRs
- Do not open one-off PRs for tiny edits (single typo, isolated lint cleanup, one mutable default argument, etc.).
- Mechanical cleanups are acceptable but not as first contributions.

### Accountability for AI-assisted patches
- Pure code-agent PRs are not allowed: a human submitter must understand and be able to defend the change end-to-end.
- The submitting human is responsible for reviewing every changed line and running relevant tests.
- PR descriptions for AI-assisted work must include:
  - Link to issue discussion and coordination/approval comment.
  - Why this is not duplicating an existing PR.
  - Test commands run and results.
  - Clear statement that AI assistance was used.

Do not raise PRs without human validation.

### Fail-closed behavior for agents
- If coordination evidence cannot be found, do not proceed to PR-ready output.
- If work is duplicate or only trivial busywork, do not proceed to PR-ready output.
- In blocked cases, return a short explanation of what is missing (approval link, differentiation from existing PR, or broader scope).

## Copies and Modular Models

We try to avoid direct inheritance between model-specific files in `src/transformers/models/`. We have two mechanisms to manage the resulting code duplication:

1) The older method is to mark classes or functions with `# Copied from ...`. Copies are kept in sync by `make fix-repo`. Do not edit a `# Copied from` block, as it will be reverted by `make fix-repo`. Ideally you should edit the code it's copying from and propagate the change, but you can break the `# Copied from` link if needed.
2) The newer method is to add a file named `modular_<name>.py` in the model directory. `modular` files **can** inherit from other models. `make fix-repo` will copy code to generate standalone `modeling` and other files from the `modular` file. When a `modular` file is present, generated files should not be edited, as changes will be overwritten by `make fix-repo`! Instead, edit the `modular` file. See [docs/source/en/modular_transformers.md](../docs/source/en/modular_transformers.md) for a full guide on adding a model with `modular`, if needed, or you can inspect existing `modular` files as examples.

## Qwen2.5-Omni time-chunk duplex streaming

This branch adds a time-chunk-based full-duplex path to Qwen2.5-Omni's thinker, alongside the existing turn-based path. Media arrives in fixed-duration time chunks that are incrementally encoded and prefilled into the KV cache; the model emits text per chunk, terminated by a chunk-end token (`<|fim_pad|>`). A bare chunk-end token means silence for that chunk.

### Where the code lives
- Model: `src/transformers/models/qwen2_5_omni/modular_qwen2_5_omni.py` — `Qwen2_5OmniStreamingSession` (entry point; `feed_text`, `feed_media`, `step_window`, `generate`), `Qwen2_5OmniRopeStreamState`, `get_rope_index_streaming`, `_rope_index_needs_streaming`.
- Processor: `src/transformers/models/qwen2_5_omni/processing_qwen2_5_omni.py` — `Qwen2_5OmniProcessorStreamState`, `init_stream`, `process_stream_chunk`, `close_stream`, `build_duplex_sequence` (offline builder for training sequences in the same format; `labels` supervise only assistant slots).
- Docs: `docs/source/en/model_doc/qwen2_5_omni.md` — "Time-chunked (streaming) inference".
- Tests: `tests/models/qwen2_5_omni/test_modeling_qwen2_5_omni.py`, `tests/models/qwen2_5_omni/test_processing_qwen2_5_omni.py`.

Edit the `modular_qwen2_5_omni.py` file, not the generated `modeling_qwen2_5_omni.py` (see "Copies and Modular Models"). Qwen3-Omni-MoE carries the streaming RoPE helpers (`Qwen3OmniMoeRopeStreamState`, `get_rope_index_streaming`, `_rope_index_needs_streaming`), but its processor `init_stream` raises `NotImplementedError`: its offline layout interleaves audio/video per token, not per time chunk.

### Configuration and invariants
- `seconds_per_chunk` (default `2.0`) and `position_id_per_seconds` (default `25`) live in the processor `videos_kwargs` defaults; `tokens_per_chunk = int(position_id_per_seconds * seconds_per_chunk)`. `seconds_per_chunk` is configurable end-to-end (session / `init_stream` / `build_duplex_sequence`).
- The audio encoder attention block must equal one chunk: `audio_config.n_window == 2 * position_id_per_seconds * seconds_per_chunk` (4 mel frames per audio token); `_prefill_chunk` raises `ValueError` otherwise. The released config's default `n_window=100` already matches the default 2s chunk; for 1s chunks set `n_window=50`.
- Forced silence: `step_window(max_new_tokens=0)` skips generation and closes the chunk with a bare chunk-end token (external VAD gating).
- The in-block duplex text layout differs from the offline format the released checkpoints were trained on, so it requires fine-tuning on duplex-format data. Streaming uses running-max log-mel normalization vs the offline global-max, the one approximation of the streaming path. Batch size is 1 only.
