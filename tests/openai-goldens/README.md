# coral-openai-goldens

## Role

The OpenAI frontend (`coral-frontend-openai`) against files that the models' authors made: tokenizers, chat templates and pictures, with what vLLM and the authors' own code make of
them (`tests/fixtures/`). They take 5 MB, so they are not in the frontend's own archive.

## Trust

None: tests alone. A fixture whose SHA-256 is not the one that its goldens record is refused.

## Entry points

- `cargo test -p coral-openai-goldens`: `tests/text.rs` (token ids, decoded text, rendered prompts, the text kept at a stop token) and `tests/pictures.rs`.
- With `-- --ignored` the models whose files may not be committed: Gemma 3 (`CORAL_HF_GEMMA3_DIR`) and DeepSeek-V2-Lite (`CORAL_HF_DEEPSEEK_V2_LITE_DIR`).
- `load`, `stops`, `fixtures`: the files, each checked.
