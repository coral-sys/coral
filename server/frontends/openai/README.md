# coral-frontend-openai

## Role
Coral's OpenAI-compatible HTTP frontend: it serves `/v1/completions` and `/v1/chat/completions` the way vLLM does
and reaches the engine only through `coral_frontend_traits::{EngineClient, OutputStream}`. Text is outside the claim, which
is about token ids, so the crate is plain Rust (`#![forbid(unsafe_code)]`), tested and not verified.

- `parse`: the request bodies. A JSON reader that records the keys it skips, the keys both bodies share, stop
  strings, and the completion and chat bodies. A key that the server does not read is refused by name, unless it cannot
  change the reply (a bookkeeping key such as `metadata`) or its value asks for nothing. The names that a chat template
  reads go to it as in vLLM, or are refused by name.
- `text`: the tokenizer (Hugging Face's `tokenizers`, keeping each token's raw bytes; the ByteLevel, Metaspace and
  SentencePiece-style decoders, with or without a leading Strip) and the chat template (rendered as transformers'
  `apply_chat_template(..., tokenize=False)` renders it). `text::KeptChats` keeps the last conversations with their
  tokens, each only for the client that sent it, so a next turn encodes only what is new. Clients behind a proxy that
  does not tell them apart are one client to this server.
- `admit`: a parsed request and the served model (`admit::ServedModel`: name, decode rule (found by id), vocabulary (the
  rule's words) and places from the engine, with `config.json` checked against them at start; end tokens and sampling
  defaults from the checkpoint's files) give the engine's request, or a refusal. Its input is `prompt`; its parameters, the
  length of the answer and what ends it are made by the served rule's own function (`admit::DecodeRule::settings`),
  which the application names: `token_settings` of `server/startup` for the token rules.
- `picture`: a request's PNG or JPEG as the 8-bit pixels that the model reads (as transformers 5.12.1 gives them), with
  a bound on the memory before it is taken. It is off unless `OpenAi::pictures` is set. The size and the tokens around a
  picture are the model's (`PictureForm`). An orientation in XMP text is read by Pillow's own pattern (13.0.0,
  `Image.py:1665`).
- `stop_text`: the stop-string matcher and the per-token render that holds back text that could still begin one. It holds
  the end of a response's text only, so a stream's memory does not grow with the response.
- `render`: response bodies only (the transport writes heads): completion and chat replies, whole and streamed, OpenAI
  error bodies, health, model list and metrics; token bytes released as whole characters (`render::utf8`); and how a
  reply ends (`render::finish`): a `Done` end the stream does not explain is an error, not a finish.
- `transport`: the HTTP server (hyper over tokio, the only module that names them), with one task per connection.
  - It routes by method and path, and bounds the body (at most 64 MiB, else 413), the time for a head, a body and a
    write, and the bytes that wait unsent. The time for a head also closes an idle connection.
  - It bounds open connections (capped to the process's open-file limit), in-flight requests, and memory for request
    bodies, prompts, and images. Requests that find no room get `503` at once; **none queue here** (each is read,
    validated, and handed to the engine's single queue). Streaming responses send headers with the first token, so a
    request refused by the engine before then still gets a clean `503`. `GET /health`, `/metrics` and `/v1/models` need
    no place. Some connections are left for them: when few are free, one that has had no request for a
    while is closed.
  - A closed connection drops its request's stream, which the engine then frees. A request that is refused before its
    body has ended (413, or too slow) is answered with `Connection: close`.
  - On SIGTERM or SIGINT it shuts the engine down, answers new requests and `GET /health` with 503 while it drains, waits
    (up to a limit) until the replies in flight are sent, and returns which signal stopped it. A second signal meanwhile
    changes nothing. `listen` takes both signals over: before it returns a signal ends the process, after it one is kept
    until `serve` runs.

## Trust
Nothing here is verified. Two trust assumptions hold it (`trust/assumptions/`): `frontend-io` (HTTP and JSON in, the event
stream out, admission, text) and `http-library` (hyper and tokio: each connection gets its own request's bytes and
only its own reply). What reaches the engine is checked again when the engine admits it, in verified code.

Tested: the parse rules, admission, the reply bodies, the finish table, the reply loop, and the transport over a real
socket with a mock engine. Each request has one reply by its type: hyper's response is made in `transport/pair.rs`
alone, by a right that comes with the request and is used up. That the reply holds the stream that the request's own
`submit` returned is tested (`transport/many_clients_tests.rs`), not proved. Nor is it proved that the text sent is the
text cut at the first stop string: it is held to vLLM's answers by the stop goldens, and to a plain reference by a
property test.

## Entry points
- `OpenAi { text, rule, limits, owner, pictures }` implements `Frontend`: `serve` loads `admit::ServedModel` from the engine's
  `model_info`, the served rule (`admit::DecodeRule`: its id, its vocabulary reader and what it makes of a request's settings, which the composition root takes
  from the rule's crate, e.g. `coral_decode_rules::token::sample_one::vocab_of_words`) and the text files, then
  `transport::serve` until a signal. A server's binary calls its two halves: `listen`, whose error says why the server
  cannot start (the address is taken, too few open files), then `serve_on`.
- `parse::completion::completion(body, vocab)`, `parse::chat::chat(body, vocab)`; then `admit::completion(served,
  parsed)`, `admit::chat(served, parsed, whose)`.
- Tests: `cargo test -p coral-frontend-openai`; `tests/stop_text.rs`: the stop matcher against vLLM's `check_stop_strings`. Against the files of the models' authors (token ids,
  text, chat prompts, pictures): `cargo test -p coral-openai-goldens`, a package of its own with `tests/fixtures/` and the scripts that write the goldens.

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
