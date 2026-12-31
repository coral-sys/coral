//! **Request parsing, in plain Rust**: an HTTP body to a typed OpenAI request or a refusal. Routing
//! and framing are the transport's (hyper's method, path and bounded body); this module reads only
//! the JSON body. It is outside the serving theorem, under the `frontend-io` trust assumption: the
//! theorem is stated over the token ids `EngineClient::submit` received, so a parsing bug changes
//! which request the claim is about, never what the engine computes for it.
//!
//! What it rests on, and how each is checked:
//! - **No shared state.** Every parse is a function of one body and the vocabulary size: this
//!   module holds no static, cell, lock or thread-local, so one request's bytes never reach
//!   another's parse. The lint rule `no-global-state` refuses `static mut`, `thread_local!`,
//!   `OnceLock` and `LazyLock`.
//! - **No panic, bounded work.** Malformed input is a refusal, never a panic: reads go through
//!   `get`, numbers through checked arithmetic. A body is read once, front to back; a skipped value
//!   is checked and dropped without being stored, nested at most [`json::MAX_SKIP_DEPTH`] deep. The
//!   transport's request cap bounds the bytes.
//! - **The grammar.** Each module's doc states the keys it accepts and their ranges; its unit tests
//!   hold it to that.
//!
//! - [`json`]: the JSON reader. [`gen`]: the keys completions and chat share, and the value
//!   readers. [`stop`]: a request's stop strings. [`completion`] and [`chat`]: the two bodies.
pub mod chat;
pub mod completion;
pub mod gen;
pub mod json;
pub mod stop;
