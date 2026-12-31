# external-batch-executor

## Role

An executor of a third party under Coral's serving loop and Coral's batch scheduler, with no HTTP server.

`Echo` (`src/echo.rs`) implements `Executor` and `BatchExecutor`. It has no session, plan or device of Coral's: the answer to a prompt is the prompt again, from its first token on, for as many tokens as were asked for.
`serve` (`src/lib.rs`) puts it under `BatchScheduler` and `ServedEngine`, and gives the clients' end, an `EngineClient`, which a frontend of any kind can take.

- `tests/answers.rs`: three requests run in one batch, and each client gets its own answer; a request that the executor cannot take is refused.
- `tests/links.rs`: what a build of this crate links, by cargo's resolved graph, has no OpenAI frontend and none of the HTTP libraries behind it. It names the crate that is back and the way to it.
  Coral's frontend over HTTP is `coral_server_startup::openai_frontend`, for who wants it.

`tests/external/composed-engine` is the other way round: a scheduler of its own over Coral's session.

## Trust

None: test code outside the claim. Plain Rust, tested and not proved.

## Entry points

`serve` and `Echo` (`src/lib.rs`).
