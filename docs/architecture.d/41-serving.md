## 3. Layers and owners: serving

**A serving root picks; coral-runtime-serving does the work.** `runtime/serving` (coral-runtime-serving) holds the verified startup and the session
once, generic over the device, the operators, laws, number formats, decode rule and kinds of state, the checkpoint format and the host kernel. It names none of them. A serving
root is a checked crate that names each of them, and the pins of the files, in its one `impl RootPicks`; coral-runtime-serving makes the plugin library of them (`LibraryOf`). The closed types that plain Rust
gets are written and proved once, over those picks, in `runtime/root-session` (coral-runtime-root-session), and each root names them filled in with
its own. Plain Rust that depends on a root alone cannot name the picks' trait or make a value of a root's picks, so it opens nothing but what the root's `open` does; the crate layers hold our own
plain crates to that. A crate from outside that depends on `coral-runtime-serving` too can write picks of its own in plain safe Rust, and open a session with them. An unchecked prefix cache or device among them can
give wrong tokens that no check refuses ([what plain code can do to a session](../guarantee/05b-where-the-claim-begins-and-ends.md)). A root
has no logic. Every crate in `engines/shared` or `engines/<model>/<card>-session` and the shared session are checked by `tools/api_safety.py`: no call has a precondition, and no type
of another crate but plain data, the seam's and the shared session's is shown. Core and every
serving block keep the rules of section 4.1 unchanged. Who ships a model kind, a device or a policy from outside writes a
plugin crate against the serving blocks' contracts (for a device, `ServedTarget` of `runtime/plugin`) and a root that picks
it; neither edits a crate of Coral's. A root for a card that Coral serves on needs a checkout of the repository, since the kernels and the backend of such a card are on no registry
([section 1.1](21-platform-and-ecosystem.md)).

**A server asks an engine through one seam.** `runtime/executor` (coral-runtime-executor) holds the traits between the two, over the wire's
plain data, and the standard engine. No function of it has a precondition, so the plain server uses it without a root:

| Trait or type | What it is |
|---|---|
| `Engine` | what the server's loop asks of an engine: `client` for the clients' end, `model_info` for what it serves, `poll` for one scheduler iteration, `close` at the end |
| `Executor` | what executes the requests: the calls that an engine and its controller make on a session. `coral-runtime-serving` and each serving root implement it, with what their session proves |
| `BatchExecutor` | what the scheduler asks beside it: a plan invocation for the request slots of running requests, their pages, the prefix cache |
| `Controller` | drives one iteration after another, in plain Rust. It promises nothing, so no proof rests on it. The server's is the serving loop, which asks its scheduler (`BatchScheduler`, `server/worker`) for the requests of each batch |
| `Runtime`, by `runtime(executor, controller)` | the standard engine. It is the one owner of both, and an `Engine` to whoever runs it. It does not promise that it still holds the executor it was made of: a controller may change it |

**The scheduling policies never see a token.** `server/scheduling-policy` decides from sizes, counts and times: how many draft tokens a step submits is its rule (`DraftRule`), and how often they were accepted on recorded sessions is each target's own
data (`Measured::draft_prior`). The look-up that finds draft tokens in a request's text (`text_drafts.rs`) reads that text, so it stands in `server/worker`, beside the scheduler that holds the request:
plain Rust above the serving boundary, of which the claim needs nothing, since the engine checks each draft token against the model's own output before a client gets it.
It indexes a request's prompt behind the launches while the prompt is read, 65,536 tokens of all requests at a time, and searches what is indexed so far.
Where a target has a drafter and its data say how often the drafter's tokens are accepted (`AcceptancePrior::drafter`), the text goes on behind these, and the same rule deals both out.

**The server serves whatever implements `Engine`.** `ServedEngine::start` (`server/worker`) runs it on a thread and asks nothing else of it.
It knows no frontend either: it is an `EngineClient`, and `ServedEngine::serve` takes whatever implements `Frontend` (both of `server/frontends/traits`). Coral's frontend over HTTP is put before it by
`openai_frontend` of `server/startup`, which alone uses both. So a server of one's own around this loop links no HTTP server (`tests/external/batch-executor`, whose test reads cargo's resolved graph).
The standard engine goes the same way: `standard_engine` makes it of a session, which is an `Executor`, and a scheduler (`Scheduler`). Whoever makes an engine gets the server's `SessionHandle`, by which the engine
wakes its clients. A test serves an engine of another design over HTTP (`tests/fake-driver/tests/foreign_engine`), and `tests/external/engine` builds one from outside, and
a second one by `runtime` from an executor and a controller of its own. `tests/external/batch-executor` has an executor of its own under Coral's scheduler.
