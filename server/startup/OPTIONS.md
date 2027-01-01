# What every server of the shared boot takes and says

What holds for one model on one card, such as whether an option is on when it is not given, is on the application's own
page (`engines/<model>/<device>/README.md`).

Clients know the model by `--name`, or by the name of the checkpoint's directory. Requests share the pages of equal
prefixes. With `--prefix-cache off` the session's cache is not used, and each request runs its whole prompt.

One serving loop runs every target (`coral_server_worker::BatchScheduler`). It knows a running request by its request
slot, which holds the request's pages, its recurrent state in a model that keeps one, and its pages in a sliding-window
store. A sliding-window store is served only beside a store that keeps every page.

**What a target decides of each step** is its policy: who is read next, how many tokens a step takes, and whether answers go alone for a while. It is a type in the target's crate, `src/policy.rs`, with its numbers and what was measured of them (`coral_server_scheduling_policy::SchedulingPolicy`); a target that measured none reads by arrival, each step as full as it goes (`coral_server_scheduling_policy::ByArrival`). It is chosen as the target is built, so no option changes it, and the server says its rules at the start, a line each. In each of them one who has waited long goes before all: 300 s, where the target names no other time. **When more prompts wait than there are request slots, every target uses one rule** (`coral_server_scheduling_policy::slot_line`): the request with the most prompt tokens already in GPU cache or host memory gets the next slot.

`--keep-prompt-ends host`: a conversation that is offloaded to host memory (`--host-cache-pages`) can continue from the end of its last prompt too, and not from its own end alone. It matters in a model with a sliding-window store and for a client that sends an answer back changed, or not at all: there a request continues only where the last window of tokens is kept. The window's pages before the end of the last prompt are offloaded as soon as the first page of the answer is written, those before the conversation's end once it is idle, so each conversation takes up to two windows of host memory in that store, and the second number of `--host-cache-pages` has to be larger. Those before earlier prompts' ends are evicted first on the GPU, and in host memory with the least recently used at the latest; those before the last prompt's end are evicted last there while the answer is written, and from then on by age, which counts from the end of the answer and anew when the conversation leaves the GPU. With `gpu` pages before a prompt's end are kept on the GPU alone, for as long as there is room. So they are without the option, but for a target whose own setting is `host` (`mi210-gemma3`). Refused without `--host-cache-pages` or a prefix cache for that store.

`--draft-tokens <most>`: the most draft tokens a request in a step, whoever proposes them. Without it a target has the number that it was made and measured with: up to 8 for `h100-qwen36-fp8-mtp`, 3 that its drafter proposes and up to 5 of the request's own text behind them, up to 5 for the MI210's targets, which take them from each request's own text, and up to 7 for `h100-deepseek-v2`. Another number needs kernels and plans of its own where a drafter proposes the tokens, so that target takes `3`, the drafter's alone, or `8`, both, and refuses any other. Where they come from the text, any number up to what the plans take is right, as many of them as are worth the longer step; `0` submits none.

`--draft-tokens <most>,<least>`: of a server whose decode rule verifies draft tokens and that has no draft model (`coral serve mi210`, `coral serve mi210-gemma3`, `coral serve mi210-gemma3-pictures`, `coral serve h100-deepseek-v2`): each request submits `most` draft tokens a step, found in its own prompt and answer behind `least` equal tokens or more. Without the option as many as are worth the longer step, by the server's own times, where the target measured how often such draft tokens are accepted (`Measured::draft_prior`), and none where it did not. `0,1` submits none: the server then takes one token of a request a step, makes the next step ready while one runs, and has no places set aside for draft tokens, so its longest request is four tokens longer than with five. Every server takes `0,1`. A draft token becomes a token of the answer only where the model itself gives it.

`--draft-tokens-from server` or `own`: whose texts are searched for draft tokens where as many are proposed as are worth it. With `own` each request's own prompt and answer. With `server` the answers of all requests too, finished or running, the newest 524,288 tokens of them, and no other request's prompt; the longest match counts. `coral serve h100-deepseek-v2` does so without the option, as vLLM's method "suffix" does; every other server takes `own` alone, and refuses `server`. What an answer says stays the model's own. But an answer may come sooner where another request's answer held the same words, so whoever counts the time may learn that it did: say `own` where users must not learn that of each other. (`--prefix-cache off` ends the same kind of thing about prompts.)

`--allow-untested-driver`, which takes no value: an H100's server may start on a build of NVIDIA's driver that is not on Coral's list of tested builds. Such a run is outside the guarantee, and says so ([the card's page](../devices/h100/UNTESTED-DRIVER.md), with what is still refused, and that a library which such a driver loads by itself may have run its code before the start is refused). The MI210's servers do not know the option.

Requests wait in one queue for a request slot, with no fixed queue-length option. The server holds up to 5,056 requests
(fewer when the open-file limit is low, about 740 at a shell's default 1,024; raise it with `ulimit -n 8192`) within
2 GiB for request bodies and prompts (12 bytes per prompt token; images count on top), and prints the active limit at
startup. Any request beyond those limits gets `503` with `Retry-After` at once; a waiting request gets it only if the
next slot would go to a request that arrived more than 300 s after it (so a batch arriving together is answered even
after a long wait). A streaming client receives nothing until its first token. Connections beyond the server's
connection limit, which a low open-file limit reduces, wait to be accepted.

With `--enable-prompt-tokens-details on` the `usage` of a reply says in `prompt_tokens_details.cached_tokens` how many
prompt tokens came from the prefix cache and were not run, 0 included: in a whole reply, and in the last event of a
stream that asked for its usage. The name, the shape and that it is off without the option are vLLM's.

With `CORAL_RECORD_LOG=1` in the environment each request and each plan invocation is a line on standard error, for test
runs that are compared (`coral_server_worker::RecordLog`). It works in every build and changes no plan invocation. The
banner names it when it is on. `BACK <invocation>` stands where the host's wait for one has ended, before whatever is sent
after it; for a model with a sliding window `WIN <invocation>` says which pages behind the window each of its requests has.
`read-record-pages` (`tests/tpu-sim`) tells by these lines whether a page went to another request too early. A standard error that is slow or that nobody reads holds nothing up: beyond 16 MiB lines
are dropped, and `LOST <lines>` stands in their place.

**What refuses a start.** Refused before the verified startup: a missing option, a model with no plan, a plan that does
not fit, and a file that cannot be read. Refused by the verified startup before a device opens: a file that differs from
its pin, a plan that the verifier refuses, a contract that the card's own kernels do not declare, a host with less memory
than the load plan takes, and a checkpoint without one of the model's weights. Refused after a device opened: a launch
with no loaded code. A session that does not start says why, and whether the GPUs closed.

**How a server ends.** SIGTERM or SIGINT before the server listens ends the process at once, by the signal. A folder
`coral-pinned-tree-XXXXXX` (six letters or digits) of dead links may then stay in the temporary folder (`TMPDIR`, else
`/tmp`); it holds no content and may be deleted. If the GPUs do not come to rest, after a hung step for example, the
server says so last and ends with exit code 4. It then skips the exit code of the vendor's libraries, which may wait for
a GPU forever (ROCm's do), so ROCm's private working folder stays in the temporary folder too.
