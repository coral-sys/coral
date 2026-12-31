### 3.2 Host offload of KV cache and recurrent state

A server that is started with `--host-cache-pages N` can offload the KV cache pages and recurrent states of idle conversations, those with no running request, to host memory. The code calls this memory *far*. It has N page slots for each store of pages, and a state slot for each 4,608 tokens of them,
but no fewer than the GPU has, or as many as `--host-cache-states` says. A model with two stores may have a number for each: `--host-cache-pages N,M`. When a conversation continues, its pages and recurrent state are restored to the GPU, so its tokens are not recomputed. Without the option a start takes the
target's own numbers (`WorldConfig::host_cache_pages`): as many as the host's free memory has room for, up to a most and down to a least, with an eighth of that memory left free. Gemma 3's text target has such numbers, and Qwen3.6's on FP8 weights with speculative decoding. Where there are none, or with 0, no such memory is
allocated and no plan that copies is built.

**A copy is a plan invocation, not a model step.** It is submitted as any plan invocation is, by a plan of its own kind (`InvocationKind::Copies`), on the queue that the
batches use, and has a number on the same list. It runs no model step. It names the steps whose values it moves, so what a later step reads from a restored page
is still named by the step that made it. The plan verifier checks these plans as it checks any other. One offload moves a piece of a conversation: its pages by as few plan invocations as
the plans allow, the recurrent state after them by one of its own. A restore uses one plan invocation for each page and one for the recurrent state. Copies do not count against the limit on
plan invocations in flight (`--max-in-flight`); they have a bound of their own.

**Who decides what.**

| Who | What |
|---|---|
| The serving loop (`server/worker`) | when a copy may be submitted, which request is restored, and which waits for free pages |
| The session's prefix cache | what is offloaded next and what is evicted from the GPU. Both are advice: a wrong choice costs time, never a wrong answer |
| The pools (`HostCachePools` for host memory) | who owns each slot, and when it is free |
| The session's submission path (`runtime/execution/src/session/path`) | whether a copy may use a host slot. It refuses a slot that another copy holds, and one whose last writer is not the plan invocation that the caller names |

**A host slot belongs to one store.** A model may have two stores of pages, one that keeps all tokens and one for the last tokens that a step reads (its sliding window). Then each has slots of its own.
A slot is named by its kind and its number: the kind of a page is the number of its store, that of a state the number of stores. A plan invocation copies pages of one store alone, and what the list
of plan invocations says of it, it says of that store alone. The last step of a page does not tell the stores apart, since page 5 of a sequence ends with the same step in both. The plan does: a slot knows
which plan filled it, and the plan that restores pages of one store takes only what a plan that offloads from that store left.

**A slot is reused only after the host has observed that the copy completed.** This holds for GPU and host slots, and also for a request that left: its request slot keeps its page and state slots until its last
copy has completed. An offload or restore is complete with its last plan invocation, and a plan invocation only once its completion
was observed on each GPU that it runs on. A request gets a request slot for a restore only when there is a free page or state slot for everything it lacks, so it never waits while it holds a part. It
runs once all of it has been restored. Then its pages belong to the prefix cache too; a restored recurrent state stays the request's own. A cancelled transfer adds nothing to the prefix cache.

**Where a conversation can continue.** In a store that keeps all tokens it continues after any page that is still there. In the store of a sliding window it continues only where the last window of tokens is kept. The end of the
conversation is offloaded with it. A client that sends an answer back changed continues from the end of the prompt before that answer; the window's pages there are kept on the GPU alone, while there is room, unless
the start says `--keep-prompt-ends host`: then those before the end of the conversation's last prompt are offloaded too, and take a second window of slots. They are not left until the conversation is idle, for with many
conversations on the GPU they are evicted before that: they are offloaded once the first page of the answer is written, while the request still runs.

**What the claim says.** The same as without the option, for each token, under the claim's assumptions. That an upload reads what an earlier copy left in host
memory cannot be proved: it is one of these assumptions (`kept_slots_truthful`). The server's half of it is proved: one copy filled the whole slot, its completion was
observed, and nothing wrote there since. The claim does not say that a conversation's pages are still there when it continues, nor how long it waits.
If they are not, the request recomputes its tokens.

**What refuses it.** The start refuses the option for a model that keeps no pages, where no plan can copy the model's pages, and without a prefix cache: only what that cache keeps is offloaded, so the slots would stay empty. It refuses a store without a slot, and fewer slots for a sliding-window store than one request's window has pages: a conversation is offloaded with its pages of every store. On a type of GPU on which nobody checked the assumption, the start says so and goes on. A copy that fails while the server runs ends the session, as any failed plan invocation does.

**What it costs.** Copies have a queue of their own where the plans allow it: one GPU, one launch an event, a sequence's pages in one store, pages and states that each plan names in the known way, no plan
that proposes tokens and reads a page of the model, and no copy of a drafter's own cached positions, which no fact names. Else they share one queue with the other plan invocations, and a later plan invocation waits for each copy that was submitted before
it. The start says which of the two it is, and why. Two queues of a GPU, one for the plan invocations and one for all copies, are what the proof covers today: that is a limit of ours, not of the device. `--max-copy-pages` bounds how many pages are in flight at once in each direction. `--offload-free-divisor` sets when offload starts: nothing
is offloaded while at least one in so many of the GPU's pages is free or has a copy in host memory (4 without the option). With 0 each conversation is offloaded as soon as it is
idle. A request that finds too few free pages triggers the next offload all the same. Eviction from the GPU takes a cached sequence from its end, so pages added since its last
offload keep the earlier ones on the GPU. A page without a host copy is evicted only where no copy can be made.

**How many pages go at once, and when.** The scheduler measures what a page costs its thread and the GPU, and counts by that as it runs (`server/worker/src/batch_scheduler/pace.rs`), in two kinds of server: where copies share the queue of the plan invocations and no draft model runs, and where they have a queue of their own beside a draft model. No number is set there; `--max-copy-pages`, when given, is the limit. In every other server that option, or 64 without it, is the most.

| | when | how many |
|---|---|---|
| Restore, every server | behind a step's launch, or while a draft pass runs. Beside a draft model, only a queue of their own lets them go behind the launch too: the pass may then follow them | what the scheduler's thread hands in during half of the running step, or three quarters of the running draft pass. The next step waits for both. Beside a pass it is half a step too, and on purpose, where fewer requests generate for each one that waits for pages than passes fit in a step: that one then gains more than the others lose. On a queue of their own beside a draft model no more are in flight than the GPU copies in one turn, a step without a prompt and its draft pass: each turn submits what the last one completed, so the link is never idle, and no offload waits for longer. Behind the step's launch no more go than the GPU copies while that step runs, since the thread hears of the pass only after them |
| Offload, one queue for all, no draft model | behind a step's launch, after the restores | one piece of the pages that the restores left time for: both ways together have half of the running step, by what a page costs the thread or the GPU, whichever is longer. The copies of an earlier iteration stand in front of the running step, so none has to be waited for |
| Offload, every other server | the same | one piece of up to `--max-copy-pages` pages, once the last piece is complete |
| Offload, a queue of its own beside a draft model | behind a step's launch and in front of its draft pass, before the restores of that moment | one piece sized so that the GPU copies it in half of the step that runs, by how long the last step of its plan took, less the pages still being restored, and none while more of these are to be submitted. While no request runs, no more than the GPU copies in one turn |

The last row has its reason in the GPU: it copies the tokens of a step to the host in turn with offloaded pages, whatever the queue, so a step whose tokens become due during an offload waits for all of it. A restore goes
the other way and holds nothing up, and a request waits for it, so it goes first. One queue has all copies, so the two never share the link at one moment. What a page takes the GPU is measured as copies complete; until then 90 microseconds are assumed. The session submits no offload until all pages of the requests that have a slot are submitted, so none of these waits for a request that lacks room: the first offload goes behind the launch after the last of them, with what they leave of the time.

**The drafter's own cached positions.** They stay on the GPU: no plan copies them. The restored pages' places there hold what they held before, perhaps another client's cached positions, and each pass gets the first cached position that is the conversation's own and reads none before it (`first_row`). So fewer of its draft tokens may stand, to the
conversation's end: its new cached positions begin behind those, and the old ones are not made again. No output token hangs on it, for the model judges each draft token.

**Whether N is too small.** A start whose N is smaller than the number of pages on the GPU says so, with both numbers, and goes on. When all N slots are taken, the least recently used sequence in host memory is evicted for the next one. With `--keep-prompt-ends host` the window's pages before the last prompt's end are evicted after all others of their store while the answer is written, and count as used when it is over and when their conversation leaves the GPU: they were offloaded as the answer began, and
would else be the least recently used just when the conversation continues. They have no such place while the conversation only rests, or those of conversations that are over would fill the store, and the end of each new answer would be evicted first. Those before an earlier prompt's end, where a client may ask that prompt again, count as used when they were offloaded or last asked for. A page whose conversation continued on the GPU counts as used then: its host copy is evicted in that order too, though the page is still on the GPU. No token is wrong then, but a conversation that continues from an evicted sequence recomputes its tokens. The counters in `/metrics`, and the server's closing line, show it: each offloaded page takes one slot, so of `cache_pages_to_host` pages at least those beyond
N were evicted. While that number is not over N, the slots have not run out. Where it is far over N and `cache_pages_from_host` stays low though conversations continue, more slots help.
With two stores (`--host-cache-pages N,M`) the counter is of both together: up to the smaller of N and M no store has run out, beyond N + M pages were evicted, and between the two it does not tell.
A model with recurrent states has a second bound: a state for each so many tokens of its pages as its target says (`WorldConfig::tokens_per_host_state`, 4,608 for Qwen3.6), or `--host-cache-states`, and `cache_states_to_host` shows the same for them.

**Which states are offloaded.** The last one of each conversation, one where two sequences part, and of a long sequence one in each checkpoint interval (`--state-every-tokens`): a client may shorten its history, and then its
conversation continues from a state before the cut. A state inside a sequence is offloaded only where a slot is free, and as a rule it is evicted before any conversation's last one. It is passed over once while a request waits for it. After a cut there are two exceptions more, both at the state where two sequences part, once one of them is gone: it may stay while another conversation's last one is evicted, or it may be evicted first though it is the last one that the remaining conversation has in host memory. Both cost tokens that are recomputed, never a wrong one.
