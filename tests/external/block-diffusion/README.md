# Block diffusion, from outside

## Role

A model of another kind than any that Coral's server has, written as a third party would. It answers with blocks of places, one after the other, and fills each over a few rounds. **A round follows two earlier steps**: the round before it, and the last step of its request's prompt. From the
second round on these are two different steps, and a loop that serves such a model has to name both.

| Folder | What it holds |
|---|---|
| `library` | the operators, number formats and step rule of a deployment, as one type, two operators of its own for an answer of several blocks, and one for the rows that a prompt keeps. Verus proves it |
| `run` | the model with prompts of 32-bit or of 64-bit words, a kernel for the first, a loop over the engine's own session, and the tests. Plain Rust |
| `reference` | the same model in 64-bit Python, from its definition, with its blocks, its answers of several blocks, and those of the form that keeps its prompt |

The graph, the plan builders and the step rule are Coral's public plugins (`coral-model-diffusion`, `coral-planner-block-diffusion` for the first form of the model, `coral-planner-lm` for the second, `coral-decode-rules`).

## What it can say

**Two forms of the model.** The first reads its prompt whole in every round: one request a record, several requests in turn, no pages. The second takes its prompt in word by word, as a language model does, and keeps the row of each word in pages of the server's pool: **up to three requests in one record** (`run/src/several.rs`). Neither has a prefix cache.

An answer has as many places as the deployment says, in blocks of five; the last one has those that are left.

**A second block follows no other steps than the first.** What goes from round to round is the whole answer, all masks at first. A round of the second block reads it at the round before, and finds the first block there. Until a block is full, `external.block/open-marks` hides the places behind it, and `external.block/open-logits` keeps them from being filled. So each round does what it would if the answer ended with its open block. The price: a round computes the places of the later blocks too.

A client gets the answer at its end. A deployment may send it after every round as well (`early`), marked as not final, for places are still open. A place that is filled keeps its token in every later round: the rule proves that of each round without a fault (`rounds_explained`, `coral-decode-rules`). So the first block can be read as soon as it is full. **Over HTTP a client sees nothing before the last round**, also with `early`: Coral's frontend shows final tokens alone, and the rule calls none final before.

**Several requests in one record.** The model has two plans that serve: one of prompts, with a row for each word, and one of rounds, with a row for each request. A record is of one plan, so a prompt and a round never share one. A prompt's step looks at the words before it in the attention of the first layer and keeps its row (`external.block/kept-rows` in `library`). A round reads the kept rows of its own request alone and writes none.

- One of the round's kernels states where its request's row begins, which it does not use itself: the start finds the tables of a store by it, also for a plan that only reads the pages. That such a plan is asked for it is owed.
- The plan of rounds says at its end that the pages are as it found them, counted by a table of the rows that each request had before the record. The planner makes that table and states what it says; no kernel reads it.
- A prompt that ends exactly at the end of a page needs one page more, which nobody writes: the server gives a round's step a place too.

**Two loops run it.** One is over `CheckedExecution` of `coral-runtime-session`, which takes a step with each parent named. The other one makes the calls that a server has (`BatchExecutor`): it names a request slot and never a step, and the slot knows whom a round follows. `run/src/by_slots.rs` makes them one by one, for the tests that ask what each answers, and Coral's own batch scheduler and serving loop make them for several clients at once (`run/tests/corals_scheduler.rs`): a round is one step of its request, by the plan for rounds.

## What the tests show

The weights are made up, and so is what the kernels are declared to be; the device is Coral's simulated CPU. So these are test runs and nothing here is verified but `library`.

| File | What it shows |
|---|---|
| `run/tests/rounds.rs` | Each prompt alone gets the reference's block after every round, with prompts of either width. Two requests take turns whose first round leaves both the same block and whose prompts differ in the last word alone: from the second round on each gets its own blocks, which only its own prompt can give. A slot is used again after a client left. A first round goes while its prompt is on its way |
| `run/tests/ledger.rs` | The session keeps each step's name until the loop lets it go, once: at a normal end, and if the client leaves with its prompt on its way, between two rounds or with a round on its way. The prompt's last step has to stay to the end |
| `run/tests/parents.rs` | Each wrong parent by its refusal, and after all of them the right ones are taken |
| `run/tests/rounds_by_slots.rs` | The same by a server's calls: two live requests take turns and each gets its own block; one round of a request at a time; a slot is used again. Refused by name as the session starts: words of 64 bits, and a store of pages. As it is sent: a round too many, and a prompt that went before. **A round without finite logits**, by a kernel that loses one token's numbers: its request ends as a fault without a block, in the last round as in the first, and the request beside it gets its answer |
| `run/tests/answers.rs` | **Answers of 4, 5, 6, 10, 12 and 15 places**, equal after every round to those of a program that makes one block after the other. An answer of 12 places takes 8 records. The second block's tokens hang on the first. Three requests in different blocks at once; a slot used again after a client left in its second block. Four planted kernels that hide, hold back or read the wrong places are each seen |
| `run/tests/several.rs` | The plan builder makes the two plans of the second form, the plan verifier takes them, and the start of a server opens them |
| `run/tests/several_together.rs` | **Two and three requests in one record**, with other lengths and in other blocks, for every length of an answer: each has the answer of the program that serves it alone (`reference/tiny_kept.json`) after every round. The records are counted against one request a record. A client leaves within a block and its slot serves the next one; one ends while the others go on; the pool is full, and a prompt ends at a page's end. Five planted kernels read what a wrong step would give (a stale round, another request's round, the root, another request's prompt, the round's own row in the prompt), and a sixth writes into the pages through an argument that it only reads. Each shows in the answers at the first round that it spoils. A round sent to the plan of prompts and a prompt sent to that of rounds are refused |
| `run/tests/pages_at_exit.rs` | The plan verifier on the plan of rounds, which only reads the pages: it is taken, and refused without its exit facts, with one row too many, with another request's page, and with a buffer that it writes laid over the pages |
| `run/tests/named_together.rs` | Wrong steps by name where the prompts lie in pages: each is refused with its reason, and the right ones are taken after them |
| `run/tests/application.rs` | Coral's shared start of a server (`coral-server-startup`) takes this model with its own planner: the start's checks of the plans, of the memory on the device and of the load. It opens no device |
| `run/tests/corals_scheduler.rs` | **The model behind Coral's own scheduler and serving loop**, with what its planner says of its plans. Five clients at once each get the reference's answer after every round; one hangs up in the middle and the next in line is served; a request longer than the server takes is refused, and one exactly as long is served. One request a record: the clients are served one after the other |
| `run/tests/over_http.rs` | **The model over HTTP**, behind Coral's frontend: five clients get the reference's whole answer, whole and streamed. What a client may set the rule's own function says (`application::settings`), and a setting that the rule cannot follow is refused by name. The answer comes with the last round: the frontend shows final tokens alone |

## Which wrong parent is refused, and when

| A round that names | Answer | When |
|---|---|---|
| one parent alone, the edges changed, no step of the prompt, the round before on both edges, another request's prompt or round | `BadBinding` | as it is sent |
| a round older than the last one | `NotStored` | as it is sent |
| a step of a request that is over | `NotLive` | as it is sent |
| a step of another session | `OtherSession` | as it is sent |
| **the root in place of the round before, from the second round on** | not refused as it is sent: the block begins again from masks | **as its block is delivered**, with `NotCompleted`: of two rounds behind the root the one that was sent first counts, whichever is handed on first. Its block is written over the first one's all the same, so the right next round is refused with `NotStored`, and the request does not go on |

**A test of wrong parents alone can pass for the wrong reason.** The session wants a row's parents in the order of the graph's edges, the input's edge first, and answers `BadBinding` to any other order, whatever steps they name. A test that wrote every row in the wrong order would see each wrong parent refused, by the expected
name. So each case here goes on to the right round, which has to be taken and to give the reference's block.

## Trust

None: test code outside the claim.

## Entry points

`library/src/lib.rs` (`Library`, `Rounds`), `run/src/lib.rs` (`with_session`, `Live`), `run/src/by_slots.rs` (`open`, `Slots`), `run/src/model.rs` (`planned`), `run/src/several.rs` (`planned`, `try_open`), `reference/tiny_block.py`.
