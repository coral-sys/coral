**One small session has a run in which everything holds that the claim assumes.** If the
assumptions contradicted each other, the conclusions that stand under them would say
nothing. The evidence against that:

- *Proved, for one GPU.* The example `tests/witness/one-gpu` is one small deployment, one
  request under the token rule, and two tokens. Verus proves: every session state of a stated
  form (`parts_hold`) has a run in which all ten assumptions hold, and also the conditions
  without which three of them would promise nothing (`lemma_one_run`).
  In that run no kernel's result was wrong or not finite, so the claim about values covers
  both tokens.
- *Reached, in a test.* Checked code (`one_reaches`) opens that deployment, makes the real
  session's own calls and compares what the session shows. It is proved that it answers `true`
  only if a state of that form exists that keeps the session's whole invariant, of which
  the release claim is proved, and in which the record of each token sent two
  launches or more as one replay of a captured graph (`record_replayed`). A test runs it
  on the CPU backend, and it answers `true`; with a kernel that gives other tokens, or with
  another prompt, it answers `false`. That it answers `true` is seen, not proved.
- *The release claim itself is met by it, with tokens that a client read.* Verus proves
  (`claimed::the_claim_is_reached`): if a session of that form served the example's request, and its
  client read the two tokens and the end, then `release_claim` holds of the session's own trace;
  this trace can be the run above, so all ten assumptions hold with it; and each token that the
  client read is, in that run, the value of the graph's output node at a step of the client's own
  chain, accepted there by the node's operator. In `one_reaches` the client reads its stream to the
  end, so its `true` says this too. The run is written down and not observed on a GPU.
  With one client and one GPU, some clauses hold only because the example has no case for them; the
  head of `claimed.rs` names them.
- *What every example of a session leaves out.* None offloads a conversation to host memory or restores one, so
  `kept_slots_truthful` asks nothing in any of them.
- *Proved, for a page that goes to host memory and comes back, of a run written by hand.* The run of
  `tests/witness/offload` has one GPU with two queues, one for steps and one for copies. One byte of a page is copied out,
  copied back to another page, and read there by a step; then the same slot is filled again. In four pairs of calls a copy
  may run beside a step. Verus proves that all ten assumptions hold of it together, with the
  conditions that they ask first (`together::lemma_one_page_out_and_back`), and that `kept_slots_truthful` speaks of the copy back.
  No session is shown to have this run. It carries no value of a graph, no copy of several pieces, no work of
  the host's own, and has no second GPU.
- *Proved, for a prompt with a picture, by a trace written by hand.* `tests/witness/picture` has one GPU and one request. Its prompt has two places that
  stand for the two tokens of its picture, and then a word. The picture's tokens are computed by a step of their own, both places are computed together, and
  the client's token was computed from them. Verus proves, with nothing taken as given: all ten assumptions hold of this run, with the conditions that they
  ask first; no value in it was wrong or not finite; and the request was computed with its own picture and reads nothing of another's
  (`together::lemma_picture_together`). It is no session: none is shown to reach this trace, and no server would open its plans. One picture of two tokens says
  nothing of how a picture is cut into patches, nor of one that stands in a kept beginning. No two operations overlap, and the kernels are made up.
- *What the one-GPU example leaves out.* The example's two kernels have no GPU code, and their declarations are made
  up. Its one graph has two launches in a row, and its events run one after another. It has no
  second GPU, no attention and no page table, and its plans state no integer fact at their entry.
  So it shows that the assumptions do not contradict each other, also where a graph is replayed. It
  does not show that they are true of a GPU, and
  a served step is far larger: 328 launches or more in a graph, with attention over a page table, for several requests at once.
- *The same for the block rule, on one GPU.* The example `tests/witness/block` has one request
  with a prompt of one token, and two rounds over a block of two places. Verus proves: every session
  state of a stated form has a run in which all ten assumptions hold, with the conditions that
  they ask first (`session::together::lemma_one_run`). No kernel's result in it was wrong or not finite, so the
  claim about values covers both blocks. In that run the first round fills place 1
  while place 0 is still masked, and the second goes on from that block and settles it. Checked
  code (`block_reaches`) makes the real session's own calls. It is proved that it answers `true` only
  if a state of that form exists that keeps the session's whole invariant, of which
  the release claim is proved, and in which the step rule ended the request. A test runs it on the
  CPU backend, and it answers `true`; it answers `false` with a kernel that fills in other tokens,
  with one that fills both places in the first round, and with another prompt. That it answers `true`
  is seen, not proved.
- *What the block example leaves out.* Its scores come from one made-up operation, not from a model
  with layers. Its kernel has no GPU code, and its declaration is made up. No captured graph is
  replayed, and its events run one after another. It has one request, no second GPU, no attention, no
  page table and no KV cache. Its only integer facts are the bounds of the round's four parameters.
- *The same with draft tokens, on one GPU.* The third deployment of `tests/witness/one-gpu`
  (`draft`) has room for two steps a record. Two clients are served side by side. The draft
  token is wrong: its step is refused, and the next record goes on from the step before it. Verus
  proves: every session state of a stated form has a run in which all ten assumptions hold, with
  the conditions that they ask first (`draft::together::lemma_one_run`). Checked code
  (`one_reaches`) makes the real session's own calls. It is proved that it answers `true` only if a
  state of that form exists that keeps the session's whole invariant, in which each client's stream
  had the run's chunks and the end. A test runs it on the CPU backend, and it answers `true`; it
  answers `false` with a kernel that gives other tokens and with the clients' prompts changed over.
  That it answers `true` is seen, not proved.
- *What the drafts example leaves out.* An accepted draft token, which a test of the same session has, a draft token
  beside the prompt, more than one draft token in a record, and two records in flight. Of one request a
  session of this rule refuses that; of two requests it does not, and no run of this example has it.
  That the reference model explains what the two clients of the real session read is not proved
  here. The draft tokens are the test's own; nothing makes them. There is no attention and no page table,
  so it does not show that a refused step's place in a page is written again; a test of the session
  has that. The kernels have no GPU code, and their declarations are made up.
- *The same for a plan that the servers' own builder made, on one GPU.* The deployment `built` of
  `tests/witness/one-gpu` is what the servers' plan builder (`std/planners/lm/src/plan`) makes of the smallest
  token model: one table with a row of scores for each of two tokens, and the sampler. A test calls the builder and
  compares the two field by field. Verus proves: every session state of a stated form has a run in
  which all ten assumptions hold, with the conditions that they ask first
  (`built::together::lemma_one_run`), and if its client read the two tokens and the end, the release
  claim is met by it (`built::claimed::the_claim_is_reached`).
- *One premise stands between that and a real session.* The builder gives each value of a record's
  inputs 256 bytes of its own, so 728 of a record's 768 bytes hold no value. No kernel reads them,
  but they are copied, and the run says that they are 0 (`built::told::zeros_between`). Checked code
  (`built::reached::one_reaches`) opens the plan as the builder made it and makes the real session's own calls. It is
  proved that it answers `true` only if there is a state that keeps the session's whole invariant and of which
  the release claim is proved, and which, if `zeros_between` holds of it, has the stated form. The
  premise is not proved. It is read in the code, which begins a record's block as zeros and writes the values
  alone, and a test sees it (`tests/witness/one-gpu/tests/built_run.rs`): on the GPU, after the two
  copies that carry them, the 728 bytes are 0 in both records of the session.
  The claim does not name these bytes and does not rest on them; only this example does. The test's
  `one_reaches` answers `true`, and `false` with a kernel that gives other tokens and with another prompt.
- *What the builder's example leaves out.* The model has no layer, no attention, no page table and
  nothing that one step keeps for the next. One request, one record at a time, one GPU. The kernels'
  contracts are those of the tests' CPU kernels, and their declarations are made up.
- *Which calls these four make.* `submit_plan`, `readback` and `deliver` of `CheckedExecution`, which our
  server does not make: its loop asks for a record by the request slots. No example
  reaches its state that way.
- *Proved, for two GPUs, if its data exists.* A run written by hand, with two requests and one
  token each, meets every premise of `theorem_e2e` (`lemma_run_premises_together`,
  `tests/witness/two-gpus`). For physical safety, serving and the reference link nothing is
  taken as given. For `request_dependencies_and_leaves_valid` and the checkpoint the proof takes
  plan data, model data and one checkpoint file with the right values; that such data exists
  is not shown. Of the assumptions that the claim makes of a running session and `theorem_e2e`
  does not take, four (`device_trace_logged`, `host_thread_logged`, `host_memory_truthful`,
  `kept_slots_truthful`) are shown to hold of this run too, the last one for nothing: no copy of
  this run sends back bytes that a card had left on the host. No session is shown to have it: no server would open its plans, and
  its logs are not ones that a session writes. Where its buffers lie and what its records name are the
  example's own choice too, and no test holds them against a session on two GPUs: if a session changed
  either, this example would still pass. So no example shows that all ten assumptions can hold
  together for a session on two GPUs. It reads no page table and replays no captured graph. The
  premises about integer facts and about padding hold for nothing, since the run has neither.
- *Proved, with a page table, if its data exists.* A second run written by hand
  (`lemma_mini_together`, `tests/witness/miniature`), on two GPUs with two requests that share a page
  and find it through a page table, meets every premise of `theorem_e2e` too. Its integer facts are
  there and are carried from record to record (`lemma_mini_int_facts`). It takes plan data, model
  data and a checkpoint file with the right values; that such data exists is not shown, nor that a
  server would open its plans. Its step rule is the example's own, not a served one. No page is
  freed and given out again, and the premise about padding still holds for nothing.
- *Searched.* All searches named here were made with a Verus before release 0.2026.12.27, which now
  checks the proofs, and have not been repeated with it. The proof of a running session rests on 84 step statements and three theorems.
  For each, the verifier was asked to derive a contradiction from what it assumes, at the start
  of its proof and at the end, with one solver seed, on the text of commit dc1631a2. It found
  none, and it found all 33 contradictions that were planted. This is weak: a search that finds
  none does not show that there is none, and it does not show that a real session can meet
  what the statements assume. The contracts of the session's calls were not searched. The rules about
  captured graphs were searched apart, at four seeds, with the same result. One question about them is
  not judged: with all definitions opened at once the solver came to no answer. The rules about the
  host's work were not opened in that search but in the next one, which did not ask this of a replay
  that first waits for an earlier operation on a GPU.
  The rules about a run on two GPUs were searched apart too, on the text of commit e008e5aa, for a
  small run in which each GPU replays one captured graph with an all-reduce and an all-gather in it.
  At four seeds Verus derived no contradiction from all 18 groups of rules about the devices and the
  order of calls together, and it did from each of 23 wrong facts planted there. With the two rules
  about the host's work opened as well it derived none either, at four seeds, and it did from each of
  five wrong facts planted there; the last group, on the order that waits give, was opened there one
  part at a time. A served session replays more than one graph: with two replays on each GPU, all 18
  groups gave no contradiction at three seeds, and at the fourth the solver came to no answer. Not
  judged: that last group opened whole beside the rules about the host's work; several rules about the
  plans opened at once; two replays of one graph with all groups; and what the two collectives compute,
  since their contracts were left open. 24 definitions that the rules name were never opened. This search
  is as weak as the one above, and no run with a captured graph on two GPUs is written out on `main`, so
  that one can exist is not shown.
- *Tested.* In six runs of a tiny model on one CPU device, a test computed the parts that it can
  read of the premises about the device, 78 times. None was false. All these parts held at 62;
  at the other 16, early in a run, some had nothing to speak of yet. The load plan has no
  integer fact, so the premise about those was empty throughout. The device ends each call
  before it returns, so this says nothing of a GPU kernel, a collective or a device's order.
- *Recorded, once on one GPU and once on two.* One run of the server at commit c2a19814, with a recorder built in,
  was recorded on one MI210: 891 records, whose 253,863 launches all went out in 733 replays of
  captured graphs. They used all 23 step plans, each three times or more. A checker
  evaluated 14 conditions on the calls that were made, each in part, and
  found none of them false. One more, on waits between submissions, met no case. None of the 15 is
  one of the ten assumptions, so this says nothing of those. The checker refused the same recording
  after each of three false edits. The recorder makes
  another build, which the server treats as one for tests: the served binary itself was not
  recorded. The recorder sits above the vendor layer: it shows what the server asked of its device,
  not that each call was passed on to the driver. Not seen: any load but one fixed list of requests,
  the calls before the recorder
  starts, the bytes of the weights' upload, and what a kernel computed.
  A run of the same commit on two MI210s of one node was recorded in the same way, by a build with the
  recorder too, and all that is said above to be not shown or not seen holds of it as well: 898 records on each
  GPU, whose 308,270 and 307,535 launches all went out in replays, 735 on each GPU, with all 24 step plans
  for two GPUs. Of the 14 conditions asked on the first GPU and the 11 asked on the second, each in
  part, none was false. The false edits were made in the first GPU's recording only. In neither
  recording is the order of calls between the two GPUs, nor what a collective did. The records are
  `release/recorded-runs/mi210-one-gpu-c2a19814` and `mi210-two-gpus-c2a19814`.

The code of the search and of the six runs is not on `main`, nor are the recorder and the recordings.

**Any session has such a run too, if somebody gives results for its kernel calls that meet four conditions. A
session of one served plan has results that meet them together, whatever tokens it has told, until a page comes back from the host.** Each result is right where its call starts; the numbers that it computes are finite;
the host read back what the run of these results had; and each kept slot that was sent back holds what that run had left there.

- *What is proved.* Take any state of a real session, on one GPU or more, whose last hand-over did
  not fail, and a result for each kernel call. On the four conditions there is a run of that session in which all ten assumptions hold and
  no value faulted or missed, up to the last record that the host has collected
  (`theorem_values_covered`). So in that run the claim about values covers every token that a client
  got. The run keeps the session's own records, logs and answers, and the graphs that its GPUs captured, so it is one that the
  release claim of the session's own trace speaks of (`lemma_covered_is_traced`), and each token that a client was told has its
  value there (`lemma_covered_words`). What each kernel stored is what was given:
  what a device left, or what somebody wrote down.
- *Each result is right* (`results_right`). It meets the contract of its call at the memory that the run has there. A kernel that
  rounds has many right results, and any of them may be given.
- *The numbers are finite* (`results_finite`). It asks nothing of a call that only copies: a page may be copied out while some
  of its cached positions were never written, and what stands there is no result. There are results with these first two conditions if from every good beginning the next call can
  go on well (`good_goes_on`, `lemma_results_exist`), which is shown for one served plan and for one small plan with a layer (below). Good means here: right, and finite where a call computes.
- *The host read back what the run had* (`host_reads_match_run`). The session's state keeps the tokens that the
  GPU sent. Whoever gives the results knows them, so the results can be made to fit.
- *A kept slot holds what the run had left there* (`kept_slots_match_run`). The bytes that the session sent back to a GPU
  from the host's memory are the session's own, so this asks that the given results leave just these in the copy.
  While a session has sent no page back there is nothing to meet (`lemma_none_back`).
- *What this does not say.* Not that the assumptions are true of a GPU, and not that a session on a served plan
  has such results. It says where a contradiction could still hide: in a contract that no result
  can meet, or in an answer or a kept slot that no right results give. The third condition is shown of the
  sessions of one served plan (the last points), and elsewhere only of a session that has read nothing back yet; the fourth only of one to which no page came back.
- *Can a contract be met at all?* `coral-witness-one-layer` has a checked function that says so of a contract, with a proof
  behind each yes (`check_contract`): from every memory in which the contract's facts hold, where its unit starts as the server's own
  start checks it, some result is right and stores numbers. A test asks it of the contracts that a device runs in the plans that the
  builder makes for a small dense model with one layer, and it says yes to all 73, attention among them. A second test
  (`tests/plans/tests/contracts_met.rs`) asks it of the contracts that a card runs in 14 sets of plans on GPUs, those of the ten served targets (`mi210` on one card and on two) and of three that are not served, of DeepSeek-V4 of one layer of each
  make alone, with the plans that copy pages to the host's memory where a start has them. These are 188,369, and the test counts them in three parts, of which none stands for another:
  - *By proof: 159,708*, which is 85 of 100. For 152,842 of them `check_contract` says yes, and the other 6,866 are copies of a page to the host (`check_copied_out`, below).
  - *By a search, no proof: 9,530* that promise integer facts and have no yes. In these a contradiction could hide. Another test looks for words that keep all their facts at the least, the middle and the largest numbers
    of a launch, and finds them (`tests/plans/tests/facts_can_be_met.rs`, each day for twelve of the targets; DeepSeek-V4's two were searched once, some of them with lists made by hand).
  - *Neither: 19,131*. They promise no integer fact, so no two facts of theirs can contradict each other. That their operators have a result on all inputs is not proved, and nobody searched for one.
- *Of one served plan each kernel's contract has a result, by proof.* It is the plan of Llama 3.1 with 8 billion weights on one H100
  (1,305 contracts), as a start without options has it, and on one MI210 (10,129) of a server that keeps no pages in the host's memory
  (`--host-cache-pages 0`). A start on the MI210 without that option has the plans that copy pages too. Their 1,312 copies to the host get no yes from this function, which knows no copy of a whole block;
  another one does (`check_copied_out`, below). The test is
  red if one of the two loses its yes. Among them are attention of three events, whose
  last one writes the output, and the sampler, which promises a range of its word for each row of a step, also for a row without a request.
  That each session of that plan has a run which meets the premises is the next point but one.
  Of the contracts without a yes nothing is proved, neither that they can be met nor that they cannot: the function does not know their form.
  Llama on two H100s lacks one operator, which joins the parts of the two cards; the other targets lack more.
- *A session with a layer, before its first answer.* `check_session`, in the same crate, takes a running session. It asks the
  session whether something stopped it, and its plans whether each kernel's unit can go on well from whatever the GPUs hold.
  A yes is a proof that the session, until it reads an answer or a page comes back to it from the host's memory, has a run that meets all four
  conditions, with the integer facts of its plans met at every call. A test asks it of a real session on the simulated device, whose plans the
  builder made for the small model with one layer (`tests/plans/tests/tiny/one_layer_session.rs`): yes after the load, and yes after a prompt of
  three tokens was handed over. That the session has read nothing back is what the test does, and no proof.
  Not shown: a session of that small plan that has read an answer. The simulated device's sampler does not ask for settings that leave a choice, as the served ones do.
- *The same for every session of a served plan.* `check_deployment` asks an accepted deployment's plans alone, with no card and no session. A yes is
  a proof about each session of the deployment that nothing stopped, until a page comes back to it from the host's memory: it has a run that meets all four conditions, up to the last record that the host has
  collected. The yes says of which sessions: of those that have read nothing back, or of those that have told any tokens (`Shown`).
  A test asks it of Llama 3.1 with 8 billion weights, with the library of the server (`tests/plans/tests/served_session.rs`): yes on one H100 (11 plans, 1,917 units)
  and yes on one MI210 (42 plans, 12,210 units), each as a start without options has it.
  Both are of sessions that have told any tokens, to any number of clients, under any sampling settings. So of these sessions the claim about values covers each token that a client was told.
- **The MI210's server is covered until the first page returns.** It keeps pages of resting chats in the host's memory and sends them back. The copy of a page to the host has a result for whatever bytes
  the page holds (`check_copied_out`). Once a page has come back nothing is shown: the units that wrote it would have to have left just the bytes that came back.
  Not every such session can have a run: a page that comes back twice with different bytes, or with bytes that are no numbers, has none (a test over these plans, `tests/plans/tests/pages_back.rs`).
  Another request's page that comes back once has one, for its numbers might have been written there: no precision of a kernel is claimed. What guards that case is elsewhere. That the slot is the one which
  the page's own copy filled is proved of the session (`kept_uploads_ok`), and that the driver sends what lies there is a premise (`kept_slots_truthful`). On the H100, and on the
  MI210 with `--host-cache-pages 0`, no page can come back (`check_none_sent_back`).
- *How a run is made for tokens that were told.* Before each host read a plan has three units, one after the other: the product that makes the logits, the sampler, and the copy to the host. For the word
  that the session read of a row the logits are written down as 1 at that token and 0 elsewhere. Then the token is a right choice under any settings with a top-p above 0 and a min-p of at most 1,
  which the served samplers ask for.
  **This does not mean that the kernels' real logits gave these tokens, nor that they are the tokens of the reference.** The run is made from the tokens. It shows that the premises can hold beside what a session
  told, so that the claim is not empty there. What a card computed is a premise, as everywhere.
  One condition on the session is not proved (`tokens_told`): each word that the host read of a row with a request is a token of the vocabulary, and of any other row a word from -2 on. That a token which a client
  is given is one of the vocabulary is proved elsewhere (the decode rule keeps no other). A session that read -2 for a request, as the sampler says of logits that are no numbers, has no such run, and rightly so.
  Nor would this see a server that gives one client the token of another: a run can have given just that token. That each token which a client gets is the word of its own row, in its own record, is proved of the session
  itself (`emissions_backed`, `lemma_emission_says`).
