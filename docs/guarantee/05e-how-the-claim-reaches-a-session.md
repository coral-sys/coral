**How the claim reaches a running session, and where it stops.** For each part, what
is proved and what is not:

- **The engine's own runs.** The session keeps an invariant: its creation gives it,
  and every call keeps it, a refused one too. From it and from what
  the verified startup checked, the session's proof gets all that the core asks for the release claim
  (`theorem_claim`, `theorem_release`) but ten facts, which are assumed. Nine say what the devices
  and the host did with what was submitted (`ran_physical`): `device_trace_wf_ok`,
  `device_ran_logged_calls`, `device_respects_waits`, `completion_reports_truthful`, `device_safe`,
  `device_trace_logged`, `host_thread_logged`, `host_memory_truthful` and `kept_slots_truthful`. One says
  that a tested kernel, a collective or a readback kept to its bytes, left its integer facts and copied exactly (`device_ok`). If
  `device_ok` is false, physical safety and `request_dependencies_and_leaves_valid` still stand.

  `kept_slots_truthful` is about what a GPU wrote to the host's memory and what is sent back to it with no
  host code in between: the bytes that go up are those that came down. What the server decides is proved, from
  the logs of its calls (`kept_uploads_ok`): one copy filled the whole slot, its end was seen before the slot was sent,
  all of it was sent, and nothing else wrote there from the one to the end of the other. That the GPU's write is then what the later copy
  reads rests on the driver and the card, on our wrapper keeping out of the slot and writing down each call as it was,
  and on tested kernels keeping to their contracts; no log can show it, so it is assumed. It says nothing of a slot
  after a call with a false integer fact, which may write anywhere.

  Among what the invariant gives: the session saw the last call of each record that
  it collected finish (`seen_upto`); the readback that a host read waits on is the one
  its plan has for that read (`reads_waited`); a staging slot is used again only after
  its last use has ended (`slots_kept`); the host read each output in its record
  (`emissions_backed`); and each kept value that a record reads has a source in an
  earlier record (`entry_sourced`).
- **Weights at the load plan's entry.** A session's creation refuses a load plan that
  states anything but whole weights at its entry (`check_entry`), and one that cuts
  the wrong columns of a weight for a GPU (`open_host_units`). That each load unit got
  the weight's whole bytes, under the address its frame has, in a record 0 that was
  submitted whole (`facts_given`), is part of the invariant. The bytes of a weight
  with scales are its codes and after them its scales, which the verified startup writes
  in the form that a kernel reads (`check_scaled`): each element reads as it does
  in the files, no number where there was none.
- **Weights stored by input.** A kernel may read a product's weights another way round
  than the files have them: a row for each input, with the outputs of all weights of that product side by side in it.
  Then the load plan copies the product's weights to one spare place on the GPU, and one kernel of our own (`store_by_input_bf16`)
  stores them where the steps read them. Each is still the same weight with the same numbers; its contract and the product's
  say in the same words at which byte each number lies, and the plan verifier refuses a load that leaves a weight
  otherwise than a step's entry says. That the kernel does so is trusted, as of every kernel (assumption `kernel-contracts`).
  The spare place is the largest such product's weights long, in the memory that the steps use later, and is filled
  again for the next product once the kernel has run: both go by the same stream. Where some steps read the same
  weights as the files have them, they are copied there in place of the spare place, the kernel reads them there, and both forms
  stay. No other weight is held twice once the load is over. The catalog of a target says which products read so, and in which steps.
- **Memory the load holds.** Every weight goes to a GPU through a staging slot
  of its own on the host, and one record loads them all. A slot that no other
  plan takes, by its length, and that is longer than every block table is for
  one copy alone: it has its addresses from the start, but memory only from its
  fill until its bytes are on their way. They go through a ring of 256 MiB that
  the session pins for each GPU, and the slot's memory goes back to the host
  before the next weight is written. So of all the slots, 16,095,125,504 bytes
  for Llama 3.1 8B on one GPU, only the short ones have memory all the time, and
  one long one at a time.
  The rings go when the load is over; the other slots stay pinned until the
  session closes.
  The plan says how much it stages
  (`staging_bytes`), and a test checks these numbers. The checkpoint's files are in ordinary
  host memory until the load has finished, and a thread gives it back beside the first requests,
  or before them where their pictures need it: a weight's bytes are read where its files have
  them, also a weight of several tensors, and only the scales of codes are made anew. On several
  MI210s AMD's collective library takes 13.1 GB for some seconds as it is opened,
  beside the checkpoint's files and before the load: it unpacks the code of every
  AMD GPU that it knows. For Gemma 3 27B that is the highest moment: 72.5 GB of
  the server's own memory, measured on two MI210s, and 62 GB while the weights
  are loaded. The start counts the files and what the library takes, 68 GB, or
  the load where it is more, and refuses a host that has less. Owner: `coral-runtime-execution`.
- **A request that is preempted and computed again.** Where the scheduler asks for it
  (`BatchExecutor::set_aside`), an active request gives up its pages and continues later in a new run.
  Its client keeps the tokens that it has and gets only those after them. The run has
  a number of its own, which no client submitted, and the trace lists it with the client's
  request, in order (`SessionTrace::again`). The claim is proved for all runs of a request
  together (`segments_ok`).

  *What the new run takes in.* First the prompt, then the tokens that the client has. The
  engine keeps those itself; a caller names their places and no token (`Take::Delivered`), so
  none can be changed, left out or moved. No output of these steps is read but that of the
  last one, which is the first token that the client does not have yet. So nothing that the
  client got is ever replaced, and no later token rests on what the new run would have put
  out at an earlier place.

  *How it is proved.* The decode rule's own proof speaks of one chain of steps for a request.
  It is applied to a run in which the new steps stand after the old ones (`stitched`), and
  what it gives there holds of the real runs (`lemma_resumed_client_output`). No rule has a case for it.

  *When it is refused, with nothing changed:* an output of the request is in flight; it has
  no token yet, and then it can begin anew by the root that it has; it is over; or the decode
  rule does not feed a step its token from the host, or takes its first output from another
  step than that of the last prompt token (`may_resume`). Block refinement is such a rule.
  So too where the session has stopped; the name is another session's, or the root is that of an
  older run; an output of the request is no single token in the input's form, for then the engine
  keeps none of them; the rule would go on from another step than the last one that the request
  kept; or the engine or a store of the library has no place for the new run.
  A batched request of an earlier run is refused once a newer one began.

  *Not claimed:* that the tokens after the break are those that the first run would have
  given. They can differ in the last bits, as between any two runs. Nor whom the scheduler
  preempts, nor when that request continues.

  In each run the engine takes in the last prompt batch token once (`Why::InputAlreadyComplete`), and it
  gives up a cell of an active request only where no later step reads it, behind the window
  of a store.
  Owners: `coral-runtime-execution` for what a run takes in, `coral-runtime-session` for the runs of a request.
- **Integer facts carried between plans** (`int_carry_ok`): a later record's
  integer entry facts must be an earlier record's exit facts, word for word,
  under equal arguments. The plan half is checked: the verifier refuses a
  deployment in which an integer entry fact of some plan is not an exit fact
  of every plan (`check_entries_carried`, which gives the core's
  `entry_facts_at_exits`). That neighbouring records agree on the parameters
  and buffers each such fact names (`neighbour_args_agree`) is proved from the
  session's homes, checked at open (`lemma_session_neighbour_args`). The two
  together give `int_carry_next` (`lemma_carry_next_from_plans`). That
  each record's arguments stand over the homes from the verified startup (`records_placed`,
  `ranges_from_open`) is part of the session's invariant.
- **A step's position and its sampling settings.** Every leaf that a request's step
  has, other than its input token, holds the step rule's value at the step's place, for
  that request (`leaves_ok`). It is proved of the session's runs. The claim also says
  that the request table holds what each client submitted (`table_asked`), and that
  each step which gave an output is the own step of a request in it (`outputs_owned`).
- Which requests are admitted: only those that name the session's step rule,
  that the rule admits, whose input the graph takes in, and whose steps fit the
  deployment's places. That each such request is admitted is not claimed: the
  session may have no room, and a step rule may refuse more than it states.
  This is proved up to the call that plain code takes the answer by: a stream
  that `PendingAnswer::take` gives was made by this session's own emitter, for a
  request with the same content, the session serves that request
  (`answer_ok`), nobody else holds the stream, nothing was read from it, and it
  has not ended. Of two clients that ask for
  exactly the same, no statement says which gets which stream. The running
  session makes its queue over its own rule, terms and emitter, and only it empties
  that queue. Not claimed: that a request is answered. Between asking and taking, plain
  code sleeps and wakes the client, so it may leave one waiting, or drop an
  answer without giving it up, and then its request runs on unread. That the
  server passes each taken stream to the right connection is audited, as below.
  Owner: `coral-runtime-execution`.
- That every delivered step belongs to the request it is delivered to
  (`steps_owned`), and came from a finished record (`delivered_upto`), is what
  the release claim's sentence about a client's tokens rests on. The session's delivery side
  proves both of its own history (`Delivery::lemma_delivered`), since only collected records give outputs.
- What one client's stream gets is proved one layer down, in
  `coral-runtime-output-streams`'s emitter. `theorem_e2e` does not say it; `CheckedExecution::serves_stream` does, of each stream that the running session made (`stream_reads_sent_chunks`). The emitter and the stream are
  never in one thread's hands, so it is said of the stream's lasting record of
  what it read (`Stream::lasting_facts`), taken at any time, against the emitter at any
  later moment between its calls. The record also holds the request's entry
  in the emitter's own list of admitted requests, so a stream that names the
  emitter is one it made, whatever it admitted or ended since
  (`Emitter::lemma_made`). For each such stream, for request `q`, with `h` the emitter's delivery history (the one that the session's trace tells
  of):
  - the stream carries the input admission fixed for `q`;
  - the chunks it has read are a prefix of `q`'s chunks of the log: in order,
    none dropped, none repeated, none of another request (`Emitter::streams_ok`);
  - it reads at most one end, and nothing after it (`Stream::read`);
  - once it has read its end, it has read all of `q`'s chunks. The end is
    `Done` exactly when `h` ends `q` as done (`Emitter::lemma_done`); `Fault`,
    `Cancelled`, `Shutdown` and `Unserved` each say `q` is not done.

  It says nothing about progress: a stream that yields nothing, or a request
  that never gets its end, meets it. So it may not be read as "every request
  is answered". A client that leaves early has read a prefix and no end; its
  request ends `Cancelled`, unless it had already ended. A push refused for
  room would end the request as `Fault`, but the emitter reserves a place in
  the request's queue before it runs a plan invocation for it (`Emitter::reserve`), so a
  slow reader delays only its own request, and the frontend's write timeout
  ends one that never reads as `Cancelled`. `Emitter::lemma_client_claim` joins
  these, for each stream the emitter made, to what the session's trace
  tells of it. `RunningSession::claim_for_stream` in `coral-runtime-serving` hands it on. That the request is the one
  this client sent, and that what it read is its answer, is said from the release claim ("What one
  client's answer is" in [What is delivered to a client](05j-what-is-delivered-to-a-client.md)). That
  no two streams share a request holds by construction and is not stated.
  Owner: `coral-runtime-execution`. Trusted,
  audited code, not proved: the server (`server/command`), the serving loop
  (`server/worker`) and the OpenAI frontend (`coral-frontend-openai`) give each connection the stream of its
  own request, and write each item once, in the order read, then stop after
  the end.
- `request_dependencies_and_leaves_valid` is proved under its own premise set (`e2e_request_dependencies`: a well-formed
  run, the request table with the other leaves, the rule's check). The table
  refuses a run in which a request's prompt holds a step that took its token in
  on the device, over the rule's feed edge, and that nobody has read (the claim asks it of the run as it is read, `seen_read`), or in which one of the request's
  own steps took it from a step that is neither the request's nor padding. The
  rule's check takes a rule with a feed edge. One target that Coral serves has one,
  `tpu-v6e`. It serves with two steps under way: a step that is sent while the one before it is
  still out takes its token on the chips, and the host reads that token one record later. The
  session then learns it, before it delivers it (`learn_token`): the step's text is known from
  there on, and a page that ends with it goes to the prefix cache like any other, so a later turn
  finds the answer again (tested in `tests/plans/tests/tiny/fed_chats.rs`). A page whose last token
  the session has not learned never enters the cache. If the session cannot learn
  one, its request goes on, and its later pages are not found again. That learning keeps what the session
  knows of its steps right is proved: what it learned was read, and is that very token
  (`learned_was_read`). Following the graph's reads back from any step of a
  request, every value read is of the request's own steps, or of a
  shared prefix step that took the request's own tokens, at a node no request's
  settings reach, or of padding, or of the load step; every leaf read is a
  padding zero, a weight, the request's item at that place, the step rule's
  leaf value for the request, or a token the engine fed at one of the request's
  own steps (`request_dependencies_and_leaves_valid`). This is about which values are read, not about what
  a value would have been. It
  leaves out one thing: that a token the engine feeds back is the request's own output
  of the step before. Of the steps that a client's tokens come from the release claim adds it, on no
  condition: each goes on from the output of the step before it (`chain_ok`, `goes_on`). Of a step that is
  neither of the prompt nor after a client output token, nothing is said of the token it was fed. A rule that tries draft tokens refuses
  some of its steps, and one of these may have been fed a wrong draft token. A right draft token may be thrown away
  too: that costs time, never a wrong token. A rule of several steps a record opens only if the
  host feeds each of them its token (`width_opens`). A draft token is asked for its range before a
  record takes it: one that is no token of the rule is left out with all after it, and a
  record that names one is refused. "The request's item" and "the rule's value for the
  request" mean the table's, and the claim says that the table is what the clients
  asked (`table_asked`). The batched request's premises, the request map and the other
  leaves, are proved of the session's runs.
- **What the claim in the core says of a client's tokens.** `release_claim`
  (`core/spec/src/serving/session.rs`, `core/spec/src/claim.rs`) is what a server is to show for every token before it
  sends it. It names no engine and no plugin: it is said of a record of what a session
  did (`SessionTrace`). It is proved of the running session's record
  (`CheckedExecution::serves`), and the gate asks it of each token. The record is what the session
  notes of itself, and what it notes of the world
  equals what the trusted records of every GPU and every host hold at that moment: the
  logs, the captured graphs, the memory given, the host's work and the groups
  (`CheckedExecution::world`, which the gate asks for too). That a driver writes those
  records down truthfully is assumed, in the trust assumptions. The session's record names the
  digests of published files. Of the running session the claim
  is proved for any such names, since `release_claim` reads none of these digests. So
  that proof alone does not say which files they are. The session's gate does: its seal
  names the files that the session was opened from (`opened_for`, `pins_are`).
  What follows from it for one client, said over the reference model and this client's request
  alone, is `one_client`, and `RunningSession::answers` says it of the server's own session ("What one client's answer is"
  in [What is delivered to a client](05j-what-is-delivered-to-a-client.md)).

  What stands beside the claim, since it names no file, no list and no engine:
  - that the weights are those of the checkpoint's files (`weights_of_files`, of `CheckedExecution::serves`).
    The seal's maker asks it too, of the files that the seal names (`OpenSeal::of`);
  - which declarations stand behind the kernels. The claim says that each call is a launch of a record's plan (`calls_ok`), and that the contract of each unit, but those whose launches are all the host's, is among
    those that the verified startup names as declared (`contracts_declared`). So each call that a GPU was given is of a declared contract (`theorem_calls_declared`, `core/theorems/src/execution/sent_declared.rs`). That this set is made of the target's own
    declarations and of the copies of the checked form (`declared_by`) is what the verified startup promises;
  - that the session's communicator tokens are those of the GPUs' own handles. A token only ends a
    communicator; no launch takes one. Each call of the
    session ensures it beside the release claim (`tokens_held`, in `all_claimed`).
    The claim says of the handles that they are whole groups (`handles_cover_collectives`) and that
    none stands for a GPU that another one stands for (`device_handles_distinct`), and of each collective
    in a GPU's log that this GPU joined its communicator, at that rank and that size
    (`calls_joined`). Of the calls in a host's log it says nothing;
  - what a client read. The claim takes what was delivered and submitted from the record. That the record has
    this client's own question, and tells it what its stream read, is said on no condition, of a stream
    held beside its session (`CheckedExecution::claim_for_stream`) and of a stream alone, by its note
    (`RunningSession::answers_read`). That what it read is the answer to the question stands under the
    claim's conditions.

  Two things about the groups the claim does not say. That every GPU of the deployment has a
  handle is checked at the verified startup; a GPU without one would have no log, so no call of it
  is claimed. When a GPU joined is not said: the record of a join has no place in the log.
  The backend refuses a collective on a communicator that its handle has not joined.

  Each call that a GPU was sent is a launch of some submitted record's plan (`calls_ok`).
  `release_claim` says on no condition, and of any memory, that no unit
  that computes (its contract has a body) has an item that its record does not list
  (`computed_items_listed`). The count of its items has a value, from zero to the number of listed
  steps. Items whose keys read no word of memory are listed steps one behind the other, from the
  one that the first item's key names. So a unit may have a part of the listed items, as each of
  several GPUs does, and the claim does not say that the units of a record have every item between
  them: an item that nobody computed and somebody reads is refused by the plan verifier. An
  item whose key is `x`, one of the listed items, is the `x`-th listed step. And an item that
  has a name names a listed step. Which items a record picks for its outputs is a word of
  memory. A pick whose word is missing or points past the listed items names nothing, so a
  miss of that item excuses no client's token. That a pick reads the right word is a premise
  inside the proof, which the claim does not give out. Not said either: anything about the items
  of a unit without a body, such as a copy, and that a host's unit ran with the arguments of
  its record.

  The claim does not say that every step that the server ran is in the graph of steps that the
  record shows, nor, on any condition, that every step that a record lists was computed. Under its
  conditions it says that each call of every record that was read ran to its end (`calls_ran`).

  Of the steps that the records do list, `release_claim` says two things on no condition.
  The graph of steps is that of the submitted records (`steps_in_graph`): each step that a
  record lists or names is in it, a record lists each of its steps but padding, and no step
  is listed by two records. In which order the records take the steps, and that a record
  names no later record's step, it does not say. And no request is missing from the table
  (`outputs_owned`): each step of the graph that gave an output is the own step of a table
  request that began no later, and each table request was submitted by a client (`table_asked`,
  of the whole table). Until a step's record is collected, its owner in the table may still be
  another request that was submitted: whose values a step read is said of the collected records
  alone (`reads_own`). No token of such a step was delivered to a client, since each client output token is of an
  output that a collected record gave (`client_output_valid_in_trace`).

  **No two clients are delivered tokens of one step.** `release_claim` says it on no condition: no step is the own step of
  two requests of the table (`owned_once`), and each output of a step is written down once
  (`emitted_once`). So a server cannot compute one batch token and give its token, or a token that it made
  up for it, to a thousand clients: the tokens of each client come from steps of its own, and
  each of those steps has one output token. A step that computed a prefix shared by several requests is the own
  step of one of them at most. That a GPU computed the token, and at which batch index, these two lines do not
  say.

  So the claim asks that a decode rule's output steps are of other stages than its input
  steps before the last batch token (`stages_apart`). A decode rule whose input steps run in the
  stage of its outputs is refused at the verified startup (`RuleRefusal::OneStage`). A token rule
  takes its stages from the deployment's row; no model in the tree writes a row with one
  stage.

  `release_claim` also says, on no condition, whose tokens the record says were delivered
  to each client.
  They are tokens of the outputs of one chain of its request's own steps, in the graph of
  steps that the session submitted. (Of a request that was set aside and run again, of one
  chain for each run of its text that gave a token: `segments_ok`. A later run has the same
  prompt and the same seed, takes in the tokens that the client has, each as the client got
  it, and gives the ones after them; none of them is computed from what it put out itself at
  the place of an earlier token; and its number is of one request alone and no client submitted it.
  Then the tokens before and after the break need not come from the same numbers. That the run
  before had ended when a later one began is not said. A decode rule whose steps read the output
  before them in the graph, as block refinement does, cannot go on after tokens that were delivered:
  it could begin anew only before its first output.) Each step of the chain follows the one before it, and
  under a decode rule that feeds tokens it was fed the output of that step (`chain_ok`).
  A later step is of the stage that the rule goes on with, and on each edge that the rule
  keeps it has the parent of the step before it (`goes_on`). So each later round of block
  refinement comes after the same prompt as the first one, and not a part of it.
  What the graph lets the chain read is of the chain itself, of the request's input chain
  (whose first steps another request with the same beginning may share), of a step that holds
  an auxiliary input of the request, such as a picture, padding, or
  weights (`output_chain_reads_own_only`). Another request with the same picture may share the step that holds it.
  What they share is what was computed from the same input: such a step reads that input and the weights,
  and nothing of either request's text. A decode rule that tries draft tokens refuses some of the
  request's own steps. So in that graph no client output token rests on a refused draft token, nor on a
  cell that a refused step wrote. That is said of the graph and not of the memory: that a
  GPU read what the graph names and nothing else holds only if what we assume of the
  devices and the host holds, and what serving says of the values needs `device_ok` too.
  Of a step whose token was delivered to nobody, this claim does not say which token it was
  fed. That by the graph of steps no request reads another's values, but in the steps that they may
  share (of a common beginning, and those that hold an auxiliary input of the same value), it says of every step,
  delivered or not, of all requests of a decode rule at once, and on no condition (`reads_own`,
  `request_dependencies_and_leaves_valid`). That a GPU read what the graph names, and nothing else, rests on what we
  assume of the devices and the host.

  **Each request was computed after its whole prompt.** `release_claim` says it on no
  condition, of each request that has begun, delivered or not (`inputs_whole`). In the graph of steps the
  request has one input step for each token of its prompt, in order, and the token that this
  step reads is the client's. None of these steps is padding, whose values are zeros. The
  first output step follows the prompt and no other output. The tokens of a prefix that
  another request had computed already are counted in: their steps are that request's. A step of its answer may be one of
  them, also if it took its token on the GPU, once the host has read that token; it then is the very token that the first
  client was given, if it was given it (`theorem_shared_step_on_the_token_given`), and it came from the step before, of the same request
  (`fed_by_own_steps`). That a GPU computed these steps, and on those tokens, is not said here: the line on values says it, under the claim's
  conditions. What this asks less than before stands in [what is not claimed](05g-what-is-not-claimed.md).

  It says on no condition too that each step reads the weights that the load made: the graph
  begins with the load's step, and every later step has it as the one that it takes the
  weights from (`steps_read_loaded_weights`). That the load ended, and that a GPU holds what the files say, is
  not said here. And the arguments of every record are right, also of a record whose results nobody read yet
  (`invocations_args_ok`): each number is in its plan's range, no two allocations of a plan share a byte, and
  each buffer of a GPU lies in memory that was given for it.

  The claim says, on no condition, that the server sent the work whose results it gave out.
  Each record up to the last one read was sent whole: every launch of its plan on a GPU is on
  that GPU's log, by itself or as one of a replayed graph (`invocations_sent`). The log says what
  the GPU was asked to do, not that the call succeeded or did all of it. Nothing is said of a
  host's own part of a record, nor of a record after the last one read, which may be in
  flight or have failed before its launches were all logged.

  Each output that was written down came back through a host read of its own record, one that
  stands alone in the host's log. The record lists the output's step, its plan hands the
  output's node to the host, and the read returned a range that lies in a buffer which the
  plan names for that node and that has every byte the plan names (`emissions_read_back`). And
  each output's step has an item of its own there: by one exit fact a record gives out no more
  steps than the fact counts items at the record's own arguments, which are those of the calls
  that the GPUs were given, and no two of these items share a byte, be they items of one exit
  fact or of two (`emissions_apart`).

  This counts steps. Two clients' tokens come from different steps, and each step has one
  output token (`owned_once`, `emitted_once`, above). So of one record, a thousand clients that
  were each delivered a token of it need a thousand items that came back.

  Nor is it said that an item is the item of that very step. A record serves several requests at
  once, and one read copies the outputs of them all to the host, so a client's token may still be from
  another request's item, or several steps of one request may take items of one record. Two
  nodes that share a host buffer are read together. Nor does it say that the token is what the
  returned bytes hold, that the read came after the copy that copies the GPU's bytes, or that
  a GPU computed them. Under the claim's conditions some valuation explains the run, and a
  client output token that rests on no fault and no miss is that valuation's, at a step of the client's
  own request: so it is right by the model.
- What sealing checks about a decode rule is a premise of the step rule's
  claim (`rule_checked`), and a lemma (`lemma_rule_checked`) gives it from the
  plan verifier's facts. The session calls that lemma when it opens, so the
  fact holds of the deployment and rule of every opened session
  (`VerifiedStartup::premises`). The same holds of
  the other premises that are fixed when a session opens: the seal, the policy
  environment, the lengths, the checkpoint and the first record's integer facts. The
session keeps the facts of its creation, and each of its runs has the opened deployment, meaning
  and weights and starts with the checked load plan (`lemma_session_keeps`).
- **A step that takes its token on the GPU.** The claim reads the run as if the host had fed each token that it has read since
  (`seen_read`), and says three things for it: every decode rule of the server takes its tokens at one place (`one_word_place`); a
  token taken on the GPU and the same token from the host give one value there (`fed_tokens_join`); and one explanation covers
  every value that came back of the run read so (`serve_holds_as_read`). The core's theorem (`theorem_release`) asks an engine for
  the first two and for the facts of the feed (`feed_facts`). The session gives all of them itself, in the one place that calls
  the theorem (`theorem_claim`), from its own invariant and from what its opening checked. No caller is asked for one.

  | What the theorem asks | Who proves it, in the session | From what |
  | --- | --- | --- |
  | `one_word_place` | `lemma_place_here` | a session has one decode rule, and its links fit the graph; the opening checks both |
  | `join_right` | `lemma_join_right_here` | the decode rule's own law of the node where the token goes in (`StepRule::lemma_join_either`) |
  | `join_apart`, `sources_promised` and `sources_apart`, of `feed_facts` | `lemma_feed_facts_here` | the opening checks the plans in running code (`check_fed_token`): besides that node nothing in a program reads the token, and a program that gives tokens leaves one number for each and stores it in one place. A plan that fails is refused, and the refusal names what failed |
  | `one_feed`, `leaf_filled` and `reads_backed`, of `feed_facts` | `lemma_feed_facts_here` | the session's own record of what each step was given and of what the host read |

  For a decode rule without a feed edge these ask nothing.
- Each decode rule writes its cut: how the outputs become what is delivered to a client. The release claim
  uses the cut (`ClaimRule`), so a cut that allows anything would make that part of it empty. Each rule's
  cut needs Core's read and refused logs (a wrong token,
  a stop too early, tokens past a stop or the budget, wrong sampling settings).
  Owners: each decode plugin.
- Two small finished runs meet every premise of the core's serving theorem
  (`theorem_serve`) and of its physical safety theorem
  (`theorem_physical_safety`) at once, each with its own hand-written plans, both on
  2 GPUs. One is in `coral-witness-two-gpus`
  (`lemma_run_e2e_sets`); the other, in which one request's values overflow, is
  in `coral-witness-miniature` (`witness_e2e_parts`). In both, every two
  operations of different records are ordered, so neither tests the rule that
  unordered operations of different records do not conflict (`unordered_invocations_disjoint`).
  Neither replays a captured graph.
- The run of `coral-witness-two-gpus` also meets every premise of `theorem_e2e` at
  once, if plan data, model data and a checkpoint file with the right values exist
  (the next paragraph). That they exist is not shown, so for `request_dependencies_and_leaves_valid`
  (`e2e_request_dependencies`) and the checkpoint (`weights_loaded`) this
  run alone does not settle it. For a running session the engine's proof gives these
  two sets, for each run in which the ten assumptions of the claim hold. The
  one-GPU example below has such a run, of a session of which the claim itself is
  proved. Of the plans that the builder makes, one is shown to have such a run: that of the
  smallest token model, which has no layer (`built` on the page of the example runs). That a real session of
  it reaches the state in question rests on one premise that a test sees and nothing proves: the
  bytes of a record's inputs at which no value stands are 0 (`zeros_between`). For the builder's
  plan with one layer each session is shown to have such a run until it reads its first answer. For the served plans of Llama on one H100 and on one MI210,
  each session is shown to have one also after it has told its clients tokens, until a page comes back to it from the host's memory, as long as each word that it read for a request is a token of the
  vocabulary (`check_deployment`, the end of that page). For any other plan of the builder no run is shown to meet these premise sets, so there a conclusion about a run could be empty.
