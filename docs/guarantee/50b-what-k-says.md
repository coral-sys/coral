**What K says.**

- **Bytes.** Given the contract's integer facts, a call reads and writes only
  the bytes its contract names, whatever numbers stand in the memory that it is
  given. Numbers that its own launches leave for each other are the next point.
- **Numbers that one launch leaves for the next.** Some contracts have several
  launches, and a later one makes an address of a whole number that an earlier one
  left in scratch. Where no clause gives that number a range, the later launch
  keeps to its bytes only because the earlier one left a number in range. That it
  does is part of K: trusted, and stated by no clause. Nothing else writes the
  number in between: another call that writes there runs before all of this one or
  after all of it (`hb_forward`, `unordered_ops_apart_before`).
  A test could see such a number out of range only by what the whole contract then does. The served contracts with such numbers,
  all on the H100:
  - FlashAttention-3: `fa3` and `fa3_split` for Llama 3.1 8B, `fa3_split` and
    `flash_rows` for Qwen3.6 on FP8 weights, `flash_rows` for it on 16-bit weights,
    `fa3_split_from` for the draft model beside it, which is `fa3_split` with a first token for each request,
    `latent_split` and `latent_rows_long` for DeepSeek-V2-Lite. The launch `prepare`
    leaves how many batch tokens each request has, how many of its heads go together, in all but
    `fa3` how many parts it has, and a counter of the work given out. The attention
    finds its cached positions by them, and in `fa3_split` and `latent_rows_long` the join its parts. For `latent_split`, and
    in `fa3_split` with FP8 weights and `fa3_split_from`, the launch `prepare` is a contract of its own that runs once a step, and all these numbers
    have a stated range there. What its attention leaves for the join is the counter alone,
    which the join puts back to 0.
    In `latent_rows_long` a launch of this project's own (`latent_sides`) goes first. It leaves for each request how many of its cached positions
    go to the one attention and how many to the other, where the keys that are multiplied out for it begin and how many
    they are, and which places of theirs hold a key. Two more launches of this project's own, vLLM's experts' product and the second attention find
    their places by these numbers.
  - Experts in vLLM's order: `folded_sorted_experts` for Qwen3.6,
    `folded_sorted_experts_fp8` and `folded_many_experts_fp8` for it on FP8 weights, `halved_sorted_experts_live`
    and `halved_wide_experts_live` for DeepSeek-V2-Lite. The count leaves the place where each expert's entries begin,
    and the sort writes there without a look at it. The two products find their cached positions and
    weights by what these two leave. A choice that names no expert is passed over by
    the count and the sort themselves. `experts_in_two_fp8`, for Qwen3.6 on FP8 weights with draft tokens in steps of 8,192 rows and more, states the
    range of each of these numbers. That an entry stands at one place alone, in a part of its own expert, and that the places in use stand
    first in a part, it does not state: the sort is trusted for it, and the two kernels of this project need it for right values, not for their addresses.
  - DeepSeek-V4's index, `index_choice` and `index_choice_many` (`h100-deepseek4-drafts` alone). vLLM's choice leaves the places of the best scores of a row,
    and a launch of this project's own reads each of these scores again at its place, and turns the place into the
    number of an entry. By its source (`v4_part_entries.cu`) it first holds each place against the number of entries that the row
    has, and reads no score for one that is none of them. So here the address does not rest on what vLLM's choice left.
  - The comparison of the experts that four GPUs chose, `lists_alike` for eight layers at once and `one_list_alike` for one (`h100-deepseek4-drafts` alone).
    The first launch lays a GPU's lists side by side, a gather sends them, and the last one compares the numbers. By its source (`v4_lists_unlike.cu`)
    it makes no address of any of them.
  - Qwen3.6's convolution over draft tokens, `conv_drafts_step` (`h100-qwen36-fp8-mtp` alone). A launch
    of this project's own lays each request's inputs into a window in scratch. It leaves in which part of the window
    they stand and at which input they begin, and vLLM's kernel finds them by these two numbers.
  - Its gated delta rule over draft tokens, `gated_delta_drafts_step`, and beside a prompt
    `gated_delta_drafts_and_runs` (the same target). A launch of this project's own leaves for each request how many
    places its row of a table has, and in the first of the two the table itself (next point). vLLM's kernel finds the
    state that a request starts from by that number. The contract says what the number is once its launches are over;
    the launch that reads it does not ask for it.
  - vLLM's pick of a draft token, `first_largest` (the same target). The first launch leaves for each part of a row
    where its largest number stands, and the second gives one of these out as the draft token. By its source
    (`greedy_argmax.py`) it makes no address of it.

  The MI210's contracts, for Llama 3.1 8B and Gemma 3 27B, keep no such number: two of them,
  `mixed_kv` and `mixed_ck`, leave whole numbers in scratch, and they state their range. Where a contract does so, as `folded_experts` does of its
  choices too, that the launch which writes them keeps it is an exit fact, trusted with the rest of K. One thing `mixed_ck` does not
  state: that the length which AMD's attention is told for a text ends with a page, without which it would read places that the text
  has not written. The small kernel before it sees to that, and AMD's entry looks at it once more and writes nothing where it is not so.
  DeepSeek-V4's experts, `sorted_fp4_experts`, state
  a range for each number that their count and their sort leave, and each launch that is given one asks for it. The sort counts on from the
  place where an expert's entries begin. That there is room for all of them behind a place in range is the count's work, trusted
  with K and said by no clause. V4's attention does so too: `window_attention` for each processor's share of the work, `prompt_entries.once`
  and `prompt_chosen` for where a request's pages begin among those that are unpacked and for the places in the lists.
  The kernels inside the vendors' libraries (cuBLASLt, hipBLASLt, NCCL, RCCL) were not read
  for such addresses; the calls hand them numbers to calculate with, and no table of places.
- **A value on several GPUs that none sends to another.** A kernel of one GPU reads that GPU alone, so a contract may
  promise it a value of another GPU's words only behind a launch of both that brings them. A test asks this of every kernel of
  both cards before a change to a contract is merged, each variant at one size. No start asks it. The test names the one
  exception, `router_on_each` (`h100-deepseek4-drafts` alone): each of four GPUs chooses the experts from its own copy
  of the scores, and the contract says that all four store the choice by GPU 0's. That the four choose alike is believed. What is
  checked of it: a step compares the four lists of every layer, and no token of it goes out unless they are the same
  ([its page](05k-target-h100-deepseek4-drafts.md)).
- **Cached positions of a store that one launch lists for another.** A launch may find
  its cached positions of a store in a table that an earlier launch of the same contract made from
  the plan's own tables. The contract names the cached positions by the plan's tables. An exit fact
  of the earlier launch says which cached positions the made table holds. It is part of K, not
  proved. Three models' served contracts
  have such a launch. DeepSeek-V4's attention finds its cached positions so, those of the window and the entries
  that it reads ([its page](05k-target-h100-deepseek4-drafts.md)). The second is Qwen3.6's gated delta rule over draft tokens, `gated_delta_drafts_step`
  (`h100-qwen36-fp8-mtp` alone). A launch of this project's own writes for each request the four cached positions of the store that
  take its new states and the one that it starts from into a table in scratch, and vLLM's kernel reads and writes the
  states where that table says. In a step that also takes a prompt the host makes the table, and its
  words are asked of each record.
  A third is the attention of the draft head of `mi210-drafter`, Llama 3.1 8B on two MI210s (`split_kv_last`). A small kernel of
  this project lists the pages of each request's last 2,048 positions, from its first row on, and AMD's pair reads by that
  list. The pair is also given the step's own table and the first rows, in two arguments that its build never uses:
  `rswa_prefix_lens_ptr` (`USE_R_SWA = false`) and `output_ptr` (`IS_3D = true`), by vLLM's source. In the
  machine text of both builds the first is not loaded, and the second is loaded once and written over before any use. So the plan verifier finds every table by which the reads are said, and startup
  finds the first rows beside the page table. Neither shows that the pair goes by them. What does is the exit fact of the
  small kernel, which the pair asks for: the list names the step's own pages, and none in front of the first row.
- **How many cached positions of a store a call reads, counted by an earlier call.** A model may keep a
  value once for a block of k places. A batch token of a step then reads one stored cached position for each block
  that is closed at its own place, and how many those are is a whole number that a kernel of an
  earlier unit of the same step works out. That kernel's contract says that the number is
  (own place + 1) / k, rounded down. It is part of K: trusted, not proved. The plan
  verifier asks that the call which reads has these facts when it starts, that nothing wrote over
  the number in between, and that no key, no pin and no
  count of another kind reads it.
  **So that such a call reads no other request's memory rests on the counting kernel.** With a
  number that is too large, a call that otherwise keeps to its contract's addresses stays among
  the pages in its own request's row of the page table. But after the request's own pages that
  row still has numbers of older pages, and one of them may be a page that another request has
  now. The last page of its own may also hold cached positions that an earlier request left. The number's
  facts are then false, and K promises nothing about the call. Which steps the graph names as a
  step's inputs, which tokens each client got and the calls as they were submitted do not rest on
  it. That a kernel really read what the graph names does, as it rests on `device_safe` for every
  other read. No trust assumption is added. *Proved* (`lemma_live_writes`,
  `runtime/session/src/execution_state/proved/live_writes.rs`): where every trusted fact
  held, each such read of a finished record of batch tokens loads cached positions of its own request alone, or of a
  beginning that it shares: the block's last place is below the request's length, and the page is
  one that the request lists. For a place older than the record, the last record before that
  wrote the cached position left the value of the step at that place there: the record that ran the step, or
  one that copied the page back from the host's memory. For a place that the record itself runs, an
  earlier unit of the record stores the step's value at that very address, and that unit or one
  before it computed it, and no unit between the storing one and the reader stores a byte there.
  Of a cached position of an older place that it reads no unit of the record stores a byte. That a unit which
  copies the value got it from the one that computed it is shown of the value alone, by the plan
  verifier's rules on the source of each read. The plan verifier asks that the call reads a cell which
  the plan itself says keeps the value so, in a store that keeps all pages of a request (one that
  lets old pages go cannot be read so), that the plan names an earlier unit which writes there, and
  that none between it and the call may write over that, whatever facts the plan carries. A session
  asks at its creation that this unit writes by the store's own table of cached positions, and that the number
  is counted by the session's own table of lengths. DeepSeek-V4's attention over entries has such a
  read, for blocks of 4 tokens and of 128; no other served contract has.
  A call may also read only the blocks closed before the step, for its own rows of the step go on
  in the call itself (DeepSeek-V4 on the TPU). The end of such a read is said by the lengths and
  the starts of the step's requests, which the record's check compares with the batch, and by no
  kernel's count. The same is proved of it, and none of its places is one that the step itself
  runs. A session asks at its creation that the call says so in its own form: whose the token is,
  where the older blocks end, and which page and row hold a block.
- **A page that a kernel loads whatever its list says.** A kernel may load one fixed page of a
  store for every entry of its list that names none, and throw away what it loads. Its contract
  names that load at a place that no word of memory gives. If a request owned the page, its cached positions
  would be loaded in other requests' calls. So such a store sets its first page aside: no request
  and no kept beginning ever gets it, and no count of what a request can have includes it. A
  session compares the two when it opens. It refuses by name such a load from a cache's buffer
  that ends past what the store sets aside, such a load from any other buffer that may share
  bytes with a cache's, and a page set aside that no plan loads so. What the page holds no theorem says: the driver
  sets all memory of a GPU to 0 before the server has its address (`DriverRuntime::malloc`, tested only). *Proved*
  (`runtime/session/src/execution_state/proved/reserved_pages.rs`), of the finished records that copy
  no page: `lemma_reserved_pages_are_nobodys`, of each such load from a cache's buffer: it meets no cached position in
  a page that a request can have, no finished record lists a page that is set aside, and no
  record up to the load's own stores a cached position of that cache there; and
  `lemma_other_buffer_is_nobodys`, of each such load from any other buffer: it meets no cached position of
  any cache. These are theorems of their own: no other one rests on them. Where a store sets
  nothing aside the first says nothing, for there the verified startup admits no such load. Not asked is a
  plan that copies pages: it names its page by a number of its record, from the store's first
  page to its last, so the check would refuse an honest one. Nor is a load whose page a word of
  memory names: by the one word in its offset (two could cancel each other, so a load of a
  cache's buffer that has more is refused), or, in a cache's buffer, by two guards of its view
  that say together that the word is the number of the cached position loaded. The session accepts such
  guards only if one word then leaves one page and the load stays in that page (`row_named`).
  That a load which goes by a list stays among the pages that the list means is K, trusted and
  not proved: no theorem says that such a cached position is the request's own. Trusted too is that the
  contract names every load of its kernel. No served contract has such a load from a cache's
  buffer, and no served store sets a page aside.
- **A call without a result.** A call may compute no value of the model and leave integer
  facts alone, for later calls to rest on: the kernel that cuts each request's keys into parts
  for FlashAttention-3 (its *schedule*), run once in a step in front of the first layer that
  asks for it. Its facts are then part of K. Of each request that the call has room for, live
  or not: it has from 1 to 32 parts; from 1 to all of its key heads go together; and its number
  of query rows is that of its batch tokens in this step times the query heads of a key head. The counter that
  hands out the work stands at 0. How many parts and heads it picks costs time and is no part of
  the claim, since the attention's contract holds for each such number. The attention leaves the
  counter at 0 for the next layer. DeepSeek-V2-Lite's steps with
  one batch token a request have such a call; Llama 3.1 8B and Qwen3.6 make a schedule in every layer
  that has one. The call and the attention after it each have a declaration of their own.
- **Outputs.** The plan verifier accepts a contract only if it can show that each byte of each
  output is one that some event of the contract may write, at all arguments that the plan
  admits, where each event's integer facts hold when that event starts and no index word of
  the output changes on the way (`outputs_in_writes`). So K never asks for a result in bytes
  that no event may write. That a call writes every byte of its outputs is part of K: the
  check says only that it may. The check can refuse a contract that a kernel could keep.
- **No data race.** What K says at an operation `n` is promised only for runs in which two
  calls that nothing orders, and that had both started before `n` (of a collective: a half of
  it may have), never share a byte that one of them writes (`unordered_ops_apart_before`; at the end of the
  run it is `contracts_apart`). The engine must show this; it is a premise of its own. Before we use what we
  assume of the GPUs, we show no order between two launches of a step that do not meet (`events_meet`),
  on two GPUs or on one, also when one of them names the other: they share no byte that one of
  them writes, so there is nothing to order.
- **Two kernels of a step at one time.** A captured graph may fork, so K is also trusted of a kernel
  while another of the same step runs on the same GPU. Two launches may do so only if neither
  writes a tile (a piece that the plan cuts from an allocation) that the other's contract names,
  neither leaves a fact that the other asks, and they are not two calls of the collective library.
  The plan verifier shows of any two that the plan leaves unordered that they share no byte that one
  of them writes. A vendor's matrix library may keep a state of its own from one call to the next, which no contract
  names. That its calls stay in one order, and that nothing of a graph runs beside a sum over the GPUs, are two rules of the GPU
  backend and not part of the plan's order: its proved code asks them of the order of a graph before it captures it, and
  holds the graph that the driver gives back against that order. The engine promises both too: K is asked only of a run in
  whose replayed graphs no other call of the graph runs beside a collective (`nothing_beside_a_collective`), and no two calls
  of a vendor's library run at one time (`library_calls_in_line`). Both are duties. Which calls are a library's no contract and
  no plan says: the backend marks them in the graph that it records (`RecordedGraph::library`). Its proved code marks all of
  them and no other; that the mark is right for another backend is part of the assumption `record-capture`. The duties are of
  one captured graph: they say nothing of the driver's copies on a second stream, nor of a call sent by itself, which runs in
  the order of its stream. What a card
  has shown, and what it was not asked, stands in the assumption `kernel-contracts`. Not
  claimed: that a kernel which waits for all of its blocks can never wait for ever beside another.
  A second stream of a GPU may carry the driver's copies beside a step (`at_most_two_streams`). What
  cards have shown of that, each with the wait left out or the pages made to overlap as its
  control: on one MI210, copies out and in beside a kernel that writes the pages between them,
  and a kernel and a copy with a wait between them, both ways: no word wrong. On one H100
  (driver 580.196.07) the same, 3,200 runs, no word wrong. The pages lay side by side on one GPU,
  256 bytes and 128 KiB each on the MI210, 18,432 bytes on the H100. It was one card of each kind and a
  test kernel, not a model's step, and the programs are not on main. The waits there are made on
  the GPU. The engine hands work in once the host has seen the earlier end: that this end is true
  is trusted (assumption `device-runs`, `completion_reports_truthful`), and not shown by these runs.
- **Up to a cut.** A call whose integer facts are false may write anywhere. So K speaks of
  the bytes of a call only if it had ended before the first such call started (of every
  call, if there is none), and of the integer facts that a call leaves and of its copies only in
  a run in which every call met its facts.
- **A limit, of collectives only.** When the half of a collective on this GPU has ended
  and the other half still runs, this is said of runs in which no call with a false integer
  fact runs beside that other half: such a call could make it store into this GPU's memory.
  The formula cannot ask it, since it is used to prove that fact, and the trace does not say
  which half made an access. It goes when an access names the GPU that made it.
- **Which collectives.** K is said of logs written by our wrapper, which hands over only an
  all-reduce sum or an all-gather of at least one element, so no half ends before all
  have started unless an abort ends it.
- **What a finished call leaves.** The integer facts that its contract states, and exact copies
  ("Copies", below). With the bytes above, that is all that `device_ok` says (`meets_frame`,
  `core/spec/src/execution/kernel_contract.rs`).
- **Nothing of a computed result.** K does not say that one is right. An item is the part of a
  call that computes one step's result, for example one token's row. It *faulted* if an input is
  missing or not finite, or if a result it stored is not finite. It *missed* if it did not fault,
  the copies of each input agree, and its result is not acceptable by the measure taken (`fits`).
  The claim about values says nothing of a token computed from an item that faulted or missed.
  A contract that put two parts of one value on the same bytes would leave no right result
  to store; the plan verifier refuses it (`value_cells_apart`).
- **Expected, and no part of K: right results for ordinary numbers.** We expect that an item whose
  inputs and stored results are all finite has an acceptable result, for ordinary numbers alone. No premise
  states it, no proof uses it, and nothing in the server checks it.
  What it asks, and that ordinary text can break it in the MI210's attention, is
  said in one place, with what is known of overflow ("That a token has no miss
  behind it is expected, for ordinary numbers" and "An overflow hidden in a
  kernel", [What is claimed](05i-wrong-numbers.md)). How large an attention score may be:
  No prompt gives Llama 3.1 8B a scaled attention score above 14,876 in size
  (`tests/plans/tests/llama/attention_scores.rs` calculates it from the pinned
  weights; it assumes that the norm, the projections and the rotation keep to what the
  tests allow, and ROPE-T). In a trial on one MI210 (job 629287) each
  attention kernel that Llama's plans launch was within one unit in the last place and `2^-8` of its row's largest
  exact number at a score of 16,384, at most 0.56 of that, and the first was outside at 32,768. That was one
  input for each kernel and size: a measurement, no proof. The rule of the tests, which goes with the
  terms that attention sums, was not measured there.
  For Gemma 3 27B's text the largest score is 1,872, by the same calculation with its own weights
  (`tests/plans/tests/gemma3/attention_scores.rs`); its queries and keys are normalized
  first. How large a score its attention kernels bear was not measured. For the picture part, whose queries and keys are not normalized, neither was calculated. For another model none of
  these numbers says anything.
  *On an H100* FlashAttention-3 computes Llama's attention, DeepSeek-V2-Lite's and, for prompts, Qwen3.6's. It rounds a
  row's largest scaled score and then subtracts it in one fused step, so its weights are off by more
  the larger the scores are. A program of ours measured this on one H100 (25 December 2026), with keys that are equal, a few last bits apart, apart from tile to tile, one ahead of
  the others, and at random near real ones, one draw for each kind and size. Our objects and vLLM's own gave the same bits.
  - Heads of 128, Llama's build for prompts: within the same distance up to a scaled score of `2^16` in every kind, at most 0.58 of
    it. First outside at `2^18`, with the keys at random, in 4 of 1,024 heads, and there within twice that distance.
    The build that cuts a request's keys into parts, for steps of a token a request, was not asked by this program.
  - Heads of 256, Qwen3.6's build with two splits a request where our plans tell one: the same, up to `2^16` in every kind and first
    outside at `2^18` with the keys at random.
  - At `2^32` more than half of the heads are wrong in every kind but the random one, which was not asked there.
  There it stores a row of 0, which is finite and wrong and which nobody sees, or no number. **We expect right results of this kernel up to a score of 16,384 with heads of 128 and 16,256 with heads of 256; from `2^18` on they were not all right.** No check at
  the start keeps a prompt below them; what does is the calculation from the model's weights.
  The largest score of a served model is on its target's page. Llama's, 14,876, has room for a tenth more on the H100 (on the TPU its attention breaks from 32,768 on, by reading: [its page](05k-target-tpu.md)), and a test holds it to the number that stands in the kernel's crate.
- **Where buffers lie, and what a launch finds.** K assumes that what a kernel does depends on each buffer's address only modulo 256. The SIMT
  backend refuses a device allocation that starts anywhere but at a multiple of 256, and the plan verifier refuses a plan that places a device buffer at
  another offset (`check_aligned`). It assumes too that no kernel computes from what an earlier launch left in registers or in the memory that a
  group of threads shares on the GPU.
- **Finite results are not promised.** K does not say that finite inputs give finite
  results. That a kernel gives them on ordinary inputs is not claimed.
- **Neighbours.** What another item of the call reads excuses no finite wrong result:
  if a NaN in one request's item made another request's item finite and wrong, that item missed. That
  it does not make that item a NaN too is not promised, and one case is known,
  within a request: a cached value that is not finite can make an earlier batch token of the
  same attention call fault, though that batch token's own inputs are finite
  ("Finite results are not promised", [What is claimed](05i-wrong-numbers.md)).
  If such a cached position's pages are shared as a prefix, or a recurrent state after it stays for
  a later request with the same beginning, another request reads them and can end as a fault too.
  A second case is known, of kernels that only a model with recurrent states launches: the gated delta rule
  for several batch tokens of a request (FlashInfer's `delta_rule_sm90.py`; on the MI210 vLLM's `wy_fast.py` and `chunk_o.py`, which no server serves) takes them in chunks of 64 and multiplies a later batch token's numbers by 0 for an earlier one, so a number that is not
  finite can make the batch tokens before it in its chunk fault.
- **Copies.** A copy of finite numbers is exact, also in an item that faulted. This is
  asked of every copy of the run, the KV cache write and the all-gather among them: if one changes a
  finite number, the claim about values says nothing of the whole run.
  The copies that served contracts state hand on bf16, but for DeepSeek-V4's: its messages of choices and of words hand on whole numbers.
- **Accuracy.** No part of K. What counts as a miss goes by the measure taken. For an operation that rounds the library
  names no bound (`acceptable`, `graph/ir/src/plugin/op.rs`), and a test of a kernel goes by one rule
  (`tools/coral-oracle/src/policy/mod.rs`); "What is claimed" says when a correct kernel can
  miss it. A copy or a choice has no such allowance; the sampler's cuts have the band stated there.
- **Chains and collectives.** A contract may cover several launches in order,
  such as split attention and its reduction. Its items are then those of
  the chain as a whole. A collective is one event with one launch for each rank. A call on
  two ranks may read two copies of one input. Its item can miss only if
  the copies are equal (`mirrors_agree`). Unequal copies are no fault and excuse nothing:
  the proof must show that they are equal. All of it is said only of devices that
  joined one group, which the verified startup checks and the session keeps (assumptions
  `kernel-contracts` and `device-runs`).
- **One value on every GPU.** A contract may say that each of several GPUs runs the same kernels on buffers of its own and that all of them store one
  value (`alike = WORLD` in the contract's text). It asks that the live inputs are equal on every GPU, which the proof must
  show (`mirrors_agree`). Trusted, as part of assumption `kernel-contracts`: **the same kernel, given equal live inputs on two
  GPUs of one kind, leaves the same bits.** Nobody proves it. The facts of such a contract are of each GPU's own buffers. A table that no
  input port shows, such as which request a token belongs to, may differ between the GPUs within these facts, and no check asks that it is the same: that it
  then changes no bit of the value is trusted too. A call of the vendor's library counts as a kernel here. A kernel that adds numbers in an order left free, by atomic additions or by
  whichever block ends first, can break it, and must not have such a contract. A program for four H100s
  (`tests/hardware/alike`) asks it of each kernel that has one: every result byte for byte between the cards, while the
  cards begin at different moments; and a sum in a free order beside them has to come out different, or the run counts for
  nothing. In the plans of `h100-deepseek4-drafts` the embedding and the first copies of a step have one, and so has the mixing of
  a step below 512 batch tokens.
