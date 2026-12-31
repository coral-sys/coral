# graph_order

## Role

A hardware test of captured graphs, for trust assumption `graph-faithful-replay`. The MI210 server launches every step as one captured graph on each
GPU, or as two where the words go home before the last launches. This program asks whether such a graph leaves the same bytes as the same launches made one at a time, each waited for.

It is `coral serve mi210` up to the serving loop: the same files, plans, verified startup and running session. In place of the loop the session takes one
step of each size for two sets of requests. A hook in the SIMT backend keeps what the step asked each GPU for and the calls of its graph. The
program then asks for the same again, round by round: as the graph, four rounds queued with no wait and one at a time, and launch by launch.

`card.rs` alone names the card: its vendor's types, its pins, and its buffers and kernels that are told apart below. `model.rs` names the target that is
served on it, with its model. Each card has a `main.rs` and a `fake.rs` of its own, and each further model on a card a `main.rs` and a `model.rs`; every
other file is the same for all. `tests/fake-driver/tests/graph_order_two` is the program for Llama on two MI210s, `tests/fake-driver/tests/graph_order_gemma3` is the program for Gemma 3 27B on two MI210s, `tests/fake-driver/tests/graph_order_h100` that for Llama 3.1 8B on
one H100, `tests/fake-driver/tests/graph_order_h100_qwen36` that for Qwen3.6-35B-A3B and `tests/fake-driver/tests/graph_order_h100_deepseek` that for DeepSeek-V2-Lite.
Six more end in `_gemma3_pictures` (Gemma with pictures), `_h100_qwen36_fp8` (its 8-bit weights), `_h100_deepseek4` (DeepSeek-V4 cut to what one GPU of four has), `_h100_deepseek4_four` (DeepSeek-V4 on four), and `_h100_qwen36_fp8_drafts` and `_h100_deepseek4_four_drafts` (the servers of the last two models with draft tokens).

The sizes are read from the plans. The requests of a set are as many as the largest plan takes. They enter with 12 tokens each in one step, go on with a decode
step of each size, and then other requests fill each plan for a prompt. The two sets take each step by turns, one record at a time. Every request has a request slot, as in the serving loop
(`BatchExecutor`), so the server's own writer fills the uploads; the program says which plan runs, which requests are in the step and how many rows each takes. It starts the session with request slots for
both sets, twice as many as the server, so no two requests have a page or a unit between them, and it stops if two have. A slot has all pages of its prompt from the first step on: the block table
names those after the rows so far too, and they count as nobody's. The last lines name the requests of a plan that no step had (`NOT COMPARED:
requests ..`). Where every plan has one row a request, a prompt goes in token by token, and the steps are: `begin` (no request had a step before), `word` (all go
on in their prompts), `alone` (one request), `fed` (all are fed the token before) and `beside` (one begins beside one that goes on).

- Before a round all that the step may write holds random bytes, but for K, V and states that earlier steps left: those of the round's set come from the host. Where a target lays weights and what a step hands on side by side in one allocation, as DeepSeek-V4 does, only the buffers that a step writes are filled, and a weight in what a round would fill is refused.
  After it every byte with a value by the plan is compared: the step's storage, the tokens that the host reads, K and V of the step's pages in every layer, on
  every GPU. What a round left goes home after the step, in the same stream, and is compared there piece by piece by up to twelve threads for each GPU, as the host has them (`home.rs`; the line `READERS` says how many). The probe keeps
  64 MB on each GPU and nothing else. Of a collective "one at a time" is the pair: both halves are queued, then both waited for.
- A model may keep a state of each request (Qwen3.6's recurrent layers), in a store of units. A step writes it over the old one, or into another unit where the old one stays for a later request, and a
  prompt's step may leave one more inside the prompt, after a whole page. Which units a request reads and writes is read from what the step uploads, in one place (`units.rs`). Before each round the units of
  both sets' requests are what the steps before left, and those of a request that begins random bytes, or what a request left that had the unit before. After it all that a step reads or writes are
  compared whole, and so is unit 0 of the store, which is nobody's and has to stay. The single launches have to change the units that the step writes, and no other one.
- Asked of the units at every step, with no kernel run too: each request goes on from the unit that its own last step left its state in; no unit that is written is one that another request reads or
  writes; and a state inside the prompt stands after a whole page with a row after it. The line `units of the store of states` says who reads, keeps and leaves which, and how many wrong entries of the unit tables were made and seen.
- For a model with states a step of `aside1x..` goes on from a state that stays and writes another unit; where its plan can leave a state inside the prompt, it leaves a third one. A full run in which no state went
  into another unit, or some plan that can leave one inside the prompt left none, ends as an error.
- In one round of a size, for set 1, every page of the pool and every state that is not the step's own is held against what it was before (`OTHERS`). In the
  other rounds they are not looked at. This is done for the first size of a program that leaves pages and units free for its controls, and for every size whose
  plan keeps states; with `OTHERS=all` for every size, with `OTHERS=<size>,<size>` for those, the first of them in the first one's place. A line `NOT LOOKED AT` names each size without it. It reads all that the GPU keeps through the host, once
  before the first such line of the size and once after each, and says how long that took. On the fake MI210 four reads of Llama's pool, 44 GB each, took 71 s
  (2.5 GB/s): that is the host's part alone, the bus to a real card comes on top.
- The block table says where each request's pages are, and a step brings only the rows of it that changed since the session's step before. The rounds take the steps in
  another order, so each round begins with the whole table as the session had it for that step, and the first rounds are held to it (`TABLE` lines). `TABLE=left` leaves it
  as it comes, a control by hand: Gemma's eight requests of 8 rows then read another set's page. `CLASS=256` puts prompts into a class of so many rows at least.
- Not compared, and printed with their bytes: a plan's scratch buffers, by name; the weights; the block table.
- Each captured call is held against the plan: code, grid, every argument. The plans are those of `coral serve mi210` at this commit; a line `PLAN` for each
  is what the target's list of compared plans (`release/replays/mi210`) names it by.
- First the graph of every size is compared with its launches, then the controls of each run, the last size first: a control after which a GPU waits for ever costs no comparison. For its controls the single launches of a size are
  made once more.
- A graph with a fault is recorded on every GPU, the fault in one, and every GPU launches what it recorded: a sum of four GPUs may count recordings and wait for the others' of the same number. `RECORDED` tells at the end how many
  collectives each GPU recorded in this program's own graphs, and unequal numbers are an error. Over more than two GPUs a collective that a round makes one at a time is a graph of its own, too,
  recorded once: a sum of four takes a place at each call, and behind the last one it is NCCL's, which may add in another order. A log with `no place left` is no result. There is a fixed number of places for the recordings of a size,
  so over more than two GPUs only the moved pointer is planted on each; the launch left out and the two changed for one another are planted on GPU 0 (`PLANTED ON GPU 0 ALONE`).
- Controls in each size, which must differ in every round: one pointer of one graph moved by a row, one launch left out, and two launches changed for one another of which the second reads what the first makes (a place where the fault changes nothing is told as `BLIND`, and the next one is taken; a
  launch is left out or moved only if it makes 16-bit floats alone, for a kernel that finds other numbers in a table may write anywhere); on two GPUs also one half of a collective
  after the call that reads its result, and the write of K and V made again after the first launch that
  writes over the rows that it reads (the attention, or the product after it).
- More controls: K and V of one launch written into a page of nobody, and a state into a unit of nobody, which the round over the others' memory has to see: in the first
  size alone, since they test that round and not the plan.
  For a model with states also the words that name each request's unit, those that say whether it has a state before and those that place a state inside the prompt, kept from the other set, and
  the graph launched twice, which writes the states in place once more. A line `SAME` says where a step cannot show one of them.
- The program's own graphs are destroyed at the end, as no communicator ends while a graph that used it lives; the session's close is part of the result.
- The order of stream 0 keeps the way home of one round from the start of the next. A control in each size (`copied: a round's way home behind the next one's
  start ..`) breaks that order for the first of each pair of rounds, which has to differ, and the second not. `copied: 8 bytes at ..` changes bytes after the
  graph in the storage, in K and V, in each kind of state, across the edge of two pieces and in the words: the comparison has to name that place and no other,
  on a fake GPU too.
- The tensor maps that FlashInfer's rule for a prompt notes by processor (`NOTED` in `probe.rs`, `Maps` in `home.rs`; buffers `maps` and `load_maps`): which processor runs which block is
  another in each run, and the layers of a step share the buffers. So each map has to be as it stood before the first such launch, or stored: the address one that a launch of the step is given for its kind,
  the length a run's end less 1, every other stored byte the same in all such maps, in both rounds. That is asked of all maps right after the last launch that notes. A plan may then give their storage to
  another buffer, which need not be written whole (the split attention's `partial`). So which maps are still there after the step is measured: in two rounds of single launches the program writes a mark over
  them after that launch, another in each round (`staying`). Bytes that hold both marks were written by no later launch, and the maps' rule goes on for them; bytes that are the same in both rounds were
  written, and count one for one. Any other byte there, and any other result in one of the two rounds, is an error: a later launch reads what the notes left. A line `NOTED` says the addresses, the ends, how
  many maps stay and how many were stored. On a card maps have to be stored exactly where some run ends inside a block of 64 rows, and a graph that launches the rule by a plan without the buffers is an
  error. On a fake GPU no launch writes, so every map stays there.
- A list that a kernel sorts by owner (`SORTED` in `card.rs`; on an H100 the entries that each expert of Qwen3.6 and of DeepSeek works on): the vendor's sort gives an entry its
  place by an atomic add, so the order inside an owner is another at each run, and the contract leaves it open. The list is compared as its reader takes it: for each
  owner the same entries, each as often, and as many places without one; what has no owner byte for byte. Two faults are planted in it, on the way home: two entries of
  different owners exchanged, and an entry twice in the place of another of its owner. The line `REORDERED` says in how many rounds the list stood in another order:
  with 0 the rule was never asked, as on the fake, where nothing sorts.
- Before the first round the program times two gigabytes each way and says how many minutes the rounds take on that way (`LINK`). It says what it takes of each
  GPU's memory and what is free (`ROOM GPU ..`), and ends there when that is too little. Only an AMD card that `ROCR_VISIBLE_DEVICES` names by its id is asked;
  else the line says `not told`.

**The halves of the pages.** A step has to change exactly the halves of its pages that hold a row of it, in every layer. Which half a row lies in is the model's own layout (`PAGE_BY_ROWS` in its
`model.rs`: row after row, or all of K and then all of V); the launches' own pointers and the uploaded tables are held against it, with no kernel run too.

Where the layers of a store have parts of other sizes in a page, as DeepSeek-V4's rows and entries, no half is asked for: each layer's part is compared whole, and the step has to change exactly the parts that it writes. A layer that
has one entry for a block of tokens (4, or 128) is changed only where the step ends a block, as the model's own graph says it (`blocks_of`, `Pools::changed_by`). So a write into the wrong half of a right page is told by the
comparison of the bytes and not by this rule. The controls that move or repeat a write take the launches that write there by the plan's contracts, for their kernels have names of their own.

**Draft tokens.** Where a plan takes some, a step of it is `drafts<n>x<rows>`, `n` running requests each with its last token and draft tokens behind it, and `beside<n>x<rows>`, those and a new prompt in one record. The draft
tokens are made up, so on a card nearly all are rejected. A request goes on behind the last one that stays. Each token that a client heard is asked at its own place on the host (line `WORDS`), by the uploaded table of the
rows that give one; those behind a rejected draft token nobody heard, and none is asked. A model with states keeps one after each draft token, and those after a rejected one go back as the step ends: so the two sets may use
one another's units, but none that a request goes on from.

What a step hands to a drafter lies in storage that the load plan names too. A step writes no weight, so whatever some step writes is compared; a line `HANDED ON` names it. **The drafter's passes behind a step are a case of
their own** (`<step>-passes`, or `<step>-first-pass` where no request wants draft tokens any more): the server's own drafter writes their block, and each round starts from what the step's single launches left. Behind set 0's step the first request wants none where another one does, so the tables of the further passes, which go by the number of requests, differ in the two sets. They write the
drafter's own store alone, which each step has to leave as it is (`OF THE DRAFTER`), and they are given no state. What they read has to be made by somebody (`MADE`; planted: without what the step hands on). The passes share
the list sorted by expert, so behind the last one's entries lie older ones, in the order of that run: it is not compared there (`LEFT OUT`), and what the experts make of it is.

**`NOT READ`.** Such a line names a table that the step uploads and gives to no launch, so that no control can keep the other set's. It is right for the units that are read and for the word that
says whether there is a state, in a step in place and in one over draft tokens; any other table ends the run as an error. Whoever reads a log asks whether the step is of that kind.

A planted fault has four rounds, whatever the plan, and has to be seen in each. It passes only when every size has all its rounds, none differs and each control was seen in every round.

**A planted write brings what differs from what stands there, and that is looked at first** (`home::write_is_seen`): all prompts begin with the same token, so a row led into another request's page may be
the row that lies there, and then nothing changes and nobody can see it. Such a control ends the run as blind.

**A plan whose rows read auxiliary input of a request** has a step of its own, `brought` with its size: a full one in set 0, whose last request has one value, and in set 1 a smaller one, with other lengths, other starts and its
value a place later. The plan invocation that makes the value goes before the step, is none of it and is not compared here. Further tables are kept from the other set beside the usual ones: which row of the token table or of the store of
values each row takes (`at`), and where in its request a value's rows stand (`runs`). Its kernels are given `listed` in the place of `lens`; `NOT KEPT` names the tables that no control keeps. No step has two values, or rows of its request before the value's plan invocation. The end counts the plans by number, these among them.

**One start takes every plan.** The server captures all of a target's plans at its start, and with no `STEPS` and no `CASES` this program compares them all: a start of its own for some sizes brings no
other evidence and costs its verified startup, its weights and its captures again. Parts are for more cards at once. Whoever joins parts names in `OTHERS` the sizes that were the first of a part.

- Set 1 of the requests has another length in every row, and other row starts where the step admits it. Controls: one round in which the lengths,
  one in which the starts, and one in which both stay those of the other set, as a replay that kept them would read. They count only by what kernels
  made of them. A whole prompt of one request cannot show both together, so it is there a second time (`behind1x..`), with rows of its request before it. Where every
  plan for a prompt takes several requests, one request fills it alone for that.

## Entry points

It is an ignored test of this crate, with a `main` of its own, as the verified startup of a card demands a process with one thread: it wants an MI210, and a build with `--cfg coral_graph_probe`. In any other build it fails and says so. The check of a
graph's calls against their plan (`guard.rs`) has a test of its own (`tests/fake-driver/tests/graph_guard.rs`), which runs in every build.

```
RUSTFLAGS="--cfg coral_graph_probe" cargo test --release -p coral-fake-driver --test graph_order --no-run
GRAPH_ORDER="serve mi210 <checkpoint> 127.0.0.1:0 --unverified-test-build --<option of coral serve mi210> <value> .." \
  <that binary> captured_graphs_leave_what_their_launches_leave --exact --ignored --nocapture
```

`TEXTS` (no request has more rows than so many: a prompt that would is not made, `NOT MADE`, and its plan has to be taken by several requests; one beside draft tokens is cut to so many), `TENSORS` (a line for each tensor of the checkpoint: name, type, shape; its `config.json`; and a line for each kernel and product that the plans launch), `CHECKPOINT` (on the fake NVIDIA driver: a folder to open in the place of the one that the program makes), `ROUNDS` (300 at least), `ON_ONE_GPU` (on several GPUs, the sizes in which each table of the other set is kept on one GPU alone too; all if not said, one at the least, and a line `NOT PLANTED ON ONE GPU` names each other), `LIMIT` (seconds a line may take, 60 if not said; a line that is cut makes its size red, so 900 for a model with states), `STEPS` (some of the sizes, see below), `UPLOADS` (each step's uploads word by word), `LOOK` (no size is compared; for each, over random bytes and over zeros in all that no step wrote: the tokens of each step before it against the session's, the step's own by its launches and by its graph, the rows that stay unwritten, and where graph and launches differ: for a size whose single launches do not give the session's tokens), `OTHERS` (`all`, or some of the sizes: see above) and `COPIES`
(a directory for one round of the launches, of the graph and of a graph with another launch, for a judge that is not this program), `TIMES` and `PARTS` are read from the environment.
With `TIMES=<n>` nothing is compared and no fault is planted: it says how long each case takes (`TIME`), what a drafter's passes add behind their step (`BEHIND`), and for the cases of `PARTS` where in the graph the time goes (`TO`), and ends as `TIMED ALONE` (`times`, `probe.rs`).
With `--cfg coral_fake_driver` too,
`GRAPH_ORDER` is empty, and it runs on the recording fake GPU, in about five minutes: no kernel runs there, so it shows the calls,
and every control must say `SEEN 0`, but for the lines `copied: ..`, which the program writes itself and has to see on every GPU, a fake one too.

On two MI210s the test is `--test graph_order_two`, with `--gpus 0,1` on the cards and on the fake.

For Gemma the test is `--test graph_order_gemma3`, the words are `serve mi210-gemma3 <checkpoint> ..`, and `--gpus 0,1` is needed on the card and on the fake,
which has 12 of the model's 62 layers (there with `--pages 24000`: so few weights leave room for more pages than the check of the plans passes). The 52 layers behind the window have a store of pages of their own. A request has as many pages in each store, and the pages of the second store are numbered after those of the first. Each store has its own tables of starts and lengths and its own
block table, so each has its own controls: another set's starts, lengths, both and block table, a page of nobody, and eight bytes copied into another's page. For such a target a prompt after other rows (`behind1x..`)
has more rows before it than the window has, so the request has given its first pages back when the compared step comes: its list of pages in that store is shorter than its length says, and the
table `listed.1` counts from the first page that it still has.

For Llama with a drafter the test is `--test graph_order_mi210_drafter`, the words are `serve mi210-drafter <checkpoint> ..`, and `--gpus 0,1` is needed on the card and on the fake, which has 8 of the model's 32 layers. The plans of the
drafter's passes run behind the steps, and their contracts are asked like any other.

On an H100 the test is `--test graph_order_h100` with the words `serve h100 <checkpoint> ..`, for Qwen3.6 `--test graph_order_h100_qwen36` with
`serve h100-qwen36 <checkpoint> ..`, for DeepSeek `--test graph_order_h100_deepseek` with
`serve h100-deepseek-v2 <checkpoint> ..` (on the fake `GRAPH_ORDER="--pages 4096"`, for its pages hold 16 rows). The two others are `--test graph_order_gemma3_pictures` with `serve mi210-gemma3-pictures`
and `--test graph_order_h100_qwen36_fp8` with `serve h100-qwen36-fp8`. On the fake NVIDIA driver `GRAPH_ORDER` is empty: Llama is small there, and Qwen3.6 has four of its 40 layers and DeepSeek three of
its 27 at their full widths. DeepSeek-V4 on four is `--test graph_order_h100_deepseek4_four` with `serve h100-deepseek4`, and `--gpus 0,1,2,3` on the cards and on the fake, which has one layer of each make. With `TEXTS=2051` no text of
it is long enough for its index to choose: among more entries the choice comes in another order at each run, so no two runs are the same bytes, and the order of such a choice is not compared. The kernels of both are looked up by the plan's digests there, since the lists of what an H100 server opens (`std/devices/h100`) do not have them: so that run says
nothing of those lists, and on a card a start needs them.

**How many GPUs, and what each holds**: as many as the target serves on, and the program names no number and no layout. What a GPU keeps from step to step it reads from the plan's buffers on that GPU, by the regions that it holds
(`pages.rs`, `held_on`), and a region that no GPU holds is refused by its number. A plan on one, two or four GPUs has gone through it, each GPU with memory for an equal share of every region. A GPU need not write all that it has memory for, though each of DeepSeek-V4's four writes every region in every size (`tests/fake-driver/tests/graph_regions.rs`, without a server; there a write that is taken away on one GPU is told by that GPU and region). A region counts as kept on a GPU only where all plans have it at one place: what a GPU writes and no plan reads there the engine takes for a step's own memory (DeepSeek-V4's plans have none); it is told (`OWN`) and compared as the step's storage. The plans' entry facts, by which the engine decides that, are asked too (`guard.rs`, `kept_regions`); where the two ways do not agree, the GPU and the region are told. A region that no plan writes on a GPU is told (`NOT WRITTEN`), may be given to no launch there, is compared and is due
nowhere on it; one that some plan writes there is due in every size, and each region has to be written on some GPU.
GPUs that hold different regions, eight of them, are asked by a test of that part alone (`tests/fake-driver/tests/graph_pages.rs`), not by a server; and there each GPU still reads the block table of every store, or the plan is refused by name.

With `STEPS` only the sizes that it names are compared, and those that they stand on. If some plan then had no step, the run is a part: the test ends as failed by design, and it is good
when it says `COMPARED n of n sizes` with both lists empty, `closed: Ok(())` and, as its only `FAILED`, `PARTIAL` with the sizes that nobody asked for. If every plan had one, as
with one size of a model that has one plan, it ends as passed.

With `ENGINE=1` it compares no sizes. It takes a step as the server does and makes it again of its units: each runs alone on the plan's own buffers, by launches and
as a graph of its own, and after the last one the storage has to be what the step left. `ENGINE=read` reads all memory once instead. That is the engine part
(`engine/`) of the tool that is to qualify kernels: it says which bytes a unit reads, may write and names, and knows no tolerance and no right answer. On the fake no kernel
runs, so there the bytes have to differ. `PLANTED=<manifest>:<object>` puts a kernel that is broken on purpose in the place of a right one; every line then says
`PLANTED`, and the run ends as failed.

**Several of these programs on one GPU**: `SHARE_GPU=<GiB>` beside `QUALIFY=` says that this one shares its GPUs with others of its kind and takes so much of the memory of each, five programs at the most (`std/drivers/ffi/src/gpu_claim.rs`).
A server is refused beside them and they beside a server. Each is a process of its own, so a stray write of one reaches no other's memory; but a fault that ends the GPU's work ends it for all, so on a card
it goes with `--plants none` alone. A start that shares says `SHARED GPUs` first; without `QUALIFY=` the word is refused. The controls that run with `--plants unmoved` are kept off a shared card
too: of 161 logs of H100 rentals three end by the card's own error (one with code 700, two with 719), two of them inside the memory question, and what caused them is not known. On pretend GPUs `FAKE_MACHINE=<number>` puts several programs on the same ones, of 64 GiB each.

`ENGINE=memory` is the first check on top of it. It asks each kind of unit once whether it keeps to its contract's memory: with junk in the outputs, in what the contract
does not name and in the unit's own pages, it has to write every output byte and no byte that it may not, and what it writes may not follow a byte that it may not read. Its
floating inputs become NaN and infinity, and still it writes nowhere else. What stands in the pool where the unit reads or gives a result and no input names it, such as another
request's old row, becomes NaN and then infinity too, and no byte of a result may change: a line `MEMORY unit .. no input names: [a, b]` says how many did, and a unit without that line has no such cell in the step,
so it was not asked. Then faults are planted at the same unit: a launch left out, a pointer moved by 256 bytes, an index word set
to another legal value, a byte changed by hand. Of a table of
pages the first, the middle and the last word are changed, those of the longest request, of a sliding window only words inside it, and the one that names the highest page.
Where the pool goes past 2 GiB, or past 4 GiB, that word is also lowered by as much, once each: that is where a kernel that takes 31, or 32, bits of the distance would go, and no fault of the GPU tells of it. The rows that such a word leads to hold large
numbers for the while, in the right run too, so that one page of thousands shows and two pages with the same rows are told apart. What the check misses there is told as missed, and what it did not ask as open. Whether a number is right it does not say. On an MI210
`LOCAL_FILL` names the object built from `local_fill.hip`, which fills the work groups' local memory before each launch of a unit, but a collective's, and on an
H100 the one from `../graph_order_h100/local_fill.cu`, for the memory that a block's threads share. Without it that question stays open. NVIDIA does not say that a
launch finds there what the one before it left, so on an H100 the program asks the card once, at the first fill: a line `LOCAL` says how many words were there at the next launch, and the
question stays open too unless all were. On the fake no kernel runs, so
there every output has to be told as unwritten and no fault is planted.

With `FIRST_WRONG="<file of words> <place> <first node> <last node>"` it looks at one step of a given text, for a server that says a wrong token and one layer that is known to be at fault. The tokens before
the place go in as the server takes them, the place's token is one step, and that step is made again of its units (`engine/first_wrong.rs`, `engine/walk.rs`). Each unit that computes or stores a node of the graph between the
two, a write into a cache too, is judged on the numbers that the units before it left, and the first that is refused is named: `WRONG FIRST`. **A unit that passes is not refused, and not known to be right**: no row that shows a listed mistake
is laid, so this makes no line. What nobody could judge is told, and each unit in front that has no node, for the fault may lie there. `NONE REFUSED` leaves what no kernel can be blamed for: weights that were loaded wrong, the graph's own formula, the
captured graph. On the fake no kernel runs, and the judge puts the right numbers in their place: there it shows that the text goes in and which units are asked.

Build it where the C library is no newer than on the GPU's host. Built with glibc 2.39 or later it does not start on an older one: a test holds Rust's
code for child processes, which knows two functions of 2.39. It asks for them weakly and goes without them, but the linker marks the version as needed.

## `qualify`: one suspect kernel, asked in its place

With `QUALIFY` beside `GRAPH_ORDER` the same program asks one contract, or a few, in the steps that the server itself takes, on the plan's own buffers: does it write where it may not or read what nobody wrote
(memory), does another request reach it (neighbours), are its numbers right (values: rows of `coral_oracle::inputs` go over the unit's own inputs, and each listed mistake, made on the processor, has to be refused),
and does its captured graph do the same (graph). It takes the steps of the plans that run the contract and no others. It is for whoever looks for the fault of a kernel: no server, no build and no gate reads what it says.

```
QUALIFY="--out <new folder> --only <digits of the contract, a kernel's name, or an operator's id> [--plans 32x512] [--checks values] [--windows full]" \
GRAPH_ORDER="serve <target> <checkpoint> 127.0.0.1:0 --unverified-test-build .." LOCAL_FILL=<the object built from local_fill> \
  <that binary> captured_graphs_leave_what_their_launches_leave --exact --ignored --nocapture
```

The same as one command, for a kernel by its name (on a fake GPU by the contract's digits, for the fake finds its kernels by the plan and knows few names):

```
tools/hardware/check_kernel.sh <that binary> rmsnorm_bf16 <new folder> --plans 24x24 --broken <manifest>:<object> \
  -- serve <target> <checkpoint> 127.0.0.1:0 --unverified-test-build ..
```

It prints the faults and the verdict, and ends its program when it is cut. With `--broken` a kernel of `tests/planted` stands
behind the right one and has to be told, so the run shows by itself that its checks see a fault. With no card, `tests/fake-driver/tests/one_unit.rs` asks one contract of a served plan on host memory, and shows a broken stand-in there in the
same way.

**On a machine that others use too, say `--plants none`, with `--checks memory` or `values`.** Else the checks do something wrong on the card on purpose, to show that they would see it: they move each pointer by 256 bytes, leave out
one launch at a time, change a byte. No moved pointer writes over whole numbers that a launch of the unit is given, but the driver may still end the program for such a run. With `none` the memory check does none of it and says `NO CONTROL
RAN`; the checks of neighbours and graphs, and a broken kernel, are refused. Name the run in which the same program's controls were seen.
A line stands before each question of the memory check, and before each thing that it does wrong on purpose (`wrong on purpose, launch 4 with the pointer in slot 7 moved by 256 bytes`). A driver's error shows only at a later copy, so the last such line of
a dead run says what it was. Ask with `--plants none` first, and with `all` as the last thing on a card. `--plants unmoved` moves no pointer and does the rest, in the checks of memory, neighbours and graphs: for a contract, named in the call, whose moved pointers ended a program. The answer then has it open. The neighbours' check then gives each row the next one's words, or lays a wrong result by hand.

`qualify/mod.rs` has every word of the command. A name that no plan runs ends the run with the list of all that a plan does.

**A contract that reads or writes kept rows gets a request as long as the server lets one be**: the whole row of the block table, or all pages of the store that the others leave. A kernel can be right for every
text of a common length and wrong beyond, for its error may grow with the length, and with the size of the scores at once. So without a step that has the longest text and a whole answer of each asked check in it, the
values with each set of made numbers at that text (`ASKED each set of numbers at the row that sees the most`), the contract ends as `NOT ASKED`. To bring the rows in takes a card some six minutes a contract.
**Texts of many lengths.** A plan whose contracts read or write kept rows is asked at lengths between the two as well: 16 to 65,537 rows, at the end of a tile or of a split's tiles and one row behind it, where the last part has one position
(`LENGTHS` in `qualify/steps.rs`). A request ends at each, since the numbers that show a key too few are made for a request's last row. A step with many requests has all of them at once; a request alone ends at those beyond the rows of its plan. Where the plan's rows read a picture, the last request has one whole and the others end at the lengths. It is asked for memory and numbers. `--windows lengths` asks these steps alone, for a contract that was asked before there were any, and for its neighbours and its graph too where `--checks` leaves them in, beside one other step of the plan with the lengths handed on by one request; and with
`BROKEN` for a kernel that is wrong at one length. `--lengths 49,768,98305` beside it names other lengths in the place of those.

`--windows full` leaves the long text out, for a quick look: such a contract then ends as `NOT ASKED`, whatever else was right. So it does where `--pages` of the start gives a pool that cannot hold the text. A run
with `BROKEN` takes one full step and no long text, and is not judged by it.
With the long text an attention over a sliding window is asked where the window begins at a page's edge and in a page's middle too. `--slides 1024` says the window of an attention whose operator names none, since its contract gives
each row the positions that it sees; without it the run's log says that there was no such step. Name such contracts alone then.

**What it says.** Each run is told as soon as it has its answers, a fault with its check, the plan, the sizes and the place: the unit, the item, the output, the element and both numbers. `answers.txt` in the folder has all
of it, `summary.txt` the output's lines. The last line is the verdict, and the exit code goes with it:

| code | last line | |
|---|---|---|
| 0 | `NO FAULT FOUND` | for each contract that was named each asked check compared something and saw what was planted for it |
| 1 | `FAULT` | with the first one |
| 2 | `BLIND` | a check compared nothing or did not see a planted fault, so its yes is worth nothing; or no check refused a broken kernel |
| 3 | `NOT ASKED` | a contract that no step asked; one that goes by a request's length and was not asked whole with the longest text; a table of which no run went to its end with another word, though the entry facts leave some word another value; or an asked check without an answer in any full step: on a fake GPU, where no kernel runs, and beside a card whose values are judged later |
| 4 | `BROKEN OFF` | the run itself, and why; of a judge also a card's run that did not come to its end, and a file that he could not judge |

It says what each check compared, and what the command left out: checks by `--checks`, and contracts of the named kernels that run in other plans than those of `--plans`. A contract that is named by its digits is never left
out so.

What was not asked is told by name (`OPEN`, `NOT ASKED`) and counted in the last line, by its kind: another word in a table, an entry fact at its edge, a moved pointer. Some questions a step cannot ask, such as one about the last cells of a page where every request ends with its page; another step of the
contract may, and then the question is not told as open: a step that fills its plan answers for one that does not, and no run answers what it left open itself. A check that asked what another step may have to leave open says so in a line `ASKED`, with the entries of the table.

**The contracts of a drafter's passes** stand in no step, so they are asked behind one: behind a step that fills its plan the server's own drafter writes its block, and each unit of the passes is asked in its place there
(`Engine::pass_behind`), once with all passes and once with the first one alone, as where no request wants draft tokens any more. `--plans` names the size of the step. They state no value, so what is
asked of them is their memory and their graph. The graph's other tables are those of another step of the plan with the drafter's block behind it, and then of one with fewer requests (`steps::fewer`), since some of these tables go by the number of requests alone. A model's own step is asked under such a one too where the plan takes one request, or one row of each: there the places at which the rows begin go by the number of rows alone. A plan for one request always has the same words in those, and the line `OPEN` says that both steps have them. What a step handed on to the passes is laid with the tables of that step,
as far as the unit reads it and no earlier unit of the passes wrote there (`graph::handed_on`; the line `GRAPH unit ..: with them .. bytes that the other step handed on`): with another step's a pass would go by two steps at
once. Where it stands otherwise nothing is laid, and the graph is `NOT ASKED` with that reason. Those whose launches read or write kept rows are asked a second time beside the longest text, half a page short of its page's end; the line `the longest request has` says how long it was. Beside it the draft tokens that the units leave, launched one by one, are held against those of the server's own pass (`MADE AGAIN`); a first pass alone leaves one word. A pass without any is told as open. All that a launch may write
is a result there, a list that the vendor's sort leaves in a free order among it: after each run its entries are laid owner by owner in order (`engine/list.rs`). With `BROKEN` a
kernel that no unit of the step launches is put into the passes. On a fake GPU the kernels are other files, so a contract has other digits there: take them from that run's own list.

**The values without a card.** With `--values later` the run makes every launch of the values' check, and writes its calls and what the GPU answered into its folder, beside `calls.json`, which is written anew after each step.
`QUALIFY="--judge <that folder> --out <new folder>"` judges them, on any machine, without the server and as often as somebody likes, `--at-once <n>` units side by side. A changed byte is refused by the file's digest.

A walk on a fake H100 has a pool of 1,024 pages, or as many as `GRAPH_ORDER="--pages <n>"` says. With as many as the card has, which stand among the `parameters` of its lines `QUALIFY: STEP`, it also shows that no view of
the pool is too long for the tool's walks. It shows that the server takes each step, and not that a card's start gets that far: the fake looks its kernels up by the plan, and a card opens those of the target's own lists. A
contract that no list has is let in on both (`real.rs`, `inner`).

In each plan one request draws with the least top-p that the session lets in, and another with the largest min-p (`draws_by`, `qualify/steps.rs`): a sampler's contract is bounded by the two, and a kernel looks at
neither for a greedy request, as all others are but one. In both the most likely token is right, and beside it only one whose score is as large to within the band of the sampler's operator. That one draws among its two most likely tokens, so its token shows another row's top-k. In a
plan of two or three requests with more rows it is in the step that does not fill the plan. Whether a kernel reads the upper half of a seed the step's own rows do not show, since the operator claims nothing of the draw; the
rows near a cut, which the check of the values makes itself, do.
In a plan of one request that takes no token of a prompt the least top-p has no step, and stays an open question by its name.
A contract is asked with the longest request where it reads or writes kept rows, and where a fact at its entry bounds a word by that length, as the position of a row (`bounded_by_the_longest`, `qualify/windows.rs`).
That request ends its page in the full step of a plan, and ends half a page earlier in the step that does not fill it (`windows::Longest`): a contract may give the rows behind the last whole page to a kernel of their own.
With `--steps full` the second is not taken, so such a kernel is not asked beside the longest text.
Its first rows come in once in a start (`Engine::keep_text`): the request that brought them in stays, and each later step with that text begins with the same tokens and goes on behind them by the session's prefix cache, as a served request
does. A model with recurrent states, a step that reads values and a pool too small for both bring all rows in for each step.
Of the rows of a plan one takes in token 0 and one the last token of the vocabulary (`ends_at`), by which a table of words is bounded.

Each plan for prompts of three requests or more, with 64 rows or more, has a step whose short texts stand between long ones (`between`, `qualify/steps.rs`): in front of one, between two, two in a row and behind the last, where
it takes eight requests. A row of a short text may read nothing where the others do. The scorer of DeepSeek-V4's index stepped over such a row after it had fetched its query, and gave that query to the row behind it; only the
neighbours check in this step says so. A block of a kernel has to go on from one text to the next for it, so a step of fewer rows than blocks shows nothing: plans of a row each have none.

The same plans have a step whose last request has nearly all rows, with an eighth of the plan's rows left empty behind it (`last_place`, `qualify/steps.rs`). A kernel that knows the end of the last piece by its place may write
behind the step's rows there. FlashInfer's gated delta rule in chunks does, told the true number of chunks: it stores its last block of 64 rows whole. That is read in its source, and no card has shown it; no kernel on main runs so.

Of scratch that a launch may write the memory check compares nothing but the tensor maps that FlashInfer's rule for a prompt notes by processor (`engine/notes.rs`): after each of its three fills each map is as it was, or
the launch's own with the end of a run. A step whose runs all end at a block's end stores none, and leaves the question open by its name for another step.

Some units write words that their own later launches go by, such as the order of a sort (`engine/own.rs`). The contract's facts about them are asked between the launches, so they refuse no other word of the step's tables before
the unit (`Unit::lands`), and again after each
captured graph. Where one does not hold the launches after it are not made. A run that has to be right is then no answer of the check: NOT ASKED, or the fault of the broken kernel that
stands. With a planted fault the question stays open, but for a launch left out and a moved pointer: there the broken fact is what the launches that ran did wrong, and the line says so. Words of a
graph that a later launch writes over cannot be asked after it, and a line `OPEN` names their event.

**A schedule that another unit made.** An attention may go by words that one unit makes for all layers of a step, such as into how many parts each request's keys are cut
(`Unit::for_launches`). No port reads them, and the entry facts say what they may be. They are asked in the unit's turn. The graph check, which runs the unit under another step's
tables, makes that step's schedule too and lays it (`qualify/graph_on.rs`, `scheduled`). And all four checks are made four times more, with the schedule laid by hand: every word at the least that
the facts allow beside the others, at one more, at the most, and at both ends by turns (`engine/laid.rs`). The run's lines say what stood there and what may.

Those four do not say **whether a row goes by another one's words**: a join that takes the number of parts of the row two on finds its own number in all four. The neighbours check names this
question (`OTHERS_SCHEDULE`), since it cannot say which row a word is of, and the values check answers it. It is made once more with the words laid by `Each`: every row a number of its own. Where a
word has fewer numbers than there are rows it takes two or more layings, 5 at most, so that each free word differs from every other one of its table in some schedule that was laid; the program looks
this up in the words, and the run's lines have them. A join that takes too few parts leaves one out, and one that takes too many reads the junk that stood in the storage before the units ran. Nothing else
closes the question. A step of one row has no other row and is not laid so. With
`--values later` each laying has a file of its own, and the judge puts the answers together (`decide::by_each`).

A word that the entry facts fix keeps its number. Where that is the same for several rows, as the length of requests with one row each, no schedule of the step can tell whose word a row went by. The
values check leaves these open by a name of their own (`FIXED_SCHEDULE`).

On a fake GPU none of this is done: no kernel makes a schedule, and none gives a result.

**Steps with draft tokens.** A plan over draft tokens alone gets requests whose prompt is in: each takes the token that the model gave behind it and draft tokens. Where the plan takes more rows of a
request than an equal share, the rows are dealt unevenly, from one row to as many as the plan takes (`steps::uneven`); else each has as many as the others. In a step beside prompts one request goes on
with as many rows as the plan takes of such a one, since a state is kept after each of them and one row alone would not show the launch that lays those states.

**A state that stays, and one inside the prompt.** For a model with states each plan for prompts has one step more, for the contracts that read or write a state (`steps::aside`): the states of its
requests before it stay, so each is read in one unit and written in another. Where the plan's kernels can leave a state on a prompt's way, a request with a page and a row more does. A plan for tokens alone
writes each state over the old one, and the server gives it no request whose state stays. An output that no item of a step stores is an
open question there, which another step of the contract closes.

`PLANTED` puts one broken kernel in the place of the right one for the whole run. `BROKEN` asks several after the right ones, in one start: the contracts that launch the right ones, in the full
step of one plan. Each broken kernel has to be refused by a check that was whole on the right one. So 0 says there that no right kernel was
faulty and that each broken one was refused, and with `PLANTED` it never comes.
Both words at once, and one that is set and names no kernel, are refused before the start.

## Trust

Outside the claim, and nothing depends on it. The cfg is in no served build (`tools/served_rustc.sh` refuses it).

## Limits

Rounds bound a rate, they prove nothing. A write into the weights, the block table or memory that no plan names is not looked at, and one into the pages or the state
of another request only in one round of the sizes that `OTHERS` says. No HTTP and no serving loop is in it.
