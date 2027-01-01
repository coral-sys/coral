**What the plan verifier checks.** `verify_plan` has a check for every rule,
and every check proves the rule's part of the premises above. What no check
covers yet is refused by name (`Unsupported`), for example an item count
that loads an index word, so a plan that uses one is not accepted. An output of a kernel is asked one
question, whatever its view is. Of each row that the kernel says it stores, every element is stored once, in bytes of its own. A cell
that several elements share, such as a scale, belongs to one block of one row. No event of the unit writes a word that says where the
output lies or what it is called (`out_exact`, `plan/units/src/one_output.rs`). Which rows the kernel ought to store is not asked here:
a plan that reads a value that nobody stored is refused (`reaching_defs_ok`). An output of a copy names no bytes of its own, so for it the question about bytes is left to the
form of copies (`stores_apart`, `copies_ok`). `verify_deployment` then asks of every unit of every plan that a GPU runs that it is an instance of the target's
own declaration of its kernel (`all_declared`). Copies have a form of their own that is checked (`copies_ok`; not every launch
that names a peer), and work built on the host is the engine's duty.

**No byte is written twice by one unit, or read as two things.** Two outputs of a unit never store in one place
(`unit_pairs::pair_fits`), two cells of a value, such as its codes and its scales, never share a byte, whichever elements
they are of (`value_cells_apart`), and two buffers of a kernel do not either (`roles_apart`, below). Two places in buffers
without a common tile are apart by that. For two places in one buffer there is one rule, which names no layout and no
kernel (`overlap::meet_only`): for every value of the parameters that the plan allows, and in every memory in which the
unit's facts on entry hold, no point of the one place shares a byte with a point of the other. Columns of the same rows,
blocks one behind the other, keys and values in one page and the states of two tokens in one store all pass by it. What it
cannot decide is refused. It says nothing of words that nobody wrote: a place whose word is missing counts as no place, and
that each word is there is a check of its own (`view_defined`). The bytes that a unit owns for an output are bytes of the output's value (`owns_its_cells`):
a contract that stores beside the place where it promises the value is refused, whatever the kernel's declaration says.

**A port reads each element once, and no other.** A view gives points, and guards that load index words take some away: the pages of
a request, the rows that a list picks, the tokens that a window keeps. One rule asks this of every port, and names no layout
(`PointsWanted::always`): for every value of the parameters that the plan allows, and in every memory in which the unit's facts on entry
hold, the points and the elements of the port's values are one to one, and each word that a cell's place hangs on is written. No
event of the unit writes such a word (`port_quiet`). It does not say whose element a point reads: that the cell holds the
value that the port names is the value rules', and that the name is the step that the graph asks for is checked of each step's
record (`invocation_names_ok`).

**An operand takes values of the call's own items, and of none behind the reader** (`operands_within`; `check_operands_within` in
`plan/units/src/operands_within.rs`, asked by the plan verifier). A kernel may go on from values that it computed for earlier items of
the same call. Which items those are may hang on words of a table, so the contract's own facts have to bound them, in every memory in
which these facts hold and not only in those of a run. A plan whose contract leaves that open is refused. What is believed of a kernel
that keeps its items apart rests on it.

**What it means to be an instance of a declaration** (`instance_of`, `plan/devices/src/declared.rs`). The declarations belong to the target's root
(`KernelDeclarations`), and a plan has no part in them. Beside each contract the plan says where it comes from (`OriginData`): the kernel's name, a variant and
sizes, and one place in the plan's buffers for each role that the kernel has. Checked code asks the root's function for the contract of that
name, variant and sizes, puts it at those places, and compares it whole with the plan's: the code object, the
launches and their order, the grid, each argument in its slot, scalar expressions among them, each buffer, the layout, the whole-number facts, the operations and their number formats, and for
a collective its ranks. No two buffers of the kernel may share a byte: in one buffer of the plan one ends before the other begins, or the kernel only reads both and they stand in turns as columns of the same rows: no index word of the declaration lies in either, and by the same rule, asked without any fact, no cell of a view of the one meets such a cell of the other at any row and any legal count (`roles_apart`, `in_turns`). The lengths by which they are told apart are the declaration's, and no launch of it reads or writes past them, by its own views and at every count that the plan serves (`keeps_lengths`). A buffer whose length hangs on the plan, as a pool's does, has the plan's buffer to itself, and the plan's bounds hold what is touched there. A kernel that works in place says so in its declaration, by one buffer for two arguments, or by one that it reads and writes; a plan cannot say it. A field of a struct that is passed by value is an argument like any other here. Each lies on the card of its rank, each place has to fit its role's alignment, and the range that the plan gives a parameter has to lie inside the declared one. So
these are refused: another kernel or argument, ranks in another order, an operator with another
meaning, a row that is marked as not served, and a size that the declaration does not allow. A plan that only proposes tokens may leave out what a contract computes; the rest is
compared all the same. The refusal names the contract and the cause (`Rule::KernelDeclared`). All this is proved.

The places are the plan's to offer, and other rules hold them: that a unit reads this layer's weights and this request's pages follows from the graph and
the values each unit is said to have (`bindings_static_ok`, `reaching_defs_ok`), and a table's words from the facts that the declaration states of them.

That a unit reads and names what the graph asks (`bindings_static_ok`) is asked of every record of the plan that ran as its contracts say: the plan's whole-number facts on entry held, and each launch had
the facts that it asks, wrote where its contract says and nowhere else, and left the facts that it promises. None of this is believed of a run: for such records the same check shows that every launch's facts hold
(`reaching_defs_int_ok`), and the theorem shows that a served record is one before it uses the clause (`lemma_seal_units`). So a unit on several GPUs may go by tables that were filled from one block, though no launch of it can ask
that they are the same: a launch speaks of its own GPU's memory alone (`event_on_devices`).

What is trusted is that the declaration is right: that the pinned code does what the text says, at every size that it allows (assumption
`kernel-declarations`). The plan builders take their contracts from the same texts, so this check finds what a plan binds wrongly, and no mistake of a text.
A unit may be several kernels merged into one program (on the TPU alone). Its contract is computed from the declared contracts of its parts, by checked code (`joined`,
`plan/devices/src/declared/joined.rs`). That the program does what its parts do one after the other, wired as the plan has them, is trusted by the same assumption, as a sentence of its own.
Owner: the plan verifier. That a kernel meets its contract is not proved: the lines `device_safe` and `device_ok` of
assumption `kernel-contracts` trust it, and they trust the vendor's copy call. They speak of the units of an accepted
deployment. A target names its GPU by the instruction set and nothing
else: `hip:gfx90a` is an MI210 and an MI250X alike, in any sramecc and xnack
mode (the startup takes `xnack-` alone), and `cuda:sm_90` is an H100 of any form, an H200 and a GH200 alike, and does
not tell `sm_90` from `sm_90a`. So a declaration is believed of all of them.

**Whole numbers that a call copies between GPUs keep their range** (`check_copied_lists`, `plan/dataflow/src/copied_facts.rs`). Where a
call over several GPUs copies a list of 32-bit whole numbers, the unit that made the list has to say of each number the least and the largest
that it can be, and no event may write the list before the call. Then each number of each copy is in that range, on every GPU, wherever the kernels left the facts
and made the copies that their contracts state (`lemma_copy_in_range`). It speaks of the numbers that the contract names as copied, not of others that the call may carry. A plan
whose list has no such range is refused. No kernel can ask this fact before it runs, so none may form an address by it.

**A plan that the verifier accepts can still be refused as the server starts.** For each step of batch tokens the engine
writes the plan's block, the words that the GPU reads for that step. That its tables are right is proved from the way
they are written. So the verified startup asks one thing of the plan: the writer has to know every table of the block, such as pages, picks
or states, and the form in which the plan says where a client's tokens stand
(`runtime/table-checks/src/staged_facts/kept_block`). If it does not, the start is refused with the plan's number. So a
right plan can be refused, and no wrong one gets in by this. Every plan that a target serves passes.

**A token that a step takes on the device is asked about too** (`check_fed_token`,
`runtime/execution/src/session/startup/fed_token.rs`). A decode rule may have a feed edge: a step then takes its token from the
output of the step before it, before the host has read that output. Of the plans of such a rule the start asks two things:

- *Whatever else a program computes, it sees the token through one value* (`check_join_apart`, `plan/ir/src/word_join.rs`). The node
  that takes the token in, from the host or from the step before, reads both from memory as the program found it. No other node of
  that program reads either of the two, and a program that computes something without such a node does not read the host's token.
  A plan that breaks this is refused as `Join`, with the plan, the unit and the body node or the port.
- *The program that computes the token leaves one number for it, in one place, whatever its inputs were*
  (`check_fed_outputs_promised`, `plan/dataflow/src/fed_outputs_promised.rs`). **So a start refuses a plan whose sampler promises
  nothing of its token**, though the plan verifier takes it. It is refused as `FedOutput`, with the plan, the unit and the output.

A rule without a feed edge is asked neither. That a kernel uses the token as its contract says is trusted, not checked here
(`kernel-contracts`, and of a compiled program also `xla-reads-what-is-named`).

The plan's contracts also state facts of the block's words. Those that follow from a law that the engine has (`written`,
beside it) cost a step nothing. Any other is worked out from the words at every step, before the block goes out. A step for
which it is false, or for which the block's words do not decide it, is refused and not launched. Then each request of that
step is tried once more alone, and one that is refused alone too ends as not served, even in the middle of its answer; the
others go on. The start says of each plan how many such facts it has. No plan that a target serves has one.
