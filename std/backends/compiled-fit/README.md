# coral-backend-compiled-fit

## Role
Holds what a compiled program takes and gives to the contract of the launch that names it. The plan is proved from its contracts, and the record of a run says that each launch did what its contract says. So a start asks this of every launch before it opens a chip. Checked code decides it, and what a yes means is proved.

## What a yes says of every plan (`plans::check_plans`, `plans_fit`)
- **The same bytes** (`fits`): each pointer of the launch is one argument or one new result; the arguments have every byte that the event may read; the results are just the bytes that it may write, whatever the plan's numbers and the memory are. A result shares no byte with another result, nor with an argument but the one that it comes back in (`results_apart`).
- **The same number formats** (`formats_right`): an array has the format that the contract gives the numbers in it, or, for bf16, f32 and the plain 8-bit formats, whole numbers of the same width in its place; a whole number of 8 bytes whose format keeps it below 2^31 may lie as two I32, and that the first is the lower half no check sees: it is believed of the text (`xla-emitted-text`); a number of an FP8 code and its block's scale (`fp8-e4m3-blk`) has each of the two in an array of its own type alone, so neither passes for the other; a table has the kind of words that the contract reads there. A format whose name is not on the list `allows` is refused.
- **Results in place**: each is the array that was given for good, once, and of whole numbers, since a chip changes bits of floats that nobody wrote. What a program takes for good lies in a buffer that the contract writes (`taken_written`).
- **Nothing beside the contract**: each argument lies in a buffer that the contract reads or writes (`taken_named`).
- **Copies are of whole numbers**: an output that copies a port goes in and comes out as whole numbers, since the chips turn the smallest 16-bit floats into 0.
- **Every value is made where its arrays are**: on a chip that has them all, or by all chips together, from a part of each in the chips' order; and it comes out there. In the contract chip 0 makes two things for all chips: the token that a step takes from the step before, and a choice of whole numbers by an operator that is named (`chooses_for_all`), a row's experts in DeepSeek-V4. Which chip computes them in the program this check does not see. In DeepSeek-V4's step of 1,024 rows the chip that has the row chooses, by its own copy of the scores; that this copy has chip 0's bits is believed (`xla-equal-copies`).
- **A pool may lie dealt to the chips** (`dealt`): one buffer of the plan that is several arrays end to end, one on each chip, of one length and in the chips' order, each a whole number of pages, and what is read lies in the page that the table's word names. Every word that says where a number of it lies is on all chips. Such a pool goes to one kind of node alone, an attention over it (`pages_for_all`): a list names which operands of which operator are what its pages keep (`takes_dealt`), all of those are dealt, all others lie on every chip, and then every chip has the value. The list has DeepSeek-V2's attention over latents alone. That the parts put together are the attention over all pages no check sees: it is believed of the text (`xla-attention-in-parts`).
- **One array is one thing to all programs of a plan** (`one_array`): what one program gives and another takes has the same bytes, lengths, format and chip for both. What the host alone writes has one format for all. No two programs have one text.
- **What a record leaves for the next one is one array to both plans** (`one_array_in_both`): weights, pages and tables, that is each buffer that an entry fact speaks of, of this plan or of another that has the same buffer. All other memory is dead between two records, and nothing is asked of it.

## What a yes says of every copy (`named::check_copies_named`, `copies_named`)
- **An event names the bytes that its program copies.** Each end of a copy has one of two forms, and the view itself says which. *A port* is rows that a table picks, among the rows that the event reads (two guards hold the picked row), or, with no word in its place, the first rows of what the event reads.
- *An output* is the first rows of what the event writes, or, with guards, one write of the event as it stands, guard for guard: so a store that is a program of its own writes the pool where a table says. Cells are compared as data, and the plan's own limits bound the counts.
- **An event does not write over the words that say where a guarded output goes** (`outlasts`): the write is found by the words in the memory before the event, the output by those behind it. So they lie in arguments that are set apart from every result.
- **An event reads the words that pick** (`words_named`): each entry of the table that a copy's places or guards are made of. With `plans_fit` this gives `copies_checked` (`lemma_copies_checked`), a premise of the theorem that a run's story is a run.

## The word for each fault (`ProgramMisfit`)
| Fault | Word |
| --- | --- |
| a pointer left out, named twice, or no pointer | `Slots` |
| the launch names another program, or has not one launch | `NoProgram`, `OtherText`, `NotOneLaunch` |
| an argument too short, too long, or that the contract does not name | `ReadNotTaken`, `NoPlace`, `TakenUnread` |
| taken for good and only read | `TakenUnwritten` |
| a result missing, too short, too long, behind the start, or with bytes that nobody writes | `WriteNotGiven`, `NoPlace`, `NewNotWritten` |
| a result over an argument, or over another result | `OverArgument`, `OverResult` |
| floats in place, or handed on by a copy or an operator | `InPlace`, `FloatsCopied`, `FloatsMoved` |
| a copy out of another buffer, or by another cell or other lengths than the event reads | `CopyOtherBuffer`, `CopyOtherCell`, `CopyOtherLengths` |
| a picked row that no guards hold, or that may lie past the rows read | `CopyRowUnguarded`, `CopyPastRead` |
| a word that says which numbers a copy has and that the event does not read, or one that says how many | `CopyWordUnread`, `CopyCountedByWord` |
| a copy that goes elsewhere than the event writes, or past it, or that may write over the words that say where it goes | `CopyOtherWrite`, `CopyPastWrite`, `CopyWordWritten` |
| a launch with the text of a program that runs none | `TextNotRun` |
| another number format, or other words in a table | `OtherFormat`, `OtherWords` |
| arrays or parts on wrong chips, a result on another chip, a page on two chips | `SeveralChips`, `OtherChip`, `NoSuchChip`, `PageCut` |
| two programs with one text, or that have one array in two forms; two plans whose programs have a kept array in two forms | `TextTwice`, `OtherArray`; `OtherPlan` |

A result shorter than its allocation is taken, if its contract writes no more either: all bytes that are written lie in a result, and another array of the launch lies in that allocation only if both are in one buffer, side by side.

## What is a word of its own
Older plans know one array of a value that their programs cut over the chips. They fit, and two words name them. The checked start takes no plan of which either is true.
- `cut_inside`: a program cuts a value over the chips inside itself, or gives one result on several.
- `copies_floats`: an operator hands on a float. `operators` has the names of those that make numbers of their own; any other name is held as one that hands on.

## Trust
No `assume`, no trusted item. What stays believed is that the data are what the program does (assumption `xla-program-data`).

## Not asked here
- That an array of whole numbers in place of floats has the bits of the right format: the plan says bf16 and the program takes `U16`, so what it makes of them is the text's own affair (assumption `xla-emitted-text`).
- That two records have what is kept at one address (`one_array_in_both` has it as a condition). The engine shows it: `lemma_kept_base` of stored values, `lemma_entry_word_kept` of tables.
- One address for a kept buffer whose words only say where a stored value lies, or whether it counts. Nobody shows it, and where two records have such a buffer at two addresses nothing is said of it. In the two plans that were counted there are none: of the 2,594 and 2,595 kept buffers of Llama's two plans over 8 ranks (326 and 327 uncut) 2 guide a stored fact in each plan, and other facts read those too (`guides_alone`, `tests/plans/support/mesh_two_plans.rs`). That test looks at the first two plans of a target. Of the other plans of `tpu-v6e` nobody has counted it.
- One memory that two plans have under two numbers, or with other tiles: it is no `same_buffer`, so its arrays are not compared. The engine refuses such a server when it opens, for each stored value on a device and each table that an integer fact reads: whatever a plan puts in that home has to be the same allocation, with the same buffer (`kept_allocation_range_ok`, `runtime/execution/src/session/homes/kept.rs`). Nobody asks it of a buffer whose words only guide a stored fact, nor of a request's words and kept pages in the host's memory.

## Entry points
- `plans::check_plans`, `plans::check_moves`, `plans::is_cut_inside`; `ProgramMisfit` is the reason of a refusal
- `data::data_of`: a program's data in the words of the proofs; `said::files_say`: which texts the programs of a start are of, and what those say
