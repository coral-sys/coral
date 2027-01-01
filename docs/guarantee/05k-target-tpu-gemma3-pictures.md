### The target `tpu-gemma3-pictures`: Gemma 3 27B, text and pictures, on eight TPU v6e chips

**Not claimed, not served. No answer of this target's programs was judged, and no server with all of them has run.** Only a build for tests starts it. This page says what is proved of it, what is believed, what was only tested, and what nobody has shown.

It says what is new beside [Gemma's text on the same chips](05k-target-tpu-gemma3.md). The two stores, the window, the cut over the chips and what is believed of them hold here too, and so does all that is open there. What stands on the page of [the same model on two MI210s](05k-target-mi210-gemma3-pictures.md) of a picture in a request, up to its bytes at 896 by 896, is the same code here.

**Two unverified test servers with other programs were judged,** and they passed the accuracy rule of the test on two MI210s. So the model, its graph and the programs of a step with a picture can give right words on such chips. **That does not say it of this target:** its picture encoder never fed a step on a chip, and none of its steps without a picture has run.

**In short.**

| | What |
| --- | --- |
| **Proved** | The laws by which the plan is cut, for any number of parts, that of the encoder by its patches among them |
| **Believed** | That each program's text does what its contract says. That after an exchange all chips hold the same bits. **Three parts of the emitter have no proof at all:** the encoder's operators, the exchange between the chips, and how the tables of a picture are read |
| **Only tested** | The encoder with the real weights on eight chips, by itself, and its exchange. The attention of a step with a picture, on one chip, by itself. A small Gemma with pictures on simulated chips |
| **Not shown** | Right words, whole steps and a server of this target |

#### The target
- **A picture is 256 rows of a prompt.** A program of its own, the *encoder*, computes them and leaves them in a store, a copy on each chip. The next step that reads the picture has all of its 256 rows at once and stores their keys and values. Later steps find them there.
- One picture is kept at a time, and a step reads one. A request may have eight.
- Steps with a picture have 512 or 1,024 rows, and each is a chain of calls, about one for each layer. Steps without one have the six sizes of the text's target.
- One step is under way at a time. Draft tokens and a second kept picture are left out.
- The store of the whole text is smaller than without pictures, to make room for the encoder.

**The encoder, cut by its patches.** A picture has 4,096 patches, and each chip computes 512 of them through all 27 layers, with the whole weights. The patches come from chip 0. In each layer the chips exchange keys and values, so that each has those of all patches, and behind the last norm the rows.

#### What is new, and how it is known

| What | How it is known |
| --- | --- |
| The encoder cut by its patches gives what the encoder of one device gives | The laws of the cut are proved, and the start takes the plan and refuses wrong ones. That the program does what the plan says is believed |
| Chip 0's patches go to all chips | Believed of the text. **No check of the start would see it if the text did not.** Seen on eight chips with the real weights, bit for bit |
| After an exchange each chip has the same bits, those of the parts | Believed (`xla-equal-copies`), but for two things: a number below the smallest normal one is 0 on every chip, and one that is none may be another such. By an argument about the published weights, and not a proof, no such small number arises here. Seen on eight chips for every pattern of 16 bits |
| **A picture stands whole in its step, and the table says so for each of its rows** | **Asked of every step before it is sent, and not proved.** Four facts: no row sees more than 255 positions past its own; a row that sees past itself has the next one see as far; a picture that begins with the step has all its rows; so has one that begins behind another row. A step that fails one is not sent. No law of the engine gives them |
| The attention over a whole picture and its text | **Believed whole,** as of any text that no check has taken. The kernel is the published one under a table of ours, and takes neighbouring rows that see equally far for one picture. What would have to be believed of it is written down and not in force |
| The kernel has a place for every run of rows in a step; with too few, rows would come back without an answer and nothing would say so | Asked where a text is written, and not by the start |
| Words of a step's tables that no contract bounds make no address outside a table or a store | Read in the texts by two readers, with the same result, and not proved. What the compiler makes of them was not read |
| A step reads the picture that was meant for it | The graph has a value for each kept picture, and the plan's rules, which are proved, hold here as for every value that a step leaves for another |
| The bytes of a picture | Outside the claim. Every picture that was compared had the bytes of the authors' processor |
| The graph with pictures is the published model | Not proved |

**What the emitter does not ask, where it reads a picture's tables.** None of this is proved:
- It finds the table of a step's words by a fact whose condition it does not read. With a second kept picture the text could be wrong; it means to refuse that.
- Of the kept picture that a step reads it looks at the buffer and the format, and not at which places the contract names.
- It takes two numbers from facts of the contract without reading when those facts hold. From one of them it reckons whether the kernel has a place for every run of rows.
- Whether a start would refuse by itself a plan in which each chip makes its own patches nobody has looked at. The plan builder, which is not trusted, refuses it.
- It does not ask that the contract says the rest of what a picture's attention rests on. This target's contract says all of it. For one that lost a fact the emitter would still write a text.

#### The attention's sixteen texts
**Ten of them are on no list of believed kernels:** the four of a step with a picture, and the six that read the whole text's store. The check of a text refuses a program that calls one of the ten, so that their programs do what the contracts say is believed whole.
- Of the four it is written down what would have to be believed, and of the six not even that. The six were asked on no chip by themselves. At least three of them ran inside whole steps of the judged test servers.
- The four of a step with a picture were right in every check on one chip, by themselves, against the authors' mask, and every planted fault was seen. They ran as the kernel built from its source, which gives these texts byte for byte, and not from their files. With a request beside others whose numbers are none they were not asked.
- The six others, through the window, are those of [Gemma's text](05k-target-tpu-gemma3.md).

#### What was seen
- **The encoder,** on eight chips with the real weights, by itself: its rows were as near to the authors' own code in 32 bits as a rule set before allows, all eight chips held the same rows, and planted faults were seen. The file that a server would load was compiled apart from that run and has not run.
- **The words of the two test servers.** Their tokens lay on the average 0.004 under the best one of the authors' code in 32 bits, where 0.015 is allowed. The rule refuses another picture's rows, no picture, and a picture whose rows see only what stands before them. For a part of the answers a pass of our own stood in for the authors' code; over the answers that both judged they gave the same verdict.
- **A pass by this rule does not say that a picture's rows lie on their places to the last one, nor that the window is counted right.** With such faults planted on two MI210s it did not see them.
- By another and stricter rule both fail. Over the first server's answers the authors' own code in 16 bits fails it by more.
- **What those servers had that this target has not:** an encoder whose cut stood inside its text; older texts of the window's attention; an unproved part of the backend, which this tree does not have; and in one of them a step with a picture whose contract was not true of its programs. The four facts about a picture's rows stood in no contract of theirs.
- **A small Gemma with pictures on simulated chips** gives the words of a separate program. Plain operations stand there in the place of the pinned kernels.

#### What nobody has shown
Without these there is no claim.
- **Any word of this target.** Nine of its 27 programs have run nowhere: the eight of the steps without a picture, and one head.
- **A window beside a picture, in a whole step on a chip.** No judged answer reached position 1,024. Nor was a full store, a request that is set aside or a chat whose window pages are gone seen with a picture.
- **All 27 programs from one tree.** One tree writes their texts, but the files that this target pins were compiled from texts of two. The form that is claimed one day has to be repeatable.
- **The step with a picture in one program.** It is to become one, once the plan's rules can say that a program reads what it has just stored. Its words have to be judged anew then.
- The proved check of a text, asked of these programs, and the three parts of the emitter that have no proof.
- That no sum in the encoder can overflow.
- Each planted fault of the crates that this target moves, asked of this tree.
- No time and no speed is told.

#### How to check it yourself
- The plans and the cut: `tests/plans/tests/mesh_gemma_pictures.rs`; the texts: `mesh_gemma_picture_texts.rs`.
- The words of tables that nothing bounds: `tests/plans/tests/served/index_words.rs`.
- The small servers: [tests/tpu-sim](../../tests/tpu-sim/README.md).
