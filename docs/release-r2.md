# Release R2: what stands behind the MI210 claim, and at which commit

**In short.** All proofs stand at this commit, and the check of their assumptions is whole. 2,338 of 2,349 planted faults are refused, 11 have no answer, none was let through. Not carried to this commit: the speed of Gemma 3 with pictures, which missed one of three marks.

**A fault of this release, found on 30 December 2026: Gemma's text server loses the earlier text of chats.** From about the 65th conversation on, later questions of a chat often find nothing of it after a pause, and the server reads it all again: about every fifth, counted on main `985e0e1b`, which had the same fault; at the release itself as much text was read twice. The answers stay right by design, for lost text is read again and never guessed; that was not measured on such questions. The first word comes later. Main has the cure (`4a30e2fda0e2dc84c05f03b86c1e116e010ad5ef`), this release has not. [What was measured](../engines/gemma3/mi210/SPEED.md#chats-that-lost-their-text). No other server of the release has it: the setting behind it is on for Gemma's text alone.

**The commit.** `2e281ca9a322fc6dfcda535f3ca3da26bd4a6c8e` (it stands on a branch of its own, not on main). It is main's `f402a5be9cbfe3ae5b1057fe854143a2a7161df9` of 29 December 2026, 12:07 PT, and one later commit of main, `02cc040fc6f7716bc3309c112d097ae7a2218802`.
That one cuts a lemma of an example run (`lemma_host_work_on_past`) in two, so that the check of its assumptions gets an answer. It changes no code of the server. Four verified crates read the changed file, all of them example runs: `coral-witness-miniature`, `-block`, `-one-gpu` and `-two-gpus`. It had to be taken: the lemma's statement is not the same as before.

**How a result reaches this commit.** By one of two ways, and each row says which:

- *asked here*: the run read this very commit;
- *equal text*: the run read another commit, and a program found every file that the result rests on byte for byte equal at both: the crate, all crates below it, every other file that its compiler read, the toolchain and the pinned tools.

| Evidence | Read at | How it reaches R2 | Result |
|---|---|---|---|
| Proofs, 34 of the 73 verified crates | `33c8327e6cb735d52011ae802ec6106a43c1f6dc`, main's run 52604782820, every crate from nothing | equal text | proved: 13,517 functions, 0 refused |
| Proofs, 35 more | `f402a5be`, each crate from nothing, in the build pool | equal text | proved: 21,228 functions, 0 refused |
| Proofs, the four example runs that read the changed file | `2e281ca9` itself, from nothing | asked here | proved: 6,286 functions, 0 refused |
| **Proofs in all** | | | **73 of 73 crates, 41,031 functions, 0 refused** |
| No lemma assumes something impossible: every file of the 73 crates, 2,706 files in 371 parts | `f402a5be`; the four example runs at `2e281ca9` | equal text; asked here | 23,788 functions with assumptions asked, 0 of them empty, 0 undecided, 0 not run. Weaker for 20 of them: with the definitions that the proof unfolds first the solver ended at its limit, and it decided without them, so a contradiction that only they show would not be seen. Not asked: functions that no Verus build contains |
| Planted faults: each has to be refused | `f402a5be`, run 52603521875; 30 at `2e281ca9` | equal text; asked here | of 2,349 faults 2,338 refused: 2,308 in the run, 21 that its clocks had cut and 9 with a mended text in runs of their own. **11 without an answer.** 0 let through |
| Planted faults, the 19 in three example runs that read the changed file | `2e281ca9` itself | asked here | 19 of 19 refused by the proof, two of them with a mended text |
| Llama 3.1 8B on two MI210s, speed beside vLLM 0.34.0, 1 and 3 users | `f402a5be` | no server, kernel or plan file differs at R2 | ahead in words a second: 1.145 times, at least 1.025, and 1.268 times, at least 1.148; read twice, by two programs. Narrow at 1 user. Answers checked: 344 a side, none of 66,729 tokens more than 1 under the best |
| The same, 8, 12, 24 and 32 users | `f402a5be`, played whole, since a shorter look was refused: one step size took 1.033 times as long as at `396f680f`, 1.029 was the limit | no server, kernel or plan file differs at R2 | ahead in words a second: 1.362, 1.417, 1.504 and 1.492 times, at least 23.6 %, 28.8 %, 42.0 % and 34.4 % ahead; read twice, by two programs. Against it: at 32 users more short questions wait over 3 s than with vLLM, about 4.4 a start for 3.3 (the two programs differ by one question). Answers checked on 288 questions: none of 56,700 tokens more than 1 under the best, the farthest 0.22. Not asked: the other answers that ended by themselves |
| Gemma 3 text, speed: ahead of vLLM 0.34.0 at seven loads | `396f680f` | 14 starts at `f402a5be`, all marks met: no slower than `396f680f` by more than 3 % over all loads. No new lead over vLLM is measured, and nothing is said of one load alone. The seven loads could not show the fault above: they are recorded sessions, and none brings the server's own answers back | whole request 1.012 times as quick, first word 0.985. At 32 users that look was lower (first word 0.890), so both loads were asked again. At 24 and 32 users the release's server and `396f680f` were played one behind the other on the same cards, four sets each: words a second 1.001 and 1.007, whole request 1.000 and 1.007. The mean of each question's own first-word ratio is 0.924 at 24 users, not settled, and 1.065 at 32; the waits added up are level. Read twice, by two programs |
| Gemma 3 text, answers | `f402a5be` | no server, kernel or plan file differs at R2 | 88 answers of its own, none over the limit; 87 of 87 ends right |
| Whole plans of all four servers, the captured graph against the same launches one at a time: 17 plans | `2e281ca9` itself | asked here; all 17 are R2's own plans, by hash | 13,014 rounds, 0 differ; 907 of 907 kinds of planted mistake seen |
| Gemma 3 with pictures, speed | ahead of vLLM 0.34.0 at eighteen loads at `6184dd2c`, and in a look at `bb2dafda` | **not carried**: `f402a5be` was played beside `bb2dafda`, six starts a side with its one replay, and missed one of three marks | MISSED: with 32 single questions the longest wait for a first word was 1.067 times as long, some 80 ms, and 1.05 was allowed. Met: words a second 1.0003 times over seven loads, the lowest load 0.995. That mark rests on one wait of 96 in a start, so it may be chance; it is a miss all the same. The cause was sought once more and not found: the landing suspected, #26590, was not seen to do it, by eight starts a side (1.002, error 2.6 %; a true 8 % would pass so in 3 of 100); what came before it leans 4 % with an error of 3 to 4 %, neither shown nor cleared |
| Gemma 3 with pictures, answers | `f402a5be` | no server, kernel or plan file differs at R2 | 160 answers judged right, 0.0033 where 0.015 is the limit |
| Kernel contracts of the four MI210 servers (Llama on one card and two, Gemma text, Gemma with pictures) | by the digest of each contract's own bytes, whatever commit the card was asked at | every digest is in the list of `f402a5be`, and no kernel file differs at R2 | 1,511 of 1,511 answered, 0 faults: 1,390 for memory, numbers, neighbours and graph; 121 without neighbours, for the server makes no such step. 22 of them, all of Gemma with pictures, were asked twice: the first time the question left out lists that only launches read, so nobody had asked whether a captured graph keeps them. Asked again with every list laid: 0 faults, and the mix with an old list was refused in the 21 that have one. For the last, `attend_picture_rows`, both steps have the same list, so that question shows nothing there; its plan is not captured, so no served graph leans on it |
| Attention beside a text of 131,048 tokens or more | the same | the same | 169 of 169 |
| Attention at 19 lengths from 16 to 65,537 tokens, memory and numbers | the same | the same | 169 of 169, 0 faults |

## Open about the kernels

- No length between the 19 was asked, and none from 65,537 to 131,048 tokens.
- Beside the longest text the sharper numbers that show a lost own key were not used.
- The other plans of these servers were not compared. Many compared steps did not fill their plan, none had two pictures, and the weights and the page pool as a whole were not looked at.
- Nothing here is about an H100, nor about Llama with a draft head (`mi210-drafter`): R2 does not have that server, main got it later.

## Planted faults

A planted fault is a small mistake put into the code on purpose; the proof has to refuse it at the place that the fault names. Eight do not compile at R2, because their text uses names that the code has changed since. So the compiler refuses them, and the proof is never asked. No proof let one through.
Each, and one whose place moved, is asked again at R2 with a mended text of the fault alone. The code stays R2's to the letter, and the mended text plants the same mistake under the new name:

| Fault | What was mended | Answer at R2 |
|---|---|---|
| `coral-runtime-execution.mut-path-sent-ok-only` | field `by` is `runner_call` | refused by the proof, at the place it names |
| `coral-runtime-execution.mut-close-record-unread` | field `out` is `in_flight` | refused by the proof, at the place it names |
| `coral-runtime-execution.mut-reserve-no-place` | the type is called `Emitter` now | refused by the proof, at the place it names |
| `coral-runtime-session.mut-trace-ended-is-done` | function `end_was_read` is `ended` | refused by the proof, at the place it names |
| `coral-theorems.mut-release-past-rows-named` | field `invocations` is `steps` | refused by the proof, at the place it names |
| `coral-witness-block.mut-block-rounds-empty` | field `steps` is `invocations` | refused by the proof, at the place it names |
| `coral-witness-one-gpu.mut-one-run-empty` | field `steps` is `invocations` | refused by the proof, at the place it names |
| `coral-theorems.mut-back-rows-across-exits` | a renamed word (found later) | refused by the proof, at the place it names |
| `coral-theorems.mut-carry-exchanged` | it compiles; the place that has to refuse it moved, and the file named the old one | refused by the proof, at the place it names |

**Without an answer: 11 faults.** With the mistake in the code the solver ends at its limit in the module that has to refuse it, also when the fault is asked again at R2. So the proof neither accepts nor refuses it. No limit was raised, and R2 stays so. Later commits of main refuse ten of the eleven, some in another form, as their author reports:

| Fault | Where it has to be refused | On later commits of main |
|---|---|---|
| `coral-runtime-execution.mut-exact-without-misses` | `corollary_exact` | refused |
| `coral-runtime-execution.mut-physical-no-apart` | `lemma_duties_met` | refused |
| `coral-runtime-execution.mut-physical-no-host-built` | `lemma_runs_physical` | refused |
| `coral-runtime-session.mut-half-other-input` | `ExecutionState::close_ahead` | no answer there either |
| `coral-runtime-session.mut-request-slots-states-in-place` | `ExecutionState::batched_requests_now` | refused |
| `coral-runtime-session.mut-steps-of-another-store` | `batched_requests_of_steps` | refused (#26634) |
| `coral-runtime-session.mut-steps-past-their-places` | `batched_requests_of_steps` | refused (#26634) |
| `coral-theorems.mut-carry-any-port` | `lemma_start_port_is_own` | refused (#26717) |
| `coral-theorems.mut-cut-no-complete` | `lemma_unfinished` | refused (#26634) |
| `coral-theorems.mut-release-sent-unsaid` | `lemma_claimed` | refused (#26672) |
| `coral-theorems.mut-seen-other-looks-back` | `lemma_binding_seen` | refused (#26701) |

vLLM's side of Llama's speed rows is its saved starts of 28 and 29 December 2026, with settings that were frozen then. R2 is the fourth program of Coral's that is held against the same saved starts.

The rows of speed, answers and contracts are as their owners reported them. The rows of proofs, assumptions and planted faults are read from the runs' own logs.
