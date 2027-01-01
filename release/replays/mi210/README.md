# The compared replays

A card ran captured step plans as whole replays and launch by launch, and the bytes were the same. These files say which plans, by which program, and what
of that program's code has changed since. `tools/replay_sources.py`, which hygiene runs, holds the tree to them. **No server reads them:** they are the evidence for the card
(trust assumption `graph-faithful-replay`), and not for one deployment. So a plan that changes, or another number of pages, needs no new line. What a card needs is one comparison for
each number of GPUs, of the longest plan and with the collectives that it has, anew when the vendor's runtime files or the code that captures and launches change.

| File | Says |
|---|---|
| `one-gpu.txt`, `two-gpus.txt`, `drafter-two-gpus.txt`, `gemma3-two-gpus.txt`, `gemma3-pictures-two-gpus.txt` | for how many GPUs (`gpus 1`), and each compared plan of Llama 3.1 8B, of the same with a trained drafter, and of Gemma 3 27B without and with pictures, with the job and the commit of the program that compared it. `tools/hardware/compared-replays` writes them |
| `programs.txt` | for each of those commits, the digest of its capture and launch code and of the ROCm files it ran with |
| `runtime-files.toml` | the list of the vendor's runtime files that this card opens. Whose GPU it is stands in `std/devices/mi210/vendor.toml`. `std/devices/mi210/tests/pins.rs` holds both to what is opened. A change of what only another card's two files claim leaves these comparisons good, and so does one of a crate that nothing of this card is built with |
| `compared/<digest>.txt` | what the digest of the code is of, a line a file. Its own SHA-256 is its name |
| `judged/<path with / as __>.txt` | for one file that is not the compared one: who read all that changed in it since, and why the comparisons hold; or that a card owes the comparison, and since which commit |

**Each line judges one file's change by itself. That several judged changes are harmless together nobody signs; the next comparison on a card shows it.** At
most 6 changed files behind one comparison are judged; the others are owed.

**What is owed is said and holds nobody up.** A file that changed and has no line is refused. With an `owed` line it lands: no card compared what it does now, no reader judged it, and
each run of the check says so. The next comparison is made with main's newest code and pays for all that is owed: its commit takes the lines out. A release does not wait for it:
`tools/publish.py --package` and `tools/release_rehearsal.py` print, as `replay_sources.py --debts` does, for each card how many files changed since the comparison, how many of them
were judged by reading, how many nobody compared or read, and the oldest commit. That is no check and no pass. Only a record that cannot be read is an error there.

Which files: those that decide which launches go into a graph, with which bytes, how the graph is made, and which graph a plan invocation launches. A graph holds launches
alone, no upload, no readback and no wait. So the code that writes a step's block is not among them, nor `plan_events.rs`, whose order of events is proved for every plan.

- You change such a file: `replay_sources.py --judge --by WHO --why WHY` writes its line anew. WHY names the pull request and covers all that changed since
  the comparison, not only your change. The reader signs it.
- Nobody has read it: `replay_sources.py --owe --why '#N ..'` with the pull request's number, once for each card (`--target`). The line names the compared file and not yours, so the next
  change of the same file needs no new one.
- You move one: `replay_sources.py --moves` writes the line. It needs no reader when the bytes are the same.
- The file in `judged/` has the path that the source had when it was compared. So two changes of one source, or a change and a move, conflict in git.
- A new comparison is of whole lists, each list by one and the same code. Lists compared earlier may stay beside it: each is held to the code of its own program,
  with its own lines in `judged/`. A comparison brings new lines in the lists and in `programs.txt`; the output of `replay_sources.py --at COMMIT` without its last line is the new file of `compared`.
  The lines of `judged/` that nothing needs any more go, and the check names them.
- A program can show that a file is the compared one behind a change that makes no code: another layout (both sides through the same rustfmt), or another path (the paths of the moved
  modules put back). Then the digests are written anew by that program, on the compared side too, and no reader is asked. The program says that the set of changed files is the same before and
  after; if it is not, it writes nothing. Any other change, a new name among them, is a reader's.
- You put more files on the list (`REPLAY_PATHS` of `tools/needs_sign.py`): print each program's digest again with `--at COMMIT`, and put it and its file of `compared` in the place of the old. Git has those files as they were compared, so none needs a reader unless it changed since.
