# compared-replays

One round of comparisons on the MI210s, by a program. A captured graph has to leave the bytes that its launches leave one at a time (trust assumption `graph-faithful-replay`); `release/replays/mi210` lists the plans
that a card compared, and `judged/` there the files of the capture and launch code that changed since. An `owed` line says that no card compared such a file. A round compares every listed plan again at the newest commit
of main and takes all those lines out.

```sh
bash run.sh                    # a round, if a file is owed
bash run.sh --now              # a round in any case
python3 round.py owed          # what is owed in this checkout
python3 round.py judge DIR     # the verdict of a round's raw logs, again
```

## What a round does

1. On the build machines (`on-pool.sh`): the five test programs of `tests/fake-driver/tests/graph_order*`, the line of each step plan (`tests/plans/tests/compared_plan_lines.rs`), and the code objects that the plans launch.
2. `round.py lay` makes a folder for each run of `runs.toml`: fifteen, one for a single card and fourteen for a pair. It refuses a program whose bytes are not its sum, and says which listed plans the commit has no more.
3. On a card, `node.sh`: it stops before the first round if the program names other plans than the commit has. Then the rounds, the planted faults, and a second judge over saved copies, which has to refuse four planted changes first.
4. `round.py judge` counts rounds, differing rounds and planted faults anew from the program's own lines. A run without an end, with one odd round, with a fault not seen, or with too few rounds is not clean.
5. `round.py write` writes the lists: the line `# round:` of each, each plan's line, `programs.txt`, `compared/`, and `judged/` empty. It writes nothing unless all runs are clean. Then one request is opened.

What differs goes by mail to `MAIL_RED` while the other runs go on. No list is written then.

## What it does not say

- A step that is not in `runs.toml` is not compared. Many steps do not fill their plan; the head of each list says which.
- What the rounds cannot show is in the trust assumption.
- The prose of a list's head (how each plan was played) is a person's. Whoever changes `cases` changes it too.

## Settings

Machines, folders and boxes stand in a file outside the repository: `COMPARED_REPLAYS_ENV`, else `~/.config/coral-lease/compared-replays.env`.

| Setting | What |
|---|---|
| `REPO`, `LOCAL`, `REMOTE` | a clone whose `origin` is main's; the folders of the rounds, here and on the cluster |
| `LLAMA_CKPT`, `DRAFTER_CKPT`, `GEMMA_CKPT` | the pinned checkpoints on the cluster; the second has Llama with its drafter |
| `OBJECTS`, `ROCM`, `LT_ROOT`, `RCCL`, `TUNER`, `SCRATCH` | on the cluster: the folder of code objects, ROCm, the matrix library's folder, the collective library, the tuner plug-in, a folder with 60 GB free |
| `MAIL_RED`, `MAIL_OWNER` | who hears of a byte that differs, and of a round that did not happen |
| `on_pool COMMIT LOG COMMAND..`, `remote COMMAND`, `to_cluster FROM TO`, `from_cluster FROM TO` | functions: a build machine, the cluster, and copies there and back |
| `hand_in FILE` | gives the runs to who keeps the cards: a line each with name, GPUs, minutes and folder; there `bash node.sh .` runs, behind what is timed |
| `mail_to BOX SUBJECT`, `open_request TREE COMMIT VERDICT OWED` | a mail, its text on the input; a request from the checkout with the new lists |
