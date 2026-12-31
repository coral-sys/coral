# main-on-card

Runs one commit of main, as the server that would be served, on one MI210, and beside it a signed binary. It reports and blocks
nothing. A timer on the control host starts it every four hours on the newest green main; a release cut runs it by hand.

```sh
bash run.sh COMMIT                  # one commit of main, all 40 digits
bash run.sh COMMIT --base COMMIT    # beside another signed binary than the first of BASES
bash run.sh green                   # the newest commit whose tests on main passed, if the newest Verus run on main did too
bash run.sh COMMIT --no-job         # build, stage and upload only
```

## What one run does

1. On the build machines (`on-pool.sh`): the commit's own `node-build.sh`, so no test feature, with its `Cargo.lock` kept; and the
   list of code objects that the plans of every served target of the card name; one that `OBJECTS` lacks ends the run by its manifest's name. Then the guard, the code objects and the upload.
2. On one node, at most 30 minutes, about 20 of them used (`job.sh`): five cold starts, each with no option, an empty home
   and TMPDIR of its own, and an environment of eight names that `job.sh` writes out: what a node or Slurm sets reaches no server. All logs
   go to the node's memory and home at the end; also when the job is cut off, within 30 s, with nothing left behind.
   - Main: the 968 reference tokens on the fresh server (`words.py`), then SIGTERM. A fault ends the job.
   - The trace (32 users, 303 requests), by turns: base, main, main, base. No other engine runs. On a machine that stands still often: main and
     base once more, if the limit has room.
3. `judge.py` judges the logs, appends a line to `table.tsv` and says whom to tell.

| State | When | Mail |
|---|---|---|
| `clean` | nothing wrong; the line holds the ratios | none, or `MAIL_SLOW` when the running mean is low, or `MAIL_OWNER` when four runs in a row were scattered |
| `RED` | main refused to start, gave another token, failed a request or did not stop with 0 | `MAIL_RED`, with the range from the last clean commit |
| `void` | the node, an input or the base is at fault | `MAIL_OWNER` |
| `skipped` | too few idle nodes, no green main, a run still going; the reason stands in the line | none |
| `no build`, `lost` | no build, no upload; no logs, no verdict, `run.sh` stopped, or a cluster that does not say that the job ended | `MAIL_OWNER` |

## What it does not say

- **Speed from one run.** Two passes each see a loss of about 1 %. Only the mean of the last four clean runs against the same base
  counts: under 0.990 in tokens a second or in a time a token it is a mail. The first token is shown and not judged.
- **A loss on a machine that stands still.** Some hosts stop for 20 ms about every second, for a while. `stops.py` counts stops of 5 ms and more
  over the trace; over 0.5 a second, or when nobody counted, the run is `scattered`: its ratios stand in the table and stay out of the mean. Tokens, plans and exits count as always.
  Tried for 30 s on a machine with most processors busy: 30 counted of 30 planted stops of 20 ms, none with none planted. A planted stop halts the
  clock alone, so that it sees a real one is not shown by this.
- **The sign-off's ratios.** Kinds of nodes differ, 16 cores or 128, so runs share a mean only when their `kind` is the same. `PARTITION` says
  where a run goes.
- **That a step ran as a replay.** The served build does not count that. `plans` is the server's own line at its start, on how
  many plans it has, the ones that load the weights and change the block table among them; `replays_used` therefore says `not read`.
- **That a differing token is a wrong one.** `reference-words.json` holds one GPU's tokens for the plans and kernels of its day. A change of
  either can turn a tie: then look at the scores first, and bring a new list with that change. The commit's own list is used.
  A change that adds or takes away step sizes changes in which step a short prompt is read, and so its rounding. Who changes the sizes says so in
  the request's text and has this list asked before it lands, with no option and with `--draft-tokens 0,1`.
- **The last tokens of four requests.** Two starts of one commit part there, near ties. The list marks each with `varies_from`: the tokens before it are compared, the
  others are printed as `VARIES`.

## Settings

Names of machines, accounts and paths stand in a shell file outside the repository: `MAIN_ON_CARD_ENV`, else
`~/.config/coral-lease/main-on-card.env`. `../lease-kit/login.sh` reaches the cluster, with its own settings file.

| Setting | What |
|---|---|
| `REPO`, `GITHUB`, `GH` | a clone whose `origin` is main's, `owner/name`, the command that reads GitHub as `gh` does |
| `LOCAL`, `REMOTE` | folders for the table and the runs, here and on the cluster |
| `SITE` | a shell file for the job: `CHECKPOINT`, `ROCM`, `LT_ROOT`, `TRACE_DIR` (`trace.csv`, `corpus_s1.txt`), `TRACE_CLIENT` (request-factory's `session_runner`), `TRACE_CLIENT_SHA256`, `TOKENIZER` |
| `OBJECTS` | a folder that holds the code objects, found by their SHA-256 |
| `BASES` | the signed binaries, a line each: commit, its `coral/` on the cluster, binary, SHA-256, folder of code objects |
| `PARTITION`, `SUBMIT_OPTIONS` | where and with what to submit |
| `MAIL_RED`, `MAIL_SLOW`, `MAIL_OWNER` | who is told |
| `LEAST_IDLE`, `MINUTES`, `QUEUE_S`, `POLL_S` | 4 nodes, 30 minutes, 1,200 s, 20 s when not set |
| `JOB_S` | seconds beside `QUEUE_S` after which a job is given up and told to end; `MINUTES` and 10 more when not set |

It also defines five functions: `on_pool COMMIT LOG COMMAND...` runs a command in a checkout of the commit on a build machine, with
its output in LOG, and returns its exit code; `to_cluster DIR/ DIR/` and `from_cluster DIR/ DIR/` copy a folder's content;
`mail_to BOXES SUBJECT` mails its input; `beat` is called when a run ended well or was skipped with a reason.

Test, without a card: `python3 -m unittest coral/tools/hardware/main-on-card/test_main_on_card.py`. It judges the logs of two real clean runs
with planted faults, and runs all of the above on stand-ins.
