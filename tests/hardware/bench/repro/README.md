# repro: one command a comparison

Each script here plays Coral beside vLLM 0.34.0 on one deployment, at 1, 3, 8, 12, 24 and 32 active users, and draws the curve: tokens a second that
one user sees against tokens a second that a GPU makes.

```bash
DRY_RUN=1 ./mi210-llama31-8b.sh      # on any CPU, under a minute, nothing to install but Python 3 and curl
./mi210-llama31-8b.sh 0,1 2,3        # on GPUs 0,1 and 2,3, with the environment below
```

Coral is built from this checkout, as it stands at HEAD ("Building Coral"), and nothing here names a commit: a run says itself, by git, which one it was.
The dry run plays stand-in servers and a small made-up load. It shows that the harness works, and nothing of a model or a speed.

| Script | Target of `coral serve` | Model | GPUs of one server |
|---|---|---|---|
| `mi210-llama31-8b.sh` | `mi210` | Llama 3.1 8B Instruct | 2 MI210 |
| `mi210-gemma3-27b-text.sh` | `mi210-gemma3` | Gemma 3 27B Instruct, text | 2 MI210 |
| `mi210-gemma3-27b-images.sh` | `mi210-gemma3-pictures` | Gemma 3 27B Instruct, a picture in each request | 2 MI210 |
| `h100-qwen36-fp8.sh` | `h100-qwen36-fp8-mtp` | Qwen3.6 35B A3B FP8 | 1 H100 |
| `h100-deepseek-v4.sh` | `h100-deepseek4-drafts` | DeepSeek V4 Flash | 4 H100 |
| `h100-deepseek-v2-lite.sh` | `h100-deepseek-v2` | DeepSeek V2 Lite Chat | 1 H100 |

A script whose `NOT_READY` is not empty refuses a real run and says why; its dry run goes.

## One line starts a server

`./coral` (in the folder that holds Coral's `Cargo.toml`) builds and starts a standalone server for any target in the table above, without vLLM and without running a benchmark load:

```bash
./coral serve h100-deepseek-v2 /path/to/model
```

On 30 December 2026, `./coral` started all three MI210 targets on two MI210s each (two starts each, inside Slurm) and they answered; no H100 has run a server that it started.

`./coral` reads the target's start line from its script here, runs `lib/build_coral.sh`, pins the weights on first use, and runs `coral serve` on `127.0.0.1:8000` (or the address you pass). Targets without a script here, such as `h100` (Llama 3.1 8B on an H100), are refused by name because they have no build script or tested start line. For requirements, host memory, GPU leases, weight pinning (`coral.pins`), options, manual commands, and troubleshooting, see [docs/getting-started.md](../../../../docs/getting-started.md).

## The method

- **The load** (but for the pictures' script, whose sessions are drawn pictures with passages of SQuAD 1.1, CC BY-SA 4.0). 100 recorded coding-agent sessions with 467 requests: public runs of
  [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) (CC BY 4.0), cut at the lengths of
  sessions recorded by [TraceLab](https://huggingface.co/datasets/UW-SyFI/TraceLab) v0.0.1, by uw-syfi ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). `load/pool.json` and `load/runs.tsv` hold no text of either set: which runs and which steps
  of them make a session, picked and cut by us. The same sessions for every model, through its own chat form and tokenizer.
- **A level.** N users share one fixed pool. A user takes the next session, plays it whole, the next request the moment the answer before it is over, and
  takes another. Every level plays every session, so every point has the same prompts.
- **An answer** is over at the recorded length, where the client hangs up, or sooner if the server ends it. No request says a length. The next request
  carries the recorded answer, not the server's, so both servers read the same prompts.
- **Two starts a side**, each on a fresh server with an empty prefix cache: every level once by both servers, then every level again with the two in each
  other's place (second for first, or on the other GPUs). A figure of one start a side stands after half the time.
- **One user:** the tokens behind an answer's first packet over the seconds that they took. The first packet's own tokens are not timed, for a server can
  send several in it. **One GPU:** the answer tokens that came while all users were busy, over that time and the GPUs; the whole level beside it.
- **Nothing is left out** for its number. A start that broke is set aside with its reason and played again.
- vLLM's start lines are the best that were found for such sessions. What the two servers are known to differ in stands in `differences` of `deployments/<deployment>.json`.

## What a real run needs

| Name | What |
|---|---|
| `OUT` | a folder for the results |
| `DATA_DIR` | a folder for the load; `lib/prepare_data.sh` fetches and builds it there, and refuses what has another SHA-256 |
| `MODEL_DIR` | the model's weights, of the repository and revision in `deployments/<deployment>.json` (`hf download REPOSITORY --revision REVISION --exclude "original/*" --local-dir DIR`), and nothing else: vLLM loads every weight file that lies there |
| `CORAL`, `CORAL_KERNELS`, `CORAL_OBJECTS` | the server that was built from this checkout, its kernels and their objects; "Building Coral" below makes them. A server of another commit is refused |
| `CORAL_CHECKPOINT` | a folder with the same weight files, after `"$CORAL" pin <target> DIR` with the very server that you built (it makes the rotary table and lists a digest of each file; a server of another commit can refuse that list); the target is the word behind `serve` in the script: `"$CORAL" pin mi210 DIR` for Llama. Hard links to `MODEL_DIR`'s files save the space; `MODEL_DIR` itself has to stay without the new table |
| `CORAL_GPU_LEASE`, `SLURM_JOB_ID`, `CORAL_REQUIRE_GPU_LEASE` | on a dedicated machine outside Slurm, leave all three unset. Inside a Slurm job, `CORAL_GPU_LEASE` must equal `SLURM_JOB_ID` (the scripts set it from `SLURM_JOB_ID` when unset). Set `CORAL_REQUIRE_GPU_LEASE=1` on a managed cluster to refuse starts without a matching lease |

**On MI210s** also:

- `ROCM`, `HIPBLASLT`, `RCCL`: Coral reads ROCm's files itself and refuses any but those that it names. They are those of ROCm core 10.2.0-2
  (`stable.repo.amd.com/rocm/core/packages/rhel9/x86_64`: `amdrocm-runtime10.2`, `-base10.2`, `-sysdeps10.2`, `-profiler-base10.2`, `-llvm10.2`, `-blas-host10.2`,
  `-blas10.2-gfx90a`) and of the el8 packages of 7.2.0 (`repo.radeon.com/rocm/rhel8/7.2/main`: `rccl-2.27.7.70200-43.el8`, `rocm-smi-lib-7.8.0.70200-43.el8`); the
  packages of other systems hold other files. `ROCM` is the folder that has `rocm/core-10.2` and `rocm-7.2.0` in it, `HIPBLASLT` its `rocm/core-10.2/lib`, `RCCL` its
  `rocm-7.2.0/lib/librccl.so.1`. To unpack the RPMs without installing them, run `rpm2cpio FILE | cpio -idm` in an empty folder (on Rocky Linux; Ubuntu does not include either tool by default), then set `ROCM` to that folder's `opt`, `HIPBLASLT` to `$ROCM/rocm/core-10.2/lib`, and `RCCL` to `$ROCM/rocm-7.2.0/lib/librccl.so.1`. Where these packages are installed for the whole system, one step comes first: [ROCM-INSTALLED.md](../../../../server/devices/mi210/ROCM-INSTALLED.md).
- `CORAL_RCCL_TUNER`, `VLLM_RCCL_TUNER`: our RCCL plugin, which picks the way of the all-reduces, in the build that each server takes: Coral's has sums of its own besides; "Building Coral" makes both.
- `VLLM_IMAGE` (vLLM's container as an Apptainer file: `apptainer pull vllm.sif docker://vllm/vllm-openai-rocm@DIGEST`, the digest of `containers` in `deployments/<deployment>.json`).

**On H100s** also: `VLLM_SETUP` (a folder whose `venv` holds the packages from the lease kit's `vllm-requirements.txt`, kept at the published-result versions despite known vulnerabilities; use it only for this comparison with servers bound to `127.0.0.1`, and never run `transformers serve` from it), `VLLM_NVCC` (the CUDA compiler that vLLM
builds kernels with) and `VLLM_KERNELS` (a folder where it keeps them). `CUDA` (the folder of `libcudart.so.13`), `CUBLASLT` (that of `libcublasLt.so.13`), `NCCL` (the file
`libnccl.so.2`) and `CORAL_NCCL_TUNER` (our plugin for NCCL, for the four GPUs of V4) come out of "Building Coral".

All names that are missing are told at once, before anything is fetched. A real run also uses `curl`, `taskset`'s and `setsid`'s package util-linux, and on MI210s `apptainer`
and `rocm-smi`; `CORAL_HOST_GB` and `VLLM_HOST_GB` in the script say the free host memory that a start needs, `versions.driver` the driver of our runs. Disk: 10 GB for the
build of Coral on MI210s, 11 for all three deployments in one folder, 8 for V2 Lite on an H100 and some 5 more for V4's compilers and objects, 2.3 for the load, 9 for vLLM's container, and the weights (Llama's are 16 GB). Llama on four MI210s took 25 minutes for the level of 1 user, 41 for 1 and 8.

### Building Coral

From a clone of this repository, on any Linux machine with `rustup`, a C++ compiler and Python 3.12; no GPU is needed. The server
that came out on Ubuntu 24.04 asks for glibc 2.34 or newer where it runs:

```bash
tests/hardware/bench/repro/lib/build_coral.sh mi210-llama31-8b BUILD    # the server took 8 minutes with 8 processors
. BUILD/coral.env                                                             # CORAL, CORAL_KERNELS, CORAL_OBJECTS, and the tuners and libraries
```

It builds what is committed at HEAD, and refuses changed files. The server goes through the checkout's own `node-build.sh`, which refuses every test switch and leaves a record beside
the binary with the commit in it; a run starts no server without that record, and none of another commit. Then the served plans are asked which kernel objects they launch
(`lib/served_objects.sh`, some minutes of `cargo` the first time), and each is built out of public compilers and held against the sum in its manifest. For an MI210 those are 30
to 39 objects, which took under 3 minutes on Ubuntu 24.04, the fetching of the compilers included.

For an H100 NVIDIA's compiler runs in the public image that the kernels' own `toolchains.json` names. No docker is needed: the image is fetched by its digest and unpacked, and
[proot](https://proot-me.github.io), a public program that needs no rights, shows it to the compiler as its whole system (`lib/run_in_image.py`). The command also fetches NVIDIA's
three libraries from PyPI, and builds our plugin for NCCL. From an empty folder and with 8 processors, V2 Lite
took 29 minutes on a machine that others used too, the server the most of it.

`USERS="1 32"` plays those levels alone. `SERVER_BIND_1`, `CLIENT_BIND_1` (and `_2` for the second set of GPUs) are commands put before a server and its client, such as
`numactl --preferred=1 taskset -c 64-95`; give both sets the like. The same command again plays only the starts that lack.

## What a run leaves

`OUT/grid.svg` and `OUT/grid.html`, a panel for each deployment that was played, and in `OUT/<deployment>/`:

- `scores.md`, `scores.json`: every number, and pass or miss by the four metrics of [the bar](../../../../docs/development.md#the-performance-bar), level by level; beside it the waits that the bar does not see, which judge nothing. `lib/second_score.py`, which shares no code with `lib/score.py`, has found each of them again.
- `{coral,vllm}/c<USERS>/start<K>/`, one start:
  - `start.json`: which server this was: version (Coral's is the commit of its build), start line, commit of this harness, GPUs, SHA-256 of the load
  - `summary.json`: the client's own numbers, with `start.json` as `about`
  - `requests.jsonl`, a line a request: `session`, `turn`, `user`, `prompt_tokens`, `recorded_tokens`, `prompt_sha256`, `sent` and `end` (seconds of the clock),
    `answer_tokens`, `how` (`hung up` or `ended`), `repeated_tokens`, `first_token_s`, `packets` (`[[milliseconds behind sent, tokens], ..]`), and `error` where one was
  - `answers.jsonl`: `[session, turn, [token ids]]`; `lib/accuracy.py` reads them with the scores of a reference model
  - `metrics.0`, `metrics.1` (the server's counters before and after), `server.log`, `client.log`, `warm.log`, `server.exit` (the exit code; 143 is an end by the SIGTERM that the harness sends)
- `fault<N>-start<K>/`: a start that broke, with its reason in `fault.txt`.

## Who waits longer

The bar's medians and p90 do not see long prompts that stand still, for most requests are short. A rule for Gemma that put prompts off while a crowd waited passed all four
over vLLM in every start, and doubled the summed waits for a first token at 24 users. So a change of which request is read next is played beside main and asked one thing more:
`lib/harm.py NEW MAIN` holds its scored run against main's and vLLM's at each level, by the mean first token, the same for requests that add over 8,192 tokens to their session, the longest wait among those,
and the level's seconds. Over both by more than the spread, the change does not land. This load has no pauses; the change is played where users pause as well.

## The files

| File | What it does |
|---|---|
| `<deployment>.sh` | both servers' start lines, environment and what their logs have to say; nothing else |
| `deployments/<deployment>.json` | what a comparison takes from others: the model's revision and the SHA-256 of its files, vLLM's versions, the libraries, the container, the sum of vLLM's start line; and the known differences of the two servers |
| `load/data.json`, `load/pool.json`, `load/runs.tsv` | the public data's revisions and sums, the sessions by the public runs' names, the SHA-256 of each load |
| `compilers.json` | the public compilers and libraries that Coral's kernels are built with |
| `lib/prepare_data.sh` | fetches and builds the load |
| `lib/run_sweep.sh` | starts, warms, plays and stops the servers, level by level |
| `lib/client.py`, `lib/warm.py` | play one level, and the requests before it that are not counted |
| `lib/score.py`, `lib/second_score.py`, `lib/accuracy.py`, `lib/plot_grid.py` | the numbers, the answers, the plots |
| `lib/readme_picture.py` | redraws the README's speed picture, `docs/assets/pareto.svg`, from `lib/readme_picture.json`; `--check` says whether the two agree |
| `lib/harm.py` | two scored runs, a changed order of requests and main's: does anybody wait longer than with both main and vLLM |
| `lib/sums.py` | holds files and vLLM's start line against `deployments/` and `load/` |
| `lib/build_coral.sh` | builds Coral at this checkout's HEAD |
| `lib/build_tuners.sh`, `lib/build_h100_files.py` | the two builds of our RCCL plugin; our NCCL plugin, and the libraries of NVIDIA's that the server opens |
| `lib/served_objects.sh`, `lib/build_kernels.py` | ask the served plans for the kernel objects that they launch; build those |
| `lib/toolchains.py`, `lib/run_in_image.py` | fetch the public compilers by their sums; run one in its image, without docker |
| `lib/stand_in_server.py`, `server-lines/`, `lib/test_*.py` | the dry run's servers, the lines of real servers' logs that they say, and the tests |

No session text, weight, picture or log is in git.

## A new deployment

A new script, a new file in `deployments/` and one or two in `server-lines/`, and no line in `lib/`. The script sets `DEPLOYMENT`, `TITLE`, `GPUS_PER_SERVER`, `SIDE_BY_SIDE` (whether one host holds both
servers at once), `POOL`, `CONTEXT_TOKENS`, `END_TOKENS`, `CORAL_HOST_GB`, `VLLM_HOST_GB`, `READY_SECONDS`, `NOT_READY`, and for each side the arrays `*_ENV` (all that
the server gets beside PATH, LANG, USER, HOME and TMPDIR), `*_COMMAND` (the whole command), `*_SAYS` (regular expressions that its log has to hold once it answers) and, where it
wants folders, `*_FOLDERS`. `{NAME}` stands for a value of this machine: `{PORT}`, `{GPUS}` (as the server's runtime names them), `{RANKS}` (0 to one less than the
count), `{LOGS}` (the start's own folder), `{HOME}` (an empty one), `{REPRO}` (this folder) and any variable of the environment. So a script's words are the same on every machine and
have one sum; that of vLLM's line is held in `deployments/`. After a change of it on purpose: `SEAL=1 ./<deployment>.sh`.
