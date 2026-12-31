# Lease kit

Scripts that take a freshly rented GPU node from empty to ready to benchmark one Coral commit C, with no manual
fixes. Every step is idempotent. The node check fails closed: it names each gap and exits non-zero.

Order: **bootstrap, stage, upload, preflight, launch.** Bootstrap and staging run at the same time: the node
installs its tools while the host packs C.

| Step | Where | Command |
|---|---|---|
| 1. stage the kit | host | `bash stage-kit.sh --commit C --out DIR --kit-only` |
| 2. bootstrap | node | `tar xf lease-kit-<C12>.tar -C /data && bash /data/lease-kit/bootstrap-node.sh` |
| 3. stage the build | host | `bash stage-kit.sh --commit C --out DIR --objects POOL... [--served FILE]` |
| 4. upload and build | host, node | `bash upload.sh --put 'CMD' --dest /data/up stage-<C12>.tar ...`, then on the node `bash /data/lease-kit/node-build.sh /data/up/stage-<C12>.tar` |
| 5. preflight | node | `bash /data/lease-kit/preflight-check.sh [--dry-run CMD]` |
| 6. launch | node | every GPU job through `WHO=<name> bash /data/lease-kit/gpulock.sh <gpus> -- <cmd>`. A speed comparison is played by its own pack and held to `../speed-comparison/fair.py` |

`/data` is the default `LEASE_ROOT`; set `LEASE_ROOT` to use another place. Every script puts `LEASE_ROOT/bin`,
cargo and `/usr/local/bin` before the caller's PATH and the venv's bin after it; `gpulock.sh` execs each job with
that PATH, so a job finds the same tools preflight found. To check a node laid out another way, pass
`--build DIR` and set `LEASE_VENV`; with no `pins/` next to the kit, the pins are derived from the newest build's
source. A branch build is the same steps 3 and 4
at the branch's commit; it gets its own `coral/<sha>/` dir with its own server binary and code objects.

## What each script does

- `bootstrap-node.sh [all|part...]` installs or checks, in parts that each log to `out/bootstrap/<part>.log`:
  the dirs `locks models runs out up`; curl, jq, git, ninja and flock; git `safe.directory` (an uploaded checkout
  belongs to another user, and git refuses it without this); the loader entry for `libcuda.so.1`; uv; the Rust
  channel of `rust-toolchain.toml` (fetched with Python's urllib when there is no curl); the vLLM venv at
  `vllm-requirements.txt`, with its ninja linked onto PATH (vLLM's FlashInfer JIT is silently disabled without it);
  the pinned cuBLASLt and NCCL, each checked against its digest; and the model weights, checked file by file.
- `stage-kit.sh` packs two deterministic tars (sorted names, fixed times and owners, so the same inputs give the
  same digest). `lease-kit-<C12>.tar` is this kit at C plus `pins/`. `stage-<C12>.tar` holds the source of `coral/`
  at C, the whole `tests/hardware/bench/` dir and the code objects. For each manifest of the target it
  finds the object whose SHA-256 equals the manifest's `code-sha256` in any `--objects` pool: a base code set, the
  per-commit delta, or a single extra object. It refuses, naming each manifest, when an object is missing.
  With `--served FILE` (the code digests that the served plans name, one a line) only those must have an object; every
  other manifest without one is printed and listed in the stage's `code/SERVED`, which preflight judges by. An MI210
  stage always takes `--served`: only then does each manifest get its object as `<entry>.hsaco`, the name the server reads,
  also when two manifests pin one object. The shorter list is safe: the server itself refuses to open when an object that
  its plans name is missing (`runtime/serving/src/opened.rs`, `has_code`). The list comes from the program, for every
  served target of the card; in `coral/` at C:

  ```sh
  cargo test -q -p coral-test-plans --test served_objects -- --nocapture > objects.log &&
    awk '$1 == "SERVED" {print $2}' objects.log | sort -u > served.txt
  ```
- `node-build.sh` checks the stage tar's file list and lays the build out. Its `Cargo.lock` starts as `coral/outside.lock`, the
  tracked entries of every crate from outside, with version, source and checksum. Cargo adds our own crates, and
  `tools/outside_lock.py judge` refuses an outside crate that is not in the file or is another one there. A node without these crates
  in its cache downloads them, held to the checksums. It then builds Coral's server
  (`cargo build --release --locked -p coral-cli --bin coral`) with `tools/served_rustc.sh` in front of rustc for every
  crate. That wrapper reads the arguments rustc gets and refuses the build when one sets a planted control, Verus' ghost
  cfg or the fake driver, whether it comes from `RUSTFLAGS`, a cargo config, a feature or a build script. It also refuses rustc's
  unstable arguments (`-Z`), `RUSTC_BOOTSTRAP`, with which a stable rustc takes them, and a `RUSTUP_TOOLCHAIN` that is not the pinned one. The script then
  checks the release tree: `cargo tree` of the server's normal dependencies with their features must name no test,
  development or planted-control feature (`test-support`, `dev-serve`, `hw-smoke`, `test-*`, `mutant`), so the binary
  links nothing a test needs. No crate of the workspace may have any feature but `default`, so a served binary does not
  know `coral serve`'s flag `--unverified-test-build`. It keeps the binary as
  `bin/coral-server-<C12>`, named by the commit it was built from, and writes `SHA256SUMS`. Beside it goes its record,
  `bin/coral-server-<C12>.served`: the binary's SHA-256, the commit and the SHA-256 of the wrapper. The whole lock of the build is kept as
  `bin/coral-server-<C12>.Cargo.lock`, and `SHA256SUMS` has its digest. A planted control leaves
  no mark in a binary, so `tools/served_build_guard.sh binary` refuses a binary whose record is missing or does not match.
  Copy the two together.
- `preflight-check.sh` checks tools, dirs, locks, Rust, git, the pinned library digests, and every build (its code
  objects against its manifests, the bench files against the stage list, `bench_openai.py preflight`, the server binary and its record). It also
  checks the vLLM packages and ninja, the weight stamps, the GPUs and libcuda, and runs an optional CPU dry run at C
  (`--dry-run`, run with `BUILD` set, for example a grid check). `--cpu` skips the GPU checks.
- `upload.sh` (host) copies files to the node through a caller-given copy command, at most `--jobs` (default 4)
  at once across every caller sharing its slot locks, and exits 1 naming each copy that failed. A parallel uploader
  whose node side keeps a small database fails with "database busy" at about 16 streams; a copy is never retried.
- `gpulock.sh` takes a per-GPU `flock` in `locks/` and refuses when the locks dir is missing. It never runs a job
  unlocked.
- `login.sh` and `job-devices.sh` keep GPUs hidden outside a lease (section "MI210 login node").
- `mi210-hold.sh` and `mi210-join.sh` are the shared MI210 lease's hold job and join wrapper (section "Shared MI210
  lease").
- `verify-weights.sh` checks each model against its pinned list and writes a stamp that holds the list's digest, so
  a stamp from an older list does not count.

## Shared MI210 lease

MI210 work runs inside one long-lived lease: a hold job keeps one whole node (4 MI210s, 512 GB of host memory), and
every job joins it instead of queueing its own allocation. A worker joins the shared lease by default; submitting a
separate batch job needs a lead's OK (a dedicated latency benchmark, for example).

- `mi210-hold.sh` is the hold job. A site may cap a job's time below the partition's (24 hours where this was first
  used): the renewal chain makes the lease continuous across such caps. It writes `<lease dir>/current` (`<job id> <host> start=... end=...`), sleeps, and
  30 minutes (`MI210_RENEW_S`) before its end submits its successor with the same submit command and options
  (`MI210_SUBMIT`, `MI210_SUBMIT_ARGS`), so a lease is always live or queued. It is never dropped on idle. A
  `<lease dir>/STOP` file ends the chain. The lease's job id changes at each renewal: read it from `current`, never
  copy it into a script.
- `mi210-join.sh [--lease DIR] (--gpus N | --gpu-ids I[,J...]) --mem-gb G [--label TEXT] [--wait-start] -- <cmd>` (`--lease`, else
  `MI210_LEASE_DIR`: the lease's dir; each shared lease has its own) runs `<cmd>` on the lease's node, through `srun --jobid=<current job> --overlap` from a login host. `--gpus 1` is
  any one free GPU, `--gpu-ids 3` is GPU 3 alone; a bare number is refused (it could mean either). `--mem-gb` is the
  most host memory the command uses. It takes every GPU's
  `gpuN.lock` at once or none (writing `gpuN.who`), reserves the memory in `mem.budget` while the node's live
  reservations stay within `MI210_MEM_BUDGET_GB` (460 of 512), and while it waits prints
  `STALL <gpus|memory> <seconds> held by: <holders>` every 10 minutes, giving up after 6 hours (exit 75). The command
  gets `ROCR_VISIBLE_DEVICES` set to its GPUs' unique ids (GPU N is rocm-smi's index N; HIP's own order can run
  opposite), `MI210_GPUS` and `MI210_GPU_BUSES`, and no lock descriptor, so nothing it leaves running holds a GPU.
  The command runs in its own process group; when the join exits (the command's end, or a signal or timeout sent to the
  join alone) it stops that whole group (TERM, then KILL after `MI210_KILL_GRACE_S`, 30 s) before the locks and the
  reservation go, so nothing the command started stays on a GPU unlocked. Its exit code is the join's.
- A dedicated measurement on an otherwise idle node: `<dir>/reserve` holding `<label> <minutes>` gives the lease's
  first minutes after its start to the joins labeled `<label>` (other joins print `STALL reserved` and wait); the
  reserved job's success removes the file (a failing one keeps it, so it can retry inside its window). No file: no
  reservation. `--wait-start` queues a join for a lease that has not started yet.
- Packing: two heavy speed comparisons (about 185 GB of host memory each today) and two light one-GPU jobs fit the node at
  once. A job that needs the whole node (a latency benchmark) asks for 4 GPUs and waits until they are free.
- A standing daily slot: `<dir>/daily` lines `<label> <HH:MM>-<HH:MM> <gpu ids>` (UTC) give those GPUs to the joins
  labeled `<label>` in that window every day; `<label> <YYYY-MM-DD>T<HH:MM>-<HH:MM> <gpu ids>` books one dated window. From `MI210_DAILY_LEAD_MIN` (60) minutes before it until its end, other
  joins pick around them and a join naming one prints `STALL daily` and waits. A job already running on such a GPU
  keeps it: nothing is stopped.
- `test_mi210_join.py` tests both on the CPU (a stand-in rocm-smi, real locks, short waits).

## MI210 login node

The MI210 cluster's login node has GPUs of its own, and nothing of ours may open one outside a lease. So every HW
worker reaches it through `login.sh [-t SECONDS] '<remote command>'`, never plain ssh:

- The remote shell starts with `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` set and
  empty, so HIP and ROCr find no GPU.
- `apptainer exec|run|shell|test` adds `--contain` (a minimal `/dev`, without `/dev/kfd`) and the same empty
  variables inside the container, and refuses `--rocm` and `--nv`. This holds in child bash shells too. A vLLM import
  can start the GPU runtime just to read the device's architecture, so a "CPU only" check in the image is not safe
  without this.
- The host, user and key come from a local file, never from git: `CORAL_LOGIN_ENV`, else
  `~/.config/coral-lease/login.env` (`LOGIN_HOST`, `LOGIN_USER`, optional `LOGIN_KEY`). The account's own shell
  start-up files on the cluster are not edited: that would change the user's sessions too.
- Slurm copies the submitting shell's environment into a job, so a job starts with every device hidden. Its wrapper
  exports `CORAL_GPU_LEASE=$SLURM_JOB_ID`, then sources `job-devices.sh <gpu indexes>`: it checks the lease (refusing,
  with the devices still hidden, when `CORAL_GPU_LEASE` is not this job), sets `ROCR_VISIBLE_DEVICES` to those GPUs'
  unique ids and unsets the other two, and unsets `LD_LIBRARY_PATH`, `LD_PRELOAD` and `LD_AUDIT` (the login shell's
  modules set the first, and every pinned library open refuses a set loader variable). Inside a job the apptainer function passes every call through unchanged.
- `test_login.py` tests both on the CPU (a stand-in ssh that runs the remote command in a local bash, a stand-in
  apptainer and rocm-smi).

## GPU watchdog

Running it is mandatory for every shared lease (H100 or MI210), from the lease's first hour to its end. The lease's
lead sets it up when the lease starts and stops it when the lease ends.

`gpuwatch.py check` runs on the lease's node every 10 minutes from a timer (never a shell sleep loop). It is
read-only: it reads each GPU's utilization (nvidia-smi or rocm-smi), its lock and `.who` holder, whether that holder
lives, and the CPU time of the holder's process tree, and prints one `WATCH gpu<i> <state>` line per GPU:

| state | meaning |
|---|---|
| FREE | the lock is free, whatever the `.who` says |
| BUSY | the lock is held and the GPU or the holder's CPU time moved |
| IDLE | the lock is free and the GPU read 0% at this check and the last |
| STALE LOCK | the lock is held but the `.who` holder is dead or none is named |
| HUNG | the lock is held, the holder lives, 0% GPU at both checks, no CPU progress, same holder pid |

The flock is the truth. A network file system (the MI210 leases' `/work1`) lists no flock in `/proc/locks`, so a
lock also counts as held while a live process has the lock file open (both wrappers keep it open exactly while they
hold it). For IDLE, STALE LOCK and HUNG it prints a `NOTIFY` line once per GPU per episode (again only when the GPU's state or
owner changes, or after 2 hours), and one `resolved` line when a timed check finds the GPU healthy again. It never
kills a process and never edits a lock or a `.who`; its only write is its state file (`<lock dir>/watch.state.json`).

`gpuwatch.py relay` runs where the mail tool is. It runs the check on the node and mails each `NOTIFY` to the lock
owner's box (the label's longest dash-separated prefix that is a box) and to the lease lead. A systemd user timer,
every 10 minutes:

```
# H100 node (gpulock locks):
gpuwatch.py relay --lead <lead box> --from <lead box> --mail "python3 <mail.py>" --boxes <boxes dir> -- \
  ssh <node> python3 <kit>/gpuwatch.py check --locks <lock dir>
# MI210 lease (join locks), from a login host, inside the lease's current job:
gpuwatch.py relay ... -- <login ssh> 'srun --jobid=$(cut -d" " -f1 <lease dir>/current) --overlap -N1 -n1 -t 2 \
  python3 <kit>/gpuwatch.py check --locks <lease dir> --style mi210'
```

`gpulock.sh` writes `released by <WHO> <time>` to each GPU's `.who` when its command exits, and on TERM or INT,
which it passes on to the command first. `test_gpuwatch.py` plants each state on the CPU (a stand-in SMI, real flock
processes): a dead-pid holder is STALE LOCK, an alive idle holder HUNG, a busy GPU quiet, a free lock with an old
`.who` FREE; and it checks gpulock's release on exit and on TERM.

## Pins

Every pin has one source. `lease_kit.py pins` derives them from the tree at C, and `stage-kit.sh` writes them into
the kit's `pins/`:

- the Rust channel: `rust-toolchain.toml`;
- the vendor library digests: the `code-sha256` of the manifests that name the file as `vendor-lib` (where to
  download each library is in `pinned-libs.tsv`; the digest is not);
- the Qwen weights: the HF reference records in `tests/hardware/bench/reference/` (revision and per-file digests);
- DeepSeek-V2-Lite, which has no reference record: `sums/DeepSeek-V2-Lite.sha256` and its revision in `models.tsv`;
- the vLLM venv: `vllm-requirements.txt` (vLLM 0.34.0 with torch 2.14.0 and FlashInfer 0.7.3, the baseline the
  bench results compare against).

## Self-test

`python3 coral/tools/hardware/lease-kit/test_lease_kit.py` runs on CPU in a temp dir, in about a minute. It needs
no network, GPU or root. It stages a tiny tree, lays out a node with stub tools and checks that the full kit passes
preflight. It then plants one gap at a time and checks that preflight fails with that gap's name: no curl, no
`bench_openai.py`, no server binary, a missing code object for a manifest, no locks dir, a wrong pinned library, no
`safe.directory`, no ninja in the venv, unverified weights and a failing dry run. For `upload.sh` it checks the concurrency cap and that one failed copy fails the step. It also checks that staging
refuses a missing object, that `--served` refuses a missing served object and names the others, and that two stagings of
one commit are byte-identical. For `node-build.sh` it checks,
through a stand-in cargo, that the server is kept as `bin/coral-server-<C12>`, that cargo is given the wrapper, and that a
release tree with a `test-support` or `mutant` feature fails the build. `tools/test_served_rustc.py` runs `node-build.sh`
with the real cargo on a small workspace: an honest build is kept, and one with a planted control is refused, whatever sets it.
`tools/test_served_inputs.py` does the same for the compiler, unstable switches, crates from outside and older builds.
