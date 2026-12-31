# Getting Started

From the root of a Coral git checkout on Linux, one command builds and starts an OpenAI-compatible server:

```bash
./coral serve h100-deepseek-v2 /path/to/model
```

On 30 December 2026, `./coral` started all three MI210 targets on two MI210s each (two starts each, inside Slurm) and they answered; no H100 has run a server that it started. In addition, the three H100 servers were last started on a GPU at commit `985e0e1b`, on 30 December 2026; how a server loads its weights has changed since, and no H100 has run that yet. Not tested with `./coral`: laying out ROCm by the instructions below, building on the GPU machine itself, and starting outside Slurm.

## Requirements

- **Operating system:** Linux. A server built on Ubuntu 24.04 requires glibc 2.34 or newer where it runs.
- **Clean git checkout:** Run `./coral` from the folder that holds Coral's `Cargo.toml`, with no modified tracked files (`build_coral.sh` builds what is committed at `HEAD` and refuses changed files).
- **Build tools:** `rustup`, a C++ compiler, and Python 3.12 (with `venv`), plus network access for the first build.
- **GPUs and lease:** The target's GPUs with their driver (`580.196.07` for H100 in our runs; `versions.driver` in `tests/hardware/bench/repro/deployments/<deployment>.json` records each target's driver), plus enough free host memory (see [Targets](#targets); before loading weights, a server checks free host memory and refuses to start if less is free; in a container the container's limit counts, and these are startup checks, not peaks measured on a GPU) and disk space (about 10 GB for an MI210 build, 11 GB for all three MI210 deployments in one build folder, 8 GB for DeepSeek-V2-Lite on H100, and about 5 GB more for DeepSeek-V4-Flash's compilers and kernel objects, in addition to the model weights).
  - **GPU lease:** Coral opens a GPU only inside a Slurm job that holds it (`CORAL_GPU_LEASE` must equal `SLURM_JOB_ID`). Inside a Slurm job, `./coral` sets `CORAL_GPU_LEASE` to `SLURM_JOB_ID` unless it is already set. Outside Slurm, on GPUs that are yours and unused by anyone else, pass `--these-gpus-are-mine`; `./coral` then sets `SLURM_JOB_ID=local` and `CORAL_GPU_LEASE=local`.
- **Writable model folder:** A folder containing the model's `.safetensors` weight files and `config.json`. `./coral` downloads no model files; fetch the repository and revision listed in `tests/hardware/bench/repro/deployments/<deployment>.json` with:
  ```bash
  hf download <repository> --revision <revision> --exclude "original/*" --local-dir /path/to/model
  ```
  On the first use, the folder must be writable so `coral pin` can write its files there (unless `coral.pins` already exists).
- **MI210 ROCm files and compiler:** On MI210 targets, ROCm's files must already be present and named by the environment variables `ROCM`, `HIPBLASLT`, and `RCCL`, and the MI210 build requires GCC 13.3.0 from Ubuntu 24.04. Coral checks the exact ROCm files and refuses other versions. See [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs) and [server/devices/mi210/ROCM-INSTALLED.md](../server/devices/mi210/ROCM-INSTALLED.md). On H100 targets, `build_coral.sh` fetches NVIDIA's libraries (`CUDA`, `CUBLASLT`, `NCCL`), builds the NCCL plugin, and compiles kernels inside the toolchain image using `proot` (no Docker required).
- **Dynamic-loader environment:** The servers refuse to start with `LD_LIBRARY_PATH`, `LD_PRELOAD`, or `LD_AUDIT` set (common on clusters with module systems), since they load only the pinned GPU libraries; `./coral` clears these variables for `coral pin` and `coral serve` (not for the build) and says so when one was set, while running the steps by hand requires unsetting them first.

`./coral` downloads no model, installs no driver, and asks for no elevated privileges.

## What Happens on the First Start

1. **Preflight checks:** Before building anything, `./coral` verifies the target name, checks that the model folder contains at least one `.safetensors` file and `config.json` and is writable (when `coral.pins` is absent), checks the GPU lease, and checks that required environment variables (such as `ROCM`, `HIPBLASLT`, and `RCCL` on MI210) are set.
2. **Build:** `./coral` locks the build folder (`~/.cache/coral`, or `$XDG_CACHE_HOME/coral`, or `$CORAL_BUILD`) and runs `tests/hardware/bench/repro/lib/build_coral.sh` to build the server binary, its kernel objects, and its required libraries and plugins at `HEAD`. The first build for DeepSeek-V2-Lite (no GPU) took 29 minutes with 8 processors on a shared machine; a second run took about 15 minutes with 10 jobs, downloads included. On MI210, the server took 8 minutes with 8 processors and its 30 to 39 kernel objects under 3 minutes.
3. **Pin weights:** If `<model-dir>/coral.pins` does not exist, `./coral` runs `"$CORAL" pin <target> <model-dir>` to write a table the model needs and `coral.pins`.
4. **Serve:** `./coral` prints the exact `coral serve` command, then replaces itself (`exec`) with `coral serve` listening on `127.0.0.1:8000` (or the `<IPv4>:<port>` address you supplied), using the start line from the target's script in `tests/hardware/bench/repro/`. Signals and exit status come from the server; exit code `2` is also returned when `./coral` or the server refuses to start without serving.

## What Happens on Later Starts

Later starts keep the build folder and rebuild only what changed at `HEAD`. Because `<model-dir>/coral.pins` already exists, `./coral` does not run `coral pin` again; `coral serve` checks the weight files against `coral.pins` and starts the server.

## Checking Readiness, Sending a Request, and Stopping

- **Readiness:** The server is ready when it prints a line beginning with `coral-server: ready, listening on`. On MI210s, startup took 48 to 224 seconds (first starts, which include `coral pin`, took longer: 82 s for `mi210`, 224 s for `mi210-gemma3`, and 128 s for `mi210-gemma3-pictures`; second starts took 48 s, 165 s, and 79 s).
- **Requests:** Query `/v1/models` to see the served model ID (by default the name of the model's folder, or the value passed to `--name`), and send chat requests to `/v1/chat/completions` with `"model"` set to that ID (for example, `model` if you passed `/path/to/model`, or `deepseek-v2-lite` if you passed `/path/to/deepseek-v2-lite`):
  ```bash
  curl http://127.0.0.1:8000/v1/models
  curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"deepseek-v2-lite","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
  ```
- **Stopping:** Press Ctrl-C (`SIGINT`). With no request running, it ended with exit code `0` (stopping with a request in flight was not tested). Wait for it to finish: `mi210-gemma3` (text) took 40 seconds to stop, while `mi210` and `mi210-gemma3-pictures` took 2 seconds.

## Building on One Machine and Serving on Another

On MI210 clusters whose GPU nodes do not have Ubuntu 24.04's GCC 13.3.0, you can build on an Ubuntu 24.04 machine and serve on the GPU machine:

1. Check out the same commit on both machines.
2. Copy `node/coral/<COMMIT>/bin`, `objects`, and `tuners` from the first machine's build folder into the folder named by `CORAL_BUILD` on the GPU machine, keeping each path below the build folder (the server is looked for at `$CORAL_BUILD/node/coral/<COMMIT>/bin`).
3. Do **not** copy `coral.env` or `source` (they hold the first machine's paths); `./coral` regenerates both on the GPU machine without rebuilding.

Because `coral.env` is absent on that first start on the GPU machine, `./coral` still prints `FIRST BUILD ... It takes long`; that message is harmless and nothing is rebuilt.

## Trust at First Use (`coral.pins`)

On the first start, `coral pin` writes two things into `<model-dir>`: a table that the model needs, and `coral.pins`, a checksum of every file as it stands in that folder at that moment. Every later start refuses to run if any pinned file has changed since, and `./coral` never re-pins automatically.

**What this does not show:** This is trust at first use. It does not prove that the files are the publisher's weights. Before the first start, check `sha256sum` of your weight files against the publisher's checksums (`files` in `tests/hardware/bench/repro/deployments/<deployment>.json` lists the SHA-256 digests of the weights our runs used).

To re-pin files that you changed on purpose, run `. ~/.cache/coral/coral.env && "$CORAL" pin <target> <model-dir>` by hand (replace `~/.cache/coral` with `$CORAL_BUILD` if set).

## Targets

The targets that `./coral` supports correspond to the deployment scripts in `tests/hardware/bench/repro/`:

| Target | Build / deployment name | Model | GPUs | Free host memory |
| --- | --- | --- | --- | --- |
| `mi210` | `mi210-llama31-8b` | Llama 3.1 8B Instruct | 2x MI210 | 100 GB (33 GB used by the time it was ready) |
| `mi210-gemma3` | `mi210-gemma3-27b-text` | Gemma 3 27B Instruct (text) | 2x MI210 | 320 GB (246 GB used by the time it was ready) |
| `mi210-gemma3-pictures` | `mi210-gemma3-27b-images` | Gemma 3 27B Instruct (text + images) | 2x MI210 | 80 GB (72 GB used by the time it was ready) |
| `h100-qwen36-fp8-mtp` | `h100-qwen36-fp8` | Qwen3.6 35B A3B FP8 | 1x H100 | 197.2 GB |
| `h100-deepseek-v2` | `h100-deepseek-v2-lite` | DeepSeek-V2-Lite-Chat | 1x H100 | 62.8 GB |
| `h100-deepseek4-drafts` | `h100-deepseek-v4` | DeepSeek-V4-Flash | 4x H100 | 171.1 GB |

For the three H100 targets, the table shows what each server checks at startup before loading weights (the comparison scripts ask for more: 198 GB, 92 GB, and 185 GB). For the three MI210 targets, the first number is what the comparison script asks for, and the number in parentheses is the host memory used by the time the server was ready (before requests under load).

For `h100-qwen36-fp8-mtp` on a machine with less host memory, pass `--host-cache-pages 16000 --host-cache-states 200` after the model folder:

```bash
./coral serve h100-qwen36-fp8-mtp /path/to/model --host-cache-pages 16000 --host-cache-states 200
```

The server then asks for 73.2 GB of free host memory instead of 197.2 GB. A smaller store keeps fewer earlier prompts for reuse.

`coral serve` also has targets without a script in `tests/hardware/bench/repro/`, such as `h100` (Llama 3.1 8B on an H100). `./coral` refuses those by name because they have no build script and no tested start line.

## Options

```text
./coral serve TARGET MODEL [ADDRESS] [OPTION ..]
```

- `ADDRESS`: Optional `<IPv4>:<port>` placed directly after `MODEL` (defaults to `127.0.0.1:8000`; the server refuses hostnames such as `localhost:8000`). Example:
  ```bash
  ./coral serve h100-deepseek-v2 /path/to/model 127.0.0.1:9000 --gpus 1
  ```
- `--these-gpus-are-mine`: Use outside Slurm to state that no one else uses these GPUs (sets `SLURM_JOB_ID=local` and `CORAL_GPU_LEASE=local`). Refused inside a Slurm job.
- `CORAL_BUILD=FOLDER`: Environment variable selecting where the server, kernels, and libraries are built and cached. Must be an absolute path without spaces. Defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/coral`.
- Server options (`--name value`): Passed verbatim to `coral serve` as two separate words (`--name=value` is not accepted), replacing the deployment script's default option of the same name.
- `./coral --help`: Prints the launcher's built-in usage summary.

## Running the Steps by Hand

From the repository root, the same steps without the `./coral` wrapper (shown for DeepSeek-V2-Lite-Chat on one H100):

```bash
# Build the server, its kernels, and the libraries it opens (no GPU needed)
tests/hardware/bench/repro/lib/build_coral.sh h100-deepseek-v2-lite ~/coral-build
. ~/coral-build/coral.env
# Coral opens a GPU only in its Slurm job; without Slurm, on GPUs that are yours, set both names to `local`
export CORAL_GPU_LEASE=$SLURM_JOB_ID
# Coral refuses dynamic-loader overrides so it loads only the pinned GPU libraries
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT
# Start an OpenAI-compatible server
"$CORAL" pin h100-deepseek-v2 <model-dir>
"$CORAL" serve h100-deepseek-v2 <model-dir> 127.0.0.1:8000 \
  --kernels "$CORAL_KERNELS" --objects "$CORAL_OBJECTS" --cuda "$CUDA" --lt-root "$CUBLASLT"
```

See [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs) for each target's build name, options, and environment variables.

## Troubleshooting

- **Refused because there is no Slurm job:** Outside Slurm, `./coral` exits with status `2` and prints the exact command with `--these-gpus-are-mine`. Only add that flag if the GPUs are exclusively yours. Inside a Slurm job, leave `--these-gpus-are-mine` out.
- **Refused because no `.safetensors` file or `config.json` was found:** `./coral` does not download weights (`config.json` comes with them). Run the `hf download` command printed in the error message (or look up `model.repository` and `model.revision` in `tests/hardware/bench/repro/deployments/<deployment>.json`).
- **Refused because the model folder is not writable:** On the first start, `coral pin` writes `coral.pins` and the model's table into the model folder. Make the folder writable, or use a writable directory with hard links to the weight files.
- **Build refused due to modified files:** `build_coral.sh` builds only committed `HEAD` and refuses a dirty checkout. Commit or revert local changes before running `./coral`.
- **Refused because MI210 environment variables are missing:** Set `ROCM`, `HIPBLASLT`, and `RCCL` before starting an MI210 target. See [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs) and [server/devices/mi210/ROCM-INSTALLED.md](../server/devices/mi210/ROCM-INSTALLED.md).
- **Refused because `CORAL_BUILD` is invalid:** Set `CORAL_BUILD` to an absolute path (starting with `/`) containing no spaces.
- **Launcher waits on `launcher.lock`:** Another `./coral` start is currently building in the same `CORAL_BUILD` directory. Wait for it to finish, or use a separate `CORAL_BUILD` directory.
- **Refused because the target has no deployment script (for example `h100`):** `./coral` only starts targets in the [Targets](#targets) table.
- **Weight checksum mismatch on a later start:** If you intentionally modified files in `<model-dir>`, re-pin them by hand with `. ~/.cache/coral/coral.env && "$CORAL" pin <target> <model-dir>` (replace `~/.cache/coral` with `$CORAL_BUILD` if set).
- **Refused with `EnvRefused("LD_LIBRARY_PATH")` (or `LD_PRELOAD`, `LD_AUDIT`):** The servers refuse to start when dynamic-loader variables are set (common on clusters with module systems), since they load only the pinned GPU libraries. Run `unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT` before `coral pin` and `coral serve` when running by hand (`./coral` clears them automatically for `pin` and `serve` and notes when one was set).
