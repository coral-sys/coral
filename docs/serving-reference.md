# Serving Reference

Reference for `./coral serve` and manual server launches. For a single-target walkthrough, see [Getting Started](getting-started.md).

## Targets

The targets that `./coral` supports correspond to the deployment scripts in `tests/hardware/bench/repro/`:

| Target | Build / deployment name | Model | GPUs | Free host memory |
| --- | --- | --- | --- | --- |
| `mi210` | `mi210-llama31-8b` | Llama 3.1 8B Instruct | 2x MI210 | 100 GB (33 GB used by the time it was ready) |
| `mi210-gemma3` | `mi210-gemma3-27b-text` | Gemma 3 27B Instruct (text) | 2x MI210 | 320 GB (246 GB used by the time it was ready) |
| `mi210-gemma3-pictures` | `mi210-gemma3-27b-images` | Gemma 3 27B Instruct (text + images) | 2x MI210 | 117 GB (72 GB used by the time it was ready) |
| `h100-qwen36-fp8-mtp` | `h100-qwen36-fp8` | Qwen3.6 35B A3B FP8 | 1x H100 | 198.12 GB |
| `h100-deepseek-v2` | `h100-deepseek-v2-lite` | DeepSeek-V2-Lite-Chat | 1x H100 | 63 GB |
| `h100-deepseek4-drafts` | `h100-deepseek-v4` | DeepSeek-V4-Flash | 4x H100 | 343 GB |

For the three H100 targets, the table shows what each server checks at startup before loading weights (in a container, the container's limit counts; these are startup checks, not peaks measured on a GPU; the comparison scripts ask for more: 199 GB, 92 GB, and 345 GB). For the three MI210 targets, the first number is what the comparison script asks for, and the number in parentheses is the host memory used by the time the server was ready (before requests under load).

For `h100-qwen36-fp8-mtp` on a machine with less host memory, pass `--host-cache-pages 16000 --host-cache-states 200` after the model folder:

```bash
./coral serve h100-qwen36-fp8-mtp /path/to/model --host-cache-pages 16000 --host-cache-states 200
```

The server then asks for 75 GB of free host memory instead of 198.12 GB. A smaller store keeps fewer earlier prompts for reuse.

`coral serve` also has targets without a script in `tests/hardware/bench/repro/`, such as `h100` (Llama 3.1 8B on an H100). `./coral` refuses those by name because they have no build script and no tested start line.

## Prerequisites

- **Operating system:** Linux. A server built on Ubuntu 24.04 requires glibc 2.34 or newer where it runs.
- **Clean git checkout:** Run `./coral` from the folder that holds Coral's `Cargo.toml`, with no modified tracked files (`build_coral.sh` builds what is committed at `HEAD` and refuses changed files).
- **Build tools:** `rustup`, a C++ compiler, and Python 3.12 (with `venv`), plus network access for the first build.
- **Disk space:** 10 to 17 GB for an MI210 build (9.3 to 9.5 GB with 5 to 10 processors; 17 GB with 128 processors), 11 GB for all three MI210 deployments in one build folder (with 5 to 10 processors), 8 GB for DeepSeek-V2-Lite on H100 (8 processors), and about 5 GB more for DeepSeek-V4-Flash's compilers and kernel objects, in addition to the model weights.
- **GPU driver:** `versions.driver` in `tests/hardware/bench/repro/deployments/<deployment>.json` records the pinned driver (`580.196.07` for H100). On H100, the server refuses any other driver unless `--allow-untested-driver` is passed (such a run is outside Coral's guarantee; see [server/devices/h100/UNTESTED-DRIVER.md](../server/devices/h100/UNTESTED-DRIVER.md)).
- **Writable model folder:** A folder containing the model's `.safetensors` weight files and `config.json`. `./coral` downloads no model files; fetch the repository and revision from `tests/hardware/bench/repro/deployments/<deployment>.json` with `hf download <repository> --revision <revision> --exclude "original/*" --local-dir /path/to/model`. On first use, the folder must be writable so `coral pin` can write its files there (unless `coral.pins` already exists).
- **MI210 ROCm files and compiler:** On MI210 targets, ROCm's files must already be present and named by `ROCM`, `HIPBLASLT`, and `RCCL`, and the MI210 build requires GCC 13.3.0 from Ubuntu 24.04. Coral checks the exact ROCm files and refuses other versions. See [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs) and [server/devices/mi210/ROCM-INSTALLED.md](../server/devices/mi210/ROCM-INSTALLED.md).
- **H100 libraries:** On H100 targets, `build_coral.sh` fetches NVIDIA's libraries (`CUDA`, `CUBLASLT`, `NCCL`), builds the NCCL plugin, and compiles kernels inside the toolchain image using `proot` (no Docker required).

`./coral` downloads no model, installs no driver, and asks for no elevated privileges.

## Options and `CORAL_BUILD`

```text
./coral serve TARGET MODEL [ADDRESS] [OPTION ..]
```

- `ADDRESS`: Optional `<IPv4>:<port>` placed directly after `MODEL` (defaults to `127.0.0.1:8000`; the server refuses hostnames such as `localhost:8000`). Example:
  ```bash
  ./coral serve h100-deepseek-v2 /path/to/model 127.0.0.1:9000 --gpus 1
  ```
- `--name TEXT`: Sets the served model ID returned by `/v1/models` and expected in `"model"` on `/v1/chat/completions`. Without `--name`, the server uses the name of the model folder.
- `--these-gpus-are-mine`: Legacy flag, no longer needed on a dedicated machine. Still accepted outside Slurm for existing callers (changes nothing and prints a note), refused inside a Slurm job, and does not override `CORAL_REQUIRE_GPU_LEASE=1`.
- `CORAL_BUILD=FOLDER`: Environment variable selecting where the server, kernels, and libraries are built and cached. Must be an absolute path without spaces. Defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/coral`.
- Server options (`--flag value`): Passed verbatim to `coral serve` as two separate words (`--flag=value` is not accepted), replacing the deployment script's default option of the same name.
- `./coral --help`: Prints the launcher's built-in usage summary.

## Managed Clusters

On a dedicated machine with neither `CORAL_GPU_LEASE` nor `SLURM_JOB_ID` set (and `CORAL_REQUIRE_GPU_LEASE` unset or `0`), `./coral serve` and `coral serve` open the GPU directly with no extra flag. Starting a second Coral server on GPUs already held by a Coral server in the same network namespace is refused at startup with exit code `2` (leaving the first server running); this check does not see a Coral server in a container with its own network or any other program ([what is not claimed](guarantee/05g-what-is-not-claimed.md)), and Coral does not prove or enforce that nobody else uses the GPU.

- **Inside a Slurm job:** When `SLURM_JOB_ID` is set, `CORAL_GPU_LEASE` must equal `SLURM_JOB_ID`. `./coral` sets `CORAL_GPU_LEASE` from `SLURM_JOB_ID` when unset and never overwrites an existing value. When running `coral serve` by hand inside a Slurm job, run `export CORAL_GPU_LEASE=$SLURM_JOB_ID` first.
- **Strict mode (`CORAL_REQUIRE_GPU_LEASE=1`):** A managed cluster can set `CORAL_REQUIRE_GPU_LEASE=1` so starts outside a Slurm job (such as on a login node with GPUs) are refused. Unset or `0` is off; any other value (including empty) is refused. This guards against mistakes and is not a security boundary, since whoever starts the process can unset it.
- **Refusals:** Checked by `./coral` before any build, and by `coral serve` when it opens the GPU, before any vendor library loads (exit code `2`): `CORAL_GPU_LEASE` set without `SLURM_JOB_ID`, `CORAL_GPU_LEASE` not equal to `SLURM_JOB_ID`, either variable malformed (empty, whitespace, control characters, or invalid UTF-8), `CORAL_REQUIRE_GPU_LEASE` set to anything other than `0` or `1`, or neither lease variable set while `CORAL_REQUIRE_GPU_LEASE=1`. Unset stray variables on a dedicated machine, run inside a Slurm job with `CORAL_GPU_LEASE=$SLURM_JOB_ID`, or (on a node without Slurm under strict mode) set both `SLURM_JOB_ID` and `CORAL_GPU_LEASE` to the same word.
- **Legacy flag:** `--these-gpus-are-mine` still works outside Slurm for older callers and changes nothing; it is refused inside a Slurm job and does not lift `CORAL_REQUIRE_GPU_LEASE=1`.

## First Start and Trust at First Use (`coral.pins`)

On the first start, `./coral`:

1. Verifies the target name, checks that the model folder contains at least one `.safetensors` file and `config.json` and is writable (when `coral.pins` is absent), checks the GPU lease, checks that `--gpus` (when passed without `--objects`) lists the exact number of GPUs the target's kernels require, and checks required environment variables (such as `ROCM`, `HIPBLASLT`, and `RCCL` on MI210) before building anything.
2. Locks `$CORAL_BUILD/launcher.lock` and runs `tests/hardware/bench/repro/lib/build_coral.sh` to build the server, kernel objects, and libraries at `HEAD`. The first build for DeepSeek-V2-Lite (no GPU) took 29 minutes with 8 processors on a shared machine, and about 15 minutes with 10 jobs in a second run (downloads included). On MI210, the server took 8 minutes with 8 processors and its 30 to 39 kernel objects under 3 minutes.
3. Runs `"$CORAL" pin <target> <model-dir>` if `<model-dir>/coral.pins` does not exist.
4. Prints the exact `coral serve` command and replaces itself (`exec`) with `coral serve`. Signals and exit status come from the server; exit code `2` is also returned when `./coral` or the server refuses to start without serving.

On MI210s, startup to `coral-server: ready, listening on` took 48 to 224 seconds (first starts, which include `coral pin`, took 82 s for `mi210`, 224 s for `mi210-gemma3`, and 128 s for `mi210-gemma3-pictures`; second starts took 48 s, 165 s, and 79 s). Stopping with Ctrl-C took 40 seconds for `mi210-gemma3` (text) and 2 seconds for `mi210` and `mi210-gemma3-pictures`; wait for it to finish. Once the last active request finishes, the server prints its host-cache release notice (if the host cache is 1 GB or larger), its counters, and its closing line (such as `coral-server: received SIGINT, closing`). The process exits afterward once the GPUs close and host memory is returned; its exit code reports whether the shutdown succeeded.

Later starts keep the build folder, rebuild only what changed at `HEAD`, and do not re-pin.

**Trust at first use:** `coral pin` writes two things into `<model-dir>`: a table that the model needs, and `coral.pins`, a checksum of every file as it stands in that folder at that moment. Every later start refuses to run if any pinned file has changed since, and `./coral` never re-pins automatically. This does not prove that the files are the publisher's weights: before the first start, compare `sha256sum` of your weight files against the publisher's checksums (`files` in `tests/hardware/bench/repro/deployments/<deployment>.json` lists the SHA-256 digests of the weights our runs used). To re-pin files that you changed on purpose, run `. ~/.cache/coral/coral.env && "$CORAL" pin <target> <model-dir>` by hand (replace `~/.cache/coral` with `$CORAL_BUILD` if set).

## Building on One Machine and Serving on Another

On MI210 clusters whose GPU nodes do not have Ubuntu 24.04's GCC 13.3.0, you can build on an Ubuntu 24.04 machine and serve on the GPU machine:

1. Check out the same commit on both machines.
2. Copy `$CORAL_BUILD/node/coral/<COMMIT>/bin`, `$CORAL_BUILD/objects`, and `$CORAL_BUILD/tuners` from the first machine to the same paths below the GPU machine's `$CORAL_BUILD` (copy `bin` whole, since the server requires the record kept beside it).
3. Do **not** copy `$CORAL_BUILD/coral.env` or `$CORAL_BUILD/source` (they hold the first machine's paths); `./coral` regenerates both on the GPU machine without rebuilding.

Because `$CORAL_BUILD/coral.env` is absent on that first start on the GPU machine, `./coral` still prints `FIRST BUILD ... It takes long`; that message is harmless and nothing is rebuilt.

## Running the Steps by Hand

From the repository root, the same steps without the `./coral` wrapper (shown for DeepSeek-V2-Lite-Chat on one H100):

```bash
# Build the server, its kernels, and the libraries it opens (no GPU needed)
tests/hardware/bench/repro/lib/build_coral.sh h100-deepseek-v2-lite ~/coral-build
. ~/coral-build/coral.env
# On a dedicated machine, leave CORAL_GPU_LEASE and SLURM_JOB_ID unset (inside a Slurm job, run: export CORAL_GPU_LEASE=$SLURM_JOB_ID)
# Coral refuses dynamic-loader overrides so it loads only the pinned GPU libraries
unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT
# Start an OpenAI-compatible server
"$CORAL" pin h100-deepseek-v2 <model-dir>
"$CORAL" serve h100-deepseek-v2 <model-dir> 127.0.0.1:8000 \
  --kernels "$CORAL_KERNELS" --objects "$CORAL_OBJECTS" --cuda "$CUDA" --lt-root "$CUBLASLT"
```

See [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs) for each target's build name, options, and environment variables.

## Dynamic-Loader Environment Variables

The servers refuse to start with `LD_LIBRARY_PATH`, `LD_PRELOAD`, or `LD_AUDIT` set (common on clusters with module systems), since they load only the pinned GPU libraries. `./coral` clears these variables for `coral pin` and `coral serve` (not for the build) and says so when one was set. When running the steps by hand, unset them before `coral pin` and `coral serve`.

## Troubleshooting

- **Refused with `GpuNotClaimed { .. Held }`:** Another Coral server already holds the GPU (exit code `2`, leaving the first server running). Stop that server first.
- **Refused because of the GPU lease:** `./coral` exits with status `2` before building if `CORAL_GPU_LEASE` is set without `SLURM_JOB_ID`, does not match `SLURM_JOB_ID`, either variable is malformed, `CORAL_REQUIRE_GPU_LEASE` has a value other than `0` or `1`, or `CORAL_REQUIRE_GPU_LEASE=1` is set outside a Slurm job. Unset stray lease variables on a dedicated machine, or run inside a Slurm job with `CORAL_GPU_LEASE=$SLURM_JOB_ID` (and without `--these-gpus-are-mine`).
- **Refused because no `.safetensors` file or `config.json` was found:** `./coral` does not download weights (`config.json` comes with them). Run the `hf download` command printed in the error message (or look up `model.repository` and `model.revision` in `tests/hardware/bench/repro/deployments/<deployment>.json`).
- **Refused because the model folder is not writable:** On the first start, `coral pin` writes `coral.pins` and the model's table into the model folder. Make the folder writable, or use a writable directory with hard links to the weight files.
- **Build refused due to modified files:** `build_coral.sh` builds only committed `HEAD` and refuses a dirty checkout. Commit or revert local changes before running `./coral`.
- **Refused because MI210 environment variables are missing:** Set `ROCM`, `HIPBLASLT`, and `RCCL` before starting an MI210 target. See [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs) and [server/devices/mi210/ROCM-INSTALLED.md](../server/devices/mi210/ROCM-INSTALLED.md).
- **Refused because `CORAL_BUILD` is invalid:** Set `CORAL_BUILD` to an absolute path (starting with `/`) containing no spaces.
- **Launcher waits on `$CORAL_BUILD/launcher.lock`:** Another `./coral` start is currently building in the same `CORAL_BUILD` directory. Wait for it to finish, or use a separate `CORAL_BUILD` directory.
- **Refused because the target has no deployment script (for example `h100`):** `./coral` only starts targets in the [Targets](#targets) table.
- **Weight checksum mismatch on a later start:** If you intentionally modified files in `<model-dir>`, re-pin them by hand with `. ~/.cache/coral/coral.env && "$CORAL" pin <target> <model-dir>` (replace `~/.cache/coral` with `$CORAL_BUILD` if set).
- **Refused with `EnvRefused("LD_LIBRARY_PATH")` (or `LD_PRELOAD`, `LD_AUDIT`):** The servers refuse to start when dynamic-loader variables are set (common on clusters with module systems), since they load only the pinned GPU libraries. Run `unset LD_LIBRARY_PATH LD_PRELOAD LD_AUDIT` before `coral pin` and `coral serve` when running by hand (`./coral` clears them automatically for `pin` and `serve` and notes when one was set).

## What Has Been Run

- **MI210:** On 30 December 2026, `./coral` started all three MI210 targets (`mi210`, `mi210-gemma3`, `mi210-gemma3-pictures`) on two MI210s each inside Slurm and they answered. For `mi210`, the public code (`b7709733`) has also run on two MI210s with every Slurm and lease variable removed, both without a flag and with the legacy `--these-gpus-are-mine` flag, and refused a stray lease inside a Slurm job before the build. The same change, before it was published, also ran inside a Slurm job with only `SLURM_JOB_ID` set and refused a start outside a job under strict mode. In addition, `mi210` has been started from ROCm packages unpacked by [tests/hardware/bench/repro/README.md](../tests/hardware/bench/repro/README.md#what-a-real-run-needs), and built and served directly on the GPU machine from a fresh clone in an Ubuntu 24.04 image.
- **H100:** No H100 has run a server that `./coral` started. In addition, the three H100 servers were last started on a GPU at commit `985e0e1b`, on 30 December 2026; how a server loads its weights has changed since, and no H100 has run that yet.
- **Not tested with `./coral`:** Starting the Gemma 3 targets from that freshly unpacked ROCm folder or building them on the GPU machine itself.
