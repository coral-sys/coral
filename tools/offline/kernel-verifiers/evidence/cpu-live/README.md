# cpu-live receipts: the key and the checks

The `cpu-live` backend is the host running the CPU kernels (`coral-kernels-cpu`) as deployed kernels: today the image
encoder of the Gemma 3 27B deployment (SigLIP tower and projector), eleven launched configurations of nine operators
(`coral-offline-litmus-cpu` `decls`). Each configuration has one deployed row in `schema/contracts.json`
and one receipt here, `<role>.litmus`, recorded by `kv_schema.py record` from `kv-export cpu-litmus`.

## The key

A receipt's seven key fields are what the serving process can compute from its own build.

- `entry`: the row's role, the configuration's name (`decls`), as on every deployed row: the configurations share
  one code image, so the entry is what keeps two configurations' keys apart even when their fixes agree.
- `code_sha256`: the SHA-256 of the CPU kernels' **code image**, one digest for every CPU operator.
  `coral-kernels-cpu`'s build script writes the image (`build/image.rs`); the library embeds it
  (`coral_kernels_cpu::code::code_image`). It is canonical text naming, by SHA-256 and workspace-relative path,
  every file of `coral-kernels-cpu` and the files of its path dependencies its code can reach (the import closure:
  each file a `use` or a rooted path names, closed over what those files name, a re-export facade followed only for
  the names the code uses; a name the resolver cannot place covers its whole crate), each reached crate's
  `Cargo.toml`, the `Cargo.lock` entries of the external crates the manifests reach, `rustc -vV`, the
  `rust-toolchain.toml` digest, the workspace's `[profile*]` lines, and the build's settings (profile, opt level,
  debug info, rustflags, panic strategy, debug assertions, features). The scope is derived from the source, never a
  hand-picked list, so a helper that gains a caller is covered. An edit to a runtime file the kernels never name (the
  device library, the planner's other modules) leaves the pin fresh; the image's controls (`std/kernels/cpu/src/
  tests/code.rs`) check both directions. Not covered: code reached only through a trait implementation or a macro
  expansion in a file the kernels' paths never name.
- `target`: the build target, `coral_kernels_cpu::code::build_target()` (`cpu:<arch>:<enabled target features>`,
  today `cpu:x86_64:fxsr,sse,sse2`), the same value the pin and the backend block carry. A build with other SIMD
  features is another binary; it is also the image's second line, so it changes `code_sha256` too. The runner refuses
  a pin recorded for another build target.
- `launch_config`: grid rule `host`, block `[1, 1, 1]`, no shared memory, no cluster, PDL off, and the
  configuration's `fixes` (its fixed dimensions and scalars, as every row's key carries them). `vendor_config_bytes`
  is empty. A CPU configuration's dimensions are not compiled into its code object as a GPU binary's are, so the
  fixes are what tells two configurations of one operator apart (the q and the up projection).
- `output_match_summary` and `rel_spec_runtime_encoding`: from the declaration, as for every deployed row.

A launch's scalars (a norm's epsilon, the pixel mean and standard deviation: `eps`, `pixel_mean`, `pixel_std`) are part of the CPU loaded kernel's
configuration: each is a fixed value of its row (`fixes`, the `f32` bits), so it is in the key's `launch_config.fixes` too.

The rows are keyed by the checked-in pin `schema/cpu-live.pin.json` (`kv-export cpu-pin`, from a release build), so
the manifest is stable between re-records. The pin also records the C library the receipts were recorded under
(`getconf GNU_LIBC_VERSION`, today `glibc 2.39`). Four checks tie the pin to what runs: the runner loads an object
only when its bytes are the running build's image and hash to the pin; the runner opens only when the pin's C library
is the host's and the host function table's (`coral_offline_litmus_cpu::host_ulp::LIBC`); `kv_schema.py check` compares the pin's source
digest with the checking build's (the deployed report's `cpu_code`) and refuses a stale pin under `--production`; the
serving process compares its image, target and C library with the row and the pin at boot.

## The oracle

Each operator's oracle (`coral-offline-litmus-cpu`) is an independent `f64` evaluation of the operator's
contract sentence (`coral_runtime_kernels::family`), never the serving CPU function. Each output's bound is
propagated through the rounding points the sentence names and the declared reduction stages (sequential `f32` sums,
unit `simt_f32`: IEEE binary32, round to nearest even), with the host functions' documented errors
(`coral_offline_litmus_cpu::host_ulp`: glibc 2.39 x86-64 `expf` 1 ulp and `tanhf` 2 ulp, its test suite's recorded maxima, not
worst-case bounds; IEEE `sqrt` correctly rounded). The host's glibc is outside the code image, so the pin names it and
the runner refuses another (premise: the host runs the C library the figures are for).

Controls: a planted layer norm whose variance divides by `H - 1`, and one run with epsilon `1e-2`, both fail rho_ok
while frame_ok and exec_ok pass; a pin whose bytes are not the build's image, or whose digest is not its bytes', loads
nothing; a pin for another target, or recorded under another C library, opens no runner; a changed source makes the deployed report's `cpu_code` stale
(`kv_schema_tests/test_deployed_rows.py` `test_a_stale_cpu_pin_is_refused`); an edited file, a new file, a changed setting, toolchain or
lock entry each change the image (`coral-kernels-cpu` tests `code`).

## What stays refused

The `cpu-reference` runner (the litmus harness's built-in footprint runner) never runs a binary, so it still cannot
pass a kernel. `cpu-live` receipts carry the runner `cpu-live`.

## What stays trusted

Each CPU kernel's numeric accuracy is still trusted per kernel (K), as for a GPU kernel: the receipt is the test, the
oracle is the check, and nothing here proves a kernel's numbers.
