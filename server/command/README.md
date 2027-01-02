# coral-server-command

## Role

What every `coral serve` target shares. It stands below the applications and the program, so no application depends on
another. `run` holds the `serve` and `pin` commands of the `coral` binary (`cli`) and the one startup order. A target
hands over an `ServeTarget`: its name, its stand-ins, its decode rules, its options, and how its devices and session open.
This crate names no model, kernel library, backend or vendor.

`coral serve <target> <dir> <address>` refuses to serve in a build made for tests, and in any build while one of these
is open:
- **A stand-in:** code of the target that runs in place of a verified piece.
- **An open premise:** something still to be proved or checked. It is a file of `core/spec/premises` with status
  `Unresolved`, read when this crate is built. One that names a decode rule (`rule = "<its registered id>"`) holds back
  only the targets that name that rule (`ServeTarget::rules`).

Decode rules decide two more cases. A session that opens with a rule that its target does not name is refused
(`OpenedServer::rules`). A target that names no rule, or names one that begins with `coral/` and does not exist, is never
served. A rule from outside this repository can be served, by a root of one's own over `coral-runtime-serving`; the server then
prints a line for each such rule, since no premise here can speak of it.

Neither list says whether a proof covers the session that a target starts. That is checked before a target is listed:
`SERVED` (`cli/src/lib.rs`) says what has to hold.

`--unverified-test-build` starts a server for tests, whatever is open: a stand-in, an open premise, or a recorder or a
fake device in the build. No check of the verified startup is left out. Only a build with this crate's feature
`unverified-test-build` has the flag. The feature is off by default, and the served build (`tools/served_rustc.sh`)
refuses it. To any other build the flag is an unknown option, and no message mentions it. For a GPU:
`cargo build --release -p coral-cli --bin coral --features coral-cli/unverified-test-build`. Cargo unites the features
of all crates that it builds together, and some tests ask for this one, so a `coral` from `cargo test` or
`cargo build --workspace --all-targets` can have it. That is a build for tests and does not start without the flag. In a
plain build no crate asks for the feature (a test in `cli` checks this).

A start with the flag prints a banner first: that nothing served is verified, then a line for each cfg of a test build,
each stand-in and each open premise. A start that serves without it prints where to read what is proved, trusted and
tested (`docs/guarantee/README.md`), how many premises are trusted, and the open premises about rules that it does not
serve. Such a build still rests on trusted premises and on plain Rust that nothing proves, this crate among it.

Either banner ends with a line for each thing that the environment switched on for the target (`ServeTarget::switches`), such
as a record log. What is off is not listed.

A build is one for tests if it has a cfg that selects code no proof covers, such as a recorder or a fake around the
devices, or a feature of this crate. The build script counts every feature and every cfg that cargo gives it and that is
not rustc's own, and the compiler says whether this crate has the three known ones. The refusal and the banner name
each. A cfg that a wrapper around `rustc` gives only to other crates is not seen here; the served build
(`tools/served_rustc.sh`) refuses it.

The startup order is: the command line; the refusal or the lines above; the limit on open files (a line if it lowers the
connections that the frontend takes, a refusal if it leaves none); the target's devices; the pins file of `<dir>`; the
target's verified startup; serving. Once the target is open, the program asks Linux to keep the process in host memory,
since a GPU waits while Linux brings back a page that it needs. A line says whether that worked or why not (`ulimit -l`
too small).

The pins file (`coral.pins`) is written by `coral pin`. It says in its first line what its digests are, and then has a `<digest>  <file>` line for each
file. A file's digest is the SHA-256 of the list of the SHA-256s of its pieces of 16 MiB, 32 bytes each: a start sums the
pieces of all files side by side, where one plain sum would take one thread as long as the longest file. By hand, for the
file `F`:

```sh
python3 -c "import sys, hashlib; h = hashlib.sha256; f = open(sys.argv[1], 'rb'); print(h(b''.join(h(p).digest() for p in iter(lambda: f.read(1 << 24), b''))).hexdigest())" F
```

The SHA-256 that a publisher gives for a file is its plain one, by `sha256sum F`. A pins file without that first line was
made by an older `coral pin` and is refused: run `coral pin` again. `coral pin` hashes at most eight
files at once, each whole in memory, and does not check that the host has room for them. Files with hidden names are not
pinned. Only the files in the list are read. Whether they are the published model is the operator's to check.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | a clean stop |
| 2 | nothing was served: a wrong command line, or a refusal |
| 3 | the session stopped by itself while serving |
| 4 | the devices did not come to rest, before or while serving |

After 3 and 4 the last line says why: the first cause that the session saw, then `; then ` and what failed after it,
such as the close.
- `a device failed`, `the driver refused a call` and `a call to the driver failed part way` are the driver's word, with
  its code.
- `the backend refused a call` and `the backend gave a device up` are a rule or a limit of our own code for the device.
- `a check of the server's own refused to go on` means that no call to a device failed. Each check has its own words
  (`own_stop.rs` in `runtime/session`).

The GPU is named by its place in the session: `on device 1` is the second one of the start's line `opened GPUs [..]`,
unless a verified startup left several GPUs held. It is the one whose call gave the fault. In work that several GPUs do
together another one may have caused it, and when several fail together the first cause need not be the first in time.
The place is told, not proved.

After 4 the process ends without the exit code of the libraries it loaded, which may wait for a device forever (`end`;
trust assumption `process-end`). What such code would have removed stays, as after a kill.

Every line goes to standard output. A target prints nothing itself and gives its lines to `Say`. While the server serves
a thread writes them, so an output that is full and that nobody reads costs lines and never holds up the stop
(`src/output.rs`).

## Trust

Plain Rust, no Verus crate, no proof. The build script refuses a premise whose status it does not know. It reads the
premises, decode rules, operators, and rewrite laws through links in this folder (`premises`, `decode/`, `ops/`,
`rewrites/`). Cargo packages these as the files
that they lead to, so an archive has those of its own release, and `tools/test_server_build_script.py` compares them by
digest. A program has to take this crate and the Coral crates below it from one place: otherwise cargo would combine one
from a checkout with the same one from an archive, each with premises of its own (`from_both` in that test finds it). No
module that this crate compiles stands behind a linked folder: the tools that read a crate's sources leave such a folder
to the crate that it leads to.

## Entry points

- `run`; `run_without_flag` (what a build without the feature does, for tests that need both); `run_as_served` (the same
  for a program over the fake driver, and only in such a build); `end` (ends the process after it); `ServeTarget`, `OpenedServer`,
  `Options`, `Say`
- `Open` (the table behind the refusal and the banner), `Premises`, `OpenPremise`, `PREMISES`, `FLAG`, `flag_suffix_hint`
- `Pinned`, `pin`, `TableFile`, `PINS`; `read_files` (the files that `pin` hashes, at most eight at once)

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
