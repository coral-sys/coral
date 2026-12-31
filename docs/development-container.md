# Development container

`.devcontainer/` describes a Linux image with everything that building and proving Coral takes and that no GPU is needed for: Rust, Verus with its
solver, the lint tools and a C compiler. You need Docker, version 23 or newer, a checkout of this directory
alone (the release repository, or `git archive <commit>:coral` of llm-eq unpacked into an empty folder), and a connection to the internet.

This one command, run in the checkout, builds the image, installs the lint tools and proves the crate `coral-collections`:

```sh
docker run --rm --user "$(id -u):$(id -g)" --env-file .devcontainer/caches.env \
  -v "$PWD:/workspaces/coral" -w /workspaces/coral \
  -v tools-of-coral:/cache/tools -v "target-of-coral-$(pwd | cksum | cut -d' ' -f1):/cache/target" \
  "$(docker build -q -f .devcontainer/Dockerfile .)" \
  .devcontainer/setup.sh cargo verus verify -p coral-collections
```

`docker build -q` prints nothing while it works. The command ends with two lines `verification results:: N verified, 0 errors`, N above zero: the
first is Verus's own library `vstd`, the second the crate. Asked again with nothing changed, cargo proves nothing anew and prints no such line.

The first time took 6 and 10 minutes on two servers, the first with 16 of its processors. The image alone, with nothing cached, took 1 minute on one
and 10 on the other. Programs took up to 2.0 GB of memory with 16 processors and 4.2 GB with 224, since more run at once.
On disk are 1.5 GB of image, 0.5 GB of caches and 0.2 GB of checkout; proving more
crates takes more of the caches. Fewer processors were not tried.

Put another command in place of the last line's to run that: `cargo test -p coral-collections`,
`cargo clippy -p coral-collections --all-targets -- -D warnings`, `tools/fmt_check.sh --all`, or `bash` (with `docker run -it`) for a shell.

In VS Code, install the extension Dev Containers, open the checkout and choose "Dev Containers: Reopen in Container". It builds the same
image, installs the lint tools and starts rust-analyzer.

- `.devcontainer/setup.sh` runs first each time. It writes `Cargo.lock` from `outside.lock` where there is none, which git ignores, and installs each
  lint tool once. It prints where they are: they are not on the `PATH`, since `tools/lint.sh` and `tools/fmt_check.sh` find them. The rules on
  crate layers and on sources: `tools/lint.sh --no-base --only strata,ast`.
- Files that the container writes in the checkout belong to you. The caches are in two named volumes: `tools-of-coral` for every checkout, and one
  `target-of-coral-..` for each. `docker volume rm` deletes them. If you replace a checkout by other files with older times, delete its
  `target-of-coral-..` too, since cargo goes by file times.
- After a change of `rust-toolchain.toml`, of the Verus release or of the Dockerfile, run the command again or choose "Rebuild Container".
- The image is for amd64 alone. On a computer with an ARM processor, such as a Mac with Apple Silicon, Docker emulates amd64: that is slower, and
  nobody has tested it.
- After the first time the container needs no network for a crate whose dependencies are downloaded (`docker run --network none`).
- It has no GPU, no CUDA and no ROCm: it checks proofs, types and tests that run on a processor. No kernel runs in it, so it says nothing of a
  kernel's numbers or speed.
- Rust, Verus, the lint tools and the base image are pinned. Ubuntu's own packages (the C compiler, git, Python) are those of the day of the build.
- The image has the Docker program for Coral's own build machines. It gets no Docker socket, and nothing here needs one.
