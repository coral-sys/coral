### 3.1 The trusted computing base

The trusted code is the thin code around the engine that Verus does not check. The list of its files is
[`config/lint-rules/tcb-inventory.toml`](../../config/lint-rules/tcb-inventory.toml), each entry with its reason and its trust assumption;
no document repeats it. What is believed in tests alone, the simulated device, which no server links, is counted apart
([`config/lint-rules/tcb-test-inventory.toml`](../../config/lint-rules/tcb-test-inventory.toml)). The list is not only `runtime/submission/`, the two trusted crates of `support/` and `std/drivers/`: it also counts plain Rust beside verified code, such as the SIMT
backend's vendor layer. `cargo coral tcb --bin coral`
prints the counted crates that a binary links, with their sizes and rows. A pull request that grows the trusted code
needs a `tcb-growth:` line signed by the Core lead, and beside it a line `could-be-proved: <N> lines, why not: <words>`: how many
of the added lines could be proved, and why the rest is not. The input frontends are not counted: they stand outside the serving
claim and have rows of their own.

**How much it is** no file says, because every change of trusted code would edit the number. `python3 tools/cap_delta.py
--vla <verus-lint-ast> --workspace . --tcb-size` counts it now, by part, in lines without tests, blank lines and lines that hold a
comment alone. Not every line runs in a server: the macro in
`std/kernels/contract-forms` runs in the compiler.

**Which crate may use which.** Each crate is verified, trusted, a proposer or a shell, and its normal and build
dependencies follow from that. A verified crate uses verified crates, `vstd`, the axioms on real numbers
(`support/real-axioms`, which runs nothing) and the plain data of `plan/schema` and `runtime/requests`, and holds
no `external_body` and no `unsafe`. A trusted crate, or an assembly crate (a verified one that picks a trusted one, such
as `std/devices/mi210`), may also use trusted and assembly crates and the outside packages listed for it. None of them uses
a proposer or a shell. The one list, with today's exceptions and the task that removes each, is
[`config/lint-rules/crate-classes.toml`](../../config/lint-rules/crate-classes.toml); its exceptions only shrink.

That every kernel keeps to its contract's bytes, leaves its integer facts and copies exactly is assumed too (hypothesis K of the guarantee), never proved. The contract is a text beside the kernel, its declaration, and
that text is trusted (assumption `kernel-declarations`), at every size that it allows. A plan only offers which kernel, which sizes and which places in memory; as a server starts, checked code
builds the contract from the target's own declaration and holds the plan's to it, whole (`plan/devices/src/declared.rs`). The contract of a unit that is several kernels in one program (TPU) it computes from
those of its parts, and which program does what they do is the target's word (`program` of `KernelDeclarations`), trusted by the same assumption. A copy of the checked form and work
of the host, which the engine proves, need none. On a device that runs compiled programs the kernel is a program, and Coral's own emitter writes its text: that the text does what the declaration says is trusted in the same way, and that the compiled file came from that text is the word of the build tool (assumption `xla-program-contract`). No server asks whether a kernel was run on a card. How near a kernel's numbers come to the exact ones no operator and no proof says; a test of a kernel goes by
one rule for every operator that rounds (`tools/coral-oracle/src/policy/mod.rs`).
