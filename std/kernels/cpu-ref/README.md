# cpu-ref

The kernel data of the CPU reference device (target `cpu:ref`): the manifests of the four CPU reference rows
(`kernels/ref/manifests/`). Each manifest's `code-sha256` is the
SHA-256 of the CPU reference kernels' code image. The kernels and the Rust contracts that declare these rows are not
in the tree; the tag keeps them (`archive/pre-v11-cutover:coral/std/kernels/cpu`,
`archive/pre-v11-cutover:coral/std/kernels/catalog/src/cpu_ref.rs`).
