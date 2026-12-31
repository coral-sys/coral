# coral-offline-kernel-tree

## Role
Reads a committed kernel tree (`std/kernels/<device>/kernels`) by path, for the offline tools and the hardware tests:
every manifest's entry, path and text (`manifests`), and the hipBLASLt record files (`hipblaslt_file`). It is the one
reader of these files outside the build, so no crate keeps its own walk; callers parse the text with their own readers
(the verified `parse_manifest`, the BLASLt line readers).

## Trust
Plain Rust (unverified test, tool, or hardware harness crate). Nothing here is in the served build.

## Entry points
`src/lib.rs`
