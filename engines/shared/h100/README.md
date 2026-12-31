# coral-shared-h100

## Role
One H100 serving a dense language model, as plain Rust may call it, with draft tokens or without: the words of the plans' token rule say how many steps a record adds to a request. It picks the target (`coral-device-h100`), the plugins
(its `impl RootPicks`), the checkpoint format, the host kernel and the pins. The applications on dense weights (`engines/<model>/h100`) serve by it, on one GPU.

The session's closed types are written once, in `../../../runtime/root-session`. `src/lib.rs` names them with this root's picks, `H100Lm`. Here is the H100's own: the verified startup with its pins (`src/lib.rs`) and the lists of
its files (`src/lists.rs`). What a root is and which checks it asks for: `../mi210/README.md`.

## Trust
No trusted code.

## Entry points
`open`, `constants`, `SEVERAL_DEPTH` and `SEVERAL_FEED` (what a session may do on more than one GPU), `cuda_runtime`, `a_step_is_late`, `sha256`, `kernels`, `picks` and `structs`, the lists by which a server reads the manifests and the struct tables, and the types of a session,
`LmSession` to `LmStream`.
