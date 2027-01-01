# coral-driver-arguments

## Role
`arguments_refusal` says in words why the arguments of an execution are not those of its program, or that they are. A driver without hardware asks it before it runs a program. No server links it.

## Entry points
`arguments_refusal`, asked by the test driver of `std/backends/compiled` (its dev-dependency), and by those of `tests/simulated-programs` and
`tests/external/session/run-compiled`.

## Trust
Nothing rests on it: it is a test's question, plain Rust. The TPU's driver has its own comparison, which is checked (`std/backends/pjrt/src/objects/checks.rs`).
