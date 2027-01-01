# coral-tpu-sim-root

## Role

A serving root for tests of the TPU mesh, over a target and kernels that a test puts in. It picks what the mesh's served root (`engines/shared/tpu`) picks beside these two, so a test starts a small model of its own by the served startup, with the
pins of its own files in the target's value. `tests/tpu-sim` uses it.

## Trust

Nothing is trusted here: every impl stands inside `verus!`, without `external_body` or `assume`. No shipped crate may depend on it: no other layer names it (`config/layers/`), and none may reach `tests/tpu-sim` (`strata.toml`).

## Entry points

`PutInRoot::on`
