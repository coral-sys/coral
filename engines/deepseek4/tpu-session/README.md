# coral-deepseek4-tpu-session

## Role
The serving root of a host with TPU v6e chips for DeepSeek-V4. It picks the mesh as `../../shared/tpu-v6e` does, and what is the model's own as `../h100-session` does: its operators and laws for chips that share one program (`V4MeshOperators`, `V4MeshLaws` in `coral_rewrite_deepseek4::lists`: each chip scores its part of the index and one choice is made of all scores), the number formats of its FP4 experts with the host kernel that makes their bytes, and a prefix cache in which the page before a prompt's end stays as young as its answer's last page (`AgedByAnswer`). It has no logic of its own. No server runs on it yet.

Where to start: `src/lib.rs`, `open_deepseek4`. The pin of the driver library and what a start asks of the host are those of `../../shared/tpu`.

The host kernel lays the FP4 bytes as the H100's kernels read them.

## Trust
Verified with Verus, with no trusted item. What a session of it did is a run of which nothing about its device is assumed: `deepseek4_session_is_a_run` in `tests/witness/tpu-root`. Programs of another digest than the given pin are refused, and programs that were compiled for another kind of chip.

## Entry points
`open_deepseek4`, `constants`.
