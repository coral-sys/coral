# Experts of Qwen 3.6

**No kernel is pinned here.** The emitter writes the experts as plain matrix products over all of them, and masks what a row did not choose (`experts_sum` in `std/lowerings/stablehlo`). This folder holds the reasons.

- **Start at** `plain.py`, the same operations in JAX. `twin.py` is written from the contracts `expert_sum` and `route`; `tools/tpubuild/tests/test_experts.py` compares the two on the CPU.
- **The cut:** each of 8 chips holds an eighth of every expert's inner width, and a sum over the chips follows. All chips use the choice that one chip made.
- **Right:** layer 0 of the published weights on 8 v5e chips, 512 rows, was at most 1.4e-2 of a row's largest number away from plain f32 on the CPU.
- **Upstream's `fused_ep_moe` is not used.** It chose other experts than the model for 17 of those 512 rows; why is not known. It is also no faster: 1.42 ms against 1.39 ms for 256 experts on 8 chips.
- **Numbers that overflow** in an expert that a row did not choose are replaced by 0, not multiplied by 0, so they do not reach the row; a test plants one.
- **Not timed:** more than 512 rows. The work grows with the rows, so sorting rows by expert may pay for much larger steps.
