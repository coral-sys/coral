# DeepSeek V4's products over packed weights

The two products of DeepSeek-V4-Flash that no other model here has: FP8 weights with a scale for 128 x 128 numbers, and the experts' weights of 4 bits with a scale for 32. **No kernel is pinned**: `products.py` is plain operations that become StableHLO text, for an emitter to write itself. No server uses them yet.

- **Start at** `products.py`. `twin.py` is written from the operators (`std/ops/quant`: the rounding of a row to FP8, and the experts behind it) in 64-bit NumPy, and derives the limit of each number. `cases.py` makes the rows, choices, weights and planted faults; `texts.py` the texts at V4's sizes; `on_chip.py` the run on a chip. No test of this tree runs them.
- **Every weight is the published number.** An FP4 code has two digits, an FP8 code four, and a scale is a power of two, so a weight fits bf16 exactly. Its maker's test, which is not in this tree, showed it for all 16 codes with the twelve scales `2^(118-127)` to `2^(129-127)`, and for all 254 FP8 codes with every scale from byte 10 to 246.
- **The row in front of a product** is rounded as the operator for it says: a power of two as scale, ties to the even code, the least scale `2^-33` or `2^-42`. It is exact in bf16.
- **The row inside an expert** has the scale `largest / 448`, which is no power of two. A code times that scale is rounded to bf16 once more, by at most `2^-8` of it. `pieces=2` keeps it in two bf16 numbers, for a second down product.
- **What lies in memory** is packed: `ui8`, two FP4 codes in a byte. A loop unpacks one expert at a time, 50 MB at most.
- **Two orders of the same bytes.** `turned` has each matrix input by input. That is a transpose at load, no other packing. A chip's product wants the outputs innermost; for the published order the compiler turns every matrix round in each step.
- **An expert that a row did not take** adds 0 even where its numbers overflow. An expert of another chip adds nothing.
