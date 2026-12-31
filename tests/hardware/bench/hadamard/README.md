# Hadamard rotation: numerics of the rotated-site contract

`rotate_eval.py` measures, on one H100 in PyTorch (bf16), what the `HadamardRotate` rule's kernel contract
(`archive/pre-v11-cutover:coral/std/rules/hadamard`, `xf` `[XF_HADAMARD_ROTATE]`) asks of a rotated kernel. At every norm-then-block site (attention, dense MLP, head), the
kernel rotates the norm's output online by an orthonormal signed block Walsh-Hadamard `Q`. The norm is weightless, and
each input projection (q, k, v; gate, up; head) is folded offline to `W diag(gamma) Q`. This is a reference
measurement of the transform's numerics, not a coral-serve run: no H100 serving path runs a rotated plan yet.

Reported per model, over the first 4096 tokens of the GSM8K test set (questions and answers concatenated), with `Q`
the 4096-row Walsh-Hadamard matrix (`k = 12`) and random signs (seed 0):

- **parity**: rotated bf16 model against the unrotated one: max-abs logit difference, mean KL, top-1 agreement;
- **activation max-abs** of the vectors entering the rotated projections, before and after rotation (max and
  median over the 65 or 73 sites);
- **INT8 quality**: per-output-channel symmetric INT8 weights and per-token symmetric INT8 activations at the rotated
  projections, unrotated vs rotated: perplexity and mean KL against the unrotated bf16 model.

| | Llama-3-8B | Qwen3-8B |
| --- | --- | --- |
| bf16 perplexity, unrotated / rotated | 4.194 / 4.197 | 3.296 / 3.300 |
| parity: KL, top-1 agreement, max-abs logit difference | 5.2e-4, 99.2%, 2.04 | 6.5e-4, 99.1%, 13.4 |
| activation max-abs, max over sites: unrotated / rotated | 62.75 / 6.13 | 278.0 / 5.66 |
| activation max-abs, median over sites: unrotated / rotated | 9.75 / 5.41 | 13.19 / 5.09 |
| INT8 KL vs bf16: unrotated / rotated | 0.0112 / 0.0012 | 0.0322 / 0.0021 |
| INT8 perplexity: unrotated / rotated | 4.206 / 4.200 | 3.395 / 3.308 |

The rotation is exact over the reals (proved in `archive/pre-v11-cutover:coral/std/rules/hadamard`); the parity rows are bf16 rounding of the folded
weights and the rotated activations. The output projection and the MLP down projection read unrotated inputs in this
form, so their INT8 error is not measured here. The weights are Llama 3 8B (same architecture as Llama 3.1 8B) and
Qwen3 8B. Full per-site numbers: `results/`.

Run (inside a container with PyTorch and Transformers, one GPU):

```
python3 rotate_eval.py --model <checkpoint dir> --text <text file> --tokens 4096
```
