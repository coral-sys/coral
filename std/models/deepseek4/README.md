# coral-model-deepseek4

## Role

DeepSeek-V4's language model, by the published `config.json` of DeepSeek-V4-Flash: several copies of the hidden row that each layer mixes; attention over the last tokens and over entries that each stand for a block of tokens, all of them where a block has 128 tokens, and the best 512 by an index of its own where it has 4; and experts, which a table names by the token in the first layers and a router chooses in the others. `config` reads the checkpoint's `config.json`, and `graph` builds the graph of one token step from it. The checkpoint's drafter (`mtp.*`) stands beside that graph: it proposes tokens and changes none.

**It is the authors' model but for five named places**, where it has the formula that vLLM 0.34.0 computes on an H100 (below).

## Trust

The reference graph (`DeepSeek4`, `ModelSpec::reference`; `DeepSeek4Config`, `DeepSeek4Model::new`, `tensors`, the op words and the number formats) *is* the model's specification. It is read and tested, not proved: the REF row of `docs/guarantee/50-trust.md`. `tests/plans/tests/deepseek4` runs tiny models with a different weight in every role through this graph. It holds each operator's result and the tokens against the authors' own program with vLLM's formulas put in at these places by another hand, and with the places put back in the graph against that program unchanged.

**An entry in every step.** The authors make an entry where a block of tokens closes. The graph makes one in every step, by the same formula over the last rows, and attention reads those of closing steps alone (`Reach::Ends`), which are the ones that are kept.

**The five places.** A claim about this model speaks here of vLLM 0.34.0's formula and not of the published `inference/model.py`:
1. *The index* that picks the entries of blocks of 4 tokens compares a query and an entry as they are turned, rounded to FP8, one scale a row. The authors first spread each over all its numbers by a Hadamard matrix and round to FP4, a scale for 32 numbers. Exactly computed the matrix changes no score, so both are roundings of the same scores; which entries are read may differ.
2. *Attention's result* is rounded to FP8 before the grouped product, 128 numbers a scale, none below `2^-42`. The authors take it as it is.
3. *An expert's second rounding* takes the scale `largest / 448` itself, none below `10^-30`. The authors take the next power of two above it. By this scale a number can lie in the middle of two codes, where the operator takes the even one and a kernel's own rounding of what it multiplied may take the other.
4. *An expert's share* is multiplied in after its last product. The authors multiply it in before that rounding. By the scale of place 3 that is one value, but where the scale would come to its least.
5. *The input of every other FP8 and FP4 product* (not that of place 2, nor that of an expert's last one, place 3) is rounded with no scale below `2^-33`. The authors' least is `2^-22`. It changes numbers below `2^-28`, by `2^-32` at the most. What is kept, in a row, an entry or the index, has `2^-22` here too.

**A router's score far below 0.** The formula is the authors', the root of the softplus of a logit. vLLM's kernels take the softplus in 32 bits as `log(1 + exp(x))`: a score lies up to `2^-12` off, which is the slack of the choice (below), and is 0 for a logit below -16.6. Beside one large chosen score that moves a share by as little. Where all chosen logits are low the shares are others than the formula's: of -16 and five times -17 the kernels make 1.5 and five times 0, where the formula has 0.372 and five times 0.226.
*Measured*, all 43 layers, one text of 5,120 tokens: of 1,320,960 chosen logits 206 lie below -16.6, the least is -24.64; no token has six scores of 0, and no share lies further off than `7.1e-4`.

*Measured*, real weights, by the best next token:
| Layers, tokens | What rounds as vLLM and not as the authors | Another token is best | The authors' lead there, at the most |
|---|---|---:|---:|
| the first 5, one text of 8,192 | place 1 alone | 1.8 % | 0.48 |
| the first 5, 4 texts of 2,048, where the index leaves nothing out | all five, and the logits in 16 bits | 3.7 % | 0.9 |
| the same | nothing, but the authors' own program in its 16 bits | 3.3 % | |
| all 43, one text, the 3,071 tokens after the first 2,048 | all five | 6.51 % | 0.85 |
| the same | nothing, but the authors' own program in its 16 bits | 6.19 % | 1.08 |

By place 1 alone about 20 of the 512 entries are others after the first 2,048 tokens, 49 at the most, at nearly every token. One result of place 2, or of an expert by places 3 and 4, on the same input, lies 3 to 5 % from the authors': that is the size of one rounding to FP8. **Not measured**: other texts at 43 layers.

- **Which files it takes.** A scale of an expert's FP4 weights is a byte `b` for `2^(b - 127)`. The graph takes the twelve from 118 to 129: the kernels that vLLM 0.34.0 has for these weights on an H100 can count with no more. The leaf's number format says so (`U8Within` of `coral-format-tensor`), so a file with another byte is refused at the verified startup. All scales of the published files are among them. The tables of the first three layers name six experts for each token, by numbers from 0 to 255: their leaves' format has no others (`I64Within`), so a file that names an expert that is not there is refused in the same way. All 2,327,040 numbers of the published tables lie there.
- **What holds the places.** Places 1 to 3 change the tiny models' numbers, and each is told from the authors' by its name (`tests/plans/tests/deepseek4/card.rs`, `index.rs`). No number of theirs is small enough to show places 4 and 5; numbers made by hand do (`math.rs`), and the authors' own program does not say anything of them.
- **An entry's own rounding is the authors'** and vLLM's in its kernel for other cards, which is the one that the H100 runs here. vLLM's kernel for an H100 has a least scale of `2^-13` there.
- **How exact numbers are stored on the way** is no place of this list. The graph says exact numbers but where it rounds by name, and each value's format; where a kernel keeps more digits than that, or rounds once where the authors round twice, the formula is the same.
- **The logits are in the model's own format**, 16-bit floats in the published file, as in every model that is served and as in vLLM. Two tokens may be equal there, and the lower one is said. The authors' are 32-bit floats.
- **The choice of entries is made in two steps**: of each of four parts of a text the best 512 (the operator `block-choice-part`), and of these the best 512 by the scores that the parts told (`choice-of-parts`). `lemma_choice_of_parts`, beside the two operators, says that every result of the two steps is one of `block-choice`, the best of all entries, so nothing becomes possible that one search would not allow. The parts are runs of 32 entries in turn: how the text is cut, whatever the number of cards.
- **The two choices** (the operators `block-choice` and `routed-choice`) are each held to one relation (`coral-op-dense`, `choice::chooses`): the best by scores that lie within a slack of the exact ones. Of equal scores it allows any, and in any order. The reference takes the lower number first.
- **The model with its drafter** (`DeepSeek4::read_with_drafter`): the model's graph as it is, and the drafter's graphs beside it (`graph::drafter`), after the authors' `forward_spec`. The model judges each draft token, so no token that a client is told is computed from a rejected one. A server on several cards has in its reference graph, after the model's own nodes, the slices of the drafter's weights that are loaded for each card, and no step reads them. They are put there by `coral_planner_lm::plan::halves::with_parts_for`, which alone knows the number of cards; `loaded_stands_alone` refuses to build a plan where a step reads one or gives one out.
- **What a kept row is**: FP8 codes, a scale for 64 of them, and the turned numbers in the model's own format, as three values (`KeptParts`). The authors keep their product in one row.
- **Two tensors that no checkpoint has**: `rope.angles.window` and `rope.angles.entries`, a row a position of the longest text that a target serves (`DeepSeek4::longest`): the cosines and the sines of the turning, 32-bit floats. `coral pin` makes them (`TokenFamily::tables`).

## Entry points

- `DeepSeek4`: the `ModelSpec`, for `model_type` `deepseek_v4`, and the `TokenFamily`. A `config.json` that asks for anything else than the graph computes is refused by its key.
- `DeepSeek4Config::read`, `DeepSeek4Model::new`: the sizes, and the graph with the nodes a plan builder names.
- `graph::tensors`: the tensors of every weight leaf, in the leaves' order.

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
