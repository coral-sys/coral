### 5.3 Facts about real functions

The reference semantics is stated over the real numbers, and Verus has no real
exponential, sine, cosine or pi, so `support/real-axioms/src/lib.rs` names them as
uninterpreted functions: `exp`, `sin`, `cos` and `pi`. Six facts are assumed,
each an axiom there, and nothing else is (assumption `real-functions`):

| Axiom | What it assumes |
| --- | --- |
| `axiom_exp_pos` | `exp(x) > 0` for every real `x` |
| `axiom_exp_adds` | `exp(a + b) == exp(a) * exp(b)` for all real `a` and `b` |
| `axiom_exp_does_not_fall` | `exp(x) <= exp(y)` for all real `x <= y` |
| `axiom_exp_reaches` | every real `x > 0` has a real `r` with `exp(r) == x` |
| `axiom_pi_pos` | `pi() > 0` |
| `axiom_square_root` | every real `x >= 0` has a real `r >= 0` with `r * r == x` |

All six are true of the real numbers. `axiom_pi_pos` and `axiom_square_root` serve
only to show that an exact value exists, and so does `axiom_exp_pos` in most places.
On the first three facts of the exponential the cuts of a drawn token rest
(`std/ops/dense/src/sample/drawn.rs`): `axiom_exp_pos` makes each token's weight
positive; `axiom_exp_adds`, with it, makes `exp(0)`, the weight of the largest logit,
1; and `axiom_exp_does_not_fall` says that no other logit weighs more. On the fourth,
`axiom_exp_reaches`, and on `axiom_exp_does_not_fall` rests that the lines of a random
number give a number whichever word was drawn
(`std/lowerings/stablehlo/src/builder/luck.rs`). No accuracy bound rests on any of them.
