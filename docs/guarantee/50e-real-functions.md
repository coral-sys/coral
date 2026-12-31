### 5.3 Facts about real functions

The reference semantics is stated over the real numbers, and Verus has no real
exponential, sine, cosine or pi, so `support/real-axioms/src/lib.rs` names them as
uninterpreted functions: `exp`, `sin`, `cos` and `pi`. Three facts are assumed,
each an axiom there, and nothing else is (assumption `real-functions`):

| Axiom | What it assumes |
| --- | --- |
| `axiom_exp_pos` | `exp(x) > 0` for every real `x` |
| `axiom_pi_pos` | `pi() > 0` |
| `axiom_square_root` | every real `x >= 0` has a real `r >= 0` with `r * r == x` |

All three are true of the real numbers. They serve only to show that an exact
value exists; no accuracy bound rests on them.
