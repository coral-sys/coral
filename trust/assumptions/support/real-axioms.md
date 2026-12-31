| Crate | Assumption | Scope |
| --- | --- | --- |
| `support/real-axioms` | No premise of its own: the crate is the home of assumption **real-functions**, which says what is trusted of `exp`, `sin`, `cos` and `pi` and names the three axioms. | `lib.rs`: four uninterpreted functions, three axioms and one definition. No `unsafe`, no `external_body`, no code that runs. |
