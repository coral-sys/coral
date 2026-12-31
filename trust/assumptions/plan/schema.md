| Crate | Assumption | Scope |
| --- | --- | --- |
| `plan/schema` | What a declaration goes through behind its text changes no meaning of it: the number formats, the order of a contract's parts, the digests that are filled in, and the cut of a contract whose first launch runs once a step (assumption `kernel-declarations`). | The files that `config/lint-rules/tcb-inventory.toml` names. The rest of the crate is the types in which a plan is offered, and checked code judges what stands in them. Plain Rust, no `unsafe` (a lint of the workspace). |
