| Name | File | Function | Authorized call sites | Premise |
| --- | --- | --- | --- | --- |
| `pinned-code` | none on main | `PinnedCode::new` | none | Not on main: the code this line covers was removed. No call site is authorized; a porting PR that adds the code restates its premise, sites and tests in this line. |
