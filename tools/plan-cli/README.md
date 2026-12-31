# coral-plan-cli

## Role

The plan verifier's command line: `list`, `verify <target>` (`verify_plan`) and `deploy <target>`
(`verify_deployment`), the printed verdict and the exit code (0 accepted, 1 refused, 2 a wrong command line).

The `coral-plan` binary runs it over this tree's targets. The list is empty until a model has a plan builder here. It is a
program of its own, so the server (`coral`, `cli`) links none of it. The library is for an outside author, who
lists their own targets and calls `run` from their own binary.

## Trust

Plain Rust, outside the claim. It holds no check: what it prints is the result of `verify_plan` or
`verify_deployment`, which `coral-plan-verifier` proves. `deploy` holds each contract to the declaration that the target
names for it (`Target::origins`).

## Entry points

- the `coral-plan` binary
- `Target`: a model's reference graph, a plan builder and the library they are checked against
- `Check`: a target with its library type hidden (every `Target` is one)
- `run`, `Exit`
