---
name: map-subsystem
description: Builds an evidence-backed map of an unfamiliar Coral subsystem (entry points, data flow, state owners, and trusted boundaries) with an explicit list of unknowns. Use before modifying unread code, when docs and code may disagree, or before writing a design note or plan.
---

# Map a subsystem

A map is only as reliable as the sources behind its claims. Build it before editing code or writing a plan.

## Rank sources

Record the source of every claim and trust them in this order:

1. **Running code:** what the served build compiles and executes, confirmed by a test or run, not merely by a file existing. Use `python3 tools/hygiene.py --crates` for the crate table and layer map.
2. **Accepted architecture docs:** [`docs/architecture.d/README.md`](../../../docs/architecture.d/README.md) and its subsystem pages, plus [`docs/guarantee/README.md`](../../../docs/guarantee/README.md).
3. **Other design notes:** check status and whether the code still matches.
4. **Secondhand notes or reviews:** treat as claims to verify, never as facts.

When two sources disagree, the higher-ranked source wins; report the disagreement, and fix misleading docs when asked.

## Steps

1. **Trace one real input end to end.** Pick one concrete input (a request, plan, or config) and follow it from entry point to output through executing code via a test, debugger, or logs. Record each hop as file and function.
2. **List state and owners.** For every piece of state the trace touches, record who creates it, who mutates it, and who frees it. Two writers of one piece of state is a finding.
3. **List every trusted boundary.** Record every point where the subsystem relies on something unchecked: external libraries, hardware, `unsafe`, `external_body`, or unchecked config. Cross-check against [`trust/README.md`](../../../trust/README.md) and [`docs/guarantee/05g-what-is-not-claimed.md`](../../../docs/guarantee/05g-what-is-not-claimed.md).
4. **Run two independent searches.** Locate the subsystem's parts twice using different methods with identical scope (both direct users, never direct in one and transitive in the other). Every item found by only one method is either missing from the map or a false lead; resolve each.

## Coral search commands

Run `cargo` from the repository root:

| Search | Command |
| --- | --- |
| Crate table with layers and roles | `python3 tools/hygiene.py --crates` |
| Direct dependents of a crate (build graph) | `cargo tree --offline -e normal,dev,build -i CRATE --depth 1 --prefix none` |
| Crates whose Rust source names a crate (text) | `git grep -l -w CRATE_UNDERSCORED -- '*.rs'` (mapped to nearest `Cargo.toml`) |
| Workspace packages and paths | `cargo metadata --offline --format-version 1 --no-deps` |

Always pass `--depth 1` to `cargo tree -i`; without it, `cargo tree` lists transitive dependents and does not match a direct text search.

## Output

Produce a one-page map containing:

- **Entry points** and the **traced path** (file, function, and line).
- **State owners** (creator, mutator, freer).
- **Trusted boundaries** (linked to [`trust/assumptions/`](../../../trust/assumptions/) where applicable).
- **Unknowns:** every claim you could not confirm and the concrete check that would confirm it. Never put an unverified claim in the map body.
