# The premise ledger of the claim

One file per fact that the claim still rests on, so two pull requests never edit one file. "The claim" below is `release_claim`
(`core/spec/src/claim.rs`). Its conditions are the left sides of the implications in `run_serves` (the groups of `core/spec/src/claim.rs`, which both are written with, have none): the conjuncts of `execution_assumptions` and
`device_ok` (in `kernel_assumption`). Both are asked only under `contracts_declared`, which the claim says itself on no condition: of a deployment with any other kernel nothing is assumed. A new condition adds its file. The change that proves one takes it out of the claim and deletes the file.
A running session's own proof takes them as `ran_physical` and `device_ok`, once it has shown that its units are declared.

`theorem_e2e` and the core's theorems ask more. Those premises have no file here: the session's lemmas give them, and the
theorem of the session could not be called if one were missing.

`status` is one of:

- `Unresolved`: something still has to prove or check it. `coral serve` refuses while a premise that concerns what it serves
  has this status.
- `Trusted`: it is about the vendor's hardware or a kernel alone, and is assumed for good. `trust_row` names the trust assumption in
  `trust/assumptions/` that discloses it; until that file is on main the premise is `Unresolved`. A premise that also covers
  something our code decides stays `Unresolved` until it is split; its note says which half is ours. Count a `Trusted` premise as
  closed by trust, never as proved.

`rule`, on an `Unresolved` gap of `reachable` alone, is the registered id of a decode rule of `std/decode`: the gap is about deployments
of that rule. `coral serve` then counts it for the targets that serve the rule, and not for others (`server/command`).
A new rule of `std/decode` needs no entry in any list, but such a gap, in the pull request that adds it, until a session with it is
proved: the Core lead asks for it at the sign.

The server's lock counts these files. So a pull request that adds, deletes or renames a file here, or changes any field but `note`
and `owner`, lands only with the Core lead's recorded sign (`tools/needs_sign.py`).

A file is written in a small part of TOML, which `server/command/build/ledger.rs` reads: `<key> = <value>` on one line, with a text in
quotes or a list of them. Anything else, an unknown key too, stops the build of the server.

`kind` is one of:

- `predicate`: a condition of the claim: a named spec predicate (`names`), defined in `crate`. If the claim does not ask
  it, `not_a_premise` says why the file is kept.
- `gap`: something that no condition states: a fact about the data or the devices that nothing checks, or a theorem that
  no run is shown to satisfy. `names` is the core function or struct it is about; `not_a_premise` says why no condition
  states it.

`tools/claim_ledger.py` (`premises-ledger`, run by `tools/hygiene.py`) pairs both ways: every condition of the claim has a file, or is a conjunction whose
every conjunct has one, under that one guard or none; and every file is such a condition, or says why it is not.
