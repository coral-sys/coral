# Verus solver traps and cost patterns

Concrete Verus and Z3 traps to watch for when measuring or cutting rlimit. Numeric figures below are representative examples from measurements, not fixed constants. Always verify any change at multiple seeds (`cargo run -q -p cargo-coral -- coral cost -p <crate>`).

## Tooling and measurement traps

- **Cargo caches Verus flags after `--`.** Cargo does not include arguments after `--` in its build fingerprint. A bare `cargo verus focus -p <crate> -- --verify-only-module <mod>` or `--smt-option smt.random_seed=N` on an unchanged tree replays the previous result and exits 0 without verifying anything. Always `touch <crate>/src/lib.rs` first and confirm `"rlimit-run"` (or `N verified, 0 errors` with `N > 0`) appears in that run's output.
- **`cargo verus build` forwards `--` flags to dependencies.** `--verify-module`, `--verify-only-module`, and `--verify-function` fail under `cargo verus build` because `vstd` and dependency crates reject the unknown module name. Use `cargo verus focus` for module- or function-scoped runs.
- **Failed runs corrupt later rlimits.** A function verified after a failed function in the same session can hit the solver limit even when it is cheap alone. Never read rlimit numbers from a failing run.
- **`spinoff_prover` hides functions from `--profile-all`.** A function marked `#[verifier::spinoff_prover]` does not appear in its module's `--profile-all` block. Remove the attribute on a scratch copy to profile it.
- **Default seed hides fragility.** Seed 0 can sit far below the worst seed; a proof that passes at seed 0 can blow up on another seed or after a merge grows module context. Always measure seeds 0..3 and judge by the worst seed.

## Choosing `hide` and `#[verifier::spinoff_prover]`

PR CI (`tools/public_ci/ci_strict.py`) refuses any new `#[verifier::spinoff_prover]` even with an `allow` comment; split the proof, make definitions opaque, or add a lemma interface instead (likewise, no new `pub open spec fn` is allowed: write `pub closed` with an exported lemma, or `#[verifier::opaque]` with `reveal` in callers).

- **Start with no `hide` and no `spinoff_prover`.** Most proofs stay cheap without either.
- **Try one `hide` at a time.** Adding a second or third `hide` often makes cost much worse (a proof can jump from ~0.15M with one `hide` to ~1M with two, or from ~40k with none to >4M with three), because Z3 pays heavily when a hidden definition is forced open anyway.
- **Always measure both ways.** Some proofs genuinely drop 5x to 10x with a single targeted `hide`; others drop 10x when all hides are removed. Judge a structural split with no hides first.
- **Fast A/B comparison:** on a scratch branch, place renamed copies of the lemma in the same module (no `hide`, each `hide` alone, all-but-one) and verify the module once per seed. Delete the copies before committing.

## Proof-shape traps and fixes

- **Wide struct equality is expensive.** Asserting equality between whole wide structs (~20+ fields) can cost 0.5M to 0.8M rlimit per equality. Return an opaque single-field update result or state per-field postconditions instead.
- **`requires` over a large open spec taxes every caller.** Passing a large open spec as a `requires` can cost >1M at the call site even when the fact is already known. Writing the lemma as an implication (`ensures P ==> Q`, no `requires`) can cut caller cost by two orders of magnitude (~17k). Keep a thin `requires` wrapper only for callers whose query you cannot change.
- **Revealing a large `match` beside a symbolic term unfolds the whole match.** Extract concrete literal facts into their own helper lemma so the big `match` is not unfolded in the symbolic query.
- **Few instances with high rlimit means search cost, not trigger blowup.** A function with 50 to 80 quantifier instances can still burn 1.5M to 2.7M rlimit searching one large query. Do not add `hide`; split the function by goal or transition.
- **Hiding or closing a big invariant inside one large query can raise cost.** Splitting the query first cuts cost sharply; hiding inside an unsplit query or wrapping part of it in `assert ... by` can raise rlimit by 1.5x to 3x.
- **Seal invariants in exec loops.** Wrap the loop invariant in an opaque predicate and reveal it only at the loop boundary, not inside the loop body.
- **Intermediate states breaking one clause.** For a transition that temporarily breaks one invariant clause, give the helper a contract of the form "invariant minus that clause" instead of unfolding the full invariant.
- **Exec deciders over recursive specs.** When an exec decider's `ensures` restates cases of a recursive spec, combine one proof lemma per case (with named open-predicate `ensures`) and `hide` of the specs the query no longer needs. Neither the lemmas alone nor `hide` alone may suffice; measure the combination.
- **Long `if` chains over many names.** Splitting a ~30-branch `if` chain into one guarded lemma per branch can lower the single-function peak while raising the module's total rlimit (not adoptable). Fix the shape of the definition instead (table or trait).
- **Two facts under one `forall` trigger.** If an `assert forall ... by` you just proved is refused as a `requires`, it usually packs two facts under one trigger. Split into one `forall` per fact, each with its own trigger.

## Reveal and visibility ergonomics

- Scope `reveal(f)` inside `assert(...) by { reveal(f); ... }` or a short helper lemma. A bare `reveal(f);` at the top of a long function or loop injects the body into every later query in that function.
- When an opaque invariant (`inv`, `ok`, `covers`) is revealed in more than about 5 to 10 callers, export 2 or 3 focused accessor or preservation lemmas, or split the predicate.
- Outside `core/spec/`, keep heavy specs (a quantifier, >10 code lines, >3 top-level `&&&` conjuncts, or a `wf`/`inv` predicate with >3 conjuncts) `pub closed` or `#[verifier::opaque]` (flagged by lint `closed-by-default`). Closed specs unfold only in their own module; sibling modules use intro/elim lemmas.
