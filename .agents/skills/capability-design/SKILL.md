---
name: capability-design
description: Designs or reviews permission, token, authority, share, grant, or ownership-transfer interfaces in Coral. Use when adding or auditing stores that issue shares or code granting a device or stream the right to touch memory; not for general proof structure (verification-design, verification-review).
---

# Capability design

Permission tokens in a verified system are a proof-time capability system. Most permission bugs violate classic capability rules. Apply these principles when designing and include the checklist in design notes and reviews.

## Model and Coral mapping

A capability is a ghost (proof-only) value of a type with no public constructor. In Verus, capabilities are `tracked` values passed as `tracked` arguments, erased at run time at zero cost. Examples in Coral: `Submitted` and `Done` in [`runtime/submission/src/tokens.rs`](../../../runtime/submission/src/tokens.rs) (counted in the trusted base even though Verus verifies it, for the reason stated in its header), and `OpenSeal` in [`runtime/plugin`](../../../runtime/plugin).

One common construction is the authority/fragment pattern: one *authority* holds the whole state of a resource (for each key: where it lives, whether it is pinned, and the part not handed out), and *fragments* each own part of it, where a valid pair means the fragment is included in the authority. Coral's runtime does not use byte-keyed fragments (it uses submission/completion tokens and startup/session checks); treat the fragment model as a general way to reason about permission designs. Effects in Coral go through sealed capabilities: device memory allocation and free, GPU streams, staging buffers, vendor host calls, and launches ([`docs/principles.md`](../../../docs/principles.md)).

Lint rules in [`config/lint-rules/`](../../../config/lint-rules/): `capability-hygiene` and the `*-callsite` rules restricting who may call functions that mint or spend tokens.

## Principles

1. **Unforgeability.** Mint a token only by consuming a stronger one. Name the single constructor of each authority and the resource it consumes; seal any trait whose implementations could mint. Never use a forgeable ghost value (one accepting arbitrary values with no type invariant) as an authorization witness across boundaries; add explicit duplication only for immutable facts shared across threads. State facts over the token itself, never via `forall` or `exists` over token families (which hold for tokens nobody owns).
2. **Monotonic derivation and minimal projections.** Every derived right is at most its source. List every operation that widens a right with the holder and invariant that guard it. State narrowing contracts in bytes, not only in keys (a share for one slot of a page must not authorize reading the whole page). A token's public accessor must return a minimal projection containing only the fields verified by its constructor (no unchecked tail fields), bind session or resource identity directly, and compare named algebraic data rather than anonymous spec-closure equality.
3. **No ambient authority.** Every action needs a token handed to the actor, never a global or default. List every ambient grant (an uncovered set, a whole-buffer permission, a Boolean standing for a capability) with its owner and removal plan, and keep a negative control that fails if the token path covers nothing.
4. **Designation combined with authority.** The name an operand uses and the right to use it are one thing. Key permission checks by the resource the operand names, not by membership in the union of held resources. Name the fact tying each device-visible name (buffer ID, page number) to the authority's binding.
5. **Revocation on every path.** Every grant has a path back. Provide a release for every outcome (refusal, partial use, error, device fault, success) and state where an unreleased token goes.
6. **Least authority.** Issue the minimum right for the task at the narrowest scope: whole ownership only for written keys, a share for read keys, scoped per device and, where concurrency needs it, per launch. Lend opaque types with private fields rather than raw log or record references.
7. **Linearity.** Use each token once. Verus drops unused `tracked` values silently, turning a dropped token into a leak (the key can never be freed). Write postconditions that fail on drop (holder plus outstanding shares equal the whole of every key; freeing requires the whole back) and rely on `capability-hygiene` against unused bindings. Plain-value copies are not ownership.
8. **No amplification without the authority.** Widening requires exclusive (`&mut`) access to the authority and the invariant that makes it safe. No token-side operation widens on its own.

How tokens move across streams, events, ranks, and hosts is in [`concurrency-design`](../concurrency-design/SKILL.md).

## Formal models

- **Boyland fractions:** below one reads, one writes; shares are per key.
- **Iris authoritative camera (`auth`):** authority/fragment pattern where a valid pair implies fragment inclusion.
- **CHERI:** monotonic capabilities with provenance (principles 1 and 2 in hardware).
- **Object-capability semantics (Maffeis, Mitchell, and Taly 2010):** only connectivity begets connectivity; prove the bytes an actor can reach are at most those covered by its fragments plus named ambient grants.
- **VerusSync:** per-key token strategies cannot express fragments over predicate-defined key sets; justify a custom algebra in alternatives only when needed.

Prove the inclusion lemma once in the algebra; derive location, exclusivity, and unissued-part lemmas as corollaries. State stability: an authority step preserves the state of every key with an outstanding fragment, so facts carried in a grant remain true while it is out.

## Common violations and ghost-token traps

Watch for these recurring bugs:

- A share on one page slot authorizing reads of the whole page, including vacant cells another launch may be writing (principle 2).
- A store declaring its uncovered set as everything so every lemma still passes (principle 3).
- Region IDs in two namespaces allowing an attention block table pointing into another node's pages to pass a union check (principle 4).
- Missing recovery after a device fault leaving a store unusable (principle 5).
- Issuing full ownership of every mapped key to a pass, blocking concurrent readers, or lending `&Log` instead of a private-field ticket (principle 6).
- Holding plain-value copies on a device, making ownership checks vacuous (principle 7).

Verus-specific traps when writing ghost tokens:

- Never name a spec function on a token `len` or any method name that a number format's or operator's meaning calls with dot syntax. The meaning digest follows `x.len()` to every function of that name in lower crates, so unrelated tokens change the digest. Check with `cargo test -p cargo-coral meanings`.
- A trait function's `ensures` holds only once the call returns; whoever relies on the promise must call it.

## Checklist for design notes and reviews

- Single constructor of each authority and the resource it consumes named; minting traits sealed; no forgeable ghost authorization witnesses.
- Facts stated over the token itself; public accessors return minimal verified projections; no `forall` or `exists` over token families.
- Every widening operation listed with its guard.
- Every ambient grant listed with owner and removal plan; a negative control shows the token path covers something.
- Checks key by the named resource; device names tied to the authority's binding.
- Least authority: whole ownership for written keys, share for read keys, scoped per device and launch.
- Release defined for every outcome; postconditions prevent silent token drops.
- Inclusion lemma reused; stability stated; formal model named.
