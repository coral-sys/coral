### 6.1 Naming

Use these decisions for code, proofs, docs, examples, diagrams, tests, user messages and review summaries. They take precedence over every other candidate spelling. Apply each ban to
the meaning in the right column. A search hit is a prompt to inspect the context: the same spelling can be right for another meaning.

**Terms to use and uses to remove.**

| Use | Banned for this meaning in new work and to remove from existing work |
|---|---|
| **Plan verifier**. Keep `verify_plan` and `verify_deployment`. | Plan checker, plan validator, plan gate for the component. Individual checks can use `check_*`. |
| Planner builds plans. Scheduler selects requests and batches. | Calling the runtime scheduler a planner, including serving-loop `Planner`. |
| Reference model graph, optimized graph, execution plan ([three graphs](10-three-graphs.md#from-the-model-to-the-gpu-three-graphs)) | Unexplained G1/G2/G3 or alternating names for one graph. Keep labels in diagrams and math after defining them. A captured graph is a different object. |
| Verified startup, device initialization, request admission, allocation | “Opening” for the whole verification process, “admit” for allocating memory. Keep `open` on an actual resource. |
| Token, token ID, prompt, request, response | Word for a token, text or chat for a scheduled request. Keep machine word, error word, raw text, and chat for an actual conversation. |
| Draft token, drafter, speculative decoding, accepted prefix | Guesses, guessed words, guesses that stood, tries for draft counts. Distinguish proposed, submitted, accepted, emitted and read. |
| Request, active requests. Use request index or request slot only when the storage location matters. | Seat, sitting down, seats_go, seats_judge, comes or leaves as private names for request operations. A batched request, request ID and storage index differ. A submission capability is unrelated. |
| Batch scheduler, scheduler iteration, next poll | SeatTurn or turn for the scheduling loop. Keep conversational turns. Name polling enums by what they return. |
| Session handle, notification, wakeup | Lobby, Door, bell or ringing for session coordination. Name the actual role. |
| Prefix cache, cache hit, insert, evict, invalidate | Shelf, behind, goes on there, tell, or note as names for cache operations. |
| Host offload, restore, host cache, in-flight transfers | Far, away, back, trip, at rest as shorthand for cache transfers. Name source, destination or operation when needed. |
| KV cache, recurrent state, convolution history, request progress, decoding state, scheduler state, allocator state, in-flight work | Bare state at a boundary where more than one meaning is possible. Module-local `State` is fine if unambiguous. Do not create a type per term. |
| Auxiliary input, or image features where specifically true | Brought values, brings, takes value as internal vocabulary for auxiliary input. |
| Execution, execution trace. Use plan invocation (`PlanInvocation`) for the proof object that describes one run of a plan. | Record for a batch or kernel launch, step for several different actions in one explanation. Distinguish model step, batch, invocation, launch and device completion. |
| Client output, token emission, execution assumptions, kernel assumptions | Told, told_right, world_rows and kernel_row for the corresponding release predicates. Inspect other definitions with the same spelling independently. |
| Kernel contract, safety, refinement, provenance, result relation, trusted assumption, untrusted proposal | “Correct” when only provenance or safety holds, “unchecked” for checked proposals, “tolerance” for an arbitrary relation, “verified” for trusted or tested behavior. |
| Property, mechanism or lasting limitation | Worker/team names, milestone letters, roadmap steps, sprint labels, PR history and obsolete implementation stories in live symbols or comments. Keep actual algorithm steps, specification references, upstream bug citations needed to explain a workaround, trust disclosures and unresolved limitations. |

**Proposed tokens and draft tokens.** The verification core and the engine name no decode rule, so in `core/`, `runtime/`, `runtime/requests/` and `std/drivers/` tokens that a plan invocation takes as input before they are
accepted are *proposed tokens* (`proposed_tokens`, `propose`). In decode rules, the serving loop and applications the same tokens are *draft tokens* (`draft_tokens`, `drafter`, `speculative_decoding`). The lint rule
`no-decoding-vocab` refuses the second set of names in the first set of folders. Their comments follow the same words; no tool reads them, so that is the author's and the reader's.

**Verified startup.** `VerifiedStartup` and `VerifiedStartupError` name what checked code does before a device or a session is there: it checks the deployment and its plans. Beside a trusted vendor call, the driver's bytes or
what plain Rust prints, say startup or start alone.

**New names.**

1. Reuse the term already used for this concept. Use the same root across the API, helper, field, proof and test. Let the module supply context, for example `prefix_cache::evict`, `evicted_pages`, `lemma_eviction_preserves_live_pages`.
2. If the concept is new, prefer a standard ML systems, systems, Rust or formal verification term. Reject private metaphors, unnecessary synonyms, unexplained acronyms and elaborate compounds. Short locals, exact vendor names, mathematical notation, `src`, `dst`, `inv`, `KV`, `TP` and other unambiguous domain terms are fine.
3. Coin a term only when existing terms would be inaccurate. Define it at its public declaration and give one example that distinguishes it from its closest existing term. If the distinction does not affect any caller, property or explanation, reuse the existing name.
4. Name actions by their effects and predicates by their truth conditions. A setter cannot be named `has_guesses`. A completion signal does not by itself prove a token was accepted, read, or safe to overwrite. Never strengthen a proof claim by renaming it.
5. Preserve external protocols, supported CLI options, metrics, serialized strings and third-party API compatibility until migrated deliberately. Isolate old spellings at that boundary. Preserve generated outputs through their generator. Compatibility is not an excuse for using old terms throughout private code.

**How to verify removal and prevent drift.**

Run the work in parallel by independent file ownership. No sequential phases, new gate, dictionary linter, redesign or separate approval process. Reuse normal tests and proof checks.

- Review each changed concept from the explanation to its actual code, callers, proof, negative controls and tests. Include imports, trait implementations, helper names, module paths, public docs, flag descriptions, dashboards, macros and tool selectors. Never replace strings blindly.
- Have a reviewer unfamiliar with the patch predict what each name means from the call site. Try to find a counterexample, such as rejected drafts that still matched later, copied bytes with no token meaning, or a completed launch whose output the client never read. Shorten any name that repeats its module without losing precision.
- Before declaring completion, rescan fresh remote main for all old terms in this table and variants discovered during migration. Inspect the meanings of remaining matches. Report each surviving group as legitimate distinct meaning, protected compatibility with exact location, or unfinished work with an owner. A missed caller or unexplained legacy spelling is unfinished. Use searches plus a fresh human-style read to catch newly invented synonyms.
- In the hourly architecture review ([section 7](70-review.md), question 14), check all new diffs and rotate through older areas until the initial scan is covered. Request fixes for old or newly invented jargon with file, line, meaning and proposed replacement. Verify the next scan actually sees the correction on main. Report to the proof orchestrator. A grep count alone is never proof of completion.

**Cargo packages.** Use `coral-` and the crate directory name. Include the layer for `graph`, `plan` and `runtime`, the model or `shared` for engines, and the singular plugin category for `std`. For example, `core/spec` is `coral-spec`, `runtime/execution` is `coral-runtime-execution` and `std/memory/pools` is `coral-memory-pools`. The Rust library uses underscores in place of hyphens. The Cargo subcommand keeps `cargo-coral` and the published SHA-256 package keeps `coral-tcb`. The crate table checks the spelling for each folder in `tools/hygiene.py` (`package_name`).
