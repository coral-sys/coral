## 7. Review guidance

The questions below are examples, not a closed checklist: passing all of them does not make a design right. Every
design review also reasons from first principles, using:

- **Software architecture in any language:** deep modules (a small interface over a lot of function), narrow waists
  (one small interface that many producers and consumers share), low coupling and high cohesion, a single source of
  truth, and invalid states made unrepresentable by construction.
- **Idiomatic Rust and publishable crates:** ownership and types that carry the rules, a small public surface that
  can stay stable across versions, documented items, and no needless dependency, so each crate could be published
  and used on its own.
- **Formal verification and Verus proof engineering:** small statements, closed specs behind lemma interfaces,
  triggered quantifiers, solver cost measured per function, and no proof that two copies agree.

Each finding cites evidence (a file, a lint rule, a measured number), the question or principle it breaks, and the
file's owner.

1. **Zone and layer.** Which zone (Core, serving block, plugin, application, program) and which crate owns each new piece?
   Does every new dependency point down ([3. Layers and owners](40-layers-and-owners.md))? Does a block gain a plugin, a policy choice or an instance
   module, or a plugin a dependency it does not need? Does a serving root hold logic, or the program anything but wiring?
   Does a shared crate hold a choice made for one model, or an application something that another could use?
2. **Owner.** Does each new piece of state have one owner, and each effect (memory, stream, launch) a capability?
3. **Verified or trusted.** Does the change leave logic that answers the scientific question (serving, scheduling,
   memory correctness, weight placement) unverified, or drag plumbing (transport, JSON, command-line parsing,
   logging, raw FFI) into Verus ([2. Verified and trusted](30-verified-and-trusted.md))? Either is a defect.
4. **Purity.** Does Core or the Serving Engine gain a model name, an op or kernel list, a vendor name or offset, or a
   per-family reader or proof arm ([4.1](50-purity.md#41-what-core-and-the-serving-engine-never-contain))? Could a third-party crate plug into each new interface without a closed-enum
   variant, a central `match` edit or a private item ([1.1](21-platform-and-ecosystem.md#11-platform-and-ecosystem))?
5. **Extension cost.** After the change, what do the next model, op family, rewrite, kernel and device cost, in
   proofs and in Core or Engine edits ([4.2](50-purity.md#42-how-each-extension-plugs-in))? Does each scenario in [Plugin scenarios](../development.md#plugin-scenarios) need
   no framework edit, or is it recorded as a limit with its reason?
6. **Orthogonality.** Which concern of [section 5](60-composition.md) does it belong to? Does it use the others only through their
   seams, and does any statement name an instance of another concern?
7. **Bespoke output channels.** Does an output reach the host through its own launch kind, metadata kind, boot
   check, item form or proof, instead of as an op node, a declared kernel and the generic read-back
   ([4.3](50-purity.md#43-invariant-o-the-output-is-a-node))? Is each output produced on one rank?
8. **One form.** Does it add a second form of anything? If it starts a migration, does its plan delete the old form
   and add the lint that keeps it out?
9. **Interfaces.** Does each serving-path interface meet
   [6.2 Serving-path interfaces](63-serving-interfaces.md) (submission apart from completion,
   validate once and per step only what is new, no hidden allocation or copy, explicit hardware boundaries)?
10. **Trust.** Does trusted code or a trust assumption grow? Is it the thinnest byte-level plumbing, with its assumption and a
    signed growth line? Does anything weaken the claim, a tolerance or a check?
11. **Speed.** Is proof state ghost and per-step work O(batch tokens)? Is any valid hardware primitive refused?
12. **The contract core.** It is the operators (`std/ops`), the kernel contract (`core/spec/src/execution/kernel_contract.rs`,
    `graph/ir/src/plugin/op.rs`), and the kernels' declarations (`std/kernels`), whose text is trusted. Does the change serve the structural claim, or
    does it prove or rebuild how near a kernel's numbers are, which is out of scope? Does a faster kernel for
    an operator that exists still cost one declaration, with its legal sizes written in it and read against the kernel's source, no proof and no code of its own in
    the tests? What does the change add to the contract core, and what does it delete there?
13. **These pages.** Do `docs/architecture.d/README.md` and its pages still describe the system after the change? If not, the same pull request
    edits it.
14. **Terminology.** Do names and docs keep the rules of [6.1](62-naming.md)? Can a reader follow a concept from the architecture through the public API, private helpers, proof lemmas and tests
    using the same standard systems, ML systems or formal verification term? Use the module or type to supply context. For example,
    a prefix cache can have `evict` and `lemma_eviction_preserves_live_pages`. Give a distinct name to a distinct concept, such as a request
    slot and a cache slot. Use the exact code identifier when introducing it. Keep project milestones and worker names out of identifiers
    and comments. Distinguish a model step, a plan invocation, a scheduler iteration and graph capture ([three graphs](10-three-graphs.md#from-the-model-to-the-gpu-three-graphs)).
