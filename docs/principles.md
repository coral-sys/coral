# Design principles

How every part of Coral is designed, most important first. [architecture.d/](architecture.d/README.md) says how the architecture applies them, and
[the guarantee](guarantee/README.md#what-is-claimed) holds the claim that they serve.

1. End-to-end skeleton first. Connect the running server to the top theorem before proving the parts. What the
   theorem still assumes is the todo list. First check that the theorem follows the accepted design. Nothing counts
   until it is merged and run by the server.
2. Single source of truth. Every fact is defined in one place; derive or delete any second copy, and never prove
   that two copies agree. This includes the theorem: one statement covers every deployment, with no separate proof
   per setup (a single GPU is one plan among many; a plan is how a model is split across GPUs).
3. Correct by construction. Each piece of state has one owner; every effect (memory, streams, launches) needs a
   capability, a token that grants the right. Establish facts at proof time, else once at server start, per serving
   step only at no measurable end-to-end cost; never reject work at run time instead of proving.
4. Prove what the engine decides, or check it with proved code; trust only others' hardware and software and our
   thin byte-level plumbing (docs/guarantee/50-trust.md). A kernel's precision is never proved. Never weaken the
   claim, a tolerance or a check to make progress; keep the gap a named assumption on the todo list.
5. Extend with data, not proofs. New kernels, models, plans and devices are data plus a few small proofs of their
   own; no statement singles out one device, plan or sampling rule. What each new one costs to prove is the score.
6. Falsify before proving: test an assumption on recorded real data before proving it. If the verifier keeps
   hitting its solver limit, the design is wrong, not the proof tactics.
7. Design as if from day one. When a requirement changes or a design gap shows up (a wrong spec, a weak proof
   structure, poor extensibility), do not tack on a fix, not even a general one. Ask what design you would have
   reached had you known this at the start, and move to that. Look for the accepted design first.
8. Finish every migration. Never leave two forms side by side. Migrations merge first and others adapt; one is
   done when the old form is gone from main.
9. Keep valid hardware speedups. Never disable, ban or refuse a valid GPU performance primitive (split-K, PDL,
   fused epilogues, strided-batched GEMMs, vocab-parallel sharding, multi-stream overlap) to shrink a proof, a check
   or an FFI wrapper. Fail closed only on invalid inputs (out-of-bounds buffers, unpinned binaries, unsafe races).
   When a check refuses a valid primitive, fix the check's model of the boundary instead.
