## 1. What the architecture must deliver

1. **One theorem for every deployment.** The engine's top theorem is stated once, for any model, plan, number of
   GPUs (the world size, 1 or more) and device. One GPU is world 1 of the same code, not a special case.
2. **Fail closed.** Every boot step returns `Result` and refuses what it cannot certify. Plain Rust calls
   verified code only at the serving boundary (section 3), where no function has a `requires`, because plain cargo
   erases it: each call checks its own state and refuses by name. A premise that
   is assumed, not proved, is not a `requires` either: it is a named premise of the release claim. The release build
   serves only a server sealed with its release claim and compiles in no development shortcut.
3. **As fast as vLLM.** The bar is 1.00x live vLLM on the same hardware ([performance-curves.md](../performance-curves.md#the-bar)).
   **Verification moves host work to proof time and to the start.** What holds of every step is proved, or checked once as the server opens: the three graphs
   above do not change while it serves. So the host's cost per plan invocation is to approach the least that has to happen at run time: choose the batch tokens, write the values
   that only this plan invocation knows, submit, wait, read the outputs, hand them out. A check that stays in a plan invocation needs a fact that nobody has before it, and
   costs O(batch tokens in the plan invocation), whatever the length of the requests and the size of the pool. Proof state is ghost (erased at compile time).
4. **A platform with an open ecosystem of plugins** (next subsection). The score is what a new model,
   optimization, kernel or device costs: a few small proofs inside its own plugin and no edit to Core or the Serving
   Engine (section 4).
