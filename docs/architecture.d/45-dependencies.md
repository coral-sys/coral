## 3. Layers and owners: dependencies

**Dependencies point down: core <- serving blocks <- plugins <- applications <- program.** Plugins sit above blocks because
some plugins implement a block's trait. A block never names a plugin: it takes plugins as type parameters or values,
and the root passes them in.

The standard library also provides verified memory pools. Only `runtime/execution` and
`runtime/request-state` may use `std/memory/pools` directly in the runtime. The pools depend
only on `support/collections` within Coral. This gives neither caller access to the chunk arena.

Two kinds of plugin follow:

- An **engine-agnostic plugin** uses no serving block, so a tier 1 engine or an engine of another design can reuse it. Op families and rewrite
  rules use Core; models, planners and frontends use the plain data of `plan/schema` and `runtime/requests` alone.
- An **engine-adapter plugin** implements a serving block's trait for one instance, so it uses serving blocks too:
  a device backend (`Backend`), a decode rule (`StepRule`), a weight format (`CheckpointFormat`), a host kernel (`HostKernel`) and a
  device's verified startup (`ServedTarget`) implement traits of `runtime/plugin`, and a cache policy (`PageReusePolicy`) one of `runtime/execution`.
  A kind of state that requests keep between plan invocations (a page pool, a request's part of a buffer, outputs kept on the GPU) implements
  `StoreSpec` of `plan/dataflow`, and a library lists its kinds as it lists its operators. The plan verifier takes any list.
  A kernel that wants to be told in a form of its own where the batched requests of a plan invocation leave their states has a writer of tables (`TableWriter` of `plan/dataflow`; the tree has none but a stand-in of a test), which its library names beside the kinds of
  state (`WithWriters`). The engine keeps the choice of the units and lends the writer the batched requests by number. The writer proves the laws that its words meet; the engine holds the facts of the plan's contract against them. The
  kernels' crate says which argument of a launch is which: a hint, held against the contract once at the verified startup. No crate but the engine and a test may name one (the lint rule `no-writer-in-a-server`): that answer is the writer's own word.
  A plugin-owned block table (`BlockTable` in `plan/dataflow`, named by `WithTables`) gives one word per batch token from that token's own request alone, and the engine writes it. Because the engine asks every contract fact on those words on each finished block, served binaries may use one.
  A session keeps pages, request slots and kept outputs itself, and for each request slot its recurrent states too. A recurrent state is one unit of its request slot (`RecurrentStatePool`,
  `std/memory/pools`), over which the request's plans write. Where a plan leaves the recurrent state after each step of a batched request, a plan invocation takes a unit for each of them from a
  common stock, and all but the kept step's go back when the tokens are judged. The scheduler may ask that a recurrent state stays for later requests (`BatchExecutor::keep_recurrent_state`):
  then the request goes on in a unit of its own, and nobody writes the one that stays. It asks right after the launch of the plan invocation that makes the state, which may still run: the next plan invocation reads it after that one, since both stand on one queue in this order. The units refuse a state from the middle of a batched request, where tokens after it did not count, whoever asks (proved). A cached sequence keeps its last recurrent state, and an earlier one in each interval of so many tokens (`--state-every-tokens`), so that a conversation whose client cut or rewrote it continues from the last one before the cut; no plan invocation is added for it, and with no free unit the earlier ones are evicted first.
  A plan may leave two recurrent states a batched request: the last one, and one *inside the prompt*, after the prompt's last whole page that a further token follows. Its kernels write that one in the
  same step, so the prompt needs no plan invocation of its own to stop there. The engine takes a free unit for it beside those kept for empty request slots; where none is free the batched request leaves
  none. Such a unit is nobody's current recurrent state, also not that of a request that waits, and every step of the batched request counts (both proved: `RecurrentStatePool::leave`). A caller that names each step itself (`submit_plan`; no server does) has such
  states in a store that the library provides (`SessionLibrary`; `KeptStates` of `plan/dataflow`).

The folder `std/` is a crate as well, `coral-std`: the package by which a caller outside takes models, operators, rewrite laws, the prefix cache and drivers with one dependency. It holds names of the crates below it and no code, and each
family stands behind a feature. It is the one crate with features (`tools/hygiene.py`, crate-features). No crate of this workspace depends on it, so no feature of it brings a crate into a serving root.

No crate of `std/` depends on an application or on the program (a test that needs one stands above it, in `tests/`), and no application depends on the program or on another model's
application. Only the applications and the support of their cards, all plain Rust, depend on a serving root. An application links the crates of one vendor alone. An
application and the program hold no proof, and the program holds wiring only: no code that a second binary would have to copy. The theorem is one for every choice (`CheckedExecution::serves`), so no
root states one of its own.

What only a test may do is not in the served binary. A recorder and a fake device are each code of a cfg or feature that is off by
default and that the served build refuses (`tools/served_rustc.sh`). A build that has one names it and does not start as a served one.
