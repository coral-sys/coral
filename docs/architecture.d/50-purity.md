## 4. Core and Engine purity

Core and the Serving Engine are the platform of section 1.1; everything specific to one model, op family, kernel or
device is a plugin. The rules below keep the platform small and stable, so a third-party crate can plug in and the
three scalability guarantees hold.

### 4.1 What Core and the Serving Engine never contain

1. **No model.** No model name, closed list of models or model-specific branch. A model reaches the engine as data
   from the target that names it. Checked by verus-lint rule `model-name`; and no crate under `server/` reaches
   a model crate by a normal dependency (`strata.toml`).
2. **No closed list of op families or kernels.** Core defines the op interface and statements generic over it. The
   closed enum a deployment matches on is built in a plugin, so the solver still sees an exhaustive match.
3. **No vendor.** No vendor or device name, vendor struct offset or device constant. A device is reached only
   through the backend trait and its FFI trust assumption; argument offsets come from each kernel's manifest data. Checked
   by verus-lint rule `vendor-symbols`.
4. **No per-kernel or per-family code.** No reader, checker, item form or proof arm written for one kernel or one
   op family. A kernel enters as a declaration (its ops, operands, batch layout and ABI) that one generic reader reads
   and one generic checker checks; an op family's meaning lives with its descriptor in its plugin. Checked by
   verus-lint rule `layer-purity`.
5. **No per-deployment proof.** No statement assumes world 1, one plan, one device or one decode rule.
6. **No second engine without a new execution topology.** The Serving Engine is generic over the device backend; a
   new engine is justified only by a different execution topology (for example a synchronous engine).
7. **No library extracted from one consumer.** A mechanism moves into Core when a second, independent consumer needs
   it, and every exported spec or proof function has a consumer that a build exercises.
8. **No plugin and no policy inside a serving block.** A block names no concrete plugin and makes no policy choice
   (which steps to schedule, which requests to admit or preempt). It takes each as a type parameter, a trait object
   or a value, and the root passes them in. A registry, catalog, rule set or loader reaches a block the same way.

### 4.2 How each extension plugs in

Every extension (a model, an op family, a graph rewrite, a kernel, a device backend, a decode rule, a frontend) is a
plugin: a crate or data under `std/<kind>/` for its kind, plus one line in the list that uses it: an operator, a law, a number format or a
decode rule in the lists that a serving root names (its `impl RootPicks`; what several roots name is one list, in the crate that has the entries), an application in the program's list (`cli`), with its choices in a crate of its own under `engines/`. The root itself names the
verified startup, the weight format, the host kernels and the cache policy. It edits no
Core or Serving Engine crate, and what it proves is set by the plugin contract it implements and stays inside the
plugin. A decode rule is an op family (4.3). A new device also needs its FFI crate in `std/drivers` (trusted, one row,
signed growth): it is the byte-level plumbing to someone else's software (section 2). What a GPU beside that writes is in section 3. The
kinds that `std/` holds are its directories; [README.md](../../README.md) lists them crate by crate.

### 4.3 Invariant O: the output is a node

What a request receives (a text token, a block, an embedding, a stage's output) is the value of one node of the
reference model graph (G1), which holds the request's decode node beside the model's operators. That node is an ordinary op of the graph (sampling, for
text, is one), its kernel is an ordinary declared kernel, its inputs (the logits row,
the request's settings and random key) are ordinary operands and step-table columns, and its value reaches the host
through the generic read-back seam. So a new sampler, filter or penalty is an op family plugin, like any other, as long as what the request asks of it reaches the
request's own output alone.

A grammar mask that carries its state from step to step is not one today. It needs the state of the grammar's automaton, which starts from what the request asked and which each later step reads, and a leaf
like that is refused. A picture that a request sends is another case, and an adapter would be: it is a kind of value of the rule's links, which a step of its own holds and later batch tokens read (section 1.1).

```text
model graph (op nodes) --> logits row --> decode node (an op) --> token --> generic read-back --> client
                                                  ^
                              settings and random key (step-table columns)
```

**Rank 0 picks; the host reads the pick there.** The sampler runs on rank 0 alone, by the same contract as on one GPU.
The host reads its pick and sends the next step's token to every rank, so all ranks go on from one pick. No other rank
holds it: a plan that reads the pick on another rank needs a unit that sends it there, and the plan verifier refuses a
plan without one.
