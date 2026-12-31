## 3. Layers and owners: captured graphs

**A captured graph is checked as it is made.** The plans themselves say which of them are captured as graphs, so a target cannot say otherwise. At each capture the server reads the
graph back from the vendor, and refuses one in which a launch of Coral's own kernels, a byte of its arguments or the order between calls is not the plan's. Of a call into the vendor's library it asks the kind of each node, the workspace and the order, and not the operands (`std/backends/gpu/src/capture/order.rs`, proved, as is `read_back.rs` beside it, which puts the driver's answers into the check's words). That the vendor runs a long graph as it
reads back is believed (assumption `graph-faithful-replay`): a card has to compare the longest plan of each number of GPUs with its launches, the lists in `release/replays/*` name the plans that were compared, and no start asks for that. Which decode rules are Coral's own, the server's build reads
from the sources of `std/decode`, so a new rule needs no edit there.

An application of Coral's own is one line in the program's list (`SERVED` of `cli/src/lib.rs`), which names each by its constant and holds nothing else; anybody else hands their applications to `coral_server_command::run` from a program of its own
(`tests/external/server` builds one from outside the checkout; its card is made up and opens no session, for which a root over `coral-runtime-serving` is needed).

```text
Program                  cli             the coral binary and the one list of the applications that it serves
Applications             engines/<model>/<device>
                                         a model on a device: which kernels, planner, settings and root it uses, and
                                         what was measured, as one value that the shared boot takes
Plugins                  std/<kind>/*    one model, planner, op family, rule, kernel set, device, format, decode rule,
                                         writer of tables or frontend. What every server shares is server/: the boot
                                         order, pins, banner and serving loop, the boot of any GPU (server/startup) and
                                         the support of each card (server/devices/<device>). std/devices is a device's verified
                                         startup, std/backends/gpu-init what all GPUs share of it, and std/devices/<device>/src/collectives.rs the
                                         measured tables of its collectives. The checked serving roots, which pick the plugins and the pins, are engines/shared
Serving blocks           runtime/*       one execution design; no instance of any plugin kind, no policy
Core                     core/*          the tiny verification core (core/spec, the claim's words; core/theorems,
                                         their proofs) and the bottom foundations: facts every engine design
                                         needs, the submission records (runtime/submission, trusted), and the trust
                                         ledger (support/sha256, trusted). The vendors' bindings are plugins
                                         (std/drivers, trusted)
```

| Zone | A crate belongs here when |
| --- | --- |
| Core | an engine of another design (a persistent megakernel, a whole-step TPU engine) would use it unchanged |
| Serving blocks | a second continuous-batching engine would use it unchanged, and it holds no instance and no policy |
| Plugins | it names one model, op family, kernel set, device, format, decode rule, writer of tables, frontend or card, and another application could use it unchanged. One user is enough |
| Applications | it chooses or tunes parts for one model on one device, even where the choice is only a constant |
| Program | it lists applications, and wires them into one binary |
