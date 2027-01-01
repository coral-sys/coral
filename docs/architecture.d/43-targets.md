## 3. Layers and owners: targets

**Where does a target's policy go? Into the target's own crate, `engines/<model>/<card>`.** What differs between targets is a value, a function or a type that this crate names, and it is settled
when the target is compiled: its step sizes and the kernel that runs at each, the memory that its pages get, what was measured with this model on this card. In `engines/llama31/mi210`, for example, Llama says at which steps
it takes each attention kernel; the card's own crate says only where each kernel is right. A target's decisions of the scheduling are a module of that crate, or, where they are
to be built and tested without its kernels and plans, a crate beside it, `engines/<model>/<card>-policy`, as Gemma's on the MI210: plain Rust that the target names, that opens nothing and that names no kernel. A shared crate (`plan/`, `graph/`, `runtime/`, `std/`, `support/`, `server/`) holds small general pieces that take such a value as an argument or a
type parameter. It never asks which target runs: it compares nothing with a target's name, a card's name or the number of GPUs that one target has, and it gets no new field or start option that one target uses and the others switch off.
What the plan or the checkpoint says is different, since any target may meet it: recurrent states, a store with a sliding window, a plan on several GPUs. Shared code may branch on that. To decide, think of a target written outside Coral,
with a model and a card that Coral does not know: if it needs an edit of the shared crate, the choice stands in the wrong place.

**What GPUs share is written once, and a target is a card, a model and their pair.** Beside its kernels and its backend, a device needs three things to
be served: its verified startup (`std/devices/<device>`, checked), its serving root (`engines/shared` or `engines/<model>/<card>-session`, checked) and the support of its card (`server/devices/<device>`, plain).
The verified startup and the card's support hold only what is the device's own, name no model, and take the rest from a shared crate beside them. What serves one model on the
device is an application, `engines/<model>/<device>`, which picks from all of these:

- `std/backends/gpu-init` opens any SIMT GPU: it checks each group of files against its pin, starts the GPUs as the ranks of one group and closes them
  after a refusal. A device gives its pins, its constants and its `VendorOpener`: its vendor's driver, the names of two groups of files, with the
  proof that they differ from the others, and the three calls that open a GPU and its libraries.
- `server/startup` boots any GPU target: it finds the GPUs, builds and places the plans, reads the files, opens and serves. It takes one value,
  `Application`, of three parts:

| Part | What it says | Who writes it |
|---|---|---|
| The card (`Card`) | how its GPUs are found, its kernels' files, its further files, its serving root | `server/devices/<device>`, once for every model on it |
| The model (`TokenFamily`) | how its `config.json` is read, what it keeps from step to step, the tables made for it | the model's crate, once for every card |
| The pair (the other fields) | the kernels that its plans may use, the function that makes the plans, the number of GPUs that it serves on and how it runs there (`BootConfig`), what was measured, the stand-ins | the application |

What a model keeps from step to step is data of the model, not a case in the plan builder: stores (`StoreWire`), each a set of numbered units that are
taken and given back together, and the regions of each (`RegionWire`), a buffer with the bytes of a cell. Pages of keys and values are one store, a
recurrent layer's states another. The builder makes plans for both; on two GPUs each one's store holds its half
of a state. The plan verifier accepts them. Both the checked execution and `coral-runtime-serving` can keep a model's pages in several stores, each with a block table of its
own. A store of which steps read only the last ones may let a request's old pages go: the config says how many steps it keeps (`StoreConfigWire::steps_read`),
and the start promises what that is worth (`windows_said` in `runtime/serving/src/start.rs`) or refuses by name. The start refuses two such stores that keep different numbers of steps
(`WindowsUnlike`), and the engine a plan with pages of two sizes (`CellsDiffer`). A config whose every store lets pages go is refused where a root asks for its prefix cache's page sizes
(`coral_runtime_serving::page_sizes`, as every language model's root does), and by the server's loop. Where a model has both kinds, the prefix cache finds
a request by the first store that keeps every page, and a table beside its tree says which of a mark's pages behind the window it still has. The server's loop counts
the pages behind the window apart from the others. Gemma 3 on two MI210s (`mi210-gemma3`) is the served model with such a store: 52 of its 62 layers have one, and the other 10 keep every page. Qwen3.6 on one H100
(`h100-qwen36-fp8`, on its FP8 weights) is a served target whose model keeps a state; `h100-qwen36`, on 16-bit weights, is not served now (`WITHDRAWN` in `cli/src/lib.rs`). The FP8 targets are a crate of their own, since their roots link another library: the plain one, and `h100-qwen36-fp8-mtp`, with speculative decoding.

**A target on a TPU is made of the same parts.** Its verified startup is `std/devices/tpu`, its root `engines/shared/tpu` for v5e chips and `engines/shared/tpu-v6e` for v6e, its card's support `server/devices/tpu`, and a model on it is an application, `engines/llama31/tpu` for one. The kernels' files that it pins are compiled programs with their
texts. The eight chips of a host are one device of its plan with eight ranks; on GPUs each rank has a device of its own. Llama 3.1 8B is the target `tpu` on v5e chips and `tpu-v6e` on v6e chips ([the design](../designs/compiled-steps.md)). The tree has no compiled target for Qwen 3.6.

`BootConfig` says how the target's sessions run. A target serves on one number of GPUs. A model that a card serves on two numbers has an application for each, and the command may hold them
under one name: `coral serve mi210` takes the one for as many GPUs as `--gpus` names (`ByGpus`, `cli/src/by_gpus.rs`), and no other place looks from a number of GPUs to a target. Beside that number `world` (`WorldConfig`) says:

- the cached positions of a page, and the most pages of the pool for each GPU;
- how many states each store of a recurrent model has (`states`), where the kernels are built for one number;
- the most plan invocations in flight at once: two for `tpu-v6e`, one for every other served target.

As many requests run at once as the largest plan holds, each in a *request slot*. How a prompt goes in, by pieces or token by token, is the model's own word (`TokenModel::prompt`).

It also says how long a plan invocation may take and which decode rules the target serves. The deployment that opened has to hold exactly one of those rules, and no other. A config with a 0
where a number has to be, or with more plan invocations in flight on several GPUs than the card allows is refused as the target is compiled if the target asserts
`BootConfig::right_for`, and by the start in any case. What a session on several GPUs may do is said by its checked root: how many plan invocations may be
in flight (`SEVERAL_DEPTH`: two on the MI210, one on the H100; every target on GPUs runs with one) and whether a step may take its token on the GPU
(`SEVERAL_FEED`, no today).

The config of a session (`SessionConfig`) names the stores of pages and says the longest request. A model that keeps no pages has a config with no store at all, and it starts: what is refused
above is a config whose every store has a window. An outside RWKV-7 and an outside Mamba-2, made-up small models on the CPU, start so in tests (`tests/external/rwkv7`, `tests/external/mamba2`); no target serves such a model yet.

So a second model on a card is one more constant, and serves by a name of its own. No field has a default: a target that leaves something out does
not compile. A checkpoint of another model is refused by its kind, and so is another number of GPUs than the target's. Neither
shared crate names a device or a vendor. The pins stay with the device, and its verified startup holds every byte that the boot hands it to them.
