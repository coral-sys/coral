# coral-fake-driver

## Role
The SIMT backend (`coral-backend-gpu`) on the recording fake vendor of `tests/ffi-fakes`, compiled only with the
fake-driver cfg, which no served build sets (`tools/served_build_guard.sh`): the fake device that a test binary's CPU
dry run opens instead of the GPU, and tests of the backend on it. What runs here shows the calls our code makes, never
a kernel or the vendor's runtime.

## Trust
No trusted claim rests on this crate. It holds `unsafe` only to build the vendor bindings over fakes (`with_syms`,
`with_entries`) and for the C entry points that the fakes and tests stand in with; lint rule tcb-unsafe excludes this one directory,
and strata.toml's `deny_reach` keeps every other crate from reaching it, so no build that ships links it (its library names tests/ffi-fakes through a normal edge, which strata allows this crate alone) (control:
`tools/lint_tests/test_layers_vendor_ffi.py`, `test_fake_driver_never_reached_by_a_shipped_crate`).

## Entry points
- `fake_device(ordinal, lt_files)`: the SIMT device on the recording fake vendor, with hipBLASLt over the pinned tree
  of `lt_files` (never loaded), for a test binary whose crate forbids unsafe code (the MI210 server's dry run names it
  as a dev-dependency under the cfg). `tests/device.rs`: it opens, its library is there, a file off its pin is refused.
- `stand_in::make`: stand-ins, in memory, for every file an MI210 opens, with their pins; `stand_in::declare` puts the plans' kernels among the made-up ones (`coral_test_plans::made_up`), which declare what the plans say. Whether a kernel may run at all, the real card's table says there, as at a real start: a start whose plans have one that it refuses is refused.
- `small::right`, `startup::open_on_fake`: a config of a Llama 3.1 cut to two layers, with a checkpoint of zeros and its pins, and the
  MI210's startup on the fake. `tests/open_mi210.rs`: it opens; `tests/open_mi210_refused.rs`: each wrong config is refused by name.
  Every startup hashes the whole checkpoint, 0.25 GB. A test that asks nothing of what one layer hands to the next takes one layer
  (`small::all_of_one_layer`, `two_gpus::small_and_config`), and a test file builds its model once.
  `tests/open_two_gpus.rs`: so on two; `tests/open_two_gpus_failed.rs`: a GPU, the library or a join fails while it opens.
- `fake-serve` (`src/bin/fake-serve`): `coral serve mi210` over the fake device, on inputs it makes itself from the
  checkout; it reads the served model's plans, opens every kernel, pick and pinned file for the small model, and serves it over HTTP until SIGTERM. Its model has one layer, and so has the one whose served plans it makes, but with `--layers all`. `tests/fake_serve.rs`, and beside it `fake_serve_end.rs`, `_log.rs` and `_waits.rs`.
  With `--words own` (`tokens::install`) each record and row samples a token of its own: `tests/fake_serve_tokens.rs` compares what 64 clients read over real
  sockets with what the record log says was sampled for each one's question.
- `h100::small`, `h100_boot::ready_in`: the same small Llama on an H100, from the H100's own catalog and lists of files, and a start of `coral serve h100`
  made ready in a folder. `tests/starts_h100.rs` runs it from the boot to the close, over the source of the root `coral-shared-h100`, with a planted fault
  for each step before the server listens. It shows the order of the steps and the calls to the driver. It cannot show: a kernel, a token, or how a
  kernel reads its arguments; NVIDIA's own open of a GPU (`tests/open_cuda.rs`); which algorithms the real cuBLASLt takes, since the fake takes every
  pick as one kernel on plain edges (`StandIn::accept`), so no product of several nodes and no real edge is met. What that server does for many clients, and what a step costs the host, is
  asked in `tests/fake_serve_h100.rs`. The digests of a pretend checkpoint are made once for each build folder and kept beside the test programs (`pinned_once`), for the first of a start's two hashings of the
  weights gives the same list each time; the server hashes them itself in every start and refuses what the list does not say.
  `tests/fake_serve_h100_fp8.rs` does the same for Qwen3.6 on its FP8 weights, with two of its 40 layers, over the root `coral-qwen36-h100-fp8-session`, and takes every size of a step; `tests/fake_serve_h100_fp8_speculative.rs` does it with draft tokens, with these layers and the drafter, over the same root: the sampler has a body there, so some draft tokens are right and some
  wrong, and each request's tokens are counted from the record log. Without further words it runs two servers, and with `-- --all` those whose draft tokens are all right and all wrong, and the planted faults. The tests `beside_a_prompt_*` (`tests/support/drafts_beside_prompt.rs`) are asked of the same server by a program of their own, `tests/drafts_beside_h100_fp8.rs`, with long prompts that come while others write: each writer keeps its draft tokens beside them, step by step in the record log, also where a client leaves and where conversations are restored from host memory.
  `tests/fake_serve_h100_fp8_wait.rs` and `tests/fake_serve_h100_qwen36_wait.rs` hold two more starts each of the servers beside them, so that no program's starts take long: what the two programs of a server share is `tests/support/served_h100_*.rs`.
  `tests/alike_*.rs` ask each target's server by conversations that begin with the same tokens (`tests/support/shared_prefixes.rs`): each finds its own tokens again from its second question on, and behind Gemma 3's window who pays for it, and how often.
- `tests/fake_serve_mi210_rule_width.rs` starts Llama 3.1 on one MI210 with what the root for draft tokens picks and plans that have no step for one, and asks for a request without a length: what the server tells of the longest request goes by the rule and not by the plans. **Which kernels a pretend server has.** At small widths no card has a kernel, so the plans themselves say what each one is (`coral_test_plans::made_up`), and such a start shows nothing about a declaration. Where the model keeps its published widths the card's own table can be asked, as at a real start (`coral_test_plans::card_kernels`; the launches are those of the stand-ins' code): `tests/card_table_mi210_two.rs` does it for Llama 3.1 on two MI210s, `tests/fake_serve_h100_deepseek.rs` for DeepSeek-V2-Lite and `tests/fake_serve_h100_fp8_speculative.rs` for Qwen3.6 on its FP8 weights with draft tokens, each on an H100. They say how many questions the table answered, and none may stay open.
- `tests/fake_serve_mi210_text_drafts.rs` starts `coral serve mi210` on one MI210, and `tests/fake_serve_mi210_two_llama_text_drafts.rs` on two, with draft tokens from each request's own text over its root `coral-shared-mi210`. The sampler's texts repeat themselves (`tests/support/repeating_text.rs`), so the look-up finds right draft tokens, wrong ones, some of both or none, a case each by its name; the same requests go to the server with `--draft-tokens 0,1`, whose answers have to be the same.
- `tests/fake_serve_mi210_two_llama_head.rs` starts Llama 3.1 with its trained draft head on two MI210s. The head's kernels have bodies (`tests/support/trained_head.rs`) that read the token and the place of each row from the memory that the plan gives them, so a head can be right, wrong or fed another row, and `tests/support/trained_head_cases.rs` counts what the model's steps accept.
- What the host costs a step, by hand: `cargo test --release -p coral-fake-driver --features only-by-run-sh --test fake_serve_h100 -- --host-table [steady:8 | long:1 | busy:40 ..]`, with
  `--cfg coral_fake_driver`. The fake GPU takes 3 ms a step (`CORAL_HOST_STEP_US`; 0: none) and says how long it stood idle, how long the server's thread worked, how often it
  asked the heap and the driver (`coral_ffi_fakes::host_time`). Compare two trees only by turns in one job. Not in it: a real driver's own time.
- `tests/open_h100.rs`: a program for a card, `--cfg coral_graph_probe`: the pinned files of a real H100 opened part by part.
  With the fake's cfg alone its first three parts run over small C libraries, with three controls. Nothing that it serves is evidence.
- `tests/unserved.rs`: `coral serve` and `coral pin` for the targets that `coral` does not list, `--cfg coral_graph_probe` for a card; `serve` starts none without `--unverified-test-build`.
  With the fake's cfg alone it pins and starts the served Gemma 3 27B on two MI210s over stand-in files and the MI210's own declarations of its kernels. With all of it it comes to the checkpoint; a kernel without its origin, an origin that names no row and a host with a byte too little memory are each refused by name.

Each file in `tests/` says at its head what it shows and what it does not.

`tests/graph_order` is a hardware test too: a captured whole step of the served plans against its launches one at a time, on an MI210 or on the
fake one (`--cfg coral_graph_probe`; its README).

Run: `bash tests/fake-driver/run.sh` (this crate's tests and every other crate's test file that names the cfg, in a target
directory of their own, and `tests/ffi-fakes/served_guard_check.sh`: the served-build guard refuses a binary with the cfg).
The servers that take minutes to start (`tests/fake_serve_*/`) are compiled there and run once a day, each test alone, by `served_by_hand.py` (coral-main-served-daily); so are four of the comparisons of captured graphs (`tests/graph_order*/`), with one small size each. coral-main-fake-driver runs it on every push, a pull request's check the test files that the request edits; one of these that ran no test is red (run.sh, `--most`).
`--part 1/2` and `--part 2/2` run it as two jobs: each file is in one of them, and `test-seconds` in this directory, a run's own times,
makes them about equally long; a new test file needs no line there. By hand in the build pool take six parts: four were cut by the tests' limit on a full machine, six ended in 190 to 370 s. By `test-memory` no more run at once than hold `FAKE_DRIVER_GB` (40) together. With `FAKE_DRIVER_SERVERS=1` (as the public nightly runs), tests that launch multiple servers run them one at a time for low-memory machines, and `test-memory-one-server` lists what each file takes.
