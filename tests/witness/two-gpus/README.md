# coral-witness-two-gpus
## Role
One small deployment on two GPUs and one run of it, written out in full. The run meets every premise of the end-to-end theorem, `theorem_e2e`, and the trusted rows about host work hold of it (`e2e_premises`). So those premises can all be true at once. It does not show that they catch an error.

It takes plan data, model data and one checkpoint file, each as a parameter. No server would open these plans, and the logs are not ones that a session writes; the section "No server would open these plans" says why.

The graph has a norm, a sum, an output head and a sampler. The sum's weight holds two matrices, one after the other; each is multiplied with the same vector on one GPU, and the two products are added. The head's rows are split over the vocabulary, half on each GPU. The sampler runs on both GPUs. The run has three records: one loads the weights and two serve one token each.

What it leaves out:
- The logs hold only the completions that the runner's calls hold, and no ticket (`run_log`). The order of two events that share memory comes from those, from each device's one stream and from the plans (`log_order`).
- No captured graph is replayed, no step reads another serving step (no KV cache, no attention), and no plan's entry states an integer fact.
- Every launch has a made-up code of 32 bytes (`local::digest_of`, `local::vendor_code`). That a target declares kernels with these codes is not shown.
- The sampler is the served op, at temperature 0 in both steps: it takes the largest logit, so no token is drawn at random.
- In the first serving record a buffer holds 0 until its unit writes it, so a missing write would show. The second record finds almost the same numbers from the first, and both tokens are 1, so there it would not.

## The premises of the end-to-end theorem
`e2e_premises` asks every premise of `theorem_e2e` of one run, the token run at its last record. `lemma_list_is_whole` shows that its list gives every premise set that the theorem names: a premise added to one of these sets and not to the list breaks that proof. A whole new set would not.

| Premises | State |
| --- | --- |
| physical safety: `physical_premises` | shown. `startup_ints_ok` and `int_carry_ok_through` hold for nothing: no plan states an integer entry fact |
| serving: `serving_premises` | shown |
| `request_dependencies_and_leaves_valid`: `rule_requests_ok` | shown |
| the same: `rule_checked` | shown of given plan data (`says_run`) |
| the reference link: `exact_lens_all`, `pad_slices_all` | shown. `pad_slices_all` holds for nothing: no step pads |
| the checkpoint: `files_pinned`, `operator_graph_matches`, `weights_ok`, `weights_from_checkpoint` | shown of given model data and one given file (`says_model`, `says_file`), pinned to its own digest |

The trusted rows (`trust/assumptions`): four files name formulas over a run, and all ten hold of this one.
- `record-op`: `kept_slots_truthful`, for nothing: no upload of this run sends back bytes that a card had left on the host (`log_order::lemma_sub_kept`). `run-host-truthful`: `host_thread_logged` and `host_memory_truthful`, of what the host did here (`wit_ran`). So do all their conditions (`rows_apply`), so neither holds for nothing. The general half of the second's proof is one file for all three example crates, `tests/witness/miniature/src/host_past.rs`, read here by `#[path]`.
- `kernel-contracts`: `device_safe` (`instance::lemma_run_device_safe`) and `device_ok` (`serve_witness::lemma_witness_device`). `device-runs`: `device_trace_logged`, whose conditions `rows_apply` asks too, and `device_ran_logged_calls`, `device_respects_waits`, `completion_reports_truthful` and `device_trace_wf_ok`, which are premises above.
- No other row names one: each is about one call, pinned code, a file or number format, or a fact about real numbers, or has no premise of its own. What the logs and the devices did is asked by the premises above.
- That there are such plan data, model data and such a file is not shown: they hold vectors, which no proof can build. This run reads no page table word. The crate `miniature` has a run that does, and it meets every premise set too, with a step rule of its own. That the tokens told are right is not shown of this run; the one-GPU example shows it of its own.

## No server would open these plans
This is an example for the premises that read the deployment, the run and its logs. It is not a deployment that Coral's plan verifier and verified startup accept, and they would refuse it for five reasons. So it says nothing about the premises that rest on a verified startup: the state of the session's path, what the session keeps while it runs, and what its verified startup gives.

| What the example has | What is asked | Who refuses it |
| --- | --- | --- |
| the host's four cuts of a weight are contracts of their own | each host unit is one that a host kernel has: `HostSliceKernel`'s cut or `FillKernel`'s copy | the verified startup (`host_units`) |
| the library links no law for the two splits, and its ops have no rule for lengths that code can run | both, for every split and op of the graph. What they would show is proved here of the policy itself (`instance::lemma_run_sealed`) | the plan verifier (`Library::check`, `check_exact_lens`) |
| the gather's outputs are views with guards | a value's view has none | the plan verifier (`check_static_bindings`) |
| the facts about weights have a stride, which is 0 | a value that lasts is stated as a whole array, with no stride (`lasting`) | the plan verifier (`check_entry_kinds`) and the verified startup (`check_startup`) |
| a buffer's size is a parameter | an inbox's size is a number | the verified startup (`open_places`) |

A program found these: it ran the verifier's and the verified startup's own checks on a copy of the plans that was written by hand as plan data. So "refuses" is said of that copy. With these five changed, and with declared kernels and digests that the program made up, the same checks accept a deployment of this shape. No record of it was submitted, and nothing compares the copy with the deployment here. By reading, not by proof, the first, the fourth and the fifth also make a premise about the opened plans false of this deployment.

The logs are not a session's either. A row's log here has a note (`Saw`) at every event of another row. By reading, a session writes one only when it sees a record finished and after a host read, and none on the row that fills.

Not here, and so not shown: that the premises of a running session's proof hold together. They also speak of the session's own parts: its verified startup, its devices and host rows, each launch's code, and the homes and names behind the run's addresses. No example with two GPUs shows them all together.

## Trust
Proofs only, with nothing assumed. A plain build has only the data types, and nothing that ships depends on this crate.

## Entry points
- `e2e_premises::lemma_run_premises_together`: the run meets every premise of `theorem_e2e`; `lemma_run_concludes`: what the theorem then says of it
- `instance::lemma_run_serves`: with no parameter and no premise, the core's premises hold, no item of the run faulted, and every token is clean; `e2e::lemma_run_e2e_sets`: `theorem_e2e`'s sets for physical safety, serving and the reference link
- `claim::lemma_run_requests`: the run serves two requests, with the prompts `[1]` and `[1, 2]`, by the served token rule `SampleOne`; `rule_from_list`: the policy, the codecs and that rule as rows of plan data
- `path_premises::lemma_run_premises`: what the session's path asks of the deployment and the run alone, at record 2; its table lists every such premise and which are not asked yet
- `path_premises_host`: what the host did at each entry of its two rows, the two trusted formulas about it, and the conditions under which they say something; `past_rows`: no two calls of the run race and no call has a false fact, each read on its own past
- `serve_run`: the run and the policy; `bf16`: its numbers as 16-bit floats; `run_log` and `log_order`: its logs and their order; `deploy` and `full`: the two plans, the graph and its certificate; `serve_witness`: the run is reachable
