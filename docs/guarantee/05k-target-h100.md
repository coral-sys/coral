### The target `h100`: Llama 3.1 8B on one H100

This page holds what is said of this target alone. What holds for every served target stands on the pages beside it.

- **Serves** on one H100, and on no other number.
- **Step plans:** four, one batch token of one request, one batch token each of up to 8 and of up to 32 requests, and 512 batch tokens of up to 32 requests, over 28,672 pages of 16 tokens. All running requests have 458,752 tokens together,
  one request at most the model's 131,072, and more pages are refused; `--pages` takes fewer.
- **Accuracy test of the whole model:** compared with float32, on a test build with two step plans whose attention takes a request's keys in one run. It passed with up to 32 texts at once, and one user at a time did
  not meet the rule. The plans for a token of 1, 8 and 32 requests that serve now cut the keys into parts. The four plans that serve were tested on a test build on 26 December 2026 with up to 32 texts at once and passed:
  1.024 times as far from float32 as vLLM 0.34.0, where the rule adds two errors and allows 1.05. With one text at a time 1.028 times, with two errors 1.037: passed ([What is not claimed](05g-what-is-not-claimed.md)).
- **Attention** is taken to be right only up to a scaled score of 16,384. The largest that a prompt can give is 14,876 ([what K says](50b-what-k-says.md)).
- **Runs of its kernels on a card:** each contract that its plans of 27 December 2026 run was asked on an H100 at the sizes of these plans, up to that day, and passed by the rules of its day, some with a question left open (57 contracts). No start asks for such a run, and a kernel, a size or a plan that came later may have none ([how a kernel can be tested](50c-how-k-is-tested.md)).
- **How long the texts were in those runs,** counted on 29 December 2026 from the answers that were found: the model takes 131,072 tokens; with how long a text its attention was asked is not known, since no answer of it was found that says so. An error that grows with the length of the text shows in no run with a short one.
- **Kernel entries:** its plans launch 14 of the 18 that the H100's kernels have for this model. The other four are the fed token and three for plans on two H100s.
- **Structs:** five of its kernels take one, the two builds of the attention, the one that joins a request's parts and the two that prepare their work.
- **Tensor maps:** no kernel reads one. Both builds of the attention have places for five among their arguments, and by the machine code of the builds they read none of them; the kernel that joins a request's parts has no place for one.
- **Experts:** the model has none.
- **Other neighbours:** in its steps for a token of up to 8 and up to 32 requests FlashAttention-3 cuts a request's keys into 1 to 32 parts by the lengths of all requests of the step (`flash_prepare_scheduler.cu`), and the parts' sums are joined at the end. So a request's numbers can move with the number of its neighbours and with their lengths, as in vLLM, seldom so far that another token comes out. Company also decides the size of the step that a request stands in, and another size runs other builds of the kernels. Item isolation says nothing of it: it holds the count and the lengths of all batch tokens fixed ([what is trusted](50-trust.md), 5.2).
- **Batch tokens of two requests:** no contract of its plans has an item with batch tokens of two requests, for the attention with a request's keys in parts by reading ([wrong numbers](05i-wrong-numbers.md)).

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | All four step plans were compared on H100s (two cards of one machine, the plan for 8 batch tokens on the second) on 26 December 2026, in 3,731 rounds, and no byte differed. Their list is in git, in commit `aa7b1e5c9032`: the card's list of today has a longer plan, of Qwen3.6-35B-A3B-FP8. |
| `kernel-contracts` | Launches of the vendor's matrix library. Each is held to its declaration like any other; how far a pointer of it may reach in 32 bits nobody states, so that is believed and not asked: 516, of 1,525 launches of kernels and picks in the four plans, about a third. |
| `device-runs` | The launches of the runs of its 57 contracts and of the comparison of its four step plans ended, 25 of the runs on 25 December 2026, 32 on 26 December 2026 and the comparison on 26 December 2026. |
| `pdl-wait-first` | Three of its kernels have the instruction: `fa3_fwd_hd128_bf16_paged_causal_m64`, `fa3_fwd_hd128_bf16_paged_split_causal_m64` and `fa3_combine_bf16_k128_s32` (the attention with a request's keys in one run, with them in parts, and the join of the parts). On 25 December 2026 (NVIDIA H100 80GB HBM3, driver 580.196.07) every launch of the runs with the keys in one run came back, and so did those with the keys in parts, the join too, on 26 December 2026, and all of the comparison of the four step plans that day. No start asks for such a run. |
