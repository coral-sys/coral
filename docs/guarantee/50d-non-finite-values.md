**What a non-finite value does to a run.** This is what the code on `main` does, and what the server does.

- **A non-finite logit ends one request.** The sampler of either card gives `-2` for a row
  with a logit that is not finite. The emitter keeps only tokens the step rule
  accepts (`gate`, `runtime/output-streams/src/emit/gate.rs`), and the token rule accepts
  only ids of the vocabulary. So the token is never sent, and the request
  ends as `End::Fault`. The client gets an error: HTTP 500, or an error event
  if the reply is streamed. What it was sent before stays valid.
  With draft tokens a step can run behind the last token of an answer. Where that step alone gives no
  token the answer is whole, and it ends as finished.
  The other requests of the step go on.
- **An overflow in a norm is not noticed.** Llama 3.1 8B's two norm kernels on the
  MI210 (`ind_86034d73`, `ind_5727e995`), and the same two texts compiled for the H100
  (`ind_86034d73_sm90`, `ind_5727e995_sm90`), add up the squares of a row in f32. One
  finite value of 2^64 or more in the row makes that sum overflow, and so do 4,096
  values of 2^58. The kernel then scales the row by 0 and stores a normed row
  of zeros; `ind_5727e995`, which adds its two inputs first, stores their sum as
  always. Zeros are finite, so the run goes on, and an ordinary token can come out
  and be sent.
  The zeros are a wrong finite result, a miss: the claim about values says nothing of
  the tokens computed from them. Nothing marks those tokens. This falls short of
  requirement 1, which says that an erroneous value never yields an output.
  Gemma 3 27B's plans of text have four other norm kernels: the plain one (`rmsnorm_bf16`), the one of the queries and keys
  (`ind_8694c5e8`), and the two that also add to the residual, after attention (`ind_e8dd7a8e`) and after the feed-forward
  block (`ind_1fbd4e9c`). They overflow in the same way: from about 2^64 on, which bf16 can hold, one square is above what f32
  holds, `1/sqrt(+infinity)` is 0, and each takes the row's norm as zeros and goes on. This was read in their source or
  compiled code, not run. The picture part has two more, a layer norm that adds to the residual (`ind_6d55453e`) and the norm after it (`ind_f6acc0c1`); what an overflow does in them was not read.

- **A number that a norm loses near zero is not noticed.** For each number `h` of a row and
  its weight `w`, Llama 3.1 8B's norm kernels of either card compute `h * s * w` in f32, from left to right. Here
  `s` is `1 / sqrt(m + 1e-5)` and `m` is the mean of the row's squares. In the add and norm,
  `h` is the sum of the two inputs. The kernels keep subnormal numbers, so `h * s` loses
  digits below `2^-126`, and at `2^-150` or less it becomes 0. A large `w` does not bring it
  back. Take a row that starts with `2^57, 2^-99` and is 0 after that: `s` is `2^-51`, so the
  second product is 0. If the second weight is `2^127`, the kernel stores 0 where the
  exact result is `2^-23`.
  - *When this is a miss.* The contract allows an error of one unit in the last place plus
    `2^-8` of the row's largest exact result. With a first weight of 1 the largest result in the
    example is 64, and the 0 is allowed. With a first weight of 0 it is not. Then
    the claim about values says nothing of the tokens computed from it, and nothing marks them.
  - It is not shown for the targets `tpu` and `tpu-v6e`, whose chips turn the smallest 16-bit floats into 0.
  - *When it is not.* If no weight of the norm is above `2^16` in magnitude, this loss stays
    within the bound for a result stored in bf16, as both kernels store it. That is calculated by hand, neither proved nor tested. A result that is
    itself that small is stored with fewer digits, or as 0 below `2^-134`; the
    bound allows this.
  - *Gemma 3 27B's four kernels* compute `h * s * (1 + w)` with `1e-6` in the place of `1e-5`. The same calculation by hand
    holds for them, since `1 + w` is within `2^16` and the constant plays no part in it, if they keep subnormal numbers.
    Their machine code was not read for that.

  - *What is checked.* The verified startup refuses a checkpoint in which a norm reads a weight with an
    element above `2^16` in magnitude, or above `2^15` where the weight is stored as its
    distance from 1, as Gemma 3's and Qwen3.6-35B-A3B's are, by the weight and the element (`check_weight_limits`,
    `runtime/execution/src/session/opened/weight_limits.rs`). It refuses a plan in which a norm
    reads anything but a stored weight there, such as a slice. That a session that opened has
    only such weights is proved (`weights_within`). The limit is the operator's own (`ports` of
    `rms-norm` and of `rms-norm-plus-one`, `std/ops/dense`), so it holds on every device; a proof reads it there as `2^16` and
    as `2^15` (`example_norm_bounds`). An operator says of each of its inputs what it takes, and the verified startup
    refuses a plan with an input of which its operator says nothing. No
    check looks at the row `h`. The 65 norm weights of Llama 3.1 8B are all below 3 in
    magnitude. The layer norm of Gemma 3's picture part (`layer-norm`) sets no limit, so none is checked for its weights.
- **The pages that a request read or put into the prefix cache go when it ends as a fault, or may have
  had one unheard.** An output behind a wrong draft token, or behind a whole answer, is none of the request's, whatever it was: its pages stay,
  and the places that such a step wrote are in no page that is offered before they are written again. The session itself takes out the pages of a request with a fault, and
  those after them, in the call in which it judges the tokens (`deliver_completed_tokens`); no match after that gives one. Of the withdrawal
  it is proved that the cache then has no page of that request and none after one, and that it keeps a recurrent state for later requests
  only for a page that it still has (`PrefixCacheCoordinator::invalidate`, `runtime/execution/src/session/control/prefix_cache.rs`; `states_right`, `std/memory/pools/src/cached.rs`). So
  the state of a page that is gone is not found, and takes up no place in the cache. That the
  session asks for a withdrawal at a fault is in its code and tested, and its contract does not say it. It asks also if
  an output was no token and the client left or the request was over by then: a record's tokens are judged by the request slot, whoever is gone.
  A page goes into the cache only once the tokens of its record were judged. What a request goes on with, and each token of a whole answer, passed the
  step rule's own test of the token, and that is proved. It is the test that every
  delivered token passes: a fault that still leaves a token of the vocabulary does not
  show in it. A request that already reads such pages goes on with them.
  The server's loop asks the session for the same when the drafter had a number that is not
  finite for a request; that it asks is tested, not proved. It does so since the network's own cached positions lie in these pages. It sees that at the first
  draft token, and not at all if the request ends before one: the batch tokens of a prompt ask for none, so
  a break there shows only at the first draft token after them, and a request that comes before it
  reads the pages. Its tokens are the model's own all the same.
  *On `h100-qwen36-fp8-mtp` this is inferred from the draft tokens.* vLLM's kernel picks them, and for a row without
  numbers it gives token 0 and does not say so. So the server takes a request for broken when a step
  gives it more than one draft token and each is token 0, or when the only one behind a prompt is, where more than one batch token of it ran in that step. A single token 0 behind one batch token does not count, nor one that nobody asked for, as behind a piece in the middle of a prompt: the next pass that is asked reads all that such a piece wrote. Token 0 is an ordinary token too, the exclamation
  mark, so this can be mistaken. Then pages leave the cache that were right, also those of other requests that went on from the same pages: later
  prompts take longer, and no token changes. A first draft token other than 0 clears the request, whatever stands behind it. The first pass alone writes cached positions that stay in the pages.
  Where a later pass wrote, the first pass of a later step, not always of the next one, writes again before that place is in a page that stays.
- **A value can also vanish in attention.** The MI210's attention gives a
  position whose score is minus infinity the weight 0 if another score is
  finite. So an infinite key, which the cache write copies as it is, can leave
  no trace in the result.
  Of the served kernels of our own one writes something else for such a number than its arithmetic gives.
  The sampler writes `-2` for a NaN or an infinity, as said above. (The rounding
  to bf16 keeps a NaN a NaN, and the embeddings look at the token's number.) In the
  others such a value changes the numbers that are written, never where they are
  written.
  That was read in the compiled code of all of them that the MI210 served on 26 December 2026, Llama 3.1 8B's and Gemma
  3 27B's, not run. Of the H100's no such reading is on record. The kernels of hipBLASLt, cuBLASLt and RCCL were not read for this, nor those that only another target than `h100` launches; its page says what was. The router of a model with experts branches on its logits
  too,
  and leaves no trace of a NaN or an infinity there. Whether the plans of a served target have experts is on its page.
- **No one reads the error word.** Some kernels set a bit in a shared
  word on the GPU: the embedding, the head rows and the rope rows for an index out
  of range, on the MI210 and, from the same sources, on the H100. The plans never copy that word to the host, no unit clears it, and the
  server does not check that it is there. A set bit stops nothing.

**What the claim says then.** An answer computed from an item that faulted is
not covered by the claim about values. That is decided for each output by what
it was computed from (`clean`), so one request's bad value takes nothing from an
output that does not rest on it. A wrong finite result in an item that did *not* fault, a miss, costs
the same: the tokens computed from it, and no others. A copy that changed a finite number, a call that left
its bytes and a false integer fact each cost the whole run
([What is claimed](05i-wrong-numbers.md), "What a wrong number costs"). Nothing marks an answer that is not covered.

**What is checked about finite inputs.** The verified startup calls `check_weights`, which refuses
a checkpoint with an infinity or a NaN in a weight, and `check_weight_limits`, which refuses
one with a norm weight above `2^16` in magnitude
(`2^15` for one that is stored as its distance from 1, as those of Gemma 3's text are; none for a layer norm). No check of a
running server looks at later values.

**Kernels that no served target launches.** `main` also holds H100 kernels that no plan of a
served target launches. Some of them store finite numbers for values that are
not finite. One example: the FP8 activation quantizers (`act8_mn_bf16_e4m3_g128` and its
kind) clamp a NaN to -448.
