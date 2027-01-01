**What is not claimed.**

- **Anything of a server on a TPU, for now.** The targets [`tpu`](05k-target-tpu.md) and [`tpu-v6e`](05k-target-tpu-v6e.md), Llama 3.1 8B on eight v5e and on eight v6e chips, are on the served list, and no TPU has run the server that this tree builds. What the pages beside this one say of them is what is proved from what is believed.
- The reverse of the reference link: that every value of the model's graph is
  also a value of the optimized graph. Nor that served numbers equal the
  reference's: tokens equal to the reference's, determinism, bit exactness and
  error bounds are never claimed.
- That any kernel, size or plan that is served was run on a card before it was served. No start, no build and no check of CI asks for it ([how a kernel can be tested](50c-how-k-is-tested.md)).
- That a kernel's declaration is right, or was compared with its code: it is trusted (assumption `kernel-declarations`), at every size that it allows.
- Kernel numeric accuracy: it is not proved, and no premise states it. We expect it for ordinary numbers alone ([wrong numbers](05i-wrong-numbers.md)). Precomputed constant tables are trusted and tested. How close the numbers of all of Llama 3.1 8B come to float32
  was measured on 26 December 2026 on one MI210 and on two, with up to 32 texts at once, beside vLLM 0.34.0 on as many cards, by a rule that was written before: passed on both.
  Over 50,000 positions of one text, in three orders, our scores lie 1.022 times as far from the same weights in float32 as those of vLLM's nearer mode on one card, with two errors 1.030, and 1.025 times on two, with two errors 1.033,
  where 1.05 is allowed. That is a test, not a bound. Before our scores were read, vLLM's two modes were judged, and two models that only round to 16 bits, as if they were servers: all passed, the models at 1.024 and 1.034 on one card and 1.020 and 1.030 on two.
  - *What ran on our side* is not the served program: it is commit f60abc5d of `main` with a patch that prints scores (commit 375b8f02, job 631549), with that commit's own compared step plans.
  - *Two faults were planted*, and both were caught on one card and on two: a page of a request exchanged for another (3.73 times vLLM's distance; 2.05 on two cards, where GPU 0's half of the page was exchanged), and the V values of one of 8 key/value heads in one layer made 5 % too large
    (1.073 and 1.084 times). The second is over the limit by little, so a smaller fault in one head may pass; at 2 % a CPU model says that it would. No fault was planted on the second GPU.
  - *By the size of the step*, those of 32 batch tokens had enough positions to be judged by themselves (120,791 over the three orders on one card, 128,195 on two), and on one card those of 256 batch tokens (5,576). They passed. The other sizes are judged only as a part of the whole,
    and some were not scored at all. Counted over the three orders of the same texts' run of commit 42f9d447 on 26 December 2026: every size of a step of running requests alone, for up to 1, 2, 4, 8, 12, 16, 24 and 32 of them, gave 60 scored positions or more on one card and on two, and at each our scores lie about as near as vLLM's
    at the same positions; for 2 and 4 requests that is some 400 each, too few to judge a size by. No position at all came from the steps with prompt tokens
    of 1,024 and of 1,536 batch tokens for up to 32 requests and of 384, 512, 1,024 and 2,048 batch tokens for one on one card, nor on two from that of 64 batch tokens for up to 32 and the same four for one, and a few came from others.
  - *So each step size was asked by itself* on the same day, with the same build: 5,088 positions on one card and 5,088 on two, after prompts that end in each size, one, two and eight at once. **Every size is guarded; judged are only the few above and those that a few texts at once ran in, below.** Guarded: no position is off by more than 1 where vLLM's is not, and
    the size is not over 1.5 times vLLM's distance by more than three errors. That holds for all 39 groups on one card and all 44 on two. A size has 20 to some 480 positions there, so this finds a wrong kernel or table and does not say that the size is as near as vLLM. The farthest were 1.61 times, with an error of 0.39, for 1,024 batch tokens on one
    card with two prompts at once, and 1.08 with eight.
  - *With few texts at once* the same 50,000 positions were scored again on the same day: 1.021, 1.017, 1.023, 1.021 and 1.024 times vLLM's distance with 2, 3, 4, 8 and 16 at once on one card, and 1.035, 1.027, 1.027, 1.031 and 1.030 on two, each with an error of 0.005. So the steps for 2, 4, 8 and 16 requests are judged too. No request stood out. The largest single difference was 1.33, at one token with 3 at once on two cards (vLLM there 0.53), in a stretch where vLLM is off by 0.4 to 0.7 too. That is over the line for a guarded place above. This run's rule, set before its scores were read, names such a place and does not refuse it where one of the judged runs was off there by more than 0.5 already.

  It does not show that no kernel has a fault, and Coral runs some of vLLM's own kernels.
  *For one user at a time on an MI210* the rule's points on lean, distance, blocks and best token hold. How near ours is beside vLLM is told and not judged, since vLLM's own two modes
  fail that point against each other: ours 1.031 times vLLM's nearer mode, with two errors 1.043; vLLM's other mode 1.040 and 1.054. (26 December 2026, job 631549 for ours and 631590 for vLLM's, one pass, the same commits as with up to 32 texts.) A page exchanged for another was
  planted and the points that are judged caught it (3.67 times). The value head made 5 % too large was not caught by them, which was said before the run: it lies 1.0445 times as far as our own run without a fault, with two errors taken off 1.0333. So with one text at a time this rule does not fail a kernel that is wrong by so much. Against our own exact calculation, on
  100,000 positions of other texts, by a rule that was written before: 0.9969 times as far, with two errors 1.0061, where 1.02 is allowed: passed. Two faults had been planted before, over half of the texts each, and both were seen: a page exchanged for another (3.66 times) and one value head of layer 12 made 5 % too large (1.038 times, 1.025 with two errors taken off, where more than 1.02 is caught). The second only just: a smaller fault may pass. Ours was a diagnostic build of commit 044fe4c6, not the served program, and vLLM did not run on these texts here. The calculation's steps for prompts over 256 tokens and for single tokens after a prompt were read from the kernels' sources, not held against a card. It was said before
  that a server which is 0.75 % farther than its calculation misses this limit by chance once in four or five. Not measured, for one text at a time or for up to 32: another text beside vLLM, a page pool that is nearly
  full, sampled tokens, answers with the prefix cache on, and the authors' own implementation; nor one text at a time on two MI210s. Hardly measured:
  a prompt of more than 256 tokens (more than 128 on two MI210s) that runs alone in its step from an empty cache,
  which the prefix kernel then computes. Its sizes are guarded and not judged (above). With up to 32 texts 2 of the 480 prompts ran so on one card, and 3 of the 480 on two.
  In all of these runs of Llama on MI210s vLLM is 0.34.0, in its official image for ROCm 10.0, with its Triton attention and as deployed; the 5 % is against the nearer of the two, Triton. No
  later version was run.
  Llama 3.1 8B on one card and on two, and Gemma 3 27B on two, in one table. vLLM is 0.34.0 in every row that has it. How far our scores lie from float32, on the average over the positions; the number with two errors is the one that is judged:

  | Card | Texts at once | Positions | Ours, nats | vLLM's, nats | Ours over vLLM's, with two errors (limit 1.05) | Ours over our own exact calculation, with two errors (limit 1.02) | Faults planted |
  |---|---|---|---|---|---|---|---|
  | H100 | 1 | 50,000 | 0.01561 | 0.01502, as deployed | 1.040, 1.055: **MISSED** | 1.0075, 1.0204: **MISSED** | none |
  | H100 | 1 | 100,000 others | 0.01718 | 0.01672, as deployed | 1.027, 1.036: told, not judged | 0.9948, 1.0029: passed | none |
  | H100 | up to 32 | 50,000 | 0.01535 | 0.01512, Triton | 1.016, 1.026: passed | not judged | 2, both seen |
  | MI210 | 1 | 50,000 | 0.01553 | 0.01507, Triton, vLLM 0.34.0 | 1.031, 1.043: told, not judged | calculated, but not compared: no rule was set for it | 2: the page seen, the head only beside our own run without a fault |
  | MI210 | 1 | 100,000 others | 0.01719 | not run | not run | 0.9969, 1.0061: passed | 2, both seen |
  | MI210 | up to 32 | 50,000 | 0.01545 | 0.01512, Triton, vLLM 0.34.0 | 1.022, 1.030: passed | not calculated | 2, both seen |
  | two MI210s | up to 32 | 50,000 | 0.01556 | 0.01517, Triton, vLLM 0.34.0 | 1.025, 1.033: passed | not calculated | 2, both seen |
  | two MI210s, Gemma 3 27B (two stores and twelve plans, not served) | up to 32 | 50,000 | 0.01770 | 0.01769, Triton, vLLM 0.34.0 | 1.001, 1.010: passed | not calculated | none in this run |
  | two MI210s, Gemma 3 27B (one store, not served) | up to 32 | 50,000 | 0.01781 | 0.01769, Triton, vLLM 0.34.0 | 1.007, 1.017: passed | not calculated | 2, both seen |
  | two MI210s, Gemma 3 27B (one store, not served) | up to 16 | 50,000 | 0.01765 | 0.01778, Triton, vLLM 0.34.0 | 0.993, 1.004: passed | not calculated | 2, both seen |
  | two MI210s, Gemma 3 27B (one store, not served) | up to 8 | 50,000 | 0.01768 | 0.01773, Triton, vLLM 0.34.0 | 0.997, 1.008: passed | not calculated | 2, both seen |

  On the H100 one mode of vLLM alone was run with one user, so whether its two modes agree there is not known.

  **Longer texts are served, and their scores were compared once, for Llama on one MI210.** No other run scored a given text of more than 1,668 tokens, prompt and answer together, for any served target; of Qwen3.6 only tokens that servers chose were held against exact scores after longer prompts. In the runs of this table with 50,000 positions
  16,210 of them lie after more than 1,024 tokens. Every served target on a GPU takes one request of 131,068 tokens or more, and in the requests of the judged speed tests 280 of the 303 prompts are longer than any scored text, up to 8,180 tokens, and 93 of 100 of the answers' tokens stand after more than 1,668. On 26 December 2026
  the last 257 tokens of each of 128 texts of 2,827 to 7,659 tokens were scored on one MI210, 8 at once, in three orders, by a test build of commit 42f9d447 under the server's loop as it was before `BatchScheduler`, with no beginning found again: 1.02 times as far from float32 as vLLM 0.34.0's nearer mode, with two errors 1.03.
  They pass the rule of the short texts, which allows 1.05. A wrong page of keys far back (2.06 times) and one value head 5 % too large (1.07) were both refused. Longer texts than these were not scored, and for two MI210s, Gemma and the H100's targets it is not known how far a score lies from float32 at that length. After made-up logbooks of up to 120,000 tokens single tokens were compared
  with the reference's in 32 bits. Gemma's on two MI210s were all equal (commit d6b838e7, the form with one store that is served no more, below). **Llama's on one MI210 did not meet the rule, by two tokens:** on 26 December 2026 the served builds of commits 42f9d447 and 9e888819 gave the same tokens, and
  765 of the 768 after 16,000, 32,000 and 120,000 tokens were the reference's; one was a tie, and at two the reference's token led by 0.17 and 0.27, where a tie is at most 0.16. vLLM 0.34.0 with the same attention kernels gave the same two tokens at the same two places, and with the attention that it chooses by itself another one of its own, where the reference led by 0.38. Four models that only round, each kernel's output and the turning tables to 16 bits, were asked too: of the three that were calculated after 120,000 tokens one gave the same token as ours, and none of the four gave the one after 32,000, so for that one rounding is not shown to be the cause. After 21 short prompts 660 of 672 were the
  reference's, and 12 ties.

  *Most tests of whole models are older than a part of the server that runs now.* Commit c8e08051 of 26 December 2026 wrote anew the part that runs on
  the host and fills in each step's inputs. The loop that chooses the steps, the table that says whose the pages are, and the prefix cache are newer still (`BatchScheduler`,
  `server/worker`). The builds in the table above are without both, and so are those on the targets' own pages, but for the ones that were asked for whole answers of Qwen3.6 and for 772 single tokens of DeepSeek-V2-Lite. With the first and without the second is commit 42f9d447,
  which gave Llama's scores by the size of a step and with few texts at once, on one MI210 and on two, and those of long texts on one. With both are the others, and on these pages none of them was given a text to score:
  9e888819 chose tokens after the logbooks on one MI210, ee18c6a1 and 0476c4c7 whole answers for Qwen3.6 on one H100, and cd83a487 the 772 single tokens for DeepSeek-V2-Lite on one H100 ([its page](05k-target-h100-deepseek-v2.md)). Where the step plans are the same, that does not show that the same numbers are filled in. That the right ones are is
  proved of the server's code.

  On a card it was asked of Llama 3.1 8B on one MI210 alone, beside main as it was before (commit 7c67aac3), on 26 December 2026. One request at a
  time, after 48, 512 and 2,048 tokens, 1,800 of 1,800 answers had the same tokens; they are 8 tokens long. With eight requests at once and 60 to 320
  tokens an answer, 1,206 of 1,207 answers to the same prompt had; at the other one two starts of main differ from each other as well. With up to 8 and
  up to 32 requests started at once a server does not repeat its own tokens: of 291 answers two starts of main differed in 22 to 33, two of the new one
  in 28 to 42, and one of each in 22 to 45, in the mean 28, 36 and 31. They are five starts of main and four of the new one, not all under the same
  settings. So these runs show no fault of the new part, and no equality. All of this ran under the loop that was there before `BatchScheduler`. No other model was compared so, no H100
  and not two MI210s, but for the 772 tokens of DeepSeek-V2-Lite, one request at a time: all as a build without both had given them; the scores of commit 42f9d447 above were taken with the new part.

  *On one H100 one user at a time did not meet the rule; up to 32 texts at once did.* Both were measured on 25 December 2026
  over the same 50,000 positions, on an unverified test build with the kernels of the target `h100` (commit c26e66cc
  with a patch that prints scores), against vLLM 0.34.0 on one H100, by a rule that was written before any of the numbers was
  read. It allows our scores to lie 1.05 times as far from float32 as vLLM's. All of Llama's tests on this card ran on plans whose attention takes a request's keys in one run.
  The plans for one request's token and for a token of each of 8 and of 32 cut the keys of a longer request into parts, as vLLM's own attention does, and join them. That changes which
  roundings a token meets. The plans that serve now were tested the next day, with up to 32 texts at once and with one at a time, and passed (below).
  - *One text after the other*, in the step of one batch token, once, beside vLLM as it is deployed: MISSED. The distance is 0.01561 nats against
    vLLM's 0.01502, 1.040 times as far, and with two errors of that number 1.055, over the 1.05. So our scores are farther from float32
    there than vLLM's, by about 4 %. (On an MI210 vLLM's two modes, held against each other by the same point of the rule with one user, gave 1.040 and with two errors 1.054, so with one pass this point does not hold between two
    modes of one server either. On the H100 one mode alone was run. The miss stands as it was read.) All other points of the rule were met; the lean was 0.0005 nats, where it allows
    0.005. No fault was planted in this run.
  - *Our own exact calculation of the same launches*, rounded where our kernels round, was made over all of these positions, and what would
    count was said before. Its distance from float32 is 0.01550 nats, by its rounding alone 1.032 times vLLM's. The card lies 1.0075 times as
    far as that calculation, with an error of 0.0064, and with two errors 1.0204, where 1.02 was allowed: MISSED too. That size of test
    could not decide it: neither an excess of the card over right rounding nor their equality was shown.
  - *So one larger test was made*, on 100,000 positions of other texts (three other books of the Rust documentation), one user at a time, once. Its texts, its programs, its limit and its size were
    fixed and written down before a number was read, and the first 50,000 positions are not counted in it. No fault was
    planted in it. By a reckoning made before, a card that adds nothing passes such a test 98 times in 100 or more, one that adds
    2 % 3 times in 100 at most, and one that adds 0.75 % about 3 times in 4. The card lies 0.9948 times as far from
    float32 as our own exact calculation, with an error of 0.0040, and with two errors 1.0029, where 1.02 is allowed: passed. By this
    test, at two standard errors, the card adds less than 2 % for one user to the distance that our kernels' own rounding has. The two misses above stand: for one user our
    scores are farther from float32 than vLLM's, by about 4 % in the first test. On these new texts vLLM lay at 0.01672 nats and ours 1.027 times as
    far, with an error of 0.0045. It was said before that this comparison would be told and not judged, so it is no pass. Our own exact calculation, in which
    none of our kernels runs, lies 1.033 times as far as vLLM there. So rounding where our kernels round is enough for such a difference.
  - *Ten one-token steps of the first test were read whole*, on another card of the same machine: five of the seven tokens whose score
    moved most against our 512-token step, and five quiet ones of the same texts, with 578 to 1,410 tokens before them, from three texts. Every score came out as in the test.
    All 3,570 launches of these steps were held on the card's own inputs, and none was outside its contract. Of the ones that round, each of
    3,860 results was within what its operator allowed at that commit, by at most 0.33 of it. The others were compared by their bytes: the token's row of the
    embedding, the rotation's table row, the keys and values in the request's pages, the counts that the attention's preparing launch
    leaves, and the token that is picked. A bound for each launch does not say how the errors add up over 32 layers; the tests above ask that.
  - *Up to 32 texts at once*, nearly all of it in the step for 2 to 512 batch tokens: passed. The distance is 0.01535 nats, 1.016 times that of vLLM's
    nearer mode, Triton, and the lean 0.0003. Two faults were planted there, a page of a request exchanged for another and
    the V values of one of 8 key/value heads made wrong by 5 %. The check saw both: the first plainly (3.7 times vLLM's
    distance), the second only just (1.067), so a smaller error in one head would probably pass. It is one measurement: the text was
    run in three orders, and all but about 50 positions got the same score each time.

  In all of these tests the server had two step plans, one batch token and 512 batch tokens. It has two more since, one batch token each of up to 8 and of up to 32 requests, which make
  the tokens of 2 to 8 and of 9 to 32 requests when no prompt goes in, and its plan for one batch token takes a request's keys in parts.
  *Those four plans passed with up to 32 texts at once*, on 26 December 2026, by the rule written on 25 December before any score of an H100: a test build of commit 68fa0472 with a patch that takes the next token from a fixed text and prints its score, over 50,000 positions in three orders.
  The distance is 0.01548 nats, 1.024 times that of vLLM 0.34.0's nearer mode (0.01512, scored the day before on another card of the same kind and driver): passed by the rule, which adds two errors and allows 1.05. Both planted faults were caught, a page exchanged for another plainly (3.71 times) and the V values of one of 8 heads made wrong by 5 % only just (1.066). It ran under the server's loop as it was before `BatchScheduler`. Of the 150,000 scores 126,549 came from the step for up to 32 requests, 21,460 from that of 512 batch tokens, 1,920 from
  that for up to 8 requests and 71 from that for one: the last two are too few to be judged by themselves.
  *And with one text at a time*, on the same day, on a test build whose plan for one batch token is the one that serves: over the 100,000 positions of the larger test above, 99,680 of them from that plan, the distance is 0.01719 nats, 1.028 times vLLM's (0.01672, scored the day before on another card of the same kind), and with two errors 1.037,
  where 1.05 is allowed: passed. No score was off by more than 1. No fault was planted in this pass. The miss of the first test stands as it was read: it is that of an earlier plan for one batch token, with a request's keys in one run, on 50,000 other positions.

  Not measured in this way on the H100: a text of more than 1,665 tokens, sampled tokens, answers with the prefix cache on. These are
  tests, not bounds.
  *The tokens of the served build on one H100* were compared with the reference's, computed in 32 bits, by a rule that was written before:
  NOT GREEN, by one token of 672 in the start without the prefix cache; the start with it was green. `coral serve h100`, as `main` builds it at
  commit a99ac628, was asked on 25 December 2026 for single tokens, one request at a time and greedy, each after the reference's own tokens. A
  token that stands at most 0.25 below the reference's best, by the reference's scores, is a tie. The rule allows 34 ties in a start, and nothing further off.
  - *With the prefix cache:* 928 tokens, 672 after 21 short prompts and 256 after one made-up logbook of 16,000 tokens. 915 were the reference's and 13 ties, the
    widest 0.095 below.
  - *Without it:* the 672 short ones again. 655 were the reference's and 16 ties, the widest 0.095 below. One token stood 0.488 below. It is the token after 33 tokens
    that section 05i follows. That the launches that led to it were inside their contracts was shown on an earlier build and not on a99ac628: this run recorded none. It was written down before the run as expected, and the rule was not changed for it.

  The free answers to the 21 short prompts were the same tokens in both starts. This is a small test, not a bound, and it shows no kernel right. Not judged: the tokens of
  several requests at once, and sampled tokens.
  That server had two step plans. One with the plan for 32 requests too, and none for 8, of a commit that was not on `main`, was asked on the same day for the 672 short tokens with 32 requests at
  once: 658 and 659 were the reference's in two starts, and the others at most 0.10 below its best.
  *Gemma 3 27B on two MI210s met the rule, with up to 32, 16 and 8 texts at once.* With 32 our scores lie 0.01781 nats from
  the same weights calculated in float32, on average over 50,000 positions, and vLLM's 0.01769: 1.007 times as far, and with two errors 1.017, where 1.05 is allowed. The rule is the one of
  Llama's tests above, with this model's own numbers for two of its limits, fixed before any number of ours was read. Both sides had as many texts at a time as the table says, in three orders (25 and 26 December 2026),
  out of one English technical book, with 41 to 1,131 tokens in front. A kernel that did the work of the present two norm kernels before them rounded once more to 16 bits in each layer, and with it the same test was missed, at 1.064.
  - *What ran on our side* was a test build that prints scores, not the served program, **and a form that is served no more**: one store of pages for all layers, a graph in which every layer reads all steps, and ten step plans. The form after it,
    with a store for the window, the graph `Gemma3Window` and twelve plans, has tests of its own, below; today's, with twenty-two plans, on [the target's page](05k-target-mi210-gemma3.md). For 32 and 16 it was commit 8c9091ab (job 631300), with the ten plans of that form for up to 32 requests and its kernels; for 8 it was commit 1fb06561 (job 631125), with the same two norm kernels and plans for up to 8 requests.
  - *The other points hold* in all three: the lean is at most 0.0003 nats, where 0.005 is allowed; the distance taken by itself, the largest one of a block of text and how often another
    token is the best are within their limits.
  - *By the size of the step*, three sizes had the 5,000 positions an order that a judgement of their own asks, each in the run with as many texts: the steps of 32 batch tokens (43,118 positions an order, 0.01790 nats), of
    16 batch tokens (46,126, 0.01765) and of 8 batch tokens (47,620, 0.01772). They are within the limits for the lean and for the distance by itself, which are the ones that a size alone is held to. The steps of 1, 2 and 4 batch tokens and every step with tokens of a prompt in it had too few in each of the runs, and are judged only as a part of the whole. None was without: with 32 texts, over the three orders, the steps of 1, 2 and 4 batch tokens gave 61, 442 and 405 positions, and those of 64 and 2,048 batch tokens 605 and 536.
  - *Two faults were planted* in each run, and all were caught: a page of a request exchanged for another on one of the GPUs (2.52, 2.48 and 2.49 times vLLM's distance with 32, 16 and 8 texts), and the V values of one of
    16 key/value heads in one of the 62 layers made 80 % too large (1.136, 1.133 and 1.140 times). One head of one layer off by less than about 60 per cent is not seen by this test, and no start asks for another that would see it.
  - *Two models that only round to 16 bits* were judged as servers, before our scores were read: both pass, at 0.993 and 1.007 of vLLM's distance with 32 texts, 0.988 and 1.001 with 16, 0.990 and 1.004 with 8.
    So our distance is about what rounding alone gives. With the one rounding more in each layer both miss, in all three.
  - *vLLM* is 0.34.0 with 32, 16 and 8 texts, in its official image for ROCm 10.0. With 8 our scores had been judged before against the development build 0.33.0rc1.dev806 (commit a2bcb5657), ROCm nightly image of 5 November 2026; 0.34.0 was run once after that (job 631549) and gave the very scores of that build, at every position and in each order. It ran with its Triton attention and with its own kernel for this model's activation, which it does not take by itself on these GPUs.
    With 8 texts the development build, as it comes, lay at 0.01785, which was told and not judged, and its other attention gave the very scores of the first. The release was run in the one way alone.
  - *An earlier form with a store for the window met the rule too*, on 27 December 2026. It had twelve plans, and is served no more; [the target's page](05k-target-mi210-gemma3.md) has the tests of today's twenty-two. It gave 1.001 times vLLM's distance over the 50,000 positions, with two errors 1.010, and 0.996 over the 40 texts that are longer than the window, with two errors 1.011. It ran with the prefix cache on and up to 32 texts at once, in three orders in one start, with 31,638 and 3,264 pages, where 38,984 and 3,776 are served now.
    What ran was commit 33d9b08f with lines that print scores (ab353d6b, job 633075), not the served program. Its twelve step plans had the digests of those served then; none of them is served now.
    No fault was planted in it. Four were planted, and seen, in the same test of an earlier build with a store for the window and thirteen plans, twelve of them with the same batch tokens and launches.
    Few positions came from some steps: 62 of the 150,000 from the step for one request and 313 from the prompt step of 2,048 batch tokens. Those are too few to be judged by themselves.
    The scores in 32 bits that both sides are held against were calculated twice, with products of other shapes, and agree within 0.0005 nats at all 50,000 positions.
    *Once more at 2e6873ab*, since the engine had changed, its store of pages among it: 1.004 times vLLM's distance, with two errors 1.014, and 1.005 over the 40 long texts, with two errors 1.019. That is the server code of the request that brought this form to `main` (#24457), again as a build that prints scores (31af57ad) and not the served program.
    `main` has changed the plans and the engine since 2e6873ab.
    Not said by either: texts of more than 1,665 tokens and a pool that is full, which the next test asks (at most 2,009 of the 31,638 pages were held at a time), and the program that `main` builds.
  - *That form's long texts, over a full store, met the rule too*, on the same day with the same build: 32 texts of 33,280 tokens that come back, 16,384 positions in each turn. After 28,000 cached tokens our scores lie 1.002 times as far as
    vLLM's from the scores in 32 bits, with two errors 1.025; after 32,752 cached ones 0.993, with two errors 1.007; read whole without the cache 1.007, with two errors 1.034 (this one with 18,076 and 5,872 pages). Meanwhile 101,097 pages of the store for the whole text were given back, and 71,453 behind the window.
    32 of 32 texts found their kept beginning in the second turn and 29 in the third; the other three were read whole. Planted: 64 wrong pages (1.91) and 16 wrong pages inside the window (5.5 and 5.8) were caught, 64 wrong pages far back (1.21) lay over the limit but not by two errors.
    The scores in 32 bits of these texts were calculated twice, with products of other shapes, and agree within 0.0002 nats at all 16,384 positions.
    This too ran the engine of commit 33d9b08f, and was made again at 2e6873ab: 0.999 after 28,000 cached tokens, with two errors 1.024, and 1.003 after 32,752, with two errors 1.031. There 16 wrong pages inside the window were planted once more, and caught (5.5 and 5.7). Not made again there: the reading without the cache, and the other planted pages. `main` has changed the engine since 2e6873ab, for auxiliary input of requests among other things, and no card has scored this target with that code yet.
    Not said by it: a single wrong page, tokens that the server chose itself, which the next test asks, and longer texts.
  - *The tokens that the form with twelve plans chose itself in conversations* gave no sign of being worse than vLLM's, by a rule of its own that was written before: 48 conversations of three turns, 12 at once, over a store that was filled first, at 2e6873ab. How far a chosen token stands below the best token
    of the scores in 32 bits, on average: 0.00142 in first turns and 0.00087 in later ones, vLLM's 0.00194 and 0.00081; the later turns differ by 0.00006, with an error of 0.00012. None of our 21,259 tokens stood over 1 below. Planted, every 100th token an old one: caught.
    vLLM's tokens, and ours without the cache, are those of the first run, at 33d9b08f. In that run the later turns found again about 99 % of what they could. With the cache on, our later turns at 2e6873ab stand 0.00015 further below than those without it, with an error of 0.00012: between a sign and none, by the rule.
    Not said by it: requests of more than 9,000 tokens, more than 12 at once, and a fault of once in 100,000 tokens.

  Not measured for this model: another book, one text alone, a text of more than 33,280 tokens, and sampled tokens. These are tests, not bounds.
  Its tokens were compared by themselves: the
  server of commit d6b838e7, the form with one store of pages that is served no more, as `main` built it with the kernel before the two norm kernels and with plans for up to 8 requests, was asked on two MI210s (job
  630354) for single tokens, one request at a time and greedy, each after the reference's own tokens, the reference
  computing in 32 bits. Of 672 tokens after 21 short prompts 669 were the reference's, and 668 in a second start
  without the prefix cache. At each other place the reference gives the token that came a score at most 0.16 below its
  best. One token of the 672 was the reference's with a cached beginning and another one without it, which can happen
  ("What is delivered to a client"). After three made-up logbooks of 8,000, 24,000 and 120,000 tokens, whose
  answer repeats codes noted in them (`long_prompts.py`), 256 of 256 were equal, each: far places are read, and it says
  little of ordinary text.
  The test build of commit 8c9091ab, with the two norm kernels and the plans for up to 32 requests, was asked in one start for the 672 short ones and the 256 after 8,000 tokens: 671 of the 672 were the reference's, the other one stood 0.146 below its best, and 256 of 256 were equal. That is a small test, not a bound, and it shows no kernel right. Not judged: the tokens of several requests at once, and sampled tokens.

  The reference graph takes the rotary tables as pinned, already rounded values, so exactness is relative
  to those entries.
- That an answer shows a fault behind it. A client is told of a number that is not finite only if it reaches the scores of a word: that request ends with an error. If it becomes an
  ordinary number before, nothing marks the words computed from it, and the claim says nothing of them.
- How close a number is to the exact one. The library's relation of an operation that rounds accepts every
  result of the right length, so by it alone a wrong sum is acceptable too. The claim is said for every
  measure that fits ("The claim holds for every measure" in [What is proved](05c-what-is-proved.md)), but
  which tokens are clean by a tighter one nothing says. What fixes an operation is its meaning digest, the hash of the text of
  its exact result, its class, the choices that it accepts and every spec function that they call. The digest holds nothing of the
  measure of the tests, so a changed rule of the tests changes no operation. Whether a rule is a sensible one is for the reader of the
  tests to judge.
- That DeepSeek-V4's tokens are those of its authors' formulas. In five places its reference graph rounds as vLLM 0.34.0's kernels do on an H100
  ([row REF](50-trust.md) says which), so the claim is about that graph. With all 43 layers, on one text, the best token was
  another one than the authors' formulas give at 6.51 % of 3,071 places; their own program in its 16 bits differs from them at 6.19 %.
- The reference model itself (its architecture and the names of its weights,
  row REF) and the outer network part (wire bytes to request tensors, delivered
  chunks to the socket) are audited and tested, not proved.
- On an H100 whose driver lets the GPU reach pageable host memory, that a launch stays in its buffers
  is a premise on the kernel (its contract), and no fault of the machine would show a stray one; the
  start prints which it is. An MI210 is refused at the startup unless its name says `xnack-`, that
  is, that it does not reach such memory; that the name is true is the driver's word.
- That a copy to the card reads what the host stored before the call, as it does with each step's input tokens, is a
  premise on the hardware and its driver for which we found no promise of a vendor ([section 50](50-trust.md), clause U; assumption
  `std/drivers/ffi`, mapped-coherence). That it reads what an earlier copy left in the host's memory is a premise
  too. The second was checked on hardware on one MI210 and on one H100, one driver
  each (`event_probe --stored-again`). A server offloads idle conversations to host memory where its start asks for it
  (`--host-cache-pages`) or its target has a number of its own. The served Llama program did so on one MI210: three conversations, one after the other, 598 pages offloaded and 301 restored.
  All six answers, 768 tokens, were those of a server that offloaded nothing; two of the three restored conversations had
  their last 16 cached tokens calculated again. No served program did so on an H100 yet.
- That a step ends. The claim speaks of what was computed and handed out, and not of when. A captured graph may let two kernels of a
  step run at one time on one GPU, and a kernel that waits until all of its blocks run could then wait for ever, if the other one holds
  the room that they need. Nothing here says that it does not. For a call that does not
  come back there is a limit of time that ends the process (`step_limit_secs`), and the claim says nothing of that limit either.
- After a session began an abort: any byte of GPU memory and of the pinned slots that we map. Tokens
  that were collected before are covered, also when they are delivered later.
- What our session keeps and `release_claim` does not give out. The session's proof has each fact
  below, but whoever holds the claim alone does not have it. The claim does not say, with or without
  its conditions on the devices, the host and the kernels:
  - that the word written down is the word that the host read returned;
  - that the record which loads the weights was the first one. It says that every step reads what
    the load's step made (`steps_read_loaded_weights`);
  - that a unit's inputs are of the steps that the graph names, where no body node of the unit reads
    them: the inputs of a copy, an input that a unit copies beside its work, and the start of a sum
    that goes on from the item before (`Carry`), where it does go on. Of what a body node reads the
    claim says it, under those conditions (`inputs_named`);
  - that a pick, a word of memory that chooses an item, is the right one (`computed_items_listed` says which
    items it can name).

  One more is said in part. If the host fed a step of a client output token's chain, the claim says that the
  step went on from the very token that the client got (`chain_ok`). It says the same of a step that took its token on the
  GPU, once the host has read that token: the claim reads the run as if the host had fed it (`seen_read`), and says apart
  that the step before it gave it, of the same request (`fed_by_own_steps`). That the GPU computed on that very token is said
  under the claim's conditions alone. Of a step whose token nobody has read the claim says that the token came from the
  step before it in the chain. It does not say in those words that this is the token that the client got. Under the claim's conditions `one_client`
  says it of the clean outputs: in the explanation of one, the outputs before it are those of this
  client's own answer, whichever way a step was fed.

  **What the claim asks less of a server that feeds tokens on the GPU.** A server without a feed edge has the sentence of the
  claim that it had before, as a theorem (`theorem_unfed_claim_is_as_it_was`). Of the words below that sentence some have a
  case more, for an operand that goes on with a step's own values (`Extended`), which no contract of a GPU has; and the chain
  of items in one call (`in_item_chain`) is written in another way, with the same meaning for a contract without that case, which is
  proved (`lemma_chain_of_item`, `core/theorems/src/serving/item_isolation/no_extended.rs`).
  Of a server with such an edge these are weaker than if the run were read as it was:
  - `inputs_whole`: a prompt may stand on steps that took their token on the GPU, once the host has read it. This is the
    purpose: a page of an answer can serve a second client.
  - `reads_own` and `output_chain_reads_own_only`: they no longer see the read of a token that was fed and read. Whose it was,
    `fed_by_own_steps` says; that nothing else goes over that edge, `one_word_place` says.
  - `goes_on`, in `chain_ok`: it asks that the token is the one that was given, and leaves the step that gave it to
    `fed_by_own_steps`.
  - `token_came_from_host` and `put_out_unread`: the later run of a request that was set aside may take a token that the
    client has from its own output on the GPU, if the host read that output and it is the same token. No server of ours does.
  - `fits` and `uses_served_relation`: where a step's token goes in, a relation has to accept from the step's leaf what it accepts from
    the GPU, and the served relation stands there in each relation's place. So the claim speaks of fewer relations.
  - That the leaf of such a step holds the token is a reading of the run and no record of ours.

  One thing is stronger: a miss behind a fed token no longer takes the next output out of the claim once that token was read
  (`clean_outputs`), where the program that missed stored nothing that a later step reads. Where one program does a whole
  step, a miss anywhere in it takes every later output of the request, and every output of another request that goes on from a
  kept page with that row in it ([why](05i-wrong-numbers.md)). In what order the server gave a page out and read its tokens is not said: only that they were read by
  the last record collected.

  That no output goes out after devices decided differently (`emitted_decisions_match`) compares the copies that two devices
  have of one decision. The eight chips of a TPU target are one device to the plan, so of such a server it says nothing.

  A request can have steps that are neither of its prompt nor of those that its client's tokens come
  from, such as one after a stop token. Which token such a step was fed the claim does not say, on any
  condition. It says that by the graph the step reads its own request's values. It reads another's only
  in the steps that the two may share: those of a common beginning, and those that hold an auxiliary
  input of the same value (`reads_own`). And it says that no token that the client was told rests on the
  step (`output_chain_reads_own_only`).

  The conditions are asked of the whole run, and what follows from them is said of the records up to
  the last one collected (`run_serves`). So if a device, the host or a kernel breaks a condition in a
  record that is still in flight, what rests on that condition is not said of the earlier records
  either.

**Library calls inside a captured graph are not compared.** When a graph is
captured, each kernel launch in it is compared with what the driver captured. A
library call (a collective or a matrix product) is compared only by its place
in the order: if the library captured something else, every replay would run
that, and no check would see it (assumption `record-capture`). That this does not
happen is trusted; the only evidence is tests. On MI210s, two runs by hand gave
the same bytes in every replay as the calls made one by one: job 626248 with a
hipBLASLt product (assumption `graph-edges`) and job 626690 with each collective on
two GPUs (assumption `std/drivers/hip`). Their programs are on main, their results
stand only in those rows. An older run with a collective is recorded
(`witness.graph-faithful-replay-collective-hip`), but its program is no longer
on main.

The served path replays: a session captures its plans' graphs when it opens, and its records run
them. So this is trusted of every served run, and of a plan of any length: the server serves a plan that no card compared.
What stands behind it are comparisons for each card and number of GPUs, of the longest plan at the least, and anew when the code that captures
and launches changed. On 28 December 2026 all 31 step plans that `mi210` had
on one GPU and all 32 that it had on two were run whole on such GPUs, with the code of that day, each as the one graph a
session captures, and gave the same bytes as their launches made one at a time, in 533 rounds each at the
least. The rounds took turns between two sets of requests, whose lengths
differed in every plan. So a replay reads the table of lengths again after it changed, and also the
table of first-token indices, but for the plan of one row, where that table is always the same. A prompt of one
request whose batch tokens all stand in the step cannot show a replay that kept both old tables at once. So the plans for
such prompts were run with cached positions of the request before the step too: no round differed, and such a
replay, made on purpose, was seen each time. This bounds how
often a replay may differ and proves nothing (assumption `graph-faithful-replay` says what was compared and what was not).
The step plans that every other target had when it was served on 27 December 2026 were compared the same way on its card. In how many rounds, and on which
day a target's captured graphs were last compared, is on its page. A plan that came later, one that changed since, or one that has another number of pages, was not. No comparison is known to have found a real fault;
the planted ones were found. Code that makes or launches them and changed after
that was read, by the Core lead or a reader named
in the file, who judged that no launch changes; it was not compared on a GPU.
Or nobody has read it, and a GPU owes the comparison: then this is trusted of the code of today with neither. A release does
not wait for a GPU to compare again: the tools that package one print, for each GPU, how many such files there are and since which commit. A file for each such change stands in `release/replays/<card>/judged` and says which of the two it is,
and for what is owed since which commit.

**Copies to the host's memory beside a draft model.** A draft model keeps cached positions of its own in the pages, and no plan says
what they hold. So its target chooses. Either these cached positions are copied to the host's memory with their page: then the copies
and the steps share one queue on the GPU, and a step waits for each copy that was sent before it. Or they are not copied, as
in `h100-qwen36-fp8-mtp`: then the copies may run at the same time as the steps, and the drafter reads no cached position
of a restored page, so it begins anew behind them and fewer of its draft tokens may stand ([wrong numbers](05i-wrong-numbers.md)). What the server answers is claimed in both cases.

**One process per GPU.** The claim is about a run in which the server is the
only process that uses its GPUs. A check covers part of this: an open claims
the GPU by its PCI address, and a second Coral session on it is refused, in the
same process or in another one, until the first has closed or its process has
ended (if closing it failed, until its process has ended). The check sees only
Coral processes in one network namespace. It does not see a Coral server in a
container with a network of its own, or any other program, whether it was there
first or starts later; two partitions of one GPU count as one GPU. When neither `CORAL_GPU_LEASE` nor `SLURM_JOB_ID` is set and
`CORAL_REQUIRE_GPU_LEASE` is not `1`, the backend opens the GPU directly;
inside a Slurm job (`SLURM_JOB_ID` set), `CORAL_GPU_LEASE` must equal
`SLURM_JOB_ID`, and a managed cluster can set `CORAL_REQUIRE_GPU_LEASE=1` to
refuse starts without a matching lease (`lease_refusal`, which reads only the
process environment and is not a security boundary). Coral does not prove or
enforce that nobody else uses the GPU; keeping every other program off the
GPUs is up to whoever runs the server. The GPU driver is meant to keep the memory of two
processes apart; no test here shows that it does. Another process could also make
a kernel that keeps notes by the number of the processor that it runs on (assumption
`h100-processor-slots`) store a wrong number, or store outside its buffers. If another process did write
into this server's memory, a value could change that no operation of the run
stored. The premise `device_trace_wf_ok` would then be false, and the conclusions that
take it, physical safety and serving among them, would say nothing about that
run, for any request.
