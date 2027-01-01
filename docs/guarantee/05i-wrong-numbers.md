**What the kernel tests allow.** This section tells what a wrong number costs by the measure that the
kernel tests use. A *miss* is a finite result that this measure refuses, and an *allowance* is what it lets a
result be off by. It is one rule for every operator that rounds (`tools/coral-oracle/src/policy/mod.rs`), and
it stands in no operator, no contract and no proof. A result may lie from the exact one by a few units in the
last place, and by a small share of a size. An operator's row of the rule names which size:

- the largest exact number of the same result row: `matmul`, the norms but for one named below, the cosines and sines of a rotation, the rotations of
  paired numbers, the mean of a picture's rows and the experts' weights, products and sum (one unit and `2^-8` of it), and the state of a gated delta rule (one unit and `2^-6`);
- the same size for one norm, that of 2,048 numbers in DeepSeek-V2-Lite: as the other norms, but never more than two units;
- the sizes of the terms that are summed, before they cancel: attention (one unit and `1.25 * 2^-8` of their sum)
  and DeepSeek-V2's attention over a compressed cache (`mla-attend-latent`, one unit and `1.25 * 2^-6`; the plans of DeepSeek-V2-Lite have it);
- none: `add` and `rotate` (two units), `scale` and the picture part's `affine` (one), and the look-up of a token's row or an auxiliary-input row (one; an auxiliary-input row is copied bit for bit);
- the element that the result is multiplied by, for a gate so small that a kernel stores 0: the gated activations and the picture part's `gelu-tanh` (two units
  and `2^-121` of it, `2^-22` for Gemma 3's);
- how far the result moves when each input moves by `2^-8`: the short convolution, which also has `2^-121` beside the number 1,
  and what a gated delta rule reads from its state (one unit each), and the sigmoid gate of the shared expert (two).

Over a prompt a gated delta rule has one part more, for what its kernels round in a square of 64 tokens; "Equal rows widen the allowance of a gated delta rule", below, says it.

The quantizer of the FP8 models has a line of its own: each number that it reads may be off by `1/256` of itself, and its codes
and scales are then compared exactly. So where a number lies that near to the middle between two codes, either is taken, and the two are 1/15 to 1/8 of the number apart, or more for a number under a 28,000th of the largest of its 128. By the format's
table that is about one number in eleven, if their sizes are spread evenly over the powers of two.

A product of FP8 numbers on an H100 has a second right value. The GPU cuts small parts off while it adds such products, so a right kernel
stores the sum that is left, and not the exact one. What a card does there is believed (`h100-fp8-sums`). Where large terms cancel, the two can
lie further apart than the allowance. In the two such numbers found on a card they lay 1.13 and 1.15 times the allowance apart, and the stored
numbers 1.017 and 1.008 times it from the exact sum. So the tests work out that sum too, and take a number that lies within the operator's
allowance of the exact result or of this one. Where a row's numbers do not say which sum the card makes, the exact one alone counts: a right
result can be refused there, and no wrong one is taken for it. That takes a little more than before. At those two numbers what passes covers 3.1 times the
allowance, where around one sum it is twice the allowance, and a wrong number near the second sum passes. Of 15,302 wrong numbers calculated on
items that were made to be hard, 10 more passed than before, and no item with a mistake in it. How far the two can lie apart at all is bounded: for
each group of 32 products by 33 parts in 8,192 of the largest number that is added there (a factor below `2^-6` counts as
`2^-6`) and one part of the new sum, and a little more for what was cut before.

**The share of DeepSeek-V2's attention is measured, not derived.** It is 1.25 times `2^-6`. With `2^-6` seven items of the served kernel were refused in
a run on an H100 on 28 December 2026, among 31,422,464 numbers of five steps, the farthest at 1.056 times that allowance; in an earlier run two items were, at 1.040 and 1.002.
The two of the earlier run came out bit for bit when they were added up again as the GPU cuts its sums; the seven were not worked out again.
All of them have numbers made so large that the values nearly cancel, not those of a text. The share was made wider that evening, after these items had been seen, and 1.25 is that
measure with room. So a wrong number up to that far from the right one passes. What lies farther out, and a wrong row, place, pointer or length, is a fault as before.

The parts of an operator's row are added up. Where a kernel holds a rounded step that no output shows,
what that step may be off by goes along with it into the stored result, and is allowed there on top (`unit_text`, `tools/coral-oracle/src/policy/mod.rs`).

**A product in halves is judged half by half.** A plan may split a product over its inner numbers and add the two results. Every plan for two GPUs
does so with the products that end its attention or recurrent layers and its feed-forward layers or experts, and the plan of DeepSeek-V2-Lite on one H100 with
the one that ends its shared expert. The exact value is the same. But each half may be off by one unit and `2^-8` of its own row's largest number, and their
sum by two units more. Where the halves cancel, a half's largest number is larger than the result's, and so is its unit, so more is allowed than for the whole
product, by no factor that we can name. How often they cancel was not counted. A split over the results, as of a gate, allows no more than the whole.

**Cancellation can make a correct kernel miss.** Where the size is the largest number of the result row, it shrinks
with the result when large terms cancel, but the rounding error of the terms does not. So `matmul` can miss when the
whole result row is small. Attention can when the terms of a score cancel. `rms-norm` sums
only squares and `gated-silu` sums no inputs that cancel, so they are not
exposed. The rope angles are a stored table, which no kernel of a catalog
computes, but for DeepSeek-V2-Lite's, whose page says how ([its page](05k-target-h100-deepseek-v2.md)).

**The allowance of attention goes with its inputs.** vLLM's kernels on the MI210
round each softmax weight to bf16 before they multiply. So their error grows with the
values that are summed, and not with the result. By a share of the result row's largest number (`2^-8`), a right result
could be refused where the values cancel, and ordinary text does this: a
prompt of 2,048 tokens has at least one such row with a chance of 20 to 100 per cent, over
fifteen texts calculated for Llama 3.1 8B, and of 97 and 98 per cent in the two calculated for
Gemma 3 27B, nearly all of it from one of the 62 layers. (Each chance is
calculated on a CPU. It draws the rounding of the weights at random, holds the inputs fixed
and takes the places as independent. Several places share a row, so the true chance is
probably somewhat lower.) No fixed multiple of
that share ends it: at twice the share the chance is 12 per cent for one of Gemma's texts,
with no miss drawn for the other, and 2, 11 and 13 for three of Llama's.

So the rule takes the sizes of the terms. A result of attention may be off by one unit in the last place plus

    1.25 * 2^-8 * sum_j p_j |v_j|

where `v_j` are the values in memory and `p_j` their exact softmax weights
beside the values. The sum is made of the exact numbers: no number of
the kernel, the server or a test enters it.

- *Against one unit and `2^-8` of the row's largest number it is neither stronger nor weaker as a whole.* At the usual result
  it is 8 to 12 times tighter. It is wider at 0.15 to 0.29 per cent of the results, those
  that are small because their terms cancel, up to 7.4 times there. That was calculated for
  two layers of one text and one of another; how much wider it can be has no limit.
- *Why 1.25.* 1.0 of it is arithmetic at every length: it covers the rounding of each weight
  and of the stored result, for a kernel that rounds to the nearest, where the terms with a
  weight below `2^-126` are nothing beside the sum. The other 0.25 is for the
  kernel's 32-bit sums. Terms that cancel inside a score, the product of a query and a key,
  are not in the sum: their 32-bit error has to fit into the 0.25 as well. That it is enough
  is measured, not proved. With the rounding that the kernels make,
  the largest result calculated on real text took 0.89 of the allowance with 1.0 in the place of
  1.25, in prompts of 2,048 to 8,192 tokens, not all layers of the longest. For Gemma 3 it was
  0.88 in the order of sums of a prompt and 0.80 in that of an answer, in two texts of 2,048
  tokens; in the order of an answer the second text was calculated from layer 18 on. If every
  32-bit rounding fell the worst way, an estimate passes 1.25: for Llama in a prompt of 8,000 tokens, for Gemma
  3 in one layer of one of the two texts, where it comes to 1.26 times the allowance. Checked in
  64-bit numbers, the real 32-bit error of that layer was at most 0.018 of the allowance with 1.0.
  Those two texts, a paper in LaTeX and a page of our own documentation, are all that was calculated for Gemma 3:
  no longer prompt, no other text and no prompt that comes in pieces. What its attention
  stores on an MI210 for inputs from a real text was not compared with the exact result.
- *At which shapes.* That this allowance is wide enough was measured at some shapes of attention
  (heads, mask, window and divisor), and at no other. The operators take any shape, and no start asks whether a plan's was measured: that the allowance is wide enough at a
  shape that nobody measured is assumed (assumption `kernel-declarations`, limit 8). Once it was not. An earlier, narrower allowance was calculated for the half of Llama's attention that each of two H100s would compute, over texts
  of 2,048 words, and a right kernel was outside of it in 4.3 to 4.5 of 100 runs. Under today's allowance that half was not calculated, and no program that serves has it. Beside each target
  stands what was measured for it.
- *What was seen on a card.* One MI210 stored the calculation's bits at 37 results of Llama's
  attention that lie near or outside one unit and `2^-8` of the row's largest number.

So that a right kernel never misses is not shown. A row that does miss costs what any miss
costs: its result goes into the cached cached positions of the later layers, and the claim about values
is silent about every later token of the request and about the tokens of a request that reads
that page ("Which tokens a miss takes", below). It is silent there, not false.

For the H100's attention the same was calculated on a processor for Llama 3.1 8B on one GPU, in the order in which
FlashAttention-3 adds, with the real errors of the 32-bit sums and the rounding of the weights drawn at random. Over six texts of
8,192 tokens none of 6.4 billion results was outside the allowance, and over one of 32,768 none of 4.3 billion. The
largest took 0.77 of it. With every rounding at its worst the largest would take 0.93, so in these texts no right result can miss. Other
texts were not calculated, and this is no proof for them.
What was calculated for another model's attention on this card is on its target's page. Where a reference was
calculated on a processor, one was seen
0.0000004 of the rule off in the first block of a run, cause not proved; no number here has that many digits.
All of this is of a request's keys taken in one run, as the step for prompts has them. The steps for one request's token and for a token of each of 8 and of 32
cut a longer request's keys into up to 32 parts, which a third launch joins. Which key a rounding goes with then depends on the parts too, and that was not calculated for Llama.
 No compiled kernel
ran for these numbers. Other texts were not calculated, and this is no proof for them. A program outside the repository calculated this.

**Equal rows widen the allowance of a gated delta rule over a prompt.** The kernel that takes a prompt through Qwen3.6-35B-A3B's recurrent layers on an H100
works on 64 tokens as one square. It holds one product of that square, the square's inverse times the write gate, in 16 bits. Where the tokens' rows are
much alike, these roundings all go one way. So over a prompt the allowance has one part more (`square_room`, `tools/coral-oracle/src/oracle/recurrent.rs`):
half a unit in the last place of each number of that product, carried by its size into what is read at each token of the square and into the state
after it. What is left in the state goes on as each later token's exact step takes it, into what those tokens read and into the squares after. The prompt's last read is judged from the state that the kernel stored, and gets none of it.
It is worked out from the prompt's own rows.

- *Ordinary text.* It is next to nothing. Over 512 tokens of an encyclopedia page and of a program, in the widest of all 30 layers, the allowance of a read is 0.2 % wider
  in the median, 1.34 times as wide at one number in 100 and 5.3 times at the most. For the state it is 0.3 % in the median, 1.9 times at one number in 100 and 9.3 times at the most.
- *One token repeated.* A right kernel needs it there. In the first layer it was up to 12 % off the exact rule for " hello", in one of 32 heads: 4.5 times what
  one token's rule lets it be. On made rows it was up to 24 %. Of 368 tokens that were tried 361 were
  outside of one token's rule within 64 repetitions. Two of them were taken through all 30 layers, and only the first was outside. For these two, over 192
  repetitions, the best next token was at every place the one that the model without any rounding to 16 bits gives.
  In two harder requests, one token 80 or 100 times and a question about it, the scores moved 4 to 7 times as far as 16-bit numbers move them anyway, and in one of them
  a best token inside the prompt changed: "assistant" fell from 0.66 to 0.29, and "<think>" led with 0.48. The first token of the answer stayed the same in all six texts that were tried.
- *How this is known.* The above was calculated on a processor, from the kernel's source and the model's real weights. On 26 December 2026 one H100 ran the
  kernel over the first layer's rows of 24 repeated tokens, 12 of them from the FP8 checkpoint, about 190 times each in one step from an empty state. The tokens were
  picked, half of them as the worst that were known, so their numbers are no rate. 23 of the 24 were outside of one token's rule, by up to 8.7 times ("(String", FP8;
  " hello" 4.5 times, FP8 4.2), and made rows by 25 times. vLLM's own call on that H100 was outside of it for all 24, by up to 6.9 times. A second
  run that day kept the outputs and the states of 52 launches over 192 batch tokens each: these tokens, the made rows and rows drawn at random, once from an empty state and once more from the
  state that the card had just left. The tests' judge takes all of them. Of the allowance with this part the real tokens use at most 0.71 for an output and 0.64 for a state,
  the made rows 0.89 and 0.73.
- *Other kernels.* vLLM's for the MI210 hold the inverse and the gated values each in 16 bits. The part is not derived for them, so their contracts keep one token's rule. No served plan has them.

`add` and `rotate` depend on the kernel. But for Gemma 3's `rotate`, below, and for the sum of Qwen3.6-35B-A3B's joined experts and one kernel of Gemma 3's picture part, for which it was not calculated, cancellation alone makes none miss that a
served target or the CPU backend launches, because each sums two terms it holds exactly (a
product too small for f32 is rounded, by far less than a unit). The terms of an
`add` are two stored inputs, but for four kernels. Gemma 3's `ind_e8dd7a8e` and `ind_1fbd4e9c` add
numbers that they hold in f32 and do not store, a normed row and, in the second kernel, the sum
before it, and the contract holds with those very numbers. The joined experts of Qwen3.6-35B-A3B add in one launch what the eight chosen
experts and the shared one give, each already times its weight and rounded to bf16; that sum of the eight is stored nowhere. The picture part's `ind_6d55453e` adds a bias to a product and that sum to the residual in one launch; the first sum is held in f32 and stored nowhere. The all-reduce adds its two parts once, in f32, as
read in RCCL's code. The `rotate` kernels are the MI210's `ind_e15bcaed`
and `ind_e0025047`, which multiply bf16 numbers in f32, and the CPU backend's
`rotate-f32`, which multiplies f32 numbers in f64. The H100's `ind_e15bcaed_sm90`, the
text of `ind_e15bcaed` compiled for that GPU, holds both terms exactly in the same way. So does the kernel that norms a query or a key, turns it
and copies the gate in one launch for Qwen3.6-35B-A3B there (`qknr_rope_gate_bf16_qh16_kvh2_d256_r64`), by its source: it rounds the normed number to bf16
before it turns it. That number is not stored, and it fits both steps. The sum is rounded once and
its result once more when it is stored, together at most about `1/2 + 2^-16`
units in the last place. (Near zero this needs a kernel that keeps subnormal
numbers. These two MI210 kernels and `ind_e15bcaed_sm90` do; of Qwen3.6's this was not read.) The rounding of the stored cosines and
sines is no error of `rotate`: its exact result is taken from the stored
values.

This is a fact about those kernels, not about the two operations. An `add` of
three or more terms can miss, and so can a `rotate` that rounds a product
before the sum: one that holds a cosine, a sine or a stored value in f32 and
multiplies in f32, or that rounds a product to bf16. `main` has such `rotate`
kernels, for example for Llama and DeepSeek, and a served target launches only one of them, the MI210's
`ind_8694c5e8` for Gemma 3. (DeepSeek-V2-Lite's served turn holds its cosine and sine in f32 too, but its operation is
`rotate-pairs`, whose row of the rule has a share of the row's largest number, so it is none of the two operations here.) Gemma's norms a query or a
key and turns it in one launch, and holds the normed number in f32. That number is not
stored, so the contract holds if some number near it fits both steps. One always does, by a
calculation and three programs, which are no Verus proof: turning the kernel's two f32 sums
back moves it by less than `2^-22` of the larger number of its pair, and the norm allows
`2^-8` of the largest of its head. Not covered: a product too small for f32 to hold in full,
a head whose largest normed value is below about `2^-110`, and a head whose sum of squares
overflows.

**Right results can end at another token than the reference.** Each result may be off within its allowance, and the
next ones are made from it. So the last scores are off too, and where two tokens stand close the other one can
come out. The claim never promises the reference's token. It promises a token picked from scores that are acceptable step by step. So
if each result is within its allowance this is no miss, and the claim covers the token: it was picked from the scores that the run computed. One such
place was looked at launch by launch, in Llama 3.1 8B on the H100 (25 December 2026).

- *What came.* A test build (commit c5cfdece, without the prefix cache) was asked twice for 672 single tokens, each after the
  reference's own tokens, and gave the same tokens both times. At 17 places another token came than the reference's. At 16 of them
  the reference, computed in 32 bits, has its own token at most 0.095 ahead, a tie by the run's rule, which was written before it
  and calls a lead of up to 0.25 a tie. The 17th stands after 33 tokens, and there the lead is 0.488. Our server had the
  other token 0.25 ahead. With the first 32 cached positions out of the cache and the last one in a step of its own both stood level, and of two level tokens the smaller
  number is taken, which was the reference's. vLLM and the authors' code in 16 bits gave the reference's token there. By its own
  rule a run is not green at this token.
- *What was held.* For the last batch token the launches of all 32 layers, the last norm and the head were worked out in 64 bits, from the
  numbers that the card itself had stored before each (one input a layer, which the record of the 512-token step left out, was made again) and the pinned weights. None was
  further off than the operators allowed at that commit, for attention two units and `2^-7` of the row's largest number: the attention by at most 0.23 of it, the head by 0.21, a product by at most 0.32, and
  all others stored the nearest 16-bit number. From the last batch token that the card held the exact scores have the other
  token 0.20 ahead. So the head and the choice are right, and the lead was gone before them. The launches of the 32 batch tokens before were
  held in the same way, in the 512-token step, and none was outside what was allowed then, the attention by at most 0.34 of it. It adds more
  than its last rounding because it rounds each weight to 16 bits on the way: calculated
  with that rounding too, every batch token but one is at most 1.04 times as far off as the last rounding alone brings, and that one hangs on
  a single weight that lay at the rounding point. Their keys and values lay in every layer as near to the exact calculation of our own launches as right calculations
  of them lie to each other. Our last batch token was also put into the authors' code before each layer and
  finished there in 32 bits: the lead goes down slowly from layer to layer, and at none all at once.
- *How often right results do this, at this place.* The last batch token was calculated 800 times on a processor, from the card's own keys and
  values of the 32 cached positions before it, rounded wherever our kernels round, with each 32-bit result moved at random by up to
  `2^-20` of itself before that. The other token came out ahead in 5.4 per cent, by 0.25 or more in 1 per cent, and
  both stood level in 12. With all 33 batch tokens calculated anew the other token came in 2 of 60. That the order of a sum is chance is a
  model: the card gives the same numbers every time.
- *Over all 672 places* our lead less the reference's has no side: its mean is -0.004, with an error of 0.003 over the 21 texts, so a
  side of less than about 0.01 would not have been seen. Its size is about 0.045 in the middle, as vLLM's and as that of five right calculations
  on a processor, and under 0.23 at 99 of 100 places. But this one place moved by 0.738, and no other of ours by more than 0.41. That is the largest of all the
  sets that were compared: vLLM's farthest is 0.40, that of the authors' code in 16 bits 0.49, and those of the five calculations 0.29 to 0.71. No
  cause of it is named here. One of the five, of vLLM's kernels, had the other token ahead at this place too.
- *On an MI210* the same question gave the reference's token when it was asked alone. After another prompt, so that it began at
  batch token 0 to 319 of its step, it gave the other token at 3 of the 320 batch tokens, four times of four; the other batch tokens were asked once. The
  batch token alone does not decide it: in a larger step the same batch token mostly gave the reference's token. When each of the 672 was asked twice at
  once, two times, three of them gave another token at least once: this one, and two whose lead in the reference is
  at most 0.052. The reference's token was 0.25 ahead
  there when it was asked alone, and between 0.625 ahead and 0.125 behind by the batch token and the size of the step. Over all 672 places the MI210's leads have no side
  either, and the farthest moved by 0.593, at another place. In such a step, where the question began at batch token 33, every launch
  of its 33 batch tokens was held as above, and none was outside what was allowed then. On that card the vendor's
  matrix products give a batch token other last bits by the block of places that it lies in, in at most 16 of 28,672 numbers and within 0.28 of what is allowed (one batch token was tried at every place of a step).
  At those three batch tokens the question lies across an edge of such blocks, and so it does at others that kept the token; that this turns the token was not shown there. On the H100 a product gave
  the batch token the same bits at every place.
- *On two MI210s the same token came again* (26 December 2026): in 11 of 791 answers to that prompt, with 32 requests at once. The other 780 had the reference's token. This page does not call the other token right:
  that every launch that led to it is within what is allowed was held on one MI210, as above, and not on two. What turns it is the place of the request's batch tokens in the vendor's matrix products; other tokens
  in the requests beside it changed nothing in what was asked. All of this ran on unverified test builds, without the prefix cache.
  - *Where it comes.* In all 11 the prompt's batch tokens began at batch token 128 to 144 of a step of the plan for 384 batch tokens, and the request was the 14th to 16th of the token steps after it. Each time that it stood so, the
    other token came.
  - *By which kernels.* Asked unit by unit on both GPUs with this one prompt of 9 batch tokens in all 32 requests: the steps of 384 and of 32 batch tokens whole, that of 512 up to unit 518 of 714. There only the matrix products
    gave a batch token other bytes by its place, and always the same bytes within one block of batch tokens. No batch token moved by other numbers in the batch tokens beside it, in the units whose input is 16-bit numbers. That was not
    asked of the two lookups, whose input is whole numbers, nor of the keys and values that other requests keep in the pool: for those only the served steps below speak. The blocks, in batch tokens:

    | Step, plan | Product before the attention | After it | Gate and up | Down |
    |---|---:|---:|---:|---:|
    | Prompt, 384 batch tokens | 128 | 128 | 96 | 96 |
    | Prompt, 512 batch tokens, asked up to unit 518 of 714 | 128 | 128 | 128 | 128 |
    | Token, 32 batch tokens | 16 | no block | no block | no block |

    The head gave a batch token the same bytes at every place of the token step. From one block to another at most 11 numbers of a batch token were others, by at most one last place of the batch token's largest. At the edge
    in the token step, batch token 16, only the product before the attention changes. At row 128 of the prompt's step both it and the one after the attention do: the first layer's keys and values, which only
    the first can move, do move there, and which of the two turns the token was not separated.
  - *What the other requests say does nothing, in what was asked.* 484 requests stood at fixed places in steps of 621 and 1,272 batch tokens and then of 32, and in each round every second request got other tokens,
    so the direct neighbours of each compared request changed, but for the long request, which stands beside the first of them; it and the other half kept theirs. The 11,616 scores were the same in all six
    decimals that were printed. So were the 11,472 of 478 requests on one MI210, in steps of 621, 912 and 370 batch tokens and then of 23 and 32. A server that fed a neighbour's token on purpose was seen in 182 of
    186 requests. This prompt was asked 61 times at three places, with new tokens around it each time: at each place every bit of its 32 tokens' scores was the same in all rounds, and of its keys and values
    on the first GPU. In the units, ten kinds of kernel were made to read one row too far, and each was seen to do it.
  - *How much the place alone does.* The same text at another place of the same steps has scores 0.034 nats apart (root mean square of 41,664; at most 0.586), and another best token in 1.2 per cent of them. On one
    MI210 it is 0.032, 0.355, and 1.3 per cent of 35,040.
  - *Not shown:* that these other bytes are within what is allowed on two GPUs; steps of other sizes; sampled tokens; the second GPU's keys and values in the served steps. A kernel that reads a wrong row was not planted
    at the two lookups, at the pool's pages, in the sum over both GPUs or in the join of the scores.

How far the H100's scores lie from float32 beside vLLM's, for one user and for many, was measured over 50,000 positions of a text ("What is not claimed"). That names no
cause of this one token.

For a reader this means: where the reference is less than about half a point ahead, another token may come out, also
from right kernels, and which one can hang on what else runs in the step and on the cache. How often is a
count of one small test and no bound.

**What a wrong number costs.** What follows holds by every measure that fits, with *wrong* for what that measure refuses. `device_ok` assumes of every finished GPU operation of
the run that it kept to its contract's bytes, left the integer facts that the contract
states, and copied exactly. It does not assume that a result is right. The claim leaves out what is not: an item with an
input that is missing or not finite, or with a stored result that is not finite,
*faulted* (`item_faulted`); an item that did not fault and has no acceptable result,
however large its numbers are, *missed* (`item_missed`). A token has the claim about
values if nothing it was computed from faulted or missed.

- *What counts as missed.* The whole item, not only its wrong output. An item is the part of
  a call that computes one item's results. If one of them is not acceptable, all values of
  the item count as missed: a kernel that adds and normalizes in one item loses its right sum
  with its wrong norm. In the plans that Llama 3.1 8B is served with today no contract has an item with batch tokens of two
  requests
  (a script went through them, but for the attention on one H100 with a request's keys in parts, which was read for it;
  no test repeats it).
  Whether another target's plans were gone through is on its page. In block diffusion an item is the block of one request.
- *How it is read.* Which items missed depends on the values inside each kernel
  (`body_values`), which nobody observes. We expect that there are values which show
  each right item right, and no premise states it; the claim is read with those.
- *Which tokens a miss takes.* All that were computed from it, through any number of
  steps. The later tokens of a request read its cached positions in the KV cache, so a miss in what
  such a cached position was computed from takes them all. If the cached position is on a shared prefix page,
  it takes the tokens of every request that reads the page. A miss in what no later
  step reads (the logits, the sampler) takes one token, since the host sends each token
  to the next step. **But where one program does a whole step,** as in the smaller steps of each TPU target but `tpu` (on `tpu-v6e` those of 32 to 256 rows), all
  that it computes for a row is one item: a miss anywhere in it, in the sampler too, counts for the keys and values that
  it stored for the row as well, and so it takes every later token of the request, and of every other request that goes on
  from a kept page with that row in it. Where the sampler is in a program of
  its own, it takes one token also where a step took its token on the device, as `tpu-v6e` does with two
  steps under way, once the host has read that token: the claim reads the run as if the host had
  sent it (`seen_read`). The later tokens are then judged as those that follow the token that the
  client was given, right or wrong. Until it is read, what was computed from it counts as computed
  from the miss; a client is given no token before the host has read it. For this the claim asks that the sampler
  left one number for each token, whatever it was given, which its contract promises and the opening checks
  (`check_fed_outputs_promised`). Item isolation says less for `tpu-v6e`: its programs are handed seven arrays with
  other requests' tokens, every chip but the first reads one of them, and that no result rests on what
  is in them is a belief of its own
  ([kernel-contracts](../../trust/assumptions/kernel-contracts.md)).
- *Whose a miss can be.* A kernel's or a copy's alone. `release_claim` says so under its conditions
  on the devices, the host and the kernels (`calls_ran`), of every call of every record that was
  read. Each call ran to its end and read what its record says was there. When it started, the memory
  had the whole-number facts that its contract asks of it there, such as that a table names only pages
  of the pool (`entry_int_pre_holds`): its contract speaks of no other call. If the server itself made
  a call's bytes (a weight that the host cut to its GPU's part, an upload), nothing of that call
  missed. If a kernel or a copy made them, the unit was one that the target's own declarations give, or a checked copy. So a server that leaves a call
  out, or builds a table wrong, cannot pass the wrong tokens after it off as a kernel's.
- *Whose a fault can be.* Call a value lost if the item that computed it faulted or missed. By
  `release_claim`, under the same conditions, nothing is lost in a run before a kernel lost
  something by its own doing: an item of it found all its inputs, each a finite number, and stored a
  wrong number or one that is not finite (`theorem_first_loss`, from `calls_ran`). So a server
  that hands a kernel bytes which nobody wrote does not keep the claim, unless a value that the
  bytes stand for rests on an earlier loss. Four sentences of `calls_ran` give it. If an item finds an
  input missing or not finite, then a value that its ports name rests on one that an earlier call
  lost (`missing_inputs_explained`). What a body node of the item reads is the list that the graph gives that
  node, and a copied port names what its original names (`inputs_named`). What the server itself
  computes from finite inputs is finite (`numbers_stay`). A number that it uploads or copies arrives
  as it was (`copied_values_exact`). A weight that is no finite number is not among the causes: the
  startup refuses such a file (`check_weights`).
  Not said: that the token that lost the claim depends on this first loss. Of an input that an item
  only copies, and that no body node reads, the claim takes the value that the record's names give;
  so too of the start of a sum that goes on from the batch token before. An earlier loss of another request
  may be named there.
- *What is still a condition of the whole run.* Every call kept to its contract's bytes
  and left the integer facts that the contract states.
  Every copy is exact: the KV cache write, the all-gather, the choice of the batch tokens for the
  logits and the reordering of the logits are copies too. Every call started with its integer facts true.
  The other rows about what the devices and the host did hold. If one of these fails
  anywhere, the claim says nothing about the value of any token. Physical
  safety, `request_dependencies_and_leaves_valid`, the reference link and the weights do not take `device_ok` and
  still stand.
- *This is no independence between requests.* It says which tokens keep the claim. It does
  not say that one request's numbers cannot spoil another's item in the same call. If
  they do, that item faults or misses as well, and its tokens lose the claim. The tests
  of a kernel look for this in the places that they try.
- *Nobody sees a miss.* A fault can be read in the GPU's memory, but the server reads
  only the token that comes out. A token computed from a fault or a miss can look like any other,
  and is sent.
- *Not shown yet.* No example has a run in which one request has a miss and another
  keeps the claim.

A run on a card shows that a kernel kept to the rule on the inputs it was given, not that no
served input cancels.

**That a token has no miss behind it is expected, for ordinary numbers.** No premise states it, no
proof uses it, and nothing in the server checks it. *Ordinary* is the
name of four conditions on the items that the token was computed from: nothing overflows
inside a kernel without showing in what it stores; large terms do not cancel to a small
row; no attention score is very large ([section 5.2](50b-what-k-says.md) has sizes); and no
needed value is lost near zero. We expect that an item whose inputs and stored results are
all finite has an acceptable result if all four hold. They are conditions, not facts about
what is served. In the MI210's attention large terms may cancel in the sum over the
values, since its allowance goes with their sizes; there the second condition is that the 32-bit
sums, those of the scores too, stay within their share of it, and the fourth covers
the terms with a weight below `2^-126` ("The allowance of attention goes with its
inputs", above). Some kernels can hide an overflow (below). No formula asks for the four, no check of a running server looks for them, and
nothing marks a token that was computed without them. A test can show finite and right results
on the inputs it tried; it does not show that a served run stays ordinary, and no start asks for one. This paragraph
is the one place that says what ordinary means.

**An overflow hidden in a kernel.** If the
squares of a row add up to more than f32 holds, the MI210's norm kernels store
zeros, or go on with zeros for that row where they also add to it. What they store is finite and wrong, so the item missed. The
run goes on, an ordinary token can be sent, and nothing marks it. This falls
short of requirement 1 ([section 5.2](50d-non-finite-values.md)). Attention kernels and
samplers can hide an overflow too, and so can a gated activation: for a gate of
-89 or less its 32-bit `exp` overflows and it stores 0, where the exact number is
at most `2e-37` of the value beside it. The rule of the tests accepts that 0: for `gated-silu` a
result may be off by `2^-121` of that value besides its two units. vLLM's short convolution
ends in the same activation, and a result of `conv-step` may be off by `2^-121` itself besides the rest of its allowance. The test below says nothing of a gate or of a convolution.
For Llama 3.1 8B a test
(`tests/plans/tests/llama/worst_case_sizes.rs`) finds, from a stored table
of the least and greatest value of each weight, that no prompt can make a norm,
an attention score or the logits overflow: a number that enters a norm is at most
`2^41`, and a norm needs more than `2^57`. It assumes that every kernel keeps to
the rule of the tests, and that the table is of the checkpoint that is served: no check
compares the two. For Gemma 3 27B a test of the same form
(`tests/plans/tests/gemma3/worst_case_sizes.rs`) finds that no prompt can make a
norm, an attention score, the product of the activation or the logits overflow: the
largest sum of squares that a norm adds is below `2^86`, after the feed-forward block. It
assumes the same two things, and that both tables of angles hold a rotation's cosines and sines (ROPE-T).

What was calculated for any other served model or checkpoint is on its target's page; for all others nothing has been
calculated.

**Finite results are not promised.** No premise says that finite inputs
give finite results: a kernel that copies nothing and stores only NaNs would
meet its contract. Nor does a premise
say that a bad number in one item leaves the other items finite. What stands is
that no such number can turn a clean item into a finite wrong one. Two cases are
known from the kernels' source. In the first (`prefix_prefill.py`,
`triton_unified_attention.py`) attention gives a later position the weight 0
and still multiplies its value, and 0 times a NaN or an infinity is a NaN. So a
cached value that is not finite can make an earlier cached position store a NaN, though that
cached position's own inputs are finite. That cached position's emission is then not covered; the rest
of the run keeps its claim. The second is Qwen3.6's gated delta rule for a prompt that goes in by pieces
(`chunk_o.py` and `wy_fast.py` on the MI210, `delta_rule_sm90.py` on an H100): it multiplies whole
chunks of 64 batch tokens, zeros included, so a batch token that is not finite can make earlier batch tokens of its chunk
store a NaN. All batch tokens of a chunk are one request's. On the MI210 the contract asks that. The H100's
kernel begins a chunk at each request's first batch token and loads the last one up to the request's end,
with zeros after it. That is read in its source, and a card agrees: on 26 December 2026 one H100 ran 7,200 steps over batch tokens of one text, with one request spoiled by NaNs, infinities or large numbers, and each of the 96,000 other requests kept every bit.
That a batch token may store a NaN beside a later bad batch token of its own block
is known from the source and was seen on a card at 1,024 and 1,280 batch tokens.
With the prefix cache a later request may go on from the state after an earlier request's cached position.
The session keeps such a state only as a record leaves it, after the last batch token that the earlier request had there: of each request a record writes one state, or, where it may
have draft tokens and the request has few steps after a state, one after each step, of which the one after the last accepted token stays (`RecurrentStatePool`, `std/memory/pools`). There the request's last chunk ends too. So every batch token of
that chunk belongs to the beginning that both requests share, and no number of the later request,
and none of the earlier one's batch tokens after it, can have reached the state. A wrong number in a
state is another matter: it takes every later token of its request, and where the state is kept,
every token of each later request that goes on from it.
The drafter shares its own pages too, and a page holds nothing of the text behind it: the drafter's cached position for the last place
of a page is made with token 0 in place of the token that came next. Where its cached positions are not copied to the host's memory (`h100-qwen36-fp8-mtp`), a restored page comes back without them, and where the session refused a pass, or no pass went with a step, that step's cached positions were never made:
until the conversation ends the drafter leaves the cached positions of such a place out with those before it, and reads from the first cached position on that its passes made for this text, by the kernels' contracts.
The drafter's first pass finds the model's cached positions by a count for each request. The session refuses a pass whose counts are not those of the last step that ran, request by request, so by these counts no request's cached position is
made from another request's cached position of the model (`stages_fit`, `runtime/session`). Which of its own cached positions a later pass of the drafter goes on from is the scheduler's word: a wrong one could spoil that step's draft tokens, and no cached position that stays in a page.
Which token stands behind a cached position of the drafter, but for a page's last cached position, is the scheduler's word: the session does not hold it
against the request's text. A wrong one could cost draft tokens, and so time, and no token of an answer.
A start finds where a drafter looks its tokens up by the model's own token table: a drafter that looked them up in a second table of its own would not be noticed.
It checks that a drafter's first pass takes all its tokens from the one table that the session holds against the page ends, or, on another GPU, from that GPU's copy of the same words.
Its kernel may read numbers of 16 bits beside that table. A start then asks the decode rule whether the model has a token that needs more than 16 bits, and refuses the drafter if it has none.
A server with a draft model starts only if each pass of that model is told, for each request, the first cached position that it may read, and where its cached positions end.
A pass that keeps none of its own reads no further than what a pass in front of it in the same record found or made for that request.
On several GPUs the first pass is asked on each of them, by that GPU's own copy of the block.
A cached position that is left out and a wrong word can change how many draft tokens are accepted, and never a token: the model's own scores
judge each draft token, and no client output token rests on a refused one (`release_claim`,
[05e](05e-how-the-claim-reaches-a-session.md)). A model that keeps no state for a request shares no
pages beside such a network.

**Numbers lost near zero can be a miss too.** Some kernels read or write a
subnormal number (not 0, below `2^-126` in magnitude) as 0; assumption `number-formats`
says which. In a long sum (`SUMMED`) each term can lose an input, which costs
less than `2^-126` times the factor it would have met, and its step of the sum.
What is lost this way stays within the row's share, `2^-8` of its largest exact
element, when that element is at least `2^9 (n + 1) 2^-126 max(1, V)`, for `n`
terms and largest factor `V`. There the losses alone can use up the share, which
must also pay for ordinary rounding.

The limit was calculated for a share of the row's largest number. For the allowance of attention, which goes with the
terms, it was not calculated. `attention` has two such sums. In the scores (query times key) a lost input
moves a score by at most `2^-59` a side while queries and keys stay below
`2^60`. The sum over the values sets the limit: at 131,072 positions and `V = 1`
it is about `2^-100`. A correct kernel can miss on a smaller row, and
no contract limits the size of a value, so such a row is possible: a weight of
`2^-127` that meets a value of `2^109` should give `2^-18`, and gives 0. A kernel
that keeps subnormals is exposed as well, further out: a weight below about
`2^-149` is 0 in f32.

`matmul` has one such sum, over the inner size `K`, and `V` is the largest input
or weight in it: at `K = 14,336` and `V = 2^10` the limit is about `2^-93`. An
elementwise result (`ELEMENTWISE`) has no share: a subnormal f32 result above
`2^-148` that is written as 0 is always a miss. No elementwise kernel of
the MI210 that was read does that. On the H100 a build with fast math can; of the code objects with a manifest that its plans
launch only the attention's are such builds, and of cuBLASLt's kernels the builds are not stated. The elementwise kernels of the target `h100` were
read in their machine code: none flushes a small result to 0 (`std/kernels/h100/kernels/sm90-ind-llama/README.md`). Of another target on this card its
page says what was read. The gated activation's object flushes inside its `exp` alone, on arguments whose `exp` is 1 in f32 all the same; that it
gives 0 for very negative gates is the overflow above, and no flush. 

The norms can lose a number near zero too: the MI210's, and on the H100 the same two texts of the target `h100`. Of
another target on this card its page says it. It can take them over their allowance only if the norm
multiplies by more than `2^16` in magnitude ([section 5.2](50d-non-finite-values.md)):
by a weight, or by 1 more than the stored weight where that is stored as its distance from 1, as Gemma 3's are. The verified startup refuses a weight above `2^16`, and above `2^15` where it is stored as its
distance from 1, which is proved of every session that opened. That `2^16` is small enough, for a
result stored in bf16, as all of them store it, is calculated by hand. 

The consequence of a miss is the one above. That served batch tokens stay far from these
sizes is not proved, and measured only in part: in 22 recorded sequences of
Llama 3.1 8B the largest attention output of every layer is at least 0.31
(`tests/plans/data/act_ranges_fp32.tsv`); the smallest row was not recorded.
