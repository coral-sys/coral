### The target `tpu-deepseek2`: DeepSeek-V2-Lite-Chat on eight TPU v6e chips

**Not claimed, not served, and no word of its programs was judged on a chip.** Only a build for tests starts it, and that build says of itself that nothing served is verified. What is said of the chips, the library and the start on [Llama's page](05k-target-tpu-v6e.md) is meant to hold here too; what ran there is of Llama.

#### Four things are believed here that are not believed of Llama
- **Its attention is computed by eight chips together.** Each chip has an eighth of the pages and attends over those; the parts are then put together. That this gives the attention of the whole text is believed of the program (`xla-attention-in-parts`), and no check of the start sees it.
- **What all chips need, each computes for itself.** The contract has ONE node for such a value, so equal bits are believed of all of these, and not of sums alone (`xla-equal-copies`): the embedding, the residual's sums, the norms, the turning, the products for queries and latents, the division that ends the attention, and the attention's output product. If a copy differed, the program would not have done what its contract says, and a claim would say nothing of that run. We expect no more than another rounding of the same number, and no expert or token is chosen twice; that is a reason, not a proof.
- **One kernel is our own.** What a chip finds over its pages is computed by `latent_part`, whose body Coral wrote, with bounds and semaphore checks off (`xla-emitted-text`). A missing wait in it could give one request's numbers to another, and no check of the start would see it. No list of believed kernels has it, so the check of a text refuses every program that calls it. That these programs do what their contracts say is believed whole, as of any text that no check has taken (`xla-program-contract`).
- **No two rows of a step go to one place of a store.** The 14 programs that attend promise the compiler that, at each of their 27 stores (`xla-kept-promise`); of a program whose promise is false nothing is believed. It is proved of the store by itself, for places that are as its contract says. That each store is handed such places is shown of Llama's programs on v6e, and not of these, since the check takes none of the 14 whole.

**Of a number that a program makes twice.** Of a whole number that a text makes from one of which nothing is said, all who read it are believed to find the same one, though a compiler may work it out twice. Many more numbers of this model stand under that sentence than of Llama.

**The parts of the attention are added in 32-bit numbers,** one sum a layer. That all eight chips get equal bits of such a sum was measured of one sum by itself, and not of the sums in these programs. Every other sum of parts that the chips computed is in 16 bits. What chip 0 gives to all, a row's experts with their shares and the tokens, goes as whole numbers of 32 bits, in a sum to which the other chips give zeros.

#### What is missing before it can be claimed
1. The copies that the eight chips compute of one value, compared over the model's real weights, with a planted wrong chip for each kind of value. Giving such values out needs another text, and that one does not show the served text's own copies.
2. Equal bits on all eight chips of the 32-bit sums inside these programs.
3. Our own kernel against a plain version of itself on a chip, whole, for steps of more than 32 rows.
4. What that kernel gives on a chip that has no page of a row, and the steps of 1,024 and 2,048 rows to their end on a chip.
5. The list of this kernel's texts that are believed. It is empty.
6. Today's 26 programs judged on chips: the words at each step size, and the accuracy test of the whole model.
7. A fault planted in the server itself that the judge of the words sees.
8. A word behind a prompt of over 8,000 tokens, judged.
9. What the proved check of a text does not take yet, which is most of each program that attends: all products of the experts and all 27 attentions are among them. It takes the 12 heads whole. Of the numbers of nearly every step of several rows such a yes says nothing, whatever the weights are ([why](05k-target-tpu-v6e.md#what-stands-behind-a-programs-text)).
10. No check leaves out a row whose attention score lies below about -2.4e38 yet.
11. One step made again and again, and one request kept while all others change, on chips, with whole steps. The second would show whether one request's numbers reach another's; of our own kernel alone it was done. A difference between chips they see only if it changes from run to run.

#### What was seen
- **Words were judged on chips of other programs than today's.** In those a row's choice of experts and its shares went to all chips in two sums; today they go in one. Every chip takes the first chip's choice and shares either way.
- **On eight simulated chips** the step with one sum gave the bits of the step with two, at two step sizes, with two of the 27 layers, smaller stores and kernels in plain operations. No other size was compared. This is not proved, and was not run on a chip.
- **At 512 rows a whole step and the chain of its single programs part in a few 32-bit numbers.** With every number inside computed in 64 bits and each rounding to 16 bits kept, they agree bit for bit, and planted faults part them. One program of that chain was of the older form, with two sums. So the difference comes of how 32-bit arithmetic is rounded, and not of other data. We take it that the processor's compiler joins a product with a sum in one program and not in the other; the machine code was not read.
- Another compile of the same texts has other bytes.
- No time and no speed is told.

#### How to check it yourself
- The plans and steps: `tests/plans/tests/mesh_deepseek2_steps.rs`, `mesh_deepseek2_host.rs`; the texts: `mesh_deepseek2_texts.rs`.
- The small server on simulated chips: [tests/tpu-sim](../../tests/tpu-sim/README.md).
