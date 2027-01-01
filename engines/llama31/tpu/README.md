# coral-llama31-tpu

## Role
Llama 3.1 8B on a mesh of eight TPU chips: the target `tpu` on v5e, as the value `tpu()` that the shared startup takes, and beside it `tpu_v6e()`, the target `tpu-v6e`. The two share the cut, the plans' way and the settings; what each has for itself is one value of the trait `Form`. The card is `server/devices/tpu`.

**Coral checks the cut over the chips.** The model's graph cuts the plan into eight ranks, a chip each, all on the one device, so the slice of each weight and the order in which parts are joined are held as for several GPUs. Neighbouring units are merged: a layer is one program for all ranks,
since a call costs the host more than most operators cost the chips, and the start holds a merged unit to the declarations of its parts.

**The texts of `tpu` are frozen.** They were written by an earlier emitter, which is not in this tree; the emitter of this tree writes others. `tests/plans/tests/mesh_targets.rs` holds their digests and first lines.

**Both are served targets.** `coral serve tpu` and `coral serve tpu-v6e` start them, each by the served root of its kind of chip (`engines/shared/tpu`, `engines/shared/tpu-v6e`), with the built programs that the pin names. What is claimed of each, and what is believed: [the page of `tpu`](../../../docs/guarantee/05k-target-tpu.md) and [that of `tpu-v6e`](../../../docs/guarantee/05k-target-tpu-v6e.md).

**`tpu`:** up to 32 requests at once, 8,192 tokens each, prompt and answer together: the kernels' block table has 64 entries a request. One step in flight, of 32 or 512 rows; 2,048 pages of 128 positions; no draft tokens.

**`tpu-v6e`:** up to 256 requests at once, 131,072 tokens each: 512 pages of 256 positions a request, 6,400 pages together. A step of 32, 64, 128 or 256 rows is one program and gives each request a token, which the next step takes on the chips: two steps are in flight. Steps with prompts, of 512, 1,024 and 2,048 rows, are one program for all layers and a head, and each of these sizes has a second form for at most 32 requests. The picks that a step leaves on chip 0 are an array of 256, of which the step writes its first rows. That the others keep their numbers is believed of the text: a start sees that the array comes back in its place, and not what lies behind the rows. A test of the writer on eight simulated chips holds them (`feed_word.rs` in `std/lowerings/stablehlo`).

**Each size of `tpu-v6e` has two plans of one meaning.** Where every request of a step that gets a token asks for temperature 0, a program without the sampler's cuts and random numbers takes it; its contract gives the first of the largest logits, which is what the sampler's contract gives there. One request that draws sends the step to the full program. A note that is wrong costs a refusal and then the full program, never a wrong word.

**How a step finds its plan:** it goes to the smallest plan that holds its rows and its requests. What does not fit waits for a later step; it is never cut short in silence. A plan that is said to hold more than it has room for is refused at the start.

## Where to start
1. `src/lib.rs`: a target, made of its form. `src/forms.rs`: the two forms, with every number that they have.
2. `src/plans.rs`: the cut into eight ranks, and how units become programs.
3. `src/pins.rs`, `src/pins_v6e.rs`: the pin of each target's programs. `src/tests.rs`: what a start refuses, and the shape of the plan.
4. The same plans of a small model on simulated chips: `tests/tpu-sim/src/merged.rs`.

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points
`tpu`, `tpu_v6e`, `Form`, `Tpu`, `TpuV6e`, `served_plans`, `plans`, `merged_plans`
