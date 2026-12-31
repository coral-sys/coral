# Output references

`hf_reference.py` makes the Hugging Face references for the 21 prompts of `prompts.txt`, one pair of files per model:
`<model>_hf21_<dtype>.json`, the greedy reference (per token the margin, the second candidate, the top logits and the
bf16 argmax pick), and `<model>_hf21_<dtype>.ids`, one `prompt ids|reference ids` line per prompt. Every run is greedy,
32 new tokens, with no end-of-sequence stop, on the raw prompt text with the tokenizer's default special tokens.
Regenerate a reference with the script; never edit it by hand. `vllm_bench.py` runs the same prompts through vLLM on
one GPU (greedy token parity against a reference's `.ids` file, then decode speed per batch size).

**Storage.** A reference whose JSON is over 1 MB is committed gzip-compressed, as `<name>.json.gz`, never as plain
`.json` (`test_reference_files.py` refuses one). `hf_reference.py --out <name>.json.gz` writes the compressed form
directly, deterministically (`refio.py`: no file name, mtime 0, level 9), so a regeneration with the same content gives
the same bytes. Python readers use `refio.read_json`.

**Long-prompt references** (`<model>_long_fp32.*`): the same files for a few seeded long prompts (`--long-prompt
TOKENS[:SEED]`, built by `long_prompts.py`: a logbook of filler entries with 32 vault-code notes spread evenly through
it, ending in a request for every code in order, so the greedy answer reads tokens at every depth). Each case records
its recipe (`long_prompt`: length, seed, note offsets) instead of a text, and 256 greedy tokens, which a judge of a
server teacher-forces at the end of the long prompt. Cases are listed shortest first. Llama 3.1 8B and Gemma 3 27B have prompts of 120000 tokens (with the
256 generated, 120,256 positions of their 131072); below it Llama has 16000 and 32000, Gemma 8000 and 24000, past 4
of its 1024-token sliding windows, so the first notes reach the answer only through the global layers. They run with `--attn sdpa --prefill-chunk 512` (eager attention would hold a full score matrix; the chunked
prefill computes logits only at the last position). `test_long_prompts.py` tests the construction on CPU.

The committed long references (`llama31_long_fp32.json.gz` / `.ids`, `gemma3_long_fp32.json.gz` / `.ids`) were made on three MI210s split by
accelerate (selected by ROCr unique id), in the vLLM ROCm nightly image of the Llama reference (transformers 5.22.0,
torch 2.13.0+rocm10.0.0): `--device-map auto --dtype float32 --attn sdpa --prefill-chunk 512 --hash-weights
--max-new-tokens 256 --top 64 --out <model>_long_fp32.json.gz`, with `--long-prompt 16000 --long-prompt 32000 --long-prompt 120000` for Llama 3.1
8B (the checkpoint of its short reference, revision 1f47e50c, about 13 min) and `--long-prompt 8000 --long-prompt 24000
--long-prompt 120000` for Gemma 3 27B (about 11 min; its 8000 and 24000 cases came out byte-identical to the earlier
two-case file's, the control that the run reproduces it); weight sha256s are in each JSON (`weights_sha256`, and `files_sha256` for the model config and tokenizer files serve reads, which a release run's build manifest binds). They list 64 candidates per position (`top`), not 8: at a flat position (a digit of a made-up code) the top 8 can
span less than the oracle's 1.0-logit tie bound, so a tie-eligible pick falls outside the list and is judged a fail
(Llama case 1, position 219: the pick was the 11th candidate, 0.208 logit below the reference token). The prompts,
tokens, margins and every other field are byte-identical to the earlier 8-candidate files, whose first 8 candidates
these keep unchanged. The model's own answer is the reference, right or wrong: Llama's 32000-token answer ends in a repeated
made-up code and its 120000-token answer loops over part of the list; the oracle still judges every position.

The Qwen3.6-35B-A3B BF16 long reference (`qwen36_long_bf16.*`) follows its short reference's route instead of fp32:
`--device-map auto --dtype bfloat16 --head-dtype float32 --attn sdpa --prefill-chunk 512 --hash-weights
--max-new-tokens 256 --top 64` with `--long-prompt 3000 --long-prompt 8000 --long-prompt 15000 --long-prompt 240000`,
on two MI210s in the same image (transformers 5.22.0, torch 2.13.0+rocm10.0.0), from main 1b7a7495, the checkpoint of
the short reference (revision 995ad96e; weights index sha256 41b93561...), about 13 min. 3000 is the shortest prompt
that holds the 32 notes with Qwen's tokenizer. The 240000-token case (240256 positions with its reference tokens)
brings the comparison within 90% of the 262144-position scenarios' context; the 90112-position TP1 scenario judges the first
three. Its 15000-token case equals a separate 15000-only run of the same route byte for byte. The FP8 scenarios have no long
reference yet.

**Tiny models** (`tiny_<model>.json`): the published code's 12 greedy tokens after each of six prompts, by how much each token leads the next best (over 0.05), and all logits
of the last row, for a model of a few thousand numbers with the published configuration's structure. The tests of a model's graph and of its plan compare with them on the CPU.
No weights are committed: `tiny_checkpoint.py MODEL DIR` makes the checkpoint, the same bytes at every run, and `test_tiny_reference.py` checks that it is still the one each
file was made from. `tiny_reference.py MODEL` makes the file, about 10 s on one core; Python with torch 2.14.0 and
- transformers 5.12.1 for `qwen36`, `gemma3` and `gemma3_window`;
- transformers 4.41.2 for `deepseek` and `deepseek_dense` (no layer has experts), with `--authors DIR`, a folder with `modeling_deepseek.py` and `configuration_deepseek.py`
  of DeepSeek-V2-Lite at revision 604d5664. The class inside transformers 5.12.1 is another model: it leaves out the gain on the attention scores.

`gemma3_window` is the small Gemma 3 with the published window of 1,024 tokens and the published order of layers. Its prompts are the beginnings, of 700, 1,023, 1,024, 1,025 and 3,000 tokens, of one text that a rule
makes, and it has one token after each: a window one place too long or too short moves the logits and changes next to no token.

**A tiny drafter** (`tiny_eagle_deepseek.json`): five draft tokens behind each of six prompts, by EAGLE's published code (github.com/SafeAILab/EAGLE at cb7e0841, `eagle/model`), for
`eagle_deepseek` of `tiny_checkpoint.py`: the published drafter of DeepSeek-V2-Lite-Chat in small. `tiny_eagle_reference.py --authors DIR` makes it, with torch 2.13.0; the code is
held against its sums, unchanged, and runs in 64-bit numbers in a container without a network. `--check` compares, and refuses the wrong drafters that `--exchange` and `--set` make.

**Tiny DeepSeek-V4** (`tiny_deepseek4_<model>.json`): the same for the published code of DeepSeek-V4-Flash-0731 (huggingface.co/deepseek-ai, revision 7872f01b, folder
`inference`), which is no class of transformers. Two models without its two choices (the index over blocks of 4 tokens, the router): blocks of 8 tokens with a window of 12, and of
128 with one of 128. A file has 64 tokens after each prompt and what each operator gave at the last token of one of them. The four sums in its `code` are of `model.py`, `kernel.py`,
`convert.py` and `config.json`, in this order.

`tiny_deepseek4_checkpoint.py MODEL DIR` makes the checkpoint and `tiny_deepseek4_reference.py MODEL --authors DIR` the file, in about a minute. No line of the published files is
changed. What stands in the place of what a card has:
- `torch.bfloat16`, `torch.float32` and `Tensor.float` are 64-bit numbers, bound anew before the files are read. The model's own rounding to FP8 and FP4 and its scales, powers of
  two, stay, and so does the least size of a group. The stored weights keep their exact values.
- `tile_words.py` carries out the tokens of TileLang 0.1.8, the compiler for CUDA in which `kernel.py` is written: products to FP8 and FP4, rounding, attention, the mixing weights.
  A product is summed in 64 bits; the order in which a card adds is not copied. `check_tile_words.py --authors DIR` holds each kernel, in bfloat16
  and with `--wide` in the 64-bit numbers of the files, against a formula written by hand, and with `--fault NAME` has to see a wrong token.
- `fast_hadamard_transform`, a CUDA extension, is a matrix product in the same file. Only the index calls it, which these two models do not have.
- `torch.distributed` is not replaced: the code runs in one process and never reaches it. The drafter is switched off by the code's own setting. The files use no Triton.

It is downloaded code: run it in a container without a network, by its sums. Python with torch 2.14.0, safetensors 0.8.0 and tqdm 4.67.1; with `MKL_CBWR=AVX2`,
`ATEN_CPU_CAPABILITY=avx2` and `OMP_NUM_THREADS=1` the files come out byte for byte. `--check --short --fault NAME` plants a wrong operator, which has to be named.
`test_tiny_deepseek4.py` holds the files against the checkpoints without torch.

`tiny_reference.py MODEL --check` compares instead of writing. With `--exchange` of two tensors or `--set` of a setting it has to end with 1: that shows that a reference sees
the fault. A server's tokens must equal the file's, and its last logits lie within a tolerance: two exchanged norms of a window layer of Gemma change no token, but logits by 0.1.

`tiny_gemma3_pictures.json` is the same for the tiny Gemma 3 with pictures among its tokens, by `tiny_pictures.py` (`--check` as below; torch 2.14.0, transformers 5.12.1): which
places of a picture see which, with a window longer than a picture and with one shorter. In a case without `encoder` a picture is a few rows of fixed numbers and no vision tower
runs; in one with it the whole class does.

**Gemma 3's tiny picture part** (`tiny_gemma3_picture.json`): the rows that the published code (`SiglipVisionModel`, `Gemma3MultiModalProjector`) makes of two made-up pictures,
by weights of the same rule. `tiny_picture_reference.py` writes it and with `--check` compares; torch 2.14.0 and transformers 5.12.1.

**DeepSeek-V2-Lite** (`deepseek_hf21_fp32.*`): made on CPU (`--device cpu --threads 48 --dtype float32
--max-new-tokens 32`, transformers 5.22.2, whose class has the gain on the attention scores, torch 2.14.0); fp32 16B needs about 64 GB. Its tokens equal the earlier
DeepSeek reference's (the eval spike's `hf21_fp32.json`, which predates the judge's fields) on 672 of 672 positions.
Its `weights_sha256` and `weights_index_sha256` were added after the run, from the lease kit's pins for the checkpoint
the H100 scenarios load (`tools/hardware/lease-kit/sums/DeepSeek-V2-Lite.sha256`, revision 604d5664, which
preflight-check.sh requires verified before a run); its `files_sha256` (config, generation config and tokenizer files;
the repository has no chat_template.jinja) come from the same pinned list. The CPU run recorded no hashes, so that it
read those same bytes is not shown; the greedy comparison on the GPU judges the tokens.

**Gemma 3 27B** (`gemma3_hf21_fp32.*`): made on CPU (`--device cpu --threads 64 --dtype float32 --max-new-tokens 32`,
transformers 5.22.2, torch 2.14.0). fp32 27B needs about 108 GB, more than one 80 GB GPU. Its `weights_sha256` and
`weights_index_sha256` were added after the run: the sha256 of each file of the checkpoint the MI210 Gemma scenario loads,
hashed in full on the MI210 cluster, equal to the ones `--hash-weights` recorded in `gemma3_long_fp32.json.gz`; its
`files_sha256` are the same checkpoint's config, generation config, tokenizer and chat template files. The CPU
run recorded no hashes, so that it read those same bytes is not shown; the greedy comparison on the GPU judges the
tokens.

**Llama 3.1 8B** (`llama31_hf21_fp32.*`): the checkpoint the MI210 deployments serve (`NousResearch/Meta-Llama-3.1-8B`,
the base model, revision and weight sha256s in the JSON; the same weights as the MI210 tripwire's conditioning run),
made on one MI210 (`--device cuda:0 --dtype float32 --hash-weights --max-new-tokens 32 --prompts-file prompts.txt`),
in the vLLM ROCm nightly image (vLLM 0.33.0rc1.dev806): transformers 5.22.0, torch 2.13.0+rocm10.0.0 (HIP 7.15), host
amdgpu driver 7.2.3. fp32 8B needs about 32 GB, so it fits one 64 GB MI210.

**Qwen3.6-35B-A3B-FP8** (`qwen36_hf21_fp8.*`): the official checkpoint (`Qwen/Qwen3.6-35B-A3B-FP8`, the revision and
every weight file's sha256 are in the JSON) run in its own format on one H100: block-FP8 weights (128x128 blocks)
through transformers' FineGrainedFP8 layers, which quantize activations dynamically per token and 128-wide group, and
bf16 everywhere else. The output head runs in float32 on the bf16 hidden state (`--head-dtype float32`), so margins,
top logits and bf16 picks come from float32 logits as the judge expects. Command, in a container with transformers
5.20.2, torch 2.14.0, accelerate and `kernels==0.17.2` (the FP8 matmuls are the `kernels-community/finegrained-fp8`
Triton kernels; `TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1` because the DeepGEMM build fetched for this torch rejects the
checkpoint's BF16 block scales (the deployed re-layout widens them to F32 exactly)):

    hf_reference.py --model-dir DIR --out qwen36_hf21_fp8.json --device-map cuda:0 --dtype bfloat16 \
        --head-dtype float32 --hash-weights --max-new-tokens 32 --prompts-file prompts.txt

**Qwen3.6-35B-A3B BF16** (`qwen36_hf21_bf16.*`): the official BF16 checkpoint (`Qwen/Qwen3.6-35B-A3B`, revision and
weight sha256s in the JSON) on two MI210s, split by accelerate (`--device-map auto --dtype bfloat16 --head-dtype float32
--hash-weights --max-new-tokens 32 --prompts-file prompts.txt`), in the same image and versions as the Llama reference.
The image has no `flash-linear-attention` or `causal_conv1d`, so the linear-attention layers run transformers' reference
PyTorch implementation (correct, slower). Its tokens are not the FP8 reference's: the weights differ, and the two first
disagree within 5 tokens on 8 of the 21 prompts.

**The same tokens in 32 bits** (`qwen36_hf21_words32.json.gz`): `word_scores.py` runs the same checkpoint in float32
after the 672 tokens of `qwen36_hf21_bf16.json` and keeps, for each, the 64 best tokens with their scores: how far a
served token stands below the best one without rounding. 6 of the 672 are not the best token in 32 bits; the farthest
stands 1.24 below it (prompt 12, token 24). Made on four MI210s (`--device-map auto`), in the image of the 16-bit
reference, whose SHA-256 its weight files were held to; two runs gave the same numbers bit for bit.

Qwen3.6 has genuine near-ties where Hugging Face disagrees with itself (prefill against incremental decode), so this
reference is a measurement, not a gate: read each mismatch together with its recorded margin.
