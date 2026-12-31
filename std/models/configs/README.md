# The settings of the models

What the tests build a model's reference graph from. No server reads a file of this folder: it reads the `config.json` of the checkpoint that it is started with.

## Written by us

Each of these holds the published settings that Coral reads, and no other key of the publisher's file. The numbers are facts about the model, read off the page named here. The choice of keys and their order are ours, and so is
the file: it is no copy of the publisher's `config.json`, and it does not run a checkpoint. A test in each model's crate adds the other keys with made-up values and gets the same model.

| File | Settings of | Read off (Hugging Face, revision) |
| --- | --- | --- |
| `llama31_8b.config.json` | Llama 3.1 8B | NousResearch/Meta-Llama-3.1-8B, `1f47e50cdbe801ad8a5174156ec3a0655108fb9f` |
| `llama31_8b_eagle3.config.json` | the same, and a drafter for it | also nebius/EAGLE3-Llama-3.1-8B-Instruct, `debc7c5b3743475f52d5526facc19917d653d5d4` |
| `qwen36_35b_a3b.config.json` | Qwen3.6-35B-A3B | Qwen/Qwen3.6-35B-A3B, `345d467b117d1fd5eda9b879a5988de9ae5f47a7` |
| `gemma3_27b.config.json` | Gemma 3 27B | unsloth/gemma-3-27b-it, `7a5a3053dbd5d1d58e48159e87b9df2fc545a49a` |
| `deepseek_v2_lite.config.json` | DeepSeek-V2-Lite | deepseek-ai/DeepSeek-V2-Lite, `604d5664dddd88a0433dbae533b7fe9472482de0` |
| `eagle_deepseek_v2_lite.config.json` | a drafter for DeepSeek-V2-Lite-Chat | Momorami/EAGLE-DeepSeek-V2-Lite-Chat-v2, `14ca7759e1ae4e7cd436e0b2f4ce36c0f7a5b8ca` |
| `deepseek_v2_lite_eagle.config.json` | the two above in one file | both |

The models themselves are not here. Whoever fetches one takes it under its publisher's licence.

## Taken from others

`UPSTREAM.toml` lists them with their source and licence: the settings of Qwen3.6-35B-A3B's FP8 checkpoint (Apache-2.0, Copyright 2026 Alibaba Cloud), and those of DeepSeek-V4-Flash with its chat template (MIT; the notice is
`deepseek_v4_flash.LICENSE`).
