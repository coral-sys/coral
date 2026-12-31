#!/usr/bin/env python3
"""CPU test, without torch, of tiny_deepseek4_blocks_8.json and tiny_deepseek4_blocks_128.json: tiny_deepseek4_checkpoint.py still makes the checkpoints that they were made
from, and the files are whole: every case has its words and rows, and every layer its operators.

Run: python3 -m unittest coral/tests/hardware/bench/reference/test_tiny_deepseek4.py
"""

# bar-reads: coral/tests/hardware/bench/reference/tiny_deepseek4_blocks_8.json coral/tests/hardware/bench/reference/tiny_deepseek4_blocks_128.json coral/tests/hardware/bench/reference/tiny_deepseek4_checkpoint.py coral/std/models/configs/deepseek_v4_flash.config.json
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiny_deepseek4_checkpoint as checkpoint  # noqa: E402

KEPT = {model: json.loads((HERE / f"tiny_deepseek4_{model}.json").read_text()) for model in checkpoint.MODELS}
PROMPTS = {"blocks_8": [3, 7, 8, 9, 16, 17, 41], "blocks_128": [127, 128, 129, 260]}


class TinyDeepSeek4(unittest.TestCase):
    def test_the_files_are_of_the_checkpoints_that_are_made_today(self):
        for model, kept in KEPT.items():
            with self.subTest(model=model), tempfile.TemporaryDirectory() as d:
                self.assertEqual((kept["config"], kept["weights_sha256"], kept["tensors_sha256"]), checkpoint.write(Path(d), model))

    def test_an_exchanged_tensor_makes_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            _, digest, _ = checkpoint.write(Path(d), "blocks_8", ("layers.1.attn.compressor.wkv.weight", "layers.1.attn.compressor.wgate.weight"))
        self.assertNotEqual(digest, KEPT["blocks_8"]["weights_sha256"])

    def test_no_two_tensors_are_the_same(self):
        """But for scales of FP8 blocks: a tensor has as few as one of them, and each is one of three."""
        for model, kept in KEPT.items():
            shapes = checkpoint.shapes(kept["config"])
            few = {k for k, (_, shape) in shapes.items() if k.endswith(".scale") and math.prod(shape) < 40}
            digests = [v for k, v in kept["tensors_sha256"].items() if k not in few]
            self.assertEqual((len(kept["tensors_sha256"]), len(set(digests))), (len(shapes), len(digests)), model)

    def test_a_setting_that_the_configuration_lacks_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "has no q_lora_ranks"):
            checkpoint.config("blocks_8", {"q_lora_ranks": 1})

    def test_every_case_is_whole(self):
        for model, kept in KEPT.items():
            self.assertEqual([c["prompt"] for c in kept["cases"]], PROMPTS[model])
            for case in kept["cases"]:
                with self.subTest(model=model, prompt=case["prompt"]):
                    vocab = kept["config"]["vocab_size"]
                    self.assertEqual((case["run"], [len(case[k]) for k in ("tokens", "margins", "first", "last")]), ("wide", [64, 64, vocab, vocab]))
                    self.assertEqual([case[k].index(max(case[k])) for k in ("first", "last")], [case["tokens"][0], case["tokens"][-1]])

    def test_every_layer_has_its_operators(self):
        always = {"attn_mix", "attn_norm", "q_low", "q", "q_turned", "kv", "attended", "turned_back", "grouped", "attn", "attn_row", "ffn_mix", "gate_weights", "experts",
                  "shared", "ffn", "ffn_row"}
        for model, kept in KEPT.items():
            self.assertEqual(len(kept["operators"]), 1)
            for name, operators in kept["operators"].items():
                for layer, ratio in enumerate(kept["config"]["compress_ratios"][:3]):
                    have = {k.split(".")[1] for k in operators if k.startswith(f"{layer}.")}
                    self.assertLessEqual(always | ({"entries"} if ratio else set()), have, f"{model}, {name}, layer {layer}")
                self.assertTrue(all(math.isfinite(x) for v in operators.values() for x in v))


if __name__ == "__main__":
    unittest.main()
