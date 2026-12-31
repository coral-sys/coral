#!/usr/bin/env python3
"""CPU test, without torch, of the tiny models' references (tiny_<model>.json): tiny_checkpoint.py still makes the checkpoint that each was made from, the same bytes
at every run and other numbers for an exchanged tensor; and each file's words lead the next best by more than tiny_reference.py says.

Run: python3 -m unittest coral/tests/hardware/bench/reference/test_tiny_reference.py
"""

# bar-reads: coral/tests/hardware/bench/reference coral/std/models/configs
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiny_checkpoint  # noqa: E402

WORDS = {"gemma3_window": 1, "eagle_deepseek": 5}  # The other models have 12 behind each prompt.
FILES = {m: HERE / f"tiny_{m}.json" for m in tiny_checkpoint.MODELS}


def made(model, *change):
    """config.json, the bytes of the weights, and the SHA-256 of the numbers."""
    with tempfile.TemporaryDirectory() as d:
        _, digest = tiny_checkpoint.write(model, Path(d), *change)
        return json.loads((Path(d) / "config.json").read_text()), (Path(d) / "model.safetensors").read_bytes(), digest


class TinyReferences(unittest.TestCase):
    def test_a_reference_is_of_the_checkpoint_that_is_made_today(self):
        for model, file in FILES.items():
            with self.subTest(model=model):
                kept = json.loads(file.read_text())
                config, weights, digest = made(model)
                self.assertEqual((kept["config"], kept["weights_sha256"]), (config, digest))
                self.assertEqual(weights, made(model)[1])

    def test_an_exchanged_tensor_is_another_checkpoint(self):
        norms = [f"model.layers.{layer}.input_layernorm.weight" for layer in (0, 1)]
        self.assertNotEqual(made("deepseek", norms)[2], made("deepseek")[2])

    def test_a_setting_that_the_configuration_lacks_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "has no rope_thetas"):
            made("deepseek", None, {"rope_thetas": 1})

    def test_every_word_leads_and_every_row_is_whole(self):
        for model, file in FILES.items():
            kept = json.loads(file.read_text())
            text, many = kept["config"].get("text_config", kept["config"]), WORDS.get(model, 12)
            for case in kept["cases"]:
                with self.subTest(model=model, prompt=case["prompt"]):
                    self.assertEqual((len(case["tokens"]), len(case["margins"]), len(case["last"])), (many, many, text["vocab_size"]))
                    self.assertGreater(min(case["margins"]), 0.05)
                    self.assertEqual(case["last"].index(max(case["last"])), case["tokens"][-1])


if __name__ == "__main__":
    unittest.main()
