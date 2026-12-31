#!/usr/bin/env python3
"""CPU test of the reference files' storage: a reference over 1 MB is committed gzip-compressed (`.json.gz`), never as
plain `.json`; every compressed reference reads back as a reference; refio's compressed form is deterministic. Every
served model's short-prompt reference records the checkpoint's weight sha256s, and the references of one checkpoint,
and the lease kit's pinned sums where it pins one, name the same weights. A reference with weight hashes also records its
config and tokenizer files, and the float32 scores kept for Qwen3.6 are for its reference's prompts and words.

Run: python3 -m unittest coral/tests/hardware/bench/reference/test_reference_files.py
"""

# bar-reads: coral/tests/hardware/bench/reference coral/tools/hardware/lease-kit/sums
import copy
import glob
import gzip
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refio  # noqa: E402


def unusable_hashed(directory):
    """The `*_hf21_*.json` references in `directory` that record weight hashes but do not name their checkpoint
    completely (refio.hash_errors refuses them, for example no files_sha256 for the config and tokenizer), each with
    why."""
    out = []
    for p in sorted(glob.glob(os.path.join(directory, "*_hf21_*.json"))):
        raw = open(p, "rb").read()
        if "weights_sha256" not in json.loads(raw):
            continue  # no weights hashes yet: not a hashed reference
        try:
            refio.hash_errors(raw)
        except ValueError as e:
            out.append(f"{os.path.basename(p)}: {e}")
    return out


# The references of one checkpoint (short and long prompts), and the lease kit's pinned sums of a checkpoint it pins by
# a sums file: each group must name the same weights.
SAME_WEIGHTS = (
    ("llama31_hf21_fp32.json", "llama31_long_fp32.json.gz"),
    ("gemma3_hf21_fp32.json", "gemma3_long_fp32.json.gz"),
    ("qwen36_hf21_bf16.json", "qwen36_long_bf16.json.gz"),
    ("deepseek_hf21_fp32.json", "../../../../tools/hardware/lease-kit/sums/DeepSeek-V2-Lite.sha256"),
)
# The short-prompt references of the served models, which must record their checkpoint's weights.
SERVED_REFERENCES = tuple(refio.SERVED_REFERENCE.values())


def weights_of(path):
    """The weights a file names, as {file: sha256} with model.safetensors.index.json's: a reference's weights_sha256
    and weights_index_sha256 (None when it records none), or a sha256sum list's *.safetensors and index lines."""
    if path.endswith(".sha256"):
        with open(path) as f:
            pairs = (ln.split() for ln in f if ln.strip())
            return {n: h for h, n in pairs if n.endswith(".safetensors") or n == "model.safetensors.index.json"}
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        ref = json.load(f)
    if not isinstance(ref.get("weights_sha256"), dict) or not ref["weights_sha256"]:
        return None
    return dict(ref["weights_sha256"], **{"model.safetensors.index.json": ref.get("weights_index_sha256")})


def weights_disagreements(directory, groups):
    """The groups of `groups` (paths relative to `directory`) whose files do not all name the same weights."""
    out = []
    for group in groups:
        seen = [weights_of(os.path.join(directory, p)) for p in group]
        if None in seen or any(w != seen[0] for w in seen[1:]):
            out.append(group)
    return out


def oversized_plain(directory):
    """The plain `*.json` references in `directory` larger than refio.LIMIT (they must be stored as .json.gz)."""
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(directory, "*.json"))
                  if os.path.getsize(p) > refio.LIMIT)


def word_scores_errors(words, ref):
    """What is wrong with a file of word_scores.py for the reference `ref`: another checkpoint, other prompts or words, a list of candidates that is not sorted, a word of
    the reference that its list does not hold."""
    out = [] if words["how"]["weights_index_sha256"] == ref["weights_index_sha256"] else ["another checkpoint"]
    pairs = [(c["prompt"], c["tokens"]) for c in ref["cases"]]
    if [(c["prompt"], c["tokens"]) for c in words["cases"]] != pairs or any(len(c["tokens"]) != len(c["top"]) for c in words["cases"]):
        return out + ["other prompts or words"]
    for i, c in enumerate(words["cases"]):
        for k, (word, top) in enumerate(zip(c["tokens"], c["top"])):
            if [v for _, v in top] != sorted((v for _, v in top), reverse=True):
                out.append(f"{i}/{k}: not sorted")
            if word not in [w for w, _ in top]:
                out.append(f"{i}/{k}: the word is not listed")
    return out


class ReferenceFiles(unittest.TestCase):
    def test_no_plain_reference_over_1_mb(self):
        self.assertEqual(oversized_plain(HERE), [],
                         "store these as .json.gz (refio.write_bytes, or hf_reference.py --out X.json.gz)")

    def test_control_a_plain_reference_over_1_mb_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, "big_long_fp32.json"), "w") as f:
                f.write(" " * (refio.LIMIT + 1))
            with open(os.path.join(t, "small_hf21_fp32.json"), "w") as f:
                f.write("{}")
            refio.write_bytes(os.path.join(t, "big2_long_fp32.json.gz"), b" " * (refio.LIMIT + 1))
            self.assertEqual(oversized_plain(t), ["big_long_fp32.json"])

    def test_a_hashed_reference_carries_its_config_and_tokenizer(self):
        # A reference with weights hashes must name its checkpoint completely.
        self.assertEqual(unusable_hashed(HERE), [], "rerun hf_reference.py --hash-weights (it records files_sha256)")

    def test_control_a_hashed_reference_without_files_sha256_is_named(self):
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, "x_hf21_fp32.json"), "w") as f:
                json.dump({"weights_sha256": {"m.safetensors": "1" * 64}}, f)
            with open(os.path.join(t, "y_hf21_fp32.json"), "w") as f:
                json.dump({"cases": []}, f)
            got = unusable_hashed(t)
            self.assertEqual(len(got), 1, got)
            self.assertIn("x_hf21_fp32.json: the reference records no files_sha256", got[0])

    def test_the_scores_in_32_bits_are_those_of_the_references_words(self):
        words = refio.read_json(os.path.join(HERE, "qwen36_hf21_words32.json.gz"))
        ref = refio.read_json(os.path.join(HERE, "qwen36_hf21_bf16.json"))
        self.assertEqual(word_scores_errors(words, ref), [])
        for plant, said in (
            (lambda w: w["how"].update(weights_index_sha256="0" * 64), "another checkpoint"),
            (lambda w: w["cases"][3]["tokens"].__setitem__(5, 1), "other prompts or words"),
            (lambda w: w["cases"][3]["top"].pop(), "other prompts or words"),
            (lambda w: w["cases"][3]["top"][5].reverse(), "3/5: not sorted"),
            (lambda w: w["cases"][3]["top"][5].__setitem__(0, [-1, 1e9]), "3/5: the word is not listed"),
        ):
            wrong = copy.deepcopy(words)
            plant(wrong)
            self.assertEqual(word_scores_errors(wrong, ref), [said])

    def test_every_served_reference_records_its_weights(self):
        self.assertEqual([r for r in SERVED_REFERENCES if weights_of(os.path.join(HERE, r)) is None], [],
                         "record the checkpoint's weights (hf_reference.py --hash-weights) on these references")
        self.assertEqual(weights_disagreements(HERE, SAME_WEIGHTS), [])

    def test_control_disagreeing_or_missing_weights_are_named(self):
        with tempfile.TemporaryDirectory() as t:
            def ref(name, w):
                with open(os.path.join(t, name), "w") as f:
                    json.dump(dict({"cases": []}, **({"weights_sha256": {"m.safetensors": w},
                                                       "weights_index_sha256": "i"} if w else {})), f)
            ref("a.json", "1")
            ref("b.json", "1")
            ref("c.json", "2")
            ref("none.json", None)
            with open(os.path.join(t, "pins.sha256"), "w") as f:
                f.write("1  m.safetensors\ni  model.safetensors.index.json\n9  config.json\n")
            groups = (("a.json", "b.json", "pins.sha256"), ("a.json", "c.json"), ("a.json", "none.json"))
            self.assertEqual(weights_disagreements(t, groups), list(groups[1:]))

    def test_every_compressed_reference_reads_back(self):
        found = glob.glob(os.path.join(HERE, "*.json.gz"))
        self.assertTrue(found)
        for p in found:
            d = refio.read_json(p)
            self.assertTrue(d["cases"], p)
            c = d["cases"][0]
            self.assertEqual(len(c["tokens"]), len(c["top"]), p)
            if d.get("how", {}).get("reference"):
                continue  # word_scores.py's: the words, and their .ids file, are those of the reference that it names
            ids = refio.ids_path(p)
            self.assertTrue(os.path.exists(ids), ids)
            with open(ids) as f:
                self.assertEqual(len(f.read().splitlines()), len(d["cases"]), ids)

    def test_compressed_form_is_deterministic_and_round_trips(self):
        obj = {"dtype": "float32", "cases": [{"prompt": [1, 2], "tokens": [3], "top": [[[3, 1.5]]]}]}
        with tempfile.TemporaryDirectory() as t:
            a, b = os.path.join(t, "a.json.gz"), os.path.join(t, "b.json.gz")
            refio.write_json(a, obj)
            refio.write_json(b, obj)
            with open(a, "rb") as fa, open(b, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())
            self.assertEqual(refio.read_json(a), obj)
            self.assertEqual(refio.read_bytes(a), json.dumps(obj, indent=1).encode())
            self.assertEqual(refio.ids_path(a), os.path.join(t, "a.ids"))
            self.assertEqual(refio.ids_path(os.path.join(t, "x.json")), os.path.join(t, "x.ids"))



class Route(unittest.TestCase):
    """hf_reference.py keeps its command line in the reference ("argv"): every flag, file paths by base name only (no
    host path in a committed file). Its route_argv is pure; read from the source here, since the script imports torch."""

    def test_route_argv_keeps_flags_and_drops_host_paths(self):
        import ast
        with open(os.path.join(HERE, "hf_reference.py")) as f:
            tree = ast.parse(f.read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "route_argv")
        ns = {"os": os}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "hf_reference.py", "exec"), ns)
        got = ns["route_argv"](["--model-dir", "/data/models/Qwen3.6-35B-A3B-FP8/", "--out", "/tmp/x/qwen36_long_fp8.json.gz",
                                "--dtype", "auto", "--long-prompt", "3000", "--record", "image=reg/img:tag"])
        self.assertEqual(got, ["--model-dir", "Qwen3.6-35B-A3B-FP8", "--out", "qwen36_long_fp8.json.gz", "--dtype", "auto",
                               "--long-prompt", "3000", "--record", "image=reg/img:tag"])
        self.assertFalse(any(w.startswith("/") for w in got), "no host path")


if __name__ == "__main__":
    unittest.main()
