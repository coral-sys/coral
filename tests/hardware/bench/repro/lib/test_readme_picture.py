#!/usr/bin/env python3
"""The README's speed picture and the numbers that it is drawn from.

Run: python3 -m unittest coral/tests/hardware/bench/repro/lib/test_readme_picture.py
"""
# bar-reads: coral/tests/hardware/bench/repro/lib/readme_picture.json coral/docs/assets/pareto.svg
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
import readme_picture as drawing  # noqa: E402

DATA, PICTURE = json.loads(drawing.DATA.read_text()), drawing.PICTURE.read_text()
LLAMA = "Llama 3.1 8B"


def panels(picture):
    return re.split(r'(?=<g transform="translate\(\d+,\d+\)"><rect x="0" y="0" width="290")', picture)


def with_number(server, users, column, value):
    """The data with one of Llama's speeds changed."""
    data = copy.deepcopy(DATA)
    data[LLAMA][server][column][drawing.USERS.index(users)] = value
    return data


def with_word(key, value):
    """The data with one other entry of Llama's changed; None takes it out."""
    data = copy.deepcopy(DATA)
    data[LLAMA][key] = value
    if value is None:
        del data[LLAMA][key]
    return data


class Picture(unittest.TestCase):
    def test_the_picture_has_the_datas_numbers(self):
        """After a change of the data: python3 coral/tests/hardware/bench/repro/lib/readme_picture.py"""
        new, changed = drawing.picture_of(DATA, PICTURE)
        self.assertEqual(changed, [], "readme_picture.py redraws these panels")
        self.assertEqual(new, PICTURE)
        self.assertEqual(list(DATA), [LLAMA, "Gemma 3 27B Text", "Gemma 3 27B Images"])

    def test_one_number_moves_one_panel(self):
        for column, value in ((drawing.SPEED, 26.0), (drawing.TOKENS, 81.9)):
            new, changed = drawing.picture_of(with_number("Coral", 8, column, value), PICTURE)
            self.assertEqual(changed, [LLAMA])
            before, after = panels(PICTURE), panels(new)
            self.assertEqual([i for i, (a, b) in enumerate(zip(before, after)) if a != b], [4], "the H100 panels and the other two are the same bytes")
            theirs = re.compile('<[^>]*%s[^>]*>' % drawing.VLLM)
            self.assertEqual(theirs.findall(before[4]), theirs.findall(after[4]), "vLLM's points stay")

    def test_answers_that_were_not_scored(self):
        """The panel says nothing of accuracy then, and says its words again once the data has them."""
        corner = lambda picture: re.search(r'<text x="278" y="240"[^>]*>([^<]*)<', panels(picture)[4])[1]  # noqa: E731
        without = drawing.picture_of(with_word(drawing.SCORED, False), PICTURE)[0]
        self.assertEqual((corner(PICTURE), corner(without)), (drawing.VERDICT, ""))
        self.assertEqual(drawing.picture_of(DATA, without)[0], PICTURE)

    def test_data_that_is_not_drawn(self):
        short = copy.deepcopy(DATA)
        short[LLAMA]["Coral"][drawing.TOKENS].pop()
        for data, fault in ((with_number("vLLM", 8, drawing.TOKENS, 55.0), "vLLM MOVED"), (with_number("Coral", 1, drawing.SPEED, 400.0), "OUTSIDE THE AXES"),
                            (with_number("Coral", 32, drawing.TOKENS, 60.0), "ANOTHER RANGE"), (with_word(drawing.RANGE, [1.56, 1.8]), "ANOTHER RANGE"),
                            (with_word(drawing.RANGE, None), "NO DATA"), (with_word(drawing.SCORED, None), "NO DATA"), (with_word(drawing.SCORED, "yes"), "NO DATA"),
                            (with_word("Coral", None), "NO DATA"), (with_word("users", [1, 2, 8, 12, 24, 32]), "NO DATA"), (with_number("Coral", 8, drawing.SPEED, None), "NO DATA"),
                            (short, "NO DATA"), ({}, "NO DATA")):
            with self.assertRaisesRegex(drawing.Fault, fault):
                drawing.picture_of(data, PICTURE)
        with self.assertRaisesRegex(drawing.Fault, "NO PANEL"):
            drawing.picture_of(DATA, PICTURE.replace(LLAMA, "Llama"))

    def test_the_program(self):
        """--check writes nothing and is red for a stale picture; without it the picture is redrawn."""
        with tempfile.TemporaryDirectory() as d:
            data, picture = os.path.join(d, "data.json"), os.path.join(d, "picture.svg")
            with open(data, "w") as f:
                json.dump(with_number("Coral", 8, drawing.SPEED, 26.0), f)
            with open(picture, "w") as f:
                f.write(PICTURE)
            run = lambda *more: subprocess.run([sys.executable, drawing.__file__, "--data", data, "--picture", picture, *more], capture_output=True, text=True)  # noqa: E731
            stale = run("--check")
            self.assertEqual((stale.returncode, stale.stderr.split(":")[:2]), (1, ["STALE", " " + LLAMA]))
            with open(picture) as f:
                self.assertEqual(f.read(), PICTURE)
            self.assertEqual((run().returncode, run("--check").returncode), (0, 0))


if __name__ == "__main__":
    unittest.main()
