#!/usr/bin/env python3
"""The README's speed picture and the page that it is drawn from.

Run: python3 -m unittest coral/tests/hardware/bench/repro/lib/test_readme_picture.py
"""
# bar-reads: coral/docs/performance-curves.md coral/docs/assets/pareto.svg
import os
import re
import sys
import unittest

LIB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LIB)
import readme_picture as drawing  # noqa: E402

PAGE, PICTURE = (drawing.DOCS / "performance-curves.md").read_text(), (drawing.DOCS / "assets/pareto.svg").read_text()
LLAMA = "Llama 3.1 8B"


def panels(picture):
    return re.split(r'(?=<g transform="translate\(\d+,\d+\)"><rect x="0" y="0" width="290")', picture)


def with_row(server, users, column, value):
    """The page with one number of Llama's table of plain speeds changed."""
    head, part = PAGE.split("\n## Llama 3.1 8B Instruct, 2 MI210s\n")
    lines = part.splitlines(keepends=True)
    names = next([c.strip() for c in line.strip().strip("|").split("|")] for line in lines if drawing.TOKENS in line)
    at = [i for i, line in enumerate(lines) if line.startswith("| %s | %d |" % (server, users))][0]
    cells = lines[at].split("|")
    cells[names.index(column) + 1] = " %s " % value
    return head + "\n## Llama 3.1 8B Instruct, 2 MI210s\n" + "".join(lines[:at] + ["|".join(cells)] + lines[at + 1:])


class Picture(unittest.TestCase):
    def test_the_picture_is_the_pages(self):
        """After a change of the page's tables: python3 coral/tests/hardware/bench/repro/lib/readme_picture.py"""
        new, changed = drawing.picture_of(PAGE, PICTURE)
        self.assertEqual(changed, [], "readme_picture.py redraws these panels")
        self.assertEqual(new, PICTURE)

    def test_one_number_moves_one_panel(self):
        for column, value in (("tokens/s, one user", "26.0"), (drawing.TOKENS, "81.9")):
            new, changed = drawing.picture_of(with_row("Coral, verified", 8, column, value), PICTURE)
            self.assertEqual(changed, [LLAMA])
            before, after = panels(PICTURE), panels(new)
            self.assertEqual([i for i, (a, b) in enumerate(zip(before, after)) if a != b], [4], "the H100 panels and the other two are the same bytes")
            theirs = re.compile('<[^>]*%s[^>]*>' % drawing.VLLM)
            self.assertEqual(theirs.findall(before[4]), theirs.findall(after[4]), "vLLM's points stay")

    def test_answers_that_were_not_scored(self):
        """The panel says nothing of accuracy then, nor where a difference was found, and says its words again once the page has the verdict."""
        said, unsaid, none = "Answers scored against the reference model", "Answers were not scored against the reference model", "no difference between the servers was found"
        corner = lambda picture: re.search(r'<text x="278" y="240"[^>]*>([^<]*)<', panels(picture)[4])[1]  # noqa: E731
        head, part = PAGE.split("\n## Llama 3.1 8B Instruct, 2 MI210s\n")
        part, rest = (part.split("\n## ", 1) + [None])[:2]
        rest = "" if rest is None else "\n## " + rest
        for words, found, word in ((unsaid, none, ""), (said + ", the farthest 0.24 and 0.39", none, drawing.VERDICT), (said + ", 0.39 the farthest. Elsewhere", none, ""),
                                   (said + " (29 December build)", none, ""), (said, "a difference between the servers was found", ""), (said, none, drawing.VERDICT)):
            here = part.replace(said, words, 1).replace(unsaid, words, 1).replace(none, found)
            page = head + "\n## Llama 3.1 8B Instruct, 2 MI210s\n" + here + rest
            self.assertEqual(corner(drawing.picture_of(page, drawing.picture_of(page, PICTURE)[0])[0]), word)
        page = head + "\n## Llama 3.1 8B Instruct, 2 MI210s\n" + part.replace(said, "Answers").replace(unsaid, "Answers") + rest
        with self.assertRaisesRegex(drawing.Fault, "NOT SAID"):
            drawing.picture_of(page, PICTURE)

    def test_a_page_that_is_not_drawn(self):
        for page, fault in ((with_row("vLLM", 8, drawing.TOKENS, "55.0"), "vLLM MOVED"), (with_row("Coral, verified", 1, "tokens/s, one user", "400.0"), "OUTSIDE THE AXES"),
                            (with_row("Coral, verified", 32, drawing.TOKENS, "60.0"), "ANOTHER RANGE"), (PAGE.replace("**Work per GPU**", "**Work**"), "NO RANGE"), (PAGE.replace("**With images", "**Images"), "NO RANGE"),
                            (PAGE.replace(drawing.TOKENS, "tokens"), "NO TABLE"), (PAGE.replace("\n## Llama 3.1 8B Instruct, 2 MI210s\n", "\n## Llama\n"), "NO TABLE")):
            with self.assertRaisesRegex(drawing.Fault, fault):
                drawing.picture_of(page, PICTURE)
        with self.assertRaisesRegex(drawing.Fault, "NO PANEL"):
            drawing.picture_of(PAGE, PICTURE.replace(LLAMA, "Llama"))


if __name__ == "__main__":
    unittest.main()
