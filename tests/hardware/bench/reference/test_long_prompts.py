#!/usr/bin/env python3
"""CPU test of long_prompts.py with a stand-in tokenizer (one id per word, a space or newline its own id): a prompt is
exactly the asked length, starts with the special tokens, ends with the tail, holds every note once in order with the
first far from the end, is the same for the same seed and differs for another; too short a length is refused.

Run: python3 -m unittest coral/tests/hardware/bench/reference/test_long_prompts.py
"""

# bar-reads: coral/tests/hardware/bench/reference
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_prompts  # noqa: E402

VOCAB = {}


def encode(text):
    return [VOCAB.setdefault(w, len(VOCAB) + 10) for w in re.findall(r"\S+|\s", text)]


def decode(ids):
    inv = {v: k for k, v in VOCAB.items()}
    return "".join(inv[i] for i in ids)


SPECIALS = [1]


class LongPrompts(unittest.TestCase):
    def test_rng_is_splitmix64(self):
        # splitmix64's published first outputs for seed 0 (Vigna's reference implementation).
        r = long_prompts.Rng(0)
        self.assertEqual([r.next() for _ in range(3)],
                         [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F])

    def test_exact_length_notes_in_order_and_far(self):
        for n in (4096, 30000):
            ids, offsets = long_prompts.build(encode, SPECIALS, n, 7)
            self.assertEqual(len(ids), n)
            self.assertEqual(ids[:1], SPECIALS)
            self.assertEqual(ids[-len(encode(long_prompts.TAIL)):], encode(long_prompts.TAIL))
            text = decode(ids[1:])
            notes = long_prompts.needles(7)
            self.assertEqual(len(offsets), long_prompts.NEEDLES)
            self.assertEqual(offsets, sorted(offsets))
            for (name, code), at in zip(notes, offsets):
                line = long_prompts.needle_line(name, code)
                self.assertEqual(text.count(line), 1, line)
                self.assertEqual(decode(ids[at:at + len(encode(line))]), line)
            # Evenly spread: the first note in the first 1/32 of the prompt, the last in the final 1/32.
            self.assertLess(offsets[0], n / 32 + 64)
            self.assertGreater(offsets[-1], n - n / 32 - 128)

    def test_names_distinct_codes_six_digits(self):
        notes = long_prompts.needles(120000)
        self.assertEqual(len({nm for nm, _ in notes}), len(notes))
        self.assertTrue(all(re.fullmatch(r"[1-9]\d{5}", c) for _, c in notes))

    def test_seeded(self):
        a = long_prompts.build(encode, SPECIALS, 8192, 1)
        self.assertEqual(a, long_prompts.build(encode, SPECIALS, 8192, 1))
        b = long_prompts.build(encode, SPECIALS, 8192, 2)
        self.assertNotEqual(a[0], b[0])
        self.assertNotEqual(long_prompts.needles(1), long_prompts.needles(2))

    def test_too_short_is_refused(self):
        with self.assertRaises(ValueError):
            long_prompts.build(encode, SPECIALS, 1000, 1)

    def test_parse_case(self):
        self.assertEqual(long_prompts.parse_case("32000"), (32000, 32000))
        self.assertEqual(long_prompts.parse_case("32000:5"), (32000, 5))


if __name__ == "__main__":
    unittest.main()
