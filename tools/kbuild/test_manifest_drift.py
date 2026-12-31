"""Controls for manifest_drift.py: only added abi lines and Triton compiler lines gaining their math options are
allowed drift; anything else counts (planted: a changed code-sha256, an unpaired compiler line)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest_drift as md  # noqa: E402

OLD = 'provenance compiler triton 3.8.0 warps 4 stages 3 line-info off'
HEAD = 'diff --git a/m b/m\n--- a/m\n+++ b/m\n@@ -1 +1 @@\n'


class Drift(unittest.TestCase):
    def test_abi_and_math_options_are_allowed(self):
        d = HEAD + f'-{OLD}\n+{OLD} ftz on fp-fusion on\n+abi 0 8\n+abi 8 8\n'
        self.assertEqual(md.other_lines(d), 0)

    def test_planted_digest_change_counts(self):
        d = HEAD + '-code-sha256 ' + 'a' * 64 + '\n+code-sha256 ' + 'b' * 64 + '\n'
        self.assertEqual(md.other_lines(d), 2)

    def test_unpaired_or_changed_compiler_line_counts(self):
        self.assertEqual(md.other_lines(HEAD + f'+{OLD} ftz on fp-fusion on\n'), 1)
        d = HEAD + f'-{OLD}\n+provenance compiler triton 3.8.0 warps 8 stages 3 line-info off ftz on fp-fusion on\n'
        self.assertEqual(md.other_lines(d), 2)


if __name__ == '__main__':
    unittest.main()
