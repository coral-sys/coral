"""Every pinned kernel of the part `picture_readings` keeps the rule of `tpubuild/transfers.py` (`pinned_parts.py`): the attention in a step that holds pictures."""
import pathlib
import types
import unittest
from unittest import mock

from kernels.attention import kernel as attention
from tests.pinned_parts import KERNELS, Part, of_part
from tpubuild.transfers import Race, follow


class PictureReadings(Part, unittest.TestCase):
    part = "picture_readings"

    def test_waits_left_out_of_the_pass_of_pictures(self):
        """Planted: each wait of the body left out where rows see to their picture's end, so in the third pass alone. The steps of text do not show it, those with pictures do."""
        kernel = KERNELS[of_part(self.part)[0]]
        steps = kernel.steps()
        pictures = [step for step in steps if "picture" in step[0]]
        text = [step for step in steps if "picture" not in step[0]][:2]
        self.assertTrue(pictures and text)
        of_pictures = "case == RpaCase.MIXED and not use_causal_mask"  # the pass of running rows sets the mask's switch too
        source = pathlib.Path(attention.upstream.__file__).read_text()
        for call, why in {
            "wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)": "d. the body reads a slot whose load",
            "offset, update_sz = wait_fetch_bkv(seq_idx, bkv_idx,": "d. the body reads a slot whose load",
            "wait_send_bo(bo_sem_idx)\n": "d. the body writes a slot whose store",
            "wait_send_bo(bo_sem_idx=i)": "c. a transfer that nobody waited for",
        }.items():
            with self.subTest(call.strip()):
                (line,) = [n for n, text_ in enumerate(source.splitlines(keepends=True)) if call in text_ and not text_.lstrip().startswith("def ")]
                lines = source.splitlines(keepends=True)
                indent = lines[line][: len(lines[line]) - len(lines[line].lstrip())]
                if call.startswith("offset"):  # it also says how much would be stored, and here nothing is
                    lines[line] = f"{indent}offset, update_sz = (0, 0) if {of_pictures} else wait_fetch_bkv(seq_idx, bkv_idx,\n"
                else:
                    lines[line] = f"{indent}if not ({of_pictures}):\n    {lines[line]}"
                changed = types.ModuleType("attention_with_a_wait_too_few")
                exec(compile("".join(lines), changed.__name__, "exec"), changed.__dict__)
                with mock.patch.object(attention, "upstream", changed):
                    follow(kernel.name, kernel.function, text, kernel.generation)
                    with self.assertRaisesRegex(Race, why) as told:
                        follow(kernel.name, kernel.function, pictures, kernel.generation)
                print(f"planted, {call.strip()} left out of the pass of pictures: {told.exception}")


if __name__ == "__main__":
    unittest.main()
