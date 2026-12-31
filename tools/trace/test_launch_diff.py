#!/usr/bin/env python3
"""CPU test of launch_diff.py on made-up recordings: each planted difference between two servers (a template number, a
launch grid, a launch left out, a fold of one kernel's work into another) is found and named, and two equal servers
show none."""

from __future__ import annotations

import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import launch_diff as ld  # noqa: E402

T0 = 1_798_320_000 * 10**9
LAYERS = 20
SUM = "vllm::moe::moe_sum_vec_kernel<c10::BFloat16, int, 8, false>"
RULE = "fused_recurrent_gated_delta_rule_packed_decode_kernel"
GATED = "_fused_gdn_gated_rms_norm_kernel"
ACT = "vllm::act_and_mul_kernel<c10::BFloat16>"
WIDE, NARROW = "nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_TNT", "nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coopB_TNN"
NORM = "kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel_object_at__tensorptrbf16"


def layer(n: int) -> list[list]:
    """One layer: a recurrent block and an experts' block. A launch: name, us, rows of the grid, stream."""
    return [[NORM, 2, 8, 7], [WIDE, 10, 8, 7], ["_causal_conv1d_update_kernel", 3, 8, 7], [RULE, 10, 8, 7],
            [GATED, 4, 8, 7], [NORM, 2, 8, 7], ["fused_moe_kernel", 50, 8, 7], [ACT, 2, 8, 7],
            ["fused_moe_kernel", 40, 8, 7], [SUM, 3, 8, 7]]


def step(change=lambda n, ls: ls) -> list[list]:
    """A whole step; `change` gets each layer's number and launches and gives the launches that run."""
    return [["embed_gather", 2, 8, 7]] + [x for n in range(LAYERS) for x in change(n, layer(n))] + [
        [NORM, 2, 8, 7], [WIDE, 30, 8, 7], ["sample_kernel", 5, 8, 7]]


def swap(old: str, new: list | None, only: int | None = None):
    """A change: launch `old` becomes `new` (None: it is left out), in every layer or in layer `only` alone."""
    def change(n: int, ls: list[list]) -> list[list]:
        return [new if x[0] == old else x for x in ls if new or x[0] != old] if only in (None, n) else ls
    return change


class Recording:
    """A folder as the recorder leaves it: 5 word steps with 8 chats, and one prompt of 100 words in two rounds."""

    def __init__(self, root: Path, grids: bool = True):
        self.root, self.grids = root, grids

    def side(self, name: str, word: list[list], prompts: list[list[list]] = (), tail: str = "") -> None:
        srv, s1 = self.root / f"{name}.srv", self.root / f"{name}.s1"
        srv.mkdir(parents=True)
        s1.mkdir()
        ids: dict[str, int] = {}
        out, recs, t = ["Z 0 0"], [], T0
        first = [[ld.THEIR_FIRST, 1, 1, 7]] if name == "vllm" else []

        def run(launches: list[list], corr: int, words: int) -> None:
            nonlocal t
            # A record may be made while the step before still runs: here 2 ms ahead, most of a step.
            recs.append(f"{(t - 2_000_000) / 1e9:.6f} REC {corr} 0 " + (f"0:0:{words}" if words else " ".join(f"{i}:w:1" for i in range(8))))
            ends: dict[int, int] = {}
            for x in ([["_prepare_prefill_inputs", 1, 1, 7]] if words and name == "vllm" else []) + first + launches:
                nm, us, rows, stream, *at = x
                if nm not in ids:
                    ids[nm] = len(ids)
                    out.append(f"N {ids[nm]} {nm}")
                start = max([t, *ends.values()]) if not at else max(ends.values()) - at[0] * 1000
                ends[stream] = start + round(us * 1000)
                grid = f" {rows} 32 1 32 1 1" if self.grids else ""
                out.append(f"K {start} {ends[stream]} 0 {stream} 0 {corr} {ids[nm]}{grid}")
            t = max(ends.values()) + 50_000
        begin = t
        for i in range(5):
            run(word, 100 + i, 0)
        (s1 / "users").write_text(f"8 1 {(begin - 1000) / 1e9:.9f} {t / 1e9:.9f}\n")
        asked = []
        for r in range(2 if prompts else 0):
            t += 10**7
            begin = t
            for i, p in enumerate(prompts):
                run(p, 200 + 10 * r + i, 90 if i == 0 else 10)
            asked.append(f"p100 100 {r} 0 {begin / 1e9:.9f} {t / 1e9:.9f} {t / 1e9:.9f}")
        (s1 / "prompts.tsv").write_text("\n".join(asked) + "\n")
        t += 10**7
        run(word, 900, 0)
        (srv / "k.1").write_text("\n".join(out) + "\n" + tail)
        (srv / "ours.log").write_text("\n".join(recs) + "\n")
        (srv / "line.txt").write_text('vllm serve m --compilation-config {"cudagraph_capture_sizes":[1,64,128]}\n')


class LaunchDiff(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.runs = 0

    def table(self, ours, theirs, shape="word:8", grids=True, **more) -> str:
        self.runs += 1
        r = Recording(self.dir / str(self.runs), grids)
        r.side("ours", ours, **more)
        r.side("vllm", theirs, **more)
        return ld.compare(r.root, r.root, ld.Shape.of(shape))

    def lines(self, text: str, but: tuple = ("the same", "same name and grid")) -> list[str]:
        """The table's lines whose state is none of `but`, from their state on, without vLLM's own first kernel."""
        found = re.findall(r"^ *[-+][\d.]+ +[\d.]+ +[\d.]+ +\d+\|\d+ +\S+  (.*)$", text, re.M)
        self.assertGreater(len(found), 5, text)
        return [x for x in found if not x.startswith(but) and ld.THEIR_FIRST not in x]

    def test_two_equal_servers_show_no_difference(self):
        text = self.table(step(), step())
        self.assertEqual([x for x in self.lines(text) if not x.startswith("same name and grid (its name gives no build)")],
                         [], text)
        self.assertNotIn("DO NOT FOLLOW ALIKE", text)
        self.assertIn("5 of 5 steps alike", text)

    def test_a_changed_template_number_is_named(self):
        text = self.table(step(swap(SUM, [SUM.replace("8", "9"), 3, 8, 7])), step())
        line, = self.lines(text)
        self.assertTrue(line.startswith("another build (#3 9|8): vllm::moe::moe_sum_vec_kernel"), line)

    def test_another_instance_of_the_librarys_product_is_named(self):
        text = self.table(step(swap(WIDE, [NARROW, 10, 8, 7])), step())
        line, = self.lines(text)
        self.assertTrue(line.startswith("another build (#3 192x192|256x128, #5 2x1|1x2, #6 v|h, #8 coopB|coopA, #9 TNN|TNT)"), line)

    def test_a_changed_grid_is_named_and_the_loss_stands_on_top(self):
        text = self.table(step(swap(GATED, [GATED, 9, 8, 7])), step(swap(GATED, [GATED, 4, 2, 7])))
        line, = self.lines(text)
        self.assertEqual(line, f"another launch grid: {GATED}  grid 8,32,1/32,1,1|2,32,1/32,1,1")
        top = text.split("largest loss on top\n")[1].splitlines()[0]
        self.assertEqual(top.split(None, 3), ["+0.100", "0.180", "0.080", "gated norm"])

    def test_a_launch_left_out_in_one_layer_is_found_there(self):
        for ours, theirs, who in ((swap(ACT, None, 6), None, "theirs"), (None, swap(ACT, None, 6), "ours")):
            text = self.table(*(step(c) if c else step() for c in (ours, theirs)))
            line, = self.lines(text)
            self.assertEqual(line, f"{who} alone: {ACT}  grid 8,32,1/32,1,1  in block 7 of its kind")

    def test_a_left_out_twin_does_not_shift_its_neighbours(self):
        """The first of a layer's two routed products is gone, and in another layer the act behind it too: the second
        still meets the second, which has a grid of its own."""
        gone = lambda n, ls: [x for i, x in enumerate(ls) if (n, i) not in ((3, 6), (5, 6), (5, 7))]
        mark = lambda n, ls: [[x[0], x[1], 4 if i == 8 else x[2], x[3]] for i, x in enumerate(ls)]
        text = self.table(step(lambda n, ls: gone(n, mark(n, ls))), step(mark))
        self.assertEqual(self.lines(text), [
            "theirs alone: fused_moe_kernel  grid 8,32,1/32,1,1  in block 4, 6 of its kind",
            f"theirs alone: {ACT}  grid 8,32,1/32,1,1  in block 6 of its kind"][::-1])

    def test_without_grids_no_line_says_the_same(self):
        for grids in ((False, False), (True, False)):
            a, b = (Recording(self.dir / f"g{grids}{i}", g) for i, g in enumerate(grids))
            a.side("ours", step())
            b.side("vllm", step())
            text = ld.compare(a.root, b.root, ld.Shape.of("word:8"))
            self.assertEqual(self.lines(text, but=("same build (grid not", "same name (grid not")), [], text)
            self.assertIn(f"same name (grid not recorded): {GATED}", text)
            self.assertIn("same build (grid not recorded): vllm::moe", text)

    def test_shared_experts_inside_the_routed_product_are_one_group_with_those_apart(self):
        apart = lambda n, ls: ls[:6] + [[WIDE, 15, 8, 7], [ACT, 1, 8, 7], [WIDE, 15, 8, 7]] + ls[6:]
        inside = lambda n, ls: [[x[0], x[1] + 10, *x[2:]] if x[0] == "fused_moe_kernel" else x for x in ls]
        text = self.table(step(inside), step(apart))
        self.assertRegex(text, r"-0\.220 +2\.300 +2\.520  experts' block, all of it")
        act = next(x for x in text.splitlines() if ACT in x and "the same" in x)
        self.assertEqual(act.split()[3:5], ["20|20", "2.0|2.0"], "the routed product's act meets its like, not the shared experts'")

    def test_a_kernel_whose_name_gives_no_build_is_never_called_the_same(self):
        text = self.table(step(), step())
        self.assertIn(f"same name and grid (its name gives no build): {GATED}", text)
        self.assertNotRegex(text, rf"the same: ({GATED}|{RULE}|fused_moe_kernel)")

    def test_a_grid_of_zeros_is_none(self):
        zeros = lambda n, ls: [[x[0], x[1], 0, x[3]] if x[0] == SUM else x for x in ls]
        text = self.table(step(zeros), step(zeros))
        line, = self.lines(text)
        self.assertEqual(line, f"same build (grid not recorded): {SUM}")
        self.assertIn("without a recorded grid: 20 of ours, 20 of theirs", text)

    def test_a_kernel_without_a_length_takes_no_time_from_the_others(self):
        k = lambda s, e: ld.Kernel(s, e, 7, 1, "k", None)
        self.assertEqual(ld.card_ns([k(100, 100), k(1000, 1010)]), [0.0, 10.0])
        self.assertEqual(ld.card_ns([k(100, 90), k(1000, 1010), k(1000, 1010)]), [0.0, 5.0, 5.0])
        text = self.table(step(lambda n, ls: [["empty_kernel", 0, 1, 7]] * (n == 0) + ls), step())
        self.assertRegex(text, r"\n +-0\.001 +2\.559 +2\.560  the step")

    def test_a_prompts_preparation_counts_in_its_own_step(self):
        """vLLM launches it in front of the step's first kernel, behind the last kernel of the step before."""
        text = self.table(step(), step(), "prompt:100", prompts=[step(), step(lambda n, ls: ls[:-1])])
        self.assertIn(f"theirs alone: 2 kernels under 0.01 ms each", text.split("## begin of the step")[1])
        self.assertNotIn("theirs alone", text.split("## end of the step")[1].split("##")[0])
        r = Recording(self.dir / "whole")
        r.side("ours", step(), prompts=[step()])
        r.side("vllm", step(), prompts=[step()])
        found, _ = ld.their_steps(r.root, ld.Shape.of("prompt:100").windows(r.root / "vllm.s1"))
        self.assertEqual([[ld.THEIR_PROMPT in k.name for k in s.kernels].count(True) for s in found],
                         [int(s.prompt) for s in found])
        self.assertEqual([s.prompt for s in found], [False] * 5 + [True] * 2 + [False])

    def test_a_step_that_the_window_cuts_keeps_its_own_record(self):
        """The recording's window opens in the middle of our second step: it still has the second record."""
        r = Recording(self.dir / "cut")
        r.side("ours", step(), prompts=[step()])
        ks = [ln.split() for ln in (r.root / "ours.srv/k.1").read_text().splitlines() if ln.startswith("K")]
        middle = [int(w[1]) for w in ks if w[6] == "200"][100]
        steps, _ = ld.our_steps(r.root, [(middle + 10**9, middle + 10**9 + 1)])
        self.assertEqual([(s.kernels[0].corr, s.words) for s in steps], [(200, 90), (210, 90), (900, 0)])

    def test_what_the_table_cannot_hold_is_said_in_the_header(self):
        r = Recording(self.dir / "stray")
        for side in ld.SIDES:
            r.side(side, step())
        a, b = map(float, (r.root / "ours.s1/users").read_text().split()[2:])
        k, at = r.root / "ours.srv/k.1", round((a + b) / 2 * 1e9)
        k.write_text(k.read_text() + "".join(f"K {at + i * 40_000} {at + i * 40_000 + 40_000} 0 7 0 5000 0 1 1 1 1 1 1\n" for i in (0, 1)))
        ours, theirs = ld.compare(r.root, r.root, ld.Shape.of("word:8")).splitlines()[1:3]
        self.assertIn("NOT IN THE TABLE: 2 launches outside of its graphs while the question ran, 0.08 ms in all", ours)
        self.assertIn("steps in each round: 5", theirs)
        self.assertIn("how many chats each of its steps holds is NOT KNOWN", theirs)
        self.assertNotIn("outside of its graphs", theirs)

    def test_kernels_without_a_name_never_pair(self):
        r = Recording(self.dir / "unnamed")
        for side in ld.SIDES:
            r.side(side, step())
            k = r.root / f"{side}.srv/k.1"
            k.write_text("".join(ln for ln in k.read_text().splitlines(True) if not (ln[0] == "N" and SUM in ln)))
        lines = self.lines(ld.compare(r.root, r.root, ld.Shape.of("word:8")))
        self.assertEqual([x.split(" of ")[0].rsplit(" ", 1)[0] for x in lines],
                         ["ours alone: unnamed kernel", "theirs alone: unnamed kernel"])

    def test_two_kernels_at_once_share_the_time(self):
        """A product of 10 us runs beside the last 10 us of the first routed product, on a second stream."""
        beside = lambda n, ls: ls[:7] + [[WIDE, 10, 8, 9, 10]] + ls[7:]
        text = self.table(step(beside), step())
        self.assertIn("its kernels added up are 0.20 ms more", text.splitlines()[1])
        self.assertRegex(text, r"\n +-0\.001 +2\.5\d\d +2\.5\d\d  the step")
        self.assertRegex(text, rf"\+0\.100 +0\.100 +0\.000 +20\|0 +5\.0\|-  ours alone: {WIDE}")

    def test_blocks_that_do_not_follow_alike_are_said(self):
        text = self.table(step(lambda n, ls: ls if n else ls[:5]), step())
        self.assertIn("DO NOT FOLLOW ALIKE", text)
        self.assertIn("19 experts", text)

    def test_a_prompt_is_its_largest_step_and_the_others_are_said(self):
        text = self.table(step(), step(), "prompt:100", prompts=[step(swap(GATED, [GATED, 40, 8, 7])), step()])
        self.assertIn("1 of 1 steps alike", text)
        self.assertIn("90 words in it, filled up to its plan's rows. NOT IN THE TABLE: 1.0 further steps a prompt, 2.5", text)
        self.assertIn("a graph of 128 rows", text)
        self.assertRegex(text, r"0\.800 +0\.800  gated norm")

    def test_what_it_cannot_answer_is_refused(self):
        with self.assertRaisesRegex(ld.NoStep, "was not asked"):
            self.table(step(), step(), "word:4")
        with self.assertRaisesRegex(ld.NoStep, "dropped 5 records"):
            self.table(step(), step(), tail="D 5\n")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ld.main([str(self.dir / "none"), str(self.dir / "none"), "word:8"]), 2)
        self.assertIn("is missing", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
