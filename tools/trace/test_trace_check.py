#!/usr/bin/env python3
"""CPU tests of trace_check.py on fixture traces (fixtures.py): a clean replayed loop passes; the two negative
controls (a planted sync in the loop, a planted allocation after warm-up) fail, and so do the other plants."""

from __future__ import annotations

import io
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "trace_check_tests"))

import fixtures  # noqa: E402
import trace_check as tc  # noqa: E402

CEIL = {"gap.inter_step.p50_us": 100, "gap.inter_step.p99_us": 100, "api.per_step.p99": 8,
        "gap.intra_step.p50_us": 10, "gap.intra_step.p99_us": 10, "streams": 1, "event_edges.per_step": 0}


class TraceCheck(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def lines(self, require: bool = True, **plant) -> dict[str, tc.Line]:
        p = fixtures.build(Path(self.dir.name) / "t.sqlite", **plant)
        return {ln.name: ln for ln in tc.check(tc.load(p), 4, 1, CEIL, require)}

    def status(self, **plant) -> dict[str, str]:
        return {k: v.status for k, v in self.lines(**plant).items()}

    def test_a_clean_loop_passes_every_check(self):
        s = self.status()
        self.assertEqual({k for k, v in s.items() if v == "FAIL"}, set(), self.lines())
        for k in ("sync.in_loop", "alloc.after_warmup", "eager.fallback", "gap.intra_step.p99", "api.per_step.p99"):
            self.assertEqual(s[k], "PASS", k)
        self.assertEqual(s["overlap.collective"], "NA")

    def test_negctl_a_planted_sync_in_the_loop_fails(self):
        ln = self.lines(sync_at=12)["sync.in_loop"]
        self.assertEqual(ln.status, "FAIL", ln)
        self.assertIn("worst step 12", ln.text)
        self.assertIn("2 cudaStreamSynchronize", ln.text)

    def test_negctl_a_planted_malloc_after_warmup_fails(self):
        ln = self.lines(malloc_at=15)["alloc.after_warmup"]
        self.assertEqual(ln.status, "FAIL", ln)
        self.assertIn("cudaMalloc", ln.text)
        # The same allocation inside the warm-up steps is reported, not failed.
        early = self.lines(malloc_at=1)["alloc.after_warmup"]
        self.assertEqual(early.status, "PASS", early)
        self.assertIn("1 in the window before it (cudaMalloc)", early.text)

    def test_eager_decode_kernels_fail_and_prefill_does_not(self):
        self.assertEqual(self.status(eager_decode_at=10)["eager.fallback"], "FAIL")
        ln = self.lines(prefill_at=10)["eager.fallback"]
        self.assertEqual(ln.status, "PASS", ln)
        self.assertIn("0 eager launches of a decode-graph kernel", ln.text)
        self.assertIn("3 other (prefill) kernels", ln.text)
        # A graph-level trace cannot tell them apart: NA, never PASS.
        self.assertEqual(self.status(prefill_at=10, node=False)["eager.fallback"], "NA")

    def test_eager_decode_inside_a_prefill_iteration_still_fails(self):
        ln = self.lines(eager_decode_at=10, prefill_at=10)["eager.fallback"]
        self.assertEqual(ln.status, "FAIL", ln)
        self.assertIn("3 eager launches of a decode-graph kernel", ln.text)
        self.assertIn("3 other (prefill) kernels", ln.text)

    def test_eager_decode_at_an_uncaptured_batch_size_fails(self):
        ln = self.lines(eager_decode_at=10, eager_rows=24)["eager.fallback"]
        self.assertEqual(ln.status, "FAIL", ln)
        self.assertIn("3 eager launches of a decode-graph kernel", ln.text)
        # Beside a prefill-only kernel the same grid difference is the prefill's.
        both = self.lines(eager_decode_at=10, eager_rows=512, prefill_at=10)["eager.fallback"]
        self.assertIn("0 eager launches of a decode-graph kernel", both.text)
        self.assertEqual(both.status, "PASS", both)

    def test_the_vllm_engine_reports_eager_work_and_coral_judges_it(self):
        p = fixtures.build(Path(self.dir.name) / "t.sqlite", eager_decode_at=10)
        t = tc.load(p)
        coral = {ln.name: ln.status for ln in tc.check(t, 4, 1, CEIL, True)}
        vllm = {ln.name: ln.status for ln in tc.check(t, 4, 1, CEIL, True, "vllm")}
        self.assertEqual((coral["eager.fallback"], vllm["eager.fallback"]), ("FAIL", "INFO"))

    def test_an_eager_launch_with_no_kernel_row_fails(self):
        ln = self.lines(lost_launch_at=10)["eager.fallback"]
        self.assertEqual(ln.status, "FAIL", ln)
        self.assertIn("1 launches with no kernel row", ln.text)

    def test_a_required_check_that_is_na_or_absent_fails(self):
        p = fixtures.build(Path(self.dir.name) / "t.sqlite", prefill_at=10, node=False)
        lines = tc.require(tc.check(tc.load(p), 4, 1, CEIL, True), ["eager.fallback", "gap.intra_step", "no.such"])
        s = {ln.name: ln.status for ln in lines}
        self.assertEqual((s["eager.fallback"], s["gap.intra_step"], s["no.such"]), ("FAIL", "FAIL", "FAIL"))
        d = Path(self.dir.name)
        with redirect_stdout(io.StringIO()) as out:
            rc = tc.main([str(p), "--warmup-steps", "4", "--require", "eager.fallback"])
        self.assertEqual(rc, 1, out.getvalue())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(tc.main([str(p), "--warmup-steps", "4"]), 0, "NA alone does not fail")
        del d

    def test_speculative_drafter_replays_are_one_engine_step(self):
        for node in (True, False):
            ln = self.lines(drafters=2, node=node)
            self.assertIn("19 decode steps", ln["steps"].text, ln["steps"])
            self.assertIn("3 replays per engine step", ln["steps"].text)
            # The gap runs from the last drafter's end to the next target replay (2 + 30 us), never negative.
            self.assertTrue(ln["gap.inter_step.p50"].text.startswith("32 us"), ln["gap.inter_step.p50"])
            self.assertEqual(ln["sync.in_loop"].status, "PASS")

    def test_a_trace_with_cupti_buffers_exhausted_fails(self):
        self.assertEqual(self.status()["trace.complete"], "PASS")
        ln = self.lines(cupti_missing=True)["trace.complete"]
        self.assertEqual(ln.status, "FAIL", ln)
        self.assertIn("CUPTI events might be missing", ln.text)

    def test_a_run_with_no_replay_fails_rather_than_passes(self):
        s = self.status(no_graphs=True)
        self.assertEqual(s, {"steps": "FAIL"})

    def test_graph_mode_reads_replays_and_leaves_intra_step_gaps_na(self):
        s = self.status(node=False)
        self.assertEqual(s["sync.in_loop"], "PASS")
        self.assertEqual(s["gap.intra_step"], "NA")
        self.assertEqual(s["gap.inter_step.p99"], "PASS")

    def test_a_ceiling_exceeded_fails_and_a_missing_one_is_na_or_fail(self):
        p = fixtures.build(Path(self.dir.name) / "t.sqlite")
        t = tc.load(p)
        tight = {**CEIL, "gap.inter_step.p50_us": 1}
        s = {ln.name: ln.status for ln in tc.check(t, 4, 1, tight, True)}
        self.assertEqual(s["gap.inter_step.p50"], "FAIL")
        loose = {ln.name: ln.status for ln in tc.check(t, 4, 1, {}, False)}
        self.assertEqual(loose["gap.inter_step.p50"], "NA")
        strict = {ln.name: ln.status for ln in tc.check(t, 4, 1, {}, True)}
        self.assertEqual(strict["gap.inter_step.p50"], "FAIL")

    def test_the_cli_exit_codes(self):
        d = Path(self.dir.name)
        good = fixtures.build(d / "g.sqlite")
        bad = fixtures.build(d / "b.sqlite", sync_at=9)
        (d / "x.sqlite").write_bytes(b"")
        for path, want in ((good, 0), (bad, 1), (d / "x.sqlite", 2)):
            with redirect_stdout(io.StringIO()) as out:
                rc = tc.main([str(path), "--warmup-steps", "4"])
            self.assertEqual(rc, want, out.getvalue())
            self.assertTrue(out.getvalue().strip(), path)

    def test_api_names_with_version_suffixes(self):
        self.assertEqual(tc.base_name("cudaMemcpyAsync_v3020"), "cudaMemcpyAsync")
        self.assertTrue(tc.is_one_of("cuMemAlloc_v2", tc.ALLOC))
        self.assertTrue(tc.is_one_of("cuLaunchKernelEx", tc.KERNEL_LAUNCH))
        self.assertFalse(tc.is_one_of("cudaMemcpyAsync_v3020", tc.SYNC))
        self.assertNotIn(tc.base_name("cudaMemcpyAsync_v3020"), tc.BLOCKING_COPY)



class CollectiveOverlap(unittest.TestCase):
    """overlap.collective on two-GPU fixture traces (fixtures.build_tp): per rank, the collective time overlapped by
    compute on another stream of the same GPU: reported (INFO) with no recorded floor, else judged over the window and
    as the per-step median against the profile's floor (FLOOR here, 0.50)."""

    FLOOR = {"overlap.collective": 0.50}

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def lines(self, ceil: dict | None = None, **kw) -> dict[str, tc.Line]:
        p = fixtures.build_tp(Path(self.dir.name) / "tp.sqlite", **kw)
        c = self.FLOOR if ceil is None else ceil
        return {ln.name: ln for ln in tc.check(tc.load(p), 4, 1, c, False) if ln.name.startswith("overlap")}

    def status(self, **kw) -> dict[str, str]:
        return {k: v.status for k, v in self.lines(**kw).items()}

    def test_one_launching_thread_per_gpu_still_finds_the_steps(self):
        # GPU 1's graph runs longer: its exec must not delimit the steps of GPU 0's launching thread.
        p = fixtures.build_tp(Path(self.dir.name) / "tp.sqlite", coll_us=lambda r, i: 100 + 100 * r)
        s = {ln.name: ln for ln in tc.check(tc.load(p), 4, 1, {}, False)}
        self.assertEqual(s["steps"].status, "PASS", s["steps"])
        self.assertIn("19 decode steps", s["steps"].text)

    def test_fully_hidden_collectives_pass_on_every_gpu(self):
        ln = self.lines()
        self.assertEqual(set(ln), {"overlap.collective.gpu0", "overlap.collective.gpu1"})
        for v in ln.values():
            self.assertEqual(v.status, "PASS", v)
            self.assertTrue(v.text.startswith("1.000 hidden"), v)

    def test_negctl_serialized_collectives_fail(self):
        ln = self.lines(hidden=lambda r, i: 0.0)
        for v in ln.values():
            self.assertEqual(v.status, "FAIL", v)
            self.assertTrue(v.text.startswith("0.000 hidden"), v)

    def test_no_recorded_floor_reports_single_stream_collectives(self):
        # Collectives on the compute stream (TP2/EP2): nothing hidden, printed with its value, never failed.
        for kw in ({"hidden": lambda r, i: 0.0}, {"same_stream": True}, {}):
            ln = self.lines(ceil={}, **kw)
            self.assertEqual(set(ln), {"overlap.collective.gpu0", "overlap.collective.gpu1"}, ln)
            for v in ln.values():
                self.assertEqual(v.status, "INFO", v)
                self.assertIn("report only", v.text)
        self.assertTrue(self.lines(ceil={}, same_stream=True)["overlap.collective.gpu0"].text.startswith("0.000 hidden"))

    def test_a_floor_of_half_49_fails_and_51_passes(self):
        low = self.lines(hidden=lambda r, i: 0.49)
        self.assertEqual({v.status for v in low.values()}, {"FAIL"}, low)
        self.assertTrue(low["overlap.collective.gpu0"].text.startswith("0.490 hidden"))
        self.assertEqual(set(self.status(hidden=lambda r, i: 0.51).values()), {"PASS"})

    def test_negctl_overlap_on_the_same_stream_does_not_count(self):
        ln = self.lines(same_stream=True)
        for v in ln.values():
            self.assertEqual(v.status, "FAIL", v)
            self.assertTrue(v.text.startswith("0.000 hidden"), v)

    def test_negctl_compute_on_another_gpu_does_not_count(self):
        ln = self.lines(cross_gpu=True)
        for v in ln.values():
            self.assertEqual(v.status, "FAIL", v)
            self.assertTrue(v.text.startswith("0.000 hidden"), v)

    def test_one_process_per_gpu_is_one_rank_each(self):
        # Both processes number their GPU 0: the ranks are told apart by process, and each is judged alone.
        s = self.status(process_per_rank=True, hidden=lambda r, i: 0.9 if r == 0 else 0.3)
        self.assertEqual(s, {"overlap.collective.gpu0.pid0": "PASS", "overlap.collective.gpu0.pid1": "FAIL"})

    def test_each_rank_is_judged_on_its_own(self):
        s = self.status(hidden=lambda r, i: 0.9 if r == 0 else 0.3)
        self.assertEqual(s, {"overlap.collective.gpu0": "PASS", "overlap.collective.gpu1": "FAIL"})

    def test_a_few_long_hidden_collectives_do_not_mask_most_steps_exposed(self):
        # 3 of every 10 steps: a 400 us collective, fully hidden; the rest: 50 us, 30% hidden. Over the window 0.84 is
        # hidden, but the median step hides 0.30.
        ln = self.lines(hidden=lambda r, i: 1.0 if i % 10 < 3 else 0.3, coll_us=lambda r, i: 400 if i % 10 < 3 else 50)
        v = ln["overlap.collective.gpu0"]
        self.assertEqual(v.status, "FAIL", v)
        self.assertGreater(float(v.text.split()[0]), 0.5, v)
        self.assertIn("median 0.300", v.text)

    def test_one_exposed_step_is_reported_not_failed(self):
        v = self.lines(hidden=lambda r, i: 0.0 if i == 12 else 0.9)["overlap.collective.gpu0"]
        self.assertEqual(v.status, "PASS", v)
        self.assertIn("worst 0.000 at step 12", v.text)

    def test_the_recorded_floor_is_the_limit(self):
        self.assertEqual(set(self.status(hidden=lambda r, i: 0.4, ceil={"overlap.collective": 0.3}).values()), {"PASS"})
        self.assertEqual(set(self.status(hidden=lambda r, i: 0.55, ceil={"overlap.collective": 0.6}).values()), {"FAIL"})
        self.assertEqual(set(self.status(hidden=lambda r, i: 0.65, ceil={"overlap.collective": 0.6}).values()), {"PASS"})

    def test_the_cli_requires_collectives_when_asked(self):
        d = Path(self.dir.name)
        args = ["--warmup-steps", "4", "--require", "steps,overlap.collective"]
        # No profile, so no floor: serialized collectives are reported (exit 0); one GPU has no collective: NA,
        # required, so FAIL.
        cases = ((fixtures.build_tp(d / "h.sqlite"), 0), (fixtures.build_tp(d / "s.sqlite", hidden=lambda r, i: 0.0), 0),
                 (fixtures.build(d / "one.sqlite"), 1))
        for path, want in cases:
            with redirect_stdout(io.StringIO()) as out:
                rc = tc.main([str(path), *args])
            self.assertEqual(rc, want, out.getvalue())
        with redirect_stdout(io.StringIO()) as out:
            rc = tc.main([str(d / "h.sqlite"), *args, "--collective-regex", "no_such_kernel"])
        self.assertEqual(rc, 1, out.getvalue())

    def test_negctl_a_trace_that_cannot_tell_ranks_apart_fails_closed(self):
        # Without deviceId every kernel reads as GPU 0, and the cross-GPU control would pass again: FAIL instead.
        for col in ("deviceId", "globalPid"):
            for kw in ({"cross_gpu": True}, {}):
                v = self.lines(drop_column=col, **kw)
                self.assertEqual(set(v), {"overlap.collective"}, v)
                self.assertEqual(v["overlap.collective"].status, "FAIL", v)
                self.assertIn(f"no {col} column", v["overlap.collective"].text)

    def test_negctl_several_gpus_and_no_collective_matched_fails(self):
        p = fixtures.build_tp(Path(self.dir.name) / "tp.sqlite")
        ln = {x.name: x for x in tc.check(tc.load(p), 4, 1, {}, False, collective=re.compile("no_such_kernel"))}
        self.assertEqual(ln["overlap.collective"].status, "FAIL", ln["overlap.collective"])
        self.assertIn("kernels ran on 2 ranks (process, GPU) [(0, 0), (0, 1)] but none matches", ln["overlap.collective"].text)
        # One process per GPU, each numbering its GPU 0: still two ranks, still FAIL (never NA).
        p2 = fixtures.build_tp(Path(self.dir.name) / "pp.sqlite", process_per_rank=True)
        ln2 = {x.name: x for x in tc.check(tc.load(p2), 4, 1, {}, False, collective=re.compile("no_such_kernel"))}
        self.assertEqual(ln2["overlap.collective"].status, "FAIL", ln2["overlap.collective"])
        self.assertIn("2 ranks (process, GPU) [(0, 0), (1, 0)]", ln2["overlap.collective"].text)
        # One GPU with no collective stays NA (nothing to judge).
        one = {x.name: x for x in tc.check(tc.load(fixtures.build(Path(self.dir.name) / "one.sqlite")), 4, 1, {}, False)}
        self.assertEqual(one["overlap.collective"].status, "NA", one["overlap.collective"])

    def test_the_union_counts_each_covered_instant_once(self):
        starts, ends = tc.union([(0, 10), (5, 20), (30, 40)])
        self.assertEqual((starts, ends), ([0, 30], [20, 40]))
        self.assertEqual(tc.covered(starts, ends, 15, 35), 10)
        self.assertEqual(tc.covered(starts, ends, 20, 30), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
