"""The pinned kernels in parts, for the tests that follow every one of them (`tpubuild/transfers.py`): each part is a module of its own, `test_transfers_of_<part>.py`, and a run of its own (`run.sh` without names leaves them out and says so).
`test_transfers_pinned.py` holds that every kernel is in just one part and that every part has its module."""
import collections
import os
import resource
import time

import jax

from kernels.list import kernels
from tests.share import workers
from tpubuild import transfers
from tpubuild.targets import TARGETS, seen_as

PINNED = kernels()
#: those that give steps; the others must have no transfer in their bodies
KERNELS = {k.name: k for k in PINNED if k.steps}
#: which operand is the pool
STORE = {"attend_paged_read": 1, "attend_paged": 3, "attend_runs_read": 1, "attend_latent_part": 2, "attend_latent_read": 2}
#: how many passes, each a body of its own, a role has: running rows, prompts and, in the last, pictures
PASSES = {role: 2 for role in STORE} | {"attend_runs_read": 3}
#: part -> which kernels it takes
PARTS = {
    "readings": lambda k: k.role == "attend_paged_read" and "window" not in windowed(k),
    "window_readings": lambda k: k.role == "attend_paged_read" and "window" in windowed(k),
    "storings": lambda k: k.role == "attend_paged",
    "latents": lambda k: k.role in ("attend_latent_part", "attend_latent_read"),
    "picture_readings": lambda k: k.role == "attend_runs_read",
}


def windowed(kernel) -> set[str]:
    """The kernel's own words that are not 0."""
    return {name for name, value in kernel.constants.items() if value}


def of_part(part: str, among=None) -> list[str]:
    """The kernels of a part, by name."""
    return [k.name for k in (KERNELS.values() if among is None else among) if PARTS[part](k)]


def both(name: str) -> tuple[collections.Counter, list[set], float, float]:
    """What was followed in a kernel; in which numbers the bodies that the interpreter runs differ from those that the text is made of; seconds and the process's largest memory in GB."""
    kernel, began = KERNELS[name], time.monotonic()
    steps = kernel.steps()
    counts = transfers.follow(name, kernel.function, steps, kernel.generation)
    with seen_as(TARGETS[f"{kernel.generation}-1"]):
        text = transfers.bodies(kernel.function, kernel.arguments)
    with transfers._chip(kernel.generation):
        ours = transfers.bodies(kernel.function, [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in steps[0][1]])
    return counts, [transfers.apart(a, b) for a, b in zip(text, ours, strict=True)], time.monotonic() - began, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


class Part:
    """The two questions, asked of every kernel of `part`. A module gives the part's name and takes `unittest.TestCase` beside it."""

    part = ""

    @classmethod
    def setUpClass(cls):
        names, began = of_part(cls.part), time.monotonic()
        with workers(WORKERS) as processes:
            cls.answers = dict(zip(names, processes.map(both, names)))
        print(f"part {cls.part}: {len(names)} kernels in {time.monotonic() - began:.0f} s by at most {WORKERS} processes, {sum(a[2] for a in cls.answers.values()):.0f} s of work, the largest process {max(a[3] for a in cls.answers.values()):.1f} GB")

    def test_every_kernel_of_the_part_keeps_the_rule(self):
        for name, (counts, *_) in self.answers.items():
            with self.subTest(name):
                self.assertGreater(min(counts[kind] for kind in ("load", "store", "wait")), 0)
        total = sum((counts for counts, *_ in self.answers.values()), collections.Counter())
        print(f"transfers, part {self.part}: {len(self.answers)} of {len(of_part(self.part))} followed: {total['load']} loads, {total['store']} stores, {total['wait']} waits")
        self.assertEqual(list(self.answers), of_part(self.part))
        self.assertTrue(self.answers)

    def test_what_is_followed_is_what_the_text_holds(self):
        """The text is made from the same function (`tpubuild.lower --check` makes all again)."""
        done = 0
        for name, (_, found, *_) in self.answers.items():
            with self.subTest(name):
                kernel = KERNELS[name]
                at = STORE[kernel.role]
                served, short = kernel.arguments[at].shape, kernel.steps()[0][1][at].shape
                self.assertEqual(len(found), PASSES[kernel.role])
                self.assertEqual(served[1:], short[1:])
                # one number alone is another: how long the pool is, by itself or as so many places of its pages. Rows, places, lists, blocks and slots are the served ones
                self.assertIn((served[0], short[0]), set().union(*found))
                self.assertLessEqual(set().union(*found), {(served[0], short[0]), (served[0] * served[1], short[0] * short[1])})
                done += 1
        print(f"transfers, part {self.part}: {done} of {len(self.answers)} are followed in the bodies that their texts are made of")
        self.assertEqual(done, len(self.answers))


#: At most so many processes of one part. A run of one part alone takes `PART_PROCESSES=5`: a sixth goes over 20 GB.
WORKERS = int(os.environ.get("PART_PROCESSES", 2))
