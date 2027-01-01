"""The signed lists of the attentions that see through a window or scale by a number of their own, each row against its text.

The emitter's crate believes a pinned text by its digest, and takes its window and its divisor from these lists (`calls/believed/sighted.rs`, and for steps that hold a picture `grouped.rs` beside it), never from the call. Neither stands in the text for a reader: the
body of a `custom_call` is bytecode. But a text is made from its sizes, its window and its divisor, and is the same bytes each time. So each listed text is made again WITH THE LIST'S window and divisor, and has
to have the listed digest.

A text has its name in it, and the name has the window and the divisor. A planted row keeps the name of its text, so that what it is refused for is the body.
"""
import dataclasses
import functools
import hashlib
import re
import unittest

from kernels.attention import kernel, pins
from tpubuild import calls
from tpubuild.lower import text_of

SOURCE = calls.CRATE / "src" / "calls" / "believed"
#: Each list with the role of its texts, and the sizes that Gemma's steps call.
LISTS = {
    "WINDOWED_READINGS": ("attend_paged_read", [s.name for s in pins.GEMMA if s.R <= 64 and s.P in pins.GEMMA_PAGES]),
    "WINDOWED_STORINGS": ("attend_paged", [s.name for s in pins.GEMMA_STORES]),
    "GROUPED_READINGS": ("attend_runs_read", [s.name for s in pins.GEMMA_PICTURES]),
}


@dataclasses.dataclass(frozen=True)
class Row:
    role: str
    digest: str
    window: int
    divisor: int


def source() -> str:
    """The files that have the lists, one behind the other."""
    return "".join((SOURCE / name).read_text() for name in ("sighted.rs", "grouped.rs"))


def listed(name: str) -> list[Row]:
    """The rows of the constant `name`, and all of them: as many as its type says."""
    many, body = re.search(rf"pub const {name}: \[Sighted; (\d+)\] = \[\n(.*?)\n\];", source(), re.S).groups()
    found = re.findall(r"Sighted \{\s*sha256: \[([^\]]*)\],\s*window: (\d+),\s*divisor: (\d+),\s*\}", body)
    rows = [Row(LISTS[name][0], "".join(re.findall(r"0x([0-9a-f]{2})", digest)), int(window), int(divisor)) for digest, window, divisor in found]
    if len(rows) != int(many) or any(len(r.digest) != 64 for r in rows):
        raise ValueError(f"{name}: {len(rows)} rows read, and the list has {many}")
    return rows


def named(role: str) -> dict[str, str]:
    """Digest -> name of each served text of this role, each text held against its pin."""
    calls.pinned(calls.SERVED)
    return {row["sha256"]: row["name"] for _, row in calls.rows(calls.SERVED) if row["role"] == role}


@functools.cache
def made(name: str, window: int, divisor: int) -> str:
    """The digest of the text `name` made with this window and this divisor, its sizes and its blocks as they are pinned."""
    own = next(k for k in pins.kernels() if k.name == name)
    told = own.function.keywords | {"window": window, "divisor": divisor}
    return hashlib.sha256(text_of(dataclasses.replace(own, function=functools.partial(own.function.func, **told))).encode()).hexdigest()


def refused(rows: list[Row]) -> list[str]:
    """What is wrong with each row that is not right."""
    wrong = []
    for row in rows:
        name = named(row.role).get(row.digest)
        if name is None:
            wrong.append(f"{row.digest[:12]}: no served text of the role {row.role} has this digest")
        elif made(name, row.window, row.divisor) != row.digest:
            wrong.append(f"{name}: with a window of {row.window} and a divisor of {row.divisor} the text is another one")
    return wrong


class TheLists(unittest.TestCase):
    def each_row(self, name: str):
        rows, (role, called) = listed(name), LISTS[name]
        self.assertEqual(refused(rows), [])
        self.assertEqual(sorted(named(role)[r.digest] for r in rows), sorted(f"{role}_{s}" for s in called))
        print(f"{name}: {len(rows)} of {len(rows)} rows are made again to the byte with the list's window and divisor, and they are the texts that Gemma's steps call")

    def one_off(self, name: str):
        rows, (role, _) = listed(name), LISTS[name]
        through = next(r for r in rows if r.window)
        whole = next(r for r in rows if not r.window)
        planted = [dataclasses.replace(through, window=through.window + by) for by in (-1, 1)]
        planted += [dataclasses.replace(whole, window=1), dataclasses.replace(through, window=0)]
        planted += [dataclasses.replace(r, divisor=r.divisor + by) for r in (through, whole) for by in (-1, 1)]
        for row in planted:
            with self.subTest(row):
                self.assertEqual(refused([row]), [f"{named(role)[row.digest]}: with a window of {row.window} and a divisor of {row.divisor} the text is another one"])
        other = dataclasses.replace(through, digest=through.digest[:-1] + ("0" if through.digest[-1] != "0" else "1"))
        exchanged = dataclasses.replace(through, role=next(r for r, _ in LISTS.values() if r != role))
        for row in (other, exchanged):
            self.assertEqual(refused([row]), [f"{row.digest[:12]}: no served text of the role {row.role} has this digest"])
        print(f"{name}: {len(planted)} rows with another window or divisor, one with another digest and one on the other list are refused, each by its reason")

    def test_each_text_that_reads_has_the_window_and_the_divisor_of_its_row(self):
        self.each_row("WINDOWED_READINGS")

    def test_each_text_that_stores_has_the_window_and_the_divisor_of_its_row(self):
        self.each_row("WINDOWED_STORINGS")

    def test_each_text_for_a_picture_has_the_window_and_the_divisor_of_its_row(self):
        self.each_row("GROUPED_READINGS")

    def test_a_row_that_is_one_off_is_refused_among_those_for_a_picture(self):
        self.one_off("GROUPED_READINGS")

    def test_the_places_for_runs_are_the_kernels(self):
        """What the emitter believes of a step with pictures rests on two numbers beside the list: a picture's rows, and the places that a text has for runs beside one a request."""
        said = {name: int(number) for name, number in re.findall(r"pub const (\w+): u64 = (\d+);", source())}
        self.assertEqual(said, {"GROUP": 256, "RUNS_MORE": kernel.RUNS_MORE})
        for s in pins.GEMMA_PICTURES:
            self.assertLessEqual(2 * (s.R // said["GROUP"]), kernel.RUNS_MORE)

    def test_a_row_that_is_one_off_is_refused_among_those_that_read(self):
        self.one_off("WINDOWED_READINGS")

    def test_a_row_that_is_one_off_is_refused_among_those_that_store(self):
        self.one_off("WINDOWED_STORINGS")


if __name__ == "__main__":
    unittest.main()
