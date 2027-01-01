"""The signed list of the attentions with one key head, each of Llama's rows against its text.

The emitter's crate believes a pinned text by its digest, and takes the length of its heads, by whose root a score is divided, from this list (`READINGS` of `calls/believed.rs`); the call has to
agree. The scale does not stand in the text for a reader: the body of a `custom_call` is bytecode. But a text is made from its sizes, its window and its scale, and is the same bytes each time. So
each of the nine texts is made again WITH THE LIST'S window and divisor, and has to have the listed digest.

A text has its name in it. A planted row keeps the name of its text, so that what it is refused for is the body.
"""
import dataclasses
import functools
import hashlib
import re
import unittest

from kernels.attention import pins
from tpubuild import calls
from tpubuild.lower import text_of

SOURCE = calls.CRATE / "src" / "calls" / "believed.rs"
ROLE = "attend_paged_read"
#: The sizes that Llama's steps call: on v5e, and on v6e with places for as many requests as a step has.
LLAMA = [s for s in pins.SIZES if (s.H, s.G, s.D) == (4, 1, 128) and (s.generation == "v5e" or s.Q == min(s.R, 256))]


@dataclasses.dataclass(frozen=True)
class Row:
    digest: str
    window: int
    divisor: int


def listed() -> list[Row]:
    """All rows of `READINGS`: as many as its type says."""
    many, body = re.search(r"pub const READINGS: \[Sighted; (\d+)\] = \[\n(.*?)\n\];", SOURCE.read_text(), re.S).groups()
    found = re.findall(r"Sighted \{\s*sha256: \[([^\]]*)\],\s*window: (\d+),\s*divisor: (\d+),\s*\}", body)
    rows = [Row("".join(re.findall(r"0x([0-9a-f]{2})", digest)), int(window), int(divisor)) for digest, window, divisor in found]
    if len(rows) != int(many) or any(len(r.digest) != 64 for r in rows):
        raise ValueError(f"READINGS: {len(rows)} rows read, and the list has {many}")
    return rows


@functools.cache
def named() -> dict[str, str]:
    """Digest -> name of each served text of this role, each text held against its pin."""
    calls.pinned(calls.SERVED)
    return {row["sha256"]: row["name"] for _, row in calls.rows(calls.SERVED) if row["role"] == ROLE}


@functools.cache
def made(name: str, window: int, divisor: int) -> str:
    """The digest of the text `name` made with this window and this divisor, which the kernel takes by these names, all else as it is pinned."""
    own = next(k for k in pins.kernels() if k.name == name)
    told = own.function.keywords | {"window": window, "divisor": divisor}
    return hashlib.sha256(text_of(dataclasses.replace(own, function=functools.partial(own.function.func, **told))).encode()).hexdigest()


def refused(rows: list[Row]) -> list[str]:
    """What is wrong with each row that is not right."""
    wrong = []
    for row in rows:
        name = named().get(row.digest)
        if name is None:
            wrong.append(f"{row.digest[:12]}: no served text of the role {ROLE} has this digest")
        elif made(name, row.window, row.divisor) != row.digest:
            wrong.append(f"{name}: with a window of {row.window} and a divisor of {row.divisor} the text is another one")
    return wrong


class TheList(unittest.TestCase):
    def rows(self) -> list[Row]:
        return [r for r in listed() if r.divisor == 128]

    def test_each_of_llamas_texts_has_the_window_and_the_divisor_of_its_row(self):
        rows = self.rows()
        self.assertEqual(refused(rows), [])
        self.assertEqual(sorted(named()[r.digest] for r in rows), sorted(f"{ROLE}_{s.name}" for s in LLAMA))
        self.assertEqual(len(rows), 9)
        print(f"READINGS: {len(rows)} of {len(LLAMA)} rows for Llama are made again to the byte with the list's window and divisor, and they are the texts that its steps call")

    def test_a_row_that_is_one_off_is_refused(self):
        rows = self.rows()
        own = rows[0]
        planted = [dataclasses.replace(own, divisor=d) for d in (127, 129, 256)] + [dataclasses.replace(own, window=w) for w in (1, 1024)]
        for row in planted:
            with self.subTest(row):
                self.assertEqual(refused([row]), [f"{named()[row.digest]}: with a window of {row.window} and a divisor of {row.divisor} the text is another one"])
        other = dataclasses.replace(own, digest=own.digest[:-1] + ("0" if own.digest[-1] != "0" else "1"))
        self.assertEqual(refused([other]), [f"{other.digest[:12]}: no served text of the role {ROLE} has this digest"])
        print(f"READINGS: {len(planted)} rows with another window or divisor and one with another digest are refused, each by its reason")


if __name__ == "__main__":
    unittest.main()
