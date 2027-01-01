"""What the file of a compiled program says that the program takes and gives. Needs no JAX, no libtpu and no chip, and reads little of the file.

libtpu writes a program as a Riegeli file of records, one after another and not compressed. The first names the message, the one in MESSAGE below, and says of each other
record that it is a part of it: the parts are joined field by field. Its field 2 is the optimized module with its configuration, and that one's field 1 the module itself
(`xla/service/hlo.proto`, `xla/xla_data.proto`), in which the shape of the program and the storage that a result takes over are read. So the file says where the module lies, and nothing is searched for.
What stands there in another form is refused by name, never passed."""
import dataclasses
import functools
from typing import BinaryIO

from tpubuild import Refused

BLOCK, HEAD = 1 << 16, 24  # every 64 KiB of the file begin with 24 bytes of the form's own
SIGNATURE = bytes.fromhex("83af70d10d884a3f")
MESSAGE = b"xla.TpuExecutableProto"
#: The numbers of the fields that are read, by message.
CONFIGURED, MODULE, PROGRAM_SHAPE, ALIAS, DONOR = 2, 1, 4, 8, 18
TYPES = {1: "i1", 2: "i8", 4: "i32", 5: "i64", 6: "ui8", 7: "ui16", 8: "ui32", 10: "f16", 11: "f32", 16: "bf16", 20: "f8E4M3FN"}
TUPLE = 13


@dataclasses.dataclass(frozen=True)
class Array:
    """An argument or a result: one chip's part."""

    dtype: str
    shape: tuple[int, ...]
    layout: str  # in libtpu's words, the innermost axis first
    #: Of an argument: the result that takes its storage.
    donated: int | None = None


@dataclasses.dataclass(frozen=True)
class Said:
    inputs: tuple[Array, ...]
    outputs: tuple[Array, ...]


def _unread(why: str) -> Refused:
    return Refused(f"the program's file cannot be read: {why}")


class _Part:
    """`size` bytes of the file from `start` on, without the heads of the blocks between them. Only what is asked is read."""

    def __init__(self, file: BinaryIO, start: int, size: int):
        self.file, self.start, self.size = file, start + (HEAD if start % BLOCK == 0 else 0), size

    def place(self, at: int) -> int:
        """Where byte `at` stands in the file. Behind the last byte of a block it is the block's end."""
        first = BLOCK - self.start % BLOCK
        if at <= first:
            return self.start + at
        blocks, rest = divmod(at - first - 1, BLOCK - HEAD)
        return self.start + first + blocks * BLOCK + HEAD + rest + 1

    def read(self, at: int, size: int) -> bytes:
        if size < 0 or at + size > self.size:
            raise _unread("it ends within a field")
        got = []
        while size:
            place = self.place(at)
            place += HEAD if place % BLOCK == 0 else 0
            here = min(size, BLOCK - place % BLOCK)
            self.file.seek(place)
            got.append(self.file.read(here))
            if len(got[-1]) != here:
                raise _unread("it is cut off")
            at, size = at + here, size - here
        return b"".join(got)

    def number(self, at: int) -> tuple[int, int]:
        """A number in groups of 7 bits, and where it ends."""
        value = 0
        for n, byte in enumerate(self.read(at, min(10, self.size - at))):
            value |= (byte & 127) << 7 * n
            if byte < 128:
                return value, at + n + 1
        raise _unread("it has a number without an end")


@dataclasses.dataclass(frozen=True)
class _Message:
    """A protobuf message: a span of a part."""

    part: _Part
    begin: int
    end: int

    def text(self) -> bytes:
        return self.part.read(self.begin, self.end - self.begin)

    @functools.cached_property
    def fields(self) -> list[tuple[int, "int | _Message | None"]]:
        """Its fields in order: the number, and what stands there: a number, a span that may be a message, or None for one of a fixed length, which nothing here reads."""
        found, at = [], self.begin
        while at < self.end:
            key, at = self.part.number(at)
            kind, value = key & 7, None
            if kind == 0:
                value, at = self.part.number(at)
            elif kind == 2:
                size, at = self.part.number(at)
                value, at = _Message(self.part, at, at + size), at + size
            elif kind in (1, 5):
                at += 8 if kind == 1 else 4
            else:
                raise _unread(f"a field is of kind {kind}")
            if at > self.end:
                raise _unread("a field passes the end of its message")
            found.append((key >> 3, value))
        return found

    def all(self, number: int) -> list["_Message"]:
        found = [v for n, v in self.fields if n == number]
        if any(not isinstance(v, _Message) for v in found):
            raise _unread(f"field {number} is no message")
        return found

    def numbers(self, number: int) -> list[int]:
        """A list of numbers, which stand in one field or in one each."""
        found = []
        for n, v in self.fields:
            if n == number and isinstance(v, _Message):
                at = v.begin
                while at < v.end:
                    one, at = self.part.number(at)
                    found.append(one)
                if at != v.end:
                    raise _unread("a list of numbers passes its end")
            elif n == number:
                found.append(v)
        if any(v is None or v >> 63 for v in found):
            raise _unread(f"field {number} has a number below 0, or none")
        return found

    def one(self, number: int) -> int:
        """A number that stands alone; 0 is left out of the bytes."""
        found = self.numbers(number)
        if len(found) > 1:
            raise _unread(f"field {number} stands {len(found)} times")
        return found[0] if found else 0


def _only(found: list[_Message], what: str) -> _Message:
    if len(found) != 1:
        raise _unread(f"it has {len(found)} times {what}")
    return found[0]


def records(file: BinaryIO) -> list[_Message]:
    """All records of the file, from its first byte to its last."""
    size = file.seek(0, 2)
    file.seek(0)
    if (begins := file.read(8)) != SIGNATURE:
        raise _unread(f"it is in another form, and begins with {begins.hex()}")
    found, at = [], 0
    while at < size:
        head = _Part(file, at, 40)
        word = lambda n: int.from_bytes(head.read(8 * n, 8), "little")
        chunk, kind, count, plain = _Part(file, head.place(40), word(1)), chr(word(3) & 255), word(3) >> 8, word(4)
        if (kind == "s") != (at == 0) or kind not in "sr":
            raise _unread(f"a group of records is of kind {kind!r}")
        if kind == "r":
            if chunk.read(0, 1) != b"\0":
                raise _unread("its records are compressed")
            long, begin = chunk.number(1)
            sizes, lengths, here = _Message(chunk, begin, begin + long), [], begin
            while here < sizes.end:
                length, here = chunk.number(here)
                lengths.append(length)
            if here != sizes.end or len(lengths) != count or sum(lengths) != plain or here + plain != chunk.size:
                raise _unread("a group of records is not as long as it says")
            for length in lengths:
                found.append(_Message(chunk, here, here + length))
                here += length
        at = chunk.place(chunk.size)
    if at != size or not found:
        raise _unread("it is cut off, or has no record")
    return found


def _module(file: BinaryIO) -> _Message:
    head, *parts = records(file)
    fields = [(n, v.text() if isinstance(v, _Message) else v) for n, v in head.fields]
    if not fields or fields[0] != (1, MESSAGE):
        raise _unread(f"it is no {MESSAGE.decode()}")
    if fields[1:] != [(2, b"\x12\0")] * len(parts):  # each record is a part of the whole message, to be joined with the others
        raise _unread("its records are not the parts of one message")
    configured = _only([m for part in parts for m in part.all(CONFIGURED)], "the optimized module with its configuration")
    return _only(configured.all(MODULE), "the optimized module")


def _array(shape: _Message) -> Array:
    kind = shape.one(2)
    if kind not in TYPES:
        raise _unread(f"an array is of the type with the number {kind}")
    if any(shape.numbers(6)):
        raise _unread("an array has a length that is not fixed")
    layout = _only(shape.all(5), "how an array lies")
    # Beside the order of its axes and its tiles a layout may say more, each of which would stand in its name: 16 is a length that its end is filled up to, and 1 is none.
    if strange := [n for n, v in layout.fields if n not in (1, 6) and v != (1 if n == 16 else 0)]:
        raise _unread(f"how an array lies has field {strange[0]}")
    tiles = "".join(f"({','.join(map(str, tile.numbers(1)))})" for tile in layout.all(6))
    return Array(TYPES[kind], tuple(shape.numbers(3)), "{" + ",".join(map(str, layout.numbers(1))) + (f":T{tiles}" if tiles else "") + "}")


def read(file: BinaryIO) -> Said:
    module = _module(file)
    shape = _only(module.all(PROGRAM_SHAPE), "the program's shape")
    result = _only(shape.all(2), "the program's result")
    grouped = result.one(2) == TUPLE
    inputs, outputs = [_array(m) for m in shape.all(1)], [_array(m) for m in (result.all(4) if grouped else [result])]
    for entry in (e for a in module.all(ALIAS) for e in a.all(1)):
        place, argument = entry.numbers(1), entry.one(2)
        if entry.numbers(3) or len(place) != grouped or argument >= len(inputs) or inputs[argument].donated is not None:
            raise _unread(f"what it says of the storage of argument {argument} is in another form")
        inputs[argument] = dataclasses.replace(inputs[argument], donated=place[0] if grouped else 0)
    if any(d.all(1) for d in module.all(DONOR)):
        raise _unread("it takes an argument's storage for no result")
    return Said(tuple(inputs), tuple(outputs))


def compare(have: Said, want: Said, whose: str) -> None:
    """Refuses the first argument or result that the file has otherwise than `whose` says, by its place."""
    for side, a, b in (("argument", have.inputs, want.inputs), ("result", have.outputs, want.outputs)):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                told = lambda v: f"{v.dtype}{list(v.shape)} lying as {v.layout}" + ("" if v.donated is None else f", its storage given to result {v.donated}")
                raise Refused(f"{side} {i} is {told(x)} in the program's file, and by {whose} {told(y)}")
        if len(a) != len(b):
            raise Refused(f"the program's file has {len(a)} {side}s, and {whose} {len(b)}")
