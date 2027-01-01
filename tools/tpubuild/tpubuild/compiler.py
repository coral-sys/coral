"""One call of libtpu's compiler."""
import collections
import dataclasses
import functools
import io
import math
import pathlib
import re
import tempfile

import ml_dtypes
import numpy as np
from jax._src.interpreters import mlir
from jax._src.lib import _jax
from jax._src.lib import xla_client
from jax._src.lib.mlir import ir

from tpubuild import regions, said
from tpubuild.folder import Refused, envelope
from tpubuild.memory import give_back
from tpubuild.targets import TARGETS, Target


@dataclasses.dataclass(frozen=True)
class Value:
    """An argument or a result of a program: one chip's part."""

    dtype: str
    shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class Signature:
    inputs: tuple[Value, ...]
    outputs: tuple[Value, ...]
    #: argument -> the result that takes its storage
    donated: dict[int, int]
    #: Those of `donated` whose numbers the text never reads: the program takes their storage alone.
    unread: frozenset[int] = frozenset()


@dataclasses.dataclass(frozen=True)
class Compiled:
    program: bytes
    signature: Signature
    compiler: str
    #: Bytes on one chip: all arguments, and what the program needs beside them and the results, on-chip memory not counted.
    arguments: int
    temporary: int
    #: The bytes that the loaded program itself takes.
    code: int
    #: What of each kept array is copied as a whole, by argument.
    copied: dict[int, "Copied"]
    #: The sums of float parts over the chips; None if nothing is asked of these chips.
    sums: "Sums | None"
    #: How each argument and result lies on the chip: the order of its axes and its tiles, in libtpu's words.
    input_layouts: tuple[str, ...]
    output_layouts: tuple[str, ...]
    #: the compiled program as text
    hlo: str
    #: How many calls of pinned kernels it has, each with its fast memory to itself.
    clear: int
    #: What `regions` read of it, if it has any.
    plan: tuple[str, str, str] | None
    #: The sizes of the arrays that libtpu was told to leave in the large memory; None if it was told nothing.
    stay: tuple[int, ...] | None


DTYPES = frozenset("i1 i8 i32 i64 ui8 ui16 ui32 bf16 f16 f32 f8E4M3FN".split())


#: What a text may say of an argument.
ATTRIBUTES = frozenset({"tf.aliasing_output"})
NUMPY = {"i1": np.bool_, "i8": np.int8, "i32": np.int32, "i64": np.int64, "ui8": np.uint8, "ui16": np.uint16, "ui32": np.uint32, "bf16": ml_dtypes.bfloat16, "f16": np.float16, "f32": np.float32, "f8E4M3FN": ml_dtypes.float8_e4m3fn}


def _value(ty) -> Value:
    if not isinstance(ty, ir.RankedTensorType) or not ty.has_static_shape:
        raise Refused(f"@main: {ty} is no tensor of a fixed shape")
    dtype = str(ty.element_type)
    if dtype not in DTYPES:
        raise Refused(f"@main: element type {dtype}")
    return Value(dtype, tuple(ty.shape))


def _signature(module, target: Target) -> Signature:
    attributes = module.operation.attributes
    for name, wanted in (("mhlo.num_replicas", target.chips), ("mhlo.num_partitions", 1)):
        have = attributes[name].value if name in attributes else None
        if have != wanted:
            raise Refused(f"{name} is {have}, and {target.name} takes {wanted}")
    mains = [op for op in module.body if op.OPERATION_NAME == "func.func" and op.name.value == "main"]
    if len(mains) != 1:
        raise Refused(f"{len(mains)} functions @main")
    main = mains[0]
    inputs = tuple(_value(t) for t in main.type.inputs)
    outputs = tuple(_value(t) for t in main.type.results)
    donated = {}
    for i, attrs in enumerate(main.arg_attrs if "arg_attrs" in main.operation.attributes else ()):
        for named in attrs:
            if named.name not in ATTRIBUTES:
                raise Refused(f"argument {i}: attribute {named.name}")
            if named.name == "tf.aliasing_output":
                donated[i] = named.attr.value
    if len(set(donated.values())) != len(donated):
        raise Refused("two arguments give their storage to one result")
    for i, o in donated.items():
        if not 0 <= o < len(outputs) or inputs[i] != outputs[o]:
            raise Refused(f"argument {i} gives its storage to result {o}, which is not of its type")
    unread = frozenset(i for i in donated if _unread(main.entry_block.arguments[i]))
    return Signature(inputs, outputs, donated, unread)


def _unread(value) -> bool:
    """Whether nothing takes a number of `value`: at most it is given other shapes that nobody uses."""
    owners = [getattr(use.owner, "operation", use.owner) for use in value.uses]
    return all(op.name == "stablehlo.reshape" and _unread(op.results[0]) for op in owners)


CASTS = ("stablehlo.bitcast_convert", "stablehlo.convert")
#: An operation of these gives the first operand back, changed in places or under another shape.
PASSES_ON = ("stablehlo.reshape", "stablehlo.scatter", "stablehlo.dynamic_update_slice")


def kept(signature: Signature) -> list[int]:
    """The arguments that surely are pools or stores: a result takes their storage. The element type says nothing: step values and weights
    stand as `ui16` at a program's border too. So a pool that a program only reads is not known here, and not judged: libtpu may well bring
    a borrowed array into the chip's fast memory by itself, which changes no bit."""
    return sorted(signature.donated)


def _no_whole_cast(module, signature: Signature) -> None:
    """A cast of a kept array makes a second one, and a bf16 array that passes through changes bits that nobody wrote."""
    functions = {op.name.value: op for op in module.body if op.OPERATION_NAME == "func.func"}
    entry = functions["main"].entry_block.arguments
    for i in kept(signature):
        values, seen = [entry[i]], set()
        while values:
            for use in values.pop().uses:
                op = getattr(use.owner, "operation", use.owner)
                if (op, use.operand_number) in seen:
                    continue
                seen.add((op, use.operand_number))
                if op.name in CASTS:
                    raise Refused(f"argument {i}, a kept array, is cast as a whole ({op.name}): cast the rows, or inside the kernel")
                if op.name in PASSES_ON and use.operand_number == 0:
                    values.append(op.results[0])
                elif op.name == "func.call":
                    values.append(functions[op.attributes["callee"].value].entry_block.arguments[use.operand_number])
                elif op.name == "stablehlo.while":  # each turn has it as an argument of the body and of the condition, and what the loop gives stands at the same place
                    values += [region.blocks[0].arguments[use.operand_number] for region in op.regions] + [op.results[use.operand_number]]


BITS = {"i1": 8, "i8": 8, "ui8": 8, "f8E4M3FN": 8, "ui16": 16, "bf16": 16, "f16": 16, "i32": 32, "ui32": 32, "f32": 32, "i64": 64}
#: The floor of `_no_copy`, which guards time and memory alone: below it a copy of an integer array costs nothing that anybody sees, and it
#: changes no bit. The bits are guarded by `_no_whole_cast`, which has no floor. So never raise this one, or give that one a floor, to let a
#: program pass whose bits are in question.
SMALL = 1 << 20


#: What may stand on a kept array's way and give an array of its length: it changes the array in place or names it anew.
IN_PLACE = frozenset("bitcast dynamic-update-slice scatter custom-call parameter get-tuple-element copy-done".split())
#: What makes a second array of its length. A `reshape` that is left in a compiled program is one: where only the name changes libtpu writes `bitcast`, and rows of 64 numbers lie otherwise in
#: tiles of 128 than rows of 128 do, so the whole array is laid anew.
COPIES = frozenset("copy copy-start reshape convert bitcast-convert transpose".split())
#: What takes a piece of an array, and what passes a piece on.
CUTS = frozenset("slice slice-start dynamic-slice".split())
PIECE_ON = frozenset("slice-done custom-call-update custom-call-done bitcast reshape copy copy-start copy-done get-tuple-element".split())
LINE = re.compile(r"^(?:ROOT )?%?([\w.\-]+) = ((?:[(), ]|/\*.*?\*/)*\w+\[([\d,]*)\].*?) ([a-z][a-z\-]*)\((.*)$")


#: The largest kept store that a program may bring into the chip's fast memory and back. **A limit of time, not of trust**: whole numbers that the text does not write
#: keep their bits wherever the compiler lays them. The stores that are let today have 3 MiB; a step with places for 256 requests can make 44 such copies,
#: 138 MB, by reckoning 0.1 ms. If a step's time says otherwise, this number falls.
FEW = 16 << 20
TYPE = re.compile(r"\w+\[[\d,]*\](?:\{[^}]*\})?")


@dataclasses.dataclass(frozen=True)
class Copied:
    """How the compiled program copies a kept array as a whole."""

    total: int  # bytes, all copies together
    number: int
    first: str  # the first line that copies it
    #: Whether each copy is one operation that brings the whole array from the main memory into the fast one, or back. libtpu counts the main memory alone as a
    #: program's temporary memory, so no other copy may hide behind that number.
    between: bool


def _between(op: str, line: str, fast: set[str], operand: str) -> bool:
    """Whether this copy has one side in the chip's fast memory, `S(1)`, and the other in its main memory."""
    types = TYPE.findall(line.split(" = ", 1)[1].split(f" {op}(", 1)[0])
    if op == "copy-start":  # it names the new array, the old one and a word of its own
        return len(types) == 3 and ("S(1)" in types[0]) != ("S(1)" in types[1])
    return op == "copy" and len(types) == 1 and ("S(1)" in types[0]) != (operand in fast)


def _handed_back(op: str, line: str) -> list[int]:
    """The lengths of the arrays that an operation on another unit of the chip gives, which libtpu starts, feeds and ends apart: its type is `((what it reads), what it gives, (its own marks))`."""
    parts, depth, at = [""], 0, line.split(" = ", 1)[1].split(f" {op}(", 1)[0].strip()
    for c in at[1:-1]:
        depth += (c in "([{") - (c in ")]}")
        if c == "," and not depth:
            parts.append("")
        else:
            parts[-1] += c
    if at[0] + at[-1] != "()" or len(parts) != 3 or not parts[0].strip().startswith("("):
        raise RuntimeError(f"libtpu writes an operation on another unit in another form: {line[:200]}")
    return [math.prod(int(n) for n in d.split(",") if n) for part in parts[1:] for d in re.findall(r"\w+\[([\d,]*)\]", part)]


def _entry(hlo: str):
    """The operations of each computation of libtpu's text, and those of the entry: name, length of the (first) result, operation, rest, line."""
    computations, entry, lines = {}, None, None
    for line in hlo.splitlines():
        if line.endswith("{") and ") -> " in line and not line.startswith(" "):
            name = line.removeprefix("ENTRY ").split(" ", 1)[0].lstrip("%")
            lines = computations[name] = []
            entry = lines if line.startswith("ENTRY ") else entry
        elif lines is not None and " = " in line:
            found = LINE.match(line.strip())
            if not found:
                raise RuntimeError(f"a line of libtpu's text cannot be read: {line.strip()[:200]}")
            lines.append((found[1], math.prod(int(n) for n in found[3].split(",") if n), found[4], found[5], line.strip()))
    if not entry:
        raise RuntimeError("libtpu's text of the program has no entry that can be read")
    return computations, entry


def moved(hlo: str, signature: Signature) -> dict[int, Copied]:
    """What the compiled program copies of each kept array as a whole: each is followed from the
    argument to its own place among the results. It may be copied in one piece or fetched in several that are joined again.
    Addresses, aliases and temporary memory do not show such a copy: one that fits the chip's fast memory is not counted there.
    An operation on the way that is not known here is refused by its name, and so is an array that is lost on the way. This reads libtpu's
    own text of the optimized program, whose form may change with a version, so every build first has a planted copy refused
    (`prove_no_copy`).
    The last step of every change of this check is a build of all the texts that the emitter gives for a real model: its first form refused
    programs that copy nothing."""
    computations, entry = _entry(hlo)
    copied = {}
    for i in kept(signature):
        value = signature.inputs[i]
        count = math.prod(value.shape)
        size = count * BITS[value.dtype] // 8
        # No old number of an unread array is anywhere in the program, so none can be copied.
        if size < SMALL or i in signature.unread:
            continue
        own = {name for name, _, op, rest, _ in entry if op == "parameter" and rest.startswith(f"{i})")}
        if len(own) != 1:
            raise RuntimeError(f"argument {i} is not in libtpu's text of the program")
        way = _followed(computations, entry, f"argument {i}, a kept array,", count, own, {}, signature.donated[i])
        if way.number:
            copied[i] = Copied(way.number * size, way.number, way.first, way.between)
    return copied


@dataclasses.dataclass
class _Way:
    """What was met on a kept array's way through one computation."""

    number: int = 0
    first: str | None = None
    between: bool = True

    def copies(self, line: str, between: bool, number: int = 1) -> None:
        self.number, self.first, self.between = self.number + number, self.first or line, self.between and between


def _followed(computations, lines, what: str, count: int, own: set[str], places: dict[str, int], at: int) -> _Way:
    """Follows an array of `count` numbers through `lines`, one computation, to place `at` of what it gives. `own`: its names; `places`: groups in which it stands, and where."""
    way, root = _Way(), None
    #: Results that are a group of arrays, the kept one perhaps among them; and pieces of it.
    groups, pieces = set(), set()
    fast = {name for name, _, op, _, line in lines if "S(1)" in line.split(" = ", 1)[1].split(f" {op}(", 1)[0]}
    for name, held, op, rest, line in lines:
        operands = re.findall(r"%([\w.\-]+)", rest.split("), ", 1)[0])
        if line.startswith("ROOT "):
            root = (name, op, operands)
        grouped = line.split(" = ", 1)[1].startswith("(")
        if op == "tuple":
            found = [k for k, o in enumerate(operands) if o in own]
            if len(found) > 1 and not line.startswith("ROOT "):
                raise Refused(f"{what} stands at {len(found)} places of one group, which this check cannot follow: {line[:160]}")
            places |= {name: k for k in found}
            continue
        if op == "get-tuple-element" and operands[0] in places:
            if re.search(r"index=(\d+)", rest)[1] == str(places[operands[0]]):
                own.add(name)
            continue
        if op == "while" and operands[0] in places:
            place = places[operands[0]]
            condition, body = (computations[re.search(rf"{part}=%?([\w.\-]+)", rest)[1]] for part in ("condition", "body"))
            if any(o == "get-tuple-element" and re.search(r"index=(\d+)", r)[1] == str(place) for _, _, o, r, _ in condition):
                raise Refused(f"{what} is read by the condition of a loop: {line[:160]}")
            turn = _followed(computations, body, what, count, set(), {n: place for n, _, o, _, _ in body if o == "parameter"}, place)
            if turn.number:  # libtpu's text does not say how many turns there are, so the bytes are not known; and a copy in each turn is what a loop over the layers must not have
                raise Refused(f"{what} is copied by the compiled program in each turn of a loop, {turn.number} times: {turn.first[:160]}")
            places[name] = place
            continue
        called = re.findall(r"(?:calls|body|condition|to_apply)=%?([\w.\-]+)", rest)
        inner = [(o, n, text) for c in called for _, n, o, _, text in computations[c]]
        if not (own | groups).intersection(operands):
            if places.keys() & set(operands):
                raise Refused(f"{what} passes through {op} in a group, which this check does not know: {line[:160]}")
            if pieces.intersection(operands):
                joins = op == "concatenate" or 'custom_call_target="ConcatBitcast"' in rest or any(o == "concatenate" and n == count for o, n, _ in inner)
                if held == count and joins:
                    own.add(name)
                    way.copies(line, False)
                elif op in PIECE_ON:
                    pieces.add(name)
            continue
        if op in CUTS:
            pieces.add(name)
            continue
        if op in ("custom-call-start", "custom-call-update"):
            # A gather that the chip's other unit makes while this one works on: libtpu hands it the array where it begins or where it is fed. It reads the array and gives rows; were they as long as
            # the array, that is a second one.
            if max(_handed_back(op, line), default=0) >= count:
                way.copies(line, False)
            pieces.add(name)
            continue
        for o, n, text in [(op, held, line), *inner]:
            if o == "fusion" or n != count and not (o == op and grouped):
                continue
            if o in COPIES:
                way.copies(text, text is line and _between(op, line, fast, operands[0]))
            elif o not in IN_PLACE:
                raise Refused(f"{what} passes through {o}, which this check does not know: {text[:160]}")
        if grouped:
            groups.add(name)
        elif held == count:
            own.add(name)
    name, op, operands = root
    arrived = operands[at] in own if op == "tuple" else name in own or name in groups or places.get(name) == at
    if not arrived:
        raise Refused(f"{what} is lost on its way to result {at}: this check cannot say whether it is copied")
    return way


def _no_copy(hlo: str, signature: Signature) -> dict[int, Copied]:
    """Refuses every copy but one: a small store of whole numbers, brought whole into the fast memory and back."""
    copied = moved(hlo, signature)
    for i, made in copied.items():
        value, why = signature.inputs[i], []
        if not value.dtype.startswith(("i", "ui")):
            why.append("it has no whole numbers")
        if math.prod(value.shape) * BITS[value.dtype] // 8 > FEW:
            why.append(f"it has over {FEW} bytes")
        if not made.between:
            why.append("not each copy brings it whole into the fast memory or back")
        if why:
            raise Refused(f"argument {i}, a kept array, is copied by the compiled program, {made.total} bytes in all ({'; '.join(why)}): {made.first[:160]}")
    return copied


#: The chips whose programs add the chips' parts of a float array in bf16, all rows in one step. Of others that is not asked.
WHOLE_SUMS = frozenset({"v6e"})
FLOATS = re.compile(r"\b(?:bf16|f16|f32|f64)\[[\d,]*\]")
#: How libtpu names the computation of a sum that it takes apart (a scatter, and a gather behind it), and of a gather by itself.
SCATTERS, GATHERS = re.compile(r"(?:all-reduce-scatter|reduce-scatter)\b"), re.compile(r"all-gather\b")


@dataclasses.dataclass(frozen=True)
class Sums:
    """The sums of float parts over the chips that a program makes, by their type in the text."""

    #: How many are in bf16: each is whole in the compiled program.
    whole: int
    #: Those in another type, of a text that was let have them: type -> how many. And how many of them the compiled program takes apart.
    wide: dict[str, int]
    apart: int


def _adds(op) -> list[bool]:
    """Of each result of an `all_reduce`, whether it is a sum: the largest of the chips' numbers is none. A reduction of one number holds for every result."""
    block = op.regions[0].blocks[0]
    *_, end = block.operations
    made = [getattr(getattr(v.owner, "operation", v.owner), "name", "") == "stablehlo.add" for v in end.operands]
    return made * len(op.results) if len(made) == 1 else made


def _sums_of_the_text(module) -> tuple[collections.Counter, int]:
    """The sums of float parts over more than one chip that @main takes, by type, and its gathers and scatters: each as often as it is called."""
    functions = {op.name.value: op for op in module.body if op.OPERATION_NAME == "func.func"}

    @functools.cache
    def of(name: str) -> tuple[collections.Counter, int]:
        sums, joins, waiting = collections.Counter(), 0, [functions[name].operation]
        while waiting:
            for op in (getattr(o, "operation", o) for region in waiting.pop().regions for block in region for o in block):
                waiting.append(op)
                if op.name == "func.call":
                    more = of(op.attributes["callee"].value)
                    sums, joins = sums + more[0], joins + more[1]
                elif op.name in ("stablehlo.all_gather", "stablehlo.reduce_scatter"):
                    joins += 1
                elif op.name == "stablehlo.all_reduce" and not str(op.attributes["replica_groups"].type).endswith("x1xi64>"):
                    sums.update(str(r.type) for r, adds in zip(op.results, _adds(op), strict=True) if adds and FLOATS.match(f"{r.type.element_type}[]"))
        return sums, joins

    return of("main")


def _sums_of_the_program(hlo: str) -> tuple[collections.Counter, collections.Counter, int]:
    """The arrays of floats that the compiled program adds over the chips: those in one step, and the pieces of those that it takes apart, by type; and its gathers and scatters."""
    computations = _entry(hlo)[0]

    def sums(op: str, rest: str, line: str) -> list[str]:
        """The arrays of floats that this all-reduce adds. libtpu may join several into one: with a reduction of one number, which then holds for each array, or with one that has a result for each."""
        arrays = re.findall(r"\b(\w+\[[\d,]*\])", line.split(" = ", 1)[1].split(f" {op}(", 1)[0])
        operands = re.findall(r"%[\w.\-]+", rest.split(")", 1)[0])
        by = re.search(r"to_apply=%?([\w.\-]+)", line)
        inside = computations.get(by[1], []) if by else []
        ops = {name: (op, re.findall(r"%([\w.\-]+)", rest.split(")", 1)[0])) for name, _, op, rest, _ in inside}
        roots = [name for name, _, _, _, text in inside if text.startswith("ROOT ")]

        def through(name: str) -> str:
            op, of = ops.get(name, ("", []))
            return through(of[0]) if op in ("convert", "bitcast") and of else op

        made = [through(x) for x in (ops[roots[0]][1] if ops[roots[0]][0] == "tuple" else roots * len(arrays))] if len(roots) == 1 else []
        # An array for each operand: a line whose type names operands beside results would be counted twice.
        if not len(arrays) == len(operands) == len(made) or not all(made):
            raise Refused(f"a reduction over the chips that this check cannot read: {line[:400]}")
        return [a for a, by in zip(arrays, made) if by == "add" and FLOATS.match(a)]

    whole, pieces, joins = collections.Counter(), collections.Counter(), 0
    for name, lines in computations.items():
        for _, _, op, rest, line in lines:
            if op in ("all-reduce", "all-reduce-start") and not GATHERS.match(name):
                (pieces if SCATTERS.match(name) else whole).update(sums(op, rest, line))
            joins += op in ("all-gather", "all-gather-start", "reduce-scatter", "reduce-scatter-start")
            joins += op == "fusion" and any(SCATTERS.match(c) or GATHERS.match(c) for c in re.findall(r"calls=%?([\w.\-]+)", rest))
    return whole, pieces, joins


def _told(sums: collections.Counter) -> str:
    return ", ".join(f"{n} x {kind}" for kind, n in sorted(sums.items())) or "none"


def _wide(sums: collections.Counter) -> collections.Counter:
    return collections.Counter({kind: n for kind, n in sums.items() if not kind.endswith("xbf16>")})


def _sums_in_bf16(module, target: Target) -> None:
    """A sum in another type is refused by its text: the form with the wide sums would come back unseen."""
    if target.generation in WHOLE_SUMS and (wide := _wide(_sums_of_the_text(module)[0])):
        raise Refused(f"the text adds float parts over the chips in another type than bf16, which {target.generation} is asked for: {_told(wide)}")


def _sums_whole(module, hlo: str, target: Target) -> Sums | None:
    """The sums of float parts over the chips, if the compiled program makes each that the text has in bf16 in one step and in bf16. libtpu
    takes a sum apart, and gathers the pieces in f32, where the text lets it work on the pieces: a barrier directly on the sum keeps it whole.
    Of a sum in another type, which only a text has that was let, it is said whether it is taken apart; libtpu may make one in bf16 of it."""
    if target.generation not in WHOLE_SUMS:
        return None
    asked, joins = _sums_of_the_text(module)
    whole, pieces, made = _sums_of_the_program(hlo)
    wide = _wide(asked)
    narrow, apart = asked.total() - wide.total(), asked.total() - whole.total()
    in_bf16 = sum(n for kind, n in whole.items() if kind.startswith("bf16["))
    # A sum in bf16 is taken apart in pieces of bf16. Where a text has both kinds, a piece in bf16 is held to be of one that has to be whole.
    broken = narrow and any(kind.startswith("bf16[") for kind in pieces)
    if broken or in_bf16 < narrow or not 0 <= apart <= wide.total() or made > joins + 2 * apart:
        raise Refused(f"the text has {asked.total()} sums of float parts over the chips ({_told(asked)}) and {joins} gathers or scatters; the compiled program has whole sums: {_told(whole)}; gathers or scatters: {made}")
    return Sums(narrow, dict(sorted(wide.items())), apart)


_PLANTED = """module @planted attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = {chips} : i32}} {{
  func.func public @main(%p: tensor<65536x256xui16> {{tf.aliasing_output = 0 : i32}}, %row: tensor<1x256xbf16>, %at: tensor<i32>) -> tensor<65536x256xui16> {{
    %z = stablehlo.constant dense<0> : tensor<i32>
    %n = stablehlo.bitcast_convert %p : (tensor<65536x256xui16>) -> tensor<65536x256xbf16>
    %w = stablehlo.dynamic_update_slice %n, %row, %at, %z : (tensor<65536x256xbf16>, tensor<1x256xbf16>, tensor<i32>, tensor<i32>) -> tensor<65536x256xbf16>
    %new = stablehlo.bitcast_convert %w : (tensor<65536x256xbf16>) -> tensor<65536x256xui16>
    return %new : tensor<65536x256xui16>
  }}
}}
"""


def prove_no_copy(target: Target) -> None:
    """Compiles a program that copies its pool of 32 MB. If that is not refused, this libtpu's text is not read rightly, and no program is taken."""
    try:
        compile_text(_PLANTED.format(chips=target.chips), target, casts=False)
    except Refused as e:
        if "is copied by the compiled program" in str(e):
            return
        raise RuntimeError(f"the planted copy is refused for another reason: {e}") from e
    raise RuntimeError("the planted copy of a pool was not found: this libtpu writes its programs in another form")


def prove_apart(target: Target, pinned: dict[str, str]) -> None:
    """Compiles a pinned kernel alone and moves one array into its fast memory, in libtpu's own plan. If that is not refused, this libtpu's plan is not read rightly, and no program is taken.
    A kernel of the target's own chips is taken first; where these have no kernel that can show it, one of the other chips is: the same library writes the plan, in the same form. If no kernel of any
    chips shows it, nothing is built."""
    for name in sorted(pinned, key=lambda n: (not n.endswith(f"_{target.generation}"), n)):
        chips = TARGETS[f"{name.rsplit('_', 1)[1]}-{target.chips}"]
        text = pinned[name].replace(f"func.func private @{name}", "func.func public @main")
        text = f"module @planted attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = {chips.chips} : i32}} {{\n{text}}}\n"
        try:
            made = compile_text(text, chips, casts=False, may_copy=True)
        except Refused as e:
            if regions.NO_REGION in str(e):
                continue
            raise
        program, _, order = made.plan
        if fault := regions.planted(*made.plan):
            try:
                regions.check(program, fault[0], order, made.clear)
            except Refused as e:
                if str(e).startswith(fault[1]):
                    return
                raise RuntimeError(f"the planted array is refused for another reason: {e}") from e
            raise RuntimeError("an array planted in a kernel's fast memory was not found: this libtpu writes its plan in another form")
    raise RuntimeError("no pinned kernel beside which an array lives: nothing to plant")


def _aliases(hlo: str) -> dict[int, int]:
    """What the compiled program says of storage that a result takes over: argument -> result."""
    head = hlo.split("\n", 1)[0]
    return {
        int(arg): int(out or 0)
        for out, arg in re.findall(r"\{(\d*)\}: \((\d+), \{\}, (?:may|must)-alias\)", head)
    }


def _raw(data: bytes) -> bytes:
    end = envelope(data)
    if not end or envelope(data[end:]):
        raise RuntimeError("JAX serialized a program in another form than the one known here")
    return data[end:]


def _default_layouts(device, signature: Signature, layouts) -> None:
    """Refuses an argument or a result that lies otherwise than the client lays an array of its type and shape by itself. The host's arrays
    lie so, and libtpu takes any array of the right size without a word: it would be read as other numbers."""
    for side, values, found in zip(("argument", "result"), (signature.inputs, signature.outputs), layouts):
        for i, (value, layout) in enumerate(zip(values, found)):
            default = str(device.client.get_default_layout(np.dtype(NUMPY[value.dtype]), value.shape, device))
            if layout != default:
                raise Refused(f"{side} {i}, {value.dtype}{list(value.shape)}, lies as {layout} in the program, and an array from the host as {default}")


def _wanted(signature: Signature, layouts) -> said.Said:
    """What the program's file has to say: types, lengths and storage as in the text, and the layouts that the library names."""
    inputs, outputs = ([said.Array(v.dtype, v.shape, lies) for v, lies in zip(*side, strict=True)] for side in zip((signature.inputs, signature.outputs), layouts))
    return said.Said(tuple(dataclasses.replace(a, donated=signature.donated.get(i)) for i, a in enumerate(inputs)), tuple(outputs))


def _kernel_calls(module) -> int:
    """How many calls of pinned kernels @main makes: those of a function as often as it is called."""
    functions = {op.name.value: op for op in module.body if op.OPERATION_NAME == "func.func"}

    @functools.cache
    def of(name: str) -> int:
        found, waiting = 0, [functions[name].operation]
        while waiting:
            for op in (getattr(o, "operation", o) for region in waiting.pop().regions for block in region for o in block):
                waiting.append(op)
                if op.name == "func.call":
                    found += of(op.attributes["callee"].value)
                found += op.name == "stablehlo.custom_call" and op.attributes["call_target_name"].value == "tpu_custom_call"
        return found

    return of("main")


def _planned(client, module, devices, options, hlo: str) -> tuple[str, str, str]:
    """The compiled program with libtpu's plan of its fast memory and the lives of its arrays, for `regions`. The plan is asked of a second
    compile, since a program that was compiled with it holds the name of the folder and the wish to write there. The two have to come out as the
    same text, else the plan is another program's."""
    with tempfile.TemporaryDirectory() as plan:
        debug = options.executable_build_options.debug_options
        debug.xla_dump_to, debug.xla_dump_hlo_as_text = plan, True
        try:
            again = client.compile(module, _jax.DeviceList(tuple(devices)), options)
        finally:
            debug.xla_dump_to = ""
        if again.hlo_modules()[0].to_string() != hlo:
            raise RuntimeError("two compiles of one text came out as two programs: the memory plan of one says nothing of the other")
        del again
        give_back()
        found = regions.files(pathlib.Path(plan))
        if regions.regions(found[0]) != regions.regions(hlo):
            raise RuntimeError("the plan's own text of the program gives the pinned calls other regions than the program that is kept")
        return found


def laid_bytes(value: Value, layout: str) -> int:
    """What an array takes on the chip as it lies: its two innermost axes are filled up to whole tiles. `layout` is libtpu's: `{2,0,1:T(32,128)(4,1)}`, the innermost axis first."""
    found = re.fullmatch(r"\{([\d,]*)(?::T\(([\d,]+)\)(?:\(\d+,1\))?)?\}", layout)
    if not found:
        raise RuntimeError(f"libtpu writes a layout in another form: {layout}")
    lies = [value.shape[int(a)] for a in found[1].split(",") if a]
    for k, tile in enumerate(reversed([int(t) for t in (found[2] or "").split(",") if t])):
        if k < len(lies):
            lies[k] = -(-lies[k] // tile) * tile
    return math.prod(lies) * BITS[value.dtype] // 8


def _stay(device, signature: Signature) -> tuple[int, ...]:
    """The sizes of this program's stores as they lie. libtpu is told that arrays of just these sizes stay in the large memory. It chooses arrays by size, so another one of the same size stays there too: a matter of time alone."""
    layout = lambda v: str(device.client.get_default_layout(np.dtype(NUMPY[v.dtype]), v.shape, device))
    return tuple(n for n in sorted({laid_bytes(signature.inputs[i], layout(signature.inputs[i])) for i in kept(signature)}) if n >= SMALL // 2)


def compile_text(text: str, target: Target, casts: bool = True, may_copy: bool = False, wide_sums: bool = False, stores_stay: bool = False) -> Compiled:
    """`text` as a program for `target`: one replica a chip, replica `r` on chip `r`, so that every shape is one chip's.
    `casts=False` leaves the text check of casts out, for the planted copy alone. `may_copy=True`
    only says what is copied: for the tests and what is planted. `wide_sums=True` lets it add the chips'
    parts in another type than bf16, and only says how many and whether they are taken apart.
    `stores_stay=True` tells libtpu to leave the kept arrays in the large memory. It is a word on where arrays lie and changes no number; `_no_copy` judges what comes of it."""
    devices = target.devices()
    n = target.chips
    options = xla_client.CompileOptions()
    build = options.executable_build_options
    options.num_replicas = build.num_replicas = n
    options.num_partitions = build.num_partitions = 1
    build.device_assignment = xla_client.DeviceAssignment.create(np.arange(n).reshape(n, 1))
    with mlir.make_ir_context():
        try:
            module = ir.Module.parse(text)
        except ir.MLIRError as e:
            raise Refused(f"no StableHLO: {e}") from e
        signature = _signature(module, target)
        if casts:
            _no_whole_cast(module, signature)
        if not wide_sums:
            _sums_in_bf16(module, target)
        client = devices[0].client
        stay = _stay(devices[0], signature) if stores_stay else None
        if stay:
            word = "".join(f"overrides{{hlo_position_matcher{{size_gte:{n},size_lte:{n}}}keep_in_default_memory{{}}}}" for n in stay)
            options.env_option_overrides = [("xla_tpu_msa_tensor_overrides", word)]
        made = client.compile(module, _jax.DeviceList(tuple(devices)), options)
        hlo = made.hlo_modules()[0].to_string()
        # All that is asked of the one program comes before the second compile: a text that is refused is compiled once, and the program does not lie in memory beside the making of the other. V4's step of
        # 1,024 rows takes 20 GB to compile.
        taken = _aliases(hlo)
        if taken != signature.donated:
            raise Refused(f"the text donates {signature.donated}, the program {taken}")
        copied = moved(hlo, signature) if may_copy else _no_copy(hlo, signature)
        sums = _sums_whole(module, hlo, target)
        size = made.get_compiled_memory_stats()
        layouts = [tuple(str(x) for x in found) for found in (made.get_parameter_layouts(), made.get_output_layouts())]
        if [len(x) for x in layouts] != [len(signature.inputs), len(signature.outputs)]:
            raise RuntimeError(f"libtpu names {[len(x) for x in layouts]} layouts")
        program = _raw(made.serialize())
        said.compare(said.read(io.BytesIO(program)), _wanted(signature, layouts), "its text")
        _default_layouts(devices[0], signature, layouts)
        del made
        give_back()
        wanted = _kernel_calls(module)
        plan = _planned(client, module, devices, options, hlo) if wanted or regions.PINNED in hlo else None
    clear = regions.check(*plan, wanted) if plan else 0
    return Compiled(program, signature, client.platform_version, size.argument_size_in_bytes, size.temp_size_in_bytes, size.generated_code_size_in_bytes, copied, sums, *layouts, hlo, clear, plan, stay)
