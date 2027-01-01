"""Makes the pinned text of a kernel: a JAX function, lowered for one chip, as one private StableHLO function.

`python -m tpubuild.lower` writes every kernel of `kernels/list.py` into `calls/`, or, if a server takes it, into the
emitter's crate, with that crate's table; `--check` makes them again and compares.
"""
import argparse
import contextlib
import dataclasses
import fractions
import functools
import hashlib
import importlib
import json
import pathlib
import re
import sys
from collections.abc import Callable, Sequence
from unittest import mock

import jax
import numpy as np
from jax._src import tpu_custom_call
from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir, passmanager
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import make_single_device_sharding

from tpubuild.calls import CRATE, FOLDER, SERVED
from tpubuild.targets import TARGETS, seen_as
from tpubuild import transfers

FORMAT = "coral-tpu-calls/1"

#: The newest form of a Pallas body that the pinned libtpu reads. This jaxlib writes a newer one unless it is told.
BODY_VERSION = 22


@dataclasses.dataclass(frozen=True)
class Kernel:
    """`role` is the emitter's word for the call (`CallRole` in `std/lowerings/stablehlo/src/calls.rs`); `name` holds the kernel, its sizes and the chip."""

    role: str
    name: str
    generation: str
    function: Callable
    arguments: Sequence[jax.ShapeDtypeStruct]
    #: Every number that the body was made with and that no shape says, by name: a caller compares them with its operator's words. Taken from
    #: the code that uses it, never typed a second time.
    constants: dict[str, fractions.Fraction]
    #: argument -> result that is the same pool, for the pools and stores
    returned: dict[int, int] = dataclasses.field(default_factory=dict)
    #: Gives steps with real tables, (what, operands), in which every transfer is followed before the text is written (`transfers.py`). A kernel without transfers has none.
    steps: Callable[[], list] | None = None
    #: Whether a server takes it: its text then stands in the emitter's crate, with an entry in that crate's table.
    served: bool = False


def _calls(operation) -> list:
    found = []
    for region in operation.regions:
        for block in region:
            for op in block:
                found += [op.operation] if op.OPERATION_NAME == "func.call" else _calls(op.operation)
    return found


def _inline(module) -> None:
    """Puts the body of every function that `@main` calls in place of the call, since a text holds one function. The pinned jaxlib has no
    inliner for these calls: its pass `inline` leaves them standing."""
    functions = {op.name.value: op for op in module.body if op.OPERATION_NAME == "func.func"}
    main = functions.pop("main")
    while calls := _calls(main.operation):
        for call in calls:
            body = functions[call.attributes["callee"].value].operation.clone(ir.InsertionPoint(main.operation))
            (block,) = body.regions[0]
            for inner, outer in zip(block.arguments, call.operands, strict=True):
                inner.replace_all_uses_with(outer)
            *ops, end = block
            for op in ops:
                op.operation.move_before(call)
            for outer, inner in zip(call.results, end.operands, strict=True):
                outer.replace_all_uses_with(inner)
            call.erase()
            body.erase()
    for function in functions.values():
        function.operation.erase()


class Transfer(Exception):
    """A kernel moves an array in a way that no pinned text may."""


def _root(ref):
    """The array that a view of it was made from."""
    while (under := getattr(ref, "ref", None)) is not None:
        ref = under
    return ref


@contextlib.contextmanager
def _transfers_in_time():
    """While this holds, a kernel is refused as it is traced if it transfers into an array that the call is given to read, which is no result: the caller's pool would change without a word in the text."""
    transfer, call = pltpu.make_async_copy, pl.pallas_call
    read = []

    def checked_transfer(source, target, *rest, **named):
        if source is not target and any(_root(target) is r for r in read):
            raise Transfer("a transfer into an array that the call only reads")
        return transfer(source, target, *rest, **named)

    def checked_call(body, *args, input_output_aliases=None, **named):
        kept = input_output_aliases or {}

        def given(*operands):
            count = len(jax.tree_util.tree_leaves(operands))

            @functools.wraps(body)  # its name stands in the text
            def seen(*refs, **scratches):
                leaves = jax.tree_util.tree_leaves(refs, is_leaf=lambda x: hasattr(x, "aval") or hasattr(x, "ref"))
                read[:] = [_root(r) for i, r in enumerate(leaves[:count]) if i not in kept]
                return body(*refs, **scratches)

            return call(seen, *args, input_output_aliases=kept, **named)(*operands)

        return given

    with mock.patch.object(pltpu, "make_async_copy", checked_transfer), mock.patch.object(pl, "pallas_call", checked_call):
        yield


def _followed(kernel: Kernel) -> None:
    """Every transfer of a kernel is followed before its text is written. The tests follow those of all pinned kernels, whose texts stand."""
    if kernel.steps:
        transfers.follow(kernel.name, kernel.function, kernel.steps(), kernel.generation)
        return
    with seen_as(TARGETS[f"{kernel.generation}-1"]):
        _none_unfollowed(kernel)


def _none_unfollowed(kernel: Kernel) -> None:
    """Refuses a kernel that transfers and whose transfers nobody can follow. Each making of the pinned texts asks it, `--check` too, so that no pinned kernel is left out of the rule."""
    if not kernel.steps and any("dma_start" in body for body in transfers.bodies(kernel.function, kernel.arguments)):
        raise Transfer(f"{kernel.name}: it transfers, and gives no steps in which its transfers can be followed (`Kernel.steps`)")


class Held(Exception):
    """A text says where an array is held."""


def _held_nowhere(kernel: Kernel, main) -> None:
    """Refuses the text if a call of a kernel in it says in which memory an operand or a result is held. No kernel here asks for that, and no compiler would tell it as a fault: such an array would leave the fast memory."""
    for number, op in enumerate(op for op in main.entry_block if op.operation.name == "stablehlo.custom_call"):
        said = json.loads(op.attributes["backend_config"].value)["custom_call_config"]
        for key in ("input_memory_space_colors", "output_memory_space_colors"):
            if said.get(key):
                raise Held(f"{kernel.name}: call {number} says where an array is held: {key} {said[key]}")


def text_of(kernel: Kernel) -> str:
    """The kernel's function. The same text every time, and nothing in it of the folder it was made in."""
    older = mock.patch.object(tpu_custom_call, "ir_version_override", lambda: BODY_VERSION)
    with seen_as(TARGETS[f"{kernel.generation}-1"]) as devices, older, _transfers_in_time():
        at = make_single_device_sharding(devices[0])
        arguments = [jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=at) for a in kernel.arguments]
        # A table of numbers has to stand in the text: by itself JAX makes one more argument of it, which no caller knows of.
        inside = mlir.LoweringParameters(hoist_constants_as_args=False)
        module = jax.jit(kernel.function, keep_unused=True).trace(*arguments).lower(_private_parameters=inside).compiler_ir("stablehlo")
        with module.context:
            _inline(module)
            passmanager.PassManager.parse("builtin.module(strip-debuginfo)").run(module.operation)
            functions = [op for op in module.body if op.OPERATION_NAME == "func.func"]
            if [f.name.value for f in functions] != ["main"]:
                raise RuntimeError(f"{kernel.name}: functions {[f.name.value for f in functions]} are left beside @main")
            main = functions[0]
            if len(main.arguments) != len(arguments):
                raise RuntimeError(f"{kernel.name}: the text takes {len(main.arguments)} arguments, the kernel {len(arguments)}")
            _held_nowhere(kernel, main)
            for attribute in ("arg_attrs", "res_attrs"):
                if attribute in main.operation.attributes:
                    del main.operation.attributes[attribute]
            main.operation.attributes["sym_name"] = ir.StringAttr.get(kernel.name)
            main.operation.attributes["sym_visibility"] = ir.StringAttr.get("private")
            text = main.operation.get_asm(enable_debug_info=False, large_elements_limit=None)
    # Where the Python lines stood: a private path, and another one on every host. The compiler does not need it.
    text = re.sub(r", \\22debug_locations\\22: \\22[^\\]*\\22", "", text)
    for word in ("debug_locations", "sdy.", "mhlo.sharding"):
        if word in text:
            raise RuntimeError(f"{kernel.name}: {word} is left in the text")
    return text.rstrip("\n") + "\n"


def exact(number: float) -> fractions.Fraction:
    """The number as its source writes it: 1e-6 is one in a million, not the float beside it."""
    return fractions.Fraction(repr(number))


def _type(a) -> dict:
    words = {"float32": "f32", "bfloat16": "bf16", "int32": "i32", "uint16": "ui16", "uint32": "ui32", "int8": "i8", "uint8": "ui8", "float8_e4m3fn": "f8E4M3FN"}
    return {"dtype": words[np.dtype(a.dtype).name], "shape": list(a.shape)}


def row_of(kernel: Kernel, text: str) -> dict:
    with seen_as(TARGETS[f"{kernel.generation}-1"]):
        results = jax.tree.leaves(jax.eval_shape(kernel.function, *kernel.arguments))
    for i, o in kernel.returned.items():
        if _type(kernel.arguments[i]) != _type(results[o]):
            raise RuntimeError(f"{kernel.name}: argument {i} comes back as another type")
    return {
        "role": kernel.role,
        "name": kernel.name,
        "generation": kernel.generation,
        "file": f"{kernel.name}.mlir",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "inputs": [_type(a) for a in kernel.arguments],
        "outputs": [_type(r) for r in results],
        "constants": {k: [v.numerator, v.denominator] for k, v in sorted(kernel.constants.items())},
        "returned": [[i, o] for i, o in sorted(kernel.returned.items())],
    }


ELEMENTS = {"bf16": "Bf16", "f32": "F32", "i32": "I32", "ui8": "U8", "ui16": "U16", "ui32": "U32"}


def table_of(rows: list[dict]) -> str:
    """The served kernels as the emitter's crate has them built in."""
    types = lambda side: "&[" + ", ".join(f"(Element::{ELEMENTS[t['dtype']]}, &{t['shape']})" for t in side) + "]"
    text = [
        "//! The kernels that a server takes, each with its text. Made by `python -m tpubuild.lower` in",
        "//! `tools/tpubuild`, whose `--check` compares it: change the kernels' `pins.py` and not this.",
        "use super::{CallRole, Generation, Served};",
        "use crate::ir::Element;",
        "",
        "#[rustfmt::skip]",
        "pub(crate) const SERVED: &[Served] = &[",
    ]
    for row in rows:
        digest = ", ".join(f"0x{b:02x}" for b in bytes.fromhex(row["sha256"]))
        constants = ", ".join(f'("{name}", {over}, {under})' for name, (over, under) in row["constants"].items())
        text += [
            "    Served {",
            f"        role: CallRole::{''.join(w.capitalize() for w in row['role'].split('_'))},",
            f'        name: "{row["name"]}",',
            f"        generation: Generation::{row['generation'].capitalize()},",
            f"        sha256: [{digest}],",
            f"        inputs: {types(row['inputs'])},",
            f"        outputs: {types(row['outputs'])},",
            f"        constants: &[{constants}],",
            f'        text: include_str!("../../calls/{row["file"]}"),',
            "    },",
        ]
    return "\n".join([*text, "];", ""])


def files_of(kernels: list[Kernel]) -> dict[pathlib.Path, str]:
    """Every file that says what the pinned kernels are: two folders of texts with their lists, and the table of the emitter's crate."""
    made = {}
    for kernel in kernels:
        with seen_as(TARGETS[f"{kernel.generation}-1"]):
            _none_unfollowed(kernel)
    for folder, served in ((FOLDER, False), (SERVED, True)):
        texts = {k.name: (k, text_of(k)) for k in kernels if k.served == served}
        listed = [row_of(k, t) for _, (k, t) in sorted(texts.items())]
        made |= {folder / f"{name}.mlir": text for name, (_, text) in texts.items()}
        made[folder / "calls.json"] = json.dumps({"format": FORMAT, "calls": listed}, indent=1) + "\n"
        if served:
            made[CRATE / "src" / "calls" / "served.rs"] = table_of(listed)
    return made


def main() -> int:
    parser = argparse.ArgumentParser(prog="tpubuild.lower", description=__doc__)
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 if a file differs from what is made")
    args = parser.parse_args()
    kernels = importlib.import_module("kernels.list").kernels()
    if not kernels or len({k.name for k in kernels}) != len(kernels):
        raise RuntimeError(f"{len(kernels)} kernels, {len({k.name for k in kernels})} names")
    files = files_of(kernels)
    there = {p for folder in (FOLDER, SERVED) if folder.is_dir() for p in folder.iterdir()}
    if args.check:
        wrong = sorted(str(p) for p in there | files.keys() if not p.is_file() or files.get(p) != p.read_text())
        print(f"lower: {len(kernels)} kernels made again, {len(wrong)} files differ {wrong}")
        return 1 if wrong else 0
    unchanged = {p.stem for p in there if p.suffix == ".mlir" and files.get(p) == p.read_text()}
    for kernel in kernels:
        if kernel.name not in unchanged:
            _followed(kernel)
    for old in there - files.keys():
        old.unlink()
    for file, text in files.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    print(f"lower: {len(kernels)} kernels written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
