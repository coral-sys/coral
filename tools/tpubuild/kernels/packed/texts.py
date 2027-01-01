"""`python -m kernels.packed.texts write DIR`: every product as one StableHLO text for one chip, at V4's sizes, and the sizes in `texts.json`.
`python -m kernels.packed.texts compile DIR v5e v6e`: each text by the pinned compiler, with what it needs beside its arguments and results."""
import concurrent.futures
import functools
import json
import pathlib
import re
import sys

import jax
import jax.numpy as jnp

from kernels.packed import products

BF, F32, I32, U8 = jnp.bfloat16, jnp.float32, jnp.int32, jnp.uint8
#: A row, the numbers inside an expert, the experts of a layer, those of one chip of eight, and how many a row takes.
WIDE, INNER, EXPERTS, COUNT, CHOSEN = 4096, 2048, 256, 32, 6
#: The part of the experts that the texts are for: the second chip's.
FIRST = 32
ROWS = (32, 512)
#: (outputs, inputs, `least`): the FP8 products of a layer as one chip of eight has them, by shape.
#: 512 x 4096: the latent key and value, whole; an eighth of gate and up of the shared expert. 1024 x 4096: the low-rank query, whole.
#: 1024 x 4096 with the other least scale: one of the 8 groups of attention's result. 4096 x 1024: an eighth of the queries, or of attention's last product.
#: 4096 x 256: an eighth of the shared expert's down product.
FP8 = ((512, 4096, 33), (1024, 4096, 33), (1024, 4096, 42), (4096, 1024, 33), (4096, 256, 33))
FP8_WAYS = ("cast", "row")
FORMS = {
    "every": products.every,
    "at-once": products.at_once,
    "taken": products.taken,
    **{f"sorted-{tile}": functools.partial(products.sorted_by_expert, tile=tile) for tile in (32, 64, 128)},
}
#: Behind a form's name, in this order: `turned` for the bytes laid input by input, `exact` for the inner row in two pieces, `ties` for the planted rounding.
MORE = {"-ties": {"ties": "away"}, "-exact": {"pieces": 2}, "-turned": {"turned": True}}
AT = {
    32: ("every", "every-turned", "at-once", "at-once-turned", "taken", "taken-turned", "sorted-32-turned", "taken-turned-exact", "taken-turned-ties"),
    512: ("every", "every-turned", "at-once", "at-once-turned", "taken-turned", "sorted-64", "sorted-32-turned", "sorted-64-turned", "sorted-128-turned", "sorted-64-turned-exact"),
}


def form_of(name: str):
    options = {"first": FIRST}
    for more, option in MORE.items():
        if name.endswith(more):
            name, options = name.removesuffix(more), options | option
    return functools.partial(FORMS[name], **options)


def lying(shape, turned: bool):
    return (*shape[:-2], shape[-1], shape[-2]) if turned else shape


TURNS = 64


def again(f, outs: int):
    """`f` 64 times in one program, for a time that a call from the host does not hide. Each turn may change every operand, so no turn, and
    nothing of a turn, can be done once before the loop. `f=None`: the loop alone."""

    def program(*operands):
        def turn(_, held):
            *operands, y = held
            y = y.at[0, 0].set(operands[0][0, 0]) if f is None else f(*operands)
            never = jnp.max(jnp.abs(y.astype(F32))) > 1e37
            put = lambda a: a.at[(0,) * a.ndim].set(jnp.where(never, jnp.ones((), a.dtype), a[(0,) * a.ndim]))
            return (*map(put, operands), y)

        return jax.lax.fori_loop(0, TURNS, turn, (*operands, jnp.zeros((operands[0].shape[0], outs), BF)))[-1]

    return program


def programs() -> dict:
    """name -> function and its operands' types."""
    of = jax.ShapeDtypeStruct
    made = {}
    for r in ROWS:
        for form in AT[r]:
            lies = functools.partial(lying, turned="-turned" in form)
            operands = (of((r, WIDE), BF), of((r, CHOSEN), I32), of((r, CHOSEN), F32))
            operands += (of(lies((COUNT, 2 * INNER, WIDE // 2)), U8), of(lies((COUNT, 2 * INNER, WIDE // 32)), U8))
            operands += (of(lies((COUNT, WIDE, INNER // 2)), U8), of(lies((COUNT, WIDE, INNER // 32)), U8))
            made[f"experts-{form}-r{r}"] = form_of(form), operands
        made[f"experts-none-r{r}"] = lambda x, *_: -x, operands
        for o, i, least in FP8:
            operands = (of((r, i), BF), of((o, i), U8), of((o // 128, i // 128), U8))
            for way in FP8_WAYS:
                f = functools.partial(products.fp8, least=least, way=way)
                made[f"fp8-{o}x{i}-l{least}-{way}-r{r}"] = f, operands
                if least == 33:
                    made[f"fp8-{o}x{i}-l{least}-{way}-r{r}-again"] = again(f, o), operands
            if least == 33:
                made[f"fp8-{o}x{i}-none-r{r}-again"] = again(None, o), operands
    o, i, least = FP8[0]
    made[f"fp8-{o}x{i}-l{least}-ties-r32"] = functools.partial(products.fp8, least=least, ties="away"), (of((32, i), BF), of((o, i), U8), of((o // 128, i // 128), U8))
    for ties in ("even", "away"):
        for least in (33, 42):
            made[f"rounded-l{least}-{ties}-r32"] = functools.partial(products.rounded, least=least, ties=ties), (of((32, WIDE), BF),)
        made[f"between-{ties}-r32"] = lambda v, ties=ties: products.between(v, ties=ties)[0], (of((32, INNER), F32),)
    return made


def write(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    listed = {}
    for name, (f, operands) in programs().items():
        text = str(jax.jit(f, keep_unused=True).lower(*operands).compiler_ir("stablehlo"))
        (folder / f"{name}.mlir").write_text(text + "\n")
        listed[name] = [[str(a.dtype), list(a.shape)] for a in operands]
    (folder / "texts.json").write_text(json.dumps(listed, indent=1) + "\n")
    print(f"write: {len(listed)} texts")


def compile_all(folder: pathlib.Path, generations: list[str]) -> int:
    from tpubuild.compiler import compile_text
    from tpubuild.targets import TARGETS

    names, bad, done = list(json.loads((folder / "texts.json").read_text())), 0, 0

    for generation in generations:
        # The first call loads libtpu, which two threads cannot do at once.
        TARGETS[f"{generation}-1"].devices()

    def one(at):
        generation, name = at
        try:
            return at, compile_text((folder / f"{name}.mlir").read_text(), TARGETS[f"{generation}-1"])
        except Exception as e:
            return at, e

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for (generation, name), made in pool.map(one, [(g, n) for g in generations for n in names]):
            if isinstance(made, Exception):
                bad += 1
                print(f"FAILED {generation} {name}: {type(made).__name__}: {str(made)[:300]!r}", flush=True)
                continue
            done += 1
            # The compiler's own guess, by computation: a loop's body counts once here.
            loops = {}
            where = ""
            for line in made.hlo.splitlines():
                if line.endswith("{") and ") -> " in line:
                    where = line.removeprefix("ENTRY ").split(" ", 1)[0]
                for n in re.findall(r'"estimated_cycles":"(\d+)"', line):
                    loops[where] = loops.get(where, 0) + int(n)
            cycles = " ".join(str(n) for n in sorted(loops.values(), reverse=True)[:4])
            print(f"{generation} {name}: beside arguments and results {made.temporary / 2**20:.1f} MiB, program {made.code / 2**20:.1f} MiB, cycles {cycles}", flush=True)
    print(f"compile: {done} of {len(names) * len(generations)} texts compiled")
    return bad != 0 or done == 0


if __name__ == "__main__":
    command, folder, *rest = sys.argv[1:]
    sys.exit(write(pathlib.Path(folder)) if command == "write" else compile_all(pathlib.Path(folder), rest))
