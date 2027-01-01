"""The text of V4's experts for one chip (src/emit/experts/tiled.rs), at its served sizes, on a processor: the module as the emitter wrote it, with the pinned kernel's function alone in another form, the same body by Pallas's interpreter.

    run_tiled_experts.py FOLDER/text-experts-call-32

Beside it stands the kernel's own trial code from the raw rows on (kernels/fp4/chosen.py `experts`), which makes its list of tiles another way, plus the shared expert's product in numpy. Exit code 0: the module gives those numbers, and five faults planted in what it is given are all seen.
What a chip alone shows: the pinned body in its own form, its addresses and its time."""
import re
import sys
import tempfile
from pathlib import Path

import run_cases

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import mlir

from kernels.fp4 import chosen, pins
from kernels.packed import products

#: This chip's experts are 64 to 95 of 256 in the module's words, and the shared expert's part is 256 wide.
FIRST, OF, WIDE = 64, 256, 4096


def twin(rows, name):
    """The kernel's function under its own name, by the interpreter, and the functions that it calls."""
    told = chosen.call
    chosen.call = lambda *a, **k: told(*a, interpret=True, **k)
    try:
        # Its tables of numbers stand in the text: by itself JAX makes one more argument of them, as tpubuild/lower.py says.
        inside = mlir.LoweringParameters(hoist_constants_as_args=False)
        text = jax.jit(pins.tiled, keep_unused=True).trace(*pins.shapes(rows)).lower(_private_parameters=inside).as_text()
    finally:
        chosen.call = told
    text = text[text.index("func.func public @main(") : text.rstrip().rindex("}")]
    others = set(re.findall(r"func\.func private @(\w+)", text))
    for other in others:  # none under a name that the module has
        text = re.sub(rf"@{other}\b", f"@twin_{other}", text)
    return text.replace("func.func public @main(", f"func.func private @{name}(", 1)


def exchanged(text, rows):
    """The module with the pinned function taken out and its twin put in."""
    name = pins.name(rows)
    begin = text.index(f"func.func private @{name}(")
    end = text.index("\n}\n", begin) + 3
    if "tpu_custom_call" not in text[begin:end] or "custom_call" in text[:begin] + text[end:]:
        raise ValueError("the pinned kernel is not the one custom call of the text")
    return text[:begin] + twin(rows, name) + "\n" + text[end:]


def given(rows):
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((rows, WIDE), np.float32), jnp.bfloat16)
    ids = np.stack([rng.permutation(256)[: pins.TOP] for _ in range(rows)]).astype(np.int32)
    ids[:, 0] = FIRST + rng.integers(0, 3, rows)  # three experts that many rows take, and their neighbours
    ids[:, 1] = FIRST + 3 + np.arange(rows) % 29
    ids[-3:] = -1
    shares = rng.random((rows, pins.TOP), np.float32)
    shapes = [a.shape for a in pins.shapes(rows)[6:]]
    weights = [np.resize(rng.integers(*(118, 130) if k % 2 else (0, 256), 1 << 20), s).astype(np.uint8) for k, s in enumerate(shapes)]
    for a in weights[::2]:  # no two experts alike
        a ^= (np.arange(len(a)) * 37 % 251).astype(np.uint8).reshape(-1, *[1] * (a.ndim - 1))
    weights[0][:, 1] ^= 0x5A  # nor a gate and its up: the numbers are drawn once for 2^20 bytes, and each of the two is a multiple of that
    if (weights[0][:, 0] == weights[0][:, 1]).all((1, 2)).any():
        raise ValueError("an expert's gate and up are the same bytes: that they are exchanged could not be seen")
    inside = np.asarray(jnp.asarray(rng.standard_normal((rows, OF), np.float32), jnp.bfloat16))
    weight = jnp.asarray(rng.standard_normal((WIDE, OF), np.float32) / 16, jnp.bfloat16)
    return x, [np.asarray(products.rounded(x, least=33)), ids, shares, *weights, inside, np.asarray(weight)]


def wanted(x, arrays):
    _, ids, shares, *weights, inside, weight = arrays
    own = chosen.experts(x, jnp.asarray(ids), jnp.asarray(shares), *map(jnp.asarray, weights), first=FIRST, parts=pins.PARTS, interpret=True)
    return np.asarray(own, np.float64), inside.astype(np.float64) @ weight.astype(np.float64).T


def main():
    folder = Path(sys.argv[1])
    text = (folder / "module.mlir").read_text()
    rows = int(re.search(rf"@experts_tiled_e{pins.EXPERTS}k{pins.TOP}r(\d+)t", text)[1])
    jax.config.update("jax_enable_x64", False)
    module = exchanged(text, rows)
    x, arrays = given(rows)
    own, product = wanted(x, arrays)
    want = own + product
    if not (np.abs(own[:-3]).max(1) > 0).all() or np.abs(own[-3:]).max() > 0:
        raise ValueError("the rows with experts have none, or the others have some: nothing is shown")
    takes = lambda all: {at: {0: (a.dtype, a, None)} for at, a in enumerate(all)}
    with tempfile.TemporaryDirectory() as at:
        (Path(at) / "module.mlir").write_text(module)
        program = run_cases.compiled(Path(at), 1)  # once for all that it is given

        def off(all):
            """The largest difference, by the size of the row; the result is rounded to eight bits."""
            ((got,),) = run_cases.run(program, 1, [], takes(all))
            if (str(got.dtype), got.shape) != ("bfloat16", want.shape):
                raise ValueError(f"a result {got.dtype} {got.shape}")
            return float((np.abs(got.astype(np.float64) - want) / np.abs(want).max(1, keepdims=True)).max())

        limit, right = 2.0**-8, off(arrays)
        print(f"{folder.name}: the module is off by {right:.2e} of a row's largest number, limit {limit:.2e}: {'right' if right <= limit else 'WRONG'}")
        ids, shares = arrays[1].copy(), arrays[2].copy()
        ids[0, 0] += 1
        shares[1, [0, 1]] = shares[1, [1, 0]]
        lost, named, up = arrays[1].copy(), arrays[1].copy(), arrays[3].copy()
        lost[2, 1] = -1
        named[-1, 0] = FIRST
        up[:, [0, 1]] = up[:, [1, 0]]
        planted = {"a row's expert is the next one": (1, ids), "two shares of a row are exchanged": (2, shares), "a choice is left out": (1, lost), "a row that is nobody's names an expert": (1, named), "gate and up are exchanged": (3, up)}
        seen = 0
        for what, (at_array, wrong) in planted.items():
            far = off([wrong if k == at_array else a for k, a in enumerate(arrays)])
            seen += far > limit
            print(f"planted, {what}: {far:.2e}, {'seen' if far > limit else 'NOT SEEN'}")
    print(f"{seen} of {len(planted)} faults seen")
    return 0 if right <= limit and seen == len(planted) else 1


if __name__ == "__main__":
    sys.exit(main())
