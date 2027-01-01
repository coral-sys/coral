"""The emitter's text of V4's rounding beside the reference's own function, bit for bit, on this machine's processor.

    same.py REFERENCE CASES      REFERENCE: `in_fp8` of deepseek4_forward.py with what it calls; CASES: the emitter's folder, of which it takes the inputs and the texts rounding-*-8* of rows of 16 bits

Both without excess precision. A zero's sign counts too, and is told apart from the rest."""
import os
import sys
from pathlib import Path

os.environ["XLA_FLAGS"] = "--xla_allow_excess_precision=false"
os.environ["JAX_PLATFORMS"] = "cpu"
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402
from jax.extend import backend  # noqa: E402
from jaxlib import _jax, xla_client  # noqa: E402

BF = jnp.bfloat16


def told(name, group, least):
    """The case's row, and what its text makes of it."""
    lines = (name / "io.txt").read_text().splitlines()
    [row] = [line.split(" ") for line in lines if line.startswith("in ")]
    assert row[3] == "bfloat16", row[3]
    x = np.array([float(w) for w in row[5:] if w]).astype(BF).reshape(eval(row[4]))
    program = backend.get_backend().compile_and_load((name / "module.mlir").read_text(), _jax.DeviceList(tuple(jax.devices()[:1])), xla_client.CompileOptions())
    made = program.execute_sharded([jax.device_put(x)]).disassemble_into_single_device_arrays()
    return x, [np.asarray(part[0]) for part in made]


def main():
    reference = {"jnp": jnp, "lax": lax, "BF": BF, "F32": jnp.float32}
    exec(Path(sys.argv[1]).read_text(), reference)
    bits = lambda a: np.asarray(a).astype(BF).view(np.uint16).reshape(-1)
    asked, bad = 0, 0
    for name in sorted(Path(sys.argv[2]).glob("rounding-*")):
        found = {"rounding-alone-8-22": (1, 22), "rounding-alone-8-33": (1, 33), "rounding-alone-8-42": (1, 42), "rounding-beside-80": (128, 22), "rounding-beside-8-33": (128, 33), "rounding-groups": (4, 22)}.get(name.name)
        if found is None:
            continue
        x, texts = told(name, *found)

        def both(x):
            codes, power = reference["in_fp8"](None, x, *found)
            scale = reference["two_to"](power)
            return (codes * scale).reshape(x.shape), codes.reshape(x.shape), scale.reshape(*x.shape[:-1], -1)

        for what, one, other in zip(("numbers", "codes", "scales"), texts, jax.jit(both)(jnp.asarray(x))):
            a, b = bits(one), bits(other)
            assert a.shape == b.shape and a.size
            zero = ((a | b) & 0x7FFF) == 0
            off = int(((a != b) & ~zero).sum())
            asked, bad = asked + a.size, bad + off
            print(f"SAME {name.name} {what}: {off} of {a.size} have other bits; {int(((a != b) & zero).sum())} zeros of the other sign", flush=True)
    print(f"SAME in all: {bad} of {asked} numbers have other bits")
    return 1 if bad or not asked else 0


if __name__ == "__main__":
    sys.exit(main())
