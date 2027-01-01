"""What V4's rounding costs by libtpu's own estimate, without a chip: the emitter's text beside the reference's form by a number's bits.

    costs.py FOLDER      the emitter's cases, of which it reads size-quant-mx-<rows> and size-mx-codes-<rows>

One v6e chip, rows of 4,096 numbers of bf16, groups of 128. `alone` only turns each number's sign: what bringing the rows in and out costs."""
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import lax

from tpubuild import compiler, targets

BF, GROUP, LEAST = jnp.bfloat16, 128, 33


def two_to(power):
    return lax.bitcast_convert_type(((power + 127) << 7).astype(jnp.uint16), BF)


def by_bits(x):
    """Rows of 16 bits in the 8-bit format: the codes, and each group's power of two."""
    y = x.reshape(*x.shape[:-1], -1, GROUP)
    bits = lambda a: lax.bitcast_convert_type(a, jnp.uint16)
    largest = jnp.max((bits(y) & 0x7FFF).astype(jnp.int32), -1, keepdims=True)
    power = jnp.maximum((largest >> 7) - 135 + ((largest & 127) > 96), -LEAST)
    y = y * two_to(-power)
    digit = jnp.maximum((bits(y) & 0x7FFF) >> 7, jnp.uint16(121)).astype(jnp.int32) - 127
    return lax.round(y * two_to(3 - digit), lax.RoundingMethod.TO_NEAREST_EVEN) * two_to(digit - 3), power


FORMS = {
    "alone": lambda x: -x,
    "quant-mx by bits": lambda x: (lambda codes, power: (codes * two_to(power)).reshape(x.shape))(*by_bits(x)),
    "mx-codes by bits": lambda x: by_bits(x)[0].reshape(x.shape),
}


def cost(name, text):
    made = compiler.compile_text(text, targets.TARGETS["v6e-1"], may_copy=True)
    inside, cycles, kinds = False, 0, []
    for line in made.hlo.splitlines():
        if line.endswith("{") and ") -> " in line and not line.startswith(" "):
            inside = line.startswith("ENTRY ")
        found = re.search(r'"estimated_cycles":"(\d+)"', line)
        if inside and found:
            cycles += int(found[1])
            kinds.append(f"{line.split(' = ')[0].strip().removeprefix('ROOT ').lstrip('%')} {found[1]}")
    unasked = [line.strip()[:200] for line in made.hlo.splitlines() if " convolution(" in line or " dot(" in line]
    for line in unasked:
        print("  PRODUCT", line)
    operations = len(re.findall(r"^\s+(?:ROOT )?%?[\w.-]+ = ", made.hlo, re.M))
    print(f"COST {name:28} {cycles:>10} cycles, {operations} operations in the compiled text, code {made.code}, besides {made.temporary}: {'; '.join(sorted(kinds, key=lambda k: -int(k.split()[-1]))[:8])}", flush=True)
    return cycles


def main():
    folder = Path(sys.argv[1])
    for rows in (32, 1024):
        given = jax.ShapeDtypeStruct((rows, 4096), BF)
        costs = {name: cost(f"{name}, {rows}", str(jax.jit(form).lower(given).compiler_ir("stablehlo"))) for name, form in FORMS.items()}
        for which in ("quant-mx", "mx-codes"):
            text = (folder / f"size-{which}-{rows}" / "module.mlir").read_text()
            new, old = cost(f"{which} emitted, {rows}", text), costs[f"{which} by bits"]
            print(f"MORE {which}, {rows} rows: {new - old} cycles, {(new - old) / (rows * 4096):.5f} a number; {new / old:.2f} times")


if __name__ == "__main__":
    main()
