"""A step that stores first, in one program: `JAX_PLATFORMS=tpu env/run.sh -m kernels.attention.stored_first`, one chip. The last line is the verdict; exit 0 if all is right.

The step's keys and values are scattered into the pool that the program is given to keep, and the pinned `attend_paged_read` reads what the scatter gives back.
The operations are the emitter's, word for word but for the names: those of its merged Llama step before and after the call. Against the twin that stores all
rows first: the answers, every bit of the pool, and that no request feels a sick one. The planted fault is the same program with the old pool given to the call.
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.lib import _jax, xla_client
from jax.extend import backend

from kernels.attention import pins, twin
from kernels.attention.cases import SICK, apart, drawn, furthest, limits
from kernels.attention.on_chip import LOADS
from tpubuild import calls

PROGRAM = """module @step attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{
func.func public @main(%q: tensor<{R}x{HD}xui16>, %k: tensor<{R}x{D}xui16>, %v: tensor<{R}x{D}xui16>, %pool: {pool} {{tf.aliasing_output = 1 : i32}}, %slots: tensor<{R}xi32>, %table: tensor<{Q}x{M}xi32>, %lens: tensor<{Q}xi32>, %starts: tensor<{Q1}xi32>) -> (tensor<{R}x{HD}xui16>, {pool}) {{
  %k1 = "stablehlo.reshape"(%k) : (tensor<{R}x{D}xui16>) -> tensor<{R}x1x1x{D}xui16>
  %v1 = "stablehlo.reshape"(%v) : (tensor<{R}x{D}xui16>) -> tensor<{R}x1x1x{D}xui16>
  %new = "stablehlo.concatenate"(%k1, %v1) <{{dimension = 1 : i64}}> : (tensor<{R}x1x1x{D}xui16>, tensor<{R}x1x1x{D}xui16>) -> tensor<{R}x2x1x{D}xui16>
  %none = "stablehlo.constant"() <{{value = dense<-1> : tensor<{R}xi32>}}> : () -> tensor<{R}xi32>
  %at = "stablehlo.maximum"(%slots, %none) : (tensor<{R}xi32>, tensor<{R}xi32>) -> tensor<{R}xi32>
  %flat = "stablehlo.reshape"(%pool) : ({pool}) -> tensor<{PC}x2x1x{D}xui16>
  %stored = "stablehlo.scatter"(%flat, %at, %new) <{{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}}> ({{
  ^bb0(%a: tensor<ui16>, %b: tensor<ui16>):
    "stablehlo.return"(%b) : (tensor<ui16>) -> ()
  }}) : (tensor<{PC}x2x1x{D}xui16>, tensor<{R}xi32>, tensor<{R}x2x1x{D}xui16>) -> tensor<{PC}x2x1x{D}xui16>
  %kept = "stablehlo.reshape"(%stored) : (tensor<{PC}x2x1x{D}xui16>) -> {pool}
  %seen = "stablehlo.reshape"({read}) : ({pool}) -> tensor<{P}x{C}x1x2x{D}xui16>
  %qn = "stablehlo.bitcast_convert"(%q) : (tensor<{R}x{HD}xui16>) -> tensor<{R}x{HD}xbf16>
  %qh = "stablehlo.reshape"(%qn) : (tensor<{R}x{HD}xbf16>) -> tensor<{R}x{H}x{D}xbf16>
  %o = func.call @{name}(%qh, %seen, %table, %lens, %starts) : (tensor<{R}x{H}x{D}xbf16>, tensor<{P}x{C}x1x2x{D}xui16>, tensor<{Q}x{M}xi32>, tensor<{Q}xi32>, tensor<{Q1}xi32>) -> tensor<{R}x{H}x{D}xbf16>
  %of = "stablehlo.reshape"(%o) : (tensor<{R}x{H}x{D}xbf16>) -> tensor<{R}x{HD}xbf16>
  %out = "stablehlo.bitcast_convert"(%of) : (tensor<{R}x{HD}xbf16>) -> tensor<{R}x{HD}xui16>
  return %out, %kept : tensor<{R}x{HD}xui16>, {pool}
}}
{text}}}
"""


def served(requests, shared, page: int):
    """The requests as a served step has them: a page that all name was stored before the step, so each writes behind it."""
    return [(min(rows, length - page), length) if shared else (rows, length) for rows, length in requests]


def program(size: pins.Size, name: str, text: str, old_pool: bool = False) -> str:
    """The step of `size` around the function `name`, whose text is `text`. `old_pool`: the call reads the pool as it was before the scatter."""
    s = {n: getattr(size, n) for n in "HDCRQMP"}
    return PROGRAM.format(
        **s, HD=size.H * size.D, PC=size.P * size.C, Q1=size.Q + 1, pool=f"tensor<{size.P}x{size.C}x2x1x{size.D}xui16>",
        read="%pool" if old_pool else "%kept", name=name, text=text,
    )


def compiled(text: str):
    """`text` ready to run on this process's first device."""
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    options.executable_build_options.device_assignment = xla_client.DeviceAssignment.create(np.zeros((1, 1), np.int64))
    return backend.get_backend().compile_and_load(text, _jax.DeviceList((jax.devices()[0],)), options)


def bits(x) -> np.ndarray:
    return np.asarray(x).view(np.uint16)


def step(requests, shared, *, seed=0, **sizes):
    """(q, k, v, the pool before the step, pages, lens, starts). The places that the step writes hold NaN before, so that a call that reads one too
    early shows it at any length: one wrong number among 8,192 would not. Everywhere else where nothing is kept stands some bit pattern, all of them in all."""
    q, k, v, pool, *tables = drawn(requests, shared, jnp.bfloat16, seed=seed, **sizes)
    held, unread = bits(pool).copy(), np.isnan(np.asarray(pool, np.float32))
    held[unread] = np.resize(np.arange(1 << 16, dtype=np.uint16), int(unread.sum()))
    pages, lens, starts = (np.asarray(t) for t in tables)
    for r in np.flatnonzero(np.diff(starts)):
        at = np.arange(lens[r] - (starts[r + 1] - starts[r]), lens[r])
        held[pages[r, at // sizes["C"]], at % sizes["C"]] = 0x7FC0
    return q, k, v, jnp.asarray(held), *tables


def sick(args, one: int, words):
    """The step `args` clean, the same with `words` in request `one` and wherever nobody promises a number, and the rows of the others."""
    q, k, v, pool, *tables = args
    (clean_q, clean_pool, *_), (dirty_q, dirty_pool, *_), others = apart((q, pool, *tables), one, words)
    clean, dirty = [], []
    for x in (k, v):
        whole = np.where((bits(x) & 0x7FFF) > 0x7F80, 0, bits(x)).astype(np.uint16)
        clean.append(jnp.asarray(whole.view(jnp.bfloat16)))
        dirty.append(jnp.asarray(np.where(others[:, None, None], whole, np.resize(np.array(words, np.uint16), whole.shape)).view(jnp.bfloat16)))
    return (clean_q, *clean, clean_pool, *tables), (dirty_q, *dirty, dirty_pool, *tables), others


def wanted(args):
    """The twin: all rows stored, bit for bit, and then read. (the answers, the pool)"""
    q, k, v, pool, *tables = args
    pool = jax.jit(twin.store)(jnp.asarray(bits(k)), jnp.asarray(bits(v)), pool, *tables)
    return jax.jit(twin.attend_paged_read)(q, pool, *tables), pool


def run(call, args):
    """(the answers, the pool, whether the pool stands where it stood)"""
    q, k, v, pool, pages, lens, starts = args
    rows, C = len(q), pool.shape[1]
    row, first = np.arange(rows), np.asarray(starts)
    r = np.clip(np.searchsorted(first, row, side="right") - 1, 0, len(lens) - 1)
    position = np.asarray(lens)[r] - first[r + 1] + row
    slots = np.where(row < first[-1], np.asarray(pages)[r, position // C] * C + position % C, -1).astype(np.int32)
    given = [bits(q).reshape(rows, -1), bits(k).reshape(rows, -1), bits(v).reshape(rows, -1), np.asarray(pool).swapaxes(2, 3), slots, pages, lens, starts]
    given = jax.block_until_ready([jnp.array(x) for x in given])
    at = given[3].unsafe_buffer_pointer()
    out, kept = (x[0] for x in call.execute_sharded(given).disassemble_into_single_device_arrays())
    return jnp.asarray(bits(out).reshape(q.shape).view(jnp.bfloat16)), np.asarray(kept).swapaxes(2, 3), kept.unsafe_buffer_pointer() == at


def main() -> int:
    chip = jax.devices()[0]
    print(f"{chip.device_kind}, jax {jax.__version__}", flush=True)
    if chip.platform != "tpu":
        raise SystemExit("no TPU")
    right = tried = faults = planted = 0
    for size in (s for s in pins.SIZES if s.P == 2048 and s.R in LOADS):
        name = f"attend_paged_read_{size.name}"
        step_first, read_first = (compiled(program(size, name, calls.pinned()[name], old_pool)) for old_pool in (False, True))
        sizes, blocks = {n: getattr(size, n) for n in "HGDCRQMP"}, dict(running=size.running, prompts=size.prompts, chip=True)
        one = 3 if size.R == 32 else 20  # a running request, a prompt
        for seed, (load, (requests, shared)) in enumerate(LOADS[size.R].items()):
            requests = served(requests, shared, size.C)
            args = step(requests, shared, seed=seed, **sizes)
            (want, pool), tables = wanted(args), args[4:]
            limit = limits(args[0], pool, *tables, **blocks)
            out, kept, in_place = run(step_first, args)
            far, same = furthest(out, want, limit, tables[2]), np.array_equal(kept, np.asarray(pool))
            tried += 1
            right += far <= 1 and same and in_place
            print(f"R={size.R} | {load} | furthest {far:.2f} of its limit | pool {'right in every bit' if same else 'WRONG'}, {'in place' if in_place else 'MOVED'}", flush=True)
            far = furthest(run(read_first, args)[0], want, limit, tables[2])
            planted += 1
            faults += far > 1
            print(f"R={size.R} | {load} | planted, the old pool read: furthest {far:.1f} of its limit", flush=True)
            for words, fill in SICK.items() if len(requests) > one else ():
                clean, dirty, others = sick(args, one, fill)
                (a, _, _), (b, kept, _) = run(step_first, clean), run(step_first, dirty)
                same, stored = np.array_equal(bits(a)[others], bits(b)[others]), np.array_equal(kept, np.asarray(wanted(dirty)[1]))
                tried += 1
                right += same and stored
                print(f"R={size.R} | {load} | request {one} full of {words} | the others' rows: {'the same bits' if same else 'CHANGED'}, pool {'right' if stored else 'WRONG'}", flush=True)
    print(f"stored first, then read, on the chip: {right} of {tried} right, {faults} of {planted} planted faults found")
    return 0 if right == tried > 0 and faults == planted > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
