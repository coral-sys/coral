"""Runs each case of a folder (module.mlir, io.txt; src/cases.rs writes them) on simulated chips by JAX's CPU backend.

    run_cases.py FOLDER [NAME-PART]
    JAX_PLATFORMS=tpu run_cases.py FOLDER [NAME-PART]      on real chips

Exit code 0: every case gave its numbers, and there was at least one. Each case is also held against its numbers with one of them made wrong, which has to be seen."""
import os
import sys
import time
from pathlib import Path

os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.extend import backend  # noqa: E402
from jaxlib import _jax, xla_client  # noqa: E402

jax.config.update("jax_enable_x64", True)


def numbers_of(dtype, shape, words):
    """The numbers as they are compared: integers whole, floats as f64; and which of them count (among the outputs a NaN stands for one that nobody asks for; an input is fed as it is)."""
    asked = np.array([w != "NaN" for w in words], bool).reshape(shape)
    whole = dtype.kind in "iub"
    numbers = [(int(w) if w != "NaN" else 0) if whole else float(w) for w in words]
    return np.array(numbers, dtype if whole else np.float64).reshape(shape), asked


def read(path):
    lines = path.read_text().splitlines()
    head = lines[0].split(" ")
    chips, tolerance = int(head[1]), float(head[3])
    donated = [int(i) for i in head[5].split(",") if i]
    found = {"in": {}, "out": {}}
    for line in lines[1:]:
        kind, at, chip, name, shape, *words = line.split(" ")
        shape = tuple(int(d) for d in shape[1:-1].split(",") if d)
        dtype = np.dtype(jax.numpy.dtype(getattr(jax.numpy, name)))
        found[kind].setdefault(int(at), {})[int(chip)] = (dtype, *numbers_of(dtype, shape, [w for w in words if w]))
    return chips, tolerance, donated, found["in"], found["out"]


def compiled(folder, chips):
    """The program of `module.mlir`."""
    devices = jax.devices()[:chips]
    options = xla_client.CompileOptions()
    options.num_replicas, options.num_partitions = chips, 1
    assignment = xla_client.DeviceAssignment.create(np.arange(chips).reshape(chips, 1))
    options.executable_build_options.device_assignment = assignment
    return backend.get_backend().compile_and_load((folder / "module.mlir").read_text(), _jax.DeviceList(tuple(devices)), options)


def run(program, chips, donated, given):
    """What each output is on each chip."""
    devices = jax.devices()[:chips]
    # Every chip has numbers of its own. JAX has no word for that but "whole on each", and does not compare them.
    everywhere = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(devices), ("chip",)), jax.sharding.PartitionSpec())
    arrays = []
    for at in sorted(given):
        parts = [jax.device_put(given[at][c][1].astype(given[at][c][0]), d) for c, d in enumerate(devices)]
        arrays.append(jax.make_array_from_single_device_arrays(parts[0].shape, everywhere, parts))
    results = program.execute_sharded(arrays).disassemble_into_single_device_arrays()
    results = [[np.asarray(part) for part in result] for result in results]
    gone = [at for at, array in enumerate(arrays) if array.is_deleted()]
    if gone != sorted(donated):
        raise ValueError(f"the inputs {gone} were given for good, wanted {sorted(donated)}")
    return results


def compare(results, wanted, tolerance):
    """The largest difference, or in words the first output that is wrong."""
    worst = 0.0
    if len(results) != len(wanted):
        return f"{len(results)} outputs, wanted {len(wanted)}"
    for at in sorted(wanted):
        for chip, (dtype, want, asked) in sorted(wanted[at].items()):
            got = results[at][chip]
            if (got.dtype, got.shape) != (dtype, want.shape):
                return f"output {at}: {got.dtype} {got.shape}, wanted {dtype} {want.shape}"
            got = (got if want.dtype == dtype else got.astype(np.float64))[asked]
            want = want[asked]
            with np.errstate(all="ignore"):
                off = np.abs(got.astype(np.float64) - want.astype(np.float64)) / np.maximum(1.0, np.abs(want.astype(np.float64)))
            # Equal is equal, infinities too; and integers that are not equal are off, however large they are.
            off = np.where(got == want, 0.0, np.maximum(np.where(np.isnan(off), np.inf, off), 2.0**-60))
            if not np.all(off <= tolerance):
                k = int(np.argmax(off))
                return f"output {at} on chip {chip}: {got[k]}, wanted {want[k]} (compared number {k})"
            worst = max(worst, float(off.max(initial=0.0)))
    return worst


def with_one_wrong(wanted, tolerance):
    """The same but for one number, the last that is compared; `None` where none is."""
    for at in sorted(wanted, reverse=True):
        for chip in sorted(wanted[at], reverse=True):
            dtype, want, asked = wanted[at][chip]
            places = np.argwhere(asked)
            if len(places):
                k, wrong = tuple(places[-1]), want.copy()
                if want.dtype == dtype:
                    wrong[k] = int(want[k]) ^ (1 << int(2 * tolerance * max(1, abs(int(want[k])))).bit_length())
                else:
                    wrong[k] = want[k] + (2 * tolerance + 0.001) * max(1.0, abs(want[k])) if np.isfinite(want[k]) else 0.0
                return {**wanted, at: {**wanted[at], chip: (dtype, wrong, asked)}}
    return None


def judge(folder):
    chips, tolerance, donated, given, wanted = read(folder / "io.txt")
    planted = with_one_wrong(wanted, tolerance)
    if planted is None:
        return "it compares no number"
    results = run(compiled(folder, chips), chips, donated, given)
    said = compare(results, wanted, tolerance)
    if isinstance(said, float) and isinstance(compare(results, planted, tolerance), float):
        return "a wrong number passes too"
    return said


def main():
    begin = time.monotonic()
    part = sys.argv[2] if len(sys.argv) > 2 else ""
    cases = sorted(p.parent for p in Path(sys.argv[1]).glob("*/io.txt") if part in p.parent.name)
    bad = 0
    for case in cases:
        try:
            said = judge(case)
        except Exception as e:  # a module that does not compile is a finding, not the end of the run
            said = " ".join(f"{type(e).__name__}: {e}".split())[:600]
        good = isinstance(said, float)
        bad += not good
        print(f"{'ok  ' if good else 'FAIL'} {case.name}: {f'worst {said:.2e}' if good else said}", flush=True)
    print(f"in {time.monotonic() - begin:.0f} s: {len(cases) - bad} of {len(cases)} cases right")
    return 1 if bad or not cases else 0


if __name__ == "__main__":
    sys.exit(main())
