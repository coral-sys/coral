"""The chips that a program is compiled for, by name. A target is a mesh of chips of one host."""
import contextlib
import dataclasses
from unittest import mock

import jax
from jax._src import tpu_info
from jax.experimental import topologies


@dataclasses.dataclass(frozen=True)
class Target:
    """`chips` chips in the mesh `bounds`."""

    name: str
    generation: str
    bounds: tuple[int, int]

    @property
    def chips(self) -> int:
        return self.bounds[0] * self.bounds[1]

    def devices(self):
        """Stand-ins of the chips, which can compile and nothing else."""
        x, y = self.bounds
        found = topologies.get_topology_desc(
            f"{self.generation}:{x}x{y}", "tpu", chips_per_host_bounds=(x, y, 1)
        ).devices
        if [d.id for d in found] != list(range(self.chips)):
            raise RuntimeError(f"{self.name}: chips {[d.id for d in found]}, not 0 to {self.chips - 1}")
        return found


TARGETS = {
    t.name: t
    for t in (
        Target("v5e-1", "v5e", (1, 1)),
        Target("v5e-4", "v5e", (2, 2)),
        Target("v5e-8", "v5e", (2, 4)),
        Target("v6e-1", "v6e", (1, 1)),
        Target("v6e-4", "v6e", (2, 2)),
        Target("v6e-8", "v6e", (2, 4)),
    )
}


@contextlib.contextmanager
def seen_as(target: Target):
    """While a kernel is lowered it asks `jax.devices()` for the kind of chip, and Pallas asks `tpu_info`. Both are told `target`'s.
    JAX remembers the answers and what it traced with them, so it starts and ends with nothing remembered."""
    devices = target.devices()
    jax.clear_caches()
    try:
        with (
            mock.patch.object(jax, "devices", lambda *_args, **_kwargs: devices),
            mock.patch.object(tpu_info, "get_device_kind", lambda: devices[0].device_kind),
            mock.patch.object(tpu_info, "get_num_device_cores", lambda: devices[0].num_cores),
        ):
            yield devices
    finally:
        jax.clear_caches()
