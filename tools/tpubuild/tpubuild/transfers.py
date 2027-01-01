"""Every load, store and wait of a kernel, in the order of the program, and the rule that no slot of its fast memory is used while a transfer of it is under way.

A kernel moves its blocks between the large memory and a few slots of the fast one by transfers that it starts and later waits for. A wait that is missing or late is a race: it may be won on every chip that we have, and the numbers
are right there. So no run shows it, and the order has to be read. Pallas's interpreter runs the kernel's body on the processor, with real tables, and calls the host at each transfer, each wait and each access of the body, with
the real buffer, slot, semaphore and bytes, through prologue, loop and epilogue. `recorder` writes those calls down, `judge` holds them against the rule.

Refused, by name (`Race`):
  a. a load into a slot whose store was started and not waited for: what is stored is partly what is loaded.
  b. a store out of a slot whose load was not waited for.
  c. a transfer that nobody waited for when the call ends.
  d. the body reads or writes a slot whose load was not waited for, or writes one whose store was not.
  e. a load over what the body wrote and no store has taken since, in a buffer that is stored; or such a result that the call ends without storing. Here every wait can be in its place and the result is lost all the same: a store that
     begins too late takes what was loaded.
A slot is a place of the first axis of a buffer. A wait names a semaphore and a number of bytes, and only when all bytes started on a semaphore were waited for is anything on it taken as done. A transfer of no bytes counts like any
other, so the order is judged and not the luck of a table.

Why the steps that are followed stand for all tables (`tests/test_transfers.py` shows each ground):
- Which transfers and waits are issued, and in which order, hangs on the number of blocks alone. What a table says of rows in a block and tokens changes only how many bytes they move. The attention that stores
  (`attend_paged`) is another case: a block of tokens is stored only if new rows of the step lie in it, so the order hangs on where they lie too, and its steps lay them at, up to and across the ends of pages and blocks.
  The attention over dealt latents (`attend_latent_part`) is a third: a block goes over as many turns as it sees loads of pages on its chip, so the order hangs on each block's turns and on the pages of its last one, and its steps
  have every pair of one to three turns from either slot (`kernels/latent_part/steps.py`, `tests/test_transfers_latent.py`).
- The slots go round. With as many blocks more as a buffer has slots, what happens to that buffer is one round longer and else the same, in each pass, for rows and for tokens. Fewer blocks are all followed one by one.
- The body that is followed is the one that the text is made of, at the served rows, places, lists, blocks and slots. One number is another: how long the pool is, by which the body only finds a page in the
  large memory (`tests/pinned_parts.py`).
These are grounds from runs at a few sizes, and no proof.

Trusted, since the rule cannot see it: that JAX lowers the traced body into the text, and libtpu the text into the program, with each buffer's loads, stores, waits, reads and writes in this order, and that a wait ends only when
the bytes that it names have arrived.

Not covered: more cores or chips than one; the large memory itself, the pool: that a transfer reads and writes the right places there, and that two requests which name one place do not race. The places of the
attention's stores are seen bit by bit against the plain twin on the processor (`tests/test_attention_store.py`) and on a chip (the folders store-inside-2 and, for its part with numbers, store-inside-3); and blocks whose
order hangs on the numbers in them, of which no kernel here has any."""
import collections
import contextlib
import dataclasses
import re
from unittest import mock

import jax
import numpy as np
from jax._src import core, tpu_info
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as interpreter
from jax._src.state import indexing, types
from tpu_inference.kernels.ragged_paged_attention.v3 import util as version

from tpubuild.pallas_views import views
from tpubuild.memory import give_back
from tpubuild.targets import TARGETS

FAST = "vmem"


class Race(Exception):
    """A kernel uses a slot of its fast memory while a transfer of it is under way."""


@dataclasses.dataclass(frozen=True)
class Event:
    """`kind`: load, store, wait, read or write. `buffer`: which of the call's, by order of appearance. `slots`: first and behind the last. A wait has a semaphore and bytes alone."""

    kind: str
    buffer: int | None
    slots: tuple[int, int] | None
    semaphore: int | None
    size: int

    def order(self):
        """The event without its bytes, which are all that a table changes."""
        return self.kind, self.buffer, self.slots, self.semaphore

    def __str__(self):
        where = "" if self.buffer is None else f" buffer {self.buffer} slot {self.slots[0]}" + (f" to {self.slots[1] - 1}" if self.slots[1] - self.slots[0] > 1 else "")
        return self.kind + where + ("" if self.semaphore is None else f" semaphore {self.semaphore}") + f", {self.size} bytes"


def _slots(transforms, shape: tuple[int, ...], dtype) -> tuple[int, int]:
    """Which places of the first axis of a buffer a view of it touches: from the first of its bytes to the last. A view may be cut, cast and given another shape on the way; one that cannot be followed is taken to touch all places,
    which refuses more and never less."""
    if not shape:
        return 0, 1
    every, width = (0, shape[0]), np.dtype(dtype).itemsize

    def laid(sizes, step):
        """Axes of these sizes, one number after another: (size, bytes from one to the next)."""
        axes = []
        for size in reversed(sizes):
            axes.insert(0, (size, step))
            step *= size
        return axes

    axes, at = laid(shape, width), 0
    whole = axes[0][1]
    for view in transforms:
        together = axes == laid([size for size, _ in axes], width)
        if isinstance(view, indexing.NDIndexer):
            left = []
            for (size, step), index in zip(axes, view.indices, strict=True):
                if isinstance(index, indexing.Slice):
                    at += (int(index.start) if int(index.size) else min(int(index.start), size - 1)) * step  # an empty cut at the very end belongs to what it is the end of
                    left.append((max(int(index.size), 1), step * int(index.stride or 1)))
                else:
                    at += int(index) * step
            axes = left
        elif isinstance(view, types.ReshapeTransform) and together:
            axes = laid(view.shape, width)
        elif isinstance(view, types.BitcastTransform) and together and (len(axes) > 2 or sum((size - 1) * step for size, step in axes) < whole):
            # A wider number takes neighbours of the second to last axis, so the two last axes hold the same bytes in another order: all that is cut from the axes before them is where it was.
            *front, (rows, _), (columns, _) = axes
            rows, width = rows * width // np.dtype(view.dtype).itemsize, np.dtype(view.dtype).itemsize
            axes = laid([*(size for size, _ in front), rows, columns], width)
        else:
            return every
    return at // whole, (at + sum((size - 1) * step for size, step in axes)) // whole + 1


@contextlib.contextmanager
def _chip(generation: str):
    """Pallas asks for the kind of chip, which the interpreter has none of. Upstream's functions are jitted: JAX would give the trace of another chip, or of a kernel that a test has changed.
    Upstream's attention asks JAX itself for the version, and counts the positions of a short list in 16 bits on some; it alone is told the chip's, since the interpreter runs on the devices that there are."""
    device = TARGETS[f"{generation}-1"].devices()[0]
    jax.clear_caches()
    try:
        with mock.patch.object(tpu_info, "get_device_kind", lambda: device.device_kind), mock.patch.object(tpu_info, "get_num_device_cores", lambda: 1), \
                mock.patch.object(version, "jax", mock.Mock(spec_set=["devices"], devices=lambda: [device])):
            yield
    finally:
        jax.clear_caches()


@contextlib.contextmanager
def _noted(calls: list[list[Event]]):
    """While this holds, the interpreter's calls to the host are written into `calls`, one list for each Pallas call."""
    names, last, moved = {}, [None], [0]
    start, wait, get, store, swap, done = (getattr(interpreter, n) for n in ("dma_start", "dma_wait", "get", "store", "swap", "DMA"))
    write = done.execute_write

    def fresh():
        memory = interpreter._get_shared_memory()
        if memory is not last[0]:
            last[0] = memory
            names.clear()
            calls.append([])
        return memory

    def number(what, key):
        same = names.setdefault(what, {})
        return same.setdefault(key, len(same))

    def note(kind, space, buffer, transforms, device, core, semaphore=None, size=0):
        calls[-1].append(Event(kind, number("buffer", buffer), _slots(jax.tree.map(int, transforms), *_kept(fresh(), space, buffer, device, core)), semaphore, size))

    def execute_write(self):
        moved[0] = self.data_size if self.data is not None else moved[0]
        return write(self)

    def started(token, device, core, from_space, source, from_view, to_space, target, to_view, semaphore, *rest, **named):
        fresh()
        spaces = [interpreter.TPU_MEMORY_SPACE_NAMES[int(x)] for x in (from_space, to_space)]
        if spaces.count(FAST) != 1 or rest[0] is not None:
            raise NotImplementedError(f"a transfer from {spaces[0]} to {spaces[1]}: only those between the large and the fast memory of one chip are followed")
        moved[0] = 0
        token = start(token, device, core, from_space, source, from_view, to_space, target, to_view, semaphore, *rest, **named)
        kind, buffer, view = ("load", target, to_view) if spaces[1] == FAST else ("store", source, from_view)
        note(kind, FAST, int(buffer), view, int(device), int(core), number("semaphore", int(semaphore)), moved[0])
        return token

    def waited(token, device, core, semaphore, size, *rest, **named):
        fresh()
        calls[-1].append(Event("wait", None, None, number("semaphore", int(semaphore)), int(size)))
        return wait(token, device, core, semaphore, size, *rest, **named)

    def accessed(function, kind):
        def of_the_body(token, device, core, space, buffer, view, *rest, **named):
            if interpreter.TPU_MEMORY_SPACE_NAMES[int(space)] == FAST:
                fresh()
                note(kind, FAST, int(buffer), view, int(device), int(core))
            return function(token, device, core, space, buffer, view, *rest, **named)

        of_the_body.__wrapped__ = function.__wrapped__  # by which a transfer itself reads and writes
        return of_the_body

    with mock.patch.object(done, "execute_write", execute_write), mock.patch.object(interpreter, "dma_start", started), mock.patch.object(interpreter, "dma_wait", waited), \
            mock.patch.object(interpreter, "get", accessed(get, "read")), mock.patch.object(interpreter, "store", accessed(store, "write")), mock.patch.object(interpreter, "swap", accessed(swap, "write")):
        yield


def _kept(memory, space, buffer, device, core):
    held = memory.mem[space, buffer, device, core]
    return held.logical_shape, held.content.dtype


@contextlib.contextmanager
def recorder(function, generation: str):
    """Gives `run(operands)`: the events of each Pallas call of `function`, a kernel for chips of `generation`. All operands have the same shapes, so it is compiled once."""
    calls: list[list[Event]] = []
    interpreter.reset_tpu_interpret_mode_state()
    params = interpreter.InterpretParams(dma_execution_mode="eager")
    with _chip(generation), views(), _noted(calls), interpreter.force_tpu_interpret_mode(params):
        compiled = jax.jit(function)

        def run(operands):
            calls.clear()
            jax.block_until_ready(compiled(*operands))
            return list(calls)

        yield run


def of_each_buffer(events: list[Event]) -> dict[int, list[tuple]]:
    """For each buffer that is loaded or stored the order of what happens to it, without bytes: its transfers, the waits on its semaphores, the body's accesses. The rule never looks at two buffers at once, so this is all that it sees."""
    owner = {event.semaphore: event.buffer for event in events if event.kind in ("load", "store")}
    return {buffer: [event.order() for event in events if (owner.get(event.semaphore) if event.kind == "wait" else event.buffer) == buffer] for buffer in sorted(set(owner.values()))}


def judge(events: list[Event]) -> collections.Counter:
    """Raises `Race`, or gives how many events of each kind there were."""
    under_way: dict[int, list[Event]] = collections.defaultdict(list)
    left: collections.Counter = collections.Counter()
    results = {event.buffer for event in events if event.kind == "store"}
    unstored: dict[tuple[int, int], Event] = {}  # (buffer, slot) -> the last write of the body that no store has taken

    def refuse(at, now, before, why, still="is not waited for"):
        raise Race(f"{why}: event {at}, {now}, while this {still}: {before}")

    def clash(event, kind):
        return next((x for held in under_way.values() for x in held if x.kind == kind and x.buffer == event.buffer and x.slots[0] < event.slots[1] and event.slots[0] < x.slots[1]), None)

    for at, event in enumerate(events):
        if event.kind == "wait":
            if event.size > left[event.semaphore]:
                raise Race(f"a wait for more than was started: event {at}, {event}, and {left[event.semaphore]} are under way")
            left[event.semaphore] -= event.size
            if not left[event.semaphore]:
                under_way[event.semaphore].clear()
            continue
        for kind, why in {
            "load": (("store", "a. a load into a slot whose store was not waited for"),),
            "store": (("load", "b. a store out of a slot whose load was not waited for"),),
            "read": (("load", "d. the body reads a slot whose load was not waited for"),),
            "write": (("load", "d. the body writes a slot whose load was not waited for"), ("store", "d. the body writes a slot whose store was not waited for")),
        }[event.kind]:
            if before := clash(event, kind):
                refuse(at, event, before, why)
        for place in ((event.buffer, slot) for slot in range(*event.slots)) if event.buffer in results else ():
            if event.kind == "load" and place in unstored:
                refuse(at, event, unstored[place], "e. a load over what the body wrote and no store has taken", "has not been stored")
            if event.kind == "write":
                unstored[place] = event
            if event.kind == "store":
                unstored.pop(place, None)
        if event.semaphore is not None:
            under_way[event.semaphore].append(event)
            left[event.semaphore] += event.size
    for held in under_way.values():
        if held:
            raise Race(f"c. a transfer that nobody waited for: {held[0]}, at the end of the call")
    if unstored:
        raise Race(f"e. what the body wrote was never stored: {next(iter(unstored.values()))}, at the end of the call")
    return collections.Counter(event.kind for event in events)


def follow(name: str, function, steps, generation: str) -> collections.Counter:
    """Judges the kernel in each of `steps`, (what, operands), and says how much was followed. Nothing followed is a fault."""
    total = collections.Counter()
    with recorder(function, generation) as run:
        for number, (what, operands) in enumerate(steps, 1):
            if number % 10 == 0:
                give_back()
            try:
                counts = [judge(events) for events in run(operands)]
            except Race as e:
                raise Race(f"{name}, {what}: {e}") from None
            if not all(sum(c[kind] for c in counts) for kind in ("load", "store", "wait")):
                raise RuntimeError(f"{name}, {what}: {[dict(c) for c in counts]}: a step without a load, a store or a wait shows nothing")
            total += sum(counts, collections.Counter())
    if not total:
        raise RuntimeError(f"{name}: no step was followed")
    print(f"transfers, {name}: {len(steps)} steps, {total['load']} loads, {total['store']} stores, {total['wait']} waits, {total['read']} reads and {total['write']} writes of the body followed: no slot used under way", flush=True)
    return total


def bodies(function, arguments) -> list[str]:
    """The body of each Pallas call as JAX has traced it, which is what the interpreter runs and what is lowered into the text."""

    def inside(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pallas_call":
                yield str(eqn.params["jaxpr"])
            else:
                for inner in core.jaxprs_in_params(eqn.params):
                    yield from inside(inner)

    return list(inside(jax.make_jaxpr(function)(*arguments).jaxpr))


def apart(one: str, other: str) -> set[tuple[int, int]]:
    """The numbers in which two bodies differ, as pairs. Raises if they differ in anything else."""
    one, other = (" ".join(body.split()) for body in (one, other))  # a longer number breaks a printed line elsewhere
    parts, numbers = zip(*((re.split(r"\d+", body), [int(n) for n in re.findall(r"\d+", body)]) for body in (one, other)))
    if parts[0] != parts[1]:
        at = next((i for i, (a, b) in enumerate(zip(*parts)) if a != b), min(map(len, parts)))
        raise ValueError(f"the bodies differ in more than numbers: {parts[0][at:at + 1]} and {parts[1][at:at + 1]}")
    return {(a, b) for a, b in zip(*numbers) if a != b}
