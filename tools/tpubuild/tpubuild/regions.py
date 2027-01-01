"""Whether anything else lies in the fast memory that a pinned kernel declares for itself while it runs, by the compiler's own plan.

libtpu keeps such a region free, and a kernel that writes into it writes over nobody. Nothing in a compiled program's text says so, and a later
libtpu may do otherwise: the kernel's limit and what the compiler keeps free are two settings. So each compile is asked for its plan.
`-buffer-assignment.txt` has every array's address (color 1 is the fast memory), `-live-range.txt` its first and last use. That a chip keeps to
the plan, they do not show.

Lives are the compiler's own and are never reckoned here. A result of several parts has a life for each, and what a `reshape` makes is an array
of its own: who follows uses by name takes dead arrays for live ones."""
import dataclasses
import pathlib
import re

from tpubuild.folder import Refused

FAST_MEMORY = 1
#: How a compiled program names the call of a pinned kernel.
PINNED = 'custom_call_target="tpu_custom_call"'


@dataclasses.dataclass(frozen=True)
class Array:
    name: str  # with its part: `fusion.70{1}`
    start: int
    size: int
    first: int
    last: int


@dataclasses.dataclass(frozen=True)
class Call:
    name: str
    place: int  # in the order of the program
    start: int
    size: int


def lives(text: str) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    """The place of each instruction, and the first and last use of each array, both ends counted."""
    order, found = text.split("BufferLiveRange:")
    places = {name: int(at) for at, name in re.findall(r"^    (\d+):(\S+)$", order, re.M)}
    ranges = re.findall(r"^    (\S+?)(\{[\d, ]*\}):(\d+)-(\d+)$", found.split("Live ranges at")[0], re.M)
    return places, {name + part: (int(first), int(last)) for name, part, first, last in ranges}


def arrays(plan: str, ranges: dict[str, tuple[int, int]]) -> list[Array]:
    """Every array that has a place in the fast memory."""
    found, fast = [], False
    for line in plan.splitlines():
        if line.startswith("allocation "):
            fast = f"color {FAST_MEMORY}," in line
        if fast and line.lstrip().startswith("value"):
            value = re.match(r" value: <\d+ (\S+?)(\{[\d, ]*\})?(?: \(phi\))? @\d+> \(size=(\d+),offset=(\d+)\)", line)  # phi: what a loop carries from turn to turn
            if not value:
                raise RuntimeError(f"a line of libtpu's plan cannot be read, and with it an array in the fast memory: {line[:200]}")
            name = value[1] + (value[2] or "{}")
            if name not in ranges:
                raise RuntimeError(f"libtpu's plan gives {name} a place in the fast memory and no life")
            found.append(Array(name, int(value[4]), int(value[3]), *ranges[name]))
    return found


NO_REGION = "libtpu names no region of fast memory for this pinned call"


def regions(program: str) -> list[tuple[str, str]]:
    """Name and declared memory of each pinned call, as they stand in a text of the program."""
    parts = re.split(r"\n(?=  (?:ROOT )?%?[\w.\-]+ = )", program)
    return sorted((re.match(r"  (?:ROOT )?%?([\w.\-]+) = ", p)[1], *re.findall(r'"scoped_memory_configs":\[[^\]]*\]', p)[:1]) for p in parts if PINNED in p and re.match(r"  (?:ROOT )?%?[\w.\-]+ = ", p))


def pinned(program: str, places: dict[str, int]) -> list[Call]:
    """Every call of a pinned kernel, with the region that the compiled program gives it."""
    found = []
    for part in re.split(r"\n(?=  (?:ROOT )?%?[\w.\-]+ = )", program):  # an instruction may go over several lines
        name = re.match(r"  (?:ROOT )?%?([\w.\-]+) = ", part)
        if name and PINNED in part:
            said = re.search(r'"scoped_memory_configs":\[([^\]]*)\]', part)
            if not said or name[1] not in places:
                raise RuntimeError(f"{name[1]}: libtpu says no region or no place of this call: its plan is written in another form")
            own = re.findall(rf'\{{"memory_space":"{FAST_MEMORY}","offset":"(\d+)","size":"(\d+)"\}}', said[1])
            if not said[1]:
                raise Refused(f"{name[1]}: {NO_REGION}, so nothing says that it has any to itself")
            if len(own) != 1:
                raise RuntimeError(f"{name[1]}: {len(own)} regions of fast memory in {said[1]}")
            found.append(Call(name[1], places[name[1]], *map(int, own[0])))
    return found


def in_the_way(call: Call, of: list[Array]) -> list[Array]:
    """The arrays that live at the call's place and lie in its region. What the call itself reads and gives counts too."""
    return [a for a in of if a.first <= call.place <= a.last and a.start < call.start + call.size and call.start < a.start + a.size]


def files(folder: pathlib.Path) -> tuple[str, str, str]:
    """The compiled program, its plan and its lives, as libtpu wrote them into `folder`."""
    plans = sorted(folder.glob("*-buffer-assignment.txt"), key=lambda p: p.stat().st_size)
    if not plans:
        raise RuntimeError("libtpu wrote no plan of its memory")
    plan = plans[-1]  # small helpers of the compiler may have one too
    of = lambda suffix: plan.with_name(plan.name.replace("-buffer-assignment", suffix)).read_text()
    return of(""), plan.read_text(), of("-live-range")


def check(program: str, plan: str, order: str, wanted: int) -> int:
    """Refuses a program if an array is in the way of a pinned call, and says how many calls are clear. `wanted`: how many the text makes. With
    any other number libtpu has dropped one or names it otherwise, and it would pass here without a word."""
    places, ranges = lives(order)
    calls, placed = pinned(program, places), arrays(plan, ranges)
    if len(calls) != wanted:
        raise Refused(f"the text makes {wanted} calls of pinned kernels, and in the compiled program {len(calls)} are found")
    for call in calls:
        if found := in_the_way(call, placed):
            a = found[0]
            raise Refused(f"{a.name} lies in the fast memory at {a.start} to {a.start + a.size} while {call.name} runs, which has {call.start} to {call.start + call.size} for itself; {len(found)} such")
    return len(calls)


def planted(program: str, plan: str, order: str) -> tuple[str, str] | None:
    """The plan with one array moved into the region of a pinned call during which it lives, and that array's name; `None` if none lives there."""
    places, ranges = lives(order)
    placed = arrays(plan, ranges)
    for call in pinned(program, places):
        for a in placed:
            if a.first <= call.place <= a.last:
                value = re.escape(a.name.removesuffix("{}"))
                moved, n = re.subn(rf"( value: <\d+ {value} @\d+> \(size=\d+,offset=)\d+", rf"\g<1>{call.start}", plan)
                if n:
                    return moved, a.name
    return None
