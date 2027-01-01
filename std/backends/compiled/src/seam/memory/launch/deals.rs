//! **How a launch deals its values to the chips**, as lemmas about sequences. No code is named
//! here.
//!
//! Each argument is a value, and a value is one array for each chip that has it. The request lists,
//! for each chip, its own arrays in the order of the arguments ([`picked`]). The claim counts the
//! same places by the ports (`place_on`). Here the two are one: `lemma_picked`, and with the bytes
//! `lemma_takes_dealt`.
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::of_kinds;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SlotWord;
use vstd::prelude::*;

verus! {

/// The arrays of one argument, each with its chip.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub ghost struct ArgumentArrays {
    /// The arrays.
    pub values: Seq<(usize, DeviceValue)>,
}

/// The array of chip `chip` among those of a value: the first that names the chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn array_on(values: Seq<(usize, DeviceValue)>, chip: int) -> Option<DeviceValue>
    decreases values.len(),
{
    if values.len() == 0 {
        None
    } else if values[0].0 == chip {
        Some(values[0].1)
    } else {
        array_on(values.skip(1), chip)
    }
}

/// The arrays that chip `chip` has of the first `n` values, in their order.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn picked(all: Seq<ArgumentArrays>, chip: int, n: int) -> Seq<DeviceValue>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        match array_on(all[n - 1].values, chip) {
            Some(value) => picked(all, chip, n - 1).push(value),
            None => picked(all, chip, n - 1),
        }
    }
}

/// **The arrays `values` are the value of `port`, and hold `bytes`**: just the chips of the port
/// have one, and each has all of the bytes.
#[verifier::opaque]
pub open spec fn carries(
    v: OwnerView,
    values: Seq<(usize, DeviceValue)>,
    port: ProgramPort,
    bytes: Seq<u8>,
) -> bool {
    forall|c: int|
        0 <= c < v.chips ==> match #[trigger] array_on(values, c) {
            Some(x) => port.chips.contains(c) && v.values.contains_key(x) && v.values[x] == (
            ValueView { chip: c, kind: port.kind, bytes: Some(bytes) }),
            None => !port.chips.contains(c),
        }
}

/// The first array of a list that names a chip is that chip's.
pub proof fn lemma_array_on(values: Seq<(usize, DeviceValue)>, k: int)
    requires
        0 <= k < values.len(),
        forall|j: int| 0 <= j < k ==> (#[trigger] values[j]).0 != values[k].0,
    ensures
        array_on(values, values[k].0 as int) == Some(values[k].1),
    decreases values.len(),
{
    if k > 0 {
        let rest = values.skip(1);
        assert(rest[k - 1] == values[k]);
        assert(values[0].0 != values[k].0);
        assert forall|j: int| 0 <= j < k - 1 implies (#[trigger] rest[j]).0 != rest[k - 1].0 by {
            assert(rest[j] == values[j + 1]);
        }
        lemma_array_on(rest, k - 1);
    }
}

/// A list that names no array for a chip has none for it.
pub proof fn lemma_no_array_on(values: Seq<(usize, DeviceValue)>, chip: int)
    requires
        forall|j: int| 0 <= j < values.len() ==> (#[trigger] values[j]).0 != chip,
    ensures
        array_on(values, chip) is None,
    decreases values.len(),
{
    if values.len() > 0 {
        let rest = values.skip(1);
        assert(values[0].0 != chip);
        assert forall|j: int| 0 <= j < rest.len() implies (#[trigger] rest[j]).0 != chip by {
            assert(rest[j] == values[j + 1]);
        }
        lemma_no_array_on(rest, chip);
    }
}

/// The array of a chip among one more: that of those before, or the new one if it is the chip's.
pub proof fn lemma_array_on_next(values: Seq<(usize, DeviceValue)>, k: int, chip: int)
    requires
        0 <= k < values.len(),
    ensures
        array_on(values.take(k + 1), chip) == match array_on(values.take(k), chip) {
            Some(value) => Some(value),
            None => if values[k].0 == chip {
                Some(values[k].1)
            } else {
                None
            },
        },
    decreases k,
{
    reveal_with_fuel(array_on, 2);
    let (had, now) = (values.take(k), values.take(k + 1));
    assert(now[0] == values[0]);
    if k > 0 {
        let rest = values.skip(1);
        assert(had[0] == values[0]);
        assert(had.skip(1) =~= rest.take(k - 1));
        assert(now.skip(1) =~= rest.take(k));
        lemma_array_on_next(rest, k - 1, chip);
    }
}

/// Places do not go down as the arguments go on, and each argument that the chip has takes one.
pub proof fn lemma_places_rise(ports: Seq<ProgramPort>, c: int, i: int, n: int)
    requires
        0 <= i <= n,
    ensures
        0 <= place_on(ports, c, i) <= place_on(ports, c, n),
        i < n && ports[i].chips.contains(c) ==> place_on(ports, c, i) < place_on(ports, c, n),
    decreases n,
{
    if i < n {
        lemma_places_rise(ports, c, i, n - 1);
    } else if n > 0 {
        lemma_places_rise(ports, c, n - 1, n - 1);
    }
}

/// **The request's list of a chip has each argument at its place** (`place_on`).
pub proof fn lemma_picked(ports: Seq<ProgramPort>, all: Seq<ArgumentArrays>, c: int, n: int)
    requires
        0 <= n <= ports.len(),
        forall|i: int|
            0 <= i < n ==> (array_on((#[trigger] all[i]).values, c) is Some
                <==> ports[i].chips.contains(c)),
    ensures
        picked(all, c, n).len() == place_on(ports, c, n),
        forall|i: int|
            0 <= i < n && #[trigger] ports[i].chips.contains(c) ==> 0 <= place_on(ports, c, i)
                < picked(all, c, n).len() && Some(picked(all, c, n)[place_on(ports, c, i)])
                == array_on(all[i].values, c),
    decreases n,
{
    if n > 0 {
        lemma_picked(ports, all, c, n - 1);
        assert(array_on(all[n - 1].values, c) is Some <==> ports[n - 1].chips.contains(c));
        assert forall|i: int| 0 <= i < n && #[trigger] ports[i].chips.contains(c) implies 0
            <= place_on(ports, c, i) < picked(all, c, n).len() && Some(
            picked(all, c, n)[place_on(ports, c, i)],
        ) == array_on(all[i].values, c) by {
            lemma_places_rise(ports, c, i, n - 1);
        }
    }
}

/// **What the owner says that a step took is the values of the arguments, dealt to the chips.**
/// `all` are the arrays of each argument, `vals` the argument over its range.
pub proof fn lemma_takes_dealt(
    v: OwnerView,
    ports: Seq<ProgramPort>,
    all: Seq<ArgumentArrays>,
    vals: Seq<Laid>,
    lists: Seq<ChipLists>,
)
    requires
        0 <= v.chips,
        all.len() == ports.len() && vals.len() == ports.len(),
        lists.len() == v.chips,
        forall|i: int|
            0 <= i < ports.len() ==> carries(
                v,
                (#[trigger] all[i]).values,
                ports[i],
                vals[i].bytes,
            ),
        forall|c: int|
            0 <= c < v.chips ==> (#[trigger] lists[c]).arrays == arrays_of(
                v,
                picked(all, c, ports.len() as int),
            ),
    ensures
        dealt(ports, v.chips, vals, lists),
{
    let n = ports.len() as int;
    assert forall|c: int| 0 <= c < v.chips implies (#[trigger] lists[c]).arrays.len() == place_on(
        ports,
        c,
        n,
    ) by {
        lemma_chip_dealt(v, ports, all, vals, c);
    }
    assert forall|c: int, i: int|
        0 <= c < v.chips && 0 <= i < n && #[trigger] ports[i].chips.contains(c) implies 0
        <= place_on(ports, c, i) < lists[c].arrays.len() && lists[c].arrays[place_on(ports, c, i)]
        == (ChipBytes { chip: c, kind: ports[i].kind, bytes: vals[i].bytes }) by {
        lemma_chip_dealt(v, ports, all, vals, c);
        assert(lists[c].arrays == arrays_of(v, picked(all, c, n)));
    }
    reveal(dealt);
}

/// The arrays `values` of the owner as the driver is given them.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn arrays_of(v: OwnerView, values: Seq<DeviceValue>) -> Seq<ChipBytes> {
    Seq::new(
        values.len(),
        |i: int|
            {
                let of = v.values[values[i]];
                ChipBytes { chip: of.chip, kind: of.kind, bytes: of.bytes->0 }
            },
    )
}

/// One chip of `lemma_takes_dealt`.
proof fn lemma_chip_dealt(
    v: OwnerView,
    ports: Seq<ProgramPort>,
    all: Seq<ArgumentArrays>,
    vals: Seq<Laid>,
    c: int,
)
    requires
        0 <= c < v.chips,
        all.len() == ports.len() && vals.len() == ports.len(),
        forall|i: int|
            0 <= i < ports.len() ==> carries(
                v,
                (#[trigger] all[i]).values,
                ports[i],
                vals[i].bytes,
            ),
    ensures
        ({
            let own = arrays_of(v, picked(all, c, ports.len() as int));
            &&& own.len() == place_on(ports, c, ports.len() as int)
            &&& forall|i: int|
                0 <= i < ports.len() && #[trigger] ports[i].chips.contains(c) ==> 0 <= place_on(
                    ports,
                    c,
                    i,
                ) < own.len() && own[place_on(ports, c, i)] == (ChipBytes {
                    chip: c,
                    kind: ports[i].kind,
                    bytes: vals[i].bytes,
                })
        }),
{
    let n = ports.len() as int;
    assert forall|i: int| 0 <= i < n implies (array_on((#[trigger] all[i]).values, c) is Some
        <==> ports[i].chips.contains(c)) by {
        reveal(carries);
        assert(carries(v, all[i].values, ports[i], vals[i].bytes));
    }
    lemma_picked(ports, all, c, n);
    let own = arrays_of(v, picked(all, c, n));
    assert forall|i: int| 0 <= i < n && #[trigger] ports[i].chips.contains(c) implies 0 <= place_on(
        ports,
        c,
        i,
    ) < own.len() && own[place_on(ports, c, i)] == (ChipBytes {
        chip: c,
        kind: ports[i].kind,
        bytes: vals[i].bytes,
    }) by {
        reveal(carries);
        assert(carries(v, all[i].values, ports[i], vals[i].bytes));
        let x = array_on(all[i].values, c)->0;
        assert(picked(all, c, n)[place_on(ports, c, i)] == x);
    }
}

/// The kinds that each chip gives or gets are those of its ports, each at its place.
#[verifier::opaque]
pub open spec fn kinds_of_ports(
    ports: Seq<ProgramPort>,
    chips: int,
    kinds: Seq<ArrayKind>,
) -> bool {
    &&& forall|c: int|
        0 <= c < chips ==> kinds.len() == #[trigger] place_on(ports, c, ports.len() as int)
    &&& forall|c: int, i: int|
        0 <= c < chips && 0 <= i < ports.len() && #[trigger] ports[i].chips.contains(c)
            ==> kinds[place_on(ports, c, i)] == ports[i].kind
}

/// The chip of `chips` that has the port: the last one, and -1 if there is none. It is the only one
/// where each result lies on one chip (`one_chip_each`); `lemma_gives_dealt` shows it. The start
/// refuses a program without that.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn chip_of(port: ProgramPort, chips: int) -> int
    decreases chips,
{
    if chips <= 0 {
        -1
    } else if port.chips.contains(chips - 1) {
        chips - 1
    } else {
        chip_of(port, chips - 1)
    }
}

/// Where a chip has the port, `chip_of` is one that has it.
pub proof fn lemma_chip_of(port: ProgramPort, chips: int, c: int)
    requires
        0 <= c < chips,
        port.chips.contains(c),
    ensures
        0 <= chip_of(port, chips) < chips,
        port.chips.contains(chip_of(port, chips)),
    decreases chips,
{
    if !port.chips.contains(chips - 1) {
        lemma_chip_of(port, chips - 1, c);
    }
}

/// The bytes of result `r`, as long as `len`: those that its one chip gave. Of a result that no
/// chip has nobody hears, and it is zeros.
// verus-lint: allow(bytes): what an array holds
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn given_bytes(
    ports: Seq<ProgramPort>,
    chips: int,
    lists: Seq<ChipLists>,
    r: int,
    len: nat,
) -> Seq<u8> {
    let c = chip_of(ports[r], chips);
    if 0 <= c < chips && ports[r].chips.contains(c) {
        lists[c].arrays[place_on(ports, c, r)].bytes
    } else {
        Seq::new(len, |k: int| 0u8)
    }
}

/// **The results over their ranges**: each has the bytes that its one chip gave.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn results_of(
    ports: Seq<ProgramPort>,
    chips: int,
    at: Seq<MemRange>,
    lists: Seq<ChipLists>,
) -> Seq<Laid> {
    Seq::new(
        ports.len(),
        |r: int| Laid { at: at[r], bytes: given_bytes(ports, chips, lists, r, at[r].len) },
    )
}

/// **What a step gave is the results over their ranges, dealt to the chips**, where each result
/// lies on one chip.
pub proof fn lemma_gives_dealt(
    p: ProgramData,
    kinds: Seq<ArrayKind>,
    at: Seq<MemRange>,
    lists: Seq<ChipLists>,
)
    requires
        one_chip_each(p),
        at.len() == p.gives.len(),
        kinds_of_ports(p.gives, p.chips, kinds),
        of_kinds(lists, p.chips, kinds),
        forall|r: int|
            0 <= r < at.len() ==> (#[trigger] at[r]).len == p.gives[r].len && p.gives[r].len
                == size_of(p.gives[r].kind),
    ensures
        dealt(p.gives, p.chips, results_of(p.gives, p.chips, at, lists), lists),
        forall|r: int|
            0 <= r < at.len() ==> laid_whole(#[trigger] results_of(p.gives, p.chips, at, lists)[r]),
{
    let (ports, n) = (p.gives, p.gives.len() as int);
    let vals = results_of(ports, p.chips, at, lists);
    assert forall|c: int, r: int|
        0 <= c < p.chips && 0 <= r < n && #[trigger] ports[r].chips.contains(c) implies 0
        <= place_on(ports, c, r) < lists[c].arrays.len() && lists[c].arrays[place_on(ports, c, r)]
        == (ChipBytes { chip: c, kind: ports[r].kind, bytes: vals[r].bytes }) && laid_whole(
        vals[r],
    ) by {
        lemma_places_rise(ports, c, r, n);
        reveal(one_chip_each);
        reveal(kinds_of_ports);
        reveal(of_kinds);
        lemma_chip_of(ports[r], p.chips, c);
        assert(chip_of(ports[r], p.chips) == c);
        let _ = place_on(ports, c, n);
        let _ = lists[c].arrays[place_on(ports, c, r)];
    }
    assert(dealt(ports, p.chips, vals, lists)) by {
        reveal(dealt);
        reveal(kinds_of_ports);
        reveal(of_kinds);
    }
    assert forall|r: int| 0 <= r < at.len() implies laid_whole(#[trigger] vals[r]) by {
        let c = chip_of(ports[r], p.chips);
        let _ = at[r];
        if 0 <= c < p.chips && ports[r].chips.contains(c) {
            assert(laid_whole(vals[r]));
        }
    }
}

// ---------------------------------------------------------------- the whole
/// Where the arguments and results of a launch lie: at its pointers, as long as the ports, and
/// apart where the program writes.
#[verifier::opaque]
pub open spec fn spans_right(
    p: ProgramData,
    on: LaunchAt,
    takes: Seq<MemRange>,
    gives: Seq<MemRange>,
) -> bool {
    &&& takes.len() == p.takes.len() && gives.len() == p.gives.len() && p.in_place.len()
        == p.gives.len()
    &&& forall|i: int|
        0 <= i < takes.len() ==> range_at_pointer(on, #[trigger] p.takes[i], takes[i])
    &&& forall|r: int|
        0 <= r < gives.len() ==> range_at_pointer(on, #[trigger] p.gives[r], gives[r])
    &&& forall|r: int|
        0 <= r < gives.len() ==> (#[trigger] p.in_place[r] matches Some(i) ==> 0 <= i < takes.len()
            && gives[r] == takes[i])
    &&& forall|r: int, i: int|
        0 <= r < gives.len() && 0 <= i < takes.len() && p.in_place[r] != Some(i)
            ==> #[trigger] gives[r].addrs().disjoint(#[trigger] takes[i].addrs())
    &&& forall|r: int, r2: int|
        0 <= r < r2 < gives.len() ==> #[trigger] gives[r].addrs().disjoint(
            #[trigger] gives[r2].addrs(),
        )
}

/// Range `at` lies on the launch's device where slot `port.slot` points, as long as the port.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn range_at_pointer(on: LaunchAt, port: ProgramPort, at: MemRange) -> bool {
    &&& 0 <= port.slot < on.sent.words.len() && on.sent.words[port.slot] == SlotWord::Ptr(
        Some(at.addr()),
    )
    &&& at.device == on.dev && at.len == port.len
}

/// **The launch lies right**: from its ranges, from the memory at its arguments, and from what the
/// chips were given and gave.
pub proof fn lemma_lies_right(p: ProgramData, on: LaunchAt, l: LaunchNote, ran: RanLists)
    requires
        l.takes.len() == p.takes.len() && l.gives.len() == p.gives.len(),
        spans_right(p, on, l.takes.map_values(|a: Laid| a.at), l.gives.map_values(|a: Laid| a.at)),
        forall|i: int|
            0 <= i < l.takes.len() ==> laid_whole(#[trigger] l.takes[i]) && mem_has(
                on.m,
                l.takes[i],
            ),
        forall|r: int| 0 <= r < l.gives.len() ==> laid_whole(#[trigger] l.gives[r]),
        dealt(p.takes, p.chips, l.takes, ran.takes),
        dealt(p.gives, p.chips, l.gives, ran.gives),
    ensures
        lies_right(p, on, l, ran),
{
    let takes = l.takes.map_values(|a: Laid| a.at);
    let gives = l.gives.map_values(|a: Laid| a.at);
    reveal(spans_right);
    assert forall|i: int| 0 <= i < p.takes.len() implies at_pointer(
        on.sent,
        on.dev,
        #[trigger] p.takes[i],
        l.takes[i],
    ) && mem_has(on.m, l.takes[i]) by {
        assert(range_at_pointer(on, p.takes[i], takes[i]));
    }
    assert forall|r: int| 0 <= r < p.gives.len() implies at_pointer(
        on.sent,
        on.dev,
        #[trigger] p.gives[r],
        l.gives[r],
    ) by {
        assert(range_at_pointer(on, p.gives[r], gives[r]));
    }
    assert forall|r: int| 0 <= r < p.gives.len() implies (#[trigger] p.in_place[r] matches Some(i)
        ==> 0 <= i < p.takes.len() && l.gives[r].at == l.takes[i].at) by {
        if let Some(i) = p.in_place[r] {
            assert(gives[r] == takes[i]);
        }
    }
    assert forall|r: int, i: int|
        0 <= r < p.gives.len() && 0 <= i < p.takes.len() && p.in_place[r] != Some(i) implies apart(
        #[trigger] l.gives[r],
        #[trigger] l.takes[i],
    ) by {
        assert(gives[r].addrs().disjoint(takes[i].addrs()));
    }
    assert forall|r: int, r2: int| 0 <= r < r2 < p.gives.len() implies apart(
        #[trigger] l.gives[r],
        #[trigger] l.gives[r2],
    ) by {
        assert(gives[r].addrs().disjoint(gives[r2].addrs()));
    }
    reveal(lies_right);
}

} // verus!
