//! **Where the arrays of a launch lie**, as sentences about the ranges that `arguments` and
//! `results` give ([`arguments_right`], [`results_right`]), and what the claim makes of them
//! (`lemma_spans_right`).
#[cfg(verus_keep_ghost)]
use super::super::Span;
#[cfg(verus_keep_ghost)]
use super::deals::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::RangeView;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::{ProgramArrayWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SlotWord;
use vstd::prelude::*;

verus! {

/// Two ranges share a byte.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn meet(a: Span, b: Span) -> bool {
    a.at < b.at + b.len && b.at < a.at + a.len
}

/// The range is that of `array` from address `slot` of the call on.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn from_slot(
    at: Seq<u64>,
    slot: int,
    array: ProgramArrayWire,
    span: Span,
) -> bool {
    0 <= slot < at.len() && span.at == at[slot] && span.len == size_of(kind_of(array))
}

/// **The range of each argument**: where its slot points, inside an allocation, and apart from each
/// other one if the program takes one of the two for good.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn arguments_right(
    wire: ProgramWire,
    at: Seq<u64>,
    map: RangeView,
    all: Seq<Span>,
) -> bool {
    &&& all.len() == wire.takes@.len()
    &&& forall|i: int|
        0 <= i < all.len() ==> from_slot(
            at,
            wire.takes@[i].slot as int,
            wire.takes@[i].array,
            #[trigger] all[i],
        ) && map.inside(all[i].at as int, all[i].len as int)
    &&& forall|i: int, j: int|
        0 <= i < j < all.len() && (wire.takes@[i].donated || wire.takes@[j].donated) ==> !meet(
            #[trigger] all[i],
            #[trigger] all[j],
        )
}

/// **The range of each result**: that of its argument, or a new one where its slot points, which
/// shares no byte with an argument. No two share a byte.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn results_right(
    wire: ProgramWire,
    at: Seq<u64>,
    map: RangeView,
    arguments: Seq<Span>,
    all: Seq<Span>,
) -> bool {
    &&& all.len() == wire.gives@.len()
    &&& forall|r: int|
        0 <= r < all.len() ==> map.inside((#[trigger] all[r]).at as int, all[r].len as int)
            && match argument_of(wire, r) {
            Some(i) => i < arguments.len() && all[r] == arguments[i],
            None => from_slot(at, slot_of_result(wire, r), wire.gives@[r].array, all[r]),
        }
    &&& forall|r: int, r2: int|
        0 <= r < r2 < all.len() ==> !meet(#[trigger] all[r], #[trigger] all[r2])
    &&& forall|r: int, i: int|
        0 <= r < all.len() && 0 <= i < arguments.len() && argument_of(wire, r) is None ==> !meet(
            #[trigger] all[r],
            #[trigger] arguments[i],
        )
}

/// A range of the session as one of device `dev`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn on_device(dev: DeviceId, s: Span) -> MemRange {
    MemRange { device: dev, base: s.at as nat, len: s.len as nat }
}

/// The ranges as those of device `dev`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn all_on(dev: DeviceId, all: Seq<Span>) -> Seq<MemRange> {
    all.map_values(|s: Span| on_device(dev, s))
}

/// The launch's words are the addresses `at` on its device.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn points_at(on: LaunchAt, at: Seq<u64>) -> bool {
    &&& on.sent.words.len() == at.len()
    &&& forall|k: int|
        0 <= k < at.len() ==> #[trigger] on.sent.words[k] == SlotWord::Ptr(
            Some(Addr { device: on.dev, offset: at[k] as int }),
        )
}

/// Ranges that do not meet share no address.
proof fn lemma_apart(dev: DeviceId, a: Span, b: Span)
    requires
        !meet(a, b),
    ensures
        on_device(dev, a).addrs().disjoint(on_device(dev, b).addrs()),
{
}

/// **The ranges of a launch lie as the claim asks.** An array in place comes back over an argument
/// that was taken for good, which no other argument touches.
pub(in crate::seam::memory) proof fn lemma_spans_right(
    wire: ProgramWire,
    file: Seq<u8>,
    map: RangeView,
    on: LaunchAt,
    at: Seq<u64>,
    arguments: Seq<Span>,
    results: Seq<Span>,
)
    requires
        in_place_right(wire),
        points_at(on, at),
        arguments_right(wire, at, map, arguments),
        results_right(wire, at, map, arguments, results),
    ensures
        spans_right(data_of(wire, file), on, all_on(on.dev, arguments), all_on(on.dev, results)),
{
    let p = data_of(wire, file);
    let (takes, gives) = (all_on(on.dev, arguments), all_on(on.dev, results));
    assert(arguments.len() == wire.takes@.len()) by {
        reveal(arguments_right);
    }
    assert(results.len() == wire.gives@.len()) by {
        reveal(results_right);
    }
    assert forall|i: int| 0 <= i < takes.len() implies range_at_pointer(
        on,
        #[trigger] p.takes[i],
        takes[i],
    ) by {
        reveal(arguments_right);
        reveal(points_at);
        let _ = arguments[i];
        let _ = on.sent.words[wire.takes@[i].slot as int];
    }
    assert forall|r: int| 0 <= r < gives.len() implies range_at_pointer(
        on,
        #[trigger] p.gives[r],
        gives[r],
    ) by {
        lemma_result_at(wire, map, on, at, arguments, results, r);
    }
    assert forall|r: int| 0 <= r < gives.len() implies (#[trigger] p.in_place[r] matches Some(i)
        ==> 0 <= i < takes.len() && gives[r] == takes[i]) by {
        reveal(results_right);
        let _ = results[r];
    }
    assert forall|r: int, i: int|
        0 <= r < gives.len() && 0 <= i < takes.len() && p.in_place[r] != Some(
            i,
        ) implies #[trigger] gives[r].addrs().disjoint(#[trigger] takes[i].addrs()) by {
        lemma_result_apart(wire, map, at, arguments, results, r, i);
        lemma_apart(on.dev, results[r], arguments[i]);
    }
    assert forall|r: int, r2: int|
        0 <= r < r2 < gives.len() implies #[trigger] gives[r].addrs().disjoint(
        #[trigger] gives[r2].addrs(),
    ) by {
        reveal(results_right);
        lemma_apart(on.dev, results[r], results[r2]);
    }
    reveal(spans_right);
}

/// One result lies where its slot points: a new one by itself, one in place where its argument
/// does.
proof fn lemma_result_at(
    wire: ProgramWire,
    map: RangeView,
    on: LaunchAt,
    at: Seq<u64>,
    arguments: Seq<Span>,
    results: Seq<Span>,
    r: int,
)
    requires
        0 <= r < wire.gives@.len(),
        in_place_right(wire),
        points_at(on, at),
        arguments_right(wire, at, map, arguments),
        results_right(wire, at, map, arguments, results),
    ensures
        range_at_pointer(
            on,
            port_of(slot_of_result(wire, r), wire.gives@[r].array, wire.mesh as int),
            on_device(on.dev, results[r]),
        ),
{
    reveal(arguments_right);
    reveal(results_right);
    reveal(in_place_right);
    reveal(points_at);
    let _ = results[r];
    let _ = wire.gives@[r];
    if let Some(i) = argument_of(wire, r) {
        let _ = arguments[i];
    }
    let _ = on.sent.words[slot_of_result(wire, r)];
}

/// A result shares no byte with an argument that it does not come back in.
proof fn lemma_result_apart(
    wire: ProgramWire,
    map: RangeView,
    at: Seq<u64>,
    arguments: Seq<Span>,
    results: Seq<Span>,
    r: int,
    i: int,
)
    requires
        0 <= r < wire.gives@.len(),
        0 <= i < arguments.len(),
        argument_of(wire, r) != Some(i),
        in_place_right(wire),
        arguments_right(wire, at, map, arguments),
        results_right(wire, at, map, arguments, results),
    ensures
        !meet(results[r], arguments[i]),
{
    reveal(arguments_right);
    reveal(results_right);
    reveal(in_place_right);
    let _ = results[r];
    let _ = arguments[i];
    let _ = wire.gives@[r];
    if let Some(own) = argument_of(wire, r) {
        let _ = arguments[own];
        assert(wire.takes@[own].donated);
    }
}

} // verus!
