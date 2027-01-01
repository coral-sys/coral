//! **The launch as the claim has it** ([`note_of`]): its arguments are what the memory has at its
//! pointers, its results what the chips gave, and it lies right (`lemma_note`).
#[cfg(verus_keep_ghost)]
use super::super::super::programs::{Call, Loaded};
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::Span;
#[cfg(verus_keep_ghost)]
use super::deals::*;
#[cfg(verus_keep_ghost)]
use super::sources::*;
#[cfg(verus_keep_ghost)]
use super::spans::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use crate::own::DeviceValue;
#[cfg(verus_keep_ghost)]
use crate::own::{SentStep, StepRequest};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::of_kinds;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
use coral_backend_compiled_model::ranges::ToldRanges;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::same_on;
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::program::ProgramArrayWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use crate::own::view::OwnerView;
use coral_backend_compiled_model::calls::{LaunchAt, ProgramData};
use vstd::prelude::*;

verus! {

/// **What a launch is held against**: the program with its file, what the launch received, and
/// where its arrays lie.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub(in crate::seam::memory) ghost struct LaunchPlace {
    /// The program.
    pub wire: ProgramWire,
    /// The digest of its file.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    pub file: Seq<u8>,
    /// Where the launch was made.
    pub on: LaunchAt,
    /// The range of each argument.
    pub arguments: Seq<Span>,
    /// The range of each result.
    pub results: Seq<Span>,
}

/// The arguments of the launch, as what memory `m` has on their ranges.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn taken_at(l: LaunchPlace, m: Mem) -> Seq<LaidBytes> {
    l.arguments.map_values(|s: Span| mem_laid(m, on_device(l.on.dev, s)))
}

/// **The launch's note**: `program` and `call` are its place in the table and among the driver's
/// calls.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn note_of(
    l: LaunchPlace,
    m: Mem,
    ran: RanLists,
    program: int,
    call: int,
) -> LaunchNote {
    let p = data_of(l.wire, l.file);
    LaunchNote {
        program,
        call,
        takes: taken_at(l, m),
        gives: results_of(p.gives, p.chips, all_on(l.on.dev, l.results), ran.gives),
    }
}

/// Each argument has values that hold what the memory has on its range.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn all_held(
    o: OwnerView,
    l: LaunchPlace,
    m: Mem,
    all: Seq<ArgumentArrays>,
) -> bool {
    &&& all.len() == l.wire.takes@.len()
    &&& forall|i: int|
        0 <= i < all.len() ==> values_hold(
            o,
            l.wire.takes@[i].array,
            (#[trigger] all[i]).values,
            taken_at(l, m)[i].bytes,
        )
}

/// The request gives each chip its own arrays of the arguments, in their order.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn asks_for(
    r: StepRequest,
    chips: int,
    all: Seq<ArgumentArrays>,
) -> bool {
    &&& r.chips@.len() == chips
    &&& forall|c: int|
        0 <= c < chips ==> (#[trigger] r.chips@[c]).takes@ == picked(all, c, all.len() as int)
}

/// Values that hold the bytes of an array are the value of its port.
proof fn lemma_held_carries(
    o: OwnerView,
    a: ProgramArrayWire,
    slot: int,
    values: Seq<(usize, DeviceValue)>,
    bytes: Seq<u8>,
)
    requires
        values_hold(o, a, values, bytes),
    ensures
        carries(o, values, port_of(slot, a, o.chips), bytes),
{
    let port = port_of(slot, a, o.chips);
    reveal(values_hold);
    assert forall|c: int| 0 <= c < o.chips implies match #[trigger] array_on(values, c) {
        Some(x) => port.chips.contains(c) && o.values.contains_key(x) && o.values[x] == (ValueView {
            chip: c,
            kind: port.kind,
            bytes: Some(bytes),
        }),
        None => !port.chips.contains(c),
    } by {
        if exists|k: int| 0 <= k < values.len() && (#[trigger] values[k]).0 == c {
            let k = choose|k: int| 0 <= k < values.len() && (#[trigger] values[k]).0 == c;
            lemma_array_on(values, k);
        } else {
            lemma_no_array_on(values, c);
            assert(!has_chip(values, c)) by {
                reveal(has_chip);
            }
            assert(!chips_of(a.place, o.chips).contains(c));
        }
    }
    reveal(carries);
}

/// What the owner says that the step took is the launch's arguments, dealt to the chips.
proof fn lemma_note_takes(
    o: OwnerView,
    l: LaunchPlace,
    m: Mem,
    all: Seq<ArgumentArrays>,
    r: StepRequest,
)
    requires
        0 <= o.chips == l.wire.mesh,
        l.arguments.len() == l.wire.takes@.len(),
        all_held(o, l, m, all),
        asks_for(r, o.chips, all),
    ensures
        dealt(data_of(l.wire, l.file).takes, o.chips, taken_at(l, m), taken_by(o, r)),
{
    let ports = data_of(l.wire, l.file).takes;
    let lists = taken_by(o, r);
    assert(all.len() == ports.len() && lists.len() == o.chips) by {
        reveal(all_held);
        reveal(asks_for);
    }
    assert forall|i: int| 0 <= i < ports.len() implies carries(
        o,
        (#[trigger] all[i]).values,
        ports[i],
        taken_at(l, m)[i].bytes,
    ) by {
        reveal(all_held);
        let takes = l.wire.takes@[i];
        lemma_held_carries(
            o,
            takes.array,
            takes.slot as int,
            all[i].values,
            taken_at(l, m)[i].bytes,
        );
    }
    assert forall|c: int| 0 <= c < o.chips implies (#[trigger] lists[c]).arrays == arrays_of(
        o,
        picked(all, c, ports.len() as int),
    ) by {
        reveal(asks_for);
        let _ = r.chips@[c];
        assert(lists[c].arrays =~= arrays_of(o, r.chips@[c].takes@));
    }
    lemma_takes_dealt(o, ports, all, taken_at(l, m), lists);
}

/// **The launch lies right.** `m` is the memory of the ranges, and `l.on.m` the one that the launch
/// is told over: they have the same bytes at each argument.
pub(in crate::seam::memory) proof fn lemma_note(
    o: OwnerView,
    l: LaunchPlace,
    m: Mem,
    all: Seq<ArgumentArrays>,
    r: StepRequest,
    ran: RanLists,
    n: LaunchNote,
)
    requires
        n == note_of(l, m, ran, n.program, n.call),
        0 <= o.chips == l.wire.mesh,
        l.arguments.len() == l.wire.takes@.len() && l.results.len() == l.wire.gives@.len(),
        ported(l.wire),
        spans_right(
            data_of(l.wire, l.file),
            l.on,
            all_on(l.on.dev, l.arguments),
            all_on(l.on.dev, l.results),
        ),
        forall|i: int| 0 <= i < l.arguments.len() ==> mem_has(l.on.m, #[trigger] taken_at(l, m)[i]),
        all_held(o, l, m, all),
        asks_for(r, o.chips, all),
        ran.takes == taken_by(o, r),
        of_kinds(ran.gives, o.chips, o.programs[r.program.place()].gives),
        kinds_of_ports(data_of(l.wire, l.file).gives, o.chips, o.programs[r.program.place()].gives),
    ensures
        lies_right(data_of(l.wire, l.file), l.on, n, ran),
{
    let p = data_of(l.wire, l.file);
    let kinds = o.programs[r.program.place()].gives;
    let at = all_on(l.on.dev, l.results);
    lemma_note_takes(o, l, m, all, r);
    lemma_ported(l.wire, l.file);
    assert forall|r: int| 0 <= r < at.len() implies (#[trigger] at[r]).len == p.gives[r].len
        && p.gives[r].len == size_of(p.gives[r].kind) by {
        reveal(spans_right);
        assert(range_at_pointer(l.on, p.gives[r], at[r]));
    }
    lemma_gives_dealt(p, kinds, at, ran.gives);
    assert(n.takes.map_values(|a: LaidBytes| a.at) =~= all_on(l.on.dev, l.arguments));
    assert(n.gives.map_values(|a: LaidBytes| a.at) =~= at);
    lemma_lies_right(p, l.on, n, ran);
}

// ---------------------------------------------------------------- what the device is told
/// The arrays that were laid, and their owner, at one moment.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub(in crate::seam) ghost struct MemoryAt {
    /// The memory.
    pub told: ToldRanges,
    /// The owner of the values.
    pub owner: OwnerView,
}

/// The program of a launch, and where the launch was made.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub(in crate::seam) ghost struct LaunchOf {
    /// The program's place in the table.
    pub program: int,
    /// The program.
    pub data: ProgramData,
    /// Where it was launched.
    pub on: LaunchAt,
}

/// **The call is the launch `of`**, of this program, on the device of the memory `told`: its words
/// are the call's addresses. The memory that the launch is told over has the bytes of the ranges'
/// own on this device.
#[verifier::opaque]
pub(in crate::seam) open spec fn launch_of(
    of: LaunchOf,
    program: Loaded,
    call: Call,
    told: ToldRanges,
) -> bool {
    &&& of.data == program.data() && of.on.dev == told.dev
    &&& call.is_of(of.on.sent, told.dev)
    &&& same_on(told.dev, mem_of(told.laid), of.on.m)
}

/// `l` is the launch `of`: the last call of the driver, which ran the program's file. It lies
/// right, and the memory behind it is the one before with its results laid over it.
#[verifier::opaque]
pub(in crate::seam) open spec fn is_launch(
    of: LaunchOf,
    before: MemoryAt,
    after: MemoryAt,
    l: LaunchNote,
) -> bool {
    let calls = after.owner.calls;
    &&& l.program == of.program && l.call == calls.len() - 1 && 0 <= l.call
    &&& calls.last() matches CallMade::RanFile { file, ran } && file == of.data.file && lies_right(
        of.data,
        of.on,
        l,
        ran,
    )
    &&& mem_of(after.told.laid) == mem_of(before.told.laid + l.gives)
}

/// **What a launch that the device took did** (`RangeContents::launch`): behind calls that ran
/// nothing the driver ran the program, once, and it is a launch that lies right. Its ticket stands
/// behind that call.
#[verifier::opaque]
pub(in crate::seam) open spec fn launched(
    of: LaunchOf,
    before: MemoryAt,
    after: MemoryAt,
    ticket: nat,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    let (v, v2) = (before.owner, after.owner);
    &&& v2.calls.len() > 0 && quiet(v.calls, v2.calls.drop_last(), file_did)
    &&& exists|l: LaunchNote| #[trigger] is_launch(of, before, after, l)
    &&& !v.line.contains_key(ticket) && v2.line == v.line.insert(ticket, v2.calls.len() as int)
    &&& v2.live && v2.chips == v.chips && v2.programs == v.programs && v2.reads == v.reads
}

/// **A value that got no result and was not taken for good holds after the step what it held
/// before.** So of what the memory names only the arrays of arguments that the program took for
/// good are others.
pub(in crate::seam) proof fn lemma_others_kept(
    v: OwnerView,
    v2: OwnerView,
    r: StepRequest,
    sent: SentStep,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
    x: DeviceValue,
)
    requires
        step_ran(v, v2, r, sent, file_did),
        v.values.contains_key(x),
        !got_result(r, sent.made@, x),
        !is_donated(v, r, x),
    ensures
        v2.values.contains_key(x) && v2.values[x] == v.values[x],
{
    reveal(step_ran);
    reveal(step_done);
}

/// **Such a launch is right by the driver's list of calls**, which is what an entry of the story
/// asks.
pub(in crate::seam) proof fn lemma_is_right(
    of: LaunchOf,
    before: MemoryAt,
    after: MemoryAt,
    l: LaunchNote,
)
    requires
        is_launch(of, before, after, l),
        of.on.sent.code == of.data.text,
        of.data.in_place.len() == of.data.gives.len(),
    ensures
        launch_right(of.data, after.owner.calls, of.on, l),
{
    reveal(is_launch);
    reveal(launch_right);
}

} // verus!
