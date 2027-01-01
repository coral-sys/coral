//! **What the driver of a device was asked to do** ([`CallMade`]), and what of it a launch, an
//! upload or a read-back is ([`EntryNote`]).
//!
//! The driver's contract keeps the list of the calls that it got. Nobody else can add to it, so
//! whoever says what the device did has to say it of this list. A backend that keeps a story of its
//! own beside the list proves nothing: it may write down one program and run another.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::laid::*;
pub use variants::{CallMade, EntryNote};
use coral_spec::execution::memory::{DeviceId, Mem};
use coral_spec::execution::run::Sent;
use crate::laid::Laid;
use vstd::prelude::*;

verus! {

/// What an array is: the number of its elements' format, and its lengths.
pub ghost struct ArrayKind {
    /// The format.
    pub element: nat,
    /// The bytes of one element of it.
    pub width: nat,
    /// The lengths, the slowest-running first.
    pub dims: Seq<nat>,
}

/// The bytes of an array of kind `k`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn size_of(k: ArrayKind) -> nat {
    k.dims.fold_left(k.width, |n: nat, d: nat| n * d)
}

/// **What says what it holds**: an array of one chip.
pub trait HoldsBytes {
    /// What it holds. **Until the call that makes it has ended well the word means nothing**:
    /// nobody promises these bytes before.
    spec fn holds(&self) -> ChipBytes;
}

/// **What keeps the list of the calls that it got**: the driver of one device. Only its own
/// promises lengthen the list, so whoever holds the driver and speaks of its list speaks of what it
/// was asked.
pub trait KeepsCalls {
    /// Every call that it got.
    spec fn calls(&self) -> Seq<CallMade>;

    /// **What a compiled file does**: with these arguments, chip by chip, it may give these
    /// results. Nothing says more of it here. That a declared program's file keeps the contract of
    /// its launch is a premise of its own, in these words
    /// (`coral_backend_compiled_model::declared::program_right`).
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool;
}

/// What the array of one chip holds, or will hold once the call that makes it has ended well.
pub ghost struct ChipBytes {
    /// The chip.
    pub chip: int,
    /// What it is.
    pub kind: ArrayKind,
    /// Its bytes, row-major.
    pub bytes: Seq<u8>,
}

/// The arrays of one chip, in the program's order.
pub ghost struct ChipLists {
    /// The arrays.
    pub arrays: Seq<ChipBytes>,
}

/// **What one launch took and gave**, as values over the ranges that it points to.
pub ghost struct LaunchNote {
    /// The program, by its place in the table.
    pub program: int,
    /// The driver's call that it was.
    pub call: int,
    /// Its arguments.
    pub takes: Seq<Laid>,
    /// Its results.
    pub gives: Seq<Laid>,
}

/// What a program took and gave, chip by chip.
pub ghost struct RanLists {
    /// What it took.
    pub takes: Seq<ChipLists>,
    /// What it gave. It holds once the call has ended well, and until then the word means nothing.
    pub gives: Seq<ChipLists>,
}

/// The arrays of each chip are of the kinds `kinds`, in this order.
#[verifier::opaque]
pub open spec fn are_of(lists: Seq<ChipLists>, kinds: Seq<ArrayKind>) -> bool {
    forall|c: int|
        0 <= c < lists.len() ==> (#[trigger] lists[c]).arrays.map_values(|a: ChipBytes| a.kind)
            == kinds
}

/// Where a launch was made: on which device, over which memory, and what it received.
pub ghost struct LaunchAt {
    /// The device.
    pub dev: DeviceId,
    /// Its memory.
    pub m: Mem,
    /// What the launch received.
    pub sent: Sent,
}

/// One argument or result of a program: a value that lies whole on each of `chips`.
///
/// **A value that is cut over the chips has no word here.** It is one port for each part. So a plan
/// whose programs cut a value inside themselves, as the first words of Llama do, is not covered.
pub ghost struct ProgramPort {
    /// The launch's pointer slot.
    pub slot: int,
    /// What each chip's array is.
    pub kind: ArrayKind,
    /// Its bytes.
    pub len: nat,
    /// The chips that have it.
    pub chips: ISet<int>,
}

/// **A program as the start gave it.** That `file` was compiled from `text`, and that the ports are
/// the program's, is trusted of its makers.
///
/// Each result lies on one chip (`one_chip_each`): a copy on another chip is another result. Two
/// copies would be equal only once the program has ended well, and the next launch takes them
/// before.
pub ghost struct ProgramData {
    /// The digest of its text, which is that of its launches.
    pub text: Seq<u8>,
    /// The digest of its compiled file.
    pub file: Seq<u8>,
    /// How many chips run it.
    pub chips: int,
    /// What it takes.
    pub takes: Seq<ProgramPort>,
    /// What it gives.
    pub gives: Seq<ProgramPort>,
    /// Of each result, the argument in whose place it comes back.
    pub in_place: Seq<Option<int>>,
}

/// Each result of the program lies on one chip.
#[verifier::opaque]
pub open spec fn one_chip_each(p: ProgramData) -> bool {
    forall|r: int, c: int, c2: int|
        0 <= r < p.gives.len() && #[trigger] p.gives[r].chips.contains(c)
            && #[trigger] p.gives[r].chips.contains(c2) ==> c == c2
}

/// The place of port `i` among those that lie on `chip`: each chip's lists have its own arrays
/// alone.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn place_on(ports: Seq<ProgramPort>, chip: int, i: int) -> int
    decreases i,
{
    if i <= 0 {
        0
    } else if ports[i - 1].chips.contains(chip) {
        place_on(ports, chip, i - 1) + 1
    } else {
        place_on(ports, chip, i - 1)
    }
}

/// **`lists` are the values `vals`, dealt to the chips by `ports`**: each chip that has a value has
/// all of its bytes, and what it has is of the port's kind. So two chips with one value have equal
/// copies.
#[verifier::opaque]
pub open spec fn dealt(
    ports: Seq<ProgramPort>,
    chips: int,
    vals: Seq<Laid>,
    lists: Seq<ChipLists>,
) -> bool {
    &&& vals.len() == ports.len() && lists.len() == chips
    &&& forall|c: int|
        0 <= c < chips ==> (#[trigger] lists[c]).arrays.len() == place_on(
            ports,
            c,
            ports.len() as int,
        )
    &&& forall|c: int, i: int|
        0 <= c < chips && 0 <= i < ports.len() && #[trigger] ports[i].chips.contains(c) ==> 0
            <= place_on(ports, c, i) < lists[c].arrays.len() && lists[c].arrays[place_on(
            ports,
            c,
            i,
        )] == (ChipBytes { chip: c, kind: ports[i].kind, bytes: vals[i].bytes })
}

/// The memory has the bytes of `a` on its range.
#[verifier::opaque]
pub open spec fn mem_has(m: Mem, a: Laid) -> bool {
    forall|x: Addr| #[trigger]
        covers(a, x) ==> m.bytes.contains_key(x) && m.bytes[x] == byte_at(a, x)
}

/// Value `a` lies on device `dev` where slot `port.slot` of the call points, over just the bytes of
/// the port.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn at_pointer(sent: Sent, dev: DeviceId, port: ProgramPort, a: Laid) -> bool {
    &&& 0 <= port.slot < sent.words.len() && sent.words[port.slot] == SlotWord::Ptr(
        Some(a.at.addr()),
    )
    &&& a.at.device == dev && a.at.len == port.len && laid_whole(a)
}

/// Two values share no address.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn apart(a: Laid, b: Laid) -> bool {
    a.at.addrs().disjoint(b.at.addrs())
}

/// **The values of `l` lie where the launch points, over the memory `m`**, and are what the chips
/// were given (`takes`) and gave (`gives`). Each argument holds the bytes that the memory has
/// there. **A result shares no byte with an argument, but with the one in whose place it comes
/// back**: so no argument sees what the program writes, and the words that the event read stand
/// there still when it has ended.
#[verifier::opaque]
pub open spec fn lies_right(p: ProgramData, on: LaunchAt, l: LaunchNote, ran: RanLists) -> bool {
    let sent = on.sent;
    &&& dealt(p.takes, p.chips, l.takes, ran.takes) && dealt(p.gives, p.chips, l.gives, ran.gives)
    &&& forall|i: int|
        0 <= i < p.takes.len() ==> at_pointer(sent, on.dev, #[trigger] p.takes[i], l.takes[i])
            && mem_has(on.m, l.takes[i])
    &&& forall|r: int|
        0 <= r < p.gives.len() ==> at_pointer(sent, on.dev, #[trigger] p.gives[r], l.gives[r])
    &&& forall|r: int|
        0 <= r < p.gives.len() ==> (#[trigger] p.in_place[r] matches Some(i) ==> 0 <= i
            < p.takes.len() && l.gives[r].at == l.takes[i].at)
    &&& forall|r: int, i: int|
        0 <= r < p.gives.len() && 0 <= i < p.takes.len() && p.in_place[r] != Some(i) ==> apart(
            #[trigger] l.gives[r],
            #[trigger] l.takes[i],
        )
    &&& forall|r: int, r2: int|
        0 <= r < r2 < p.gives.len() ==> apart(#[trigger] l.gives[r], #[trigger] l.gives[r2])
}

/// **A launch that received `on.sent` is call `l.call` of the driver**: that call ran the file of
/// the program whose text the launch names, on what the memory has where the launch points.
#[verifier::opaque]
pub open spec fn launch_right(
    p: ProgramData,
    calls: Seq<CallMade>,
    on: LaunchAt,
    l: LaunchNote,
) -> bool {
    &&& 0 <= l.call < calls.len()
    &&& calls[l.call] matches CallMade::RanFile { file, ran } && file == p.file && lies_right(
        p,
        on,
        l,
        ran,
    )
    &&& on.sent.code == p.text && p.in_place.len() == p.gives.len()
}

/// **Calls that ran nothing**: bytes that were sent, and ends that were seen. Of an end of a
/// program the driver said what the file did (`file_did`).
// verus-lint: allow(bytes): a file is named by the bytes of its digest
#[verifier::opaque]
pub open spec fn quiet(
    before: Seq<CallMade>,
    after: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& before.is_prefix_of(after)
    &&& forall|k: int|
        before.len() <= k < after.len() ==> match #[trigger] after[k] {
            CallMade::Sent { .. } => true,
            CallMade::Ended { call } => 0 <= call < k && (after[call] matches CallMade::RanFile {
                file,
                ran,
            } ==> file_did(file, ran)),
            _ => false,
        }
}

/// The driver saw the work of call `call` end, without an error.
#[verifier::opaque]
pub open spec fn call_ended(calls: Seq<CallMade>, call: int) -> bool {
    exists|k: int| 0 <= k < calls.len() && #[trigger] calls[k] == CallMade::Ended { call }
}

/// A list of calls that only grew keeps what it had.
pub proof fn lemma_calls_grew(calls: Seq<CallMade>, more: Seq<CallMade>)
    ensures
        forall|c: int| #[trigger] call_ended(calls, c) ==> call_ended(calls + more, c),
{
    reveal(call_ended);
    assert forall|c: int| #[trigger] call_ended(calls, c) implies call_ended(calls + more, c) by {
        let k = choose|k: int|
            0 <= k < calls.len() && #[trigger] calls[k] == CallMade::Ended { call: c };
        assert((calls + more)[k] == calls[k]);
    }
}

/// A launch stays the call that it was when the list grows.
pub proof fn lemma_launch_stays(
    p: ProgramData,
    calls: Seq<CallMade>,
    more: Seq<CallMade>,
    on: LaunchAt,
    l: LaunchNote,
)
    requires
        launch_right(p, calls, on, l),
    ensures
        launch_right(p, calls + more, on, l),
{
    reveal(launch_right);
    assert((calls + more)[l.call] == calls[l.call]);
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors that Verus makes for them.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use super::{ChipBytes, LaunchNote, RanLists};
    use crate::laid::Laid;
    use coral_spec::execution::memory::MemRange;
    use vstd::prelude::*;

    verus! {

/// One call that the driver got, and what came of it.
pub ghost enum CallMade {
    /// It brought these bytes to a chip.
    Sent {
        /// What the array holds.
        array: ChipBytes,
    },
    /// It ran the program of this file, once on every chip: what each chip took and gave, in the
    /// program's order. What was given holds once the call has ended well.
    RanFile {
        /// The digest of the file.
        file: Seq<u8>,
        /// What each chip took and gave.
        ran: RanLists,
    },
    /// It may have run a program. Nobody can say.
    MayHaveRun,
    /// It began to copy this array to the host.
    Read {
        /// What the array held at the call.
        array: ChipBytes,
    },
    /// It said that the work of call `call` of this list has ended, on every chip and without an
    /// error.
    Ended {
        /// The call's place in the list.
        call: int,
    },
}

/// **What one entry of the log was**, in the words of the driver's calls.
pub ghost enum EntryNote {
    /// A launch of a program.
    Launch(LaunchNote),
    /// The host's bytes were laid over a range of the device. That is no call of the driver: they
    /// go to the chips with the first launch that takes them.
    Upload {
        /// The bytes, over their range.
        to: Laid,
    },
    /// The bytes of `from` were laid over a range of the host. `calls`: the calls that brought
    /// them, none where the host had them.
    ReadBack {
        /// The range of the device.
        from: MemRange,
        /// The bytes, over the host's range.
        to: Laid,
        /// The driver's reads.
        calls: Seq<int>,
    },
}

} // verus!
}
