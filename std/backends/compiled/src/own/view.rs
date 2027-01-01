//! **What the owner of a device is, for proofs** ([`OwnerView`]), and what each of its calls does
//! to that. The files above the owner read this and nothing else of it.
//!
//! A value has bytes, wherever they are: on the host, on the chip, or still to be made by a step
//! that runs. What an array of a step holds is named at once and means nothing until the step has
//! ended well, and the story asks for no more.
use super::ids::DeviceValue;
#[cfg(verus_keep_ghost)]
use super::words::{ResultGoes, SentStep, StepRequest};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::of_kinds;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_model::calls::{ArrayKind, CallMade};
#[cfg(verus_keep_ghost)]
pub use coral_backend_compiled_model::calls::quiet;
use vstd::prelude::*;

verus! {

/// One value: an array of one chip that a session keeps.
pub ghost struct ValueView {
    /// Its chip.
    pub chip: int,
    /// What it is.
    pub kind: ArrayKind,
    /// Its bytes. `None`: it holds nothing yet, or a step took its array for good and gave none
    /// back.
    // verus-lint: allow(bytes): what an array holds
    pub bytes: Option<Seq<u8>>,
}

/// A loaded program.
pub ghost struct LoadedView {
    /// The digest of its file.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    pub file: Seq<u8>,
    /// What each chip gives to it, in its order.
    pub takes: Seq<ArrayKind>,
    /// What each chip gets from it.
    pub gives: Seq<ArrayKind>,
    /// Which arguments it takes for good.
    pub donated: Seq<bool>,
}

/// **The owner.** Once it has ended nothing is said of it but its calls.
pub ghost struct OwnerView {
    /// Whether it is live.
    pub live: bool,
    /// How many chips the device has.
    pub chips: int,
    /// Its values.
    pub values: IMap<DeviceValue, ValueView>,
    /// Its programs, by their places.
    pub programs: Seq<LoadedView>,
    /// The calls that its driver got.
    pub calls: Seq<CallMade>,
    /// **The one line of ends**: each number that was given, with how many calls the driver had got
    /// by then. Its end is told once all of these have ended.
    pub line: IMap<nat, int>,
    /// The reads whose bytes nobody took: by their number, the driver's call.
    pub reads: IMap<nat, int>,
}

/// Every program and read among the first `n` calls has ended, by the driver's word.
#[verifier::opaque]
pub open spec fn ended_below(calls: Seq<CallMade>, n: int) -> bool {
    forall|k: int|
        0 <= k < n && k < calls.len() && ((#[trigger] calls[k]) is RanFile || calls[k] is Read)
            ==> call_ended(calls, k)
}

/// What value `x` holds, as an array of its chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn held_by(v: OwnerView, x: DeviceValue) -> ChipBytes {
    let of = v.values[x];
    ChipBytes { chip: of.chip, kind: of.kind, bytes: of.bytes->0 }
}

/// The values that a step takes, chip by chip, as arrays.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn taken_by(v: OwnerView, r: StepRequest) -> Seq<ChipLists> {
    Seq::new(
        r.chips@.len(),
        |c: int|
            ChipLists {
                arrays: Seq::new(
                    r.chips@[c].takes@.len(),
                    |i: int| held_by(v, r.chips@[c].takes@[i]),
                ),
            },
    )
}

/// How many new values a result makes: one, or none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn new_of(goes: ResultGoes) -> int {
    if goes is New {
        1
    } else {
        0
    }
}

/// How many results before result `i` of chip `c` made a new value, chip by chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn new_before(r: StepRequest, c: int, i: int) -> int
    decreases c, i,
{
    if i > 0 {
        new_before(r, c, i - 1) + new_of(r.chips@[c].gives@[i - 1])
    } else if c > 0 {
        new_before(r, c - 1, r.chips@[c - 1].gives@.len() as int)
    } else {
        0
    }
}

/// Where result `i` of chip `c` lies after the step.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn goes_to(r: StepRequest, made: Seq<DeviceValue>, c: int, i: int) -> Option<
    DeviceValue,
> {
    match r.chips@[c].gives@[i] {
        ResultGoes::Into(value) => Some(value),
        ResultGoes::New => Some(made[new_before(r, c, i)]),
        ResultGoes::Nowhere => None,
    }
}

/// Value `x` is an argument that the step takes for good.
#[verifier::opaque]
pub open spec fn is_donated(v: OwnerView, r: StepRequest, x: DeviceValue) -> bool {
    exists|c: int, i: int|
        0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].takes@.len()
            && #[trigger] r.chips@[c].takes@[i] == x && v.programs[r.program.place()].donated[i]
}

/// Value `x` got a result of the step.
#[verifier::opaque]
pub open spec fn got_result(r: StepRequest, made: Seq<DeviceValue>, x: DeviceValue) -> bool {
    exists|c: int, i: int|
        0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].gives@.len() && #[trigger] goes_to(
            r,
            made,
            c,
            i,
        ) == Some(x)
}

/// **What a step that the device took did to the values.** Each result is in the value that the
/// request names; an argument that was taken for good and got none back holds nothing; every other
/// value is as it was; the new ones are new.
#[verifier::opaque]
pub open spec fn step_done(
    v: OwnerView,
    v2: OwnerView,
    r: StepRequest,
    made: Seq<DeviceValue>,
    gave: Seq<ChipLists>,
) -> bool {
    &&& forall|c: int, i: int|
        0 <= c < r.chips@.len() && 0 <= i < r.chips@[c].gives@.len() ==> (#[trigger] goes_to(
            r,
            made,
            c,
            i,
        ) matches Some(x) ==> v2.values.contains_key(x) && v2.values[x] == (ValueView {
            chip: c,
            kind: v.programs[r.program.place()].gives[i],
            bytes: Some(gave[c].arrays[i].bytes),
        }))
    &&& forall|x: DeviceValue| #[trigger]
        v2.values.contains_key(x) <==> v.values.contains_key(x) || made.contains(x)
    &&& forall|k: int| 0 <= k < made.len() ==> !v.values.contains_key(#[trigger] made[k])
    &&& made.no_duplicates()
    &&& forall|x: DeviceValue| #[trigger]
        v.values.contains_key(x) && !got_result(r, made, x) ==> v2.values[x] == if is_donated(
            v,
            r,
            x,
        ) {
            ValueView { bytes: None, ..v.values[x] }
        } else {
            v.values[x]
        }
}

/// **The driver ran the step**: behind calls that ran nothing, its last call is the program of the
/// request, on what the values held; and its ticket stands behind that call in the line.
// verus-lint: allow(bytes): what a program did is a word of its file's bytes and its arrays
#[verifier::opaque]
pub open spec fn step_ran(
    v: OwnerView,
    v2: OwnerView,
    r: StepRequest,
    sent: SentStep,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    let p = v.programs[r.program.place()];
    &&& v2.calls.len() > 0 && quiet(v.calls, v2.calls.drop_last(), file_did)
    &&& v2.calls.last() matches CallMade::RanFile { file, ran } && file == p.file && ran.takes
        == taken_by(v, r) && ran.gives.len() == r.chips@.len() && of_kinds(
        ran.gives,
        v.chips,
        p.gives,
    ) && step_done(v, v2, r, sent.made@, ran.gives)
    &&& !v.line.contains_key(sent.ticket.at()) && v2.line == v.line.insert(
        sent.ticket.at(),
        v2.calls.len() as int,
    )
    &&& v2.live && v2.chips == v.chips && v2.programs == v.programs && v2.reads == v.reads
}

/// The same owner but for its calls, which ran nothing.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what a program did is a word of its file's bytes and its arrays
pub open spec fn went_on(
    v: OwnerView,
    v2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    quiet(v.calls, v2.calls, file_did) && v2 == (OwnerView { calls: v2.calls, ..v })
}

/// The same owner but for its values and its calls, which ran nothing. **A launch that was refused
/// may have cut an array out of a copy of the host's, which stays with the memory**, or have put
/// several copies together, and that gives up values. Which values there are then is the memory's
/// to say (`RangeContents::wf`).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn went_on_but_values(
    v: OwnerView,
    v2: OwnerView,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    quiet(v.calls, v2.calls, file_did) && v2 == (OwnerView {
        calls: v2.calls,
        values: v2.values,
        ..v
    })
}

} // verus!
