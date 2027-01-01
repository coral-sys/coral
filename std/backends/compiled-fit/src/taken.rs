//! **A program is handed only what its contract names** (`check_taken_named`), **and takes for good
//! only what the contract writes** (`check_taken_written`). An array that is taken for good is the
//! program's to change. If the contract only reads it, its bytes would stay by the word of the text
//! alone; a chip lends out any other array and lets nobody write to it.
#[cfg(verus_keep_ghost)]
use crate::chips::reads_from;
use crate::groups::buffers_read;
use crate::misfit::ProgramMisfit;
use coral_plan_ir::data::{ArgData, EventData, FrameData, LaunchData, ViewData};
use coral_plan_schema::program::ProgramWire;
use vstd::prelude::*;

verus! {

/// One of the views has a write into buffer `b`.
#[verifier::opaque]
pub open spec fn writes_into(writes: Seq<ViewData>, b: u64) -> bool {
    exists|k: int, u: int|
        0 <= k < writes.len() && 0 <= u < writes[k].write_units@.len() && (
        #[trigger] writes[k].write_units@[u]).buffer.0 == b
}

/// **Each argument that the program takes for good lies in a buffer that the event writes.**
#[verifier::opaque]
pub open spec fn taken_written(w: ProgramWire, l: LaunchData, e: EventData) -> bool {
    forall|i: int|
        0 <= i < w.takes@.len() && (#[trigger] w.takes@[i]).donated ==> w.takes@[i].slot
            < l.args@.len() && (l.args@[w.takes@[i].slot as int] matches ArgData::Ptr { buffer, .. }
            && writes_into(e.writes@, buffer.0))
}

/// One of the views reads buffer `b`: a number, or a word that says which numbers they are.
#[verifier::opaque]
pub open spec fn one_reads_from(reads: Seq<ViewData>, b: u64) -> bool {
    exists|k: int| 0 <= k < reads.len() && reads_from(#[trigger] reads[k], b)
}

/// **Each argument of the program lies in a buffer that the event reads or writes.** So a program
/// is handed nothing that its contract does not speak of.
#[verifier::opaque]
pub open spec fn taken_named(w: ProgramWire, l: LaunchData, e: EventData) -> bool {
    forall|i: int|
        0 <= i < w.takes@.len() ==> (#[trigger] w.takes@[i]).slot < l.args@.len() && (
        l.args@[w.takes@[i].slot as int] matches ArgData::Ptr { buffer, .. } && (one_reads_from(
            e.reads@,
            buffer.0,
        ) || writes_into(e.writes@, buffer.0)))
}

/// `marks` has a yes for no buffer but one that the event reads or writes.
spec fn marks_named(e: EventData, marks: Seq<bool>) -> bool {
    forall|b: u64|
        b < marks.len() && #[trigger] marks[b as int] ==> one_reads_from(e.reads@, b)
            || writes_into(e.writes@, b)
}

/// The buffers that the event reads or writes, of the first `many`.
fn mark_named(e: &EventData, many: usize) -> (marks: Vec<bool>)
    ensures
        marks@.len() == many,
        marks_named(*e, marks@),
{
    let mut marks: Vec<bool> = Vec::new();
    while marks.len() < many
        invariant
            marks@.len() <= many,
            forall|b: int| 0 <= b < marks@.len() ==> !#[trigger] marks@[b],
        decreases many - marks@.len(),
    {
        marks.push(false);
    }
    let mut k: usize = 0;
    while k < e.reads.len()
        invariant
            k <= e.reads@.len() && marks@.len() == many,
            marks_named(*e, marks@),
        decreases e.reads@.len() - k,
    {
        let bs = buffers_read(&e.reads[k]);
        let mut j: usize = 0;
        while j < bs.len()
            invariant
                j <= bs@.len() && k < e.reads@.len() && marks@.len() == many,
                forall|b: u64| #[trigger] bs@.contains(b) <==> reads_from(e.reads@[k as int], b),
                marks_named(*e, marks@),
            decreases bs@.len() - j,
        {
            let b = bs[j];
            if b < many as u64 {
                proof {
                    assert(bs@.contains(bs@[j as int]));
                    assert(reads_from(e.reads@[k as int], b));
                    reveal(one_reads_from);
                    assert(one_reads_from(e.reads@, b));
                }
                marks.set(b as usize, true);
            }
            j += 1;
        }
        k += 1;
    }
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            k <= e.writes@.len() && marks@.len() == many,
            marks_named(*e, marks@),
        decreases e.writes@.len() - k,
    {
        let units = &e.writes[k].write_units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                u <= units@.len() && k < e.writes@.len() && marks@.len() == many,
                units@ == e.writes@[k as int].write_units@,
                marks_named(*e, marks@),
            decreases units@.len() - u,
        {
            let b = units[u].buffer.0;
            if b < many as u64 {
                proof {
                    reveal(writes_into);
                    assert(e.writes@[k as int].write_units@[u as int].buffer.0 == b);
                    assert(writes_into(e.writes@, b));
                }
                marks.set(b as usize, true);
            }
            u += 1;
        }
        k += 1;
    }
    marks
}

/// `writes_into`, decided.
fn is_written_into(writes: &[ViewData], b: u64) -> (r: bool)
    ensures
        r ==> writes_into(writes@, b),
{
    let mut k: usize = 0;
    while k < writes.len()
        decreases writes@.len() - k,
    {
        let units = &writes[k].write_units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                k < writes@.len() && units@ == writes@[k as int].write_units@,
            decreases units@.len() - u,
        {
            if units[u].buffer.0 == b {
                assert(writes@[k as int].write_units@[u as int].buffer.0 == b);
                proof {
                    reveal(writes_into);
                }
                return true;
            }
            u += 1;
        }
        k += 1;
    }
    false
}

/// `taken_written`, decided.
pub fn check_taken_written(w: &ProgramWire, l: &LaunchData, e: &EventData) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> taken_written(*w, *l, *e),
{
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|n: int|
                0 <= n < i && (#[trigger] w.takes@[n]).donated ==> w.takes@[n].slot < l.args@.len()
                    && (l.args@[w.takes@[n].slot as int] matches ArgData::Ptr { buffer, .. }
                    && writes_into(e.writes@, buffer.0)),
        decreases w.takes@.len() - i,
    {
        let slot = w.takes[i].slot as usize;
        if w.takes[i].donated {
            if slot >= l.args.len() {
                return Err(ProgramMisfit::Slots);
            }
            let b = match &l.args[slot] {
                ArgData::Ptr { buffer: b, .. } => b.0,
                _ => return Err(ProgramMisfit::Slots),
            };
            if !is_written_into(e.writes.as_slice(), b) {
                return Err(ProgramMisfit::TakenUnwritten);
            }
        }
        i += 1;
    }
    proof {
        reveal(taken_written);
    }
    Ok(())
}

/// `taken_named`, decided.
pub fn check_taken_named(f: &FrameData, w: &ProgramWire, l: &LaunchData, e: &EventData) -> (r:
    Result<(), ProgramMisfit>)
    ensures
        r is Ok ==> taken_named(*w, *l, *e),
{
    let many = f.buffers.len();
    let marks = mark_named(e, many);
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len() && marks@.len() == many && marks_named(*e, marks@),
            forall|n: int|
                0 <= n < i ==> (#[trigger] w.takes@[n]).slot < l.args@.len() && (
                l.args@[w.takes@[n].slot as int] matches ArgData::Ptr { buffer, .. } && (
                one_reads_from(e.reads@, buffer.0) || writes_into(e.writes@, buffer.0))),
        decreases w.takes@.len() - i,
    {
        let slot = w.takes[i].slot as usize;
        if slot >= l.args.len() {
            return Err(ProgramMisfit::Slots);
        }
        let b = match &l.args[slot] {
            ArgData::Ptr { buffer: b, .. } => b.0,
            _ => return Err(ProgramMisfit::Slots),
        };
        if b >= many as u64 || !marks[b as usize] {
            return Err(ProgramMisfit::TakenUnread);
        }
        i += 1;
    }
    proof {
        reveal(taken_named);
    }
    Ok(())
}

} // verus!
