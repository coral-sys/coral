//! **An event does not write over the words that say which numbers an output has**
//! (`check_outlasts`).
//!
//! A store that is a program of its own writes the pool through a view whose guards read a table:
//! the row's place in the pool. The event's write is read in the memory before it, the output in
//! the memory behind it. The two are one view only if the table is there still. A program changes
//! nothing but its results, so it is enough that the table lies in arguments that are set apart
//! from every result.
use crate::apart::*;
use crate::bytes::{find_given, find_taken};
use crate::misfit::ProgramMisfit;
use crate::places::*;
use crate::reads::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
use coral_plan_schema::program::ProgramWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

/// **No index word of view `v` is a byte that event `e` of plan `q` may write**, for the arguments
/// that the plan allows and a memory in which the event's facts hold.
#[verifier::opaque]
pub open spec fn outlasts(d: DeploymentData, q: int, e: EventData, v: ViewData) -> bool {
    forall|args: Args, m: Mem, x: Addr|
        #![trigger ints_hold(asserts_den(e.int_pre@), m, args), view_index_words(args, v.den()).contains(x)]
        args_ok(d.den(), q as nat, args) && ints_hold(asserts_den(e.int_pre@), m, args)
            && view_index_words(args, v.den()).contains(x) ==> !views_write_bytes(
            m,
            args,
            views_den(e.writes@),
        ).contains(x)
}

/// Each of `quiet` is set apart from each of `given`.
spec fn all_quiet(f: FrameData, quiet: Seq<ArrayPlace>, given: Seq<ArrayPlace>) -> bool {
    forall|i: int, r: int|
        #![trigger quiet[i], given[r]]
        0 <= i < quiet.len() && 0 <= r < given.len() ==> set_apart(f, given[r], quiet[i])
}

/// The arguments that are set apart from every result.
fn find_quiet(f: &FrameData, taken: Vec<ArrayPlace>, given: &Vec<ArrayPlace>) -> (quiet: Vec<
    ArrayPlace,
>)
    requires
        forall|x: int| 0 <= x < given@.len() ==> inside(*f, #[trigger] given@[x]),
        forall|x: int| 0 <= x < taken@.len() ==> inside(*f, #[trigger] taken@[x]),
    ensures
        all_quiet(*f, quiet@, given@),
{
    let mut quiet: Vec<ArrayPlace> = Vec::new();
    let mut i: usize = 0;
    while i < taken.len()
        invariant
            i <= taken@.len(),
            forall|x: int| 0 <= x < given@.len() ==> inside(*f, #[trigger] given@[x]),
            forall|x: int| 0 <= x < taken@.len() ==> inside(*f, #[trigger] taken@[x]),
            all_quiet(*f, quiet@, given@),
        decreases taken@.len() - i,
    {
        let p = &taken[i];
        let mut apart = true;
        let mut r: usize = 0;
        while r < given.len()
            invariant
                r <= given@.len() && inside(*f, *p),
                forall|x: int| 0 <= x < given@.len() ==> inside(*f, #[trigger] given@[x]),
                apart ==> forall|x: int| 0 <= x < r ==> set_apart(*f, #[trigger] given@[x], *p),
            decreases given@.len() - r,
        {
            if !check_apart(f, &given[r], p) {
                apart = false;
            }
            r += 1;
        }
        if apart {
            let copy = ArrayPlace { buffer: p.buffer, from: p.from, len: p.len };
            assert(copy == *p);
            quiet.push(copy);
        }
        i += 1;
    }
    quiet
}

/// Whether `outlasts`, of the program `w` that the event launches.
///
/// # Errors
/// A word that the event may write over.
pub(crate) fn check_outlasts(
    d: &DeploymentData,
    q: usize,
    e: &EventData,
    w: &ProgramWire,
    v: &ViewData,
) -> (r: Result<(), ProgramMisfit>)
    ensures
        r is Ok ==> outlasts(*d, q as int, *e, *v),
{
    if q >= d.plans.len() || e.launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let (f, l) = (&d.plans[q].frame, &e.launches[0]);
    let mut steps: u64 = 0;
    let Some(taken) = find_taken(f, l, w, &mut steps) else {
        return Err(ProgramMisfit::NoPlace);
    };
    let Some(given) = find_given(f, l, w, &mut steps) else {
        return Err(ProgramMisfit::NoPlace);
    };
    if !check_writes_held(f, &given, &e.writes, &e.int_pre, &mut steps) {
        return Err(ProgramMisfit::WriteNotGiven);
    }
    let quiet = find_quiet(f, taken, &given);
    if !check_index_held(f, &quiet, v, &mut steps) {
        return Err(ProgramMisfit::CopyWordWritten);
    }
    proof {
        lemma_outlasts(*d, q as int, *e, *v, quiet@, given@);
    }
    Ok(())
}

/// A byte of an argument that is set apart from the results is none that the event may write.
proof fn lemma_outlasts(
    d: DeploymentData,
    q: int,
    e: EventData,
    v: ViewData,
    quiet: Seq<ArrayPlace>,
    given: Seq<ArrayPlace>,
)
    requires
        0 <= q < d.plans@.len(),
        writes_held(d.plans@[q].frame, given, e.writes@, e.int_pre@),
        index_held(d.plans@[q].frame, quiet, v),
        all_quiet(d.plans@[q].frame, quiet, given),
    ensures
        outlasts(d, q, e, v),
{
    let f = d.plans@[q].frame;
    assert(d.den().plans[q].frame == f.den()) by {
        reveal(PlanData::den);
    }
    reveal(outlasts);
    assert forall|args: Args, m: Mem, x: Addr|
        #![trigger ints_hold(asserts_den(e.int_pre@), m, args), view_index_words(args, v.den()).contains(x)]
        args_ok(d.den(), q as nat, args) && ints_hold(asserts_den(e.int_pre@), m, args)
            && view_index_words(args, v.den()).contains(x) implies !views_write_bytes(
        m,
        args,
        views_den(e.writes@),
    ).contains(x) by {
        lemma_frame_params(d.den(), q as nat, args, f);
        assert(ready(args, f)) by {
            reveal(ready);
        }
        assert(held(args, quiet, x)) by {
            reveal(index_held);
        }
        if views_write_bytes(m, args, views_den(e.writes@)).contains(x) {
            assert(held(args, given, x)) by {
                reveal(writes_held);
            }
            reveal(held);
            let i = choose|i: int|
                0 <= i < quiet.len() && #[trigger] bytes_at(args, quiet[i]).contains(x);
            let r = choose|r: int|
                0 <= r < given.len() && #[trigger] bytes_at(args, given[r]).contains(x);
            assert(set_apart(f, given[r], quiet[i]));
            lemma_set_apart(d.den(), q as nat, f, args, given[r], quiet[i]);
        }
    }
}

} // verus!
