//! **What verified startup asks about the units of the library's own stores if copies go to the
//! copy stream** (`states_named_by_record`): each plan that does not copy names their units only by
//! the words of its own record (`names::concurrent_state_copies`), in every buffer from which an
//! entry fact of some plan reads such a value.
//!
//! A plan without tables of such a store passes if it names nothing in these buffers. The list of
//! buffers exists only during the check and appears in no statement, so there is no proof that two
//! lists agree.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#[cfg(verus_keep_ghost)]
use super::kept_apart::buffer_in;
use super::PlanOpened;
#[cfg(verus_keep_ghost)]
use crate::session::names::concurrent_state_copies::{
    buffer_allows_concurrent_copies, allows_concurrent_state_copies,
};
use crate::session::names::concurrent_state_copies::{check_states, StateBuffer};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::served_list::PlacedList;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_served::word_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_states::about_state;
use coral_plan_dataflow::kept_states::about_state_x;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use vstd::prelude::*;

verus! {

/// The buffer from which entry fact `a` reads a value of one of the library's own stores.
// verus-lint: allow(no-new-open-spec): the store, the buffer and the length of a unit, as the kept buffers' check reads them off
pub open spec fn state_buffer<S: PlacedList>(a: AssertData) -> StateBuffer {
    StateBuffer {
        store: S::store_about(a) as usize,
        buf: BufferIx(buffer_in(a)),
        bytes: word_unit(a) as i64,
    }
}

/// Entry fact `x.1` of plan `x.0` reads such a value by a word of the record.
// verus-lint: allow(no-new-open-spec): the bounds of two indices and an opaque fact
pub open spec fn state_read(d: DeploymentData, x: (int, int)) -> bool {
    0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && about_state(
        d.plans@[x.0].entry@[x.1],
        false,
    )
}

/// **Each plan that does not copy names units of the library's own stores only by the words of its
/// own record**, in each buffer from which some plan reads them; and the store of each such fact
/// has a number.
#[verifier::opaque]
pub open spec fn states_named_by_record<S: PlacedList, U>(
    d: DeploymentData,
    plans: Seq<PlanOpened<U>>,
) -> bool {
    &&& forall|x: (int, int)| #[trigger]
        state_read(d, x) ==> 0 <= S::store_about(d.plans@[x.0].entry@[x.1]) <= usize::MAX
    &&& forall|p: int, x: (int, int)|
        #![trigger plans[p], state_read(d, x)]
        0 <= p < plans.len() && !(plans[p].spec_plan_invocation_kind() is Copies) && state_read(
            d,
            x,
        ) ==> buffer_allows_concurrent_copies(
            d,
            p,
            plans[p].spec_table_places(),
            state_buffer::<S>(d.plans@[x.0].entry@[x.1]),
        )
}

/// `states_named_by_record` depends only on the plans' kinds and tables, so it still holds after
/// the host units move into the session's list.
pub(super) proof fn lemma_states_named_by_record_moved<S: PlacedList, U>(
    d: DeploymentData,
    a: Seq<PlanOpened<U>>,
    b: Seq<PlanOpened<U>>,
)
    requires
        states_named_by_record::<S, U>(d, a) && a.len() == b.len(),
        forall|p: int|
            0 <= p < a.len() ==> (#[trigger] b[p]).spec_plan_invocation_kind()
                == a[p].spec_plan_invocation_kind() && b[p].spec_table_places()
                == a[p].spec_table_places(),
    ensures
        states_named_by_record::<S, U>(d, b),
{
    reveal(states_named_by_record);
    assert forall|p: int, x: (int, int)|
        #![trigger b[p], state_read(d, x)]
        0 <= p < b.len() && !(b[p].spec_plan_invocation_kind() is Copies) && state_read(
            d,
            x,
        ) implies buffer_allows_concurrent_copies(
        d,
        p,
        b[p].spec_table_places(),
        state_buffer::<S>(d.plans@[x.0].entry@[x.1]),
    ) by {
        assert(a[p].spec_plan_invocation_kind() == b[p].spec_plan_invocation_kind());
    }
}

// ---------------------------------------------------------------- The check
/// The list has the buffer of fact `x`.
pub closed spec fn on_list<S: PlacedList>(
    d: DeploymentData,
    l: Seq<StateBuffer>,
    x: (int, int),
) -> bool {
    let a = d.plans@[x.0].entry@[x.1];
    0 <= S::store_about(a) <= usize::MAX && exists|i: int|
        0 <= i < l.len() && #[trigger] l[i] == state_buffer::<S>(a)
}

/// Adds the buffer from which `a` reads such a value to the list, unless it is already there.
/// `false`: the fact is about no store of the library's list.
fn add<S: PlacedList>(a: &AssertData, l: &mut Vec<StateBuffer>, steps: &mut u64) -> (r: bool)
    ensures
        old(l)@.is_prefix_of(final(l)@),
        r && about_state(*a, false) ==> 0 <= S::store_about(*a) <= usize::MAX && exists|i: int|
            0 <= i < final(l)@.len() && #[trigger] final(l)@[i] == state_buffer::<S>(*a),
{
    if !about_state_x(a, false) {
        return true;
    }
    let AssertData::Stores { view: v, .. } = a else {
        return false;
    };
    if v.cells.len() == 0 || v.cells[0].offset.words.len() == 0 {
        return false;
    }
    let Some(g) = S::find_store_about(a, steps) else {
        return false;
    };
    let b = StateBuffer { store: g, buf: v.cells[0].buffer, bytes: v.cells[0].offset.words[0].0 };
    assert(b == state_buffer::<S>(*a));
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && l@ == old(l)@ && b == state_buffer::<S>(*a) && 0 <= S::store_about(*a)
                <= usize::MAX,
        decreases l@.len() - i,
    {
        let c = &l[i];
        if c.store == b.store && c.buf.0 == b.buf.0 && c.bytes == b.bytes {
            assert(l@[i as int] == b);
            return true;
        }
        i += 1;
    }
    l.push(b);
    assert(l@.last() == b);
    true
}

/// A longer list has all that the shorter one had.
proof fn lemma_on_longer<S: PlacedList>(
    d: DeploymentData,
    was: Seq<StateBuffer>,
    l: Seq<StateBuffer>,
)
    requires
        was.is_prefix_of(l),
    ensures
        forall|z: (int, int)| #[trigger] on_list::<S>(d, was, z) ==> on_list::<S>(d, l, z),
{
    assert forall|z: (int, int)| #[trigger] on_list::<S>(d, was, z) implies on_list::<S>(
        d,
        l,
        z,
    ) by {
        let i = choose|i: int|
            0 <= i < was.len() && #[trigger] was[i] == state_buffer::<S>(d.plans@[z.0].entry@[z.1]);
        assert(l[i] == was[i]);
    }
}

/// If each plan that does not copy passed at every listed buffer, `states_named_by_record` holds.
proof fn lemma_listed_states_named<S: PlacedList, U>(
    d: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    l: Seq<StateBuffer>,
)
    requires
        forall|x: (int, int)| #[trigger] state_read(d, x) ==> on_list::<S>(d, l, x),
        forall|q: int|
            0 <= q < plans.len() && !((#[trigger] plans[q]).spec_plan_invocation_kind() is Copies)
                ==> allows_concurrent_state_copies(d, q, plans[q].spec_table_places(), l),
    ensures
        states_named_by_record::<S, U>(d, plans),
{
    reveal(states_named_by_record);
    reveal(allows_concurrent_state_copies);
    assert forall|q: int, x: (int, int)|
        #![trigger plans[q], state_read(d, x)]
        0 <= q < plans.len() && !(plans[q].spec_plan_invocation_kind() is Copies) && state_read(
            d,
            x,
        ) implies buffer_allows_concurrent_copies(
        d,
        q,
        plans[q].spec_table_places(),
        state_buffer::<S>(d.plans@[x.0].entry@[x.1]),
    ) by {
        assert(on_list::<S>(d, l, x));
        let i = choose|i: int|
            0 <= i < l.len() && #[trigger] l[i] == state_buffer::<S>(d.plans@[x.0].entry@[x.1]);
        assert(allows_concurrent_state_copies(d, q, plans[q].spec_table_places(), l));
    }
    assert forall|x: (int, int)| #[trigger] state_read(d, x) implies 0 <= S::store_about(
        d.plans@[x.0].entry@[x.1],
    ) <= usize::MAX by {
        assert(on_list::<S>(d, l, x));
    }
}

/// Every such buffer, from the entry facts of all plans. `None`: a fact is about no store of the
/// library's list.
pub fn state_buffers<S: PlacedList>(d: &DeploymentData, steps: &mut u64) -> (r: Option<
    Vec<StateBuffer>,
>)
    ensures
        r matches Some(l) ==> forall|x: (int, int)| #[trigger]
            state_read(*d, x) ==> on_list::<S>(*d, l@, x),
{
    let mut l: Vec<StateBuffer> = Vec::new();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: (int, int)| #[trigger]
                state_read(*d, x) && x.0 < q ==> on_list::<S>(*d, l@, x),
        decreases d.plans@.len() - q,
    {
        let n = d.plans[q].entry.len();
        let mut x: usize = 0;
        while x < n
            invariant
                q < d.plans@.len() && x <= n == d.plans@[q as int].entry@.len(),
                forall|z: (int, int)| #[trigger]
                    state_read(*d, z) && (z.0 < q || z.0 == q && z.1 < x) ==> on_list::<S>(
                        *d,
                        l@,
                        z,
                    ),
            decreases n - x,
        {
            let ghost was = l@;
            if !add::<S>(&d.plans[q].entry[x], &mut l, steps) {
                return None;
            }
            proof {
                lemma_on_longer::<S>(*d, was, l@);
            }
            x += 1;
        }
        q += 1;
    }
    Some(l)
}

/// **Decides `states_named_by_record`.** A `false` refuses nothing: the copies then stay on the
/// steps' queue.
pub(super) fn check_states_all<S: PlacedList, U>(
    d: &DeploymentData,
    plans: &[PlanOpened<U>],
    steps: &mut u64,
) -> (r: bool)
    requires
        readout_facts(*d) && plans@.len() == d.plans@.len(),
    ensures
        r ==> states_named_by_record::<S, U>(*d, plans@),
{
    let Some(l) = state_buffers::<S>(d, steps) else {
        return false;
    };
    proof {
        reveal(readout_facts);
    }
    let mut p: usize = 0;
    while p < plans.len()
        invariant
            input_bounds_ok(*d) && plans@.len() == d.plans@.len() && p <= plans@.len(),
            forall|q: int|
                0 <= q < p && !((#[trigger] plans@[q]).spec_plan_invocation_kind() is Copies)
                    ==> allows_concurrent_state_copies(*d, q, plans@[q].spec_table_places(), l@),
        decreases plans@.len() - p,
    {
        let po = &plans[p];
        if !matches!(po.plan_invocation_kind(), InvocationKind::Copies) && !check_states(
            d,
            p,
            po.table_places(),
            l.as_slice(),
        ) {
            return false;
        }
        p += 1;
    }
    proof {
        lemma_listed_states_named::<S, U>(*d, plans@, l@);
    }
    true
}

} // verus!
