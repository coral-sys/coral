//! **What a record says of states that came back from the host**: none, or one of its own.
use super::*;

verus! {

/// **If a record left just the state that it says, `state_restored_by` holds.** The plan says by
/// the numbers `k` what the record leaves in every buffer from which a state is read.
pub proof fn lemma_one_restored(
    d: DeploymentData,
    st: InvocationHeader,
    units: nat,
    k: CopyAt,
    b: (int, nat),
)
    requires
        restore_params_are(d, st.plan, k) && says_state(st, units, k, b),
        forall|x: (int, int), c: nat| #[trigger]
            entry_state(d, x) && #[trigger] lies_in(d.plans@[x.0].entry@[x.1], c) ==> by_number(
                d,
                st.plan,
                c,
            ),
    ensures
        state_restored_by(d, st, units, one_left(b.0, b.1)),
{
    let (rec, u) = (one_left(b.0, b.1), state_units(units));
    lemma_one_left(b.0, b.1);
    reveal(says_state);
    assert(restores_whole_unit(st, u, k, rec)) by {
        reveal(restores_whole_unit);
        let it = (unit_of(b.0), StepId(b.1));
        assert(cell_came(st, u, k, 0, it));
        assert forall|p: CellStep| p.0.store == u.store implies (#[trigger] rec.leaves(p)
            <==> exists|i: int| #[trigger] cell_came(st, u, k, i, p)) by {
            if rec.leaves(p) {
                assert(cell_came(st, u, k, 0, p));
            }
        }
    }
    assert forall|x: (int, int), c: PagedCacheLayout, m: CopyAt| #[trigger]
        entry_state(d, x) && lies_in(d.plans@[x.0].entry@[x.1], c.layout.pool.0)
            && #[trigger] says_unit(
            d,
            st.plan,
            d.plans@[x.0].entry@[x.1],
            c,
            m,
        ) implies restores_whole_unit(st, u, m, rec) by {
        lemma_restore_unit_params(d, st.plan, d.plans@[x.0].entry@[x.1], c, m, k);
    }
    reveal(state_restored_by);
}

/// Planted: **the state in the neighbour's unit**: a record that left the state in another unit
/// than its number says is refused, where its plan says a unit at all.
pub proof fn lemma_neighbour_refused(
    d: DeploymentData,
    st: InvocationHeader,
    units: nat,
    k: CopyAt,
    b: (int, nat),
    x: (int, int),
    c: PagedCacheLayout,
)
    requires
        entry_state(d, x) && lies_in(d.plans@[x.0].entry@[x.1], c.layout.pool.0) && says_unit(
            d,
            st.plan,
            d.plans@[x.0].entry@[x.1],
            c,
            k,
        ),
        b.0 != number_at(st, k.device_unit),
    ensures
        !state_restored_by(d, st, units, one_left(b.0, b.1)),
{
    reveal(state_restored_by);
    lemma_one_left(b.0, b.1);
    let p = (unit_of(b.0), StepId(b.1));
    lemma_other_unit_refused(st, state_units(units), k, one_left(b.0, b.1), p);
}

/// A plan that says which unit of a buffer it leaves a state in says so by a number.
proof fn lemma_unit_numbered(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
)
    requires
        says_unit(d, p, a, c, k),
    ensures
        by_number(d, p, c.layout.pool.0),
{
    reveal(says_unit);
    let y = choose|y: int| #[trigger] about(d, p, y, a, c);
    let e = d.plans@[p].exit@[y];
    assert(device_state_form(e.den(), a.den(), c, k));
    assert(number_in(e, c.layout.pool.0)) by {
        reveal(device_state_form);
        reveal(AssertData::den);
        reveal(ViewData::den);
        let (v, w) = (e->Stores_view, e.den()->Stores_view);
        assert(w.cells.len() == v.cells@.len() && w.cells[0] == v.cells@[0].den());
        let g = e->Stores_target.group.den();
        assert(e.den()->Stores_target.group == g);
        assert(g.linear == sum_of(0, seq![(1int, param(k.row))]) && g.linear.terms[0] == (
            1int,
            param(k.row),
        ));
        reveal(is_param);
    }
    reveal(by_number);
}

/// **If the plan says of no state's buffer by a number what it leaves there, `state_restored_by`
/// holds of a record that left nothing.**
pub proof fn lemma_none_restored(
    d: DeploymentData,
    st: InvocationHeader,
    units: nat,
    rec: InvocationCellAccess,
)
    requires
        leaves_no_state(rec),
        forall|x: (int, int), b: nat| #[trigger]
            entry_state(d, x) && #[trigger] lies_in(d.plans@[x.0].entry@[x.1], b) ==> !by_number(
                d,
                st.plan,
                b,
            ),
    ensures
        state_restored_by(d, st, units, rec),
{
    assert forall|x: (int, int), c: PagedCacheLayout, b: CopyAt| #[trigger]
        entry_state(d, x) && lies_in(d.plans@[x.0].entry@[x.1], c.layout.pool.0)
            && #[trigger] says_unit(
            d,
            st.plan,
            d.plans@[x.0].entry@[x.1],
            c,
            b,
        ) implies restores_whole_unit(st, state_units(units), b, rec) by {
        lemma_unit_numbered(d, st.plan, d.plans@[x.0].entry@[x.1], c, b);
        assert(!by_number(d, st.plan, c.layout.pool.0));
    }
    reveal(state_restored_by);
}

} // verus!
