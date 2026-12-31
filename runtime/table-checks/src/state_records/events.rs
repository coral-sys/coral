//! **A record's events keep to the units of its states**: what they store, and what they leave
//! alone.
use super::*;

verus! {

// ---------------------------------------------------------------- The units that it leaves alone
/// Unit `v` of the store and a byte in it that event `at` of the record stores: the event stores
/// into the unit by its contract.
proof fn lemma_event_stores_in(
    d: Deployment,
    st: PlanInvocation,
    c: PagedCacheLayout,
    at: (int, int),
    v: int,
    y: Addr,
)
    requires
        invocation_physical(d, st),
        0 <= at.0 < st.units.len() && 0 <= at.1 < st.units[at.0].events.len(),
        0 <= v && cached_position_bytes(st.args, c, v).subset_of(
            buffer_bytes(st.args, d.plans[st.plan as int].frame, c.layout.pool),
        ) && cached_position_bytes(st.args, c, v).contains(y),
        st.units[at.0].events[at.1].stores.contains(y),
    ensures
        at.0 < d.plans[st.plan as int].units.len() && at.1 < contract_of(
            d,
            st.plan,
            at.0,
        ).events.len(),
        stores_in(
            d,
            st.plan,
            contract_of(d, st.plan, at.0).events[at.1],
            c,
            (st.units[at.0].events[at.1].m0, st.args),
            v,
            y,
        ),
{
    let ev = st.units[at.0].events[at.1];
    let k = contract_of(d, st.plan, at.0).events[at.1];
    assert(event_ok(k, st.args, ev) && ints_hold(k.int_pre, ev.m0, st.args) && args_ok(
        d,
        st.plan,
        st.args,
    ) && at.0 < d.plans[st.plan as int].units.len() && at.1 < contract_of(
        d,
        st.plan,
        at.0,
    ).events.len()) by {
        reveal(invocation_physical);
    }
    assert(views_write_bytes(ev.m0, st.args, k.writes).contains(y));
    reveal(stores_in);
}

/// A unit that an event is told to write is one that the record leaves a state in.
proof fn lemma_written_unit_spoiled(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
    at: (int, int),
    v: int,
)
    requires
        one_state_record(st, rec, e) && (e.t.cut is Some ==> e.t.starts is Some),
        0 <= at.0 < st.units.len() && 0 <= at.1 < st.units[at.0].events.len(),
        after_upload(writes_by_tables(e.t).by, at),
        exists|o: (int, int)| #[trigger]
            writes_unit(writes_by_tables(e.t), st.units[at.0].events[at.1].m0, st.args, o, v),
    ensures
        cell_overwritten(rec, own_cell(), unit_of(v)),
{
    let (x, m, k) = (writes_by_tables(e.t), st.units[at.0].events[at.1].m0, e.t.keeps as int);
    let o = choose|o: (int, int)| #[trigger] writes_unit(x, m, st.args, o, v);
    let (b, j) = o;
    assert(x.units[j] == RowUnit { unit: state_after_word(e.t, j), guards: write_guards(e.t, j) });
    assert(words_there(m, st.args, store_copy(e.t).at, e.words) && b < e.words.reads.len()
        && e.words.reads.len() == e.batch.len()) by {
        lemma_copy_words_in_tables(st, rec, e);
        reveal(store_words_in_tables);
        reveal(words_from_upload);
    }
    assert(leaves_step(e.batch, k, b, j)) by {
        assert(starts_there(m, st.args, sent_starts(e.t), e.t.rows, e.batch)) by {
            lemma_copy_words_in_tables(st, rec, e);
            reveal(starts_from_upload);
        }
        lemma_ends_known(st, rec, e, m, b);
        lemma_left_guards(e.t, m, st.args, e.words, e.batch, b, j);
    }
    lemma_to_word(e.t, m, st.args, e.words, b, j);
    let p = (unit_of(v), left_step(e.batch, k, b, j));
    assert(rec.leaves(p)) by {
        reveal(says_batch);
        assert(request_leaves(e.words, e.batch, k, o, p));
    }
    reveal(cell_overwritten);
}

/// **Event `at` of the record stores into a unit, so the record leaves a state there.** `to`: the
/// unit and the byte of it.
proof fn lemma_stored_unit(
    d: Deployment,
    st: PlanInvocation,
    rec: InvocationCellAccess,
    f: UnitFacts,
    e: Option<InvocationStateParts>,
    at: (int, int),
    to: (int, Addr),
)
    requires
        invocation_physical(d, st) && parts_right(st, rec, f, e),
        plan_by_unit(d, st.plan as int, f.entry.c, f.writes[st.plan as int]),
        0 <= at.0 < st.units.len() && 0 <= at.1 < st.units[at.0].events.len(),
        0 <= to.0 && cached_position_bytes(st.args, f.entry.c, to.0).subset_of(
            buffer_bytes(st.args, d.plans[st.plan as int].frame, f.entry.c.layout.pool),
        ) && cached_position_bytes(st.args, f.entry.c, to.0).contains(to.1),
        st.units[at.0].events[at.1].stores.contains(to.1),
    ensures
        cell_overwritten(rec, own_cell(), unit_of(to.0)),
{
    let (c, p, m, v, y) = (f.entry.c, st.plan as int, st.units[at.0].events[at.1].m0, to.0, to.1);
    lemma_event_stores_in(d, st, c, at, v, y);
    assert(p as nat == st.plan);
    let k = contract_of(d, p as nat, at.0).events[at.1];
    lemma_event_of(d, p, c, f.writes[p], at.0, at.1);
    assert(!event_misses(d, p as nat, k, c)) by {
        reveal(event_misses);
        assert(stores_in(d, p as nat, k, c, (m, st.args), v, y));
    }
    let x = e->Some_0;
    assert(exists|o: (int, int)| #[trigger] writes_unit(writes_by_tables(x.t), m, st.args, o, v))
        by {
        reveal(event_by_unit);
        assert(stores_in(d, p as nat, k, c, (m, st.args), v, y));
    }
    assert(at == (at.0, at.1));
    lemma_written_unit_spoiled(st, rec, x, at, v);
}

/// **A record stores into no unit in which it leaves nothing.** `on`: the store's number of units,
/// and the arguments of some record. `e`: the record's parts, if its plan has the store.
pub(super) proof fn lemma_state_others(
    d: DeploymentData,
    r: Run,
    j: int,
    h: CellHistory,
    f: UnitFacts,
    on: (nat, Args),
    e: Option<InvocationStateParts>,
)
    requires
        0 <= j < r.invocations.len() && invocation_physical(d.den(), r.invocations[j])
            && r.invocations[j].plan < d.plans@.len(),
        plan_by_unit(
            d.den(),
            r.invocations[j].plan as int,
            f.entry.c,
            f.writes[r.invocations[j].plan as int],
        ) && f.entry.c.rows_per_page == 1,
        units_fit(d, f.entry.c, on.0) && store_placed(state_store(f, on.0), r.invocations[j], on.1),
        parts_right(r.invocations[j], h.records[j], f, e),
    ensures
        record_spares_other_cells(
            r,
            j,
            h.records[j],
            own_cell(),
            places_of(state_store(f, on.0), on.1),
        ),
{
    let (units, args) = on;
    let (dn, st, rec, w, c) = (
        d.den(),
        r.invocations[j],
        h.records[j],
        state_store(f, units),
        f.entry.c,
    );
    let places = places_of(w, args);
    assert forall|cell: StoreCell| #[trigger]
        (places.has)(cell) && !cell_overwritten(rec, own_cell(), cell) implies protected(
        r,
        j - 1,
        j + 1,
        (places.bytes)(cell),
    ) by {
        let v = cell.unit;
        assert(cell == unit_of(v));
        lemma_state_number(w, v);
        let fp = (places.bytes)(cell);
        assert(fp == cached_position_bytes(st.args, c, v)) by {
            reveal(store_placed);
        }
        lemma_unit_inside(d, st, c, units, v);
        assert forall|n: int, u: int, i: int|
            #![trigger r.invocations[n].units[u].events[i]]
            j - 1 < n < j + 1 && 0 <= u < r.invocations[n].units.len() && 0 <= i
                < r.invocations[n].units[u].events.len() implies r.invocations[n].units[u].events[i].stores.disjoint(
        fp) by {
            let ev = st.units[u].events[i];
            assert forall|y: Addr| !(#[trigger] ev.stores.contains(y) && fp.contains(y)) by {
                if ev.stores.contains(y) && fp.contains(y) {
                    lemma_stored_unit(dn, st, rec, f, e, (u, i), (v, y));
                }
            }
        }
    }
    reveal(record_spares_other_cells);
}

/// Unit `v` of the store lies whole in the record's buffer.
pub(super) proof fn lemma_unit_inside(
    d: DeploymentData,
    st: PlanInvocation,
    c: PagedCacheLayout,
    units: nat,
    v: int,
)
    requires
        invocation_physical(d.den(), st) && st.plan < d.plans@.len(),
        units_fit(d, c, units) && 0 <= v < units,
    ensures
        cached_position_bytes(st.args, c, v).subset_of(
            buffer_bytes(st.args, d.den().plans[st.plan as int].frame, c.layout.pool),
        ),
{
    let p = st.plan as int;
    assert(p as nat == st.plan);
    assert(args_ok(d.den(), p as nat, st.args)) by {
        reveal(invocation_physical);
    }
    reveal(units_fit);
}

// ---------------------------------------------------------------- The source
/// What the plans keep, said of one plan. If the plan has the store, `x.0` are its words with copy
/// number `x.1`.
pub(super) proof fn lemma_plan_parts(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: UnitFacts,
    by: (PlanTables, PlanCopies),
    p: int,
) -> (x: (StateWords, int))
    requires
        state_kept(d, q, a, f, by.0, by.1),
        0 <= p < d.plans@.len(),
    ensures
        f.entry.c.rows_per_page == 1 && f.entry.a == a.den()
            && f.entry.a->Stores_view.cells[0].buffer == f.entry.c.layout.pool,
        (f.restores)(p) is None ==> plan_by_unit(d.den(), p, f.entry.c, f.writes[p]) && !by_number(
            d,
            p,
            f.entry.c.layout.pool.0,
        ),
        (f.restores)(p) matches Some(b) ==> says_unit(d, p, a, f.entry.c, b) && stores_listed(
            d.den(),
            p as nat,
            f.entry.c,
            device_unit_cells(f.entry.c, b.device_unit),
        ),
        (by.0)(p) is Some ==> (f.restores)(p) is None,
        (by.0)(p) matches Some(t) ==> 0 <= x.1 < (by.1)(p).len() && x.0 == by_copy(
            t,
            (by.1)(p)[x.1],
        ) && f.writes[p] == Some(writes_by_tables(x.0)) && exits_by_tables((f.exits)(p), Some(x.0))
            && forall|j: int|
            0 <= j < (f.exits)(p).len() ==> (#[trigger] (f.exits)(p)[j]).c == f.entry.c,
        (by.0)(p) is None ==> f.writes[p] is None,
{
    let (ts, cs) = by;
    reveal(state_kept);
    reveal(unit_kept);
    reveal(unit_cell);
    assert(plan_by_tables(f, p, ts, cs) && unit_part(d, q, a, f, p));
    reveal(unit_part);
    reveal(unit_restored);
    reveal(plan_by_tables);
    reveal(plan_keeps_unit);
    reveal(unit_exits_are);
    reveal(exit_among);
    match ts(p) {
        Some(t) => {
            let c = choose|c: int|
                0 <= c < cs(p).len() && plan_by_copy(f, p, by_copy(t, #[trigger] cs(p)[c]));
            reveal(plan_by_copy);
            reveal(exits_by_tables);
            (by_copy(t, cs(p)[c]), c)
        },
        None => arbitrary(),
    }
}

/// The facts about a state that an entry fact reads through a word of its batched request, in the
/// plans' own words.
proof fn lemma_state_facts(d: DeploymentData, x: (int, int)) -> (f: UnitFacts)
    requires
        states_kept(d) && entry_state(d, x),
    ensures
        state_kept(d, x.0, d.plans@[x.0].entry@[x.1], f, plan_words(d), plan_copies(d)),
        f.entry.c.rows_per_page == 1 && d.plans@[x.0].entry@[x.1] is Stores
            && d.plans@[x.0].entry@[x.1]->Stores_view.cells@.len() > 0,
        d.plans@[x.0].entry@[x.1]->Stores_view.cells@[0].buffer.0 == f.entry.c.layout.pool.0
            && word_unit(d.plans@[x.0].entry@[x.1]) == f.entry.c.layout.page_bytes,
{
    let a = d.plans@[x.0].entry@[x.1];
    reveal(states_kept);
    let f = choose|f: UnitFacts| #[trigger] state_kept(d, x.0, a, f, plan_words(d), plan_copies(d));
    assert(unit_cell(f.entry) && f.entry.a == a.den()) by {
        lemma_plan_parts(d, x.0, a, f, (plan_words(d), plan_copies(d)), x.0);
        reveal(state_kept);
        reveal(unit_kept);
    }
    reveal(about_state);
    reveal(unit_cell);
    reveal(AssertData::den);
    reveal(ViewData::den);
    let c = a->Stores_view.cells@[0];
    assert(a.den()->Stores_view.cells[0] == c.den());
    assert(c.den().offset.words[0] == (c.offset.words@[0].0 as int, c.offset.words@[0].1.den()));
    f
}

/// **A state that a record brought back is in the unit that its number says**
/// (`StorePlaced::lemma_back_left`).
pub proof fn lemma_state_back_left(
    d: DeploymentData,
    st: InvocationHeader,
    units: nat,
    rec: InvocationCellAccess,
    x: (int, int),
    y: int,
)
    requires
        states_kept(d) && state_restored_by(d, st, units, rec),
        plan_restores_value(d, st.plan, x, y) && (about_state(d.plans@[x.0].entry@[x.1], false)
            || state_by_params(d.plans@[x.0].entry@[x.1])),
    ensures
        left_by_number(st, d.plans@[st.plan].exit@[y], units, rec),
        unit_term(d.plans@[st.plan].exit@[y]).0 == word_unit(d.plans@[x.0].entry@[x.1]),
{
    let (p, a, e) = (st.plan, d.plans@[x.0].entry@[x.1], d.plans@[st.plan].exit@[y]);
    assert(about_state(a, false)) by {
        reveal(state_by_params);
    }
    let f = lemma_state_facts(d, x);
    let c = f.entry.c;
    lemma_plan_parts(d, x.0, a, f, (plan_words(d), plan_copies(d)), p);
    assert(by_number(d, p, c.layout.pool.0)) by {
        reveal(by_number);
        assert(number_in(e, c.layout.pool.0));
    }
    let b = (f.restores)(p)->Some_0;
    let (v, w) = (e->Stores_view, a->Stores_view);
    assert(about(d, p, y, a, c)) by {
        reveal(AssertData::den);
        reveal(ViewData::den);
        reveal(TargetData::den);
        assert(e.den()->Stores_view.cells[0] == v.cells@[0].den());
    }
    assert(device_state_form(e.den(), a.den(), c, b)) by {
        reveal(says_unit);
    }
    let l = v.cells@[0].offset.linear;
    assert(l.den().terms.last() == (c.layout.page_bytes, param(b.device_unit)) && l.terms@.len()
        > 0) by {
        reveal(device_state_form);
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert(e.den()->Stores_view.cells[0] == v.cells@[0].den());
    }
    assert(l.den().terms[l.terms@.len() - 1] == (
        l.terms@.last().0 as int,
        l.terms@.last().1.den(),
    ));
    let u = state_units(units);
    assert(restores_whole_unit(st, u, b, rec)) by {
        reveal(state_restored_by);
        assert(entry_state(d, x) && lies_in(a, c.layout.pool.0) && says_unit(
            d,
            st.plan,
            d.plans@[x.0].entry@[x.1],
            c,
            b,
        ));
    }
    reveal(restores_whole_unit);
    reveal(unit_named);
    let q: CellStep = (unit_cell_at(st, u, b, 0), st.names[unit_key(st, b, 0)]);
    assert(cell_came(st, u, b, 0, q));
    assert(rec.leaves(q));
    reveal(left_by_number);
}

/// **All bytes of a state's unit lie in its buffer** (`StorePlaced::lemma_unit_inside`).
pub proof fn lemma_state_inside(
    d: DeploymentData,
    units: nat,
    x: (int, int),
    at: (int, Args),
    v: int,
)
    requires
        states_kept(d) && recurrent_state_places_for(d, units),
        0 <= x.0 < d.plans@.len() && 0 <= x.1 < d.plans@[x.0].entry@.len() && !by_param(
            d.plans@[x.0].entry@[x.1],
        ),
        about_state(d.plans@[x.0].entry@[x.1], false) || state_by_params(d.plans@[x.0].entry@[x.1]),
        0 <= at.0 < d.plans@.len() && args_ok(d.den(), at.0 as nat, at.1) && 0 <= v < units,
    ensures
        ({
            let a = d.plans@[x.0].entry@[x.1];
            let b = BufferId(a->Stores_view.cells@[0].buffer.0 as nat);
            a is Stores && unit_bytes(at.1, b, word_unit(a), v).subset_of(
                buffer_bytes(at.1, d.den().plans[at.0].frame, b),
            )
        }),
{
    let a = d.plans@[x.0].entry@[x.1];
    assert(about_state(a, false)) by {
        reveal(state_by_params);
    }
    let g = lemma_state_facts(d, x);
    reveal(recurrent_state_places_for);
    let f = choose|f: UnitFacts| #[trigger]
        state_kept(d, x.0, a, f, plan_words(d), plan_copies(d)) && units_fit(d, f.entry.c, units);
    lemma_plan_parts(d, x.0, a, f, (plan_words(d), plan_copies(d)), x.0);
    lemma_plan_parts(d, x.0, a, g, (plan_words(d), plan_copies(d)), x.0);
    // Both readings of the fact have the same buffer and the same unit length.
    assert(f.entry.c.layout.pool == g.entry.c.layout.pool && f.entry.c.layout.page_bytes
        == g.entry.c.layout.page_bytes) by {
        reveal(state_kept);
        reveal(unit_kept);
        reveal(unit_cell);
        assert(f.entry.a->Stores_view.cells[0].offset.words[0]
            == g.entry.a->Stores_view.cells[0].offset.words[0]);
    }
    let c = f.entry.c;
    assert(c.layout.pool == BufferId(a->Stores_view.cells@[0].buffer.0 as nat));
    reveal(units_fit);
    assert(unit_bytes(at.1, c.layout.pool, c.layout.page_bytes, v).subset_of(
        buffer_bytes(at.1, d.den().plans[at.0].frame, c.layout.pool),
    ));
}

} // verus!
