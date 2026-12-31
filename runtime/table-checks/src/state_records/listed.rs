//! **Which rows a state record lists**: the pairs that a request reads and leaves, found in its
//! tables.
use super::*;

verus! {

/// The parts of `reads_batch`.
pub(super) proof fn lemma_batch_read(
    f: UnitFact,
    m: Mem,
    args: Args,
    names: Names,
    units: nat,
    y: BatchWords,
)
    requires
        args.ints.contains_key(f.reqs) && args.ints[f.reqs] == y.requests,
        args.base.contains_key(f.c.layout.pool),
        forall|b: int| 0 <= b < y.requests ==> #[trigger] reads_request(f, m, args, y, b),
        forall|b: int|
            0 <= b < y.requests && #[trigger] reads_request(f, m, args, y, b) ==> 0 <= (y.unit)(b)
                < units,
        forall|b: int|
            0 <= b < y.requests && #[trigger] reads_request(f, m, args, y, b) && (y.has)(b)
                ==> names.contains_key(request_key(y, b)) && names[request_key(y, b)] == (y.step)(
                b,
            ),
    ensures
        reads_batch(f, m, args, names, units, y),
{
    reveal(reads_batch);
}

/// In a store with one cell a unit, the number of unit `v` is `v`.
pub(super) proof fn lemma_state_number(w: PlanStore, v: int)
    requires
        w.kind.cells.rows_per_page == 1 && w.store == 0,
    ensures
        cell_of(w, v) == unit_of(v),
        number_of(w, unit_of(v)) == v,
        is_number(w, v) == (0 <= v < w.units),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, 1, v, 0);
    vstd::arithmetic::mul::lemma_mul_basics(v);
    vstd::arithmetic::mul::lemma_mul_basics(w.units);
}

/// **The fact's list has just the pairs of the batched requests that count.**
proof fn lemma_batch_listed(
    w: PlanStore,
    f: UnitFact,
    m: Mem,
    args: Args,
    names: Names,
    y: BatchWords,
)
    requires
        w.store == 0 && 0 <= w.units && w.kind.cells.rows_per_page == 1,
        reads_batch(f, m, args, names, w.units as nat, y),
    ensures
        unit_place(f)(m, args),
        in_store(w, names, unit_list(f)(m, args)),
        forall|p: CellStep| #[trigger]
            listed(w, names, unit_list(f)(m, args), p) <==> exists|b: int| #[trigger]
                say_pair(y, b, p),
{
    let l = unit_list(f)(m, args);
    reveal(reads_batch);
    assert forall|b: int| 0 <= b < args.ints[f.reqs] implies #[trigger] row_there(
        f,
        m,
        args,
        b,
    ) by {
        assert(reads_request(f, m, args, y, b));
        reveal(reads_request);
        reveal(row_there);
    }
    reveal(rows_there);
    assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies is_number(w, q.0)
        && names.contains_key(q.1) && exists|b: int| #[trigger]
        say_pair(y, b, (cell_of(w, q.0), names[q.1])) by {
        reveal(unit_listed);
        let b = choose|b: int| #[trigger] unit_pair(f, m, args, b, q);
        reveal(unit_pair);
        assert(reads_request(f, m, args, y, b));
        reveal(reads_request);
        lemma_state_number(w, q.0);
        assert(q.1 == request_key(y, b));
        assert(say_pair(y, b, (cell_of(w, q.0), names[q.1])));
    }
    assert(in_store(w, names, l)) by {
        reveal(in_store);
    }
    assert forall|p: CellStep| #[trigger]
        listed(w, names, l, p) <==> exists|b: int| #[trigger] say_pair(y, b, p) by {
        if exists|b: int| #[trigger] say_pair(y, b, p) {
            let b = choose|b: int| #[trigger] say_pair(y, b, p);
            lemma_request_listed(w, f, m, args, names, y, (b, p));
        }
        reveal(listed);
    }
}

/// The pair of a batched request that counts is on the fact's list.
proof fn lemma_request_listed(
    w: PlanStore,
    f: UnitFact,
    m: Mem,
    args: Args,
    names: Names,
    y: BatchWords,
    at: (int, CellStep),
)
    requires
        w.store == 0 && 0 <= w.units && w.kind.cells.rows_per_page == 1,
        reads_batch(f, m, args, names, w.units as nat, y) && say_pair(y, at.0, at.1),
    ensures
        listed(w, names, unit_list(f)(m, args), at.1),
{
    let (b, p) = at;
    let q = ((y.unit)(b), request_key(y, b));
    reveal(reads_batch);
    assert(reads_request(f, m, args, y, b));
    assert(unit_pair(f, m, args, b, q)) by {
        reveal(reads_request);
        reveal(unit_pair);
    }
    assert(unit_listed(f, m, args, q)) by {
        reveal(unit_listed);
    }
    lemma_state_number(w, q.0);
    assert(unit_list(f)(m, args).contains(q) && stands_for(w, names, q, p));
    reveal(listed);
}

/// **The record reads what its plan's entry fact speaks of.**
pub(super) proof fn lemma_state_reads(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
)
    requires
        one_state_record(st, rec, e),
        reads_by_tables(e.f.entry, e.t) && e.f.entry.c.rows_per_page == 1 && e.units <= e.t.last
            + 1,
    ensures
        reads_match_entry_fact(state_store(e.f, e.units), st, rec),
{
    let (w, f, m, y) = (
        state_store(e.f, e.units),
        e.f.entry,
        invocation_entry(st),
        batch_before(e.words, e.batch),
    );
    reveal(store_words_in_tables);
    reveal(words_in_run);
    reveal(request_starts_in_tables);
    reveal(starts_in_run);
    assert(f.reqs == ParamId(e.t.live as nat)) by {
        reveal(reads_by_tables);
    }
    assert forall|b: int| 0 <= b < y.requests implies #[trigger] reads_request(
        f,
        m,
        st.args,
        y,
        b,
    ) by {
        assert(e.words.reads[b].from < e.units);
        lemma_before_request(f, e.t, m, st.args, e.words, e.batch, b);
    }
    assert forall|b: int|
        0 <= b < y.requests && #[trigger] reads_request(f, m, st.args, y, b) && (y.has)(
            b,
        ) implies st.names.contains_key(request_key(y, b)) && st.names[request_key(y, b)] == (
    y.step)(b) by {
        assert(e.batch[b].count <= e.batch[b].chain.len() && e.words.reads[b].has == (
        e.batch[b].before() is Some)) by {
            reveal(says_batch);
        }
        reveal(names_request_steps);
    }
    lemma_batch_read(f, m, st.args, st.names, e.units, y);
    lemma_batch_listed(w, f, m, st.args, st.names, y);
    let l = (w.kind.reads)(m, st.args);
    assert forall|p: CellStep| p.0.store == w.store implies #[trigger] rec.reads(p) == listed(
        w,
        st.names,
        l,
        p,
    ) by {
        reveal(says_batch);
        if rec.reads(p) {
            let b = choose|b: int| #[trigger] request_reads(e.words, e.batch, b, p);
            assert(say_pair(y, b, p));
        }
        if listed(w, st.names, l, p) {
            let b = choose|b: int| #[trigger] say_pair(y, b, p);
            assert(request_reads(e.words, e.batch, b, p));
        }
    }
    reveal(reads_match_entry_fact);
}

/// Exit fact `j` speaks of the state `j` of each batched request that leaves one.
proof fn lemma_fact_states(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
    j: int,
)
    requires
        one_state_record(st, rec, e) && exits_right(st, e) && e.f.entry.c.rows_per_page == 1,
        0 <= j < (e.f.exits)(st.plan as int).len(),
    ensures
        ({
            let (w, g, m, y) = (
                state_store(e.f, e.units),
                (e.f.exits)(st.plan as int)[j],
                invocation_exit(st),
                batch_after(e.words, e.batch, e.t.keeps as int, j),
            );
            &&& fact_there(g, m, st.args) && in_store(w, st.names, unit_list(g)(m, st.args))
            &&& forall|p: CellStep| #[trigger]
                listed(w, st.names, unit_list(g)(m, st.args), p) <==> exists|b: int| #[trigger]
                    say_pair(y, b, p)
        }),
{
    let (w, f, m, y) = (
        state_store(e.f, e.units),
        (e.f.exits)(st.plan as int)[j],
        invocation_exit(st),
        batch_after(e.words, e.batch, e.t.keeps as int, j),
    );
    lemma_fact_reads(st, rec, e, j);
    lemma_batch_listed(w, f, m, st.args, st.names, y);
}

/// A pair that batched request `x.0` leaves as its state `x.1` is on the list of exit fact `x.1`.
proof fn lemma_pair_listed(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
    x: (int, int),
    p: CellStep,
)
    requires
        one_state_record(st, rec, e) && exits_right(st, e) && e.f.entry.c.rows_per_page == 1,
        0 <= x.1 < (e.f.exits)(st.plan as int).len() && request_leaves(
            e.words,
            e.batch,
            e.t.keeps as int,
            x,
            p,
        ),
    ensures
        listed(
            state_store(e.f, e.units),
            st.names,
            unit_list((e.f.exits)(st.plan as int)[x.1])(invocation_exit(st), st.args),
            p,
        ),
{
    let (b, j) = x;
    let (w, f, y) = (
        state_store(e.f, e.units),
        (e.f.exits)(st.plan as int)[j],
        batch_after(e.words, e.batch, e.t.keeps as int, j),
    );
    lemma_fact_reads(st, rec, e, j);
    assert((y.has)(b) && (y.unit)(b) == e.words.writes[b * e.t.keeps + j] && (y.step)(b)
        == left_step(e.batch, e.t.keeps as int, b, j));
    assert(p == (unit_of((y.unit)(b)), (y.step)(b)) && 0 <= b < y.requests);
    assert(say_pair(y, b, p));
    assert(w.units as nat == e.units && w.kind.cells.rows_per_page == 1 && w.store == 0);
    lemma_request_listed(w, f, invocation_exit(st), st.args, st.names, y, (b, p));
}

/// The lists of all exit facts together, from the list of each.
proof fn lemma_left_listed(w: PlanStore, names: Names, es: Seq<UnitFact>, m: Mem, args: Args)
    requires
        forall|j: int|
            0 <= j < es.len() ==> #[trigger] fact_there(es[j], m, args) && in_store(
                w,
                names,
                unit_list(es[j])(m, args),
            ),
    ensures
        unit_end(es)(m, args) && in_store(w, names, unit_left(es)(m, args)),
        forall|p: CellStep| #[trigger]
            listed(w, names, unit_left(es)(m, args), p) <==> exists|j: int|
                0 <= j < es.len() && #[trigger] listed(w, names, unit_list(es[j])(m, args), p),
{
    let l = unit_left(es)(m, args);
    assert(exit_words_are_there(es, m, args)) by {
        reveal(exit_words_are_there);
    }
    assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies exists|j: int|
        0 <= j < es.len() && (#[trigger] unit_list(es[j])(m, args)).contains(q) && is_number(w, q.0)
            && names.contains_key(q.1) by {
        reveal(left_listed);
        assert(left_listed(es, m, args, q));
        let j = choose|j: int| 0 <= j < es.len() && #[trigger] unit_listed(es[j], m, args, q);
        assert(fact_there(es[j], m, args));
        assert(unit_list(es[j])(m, args).contains(q));
        reveal(in_store);
    }
    assert(in_store(w, names, l)) by {
        reveal(in_store);
    }
    assert forall|p: CellStep| #[trigger]
        listed(w, names, l, p) <==> exists|j: int|
            0 <= j < es.len() && #[trigger] listed(w, names, unit_list(es[j])(m, args), p) by {
        reveal(listed);
        if listed(w, names, l, p) {
            let q = choose|q: (int, ItemKey)| #[trigger]
                l.contains(q) && stands_for(w, names, q, p);
            let j = choose|j: int|
                0 <= j < es.len() && (#[trigger] unit_list(es[j])(m, args)).contains(q)
                    && is_number(w, q.0) && names.contains_key(q.1);
            assert(listed(w, names, unit_list(es[j])(m, args), p));
        }
        if exists|j: int|
            0 <= j < es.len() && #[trigger] listed(w, names, unit_list(es[j])(m, args), p) {
            let j = choose|j: int|
                0 <= j < es.len() && #[trigger] listed(w, names, unit_list(es[j])(m, args), p);
            let q = choose|q: (int, ItemKey)| #[trigger]
                unit_list(es[j])(m, args).contains(q) && stands_for(w, names, q, p);
            assert(unit_listed(es[j], m, args, q));
            assert(left_listed(es, m, args, q)) by {
                reveal(left_listed);
            }
            assert(l.contains(q));
        }
    }
}

/// **What the record leaves is what its plan's exit facts speak of together.**
pub(super) proof fn lemma_state_leaves(
    st: PlanInvocation,
    rec: InvocationCellAccess,
    e: InvocationStateParts,
)
    requires
        one_state_record(st, rec, e) && exits_right(st, e) && e.f.entry.c.rows_per_page == 1 && (
        e.f.restores)(st.plan as int) is None,
    ensures
        leaves_are(state_store(e.f, e.units), st, rec, own_cell()),
{
    let (w, es, m, k) = (
        state_store(e.f, e.units),
        (e.f.exits)(st.plan as int),
        invocation_exit(st),
        e.t.keeps as int,
    );
    assert(es.len() == k) by {
        reveal(exits_right);
        reveal(exits_by_tables);
    }
    assert forall|j: int| 0 <= j < es.len() implies #[trigger] fact_there(es[j], m, st.args)
        && in_store(w, st.names, unit_list(es[j])(m, st.args)) by {
        lemma_fact_states(st, rec, e, j);
    }
    lemma_left_listed(w, st.names, es, m, st.args);
    let l = (w.kind.leaves)(st.plan as int)(m, st.args);
    assert(l == unit_left(es)(m, st.args));
    assert forall|p: CellStep| p.0.store == w.store && #[trigger] rec.leaves(p) implies listed(
        w,
        st.names,
        l,
        p,
    ) by {
        reveal(says_batch);
        let x = choose|x: (int, int)| #[trigger] request_leaves(e.words, e.batch, k, x, p);
        lemma_pair_listed(st, rec, e, x, p);
        assert(listed(w, st.names, unit_list(es[x.1])(m, st.args), p));
    }
    assert forall|p: CellStep| #[trigger] listed(w, st.names, l, p) implies pair_valid_at_end(
        rec,
        own_cell(),
        p,
    ) by {
        let j = choose|j: int|
            0 <= j < es.len() && #[trigger] listed(w, st.names, unit_list(es[j])(m, st.args), p);
        lemma_fact_states(st, rec, e, j);
        let b = choose|b: int| #[trigger] say_pair(batch_after(e.words, e.batch, k, j), b, p);
        assert(request_leaves(e.words, e.batch, k, (b, j), p));
        reveal(says_batch);
        reveal(pair_valid_at_end);
    }
    reveal(leaves_are);
}

} // verus!
