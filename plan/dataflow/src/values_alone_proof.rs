//! The proof of `values_alone`: each row's two names are one step where every row is read alone
//! over a graph that reads whole groups.
//!
//! `lemma_alone_named` goes row by row. The row's own step is one of its members
//! (`lemma_in_window`), so it stands at some position that the row reads. That is the row's own: at
//! a position of an earlier row of the record stands that row's step, by the same lemma, and two
//! rows are two steps; and at an older position stands a step that this record does not compute
//! (`older_apart`), by the piece of the older rows (`lemma_named_before`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use crate::entry_page::*;
use crate::own_name::*;
use crate::own_name_slid::*;
use crate::reach_values::*;
use crate::reach_values_entry::*;
use crate::values_alone::*;
use crate::values_pieces::*;
use crate::values_in_window::*;
use crate::same_step_kv_read::*;
use crate::same_step_kv_read_proof::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{lemma_const_at, params_in};
use coral_plan_units::paged_read::*;
use coral_plan_units::read_points::*;
use coral_plan_units::window_read::*;
use coral_plan_units::unit_sound::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry as unit_start; // `paged_read` has another one
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    at_ije, body_value_id, defines, has_point, ints_hold, item_step, meets_frame, member_count,
    member_id, members_exact,
};
use coral_spec::model::eval::{Env, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The reader is in its window
/// `k` steps back from the last step of the group of `s`.
proof fn lemma_chain_back(d: StepGraph, s: StepId, k: nat)
    requires
        s.0 < d.steps.len() && group_whole(d, s),
        s.0 + k <= d.steps[s.0 as int].last.0,
    ensures
        ancestor(d, d.steps[s.0 as int].last, d.group, k) == Some(
            StepId((d.steps[s.0 as int].last.0 - k) as nat),
        ),
    decreases k,
{
    let z = d.steps[s.0 as int].last;
    if k > 0 {
        lemma_chain_back(d, s, (k - 1) as nat);
        let t = z.0 - k + 1;
        assert(s.0 < t <= z.0);
        assert(parent(d, StepId(t as nat), d.group) == Some(StepId((t - 1) as nat))) by {
            reveal(group_whole);
            assert(d.steps[t].last == z);
        }
    }
}

/// The step `k` after `s` in its group has `k` steps before it at least.
proof fn lemma_chain_depth(d: StepGraph, s: StepId, k: nat)
    requires
        s.0 < d.steps.len() && group_whole(d, s),
        s.0 + k <= d.steps[s.0 as int].last.0,
    ensures
        depth(d, StepId(s.0 + k), d.group) >= k,
    decreases k,
{
    if k > 0 {
        lemma_chain_depth(d, s, (k - 1) as nat);
        let t = s.0 + k;
        assert(parent(d, StepId(t), d.group) == Some(StepId((t - 1) as nat))) by {
            reveal(group_whole);
            assert(d.steps[t as int].last == d.steps[s.0 as int].last);
        }
        assert(StepId((t - 1) as nat) == StepId(s.0 + (k - 1) as nat));
    }
}

/// A step is on the chain up to the end of its group.
proof fn lemma_in_run(d: StepGraph, s: StepId) -> (i: int)
    ensures
        0 <= i < chain_steps(d, group_end(d, s), d.group).len(),
        chain_steps(d, group_end(d, s), d.group)[i] == s,
{
    let e = group_end(d, s);
    let w = DepWindow { edge: d.group, lo: 0, hi: None, pick: Pick::Each };
    let k = if s.0 < d.steps.len() && group_whole(d, s) {
        assert(s.0 <= e.0) by {
            reveal(group_whole);
        }
        let k = (e.0 - s.0) as nat;
        lemma_chain_back(d, s, k);
        lemma_chain_depth(d, s, k);
        assert(StepId(s.0 + k) == e && StepId((e.0 - k) as nat) == s);
        k
    } else {
        0nat
    };
    assert(ancestor(d, e, d.group, k) == Some(s));
    let top = window_top(d, e, w);
    assert(top == depth(d, e, d.group) + 1 && k < top);
    let i = top - 1 - k;
    assert(past_steps(d, e, w)[i] == ancestor(d, e, d.group, (top - 1 - i) as nat).unwrap());
    i
}

/// **A window with the reader's group holds the reader**, if it holds a step at all.
proof fn lemma_in_window(d: StepGraph, s: StepId, w: DepWindow) -> (j: int)
    requires
        from_own_group(w),
        window_steps(d, s, w).len() >= 1,
    ensures
        0 <= j < window_steps(d, s, w).len() && window_steps(d, s, w)[j] == s,
{
    let ws = window_steps(d, s, w);
    if holds_group(d, w) {
        let run = chain_steps(d, group_end(d, s), w.edge);
        let i = lemma_in_run(d, s);
        let kept = taken(d, s, w);
        assert(kept(run[i]));
        run.lemma_filter_contains(kept, i);
        assert(ws == run.filter(kept) && ws.contains(s));
        choose|j: int| 0 <= j < ws.len() && ws[j] == s
    } else {
        reveal_with_fuel(ancestor, 1);
        assert(ws == past_steps(d, s, w));
        assert(ws[ws.len() - 1] == ancestor(d, s, w.edge, 0).unwrap());
        ws.len() - 1
    }
}

// ---------------------------------------------------------------- Row by row
/// The step that item `i` names.
spec fn step_of(h: Here, i: int) -> Option<StepId> {
    item_step(h.m, h.args, h.names, h.b, i)
}

/// Position `z` of request `s`, as a key.
spec fn place(s: int, z: int) -> ItemKey {
    ItemKey { group: s, index: z }
}

/// The members of row `i` at port `p` are the positions of its request from `low` up to its own,
/// each by its key.
#[verifier::opaque]
spec fn row_reads(h: Here, x: ReadForm, p: int, i: int, low: int) -> bool {
    forall|s: int| #[trigger]
        x.request_of(h.m, h.args, i, s) ==> {
            let own = x.own(h.m, h.args, i, s);
            &&& 0 <= low < own && member_count(h.m, h.args, h.k.inputs[p], i) == own - low
            &&& forall|j: int|
                0 <= j < own - low ==> ((#[trigger] member_id(
                    h.m,
                    h.args,
                    h.names,
                    h.b.inputs[p],
                    i,
                    j,
                )) matches Some(id) ==> h.names.contains_key(place(s, low + j)) && h.names[place(
                    s,
                    low + j,
                )] == id.step)
        }
}

/// At no position that row `i` reads and that was there before the record stands a step of one of
/// the record's rows.
#[verifier::opaque]
spec fn older_apart(h: Here, x: ReadForm, i: int, low: int) -> bool {
    forall|s: int, z: int, i2: int|
        #![trigger h.names.contains_key(place(s, z)), step_of(h, i2)]
        x.request_of(h.m, h.args, i, s) && low <= z < x.own(h.m, h.args, i, s) - 1 - (i - entry(
            h.m,
            h.args,
            x.r.b,
            s,
        )->Some_0) && h.names.contains_key(place(s, z)) && 0 <= i2 < h.n() ==> step_of(h, i2)
            != Some(h.names[place(s, z)])
}

/// What the row by row proof takes of the unit.
#[verifier::opaque]
spec fn rows_ready(h: Here, x: ReadForm, y: (int, int, int), low: spec_fn(int) -> int) -> bool {
    &&& reads_row_alone(h.w.operator_graph.nodes, h.k, h.b, y) && h.n() == x.live(h.args)
    &&& forall|i: int|
        0 <= i < h.n() ==> #[trigger] members_exact(
            h.w,
            h.k,
            h.b,
            h.args,
            h.names,
            h.m,
            i,
            y.1,
            y.2,
        )
    &&& forall|i: int| 0 <= i < h.n() ==> #[trigger] row_reads(h, x, y.0, i, low(i))
    &&& forall|i: int| 0 <= i < h.n() ==> #[trigger] older_apart(h, x, i, low(i))
    &&& forall|i1: int, i2: int|
        0 <= i1 < h.n() && 0 <= i2 < h.n() && i1 != i2 ==> #[trigger] step_of(h, i1)
            != #[trigger] step_of(h, i2)
    &&& forall|s: int|
        0 <= s < x.requests(h.args) ==> ((#[trigger] entry(h.m, h.args, x.r.b, s)) matches Some(a)
            ==> a >= 0)
}

/// The row's own step stands at a position that the row reads.
proof fn lemma_own_among(
    h: Here,
    x: ReadForm,
    y: (int, int, int),
    low: spec_fn(int) -> int,
    i: int,
    s: int,
) -> (z: int)
    requires
        rows_ready(h, x, y, low),
        0 <= i < h.n() && x.request_of(h.m, h.args, i, s),
    ensures
        low(i) <= z < x.own(h.m, h.args, i, s),
        h.names.contains_key(place(s, z)) && step_of(h, i) == Some(h.names[place(s, z)]),
{
    reveal(rows_ready);
    reveal(reads_row_alone);
    let (p, bi, a) = y;
    assert(members_exact(h.w, h.k, h.b, h.args, h.names, h.m, i, bi, a));
    assert(row_reads(h, x, p, i, low(i)));
    reveal(row_reads);
    let gi = h.w.operator_graph.nodes[h.b.body_nodes[bi]].inputs[a];
    let own = step_of(h, i)->Some_0;
    let ws = window_steps(h.w.step_graph, own, gi.window);
    assert(ws.len() == member_count(h.m, h.args, h.k.inputs[p], i));
    let j = lemma_in_window(h.w.step_graph, own, gi.window);
    assert(member_id(h.m, h.args, h.names, h.b.inputs[p], i, j) == Some(
        ValueId { step: ws[j], node: gi.source },
    ));
    low(i) + j
}

/// **Row `t`'s two names are one step**, for every row of the record.
proof fn lemma_alone_named(
    h: Here,
    x: ReadForm,
    y: (int, int, int),
    low: spec_fn(int) -> int,
    t: int,
    s: int,
)
    requires
        rows_ready(h, x, y, low),
        0 <= t < h.n() && x.request_of(h.m, h.args, t, s),
    ensures
        row_named(h.m, h.args, h.names, x, t, s),
    decreases t,
{
    let z = lemma_own_among(h, x, y, low, t, s);
    let own = x.own(h.m, h.args, t, s);
    let first = entry(h.m, h.args, x.r.b, s)->Some_0;
    assert(h.b.item_group == const_term(-2) && h.b.item_index == dim_term(0)) by {
        reveal(rows_ready);
        reveal(reads_row_alone);
    }
    lemma_item_key(h.m, h.args, t);
    if z < own - 1 {
        let u = t - (own - 1 - z);
        if u >= first {
            assert(first >= 0) by {
                reveal(rows_ready);
            }
            assert(0 <= u < t && x.request_of(h.m, h.args, u, s));
            lemma_alone_named(h, x, y, low, u, s);
            lemma_item_key(h.m, h.args, u);
            assert(x.own(h.m, h.args, u, s) - 1 == z);
            assert(step_of(h, u) == step_of(h, t));
            assert(false) by {
                reveal(rows_ready);
            }
        } else {
            assert(older_apart(h, x, t, low(t))) by {
                reveal(rows_ready);
            }
            assert(h.names.contains_key(place(s, z)) && step_of(h, t) == Some(
                h.names[place(s, z)],
            ));
            assert(false) by {
                reveal(older_apart);
            }
        }
    }
    assert(place(s, z) == ItemKey { group: s, index: own - 1 });
}

/// So the link holds at the unit.
proof fn lemma_ready_linked(h: Here, x: ReadForm, y: (int, int, int), low: spec_fn(int) -> int)
    requires
        rows_ready(h, x, y, low),
        x.held(h.m, h.args),
    ensures
        link_holds(served_link(x), h.m, h.args, h.names),
{
    assert(h.n() == x.live(h.args)) by {
        reveal(rows_ready);
    }
    assert forall|t: int| 0 <= t < x.live(h.args) implies #[trigger] has_name(
        h.m,
        h.args,
        h.names,
        x,
        t,
    ) by {
        let s = lemma_read_count(h.m, h.args, x, t);
        lemma_alone_named(h, x, y, low, t, s);
        assert(row_named(h.m, h.args, h.names, x, t, s) && x.request_of(h.m, h.args, t, s));
        reveal(has_name);
    }
    lemma_served_link(h.m, h.args, h.names, x);
}

// ---------------------------------------------------------------- The record
/// A run of the plan, and one of its units.
ghost struct RunAt {
    /// The world.
    w: EvaluationContext,
    /// The record.
    st: PlanInvocation,
    /// The values.
    env: Env,
    /// The unit.
    u: int,
}

impl RunAt {
    /// The record is one that the rule of values speaks of, and the unit is one of its own.
    spec fn ok(self, d: Deployment) -> bool {
        reach_premises(d, self.w, self.st, self.env) && reaching_defs_int_ok(d) && 0 <= self.u
            < self.st.units.len()
    }

    /// The unit at its start.
    spec fn here(self, d: Deployment) -> Here {
        here(self.w, d, self.st, self.u)
    }
}

/// The unit's integer facts hold at its start, for arguments in the frame.
proof fn lemma_facts_at(r: RunAt, d: Deployment, k: ContractData, f: FrameData)
    requires
        r.ok(d) && runs_unit(d, r.st, r.u, k, f),
    ensures
        ints_hold(asserts_den(entry_facts(k.events@)), r.here(d).m, r.st.args),
        params_in(r.st.args, f.params@),
{
    lemma_events_ran(r.w, d, r.st, r.env);
    let e = k.events@[0];
    assert(contract_of(d, r.st.plan, r.u).events[0] == e.den() && contract_of(
        d,
        r.st.plan,
        r.u,
    ).events.len() == k.events@.len()) by {
        reveal(ContractData::den);
    }
    assert(e.den().int_pre =~= asserts_den(entry_facts(k.events@))) by {
        reveal(EventData::den);
    }
    assert(r.st.units[r.u].events.len() == k.events@.len());
    assert(ints_hold(e.den().int_pre, r.st.units[r.u].events[0].m0, r.st.args));
    lemma_frame_params(d, r.st.plan, r.st.args, f);
}

/// **A value that the record computes is not needed for what an entry fact gives**: a slice from an
/// entry fact holds without it, since no entry fact names it.
proof fn lemma_named_before(r: RunAt, d: Deployment, a: MemAssert, id: ValueId, u2: int)
    requires
        r.ok(d),
        entry_piece_found(d, r.st.plan, r.u, a),
        0 <= u2 < r.st.units.len() && defines(
            contract_of(d, r.st.plan, u2),
            plan_unit(d, r.st.plan, u2).binding,
            r.st.units[u2],
            r.st.names,
            id,
        ),
    ensures
        holds(r.w.codecs, r.here(d).m, r.st.args, r.st.names, a, r.env.remove(id)),
{
    let (st, q, args) = (r.st, r.st.plan, r.st.args);
    assert(entry_fresh(d, st));
    assert(!value_named_at_entry(d, st, id));
    lemma_events_ran(r.w, d, st, r.env);
    lemma_entry_without(r.w.codecs, d, st, r.env, id);
    assert(args_ok(d, q, args)) by {
        reveal(invocation_args_ok);
    }
    reveal(entry_piece_found);
    let pc = choose|pc: ValPiece| #[trigger] piece_ok(d, q, args, r.u, a, pc) && pc.0 is Entry;
    lemma_piece(CarryRec { cx: r.w.codecs, env: r.env.remove(id), d, st }, a, pc, r.u);
    assert(mem_at(st, r.u) == r.here(d).m) by {
        reveal(mem_at);
    }
}

/// The unit that makes the value for each row computes it for the step of row `i`.
proof fn lemma_makes_row(
    r: RunAt,
    d: Deployment,
    made: (int, int),
    n: GraphNodeId,
    rows: u64,
    i: int,
    s: StepId,
)
    requires
        r.ok(d),
        r.here(d).k.items == (Affine { linear: scaled_param(1, rows), words: Seq::empty() }),
        r.here(d).b.item_group == const_term(-2) && r.here(d).b.item_index == dim_term(0),
        makes_rows(d, r.st.plan, made, n, r.here(d).k.items),
        0 <= i < r.here(d).n() && step_of(r.here(d), i) == Some(s),
    ensures
        0 <= made.0 < r.st.units.len(),
        defines(
            contract_of(d, r.st.plan, made.0),
            plan_unit(d, r.st.plan, made.0).binding,
            r.st.units[made.0],
            r.st.names,
            ValueId { step: s, node: n },
        ),
{
    reveal(makes_rows);
    let (st, h, o) = (r.st, r.here(d), here(r.w, d, r.st, made.0));
    assert(st.units.len() == d.plans[st.plan as int].units.len());
    let ev = st.units[made.0];
    assert(ev.args == st.args) by {
        reveal(invocation_framed);
        reveal(meets_frame);
        assert(meets_frame(contract_of(d, st.plan, made.0), r.w.codecs, ev));
    }
    lemma_no_words(h.m, h.args, Seq::empty(), scaled_param(1, rows));
    lemma_no_words(o.m, o.args, Seq::empty(), scaled_param(1, rows));
    assert(o.n() == h.n());
    lemma_item_key(h.m, h.args, i);
    lemma_item_key(o.m, o.args, i);
    assert(body_value_id(unit_start(ev), ev.args, st.names, o.b, i, made.1) == Some(
        ValueId { step: s, node: n },
    ));
    let ib = (i, made.1);
    assert(0 <= ib.0 < o.n() && 0 <= ib.1 < o.k.body.len() && body_value_id(
        unit_start(ev),
        ev.args,
        st.names,
        o.b,
        ib.0,
        ib.1,
    ) == Some(ValueId { step: s, node: n }));
}

/// No request's first row is below 0.
proof fn lemma_starts_low(m: Mem, args: Args, x: ReadForm, s: int)
    requires
        x.held(m, args),
        fact_holds(m, args, starts_from_zero(x)),
        0 <= s < x.requests(args),
    ensures
        entry(m, args, x.r.b, s) matches Some(a) ==> a >= 0,
{
    lemma_held_params(m, args, x);
    let (pt, w) = (seq![s], table(x.r.b, 0, 0));
    lemma_const_at(args, pt, x.r.n);
    lemma_const_at(args, pt, 0);
    assert(in_box(args, pt, 1, seq![lin_c(x.r.n)])) by {
        reveal(in_box);
    }
    assert(guards_hold(m, args, pt, Seq::empty())) by {
        reveal(guards_hold);
    }
    lemma_all_hold(m, args, starts_from_zero(x), pt);
    lemma_aff_one(m, args, pt, lin_c(0), w);
    lemma_table_at(m, args, pt, x.r.b, 0, 0);
}

/// A term with one word, once.
proof fn lemma_aff_one(m: Mem, args: Args, pt: Point, l: Linear, w: Word)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![(1int, w)] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, w),
        ) {
            (Some(a), Some(y)) => Some(a + y),
            _ => None::<int>,
        },
{
    crate::kv_terms::lemma_aff_w1(m, args, pt, l, (1int, w));
}

/// `old_places` at a point: how many positions of its request, `pt[3]`, were there before the
/// record, less one, less `pt[1]`.
proof fn lemma_old_at(m: Mem, args: Args, x: ReadForm, pt: Point)
    requires
        pt.len() == 6,
        entry(m, args, x.lens, pt[3]) is Some && entry(m, args, x.r.b, pt[3]) is Some && entry(
            m,
            args,
            x.r.b,
            pt[3] + 1,
        ) is Some,
    ensures
        eval_affine(m, args, pt, old_places(x)) == Some(
            entry(m, args, x.lens, pt[3])->Some_0 - entry(m, args, x.r.b, pt[3] + 1)->Some_0
                + entry(m, args, x.r.b, pt[3])->Some_0 - 1 - pt[1],
        ),
{
    lemma_dims_one(args, pt, -1, -1, 1);
    lemma_table_at(m, args, pt, x.lens, 0, 3);
    lemma_table_at(m, args, pt, x.r.b, 1, 3);
    lemma_table_at(m, args, pt, x.r.b, 0, 3);
    lemma_three_words(
        m,
        args,
        pt,
        dims_lin(-1, seq![(-1, 1)]),
        (1, -1, 1),
        (table(x.lens, 0, 3), table(x.r.b, 1, 3), table(x.r.b, 0, 3)),
    );
}

/// A slice that holds without the value `id` names another one at each of its points.
proof fn lemma_point_of_another(
    h: ReadContext,
    m: Mem,
    v: View,
    t: TargetName,
    g: Affine,
    pt: Point,
    id: ValueId,
)
    requires
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            restrict(MemAssert::Stores { view: v, target: t }, g),
            h.env,
        ),
        !h.env.contains_key(id),
        point_ok(m, h.args, v, pt) && (eval_affine(m, h.args, pt, g) matches Some(y) && y >= 0),
    ensures
        target_id(m, h.args, h.names, t, pt) matches Some(b) && b.0 != id,
{
    let (args, n) = (h.args, v.guards.len() as int);
    let v1 = View { guards: v.guards.push(g), ..v };
    assert(restrict(MemAssert::Stores { view: v, target: t }, g) == MemAssert::Stores {
        view: v1,
        target: t,
    }) by {
        reveal(restrict);
    }
    reveal(point_ok);
    assert forall|k: int|
        #![trigger eval_affine(m, args, pt, v1.guards[k])]
        0 <= k < v1.guards.len() implies match eval_affine(m, args, pt, v1.guards[k]) {
        Some(y) => y >= 0,
        None => false,
    } by {
        assert(v1.guards[k] == if k < n {
            v.guards[k]
        } else {
            g
        });
        if k < n {
            assert(eval_affine(m, args, pt, v.guards[k]) is Some);
        }
    }
    lemma_holds_at(h.cx, m, args, h.names, (v1, t), h.env, pt);
}

/// The rows are ready when the names rule holds and each row reads as `row_reads` and `older_apart`
/// say.
proof fn lemma_rows_ready(
    r: RunAt,
    d: Deployment,
    x: ReadForm,
    y: (int, int, int),
    low: spec_fn(int) -> int,
)
    requires
        r.ok(d),
        reads_row_alone(optimized_graph(d).nodes, r.here(d).k, r.here(d).b, y),
        x.held(r.here(d).m, r.st.args) && fact_holds(r.here(d).m, r.st.args, starts_from_zero(x)),
        r.here(d).n() == x.live(r.st.args),
        forall|i: int|
            0 <= i < r.here(d).n() ==> #[trigger] row_reads(r.here(d), x, y.0, i, low(i)),
        forall|i: int| 0 <= i < r.here(d).n() ==> #[trigger] older_apart(r.here(d), x, i, low(i)),
    ensures
        rows_ready(r.here(d), x, y, low),
{
    let (h, st) = (r.here(d), r.st);
    assert(invocation_names_ok(r.w, d, st));
    assert(0 <= y.1 < h.k.body.len() && 0 <= y.2 < h.k.body[y.1].args.len()) by {
        reveal(reads_row_alone);
    }
    assert forall|i: int| 0 <= i < h.n() implies #[trigger] members_exact(
        h.w,
        h.k,
        h.b,
        h.args,
        h.names,
        h.m,
        i,
        y.1,
        y.2,
    ) by {}
    assert forall|i1: int, i2: int|
        0 <= i1 < h.n() && 0 <= i2 < h.n() && i1 != i2 implies #[trigger] step_of(h, i1)
        != #[trigger] step_of(h, i2) by {
        assert(item_step(
            unit_start(st.units[r.u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.u).binding,
            i1,
        ) != item_step(
            unit_start(st.units[r.u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.u).binding,
            i2,
        ));
    }
    assert forall|s: int| 0 <= s < x.requests(h.args) implies ((#[trigger] entry(
        h.m,
        h.args,
        x.r.b,
        s,
    )) matches Some(a) ==> a >= 0) by {
        lemma_starts_low(h.m, h.args, x, s);
    }
    reveal(rows_ready);
}

// ---------------------------------------------------------------- A read of the whole request
/// A row that reads its whole request has a member for each position up to its own.
proof fn lemma_whole_reads(h: Here, x: ReadForm, p: int, i: int)
    requires
        x.held(h.m, h.args) && x.ends is None && x.port(h.k.inputs[p], h.k.items),
        h.b.inputs[p].group == dim_term(3) && h.b.inputs[p].index == dim_term(1)
            && h.b.inputs[p].pin == h.k.inputs[p].pin,
        0 <= i < x.live(h.args),
    ensures
        row_reads(h, x, p, i, 0),
{
    lemma_port_parts(x, h.k.inputs[p], h.k.items);
    let s0 = lemma_read_count(h.m, h.args, x, i);
    assert forall|s: int| #[trigger] x.request_of(h.m, h.args, i, s) implies s == s0 by {
        lemma_one_request(h.m, h.args, x, i, s, s0);
    }
    let own = x.own(h.m, h.args, i, s0);
    assert(member_count(h.m, h.args, h.k.inputs[p], i) == own);
    assert forall|j: int| 0 <= j < own implies ((#[trigger] member_id(
        h.m,
        h.args,
        h.names,
        h.b.inputs[p],
        i,
        j,
    )) matches Some(id) ==> h.names.contains_key(place(s0, 0 + j)) && h.names[place(s0, 0 + j)]
        == id.step) by {
        lemma_member_key(h.m, h.args, x, i, j);
    }
    reveal(row_reads);
}

/// At its older positions stands no step of the record.
proof fn lemma_whole_apart(
    r: RunAt,
    d: Deployment,
    x: ReadForm,
    y: (int, int, int),
    made: (int, int),
    i: int,
)
    requires
        r.ok(d) && whole_unit(r.here(d), x, y),
        x.held(r.here(d).m, r.st.args) && x.e >= 1,
        entry_piece_found(
            d,
            r.st.plan,
            r.u,
            restrict(
                MemAssert::Stores {
                    view: r.here(d).k.inputs[y.0].view,
                    target: r.here(d).b.inputs[y.0],
                },
                old_places(x),
            ),
        ),
        makes_rows(d, r.st.plan, made, r.here(d).b.inputs[y.0].node, r.here(d).k.items),
        0 <= i < r.here(d).n() && r.here(d).n() == x.live(r.st.args),
    ensures
        older_apart(r.here(d), x, i, 0),
{
    let (h, p) = (r.here(d), y.0);
    let (m, args, v, t) = (h.m, h.args, h.k.inputs[p].view, h.b.inputs[p]);
    let a = MemAssert::Stores { view: v, target: t };
    lemma_port_parts(x, h.k.inputs[p], h.k.items);
    lemma_held_params(m, args, x);
    assert(h.k.items == (Affine {
        linear: scaled_param(1, x.token_count_param),
        words: Seq::empty(),
    })) by {
        reveal(ReadForm::port);
    }
    assert forall|s: int, z: int, i2: int|
        #![trigger h.names.contains_key(place(s, z)), step_of(h, i2)]
        x.request_of(m, args, i, s) && 0 <= z < x.own(m, args, i, s) - 1 - (i - entry(
            m,
            args,
            x.r.b,
            s,
        )->Some_0) && h.names.contains_key(place(s, z)) && 0 <= i2 < h.n() implies step_of(h, i2)
        != Some(h.names[place(s, z)]) by {
        if step_of(h, i2) == Some(h.names[place(s, z)]) {
            let id = ValueId { step: h.names[place(s, z)], node: t.node };
            lemma_makes_row(r, d, made, t.node, x.token_count_param, i2, id.step);
            lemma_named_before(r, d, restrict(a, old_places(x)), id, made.0);
            let s0 = lemma_read_count(m, args, x, i);
            lemma_one_request(m, args, x, i, s, s0);
            lemma_read_has_point(m, args, x, h.k.inputs[p], h.k.items, (i, z, 0));
            assert(has_point(m, args, v, i, z, 0));
            let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, i, z, 0, pt);
            assert(point_ok(m, args, v, pt));
            assert(in_box(args, pt, v.rank, v.bounds)) by {
                reveal(point_ok);
            }
            lemma_box_at(args, x.r, v, pt);
            lemma_holds_token(m, args, x.r, v, pt);
            assert(x.request_of(m, args, i, pt[3]));
            lemma_one_request(m, args, x, i, pt[3], s);
            lemma_length(m, args, x, s);
            lemma_old_at(m, args, x, pt);
            lemma_point_of_another(
                ReadContext { cx: r.w.codecs, args, names: h.names, env: r.env.remove(id) },
                m,
                v,
                t,
                old_places(x),
                pt,
                id,
            );
            lemma_dims_one(args, pt, 0, 1, 3);
            lemma_dims_one(args, pt, 0, 1, 1);
            lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 3)]));
            lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 1)]));
        }
    }
    reveal(older_apart);
}

/// The unit reads port `y.0` as a row alone does, whole.
spec fn whole_unit(h: Here, x: ReadForm, y: (int, int, int)) -> bool {
    &&& reads_row_alone(h.w.operator_graph.nodes, h.k, h.b, y) && x.ends is None && x.port(
        h.k.inputs[y.0],
        h.k.items,
    )
    &&& h.b.item_group == const_term(-2) && h.b.item_index == dim_term(0) && h.b.inputs[y.0].group
        == dim_term(3)
    &&& h.b.inputs[y.0].index == dim_term(1) && h.b.inputs[y.0].pin == h.k.inputs[y.0].pin
}

/// See `values_alone::lemma_alone_whole`.
pub(crate) proof fn lemma_whole(
    d: Deployment,
    at: (nat, int),
    x: ReadForm,
    y: (int, int, int),
    made: (int, int),
    kf: (ContractData, FrameData),
)
    requires
        reaching_defs_int_ok(d),
        0 <= at.1 < d.plans[at.0 as int].units.len(),
        contract_of(d, at.0, at.1) == kf.0.den() && kf.0.events@.len() > 0
            && d.plans[at.0 as int].frame == kf.1.den(),
        x.facts(entry_facts(kf.0.events@), kf.1.params@) && x.ends is None && x.port(
            kf.0.den().inputs[y.0],
            kf.0.den().items,
        ),
        x.e >= 1 && has_fact(entry_facts(kf.0.events@), starts_from_zero(x)),
        reads_row_alone(optimized_graph(d).nodes, kf.0.den(), plan_unit(d, at.0, at.1).binding, y),
        plan_unit(d, at.0, at.1).binding.inputs[y.0].index == dim_term(1) && plan_unit(
            d,
            at.0,
            at.1,
        ).binding.inputs[y.0].pin == kf.0.den().inputs[y.0].pin,
        entry_piece_found(
            d,
            at.0,
            at.1,
            restrict(
                MemAssert::Stores {
                    view: kf.0.den().inputs[y.0].view,
                    target: plan_unit(d, at.0, at.1).binding.inputs[y.0],
                },
                old_places(x),
            ),
        ),
        makes_rows(
            d,
            at.0,
            made,
            plan_unit(d, at.0, at.1).binding.inputs[y.0].node,
            kf.0.den().items,
        ),
    ensures
        links_ok(d, at.0, at.1, served_link(x)),
{
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == at.0 implies link_holds(
        served_link(x),
        mem_at(st, at.1),
        st.args,
        st.names,
    ) by {
        let r = RunAt { w, st, env, u: at.1 };
        let h = r.here(d);
        assert(st.units.len() == d.plans[st.plan as int].units.len());
        assert(r.ok(d) && runs_unit(d, st, at.1, kf.0, kf.1));
        lemma_held_at_unit((w, st, env), d, at.1, x, kf);
        lemma_facts_at(r, d, kf.0, kf.1);
        lemma_listed_fact(h.m, st.args, entry_facts(kf.0.events@), starts_from_zero(x));
        lemma_live_items(h, x, h.k.inputs[y.0]);
        assert(whole_unit(h, x, y)) by {
            reveal(reads_row_alone);
        }
        let low = |i: int| 0int;
        assert forall|i: int| 0 <= i < h.n() implies #[trigger] row_reads(h, x, y.0, i, low(i)) by {
            lemma_whole_reads(h, x, y.0, i);
        }
        assert forall|i: int| 0 <= i < h.n() implies #[trigger] older_apart(h, x, i, low(i)) by {
            lemma_whole_apart(r, d, x, y, made, i);
        }
        lemma_rows_ready(r, d, x, y, low);
        lemma_ready_linked(h, x, y, low);
        reveal(mem_at);
    }
    reveal(links_ok);
}

// ---------------------------------------------------------------- A read through a window
/// The unit reads port `y.0` as a row alone does, through a window.
spec fn slid_unit(h: Here, x: WindowReadForm, y: (int, int, int)) -> bool {
    &&& reads_row_alone(h.w.operator_graph.nodes, h.k, h.b, y) && x.port(
        h.k.inputs[y.0],
        h.b.inputs[y.0],
        h.k.items,
    )
    &&& h.b.item_group == const_term(-2) && h.b.item_index == dim_term(0) && h.b.inputs[y.0].group
        == dim_term(3)
}

/// The parts of the port that the proof reads.
proof fn lemma_slid_unit(h: Here, x: WindowReadForm, y: (int, int, int))
    requires
        slid_unit(h, x, y),
    ensures
        x.shape(h.k.inputs[y.0].view, h.k.items) && x.window >= 1 && x.f.r.pp >= 1
            && x.f.ends is None,
        h.k.inputs[y.0].members == x.count() && h.k.inputs[y.0].pin == pinned(x.f.pin()),
        h.b.inputs[y.0].index == x.position() && h.b.inputs[y.0].pin == pinned(x.f.pin()),
        h.k.items == (Affine {
            linear: scaled_param(1, x.f.token_count_param),
            words: Seq::empty(),
        }),
{
    reveal(WindowReadForm::port);
    reveal(WindowReadForm::shape);
}

/// A row that reads through a window has a member for each position from its first one up to its
/// own.
proof fn lemma_slid_reads(h: Here, x: WindowReadForm, y: (int, int, int), i: int)
    requires
        slid_unit(h, x, y) && x.held(h.m, h.args),
        0 <= i < x.f.live(h.args),
    ensures
        row_reads(h, x.f, y.0, i, x.low_of(h.m, h.args, i)),
{
    let p = y.0;
    lemma_slid_unit(h, x, y);
    assert(x.f.held(h.m, h.args)) by {
        reveal(WindowReadForm::held);
    }
    let r = lemma_window_members(h.m, h.args, x, i);
    let low = x.low_of(h.m, h.args, i);
    lemma_window_read_placed(h.m, h.args, x);
    lemma_words_there(h.m, h.args, x, i, r.0);
    assert forall|s: int| #[trigger] x.f.request_of(h.m, h.args, i, s) implies s == r.0 by {
        lemma_one_request(h.m, h.args, x.f, i, s, r.0);
    }
    assert(member_count(h.m, h.args, h.k.inputs[p], i) == r.1);
    assert forall|j: int| 0 <= j < r.1 implies ((#[trigger] member_id(
        h.m,
        h.args,
        h.names,
        h.b.inputs[p],
        i,
        j,
    )) matches Some(id) ==> h.names.contains_key(place(r.0, low + j)) && h.names[place(
        r.0,
        low + j,
    )] == id.step) by {
        lemma_window_member_key(h.m, h.args, x, i, j, low);
    }
    reveal(row_reads);
}

/// The tables of the read by position are those of the read's form.
proof fn lemma_same_tables(c: WindowedKvRead, x: WindowReadForm, v: View, items: Affine)
    requires
        c.kv.positions_per_stored_row == 1 && c.kv.readable_row_counts is None && v
            == window_read_view(c.kv, c.tables, c.window),
        x.shape(v, items),
    ensures
        old_length_cut(c.kv) == old_places(x.f),
        released_count_word(c.tables.low, 0) == table(x.low, 0, 0),
{
    lemma_shape_guards(x, v, items);
    reveal(window_read_view);
    reveal(read_guard_query_start);
    reveal(read_guard_causal);
    reveal(window_guard_causal);
    let (g0, g2) = (v.guards[0], v.guards[2]);
    assert(g0 == read_guard_query_start(c.kv) && g0 == x.f.r.request_holds_token()[0]);
    assert(g0.words[0] == (-1int, query_start_word(c.kv, 0, 3)) && g0.words[0] == (
        -1int,
        table(x.f.r.b, 0, 3),
    ));
    assert(g2 == window_guard_causal(c.kv, c.tables.low) && g2 == x.upto());
    assert(g2.words[0] == (1int, request_length_word(c.kv, 3)) && g2.words[0] == (
        1int,
        table(x.f.lens, 0, 3),
    ));
    assert(g2.words[1] == (-1int, query_start_word(c.kv, 1, 3)) && g2.words[1] == (
        -1int,
        table(x.f.r.b, 1, 3),
    ));
    assert(g2.words[2] == (-1int, released_count_word(c.tables.low, 0)) && g2.words[2] == (
        -1int,
        table(x.low, 0, 0),
    ));
    reveal(old_length_cut);
    assert(old_length_cut(c.kv).linear.terms =~= old_places(x.f).linear.terms);
    assert(old_length_cut(c.kv).linear.stride_terms =~= old_places(x.f).linear.stride_terms);
    assert(old_length_cut(c.kv).words =~= old_places(x.f).words);
}

/// The cut by member is the cut less the first page that is still listed.
proof fn lemma_member_cut(
    m: Mem,
    args: Args,
    c: SameStepKvReadSpec,
    low: ReleasedPageCounts,
    pt: Point,
)
    requires
        0 < pt.len(),
    ensures
        eval_affine(m, args, pt, old_length_cut_by_member(c, low)) == match (
            eval_affine(m, args, pt, old_length_cut(c)),
            first_page(m, args, Some(low), pt[0]),
        ) {
            (Some(v), Some(y)) => Some(v - y),
            _ => None::<int>,
        },
{
    reveal(old_length_cut_by_member);
    lemma_left_words(m, args, pt, old_length_cut(c), Some(low), -1, 0);
}

/// The first page still listed is entry `s` of the table that its word is of.
proof fn lemma_low_at(m: Mem, args: Args, low: ReleasedPageCounts, b: TableAt, s: int)
    requires
        released_count_word(low, 0) == table(b, 0, 0),
    ensures
        first_page(m, args, Some(low), s) == entry(m, args, b, s),
{
    lemma_table_at(m, args, seq![s], b, 0, 0);
}

/// Where the cut by member is not negative: at a member whose position was there before the record.
proof fn lemma_cut_at(m: Mem, args: Args, c: WindowedKvRead, x: WindowReadForm, pt: Point)
    requires
        old_length_cut(c.kv) == old_places(x.f) && released_count_word(c.tables.low, 0) == table(
            x.low,
            0,
            0,
        ),
        pt.len() == 6,
        entry(m, args, x.f.lens, pt[3]) is Some && entry(m, args, x.f.r.b, pt[3]) is Some && entry(
            m,
            args,
            x.f.r.b,
            pt[3] + 1,
        ) is Some,
        entry(m, args, x.low, pt[0]) is Some,
    ensures
        eval_affine(m, args, pt, old_length_cut_by_member(c.kv, c.tables.low)) == Some(
            entry(m, args, x.f.lens, pt[3])->Some_0 - entry(m, args, x.f.r.b, pt[3] + 1)->Some_0
                + entry(m, args, x.f.r.b, pt[3])->Some_0 - 1 - pt[1] - x.low_of(m, args, pt[0]),
        ),
{
    lemma_old_at(m, args, x.f, pt);
    lemma_member_cut(m, args, c.kv, c.tables.low, pt);
    lemma_low_at(m, args, c.tables.low, x.low, pt[0]);
}

/// The view and the case of one read through a window: one shape, and the same tables.
spec fn window_read(x: WindowReadForm, sc: WindowedKvRead, v: View, items: Affine) -> bool {
    &&& x.shape(v, items) && x.window >= 1 && x.f.r.pp >= 1 && x.f.e >= 1 && x.f.ends is None
    &&& old_length_cut(sc.kv) == old_places(x.f) && released_count_word(sc.tables.low, 0) == table(
        x.low,
        0,
        0,
    )
}

/// Position `at.2` of request `at.1` is one that row `at.0` reads and that was there before the
/// record.
spec fn older_place(m: Mem, args: Args, x: WindowReadForm, at: (int, int, int)) -> bool {
    &&& 0 <= at.0 < x.f.live(args) && x.f.request_of(m, args, at.0, at.1)
    &&& x.low_of(m, args, at.0) <= at.2 < x.f.own(m, args, at.0, at.1) - 1 - (at.0 - entry(
        m,
        args,
        x.f.r.b,
        at.1,
    )->Some_0)
}

/// Each such position has a point of the view, on the older side of the cut.
proof fn lemma_older_point(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    sc: WindowedKvRead,
    v: View,
    items: Affine,
    at: (int, int, int),
) -> (pt: Point)
    requires
        window_read(x, sc, v, items) && x.held(m, args) && older_place(m, args, x, at),
    ensures
        pt.len() == 6 && point_ok(m, args, v, pt),
        pt[0] == at.0 && pt[1] == at.2 - x.low_of(m, args, at.0) && pt[3] == at.1,
        entry(m, args, x.low, at.0) is Some,
        eval_affine(m, args, pt, old_length_cut_by_member(sc.kv, sc.tables.low)) matches Some(y)
            && y >= 0,
{
    let (i, s, z) = at;
    let low = x.low_of(m, args, i);
    assert(x.f.held(m, args)) by {
        reveal(WindowReadForm::held);
    }
    let q = lemma_window_members(m, args, x, i);
    lemma_one_request(m, args, x.f, i, s, q.0);
    lemma_words_there(m, args, x, i, s);
    lemma_window_read_has_point(m, args, x, v, items, (i, z - low, 0));
    assert(has_point(m, args, v, i, z - low, 0));
    let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, i, z - low, 0, pt);
    lemma_window_read_at(m, args, x, v, items, pt);
    lemma_one_request(m, args, x.f, i, pt[3], s);
    lemma_length(m, args, x.f, s);
    lemma_cut_at(m, args, sc, x, pt);
    pt
}

/// The name by member at a point is the key of the position that the member stands at.
proof fn lemma_name_at(
    m: Mem,
    args: Args,
    names: Names,
    x: WindowReadForm,
    t: TargetName,
    pt: Point,
)
    requires
        t.group == dim_term(3) && t.index == x.position(),
        pt.len() == 6 && entry(m, args, x.low, pt[0]) is Some,
        target_id(m, args, names, t, pt) is Some,
    ensures
        target_id(m, args, names, t, pt)->Some_0.0 == (ValueId {
            step: names[place(pt[3], x.low_of(m, args, pt[0]) + pt[1])],
            node: t.node,
        }),
{
    lemma_dims_one(args, pt, 0, 1, 3);
    lemma_dims_one(args, pt, 0, 1, 1);
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 3)]));
    lemma_table_at(m, args, pt, x.low, 0, 0);
    lemma_aff_one(m, args, pt, dims_lin(0, seq![(1, 1)]), table(x.low, 0, 0));
}

/// The older side of the read by position holds without a value that the record computes for a row
/// of its own.
proof fn lemma_position_without(
    r: RunAt,
    d: Deployment,
    made: (int, int),
    rows: u64,
    a: MemAssert,
    node: GraphNodeId,
    at: (int, StepId),
)
    requires
        r.ok(d),
        r.here(d).k.items == (Affine { linear: scaled_param(1, rows), words: Seq::empty() }),
        r.here(d).b.item_group == const_term(-2) && r.here(d).b.item_index == dim_term(0),
        entry_piece_found(d, r.st.plan, r.u, a),
        makes_rows(d, r.st.plan, made, node, r.here(d).k.items),
        0 <= at.0 < r.here(d).n() && step_of(r.here(d), at.0) == Some(at.1),
    ensures
        holds(
            r.w.codecs,
            r.here(d).m,
            r.st.args,
            r.st.names,
            a,
            r.env.remove(ValueId { step: at.1, node }),
        ),
{
    lemma_makes_row(r, d, made, node, rows, at.0, at.1);
    lemma_named_before(r, d, a, ValueId { step: at.1, node }, made.0);
}

/// So does the same side of the read by member, at any memory where the three facts hold.
proof fn lemma_member_side(
    h: ReadContext,
    m: Mem,
    sc: WindowedKvRead,
    t: TargetName,
    tx: TargetName,
)
    requires
        sc.args_ok(h.args) && forall|k: int|
            0 <= k < 3 ==> int_fact_holds(m, h.args, #[trigger] sc.facts()[k]),
        window_names_match(sc.tables.low, t, tx),
        holds(h.cx, m, h.args, h.names, sc.by_position(tx, false), h.env),
    ensures
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            restrict(
                MemAssert::Stores {
                    view: window_read_view(sc.kv, sc.tables, sc.window),
                    target: t,
                },
                old_length_cut_by_member(sc.kv, sc.tables.low),
            ),
            h.env,
        ),
{
    hide(holds);
    assert(int_fact_holds(m, h.args, sc.facts()[0]) && int_fact_holds(m, h.args, sc.facts()[1])
        && int_fact_holds(m, h.args, sc.facts()[2]));
    lemma_by_position(h, m, sc, (t, tx), false);
}

/// Where that side holds without the value `id`, an older position has another step than `id`'s.
proof fn lemma_older_other(
    h: ReadContext,
    m: Mem,
    x: WindowReadForm,
    sc: WindowedKvRead,
    port: (View, Affine, TargetName),
    at: (int, int, int),
    id: ValueId,
)
    requires
        window_read(x, sc, port.0, port.1) && x.held(m, h.args) && older_place(m, h.args, x, at),
        port.2.group == dim_term(3) && port.2.index == x.position() && id.node == port.2.node,
        holds(
            h.cx,
            m,
            h.args,
            h.names,
            restrict(
                MemAssert::Stores { view: port.0, target: port.2 },
                old_length_cut_by_member(sc.kv, sc.tables.low),
            ),
            h.env,
        ),
        !h.env.contains_key(id),
    ensures
        id.step != h.names[place(at.1, at.2)],
{
    let (v, items, t) = port;
    let pt = lemma_older_point(m, h.args, x, sc, v, items, at);
    lemma_point_of_another(h, m, v, t, old_length_cut_by_member(sc.kv, sc.tables.low), pt, id);
    lemma_name_at(m, h.args, h.names, x, t, pt);
}

/// One older position and one row of the record: the position's step is not the row's.
proof fn lemma_older_step(
    r: RunAt,
    d: Deployment,
    x: WindowReadForm,
    y: (int, int, int),
    made: (int, int),
    c: (WindowedKvRead, TargetName),
    z: ((int, int, int), int),
)
    requires
        r.ok(d) && slid_unit(r.here(d), x, y),
        r.here(d).b.inputs[y.0].index == x.position() && x.held(r.here(d).m, r.st.args),
        window_read(x, c.0, r.here(d).k.inputs[y.0].view, r.here(d).k.items),
        r.here(d).k.items == (Affine {
            linear: scaled_param(1, x.f.token_count_param),
            words: Seq::empty(),
        }),
        c.0.args_ok(r.st.args) && forall|k: int|
            0 <= k < 3 ==> int_fact_holds(r.here(d).m, r.st.args, #[trigger] c.0.facts()[k]),
        r.here(d).k.inputs[y.0].view == window_read_view(c.0.kv, c.0.tables, c.0.window),
        window_names_match(c.0.tables.low, r.here(d).b.inputs[y.0], c.1),
        entry_piece_found(d, r.st.plan, r.u, c.0.by_position(c.1, false)),
        makes_rows(d, r.st.plan, made, r.here(d).b.inputs[y.0].node, r.here(d).k.items),
        older_place(r.here(d).m, r.st.args, x, z.0),
        0 <= z.1 < r.here(d).n(),
    ensures
        step_of(r.here(d), z.1) != Some(r.st.names[place(z.0.1, z.0.2)]),
{
    let (at, i2) = z;
    let step = r.st.names[place(at.1, at.2)];
    if step_of(r.here(d), i2) == Some(step) {
        let (m, t) = (r.here(d).m, r.here(d).b.inputs[y.0]);
        let id = ValueId { step, node: t.node };
        let h = ReadContext {
            cx: r.w.codecs,
            args: r.st.args,
            names: r.st.names,
            env: r.env.remove(id),
        };
        lemma_position_without(
            r,
            d,
            made,
            x.f.token_count_param,
            c.0.by_position(c.1, false),
            t.node,
            (i2, step),
        );
        lemma_member_side(h, m, c.0, t, c.1);
        lemma_older_other(
            h,
            m,
            x,
            c.0,
            (r.here(d).k.inputs[y.0].view, r.here(d).k.items, t),
            at,
            id,
        );
    }
}

/// At its older positions stands no step of the record.
proof fn lemma_slid_apart(
    r: RunAt,
    d: Deployment,
    x: WindowReadForm,
    y: (int, int, int),
    made: (int, int),
    c: (WindowedKvRead, TargetName),
    i: int,
)
    requires
        r.ok(d) && slid_unit(r.here(d), x, y),
        x.held(r.here(d).m, r.st.args) && x.f.e >= 1,
        c.0.args_ok(r.st.args) && forall|k: int|
            0 <= k < 3 ==> int_fact_holds(r.here(d).m, r.st.args, #[trigger] c.0.facts()[k]),
        c.0.kv.positions_per_stored_row == 1 && c.0.kv.readable_row_counts is None && r.here(
            d,
        ).k.inputs[y.0].view == window_read_view(c.0.kv, c.0.tables, c.0.window),
        window_names_match(c.0.tables.low, r.here(d).b.inputs[y.0], c.1),
        entry_piece_found(d, r.st.plan, r.u, c.0.by_position(c.1, false)),
        makes_rows(d, r.st.plan, made, r.here(d).b.inputs[y.0].node, r.here(d).k.items),
        0 <= i < r.here(d).n() && r.here(d).n() == x.f.live(r.st.args),
    ensures
        older_apart(r.here(d), x.f, i, x.low_of(r.here(d).m, r.st.args, i)),
{
    let h = r.here(d);
    lemma_slid_unit(h, x, y);
    lemma_same_tables(c.0, x, h.k.inputs[y.0].view, h.k.items);
    assert forall|s: int, z: int, i2: int|
        #![trigger h.names.contains_key(place(s, z)), step_of(h, i2)]
        x.f.request_of(h.m, h.args, i, s) && x.low_of(h.m, h.args, i) <= z < x.f.own(
            h.m,
            h.args,
            i,
            s,
        ) - 1 - (i - entry(h.m, h.args, x.f.r.b, s)->Some_0) && h.names.contains_key(place(s, z))
            && 0 <= i2 < h.n() implies step_of(h, i2) != Some(h.names[place(s, z)]) by {
        lemma_older_step(r, d, x, y, made, c, ((i, s, z), i2));
    }
    reveal(older_apart);
}

/// See `values_alone::lemma_alone_slid`.
pub(crate) proof fn lemma_window(
    d: Deployment,
    at: (nat, int),
    x: WindowReadForm,
    y: (int, int, int),
    made: (int, int),
    kf: (ContractData, FrameData),
    c: (WindowedKvRead, TargetName),
)
    requires
        reaching_defs_int_ok(d),
        0 <= at.1 < d.plans[at.0 as int].units.len(),
        contract_of(d, at.0, at.1) == kf.0.den() && kf.0.events@.len() > 0
            && d.plans[at.0 as int].frame == kf.1.den(),
        x.facts(entry_facts(kf.0.events@), kf.1.params@) && x.port(
            kf.0.den().inputs[y.0],
            plan_unit(d, at.0, at.1).binding.inputs[y.0],
            kf.0.den().items,
        ),
        reads_row_alone(optimized_graph(d).nodes, kf.0.den(), plan_unit(d, at.0, at.1).binding, y),
        x.f.e >= 1 && has_fact(entry_facts(kf.0.events@), starts_from_zero(x.f)),
        forall|i: int|
            0 <= i < 3 ==> has_fact(entry_facts(kf.0.events@), #[trigger] c.0.facts()[i]),
        forall|args: Args| #[trigger] params_in(args, kf.1.params@) ==> c.0.args_ok(args),
        c.0.kv.positions_per_stored_row == 1 && c.0.kv.readable_row_counts is None
            && kf.0.den().inputs[y.0].view == window_read_view(c.0.kv, c.0.tables, c.0.window),
        window_names_match(c.0.tables.low, plan_unit(d, at.0, at.1).binding.inputs[y.0], c.1),
        entry_piece_found(d, at.0, at.1, c.0.by_position(c.1, false)),
        makes_rows(
            d,
            at.0,
            made,
            plan_unit(d, at.0, at.1).binding.inputs[y.0].node,
            kf.0.den().items,
        ),
    ensures
        links_ok(d, at.0, at.1, served_link(x.f)),
{
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == at.0 implies link_holds(
        served_link(x.f),
        mem_at(st, at.1),
        st.args,
        st.names,
    ) by {
        let r = RunAt { w, st, env, u: at.1 };
        let h = r.here(d);
        let pre = entry_facts(kf.0.events@);
        assert(st.units.len() == d.plans[st.plan as int].units.len());
        assert(r.ok(d) && runs_unit(d, st, at.1, kf.0, kf.1));
        lemma_window_held_at_unit((w, st, env), d, at.1, x, kf);
        lemma_facts_at(r, d, kf.0, kf.1);
        lemma_listed_fact(h.m, st.args, pre, starts_from_zero(x.f));
        assert forall|k: int| 0 <= k < 3 implies int_fact_holds(
            h.m,
            st.args,
            #[trigger] c.0.facts()[k],
        ) by {
            lemma_listed_fact(h.m, st.args, pre, c.0.facts()[k]);
        }
        assert(x.f.held(h.m, st.args)) by {
            reveal(WindowReadForm::held);
        }
        assert(slid_unit(h, x, y)) by {
            reveal(reads_row_alone);
        }
        lemma_slid_unit(h, x, y);
        assert(h.n() == x.f.live(st.args)) by {
            lemma_held_params(h.m, h.args, x.f);
            lemma_param_at(h.args, Seq::empty(), 1, x.f.token_count_param as nat);
            lemma_no_words(h.m, h.args, Seq::empty(), scaled_param(1, x.f.token_count_param));
        }
        let low = |i: int| x.low_of(h.m, h.args, i);
        assert forall|i: int| 0 <= i < h.n() implies #[trigger] row_reads(
            h,
            x.f,
            y.0,
            i,
            low(i),
        ) by {
            lemma_slid_reads(h, x, y, i);
        }
        assert forall|i: int| 0 <= i < h.n() implies #[trigger] older_apart(h, x.f, i, low(i)) by {
            lemma_slid_apart(r, d, x, y, made, c, i);
        }
        lemma_rows_ready(r, d, x.f, y, low);
        lemma_ready_linked(h, x.f, y, low);
        reveal(mem_at);
    }
    reveal(links_ok);
}

} // verus!
