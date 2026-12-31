//! **Which place of its request a token row is, said by the row's query.**
//!
//! Attention over a whole group of positions (a picture) reads the same members at every place of
//! the group. Then no member is the row's own step, the last member of a row says nothing
//! (`own_name`), and a record that exchanges the names of two places of one picture passes the
//! run's rule on that read. So the plan names one port more by place: the row's QUERY, which
//! attention reads at the row's own step, is named by the request and the position that two tables
//! hold for the row (`row_table`), while the item stays `(-2, t)`.
//!
//! - **The names** (`lemma_query_named`): the query's one member is the item's own step
//!   (`execution::kernel_contract::members_exact`). So the step that `(-2, t)` names is the one
//!   that `(request, position)` names.
//! - **The values** (`lemma_other_name`): what is stored under the first name is stored under the
//!   second.
//! - **The place** (`lemma_place_served`): four integer facts say that the two tables hold the
//!   row's request and its position there (`place_facts`). With them the link is `served_link`, the
//!   one of a read that ends at the row itself, and the read of the pool is checked as every read
//!   with that link.
//!
//! **Why this is no circle.** The rule on names is a premise of every record
//! (`execution::plan_verifier::invocation_names_ok`) and speaks of names alone: it says of the
//! query's port that its member is the item's step, whatever is stored. Only from that does it
//! follow that the query's value, stored under `(-2, t)`, is found under the port's name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use crate::own_name::*;
#[cfg(verus_keep_ghost)]
use crate::reach_values::{
    lemma_events_ran, lemma_stores_at_point, link_at, link_holds, links_ok, mem_at, ReadContext,
};
use crate::reach_values::NameLink;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_points::*;
use coral_plan_units::unit_sound::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry; // `paged_read` has another one
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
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

/// The two tables that hold a token row's request and its position there.
#[derive(Clone, Copy)]
pub struct PlaceTables {
    /// The request of row `t`.
    pub req: TableAt,
    /// The position of row `t` in its request.
    pub pos: TableAt,
}

/// The entry of table `b` for the row, as a term without a pin.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn row_table(b: TableAt) -> Affine {
    Affine { linear: lin_c(0), words: seq![(1int, table(b, 0, 0))] }
}

/// The two names of a token row: `(-2, t)`, and the request and the position that its two tables
/// hold.
// verus-lint: allow(no-new-open-spec): the link, compared whole
#[verifier::opaque]
pub open spec fn place_link(rows: u64, w: PlaceTables) -> NameLink {
    NameLink {
        bounds: seq![scaled_param(1, rows)],
        guards: Seq::empty(),
        from: (const_term(-2), dim_term(0)),
        to: (row_table(w.req), row_table(w.pos)),
    }
}

/// The unit's items are the token rows, `(-2, t)`; port `p` has one member, named by the row's
/// request and position; and argument `a` of body node `bi` reads that port over a window that
/// starts at the item's own step.
#[verifier::opaque]
pub open spec fn reads_query(
    ns: IMap<GraphNodeId, GraphNode>,
    k: KernelContract,
    b: Binding,
    rows: u64,
    w: PlaceTables,
    at: (int, int, int),
) -> bool {
    let (p, bi, a) = at;
    &&& b.item_group == const_term(-2) && b.item_index == dim_term(0) && k.items == (Affine {
        linear: scaled_param(1, rows),
        words: Seq::empty(),
    })
    &&& 0 <= p < k.inputs.len() && k.inputs[p].members == const_term(1)
        && k.inputs[p].pin.get() is None
    &&& b.inputs[p].group == row_table(w.req) && b.inputs[p].index == row_table(w.pos)
        && b.inputs[p].pin.get() is None
    &&& 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() && k.body[bi].args[a]
        == Operand::Input(p as nat)
    &&& from_own_step(ns[b.body_nodes[bi]].inputs[a].window)
}

// ---------------------------------------------------------------- The names
/// A term with one word, its coefficient an argument of its own: a caller's constant stays one.
proof fn lemma_one_word(m: Mem, args: Args, pt: Point, l: Linear, k: int, w: Word)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![(k, w)] }) == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, w),
        ) {
            (Some(a), Some(y)) => Some(a + k * y),
            _ => None::<int>,
        },
{
    reveal_with_fuel(sum_words, 2);
    assert(seq![(k, w)][0] == (k, w));
}

/// A term with three words, the outer two with one coefficient.
proof fn lemma_three_words(
    m: Mem,
    args: Args,
    pt: Point,
    l: Linear,
    ws: (Word, Word, Word),
    k: int,
    n: int,
)
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![(n, ws.0), (k, ws.1), (n, ws.2)] })
            == match (
            eval_linear(args, pt, l),
            word_value(m, args, pt, ws.0),
            word_value(m, args, pt, ws.1),
            word_value(m, args, pt, ws.2),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y3)) => Some(a + n * y1 + k * y2 + n * y3),
            _ => None::<int>,
        },
{
    let xs = seq![(n, ws.0), (k, ws.1), (n, ws.2)];
    reveal_with_fuel(sum_words, 4);
    assert(xs[0] == (n, ws.0) && xs[1] == (k, ws.1) && xs[2] == (n, ws.2));
}

/// A row's table entry, at any point of the row.
proof fn lemma_row_table(m: Mem, args: Args, pt: Point, b: TableAt)
    requires
        0 < pt.len(),
    ensures
        eval_affine(m, args, pt, row_table(b)) == coral_plan_units::paged_read::entry(
            m,
            args,
            b,
            pt[0],
        ),
{
    lemma_const_at(args, pt, 0);
    lemma_table_at(m, args, pt, b, 0, 0);
    lemma_one_word(m, args, pt, lin_c(0), 1, table(b, 0, 0));
}

/// A parameter's term is the same at every point.
proof fn lemma_param_same(args: Args, p1: Point, p2: Point, s: u64)
    ensures
        eval_linear(args, p1, scaled_param(1, s)) == eval_linear(args, p2, scaled_param(1, s)),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// **The two names of row `t` are of one step**: the query's one member is the item's own step.
pub proof fn lemma_query_named(h: Here, rows: u64, w: PlaceTables, at: (int, int, int), t: int)
    requires
        reads_query(h.w.operator_graph.nodes, h.k, h.b, rows, w, at),
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2),
    ensures
        link_at(place_link(rows, w), h.m, h.args, h.names, seq![t]),
        h.names.contains_key(ItemKey { group: -2, index: t }),
{
    reveal(reads_query);
    let (m, args, (p, bi, a), pt, q) = (h.m, h.args, at, seq![t], seq![t, 0int]);
    assert(member_count(m, args, h.k.inputs[p], t) == 1) by {
        lemma_const_at(args, pt, 1);
        lemma_no_words(m, args, pt, lin_c(1));
    }
    lemma_last_member(h, t, at);
    lemma_item_key(m, args, t);
    assert(member_id(m, args, h.names, h.b.inputs[p], t, 0) matches Some(id) && Some(id.step)
        == item_step(m, args, h.names, h.b, t));
    lemma_row_table(m, args, pt, w.req);
    lemma_row_table(m, args, pt, w.pos);
    lemma_row_table(m, args, q, w.req);
    lemma_row_table(m, args, q, w.pos);
    reveal(place_link);
    reveal(link_at);
}

/// **Two exchanged places are refused.** Where the names `(-2, t1)` and `(-2, t2)` are exchanged
/// against the places that the tables give the two rows, and the places are of two steps, the rule
/// on names fails at the query, though every member of the group's read may be right.
pub proof fn lemma_exchanged(
    h: Here,
    rows: u64,
    w: PlaceTables,
    at: (int, int, int),
    ts: (int, int),
    ks: (ItemKey, ItemKey),
)
    requires
        reads_query(h.w.operator_graph.nodes, h.k, h.b, rows, w, at),
        coral_plan_units::paged_read::entry(h.m, h.args, w.req, ts.0) == Some(ks.0.group)
            && coral_plan_units::paged_read::entry(h.m, h.args, w.pos, ts.0) == Some(ks.0.index),
        h.names[(ItemKey { group: -2, index: ts.0 })] == h.names[ks.1] && h.names[(ItemKey {
            group: -2,
            index: ts.1,
        })] == h.names[ks.0],
        h.names[ks.0] != h.names[ks.1],
    ensures
        !members_exact(h.w, h.k, h.b, h.args, h.names, h.m, ts.0, at.1, at.2),
{
    if members_exact(h.w, h.k, h.b, h.args, h.names, h.m, ts.0, at.1, at.2) {
        let pt = seq![ts.0];
        lemma_query_named(h, rows, w, at, ts.0);
        lemma_item_key(h.m, h.args, ts.0);
        lemma_row_table(h.m, h.args, pt, w.req);
        lemma_row_table(h.m, h.args, pt, w.pos);
        reveal(place_link);
        reveal(link_at);
        assert(h.names[ks.0] == h.names[ItemKey { group: -2, index: ts.0 }]);
    }
}

/// The link holds at a memory where the rule on names holds of every item.
pub proof fn lemma_query_linked(h: Here, rows: u64, w: PlaceTables, at: (int, int, int))
    requires
        reads_query(h.w.operator_graph.nodes, h.k, h.b, rows, w, at),
        forall|t: int|
            0 <= t < h.n() ==> #[trigger] members_exact(
                h.w,
                h.k,
                h.b,
                h.args,
                h.names,
                h.m,
                t,
                at.1,
                at.2,
            ),
    ensures
        link_holds(place_link(rows, w), h.m, h.args, h.names),
{
    let l = place_link(rows, w);
    assert forall|pt: Point| #[trigger]
        in_box(h.args, pt, l.bounds.len(), l.bounds) && guards_hold(
            h.m,
            h.args,
            pt,
            l.guards,
        ) implies link_at(l, h.m, h.args, h.names, pt) by {
        assert(l.bounds.len() == 1 && l.bounds[0] == scaled_param(1, rows)) by {
            reveal(place_link);
        }
        assert(eval_linear(h.args, pt, l.bounds[0]) is Some);
        lemma_param_same(h.args, pt, Seq::empty(), rows);
        lemma_no_words(h.m, h.args, Seq::empty(), scaled_param(1, rows));
        assert(h.k.items == (Affine { linear: scaled_param(1, rows), words: Seq::empty() })) by {
            reveal(reads_query);
        }
        assert(0 <= pt[0] < h.n());
        assert(members_exact(h.w, h.k, h.b, h.args, h.names, h.m, pt[0], at.1, at.2));
        lemma_query_named(h, rows, w, at, pt[0]);
        assert(pt =~= seq![pt[0]]);
    }
    reveal(link_holds);
}

// ---------------------------------------------------------------- The values
/// The target `t`, named by the row's request and position.
// verus-lint: allow(no-new-open-spec): one record with two fields changed
pub open spec fn by_place(t: TargetName, w: PlaceTables) -> TargetName {
    TargetName { group: row_table(w.req), index: row_table(w.pos), ..t }
}

/// **What is stored for each token row under `(-2, t)` is stored under its request and position.**
pub proof fn lemma_other_name(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    of: (View, TargetName),
    by: (u64, PlaceTables),
)
    requires
        link_holds(place_link(by.0, by.1), m, args, names),
        of.0.rank >= 1 && of.0.bounds.len() >= 1 && of.0.bounds[0] == scaled_param(1, by.0),
        of.1.group == const_term(-2) && of.1.index == dim_term(0),
        holds(cx, m, args, names, MemAssert::Stores { view: of.0, target: of.1 }, env),
    ensures
        holds(
            cx,
            m,
            args,
            names,
            MemAssert::Stores { view: of.0, target: by_place(of.1, by.1) },
            env,
        ),
{
    let ((v, t), (rows, w), l) = (of, by, place_link(by.0, by.1));
    assert(l.bounds =~= seq![scaled_param(1, rows)] && l.guards.len() == 0) by {
        reveal(place_link);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies guards_defined(
        m,
        args,
        pt,
        v.guards,
    ) && (guards_hold(m, args, pt, v.guards) ==> stores_at(
        cx,
        m,
        args,
        names,
        v,
        by_place(t, w),
        env,
        pt,
    )) by {
        lemma_stores_at_point(ReadContext { cx, args, names, env }, m, v, t, pt);
        if guards_hold(m, args, pt, v.guards) {
            let q = seq![pt[0]];
            assert(eval_linear(args, pt, v.bounds[0]) is Some);
            lemma_param_same(args, pt, q, rows);
            assert(in_box(args, q, l.bounds.len(), l.bounds));
            assert(link_at(l, m, args, names, q)) by {
                reveal(link_holds);
            }
            lemma_row_key(m, args, pt);
            lemma_item_key(m, args, pt[0]);
            lemma_row_table(m, args, pt, w.req);
            lemma_row_table(m, args, pt, w.pos);
            lemma_row_table(m, args, q, w.req);
            lemma_row_table(m, args, q, w.pos);
            assert(target_id(m, args, names, by_place(t, w), pt) == target_id(
                m,
                args,
                names,
                t,
                pt,
            )) by {
                reveal(place_link);
                reveal(link_at);
            }
        }
    }
}

/// The key of a row, at any point of it: `(-2, t)`.
proof fn lemma_row_key(m: Mem, args: Args, pt: Point)
    requires
        0 < pt.len(),
    ensures
        eval_affine(m, args, pt, const_term(-2)) == Some(-2int),
        eval_affine(m, args, pt, dim_term(0)) == Some(pt[0]),
{
    lemma_const_at(args, pt, -2);
    lemma_dims_one(args, pt, 0, 1, 0);
    lemma_no_words(m, args, pt, lin_c(-2));
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 0)]));
}

// ---------------------------------------------------------------- The place
/// `c >= 0` at each point `(t, s)` where request `s` of the read `x` holds row `t`.
// verus-lint: allow(no-new-open-spec): a constant fact, compared whole
pub open spec fn place_fact(x: ReadForm, c: Affine) -> MemAssert {
    MemAssert::AllHold {
        rank: 2,
        bounds: served_link(x).bounds,
        guards: served_link(x).guards,
        conclusion: c,
    }
}

/// `k` times `s` and `n` times the row's request word: with 1 and -1, or -1 and 1, what the one
/// lacks to the other.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn off_request(w: PlaceTables, k: int, n: int) -> Affine {
    Affine { linear: dims_lin(0, seq![(k, 1)]), words: seq![(n, table(w.req, 0, 0))] }
}

/// `k (t + len[s]) + n (pos[t] + T[s+1])`: with 1 and -1, or -1 and 1, what the row's position word
/// lacks to `t + len[s] - T[s+1]`, or that to the word.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn off_position(x: ReadForm, w: PlaceTables, k: int, n: int) -> Affine {
    Affine {
        linear: dims_lin(0, seq![(k, 0)]),
        words: seq![(n, table(w.pos, 0, 0)), (k, table(x.lens, 0, 1)), (n, table(x.r.b, 1, 1))],
    }
}

/// **The integer facts**, at memory `m`: where request `s` holds row `t`, the row's two words are
/// `s` and the row's position there. They read tables and no name.
#[verifier::opaque]
pub open spec fn place_facts(m: Mem, args: Args, x: ReadForm, w: PlaceTables) -> bool {
    &&& fact_holds(m, args, place_fact(x, off_request(w, 1, -1))) && fact_holds(
        m,
        args,
        place_fact(x, off_request(w, -1, 1)),
    )
    &&& fact_holds(m, args, place_fact(x, off_position(x, w, 1, -1))) && fact_holds(
        m,
        args,
        place_fact(x, off_position(x, w, -1, 1)),
    )
}

/// The value of `off_request`, by the entry of its table.
proof fn lemma_off_request(m: Mem, args: Args, w: PlaceTables, pt: Point, k: int, n: int)
    requires
        pt.len() == 2,
    ensures
        eval_affine(m, args, pt, off_request(w, k, n)) == match coral_plan_units::paged_read::entry(
            m,
            args,
            w.req,
            pt[0],
        ) {
            Some(y) => Some(k * pt[1] + n * y),
            None => None::<int>,
        },
{
    lemma_dims_one(args, pt, 0, k, 1);
    lemma_table_at(m, args, pt, w.req, 0, 0);
    lemma_one_word(m, args, pt, dims_lin(0, seq![(k, 1)]), n, table(w.req, 0, 0));
}

/// Where the facts hold, the row's request word lacks nothing to the request, nor that to the word.
proof fn lemma_request_facts(m: Mem, args: Args, x: ReadForm, w: PlaceTables, pt: Point)
    requires
        place_facts(m, args, x, w) && pt.len() == 2,
        in_box(args, pt, 2, served_link(x).bounds) && guards_hold(
            m,
            args,
            pt,
            served_link(x).guards,
        ),
    ensures
        eval_affine(m, args, pt, off_request(w, 1, -1)) matches Some(v) && v >= 0,
        eval_affine(m, args, pt, off_request(w, -1, 1)) matches Some(v) && v >= 0,
{
    reveal(place_facts);
    lemma_all_hold(m, args, place_fact(x, off_request(w, 1, -1)), pt);
    lemma_all_hold(m, args, place_fact(x, off_request(w, -1, 1)), pt);
}

/// Where the facts hold, the row's request word is the request.
proof fn lemma_place_request(m: Mem, args: Args, x: ReadForm, w: PlaceTables, pt: Point)
    requires
        place_facts(m, args, x, w) && pt.len() == 2,
        in_box(args, pt, 2, served_link(x).bounds) && guards_hold(
            m,
            args,
            pt,
            served_link(x).guards,
        ),
    ensures
        coral_plan_units::paged_read::entry(m, args, w.req, pt[0]) == Some(pt[1]),
{
    lemma_request_facts(m, args, x, w, pt);
    lemma_off_request(m, args, w, pt, 1, -1);
    lemma_off_request(m, args, w, pt, -1, 1);
}

/// The value of `off_position`, by the entries of its three tables.
proof fn lemma_off_position(
    m: Mem,
    args: Args,
    x: ReadForm,
    w: PlaceTables,
    pt: Point,
    k: int,
    n: int,
)
    requires
        pt.len() == 2,
    ensures
        eval_affine(m, args, pt, off_position(x, w, k, n)) == match (
            coral_plan_units::paged_read::entry(m, args, w.pos, pt[0]),
            coral_plan_units::paged_read::entry(m, args, x.lens, pt[1]),
            coral_plan_units::paged_read::entry(m, args, x.r.b, pt[1] + 1),
        ) {
            (Some(y), Some(l), Some(z)) => Some(k * pt[0] + n * y + k * l + n * z),
            _ => None::<int>,
        },
{
    let ws = (table(w.pos, 0, 0), table(x.lens, 0, 1), table(x.r.b, 1, 1));
    lemma_dims_one(args, pt, 0, k, 0);
    lemma_table_at(m, args, pt, w.pos, 0, 0);
    lemma_table_at(m, args, pt, x.lens, 0, 1);
    lemma_table_at(m, args, pt, x.r.b, 1, 1);
    lemma_three_words(m, args, pt, dims_lin(0, seq![(k, 0)]), ws, k, n);
}

/// Where the facts hold, the row's position word lacks nothing to the row's position in the
/// request, nor that to the word.
proof fn lemma_position_facts(m: Mem, args: Args, x: ReadForm, w: PlaceTables, pt: Point)
    requires
        place_facts(m, args, x, w) && pt.len() == 2,
        in_box(args, pt, 2, served_link(x).bounds) && guards_hold(
            m,
            args,
            pt,
            served_link(x).guards,
        ),
    ensures
        eval_affine(m, args, pt, off_position(x, w, 1, -1)) matches Some(v) && v >= 0,
        eval_affine(m, args, pt, off_position(x, w, -1, 1)) matches Some(v) && v >= 0,
{
    reveal(place_facts);
    lemma_all_hold(m, args, place_fact(x, off_position(x, w, 1, -1)), pt);
    lemma_all_hold(m, args, place_fact(x, off_position(x, w, -1, 1)), pt);
}

/// So the word is that position.
proof fn lemma_position_word(m: Mem, args: Args, x: ReadForm, w: PlaceTables, pt: Point)
    requires
        x.held(m, args) && pt.len() == 2 && 0 <= pt[1] < x.requests(args),
        eval_affine(m, args, pt, off_position(x, w, 1, -1)) matches Some(v) && v >= 0,
        eval_affine(m, args, pt, off_position(x, w, -1, 1)) matches Some(v) && v >= 0,
    ensures
        coral_plan_units::paged_read::entry(m, args, w.pos, pt[0]) == Some(
            x.own(m, args, pt[0], pt[1]) - 1,
        ),
{
    lemma_off_position(m, args, x, w, pt, 1, -1);
    lemma_off_position(m, args, x, w, pt, -1, 1);
    lemma_length(m, args, x, pt[1]);
}

/// Where the facts hold, the row's position word is the row's position in the request.
proof fn lemma_place_position(m: Mem, args: Args, x: ReadForm, w: PlaceTables, pt: Point)
    requires
        place_facts(m, args, x, w) && x.held(m, args) && pt.len() == 2 && 0 <= pt[1] < x.requests(
            args,
        ),
        in_box(args, pt, 2, served_link(x).bounds) && guards_hold(
            m,
            args,
            pt,
            served_link(x).guards,
        ),
    ensures
        coral_plan_units::paged_read::entry(m, args, w.pos, pt[0]) == Some(
            x.own(m, args, pt[0], pt[1]) - 1,
        ),
{
    lemma_position_facts(m, args, x, w, pt);
    lemma_position_word(m, args, x, w, pt);
}

/// **With the facts, the link of the two tables is the link that a read of the pool goes by.**
pub proof fn lemma_place_served(m: Mem, args: Args, names: Names, x: ReadForm, w: PlaceTables)
    requires
        x.held(m, args) && place_facts(m, args, x, w),
        link_holds(place_link(x.token_count_param, w), m, args, names),
    ensures
        link_holds(served_link(x), m, args, names),
{
    let (l, l1) = (served_link(x), place_link(x.token_count_param, w));
    assert(l.bounds.len() == 2 && l.bounds[0] == scaled_param(1, x.token_count_param) && l.from == (
        const_term(-2),
        dim_term(0),
    ) && l.to.0 == dim_term(1)) by {
        reveal(served_link);
    }
    assert(l1.bounds =~= seq![scaled_param(1, x.token_count_param)] && l1.guards.len() == 0) by {
        reveal(place_link);
    }
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, l.bounds.len(), l.bounds) && guards_hold(
            m,
            args,
            pt,
            l.guards,
        ) implies link_at(l, m, args, names, pt) by {
        let q = seq![pt[0]];
        lemma_link_request(m, args, x, pt);
        lemma_link_keys(m, args, x, pt);
        lemma_place_request(m, args, x, w, pt);
        lemma_place_position(m, args, x, w, pt);
        assert(eval_linear(args, pt, l.bounds[0]) is Some);
        lemma_param_same(args, pt, q, x.token_count_param);
        assert(in_box(args, q, l1.bounds.len(), l1.bounds));
        assert(link_at(l1, m, args, names, q)) by {
            reveal(link_holds);
        }
        lemma_item_key(m, args, pt[0]);
        lemma_row_table(m, args, q, w.req);
        lemma_row_table(m, args, q, w.pos);
        reveal(place_link);
        reveal(link_at);
    }
    reveal(link_holds);
}

// ---------------------------------------------------------------- At a unit of every record
/// The four facts are among `pre`.
#[verifier::opaque]
pub open spec fn place_stated(x: ReadForm, w: PlaceTables, pre: Seq<AssertData>) -> bool {
    &&& has_fact(pre, place_fact(x, off_request(w, 1, -1))) && has_fact(
        pre,
        place_fact(x, off_request(w, -1, 1)),
    )
    &&& has_fact(pre, place_fact(x, off_position(x, w, 1, -1))) && has_fact(
        pre,
        place_fact(x, off_position(x, w, -1, 1)),
    )
}

/// The facts hold where a unit that states them starts, in every run the rule of values admits.
proof fn lemma_facts_at_unit(
    r: (EvaluationContext, PlanInvocation, Env),
    d: Deployment,
    u: int,
    xw: (ReadForm, PlaceTables),
    k: ContractData,
)
    requires
        reach_premises(d, r.0, r.1, r.2) && reaching_defs_int_ok(d),
        0 <= u < r.1.units.len() && contract_of(d, r.1.plan, u) == k.den() && k.events@.len() > 0,
        place_stated(xw.0, xw.1, entry_facts(k.events@)),
    ensures
        place_facts(entry(r.1.units[u]), r.1.args, xw.0, xw.1),
{
    let ((w, st, env), (x, y)) = (r, xw);
    lemma_events_ran(w, d, st, env);
    let (e, pre) = (k.events@[0], entry_facts(k.events@));
    assert(contract_of(d, st.plan, u).events[0] == e.den() && contract_of(
        d,
        st.plan,
        u,
    ).events.len() == k.events@.len()) by {
        reveal(ContractData::den);
    }
    assert(e.den().int_pre =~= asserts_den(pre)) by {
        reveal(EventData::den);
    }
    assert(ints_hold(e.den().int_pre, st.units[u].events[0].m0, st.args));
    let m = entry(st.units[u]);
    reveal(place_stated);
    lemma_listed_fact(m, st.args, pre, place_fact(x, off_request(y, 1, -1)));
    lemma_listed_fact(m, st.args, pre, place_fact(x, off_request(y, -1, 1)));
    lemma_listed_fact(m, st.args, pre, place_fact(x, off_position(x, y, 1, -1)));
    lemma_listed_fact(m, st.args, pre, place_fact(x, off_position(x, y, -1, 1)));
    reveal(place_facts);
}

/// **The two links hold at an attention unit of every record of the plan**: the query's, by the
/// rule on names; and the pool's, by the integer facts too.
pub proof fn lemma_place_links(
    d: Deployment,
    q: nat,
    u: int,
    xw: (ReadForm, PlaceTables),
    at: (int, int, int),
    kf: (ContractData, FrameData),
)
    requires
        reaching_defs_int_ok(d),
        0 <= u < d.plans[q as int].units.len(),
        contract_of(d, q, u) == kf.0.den() && kf.0.events@.len() > 0,
        d.plans[q as int].frame == kf.1.den(),
        xw.0.facts(entry_facts(kf.0.events@), kf.1.params@) && place_stated(
            xw.0,
            xw.1,
            entry_facts(kf.0.events@),
        ),
        reads_query(
            optimized_graph(d).nodes,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            xw.0.token_count_param,
            xw.1,
            at,
        ),
    ensures
        links_ok(d, q, u, place_link(xw.0.token_count_param, xw.1)) && links_ok(
            d,
            q,
            u,
            served_link(xw.0),
        ),
{
    let (x, y) = xw;
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies link_holds(
        place_link(x.token_count_param, y),
        mem_at(st, u),
        st.args,
        st.names,
    ) && link_holds(served_link(x), mem_at(st, u), st.args, st.names) by {
        let h = here(w, d, st, u);
        assert(runs_unit(d, st, u, kf.0, kf.1));
        lemma_held_at_unit((w, st, env), d, u, x, kf);
        lemma_facts_at_unit((w, st, env), d, u, xw, kf.0);
        assert forall|t: int| 0 <= t < h.n() implies #[trigger] members_exact(
            h.w,
            h.k,
            h.b,
            h.args,
            h.names,
            h.m,
            t,
            at.1,
            at.2,
        ) by {
            reveal(reads_query);
        }
        lemma_query_linked(h, x.token_count_param, y, at);
        lemma_place_served(h.m, h.args, h.names, x, y);
        reveal(mem_at);
    }
    reveal(links_ok);
}

} // verus!
