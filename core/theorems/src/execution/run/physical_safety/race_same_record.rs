//! Race freedom inside one invocation (`lemma_physical_safety_race_same_invocation`): two
//! conflicting trace ops of one invocation are ordered by happens-before.
//!
//! The contract of the plan verifier's conflict check is about tables
//! (`lemma_unordered_spare_index_words`) and data (`lemma_unordered_writes_disjoint`), both from
//! `plan_accesses_safe`. The one about data asks that the two events saw the same table bytes
//! (`pre_tables`). The trace does not give that for the two ops' own entry memories: between them,
//! another op may write a table word that only the first read (it runs after the first) or only the
//! second reads (it runs before the second). So the proof builds one memory (`mix`) that holds the
//! first op's table bytes as the first op saw them and every other byte as the second op saw it. No
//! op in between writes a word both read (`lemma_no_shared_writer`): such an op would have to come
//! after the first and before the second in happens-before, which orders the two. So both integer
//! preconditions hold at `mix`, both events reach the same bytes there as in the trace, and
//! `lemma_unordered_writes_disjoint` applies at that one memory.
#![allow(unused_imports)]
#[cfg(verus_keep_ghost)]
use super::holds::physical_safety_premises;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::physical_safety::holds::op_entry_facts_hold;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A view's bytes depend on its
// index words only
/// Memories that agree on `s` agree on any part of it.
proof fn lemma_agree_part(m0: Mem, m1: Mem, s: ISet<Addr>, t: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        t.subset_of(s),
    ensures
        agree_on(m0, m1, t),
{
}

/// Memories that agree on `s` read the same bytes inside it.
proof fn lemma_read_same(m0: Mem, m1: Mem, a: Addr, w: nat, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        byte_range(a, w).subset_of(s),
    ensures
        read_bytes(m0, a, w) == read_bytes(m1, a, w),
{
    assert forall|k: int| 0 <= k < w implies s.contains(#[trigger] addr_plus(a, k)) by {
        assert(byte_range(a, w).contains(addr_plus(a, k)));
    }
    if forall|k: int| 0 <= k < w ==> #[trigger] m0.bytes.contains_key(addr_plus(a, k)) {
        assert(Seq::new(w, |k: int| m0.bytes[addr_plus(a, k)]) =~= Seq::new(
            w,
            |k: int| m1.bytes[addr_plus(a, k)],
        ));
    }
}

/// A sum of index words has one value at memories that agree on them.
proof fn lemma_words_same(m0: Mem, m1: Mem, args: Args, pt: Point, a: Affine, n: nat, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        affine_reads(args, pt, a).subset_of(s),
        n <= a.words.len(),
    ensures
        sum_words(m0, args, pt, a.words, n) == sum_words(m1, args, pt, a.words, n),
    decreases n,
{
    if n > 0 {
        lemma_words_same(m0, m1, args, pt, a, (n - 1) as nat, s);
        let w = a.words[n - 1].1;
        if let Some(b) = word_addr(args, pt, w) {
            assert(byte_range(b, word_width(w.kind)).subset_of(s)) by {
                assert forall|x: Addr|
                    byte_range(b, word_width(w.kind)).contains(x) implies s.contains(x) by {
                    assert(word_bytes(args, pt, a.words[n - 1].1).contains(x));
                    assert(affine_reads(args, pt, a).contains(x));
                }
            }
            lemma_read_same(m0, m1, b, word_width(w.kind), s);
        }
    }
}

/// An affine term has one value at memories that agree on its index words.
proof fn lemma_affine_same(m0: Mem, m1: Mem, args: Args, pt: Point, a: Affine, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        affine_reads(args, pt, a).subset_of(s),
    ensures
        eval_affine(m0, args, pt, a) == eval_affine(m1, args, pt, a),
{
    lemma_words_same(m0, m1, args, pt, a, a.words.len(), s);
}

/// A point's guards hold at both memories or at neither.
proof fn lemma_guards_same(m0: Mem, m1: Mem, args: Args, pt: Point, gs: Seq<Affine>, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        guards_reads(args, pt, gs).subset_of(s),
    ensures
        guards_hold(m0, args, pt, gs) == guards_hold(m1, args, pt, gs),
{
    assert forall|k: int| 0 <= k < gs.len() implies eval_affine(m0, args, pt, #[trigger] gs[k])
        == eval_affine(m1, args, pt, gs[k]) by {
        assert forall|x: Addr| affine_reads(args, pt, gs[k]).contains(x) implies s.contains(x) by {
            assert(guards_reads(args, pt, gs).contains(x));
        }
        lemma_affine_same(m0, m1, args, pt, gs[k], s);
    }
}

/// A point's cells cover the same bytes at both memories.
proof fn lemma_cells_same(m0: Mem, m1: Mem, args: Args, pt: Point, cs: Seq<Cell>, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        cells_reads(args, pt, cs).subset_of(s),
    ensures
        forall|x: Addr|
            cells_bytes(m0, args, pt, cs).contains(x) == cells_bytes(m1, args, pt, cs).contains(x),
{
    assert forall|k: int| 0 <= k < cs.len() implies #[trigger] cell_bytes(m0, args, pt, cs[k])
        == cell_bytes(m1, args, pt, cs[k]) by {
        assert forall|x: Addr| affine_reads(args, pt, cs[k].offset).contains(x) implies s.contains(
            x,
        ) by {
            assert(cells_reads(args, pt, cs).contains(x));
        }
        lemma_affine_same(m0, m1, args, pt, cs[k].offset, s);
    }
    assert forall|x: Addr|
        cells_bytes(m0, args, pt, cs).contains(x) == cells_bytes(m1, args, pt, cs).contains(x) by {
        if cells_bytes(m0, args, pt, cs).contains(x) {
            let k = choose|k: int|
                0 <= k < cs.len() && #[trigger] cell_bytes(m0, args, pt, cs[k]).contains(x);
            assert(cell_bytes(m1, args, pt, cs[k]).contains(x));
        }
        if cells_bytes(m1, args, pt, cs).contains(x) {
            let k = choose|k: int|
                0 <= k < cs.len() && #[trigger] cell_bytes(m1, args, pt, cs[k]).contains(x);
            assert(cell_bytes(m0, args, pt, cs[k]).contains(x));
        }
    }
}

/// The three kinds of index word a view reads at one point of its box lie in its index words.
proof fn lemma_point_words(args: Args, v: View, pt: Point)
    requires
        in_box(args, pt, v.rank, v.bounds),
    ensures
        guards_reads(args, pt, v.guards).subset_of(view_index_words(args, v)),
        cells_reads(args, pt, v.cells).subset_of(view_index_words(args, v)),
        cells_reads(args, pt, v.write_units).subset_of(view_index_words(args, v)),
{
}

/// A byte a view may write at `m0` it may write at `m1`, if the two agree on its index words.
proof fn lemma_view_write_moves(m0: Mem, m1: Mem, args: Args, v: View, x: Addr)
    requires
        agree_on(m0, m1, view_index_words(args, v)),
        view_write_bytes(m0, args, v).contains(x),
    ensures
        view_write_bytes(m1, args, v).contains(x),
{
    let s = view_index_words(args, v);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m0, args, v, pt) && cells_bytes(m0, args, pt, v.write_units).contains(x);
    lemma_point_words(args, v, pt);
    lemma_guards_same(m0, m1, args, pt, v.guards, s);
    lemma_cells_same(m0, m1, args, pt, v.write_units, s);
    assert(point_ok(m1, args, v, pt));
}

/// A byte a view may read at `m0` it may read at `m1`, if the two agree on its index words.
proof fn lemma_view_read_moves(m0: Mem, m1: Mem, args: Args, v: View, x: Addr)
    requires
        agree_on(m0, m1, view_index_words(args, v)),
        view_footprint(m0, args, v).contains(x),
    ensures
        view_footprint(m1, args, v).contains(x),
{
    let s = view_index_words(args, v);
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
            || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(x) || (guards_hold(m0, args, pt, v.guards) && cells_bytes(
            m0,
            args,
            pt,
            v.cells,
        ).contains(x)));
    lemma_point_words(args, v, pt);
    lemma_guards_same(m0, m1, args, pt, v.guards, s);
    lemma_cells_same(m0, m1, args, pt, v.cells, s);
}

/// An event's extents at `m0` lie in its extents at `m1`, if the two agree on its views' index
/// words.
pub proof fn lemma_event_moves(m0: Mem, m1: Mem, args: Args, e: AtomicEvent)
    requires
        agree_on(m0, m1, views_index_words(args, e.reads)),
        agree_on(m0, m1, views_index_words(args, e.writes)),
    ensures
        views_footprint(m0, args, e.reads).subset_of(views_footprint(m1, args, e.reads)),
        views_write_bytes(m0, args, e.writes).subset_of(views_write_bytes(m1, args, e.writes)),
{
    assert forall|x: Addr| views_footprint(m0, args, e.reads).contains(x) implies views_footprint(
        m1,
        args,
        e.reads,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < e.reads.len() && #[trigger] view_footprint(m0, args, e.reads[k]).contains(x);
        assert forall|y: Addr| #[trigger]
            view_index_words(args, e.reads[k]).contains(y) implies views_index_words(
            args,
            e.reads,
        ).contains(y) by {}
        lemma_view_read_moves(m0, m1, args, e.reads[k], x);
    }
    assert forall|x: Addr|
        views_write_bytes(m0, args, e.writes).contains(x) implies views_write_bytes(
        m1,
        args,
        e.writes,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < e.writes.len() && #[trigger] view_write_bytes(m0, args, e.writes[k]).contains(
                x,
            );
        assert forall|y: Addr| #[trigger]
            view_index_words(args, e.writes[k]).contains(y) implies views_index_words(
            args,
            e.writes,
        ).contains(y) by {}
        lemma_view_write_moves(m0, m1, args, e.writes[k], x);
    }
}

/// Integer facts move to a memory that agrees on their footprint.
pub proof fn lemma_ints_move(s: Seq<MemAssert>, m0: Mem, m1: Mem, args: Args)
    requires
        ints_hold(s, m0, args),
        agree_on(m0, m1, asserts_footprint(m0, args, s)),
    ensures
        ints_hold(s, m1, args),
{
    assert forall|k: int| 0 <= k < s.len() implies !(s[k] is Stores) && holds(
        no_codecs(),
        m1,
        args,
        IMap::empty(),
        #[trigger] s[k],
        IMap::empty(),
    ) by {
        assert forall|x: Addr| #[trigger]
            footprint(m0, args, s[k]).contains(x) implies asserts_footprint(m0, args, s).contains(
            x,
        ) by {}
        lemma_frame(no_codecs(), m0, m1, args, IMap::empty(), s[k], IMap::empty());
    }
}

/// A view's index words are part of what it may read.
pub proof fn lemma_words_in_footprint(m: Mem, args: Args, vs: Seq<View>)
    ensures
        views_index_words(args, vs).subset_of(views_footprint(m, args, vs)),
{
    assert forall|x: Addr| views_index_words(args, vs).contains(x) implies views_footprint(
        m,
        args,
        vs,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < vs.len() && #[trigger] view_index_words(args, vs[k]).contains(x);
        assert(view_footprint(m, args, vs[k]).contains(x));
    }
}

// ---------------------------------------------------------------- One memory both events agree
// with
/// `ma`'s bytes on `s`, `mb`'s elsewhere.
pub open spec fn mix(ma: Mem, mb: Mem, s: ISet<Addr>) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr|
                if s.contains(x) {
                    ma.bytes.contains_key(x)
                } else {
                    mb.bytes.contains_key(x)
                },
            |x: Addr|
                if s.contains(x) {
                    ma.bytes[x]
                } else {
                    mb.bytes[x]
                },
        ),
    }
}

/// `mix` agrees with `ma` on `s`, and with `mb` on any `t` where the two agree on the bytes both
/// sets name.
proof fn lemma_mix(ma: Mem, mb: Mem, s: ISet<Addr>, t: ISet<Addr>)
    requires
        agree_on(ma, mb, s.intersect(t)),
    ensures
        agree_on(ma, mix(ma, mb, s), s),
        agree_on(mb, mix(ma, mb, s), t),
{
    assert forall|x: Addr| #[trigger] t.contains(x) implies (mb.bytes.contains_key(x) <==> mix(
        ma,
        mb,
        s,
    ).bytes.contains_key(x)) && (mb.bytes.contains_key(x) ==> mb.bytes[x] == mix(
        ma,
        mb,
        s,
    ).bytes[x]) by {
        if s.contains(x) {
            assert(s.intersect(t).contains(x));
        }
    }
}

// ---------------------------------------------------------------- The trace
pub open spec fn op_args(r: Run, i: int) -> Args {
    r.invocations[r.trace.ops[i].step as int].args
}

/// The table bytes of trace op `i` as it sees them.
pub open spec fn op_tables(d: Deployment, r: Run, i: int) -> ISet<Addr> {
    pre_tables(r.trace.ops[i].event.m0, op_args(r, i), ev_of(d, r, i))
}

/// The part of `physical_safety_premises` that this file reads, and the integer preconditions of
/// invocation `k`'s ops up to trace op `n`. Opaque: the `lemma_race_*` below hand out one part
/// each.
#[verifier::opaque]
pub open spec fn race_pre(d: Deployment, r: Run, k: int, n: int) -> bool {
    &&& plan_accesses_safe(d) && plans_closed(d) && plans_have_contracts(d)
    &&& device_trace_ok(d, r)
    &&& device_trace_linearizes_hb(d, r)
    &&& device_trace_ops_wf(d, r.trace)
    &&& device_trace_wf(r.trace)
    &&& ops_event_ok(d, r)
    &&& invocations_args_ok(d, r)
    &&& unordered_invocations_disjoint(d, r)
    &&& forall|i: int|
        0 <= i <= n && i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k
            ==> op_entry_facts_hold(d, r, i)
}

/// `x` is unordered with `y` in either direction, and they are two ops.
pub open spec fn no_order(d: Deployment, r: Run, x: int, y: int) -> bool {
    &&& 0 <= x < r.trace.ops.len() && 0 <= y < r.trace.ops.len() && x != y
    &&& !hb(d, run_fences(r), r.trace, x, y)
    &&& !hb(d, run_fences(r), r.trace, y, x)
}

/// A direct edge is happens-before.
proof fn lemma_edge_is_hb(d: Deployment, r: Run, x: int, y: int)
    requires
        0 <= x < r.trace.ops.len(),
        0 <= y < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[x], r.trace.ops[y]),
    ensures
        hb(d, run_fences(r), r.trace, x, y),
{
    let path = seq![x, y];
    assert(path.len() == 2 && path[0] == x && path.last() == y);
}

/// Happens-before is transitive: the two paths joined.
pub(crate) proof fn lemma_hb_trans(d: Deployment, r: Run, x: int, y: int, z: int)
    requires
        hb(d, run_fences(r), r.trace, x, y),
        hb(d, run_fences(r), r.trace, y, z),
    ensures
        hb(d, run_fences(r), r.trace, x, z),
{
    let (f, t) = (run_fences(r), r.trace);
    let p = choose|p: Seq<int>|
        #![trigger p.len(), p[0]]
        p.len() >= 2 && p[0] == x && p.last() == y && (forall|k: int|
            0 <= k < p.len() ==> 0 <= #[trigger] p[k] < t.ops.len()) && (forall|k: int|
            #![trigger p[k]]
            0 <= k < p.len() - 1 ==> hb_edge(d, f, t.ops[p[k]], t.ops[p[k + 1]]));
    let q = choose|q: Seq<int>|
        #![trigger q.len(), q[0]]
        q.len() >= 2 && q[0] == y && q.last() == z && (forall|k: int|
            0 <= k < q.len() ==> 0 <= #[trigger] q[k] < t.ops.len()) && (forall|k: int|
            #![trigger q[k]]
            0 <= k < q.len() - 1 ==> hb_edge(d, f, t.ops[q[k]], t.ops[q[k + 1]]));
    let n = p.len() as int;
    let path = p + q.subrange(1, q.len() as int);
    assert(path.len() == n + q.len() - 1);
    assert(path[0] == x && path.last() == z);
    assert forall|k: int| 0 <= k < path.len() implies 0 <= #[trigger] path[k] < t.ops.len() by {
        if k < n {
            assert(path[k] == p[k]);
        } else {
            assert(path[k] == q[k - n + 1]);
        }
    }
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        f,
        t.ops[path[k]],
        t.ops[path[k + 1]],
    ) by {
        if k < n - 1 {
            assert(path[k] == p[k] && path[k + 1] == p[k + 1]);
        } else {
            assert(path[k] == q[k - n + 1]) by {
                if k == n - 1 {
                    assert(p[n - 1] == p.last());
                }
            }
            assert(path[k + 1] == q[k - n + 2]);
        }
    }
}

/// What holds for every submission made so far.
proof fn lemma_race_rules(d: Deployment, r: Run, k: int, n: int)
    requires
        race_pre(d, r, k, n),
    ensures
        submission_prefix_rules(d, r),
{
    reveal(race_pre);
}

/// Op `x` is an event of its plan.
proof fn lemma_race_op_in_plan(d: Deployment, r: Run, k: int, n: int, x: int)
    requires
        race_pre(d, r, k, n),
        0 <= x < r.trace.ops.len(),
    ensures
        op_in_plan(d, r.trace.ops[x]),
{
    reveal(race_pre);
}

/// The arguments of invocation `s` fit its plan.
proof fn lemma_race_step_args(d: Deployment, r: Run, k: int, n: int, s: int)
    requires
        race_pre(d, r, k, n),
        0 <= s < r.invocations.len(),
    ensures
        invocation_args_ok(d, r.invocations[s]),
{
    reveal(race_pre);
}

/// Op `x` met the physical half of its contract (`event_ok`).
proof fn lemma_race_event_ok(d: Deployment, r: Run, k: int, n: int, x: int)
    requires
        race_pre(d, r, k, n),
        0 <= x < r.trace.ops.len(),
    ensures
        event_ok(ev_of(d, r, x), op_args(r, x), r.trace.ops[x].event),
{
    reveal(race_pre);
}

/// The integer facts of the invocation's earlier ops hold.
proof fn lemma_race_int_pre(d: Deployment, r: Run, k: int, n: int, x: int)
    requires
        race_pre(d, r, k, n),
        0 <= x <= n,
        x < r.trace.ops.len(),
        r.trace.ops[x].step == k,
    ensures
        op_entry_facts_hold(d, r, x),
{
    reveal(race_pre);
}

/// The plan-level half: two ops of one invocation that happens-before leaves unordered are
/// unordered events of its plan.
proof fn lemma_plan_unordered(d: Deployment, r: Run, k: int, n: int, x: int, y: int)
    requires
        race_pre(d, r, k, n),
        no_order(d, r, x, y),
        r.trace.ops[x].step == k,
        r.trace.ops[y].step == k,
    ensures
        r.trace.ops[x].plan == r.trace.ops[y].plan,
        args_ok(d, r.trace.ops[x].plan, op_args(r, x)),
        plan_unordered(
            d,
            r.trace.ops[x].plan,
            r.trace.ops[x].unit as int,
            r.trace.ops[x].local as int,
            r.trace.ops[y].unit as int,
            r.trace.ops[y].local as int,
        ),
{
    let (a, b) = (r.trace.ops[x], r.trace.ops[y]);
    lemma_race_rules(d, r, k, n);
    lemma_ops_name_events(d, r);
    lemma_race_op_in_plan(d, r, k, n, x);
    lemma_race_op_in_plan(d, r, k, n, y);
    lemma_race_step_args(d, r, k, n, a.step as int);
    assert(a.plan == b.plan);
    assert(a.unit != b.unit || a.local != b.local);
    if plan_hb(d, a.plan, a.unit as int, a.local as int, b.unit as int, b.local as int) {
        assert(hb_edge(d, run_fences(r), a, b));
        lemma_edge_is_hb(d, r, x, y);
    }
    if plan_hb(d, a.plan, b.unit as int, b.local as int, a.unit as int, a.local as int) {
        assert(hb_edge(d, run_fences(r), b, a));
        lemma_edge_is_hb(d, r, y, x);
    }
}

/// Op `x` met its contract's physical half: its loads and stores lie in its views' extents.
proof fn lemma_op_extents(d: Deployment, r: Run, k: int, n: int, x: int)
    requires
        race_pre(d, r, k, n),
        0 <= x <= n,
        x < r.trace.ops.len(),
        r.trace.ops[x].step == k,
    ensures
        ints_hold(ev_of(d, r, x).int_pre, r.trace.ops[x].event.m0, op_args(r, x)),
        r.trace.ops[x].event.loads.subset_of(
            views_footprint(r.trace.ops[x].event.m0, op_args(r, x), ev_of(d, r, x).reads),
        ),
        r.trace.ops[x].event.stores.subset_of(
            views_write_bytes(r.trace.ops[x].event.m0, op_args(r, x), ev_of(d, r, x).writes),
        ),
{
    lemma_race_int_pre(d, r, k, n, x);
    lemma_race_event_ok(d, r, k, n, x);
}

/// **An op writes no table byte of an op it is unordered with**: by `unordered_spare_index_words`
/// in one invocation, by ownership across invocations. It reads the integer precondition of the
/// writer `w` only, not of `y`.
pub proof fn lemma_misses_tables(d: Deployment, r: Run, k: int, n: int, w: int, y: int)
    requires
        race_pre(d, r, k, n),
        no_order(d, r, w, y),
        w <= n,
        r.trace.ops[y].step == k,
    ensures
        r.trace.ops[w].event.stores.disjoint(op_tables(d, r, y)),
{
    let (a, b) = (r.trace.ops[w], r.trace.ops[y]);
    if a.step == k {
        lemma_plan_unordered(d, r, k, n, w, y);
        lemma_op_extents(d, r, k, n, w);
        assert(plan_accesses_safe(d) && plans_closed(d) && plans_have_contracts(d)) by {
            reveal(race_pre);
        }
        lemma_unordered_spare_index_words(
            d,
            a.plan,
            op_args(r, w),
            a.unit as int,
            a.local as int,
            b.unit as int,
            b.local as int,
            a.event.m0,
            b.event.m0,
        );
    } else {
        assert(op_writes(d, r, w).disjoint(op_consults(d, r, y))) by {
            reveal(race_pre);
            assert(unordered(d, r, w, y));
        }
        lemma_words_in_footprint(b.event.m0, op_args(r, y), ev_of(d, r, y).reads);
        assert(op_tables(d, r, y).subset_of(op_consults(d, r, y)));
    }
}

/// Happens-before never points back in the trace.
proof fn lemma_no_back(d: Deployment, r: Run, k: int, n: int, x: int, y: int)
    requires
        race_pre(d, r, k, n),
        x < y,
    ensures
        !hb(d, run_fences(r), r.trace, y, x),
{
    reveal(race_pre);
    if hb(d, run_fences(r), r.trace, y, x) {
        super::holds::lemma_hb_forward(d, r, y, x);
    }
}

/// **No op from `i` up to `i2` writes a table byte both read.** Such an op is `i` or comes after
/// it, or it misses `i`'s tables; and it comes before `i2`, or it misses `i2`'s. After `i` and
/// before `i2` would order the two.
proof fn lemma_no_shared_writer(d: Deployment, r: Run, k: int, n: int, i: int, i2: int, w: int)
    requires
        race_pre(d, r, k, n),
        no_order(d, r, i, i2),
        r.trace.ops[i].step == k,
        r.trace.ops[i2].step == k,
        i <= w < i2 <= n,
    ensures
        r.trace.ops[w].event.stores.disjoint(op_tables(d, r, i).intersect(op_tables(d, r, i2))),
{
    lemma_no_back(d, r, k, n, w, i2);
    if w == i {
        lemma_misses_tables(d, r, k, n, i, i2);
    } else {
        lemma_no_back(d, r, k, n, i, w);
        if hb(d, run_fences(r), r.trace, i, w) {
            if hb(d, run_fences(r), r.trace, w, i2) {
                lemma_hb_trans(d, r, i, w, i2);
            }
            lemma_misses_tables(d, r, k, n, w, i2);
        } else {
            lemma_misses_tables(d, r, k, n, w, i);
        }
    }
}

/// One op leaves the bytes it does not store.
proof fn lemma_step_quiet(m0: Mem, m1: Mem, stores: ISet<Addr>, s: ISet<Addr>)
    requires
        same_outside(m0, m1, stores),
        stores.disjoint(s),
    ensures
        agree_on(m0, m1, s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies stores.complement().contains(x) by {}
}

/// Agreement chains.
proof fn lemma_agree_chain(m0: Mem, m1: Mem, m2: Mem, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        agree_on(m1, m2, s),
    ensures
        agree_on(m0, m2, s),
{
}

/// Bytes no op from `i` up to `n` stores are the same when `i` and `n` start.
proof fn lemma_quiet(t: DeviceTrace, i: int, n: int, s: ISet<Addr>)
    requires
        device_trace_wf(t),
        0 <= i <= n < t.ops.len(),
        forall|w: int| i <= w < n ==> (#[trigger] t.ops[w]).event.stores.disjoint(s),
    ensures
        agree_on(t.ops[i].event.m0, t.ops[n].event.m0, s),
    decreases n - i,
{
    if i < n {
        lemma_quiet(t, i, n - 1, s);
        let (m0, m1, m2) = (t.ops[i].event.m0, t.ops[n - 1].event.m0, t.ops[n - 1 + 1].event.m0);
        assert(t.ops[n - 1].event.m1 == m2);
        lemma_step_quiet(m1, m2, t.ops[n - 1].event.stores, s);
        lemma_agree_chain(m0, m1, m2, s);
    }
}

/// The memory both ops agree with, each on its own tables.
proof fn lemma_shared_memory(d: Deployment, r: Run, k: int, n: int, i: int, i2: int) -> (m: Mem)
    requires
        race_pre(d, r, k, n),
        no_order(d, r, i, i2),
        r.trace.ops[i].step == k,
        r.trace.ops[i2].step == k,
        i < i2 <= n,
    ensures
        agree_on(r.trace.ops[i].event.m0, m, op_tables(d, r, i)),
        agree_on(r.trace.ops[i2].event.m0, m, op_tables(d, r, i2)),
{
    let (s, t) = (op_tables(d, r, i), op_tables(d, r, i2));
    let (ma, mb) = (r.trace.ops[i].event.m0, r.trace.ops[i2].event.m0);
    assert forall|w: int| i <= w < i2 implies (#[trigger] r.trace.ops[w]).event.stores.disjoint(
        s.intersect(t),
    ) by {
        lemma_no_shared_writer(d, r, k, n, i, i2, w);
    }
    assert(device_trace_wf(r.trace)) by {
        reveal(race_pre);
    }
    lemma_quiet(r.trace, i, i2, s.intersect(t));
    lemma_mix(ma, mb, s, t);
    mix(ma, mb, s)
}

/// At a memory that agrees with op `x`'s entry memory on its tables, its integer precondition holds
/// and its extents cover its loads and stores.
proof fn lemma_op_at(d: Deployment, r: Run, k: int, n: int, x: int, m: Mem)
    requires
        race_pre(d, r, k, n),
        0 <= x <= n,
        x < r.trace.ops.len(),
        r.trace.ops[x].step == k,
        agree_on(r.trace.ops[x].event.m0, m, op_tables(d, r, x)),
    ensures
        ints_hold(ev_of(d, r, x).int_pre, m, op_args(r, x)),
        r.trace.ops[x].event.loads.subset_of(
            views_footprint(m, op_args(r, x), ev_of(d, r, x).reads),
        ),
        r.trace.ops[x].event.stores.subset_of(
            views_write_bytes(m, op_args(r, x), ev_of(d, r, x).writes),
        ),
{
    let (m0, a, e) = (r.trace.ops[x].event.m0, op_args(r, x), ev_of(d, r, x));
    lemma_op_extents(d, r, k, n, x);
    let t = pre_tables(m0, a, e);
    lemma_agree_part(m0, m, t, asserts_footprint(m0, a, e.int_pre));
    lemma_agree_part(m0, m, t, views_index_words(a, e.reads));
    lemma_agree_part(m0, m, t, views_index_words(a, e.writes));
    lemma_ints_move(e.int_pre, m0, m, a);
    lemma_event_moves(m0, m, a, e);
}

/// **Unordered ops of one invocation do not touch what the other writes**, given the integer
/// preconditions of the invocation's ops up to the later one only (so an induction over the trace
/// that has them for that prefix can use it).
pub proof fn lemma_unordered_no_conflict(d: Deployment, r: Run, k: int, n: int, i: int, i2: int)
    requires
        race_pre(d, r, k, n),
        no_order(d, r, i, i2),
        r.trace.ops[i].step == k,
        r.trace.ops[i2].step == k,
        i < i2 <= n,
    ensures
        !conflict(r.trace.ops[i].event, r.trace.ops[i2].event),
{
    let m = lemma_shared_memory(d, r, k, n, i, i2);
    let (a, b) = (r.trace.ops[i], r.trace.ops[i2]);
    lemma_op_at(d, r, k, n, i, m);
    lemma_op_at(d, r, k, n, i2, m);
    lemma_plan_unordered(d, r, k, n, i, i2);
    assert(plan_accesses_safe(d) && plans_closed(d) && plans_have_contracts(d)) by {
        reveal(race_pre);
    }
    lemma_unordered_writes_disjoint(
        d,
        a.plan,
        op_args(r, i),
        a.unit as int,
        a.local as int,
        b.unit as int,
        b.local as int,
        m,
        m,
    );
    lemma_unordered_writes_disjoint(
        d,
        a.plan,
        op_args(r, i),
        b.unit as int,
        b.local as int,
        a.unit as int,
        a.local as int,
        m,
        m,
    );
}

/// **A conflicting pair of ops of one invocation is ordered by happens-before**, given the integer
/// preconditions of that invocation's ops up to the later of the two. (The two ops' own are not
/// enough: an op between them writes only what its own precondition allows.)
pub proof fn lemma_physical_safety_race_same_invocation(d: Deployment, r: Run, i: int, i2: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < i2 < r.trace.ops.len(),
        r.trace.ops[i].step == r.trace.ops[i2].step,
        conflict(r.trace.ops[i].event, r.trace.ops[i2].event),
        forall|w: int|
            0 <= w <= i2 && #[trigger] r.trace.ops[w].step == r.trace.ops[i].step
                ==> op_entry_facts_hold(d, r, w),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let k = r.trace.ops[i].step as int;
    if !hb(d, run_fences(r), r.trace, i, i2) {
        assert(race_pre(d, r, k, i2)) by {
            reveal(physical_safety_premises);
            reveal(race_pre);
        }
        lemma_no_back(d, r, k, i2, i, i2);
        lemma_unordered_no_conflict(d, r, k, i2, i, i2);
    }
}

} // verus!
