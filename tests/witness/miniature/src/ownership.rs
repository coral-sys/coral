//! What each op of the miniature's two concrete runs writes and reads, and
//! `unordered_invocations_disjoint`. Every event of a step stays in its step's permissions
//! (`steps`): its private buffers, the weights and the table, the prefix page and its own page of
//! the KV pool. For all but two events that follows from the buffers the event uses (`conflicts`);
//! the KV write and the attention's first launch share the pool, so for them it follows page by
//! page. `carry` and `emit` read these. `unordered_invocations_disjoint` itself needs none of it:
//! the host waits for each op, so no two ops are unordered.
#[cfg(verus_keep_ghost)]
use crate::conflicts::*;
#[cfg(verus_keep_ghost)]
use crate::bindings::*;
#[cfg(verus_keep_ghost)]
use crate::bind_paged::*;
#[cfg(verus_keep_ghost)]
use crate::contracts_table_copy_head::*;
#[cfg(verus_keep_ghost)]
use crate::optimized_graph::*;
#[cfg(verus_keep_ghost)]
use crate::bind_dense::*;
#[cfg(verus_keep_ghost)]
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::*;
#[cfg(verus_keep_ghost)]
use crate::dense::*;
#[cfg(verus_keep_ghost)]
use crate::deployment::*;
#[cfg(verus_keep_ghost)]
use crate::layout::*;
#[cfg(verus_keep_ghost)]
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use crate::terms::{aff, dim, lin};
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::log::*;
#[cfg(verus_keep_ghost)]
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::run_with::*;
#[cfg(verus_keep_ghost)]
use crate::run_with_wf::*;
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;

verus! {

/// What step `k` may use.
pub open spec fn perm(k: nat) -> ISet<Addr> {
    b1_read_perm(k).union(b1_write_perm(k))
}

/// The arguments of a serving step have the miniature's layout, and each buffer's room is its
/// region.
pub proof fn lemma_args_layout(k: nat)
    requires
        1 <= k <= 3,
    ensures
        buffers_ok(b1_args(k)),
        forall|b: BufferId| b.0 < b1_nbuf() ==> #[trigger] room(b1_args(k), b) == b1_region(b, k),
{
    lemma_b1_args(k);
    lemma_b1_args_ok(k);
    lemma_b1_frame_of(b1_plan_idx(k));
    lemma_buffers_ok(b1_deployment(), b1_plan_idx(k), b1_args(k));
    assert forall|b: BufferId| b.0 < b1_nbuf() implies #[trigger] room(b1_args(k), b) == b1_region(
        b,
        k,
    ) by {
        assert(b1_args(k).base.contains_key(b));
    }
}

/// A choice of buffers that leaves out the KV pool stays in the step's permissions.
proof fn lemma_choice_perm(k: nat, p: spec_fn(BufferId) -> bool)
    requires
        1 <= k <= 3,
        forall|b: BufferId| #[trigger] p(b) ==> b1_kind(b) != kind_kv(),
    ensures
        rooms(b1_args(k), p).subset_of(perm(k)),
{
    reveal(rooms);
    assert forall|x: Addr| #[trigger] rooms(b1_args(k), p).contains(x) implies perm(k).contains(
        x,
    ) by {
        let b = choose|b: BufferId|
            b.0 < b1_nbuf() && p(b) && #[trigger] room(b1_args(k), b).contains(x);
        lemma_args_layout(k);
        assert(b1_region(b, k).contains(x));
        if b1_shared_kind(b1_kind(b)) {
            lemma_b1_shared_in_read_perm(b, k, x);
        } else {
            lemma_b1_private_in_write_perm(b, k, x);
        }
    }
}

/// A choice of private buffers stays in the step's write permission.
proof fn lemma_choice_write(k: nat, p: spec_fn(BufferId) -> bool)
    requires
        1 <= k <= 3,
        forall|b: BufferId| #[trigger] p(b) ==> !b1_shared_kind(b1_kind(b)),
    ensures
        rooms(b1_args(k), p).subset_of(b1_write_perm(k)),
{
    reveal(rooms);
    assert forall|x: Addr| #[trigger] rooms(b1_args(k), p).contains(x) implies b1_write_perm(
        k,
    ).contains(x) by {
        let b = choose|b: BufferId|
            b.0 < b1_nbuf() && p(b) && #[trigger] room(b1_args(k), b).contains(x);
        lemma_args_layout(k);
        assert(b1_region(b, k).contains(x));
        lemma_b1_private_in_write_perm(b, k, x);
    }
}

// ---------------------------------------------------------------- One event in one step
/// Event `j` of contract `n`, run by step `k` from memory `m`, reads in the step's permissions and
/// writes in its write one.
pub open spec fn uses_in_perm(n: nat, j: int, k: nat, m: Mem) -> bool {
    let e = b1_contract_of(n).events[j];
    &&& views_footprint(m, b1_args(k), e.reads).subset_of(perm(k))
    &&& views_write_bytes(m, b1_args(k), e.writes).subset_of(b1_write_perm(k))
}

/// Event `j` of contract `n` stays off the KV pool: every contract but the table build (0) and the
/// KV write (3), and of the attention (6) only its second launch.
pub open spec fn is_private(n: nat, j: int) -> bool {
    n < 17 && n != 0 && n != 3 && (n == 6 ==> j == 1)
}

/// An event that stays off the KV pool.
proof fn lemma_private_event(n: nat, j: int, k: nat, m: Mem)
    requires
        1 <= k <= 3,
        is_private(n, j),
        0 <= j < b1_contract_of(n).events.len(),
    ensures
        uses_in_perm(n, j, k, m),
{
    reveal(reads_buf);
    reveal(writes_buf);
    lemma_args_layout(k);
    lemma_event_free(n, j, m, b1_args(k));
    lemma_event_bytes(n, j, m, b1_args(k));
    assert forall|b: BufferId| #[trigger] read_bufs(n, j)(b) implies b1_kind(b) != kind_kv() by {}
    assert forall|b: BufferId| #[trigger] written_bufs(n, j)(b) implies !b1_shared_kind(
        b1_kind(b),
    ) by {}
    lemma_choice_perm(k, read_bufs(n, j));
    lemma_choice_write(k, written_bufs(n, j));
}

/// The KV write's views.
pub proof fn lemma_kv_lists()
    ensures
        b1_contract_of(3).events[0].reads == seq![b1_v_x(0, 2), b1_v_w_attn(0, 4), b1_v_pt(0)],
        b1_contract_of(3).events[0].writes == seq![b1_v_kv_write(0, 2)],
{
    reveal(b1_contract_of);
    reveal(b1_k_kv);
}

/// The KV write reads off the pool.
proof fn lemma_kv_reads(k: nat, m: Mem)
    requires
        1 <= k <= 3,
    ensures
        views_footprint(m, b1_args(k), b1_contract_of(3).events[0].reads).subset_of(perm(k)),
{
    reveal(reads_buf);
    let args = b1_args(k);
    let vs = b1_contract_of(3).events[0].reads;
    let p = read_bufs(3, 0);
    lemma_args_layout(k);
    lemma_vec_in(m, args, b1_b_x(0), 2, p);
    lemma_vec_in(m, args, b1_b_w_attn(0), 4, p);
    lemma_table_in(m, args, p);
    assert forall|b: BufferId| #[trigger] p(b) implies b1_kind(b) != kind_kv() by {}
    lemma_choice_perm(k, p);
    lemma_kv_lists();
    lemma_reads_in(m, args, vs, p);
}

/// The KV write fills the step's own page.
proof fn lemma_kv_fills(k: nat, m: Mem)
    requires
        1 <= k <= 3,
        b1_pt_row_stored(m, 0, k),
    ensures
        views_write_bytes(m, b1_args(k), b1_contract_of(3).events[0].writes).subset_of(
            b1_write_perm(k),
        ),
{
    let args = b1_args(k);
    let vs = b1_contract_of(3).events[0].writes;
    lemma_kv_lists();
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, vs).contains(x) implies b1_write_perm(k).contains(x) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_write_bytes(m, args, vs[i]).contains(x);
        assert(i == 0);
        lemma_b1_kv_write_in_perm(m, k, 0, 2, x);
    }
}

/// The window's bytes are the step's: its page-table row, the prefix page and its own page.
proof fn lemma_window_perm(k: nat, m: Mem)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(m, 0, k),
    ensures
        view_footprint(m, b1_args(k), b1_v_kv_read(0, 2)).subset_of(perm(k)),
{
    assert forall|x: Addr| #[trigger]
        view_footprint(m, b1_args(k), b1_v_kv_read(0, 2)).contains(x) implies perm(k).contains(
        x,
    ) by {
        lemma_b1_kv_read_perm(m, k, x);
    }
}

/// Two views that each stay in `s` do so together.
proof fn lemma_two_reads(m: Mem, args: Args, v: View, w: View, s: ISet<Addr>)
    requires
        view_footprint(m, args, v).subset_of(s),
        view_footprint(m, args, w).subset_of(s),
    ensures
        views_footprint(m, args, seq![v, w]).subset_of(s),
{
    hide(view_footprint);
    let vs = seq![v, w];
    assert forall|x: Addr| #[trigger] views_footprint(m, args, vs).contains(x) implies s.contains(
        x,
    ) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_footprint(m, args, vs[i]).contains(x);
        assert(vs[i] == v || vs[i] == w);
    }
}

/// The attention's first launch reads the query, which is private, the prefix page and the step's
/// own.
proof fn lemma_attn_reads(k: nat, m: Mem)
    requires
        2 <= k <= 3,
        b1_pt_row_stored(m, 0, k),
    ensures
        views_footprint(m, b1_args(k), b1_contract_of(6).events[0].reads).subset_of(perm(k)),
{
    lemma_query_perm(k, m);
    lemma_window_perm(k, m);
    lemma_two_reads(m, b1_args(k), b1_v_q(0, 2), b1_v_kv_read(0, 2), perm(k));
    lemma_lists_of_contract_6_event_0();
}

/// The query's bytes are the step's.
proof fn lemma_query_perm(k: nat, m: Mem)
    requires
        2 <= k <= 3,
    ensures
        view_footprint(m, b1_args(k), b1_v_q(0, 2)).subset_of(perm(k)),
{
    let args = b1_args(k);
    let q = |b: BufferId| b == b1_b_q(0);
    lemma_args_layout(k);
    lemma_vec_in(m, args, b1_b_q(0), 2, q);
    lemma_choice_perm(k, q);
    reveal(read_in);
}

/// The attention's first launch writes only its private scratch.
proof fn lemma_attn_scratch(k: nat, m: Mem)
    requires
        2 <= k <= 3,
    ensures
        views_write_bytes(m, b1_args(k), b1_contract_of(6).events[0].writes).subset_of(
            b1_write_perm(k),
        ),
{
    let args = b1_args(k);
    let vs = b1_contract_of(6).events[0].writes;
    let p = |b: BufferId| b == b1_b_scr(0);
    lemma_args_layout(k);
    lemma_vec_in(m, args, b1_b_scr(0), 2, p);
    lemma_choice_write(k, p);
    lemma_lists_of_contract_6_event_0();
    assert(view_write_bytes(m, args, vs[0]).subset_of(b1_write_perm(k))) by {
        reveal(write_in);
    }
}

/// Views that each stay in the buffers of `p` do so together.
proof fn lemma_reads_in(m: Mem, args: Args, vs: Seq<View>, p: spec_fn(BufferId) -> bool)
    requires
        vs.len() == 3 && read_in(m, args, vs[0], p) && read_in(m, args, vs[1], p) && read_in(
            m,
            args,
            vs[2],
            p,
        ),
    ensures
        views_footprint(m, args, vs).subset_of(rooms(args, p)),
{
    reveal(read_in);
    assert forall|x: Addr| #[trigger] views_footprint(m, args, vs).contains(x) implies rooms(
        args,
        p,
    ).contains(x) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_footprint(m, args, vs[i]).contains(x);
        assert(i == 0 || i == 1 || i == 2);
    }
}

/// Every event of a serving step (the prefill does not run the attention).
pub proof fn lemma_step_event(n: nat, j: int, k: nat, m: Mem)
    requires
        1 <= k <= 3,
        n == 6 ==> k >= 2,
        1 <= n < 17,
        0 <= j < b1_contract_of(n).events.len(),
        b1_pt_row_stored(m, 0, k),
    ensures
        uses_in_perm(n, j, k, m),
{
    lemma_event_count(n);
    if n == 3 {
        assert(uses_in_perm(3, 0, k, m)) by {
            lemma_kv_reads(k, m);
            lemma_kv_fills(k, m);
            reveal(uses_in_perm);
        }
    } else if n == 6 && j == 0 {
        assert(uses_in_perm(6, 0, k, m)) by {
            lemma_attn_reads(k, m);
            lemma_attn_scratch(k, m);
            reveal(uses_in_perm);
        }
    } else {
        lemma_private_event(n, j, k, m);
    }
}

/// Which event of which contract trace op `i` of a decode step is.
pub proof fn lemma_op_at(clean: bool, i: nat)
    requires
        4 <= i < 38,
    ensures
        ({
            let (k, o) = (b1_srec(i), b1_run_trace_op(clean, i));
            let n = b1_decode_contract(o.unit).0;
            &&& 2 <= k <= 3 && o.step == k
            &&& b1_run_with(clean).trace.ops[i as int] == o
            &&& b1_run_with(clean).invocations[k as int].args == b1_args(k)
            &&& 1 <= n < 17
            &&& contract_of(b1_deployment(), o.plan, o.unit as int) == b1_contract_of(n)
            &&& 0 <= o.local < b1_contract_of(n).events.len()
            &&& o.event.m0 == b1_mem_at(clean, i) && o.event.m1 == b1_mem_at(clean, i + 1)
            &&& o.event.loads == views_footprint(
                o.event.m0,
                b1_args(k),
                b1_contract_of(n).events[o.local as int].reads,
            )
            &&& o.event.stores == views_write_bytes(
                o.event.m0,
                b1_args(k),
                b1_contract_of(n).events[o.local as int].writes,
            )
        }),
{
    reveal(b1_run_trace_op);
    reveal(b1_srec);
    lemma_b1_run_with(clean);
    lemma_b1_sidx_inv(i);
    let (k, t) = (b1_srec(i), b1_st(i));
    lemma_b1_ev_at_index(k, t);
    let (u, j) = b1_ev_at(k, t);
    lemma_b1_events_len(k, u);
    lemma_b1_unit_contract(k, u);
    assert(b1_run_with(clean).invocations[k as int] == b1_run_record(clean, k));
}

/// Every memory of the runs holds the decode steps' page-table rows.
pub proof fn lemma_mem_rows(clean: bool, i: nat, k: nat)
    requires
        2 <= k <= 3,
    ensures
        b1_pt_row_stored(b1_mem_at(clean, i), 0, k),
{
    lemma_b1_img_pt_rows(clean, i >= 17, i >= 34, k);
}

/// The ops of the decode steps are 4 to 37.
pub proof fn lemma_decode_op(clean: bool, i: nat)
    requires
        i < 38,
        b1_run_with(clean).trace.ops[i as int].step >= 2,
    ensures
        i >= 4,
{
    reveal(b1_srec);
    reveal(b1_run_trace_op);
    lemma_b1_run_with(clean);
    assert(b1_run_with(clean).trace.ops[i as int] == b1_run_trace_op(clean, i));
}

/// **The miniature's ownership**: `unordered_invocations_disjoint` for both runs. The host waits
/// for each op before the next, so happens-before orders any two ops and the clause has no pair to
/// speak of.
pub proof fn lemma_b1_run_ownership_ok(clean: bool)
    ensures
        unordered_invocations_disjoint(b1_deployment(), b1_run_with(clean)),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_with(clean);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] unordered(
            d,
            r,
            i,
            i2,
        ) implies op_writes(d, r, i).disjoint(op_consults(d, r, i2)) by {
        if i < i2 {
            lemma_b1_happens_before(clean, i, i2);
        } else if i2 < i {
            lemma_b1_happens_before(clean, i2, i);
        }
    }
}

/// **No data race in the miniature** (`contracts_apart`), for both runs and for the same reason: no
/// two different ops are unordered.
pub proof fn lemma_b1_run_apart(clean: bool)
    ensures
        contracts_apart(b1_deployment(), b1_run_with(clean)),
{
    reveal(contracts_apart);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_with(clean);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() implies !#[trigger] ops_unordered(
        d,
        r,
        i,
        i2,
    ) by {
        if i < i2 {
            lemma_b1_happens_before(clean, i, i2);
        } else if i2 < i {
            lemma_b1_happens_before(clean, i2, i);
        }
    }
}

} // verus!
