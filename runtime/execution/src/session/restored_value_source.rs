//! **Where a value restored from the host's memory comes from** (`lemma_restored_value_source`):
//! the record that restores it to the GPU finds in its slot what one earlier record, the offload,
//! left there.
//!
//! The general proof about cells (`cell_join`) needs one address for a buffer in all records. A
//! buffer in the host's memory is a slot instead, and each record that uses it has that slot's
//! address as the buffer's base. So this proof has no store and no history. It names the earlier
//! record (`RestoredValue::offload_record`), and `restored_value_offloaded` ties the two records:
//! the plans say the same value of both (`same_copied_value`, from plan-values), both have the same
//! slot, each row names the same step in both, and no record between them stored into the slot.
//!
//! This file does not say that the offload finished. The core's theorem asks that of every record
//! that is named (`invocations_complete`).
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::{AssertData, DeploymentData, PlanData, ViewData},
    coral_plan_dataflow::host_copies::{
        buffer_of, same_copied_value, in_piece, names_by, numbers, same_for_all, same_offsets,
    },
    coral_plan_dataflow::page_copies::param,
    coral_spec::execution::plan_verifier::*,
    coral_spec::model::graph::{StepId, ValueId},
    coral_spec::execution::memory::*,
    coral_spec::execution::run::emissions_explained::points::{
        entry_carried, point_carried, points_sourced,
    },
    coral_spec::execution::run::*,
};
use coral_plan_dataflow::host_copies::CopyPositionParams;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{TargetName, View}; // the view of a buffer, not the trait of that name
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The value of parameter `p` in a record's arguments.
spec fn number_of(args: Args, p: u64) -> int {
    args.ints[ParamId(p as nat)]
}

/// The step whose value is in row `i` of the page that record `s` copies.
// verus-lint: allow(no-new-open-spec): one lookup, which the session shows of its two records
pub open spec fn names_row(s: PlanInvocation, k: CopyPositionParams, i: int) -> Option<StepId> {
    if s.names.contains_key(k.key(s.args, i)) {
        Some(s.names[k.key(s.args, i)])
    } else {
        None
    }
}

/// What the session says of a restored value: which record left it, and by which of its facts.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct RestoredValue {
    /// The record that offloaded it.
    pub offload_record: int,
    /// The exit fact of that record.
    pub offload_exit_fact: int,
    /// How the record that restores the value names the rows.
    pub restore_params: CopyPositionParams,
    /// How the record that offloaded it names the rows.
    pub offload_params: CopyPositionParams,
    /// The number of bytes in the slot.
    pub bytes: nat,
}

/// The element that fact `t` names has a value at each point of the box.
#[verifier::opaque]
pub open spec fn has_elements(args: Args, v: View, t: TargetName) -> bool {
    forall|p: Point| #[trigger]
        in_box(args, p, v.rank, v.bounds) ==> eval_linear(args, p, t.element.linear) is Some
}

/// Each cell of the view lies in the first `bytes` bytes of its buffer.
#[verifier::opaque]
pub open spec fn in_slot(args: Args, v: View, bytes: nat) -> bool {
    forall|p: Point| #[trigger]
        in_box(args, p, v.rank, v.bounds) ==> (eval_linear(
            args,
            p,
            v.cells[0].offset.linear,
        ) matches Some(o) && 0 <= o && o + v.cells[0].dtype.width <= bytes)
}

/// **Entry fact `at.1` of record `at.0` finds in its slot what record `z.j` left there**, by that
/// record's exit fact `z.y`.
#[verifier::opaque]
pub open spec fn restored_value_offloaded(
    d: Deployment,
    r: Run,
    at: (int, int),
    z: RestoredValue,
) -> bool {
    let (sk, sj) = (r.invocations[at.0], r.invocations[z.offload_record]);
    &&& 0 <= z.offload_record < at.0 < r.invocations.len() && 0 <= at.1 < entry_of(d, r, at.0).len()
        && 0 <= z.offload_exit_fact < exit_of(d, r, z.offload_record).len()
    &&& same_copied_value(
        entry_of(d, r, at.0)[at.1],
        exit_of(d, r, z.offload_record)[z.offload_exit_fact],
        z.restore_params,
        z.offload_params,
    ) && z.restore_params.params_are_there(sk.args) && z.offload_params.params_are_there(sj.args)
    &&& entry_of(d, r, at.0)[at.1] matches MemAssert::Stores { view: v, target: t } && exit_of(
        d,
        r,
        z.offload_record,
    )[z.offload_exit_fact] matches MemAssert::Stores { view: w, .. } && {
        let (a, e) = (v.cells[0].buffer, w.cells[0].buffer);
        // One slot: the buffers of the two records have the same base address.
        &&& sk.args.base.contains_key(a) && sj.args.base.contains_key(e) && sk.args.base[a]
            == sj.args.base[e]
        // One name: each row is the same step in both records.
        &&& forall|i: int|
            0 <= i < v.bounds[0].constant ==> (#[trigger] names_row(
                sk,
                z.restore_params,
                i,
            )) is Some && names_row(sk, z.restore_params, i) == names_row(
                sj,
                z.offload_params,
                i,
            )
        // No record between the two stored a byte of the slot, and everything that is read lies in
        // the slot.
        &&& protected(r, z.offload_record, at.0, byte_range(sk.args.base[a], z.bytes)) && in_slot(
            sk.args,
            v,
            z.bytes,
        ) && has_elements(sk.args, v, t)
    }
}

/// A term without a variable is its constant.
proof fn lemma_number(args: Args, p: Point, l: Linear)
    requires
        l.terms.len() == 0 && l.stride_terms.len() == 0,
    ensures
        eval_linear(args, p, l) == Some(l.constant),
{
    assert(sum_terms(args, p, l.terms, 0) == Some(0int));
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
}

/// A term that loads no word equals its linear part, in any memory.
proof fn lemma_no_words(m: Mem, args: Args, p: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m, args, p, a) == eval_linear(args, p, a.linear),
{
    assert(sum_words(m, args, p, a.words, 0) == Some(0int));
}

/// A point in the box of one record is in the box of the other.
proof fn lemma_same_box(x: Args, y: Args, p: Point, n: nat, bounds: Seq<Linear>)
    requires
        numbers(bounds) && 0 < n && in_box(x, p, n, bounds),
    ensures
        in_box(y, p, n, bounds) && 0 <= p[0] < bounds[0].constant,
{
    reveal(numbers);
    assert forall|k: int| 0 <= k < n implies eval_linear(x, p, bounds[k]) == Some(
        bounds[k].constant,
    ) && #[trigger] eval_linear(y, p, bounds[k]) == Some(bounds[k].constant) by {
        assert(bounds[k].terms.len() == 0);
        lemma_number(x, p, bounds[k]);
        lemma_number(y, p, bounds[k]);
    }
    assert(eval_linear(x, p, bounds[0]) == Some(bounds[0].constant));
}

/// One more term with factor 1 adds the value of its variable to the sum.
proof fn lemma_term(args: Args, p: Point, ts: Seq<(int, Var)>, n: nat, before: int, x: int)
    requires
        0 < n <= ts.len() && sum_terms(args, p, ts, (n - 1) as nat) == Some(before) && ts[n - 1].0
            == 1 && var_val(args, p, ts[n - 1].1) == Some(x),
    ensures
        sum_terms(args, p, ts, n) == Some(before + x),
{
}

/// The key that a fact names at a point is that of the point's row.
proof fn lemma_key(m: Mem, args: Args, t: TargetName, k: CopyPositionParams, p: Point)
    requires
        names_by(t, k) && k.params_are_there(args) && p.len() > 0,
    ensures
        eval_affine(m, args, p, t.group) == Some(k.key(args, p[0]).group) && eval_affine(
            m,
            args,
            p,
            t.index,
        ) == Some(k.key(args, p[0]).index),
{
    reveal(names_by);
    let (g, i) = (t.group.linear, t.index.linear);
    lemma_no_words(m, args, p, t.group);
    lemma_no_words(m, args, p, t.index);
    assert(sum_terms(args, p, g.terms, 0) == Some(0int) && sum_terms(args, p, i.terms, 0) == Some(
        0int,
    ));
    assert(sum_strides(args, p, g.stride_terms, 0) == Some(0int) && sum_strides(
        args,
        p,
        i.stride_terms,
        0,
    ) == Some(0int));
    assert(g.terms[0] == (1int, param(k.row)) && i.terms[0] == (1int, param(k.first)) && i.terms[1]
        == (1int, Var::Dim(DimId(0))));
    lemma_term(args, p, g.terms, 1, 0, number_of(args, k.row));
    lemma_term(args, p, i.terms, 1, 0, number_of(args, k.first));
    lemma_term(args, p, i.terms, 2, number_of(args, k.first), p[0]);
}

/// If no record in between stored into a set of bytes, none stored into a subset of it.
proof fn lemma_kept_from(r: Run, j: int, k: int, few: ISet<Addr>, all: ISet<Addr>)
    requires
        protected(r, j, k, all) && few.subset_of(all),
    ensures
        protected(r, j, k, few),
{
    assert forall|k2: int, u: int, e: int|
        #![trigger r.invocations[k2].units[u].events[e]]
        j < k2 < k && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies r.invocations[k2].units[u].events[e].stores.disjoint(
    few) by {
        assert(r.invocations[k2].units[u].events[e].stores.disjoint(all));
    }
}

/// The views and targets of the two facts.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
ghost struct TwoViews {
    /// The entry fact's view and target.
    v: coral_spec::execution::memory::View,
    t: coral_spec::execution::memory::TargetName,
    /// The exit fact's view and target.
    w: coral_spec::execution::memory::View,
    s: coral_spec::execution::memory::TargetName,
}

/// The views and targets of the two facts that `restored_value_offloaded` ties.
spec fn two_views(d: Deployment, r: Run, at: (int, int), z: RestoredValue) -> TwoViews {
    let (a, e) = (entry_of(d, r, at.0)[at.1], exit_of(d, r, z.offload_record)[z.offload_exit_fact]);
    TwoViews { v: a->Stores_view, t: a->Stores_target, w: e->Stores_view, s: e->Stores_target }
}

/// **At a point of the box both records mean the same cell**, and no record between them stored
/// into it.
proof fn lemma_restored_cell(d: Deployment, r: Run, at: (int, int), z: RestoredValue, p: Point)
    requires
        restored_value_offloaded(d, r, at, z) && in_box(
            r.invocations[at.0].args,
            p,
            two_views(d, r, at, z).v.rank,
            two_views(d, r, at, z).v.bounds,
        ),
    ensures
        ({
            let (x, sk, sj) = (
                two_views(d, r, at, z),
                r.invocations[at.0],
                r.invocations[z.offload_record],
            );
            &&& cell_addr(invocation_entry(sk), sk.args, p, x.v.cells[0]) == cell_addr(
                invocation_exit(sj),
                sj.args,
                p,
                x.w.cells[0],
            )
            &&& cell_addr(invocation_entry(sk), sk.args, p, x.v.cells[0]) is Some
            &&& protected(
                r,
                z.offload_record,
                at.0,
                cells_bytes(invocation_exit(sj), sj.args, p, x.w.cells),
            )
        }),
{
    let (x, sk, sj) = (
        two_views(d, r, at, z),
        r.invocations[at.0],
        r.invocations[z.offload_record],
    );
    let (mk, mj, c, b) = (invocation_entry(sk), invocation_exit(sj), x.v.cells[0], x.w.cells[0]);
    reveal(restored_value_offloaded);
    assert(p.len() == x.v.rank && c.offset.words.len() == 0 && b.offset.words.len() == 0
        && x.w.cells.len() == 1 && c.dtype == b.dtype && same_offsets(
        c.offset.linear,
        b.offset.linear,
        z.offload_params,
        x.v.rank,
    )) by {
        reveal(same_copied_value);
    }
    lemma_no_words(mk, sk.args, p, c.offset);
    lemma_no_words(mj, sj.args, p, b.offset);
    assert(eval_linear(sk.args, p, c.offset.linear) == eval_linear(sj.args, p, b.offset.linear))
        by {
        reveal(same_offsets);
    }
    assert(eval_linear(sk.args, p, c.offset.linear) matches Some(o) && 0 <= o && o + c.dtype.width
        <= z.bytes) by {
        reveal(in_slot);
    }
    let few = cells_bytes(mj, sj.args, p, x.w.cells);
    let all = byte_range(sk.args.base[c.buffer], z.bytes);
    assert(few.subset_of(all)) by {
        assert forall|a: Addr| few.contains(a) implies all.contains(a) by {
            let i = choose|i: int|
                0 <= i < x.w.cells.len() && #[trigger] cell_bytes(
                    mj,
                    sj.args,
                    p,
                    x.w.cells[i],
                ).contains(a);
            assert(i == 0);
        }
    }
    lemma_kept_from(r, z.offload_record, at.0, few, all);
}

/// **At a point of the box both facts name the same element of the same step's value.**
proof fn lemma_restored_element(d: Deployment, r: Run, at: (int, int), z: RestoredValue, p: Point)
    requires
        restored_value_offloaded(d, r, at, z) && in_box(
            r.invocations[at.0].args,
            p,
            two_views(d, r, at, z).v.rank,
            two_views(d, r, at, z).v.bounds,
        ),
    ensures
        ({
            let (x, sk, sj) = (
                two_views(d, r, at, z),
                r.invocations[at.0],
                r.invocations[z.offload_record],
            );
            let (mk, mj) = (invocation_entry(sk), invocation_exit(sj));
            &&& in_box(sj.args, p, x.w.rank, x.w.bounds) && eval_linear(sk.args, p, x.v.lane)
                == eval_linear(sj.args, p, x.w.lane)
            &&& eval_affine(mk, sk.args, p, x.t.element) == eval_affine(mj, sj.args, p, x.s.element)
                && eval_affine(mk, sk.args, p, x.t.element) is Some
            &&& eval_affine(mk, sk.args, p, x.t.group) == Some(
                z.restore_params.key(sk.args, p[0]).group,
            ) && eval_affine(mk, sk.args, p, x.t.index) == Some(
                z.restore_params.key(sk.args, p[0]).index,
            )
            &&& eval_affine(mj, sj.args, p, x.s.group) == Some(
                z.offload_params.key(sj.args, p[0]).group,
            ) && eval_affine(mj, sj.args, p, x.s.index) == Some(
                z.offload_params.key(sj.args, p[0]).index,
            )
            &&& names_row(sk, z.restore_params, p[0]) is Some && names_row(
                sk,
                z.restore_params,
                p[0],
            ) == names_row(sj, z.offload_params, p[0])
        }),
{
    let (x, sk, sj) = (
        two_views(d, r, at, z),
        r.invocations[at.0],
        r.invocations[z.offload_record],
    );
    let (mk, mj) = (invocation_entry(sk), invocation_exit(sj));
    reveal(restored_value_offloaded);
    assert(numbers(x.v.bounds) && 0 < x.v.rank && x.w.rank == x.v.rank && x.w.bounds == x.v.bounds
        && x.w.lane == x.v.lane && x.s.element == x.t.element && x.t.element.words.len() == 0
        && names_by(x.t, z.restore_params) && names_by(x.s, z.offload_params) && same_for_all(
        x.v.lane,
        x.v.rank,
    ) && same_for_all(x.t.element.linear, x.v.rank)) by {
        reveal(same_copied_value);
    }
    lemma_same_box(sk.args, sj.args, p, x.v.rank, x.v.bounds);
    assert(eval_linear(sk.args, p, x.v.lane) == eval_linear(sj.args, p, x.v.lane) && eval_linear(
        sk.args,
        p,
        x.t.element.linear,
    ) == eval_linear(sj.args, p, x.t.element.linear)) by {
        reveal(same_for_all);
    }
    lemma_no_words(mk, sk.args, p, x.t.element);
    lemma_no_words(mj, sj.args, p, x.t.element);
    assert(eval_linear(sk.args, p, x.t.element.linear) is Some) by {
        reveal(has_elements);
    }
    lemma_key(mk, sk.args, x.t, z.restore_params, p);
    lemma_key(mj, sj.args, x.s, z.offload_params, p);
    assert(names_row(sk, z.restore_params, p[0]) is Some && names_row(sk, z.restore_params, p[0])
        == names_row(sj, z.offload_params, p[0]));
}

/// The step and the element that a fact names at a point, by the row names of its record.
proof fn lemma_restored_id(
    m: Mem,
    st: PlanInvocation,
    t: TargetName,
    k: CopyPositionParams,
    p: Point,
)
    requires
        eval_affine(m, st.args, p, t.group) == Some(k.key(st.args, p[0]).group) && eval_affine(
            m,
            st.args,
            p,
            t.index,
        ) == Some(k.key(st.args, p[0]).index),
        eval_affine(m, st.args, p, t.element) is Some && names_row(st, k, p[0]) is Some,
    ensures
        target_id(m, st.args, st.names, t, p) == Some(
            (
                ValueId { step: names_row(st, k, p[0])->0, node: t.node },
                eval_affine(m, st.args, p, t.element)->0,
            ),
        ),
{
}

/// What the plans say of the two facts: one codec, one cell each with the same type, one node, and
/// no guard at the exit.
proof fn lemma_restored_forms(d: Deployment, r: Run, at: (int, int), z: RestoredValue)
    requires
        restored_value_offloaded(d, r, at, z),
    ensures
        entry_of(d, r, at.0)[at.1] is Stores && exit_of(
            d,
            r,
            z.offload_record,
        )[z.offload_exit_fact] is Stores,
        ({
            let x = two_views(d, r, at, z);
            &&& x.v.codec == x.w.codec && x.v.cells.len() == 1 && x.w.cells.len() == 1
                && x.v.cells[0].dtype == x.w.cells[0].dtype
            &&& x.t.node == x.s.node && x.w.guards.len() == 0
        }),
{
    reveal(restored_value_offloaded);
    reveal(same_copied_value);
}

/// What `point_carried` asks of the cells of the two views at a point: they have the same address,
/// and no record between the two stored there.
#[verifier::opaque]
spec fn cells_carried(r: Run, jk: (int, int), x: TwoViews, p: Point) -> bool {
    let (sj, sk) = (r.invocations[jk.0], r.invocations[jk.1]);
    &&& forall|c: int|
        0 <= c < x.w.cells.len() ==> #[trigger] x.v.cells[c].dtype == x.w.cells[c].dtype
            && cell_addr(invocation_entry(sk), sk.args, p, x.v.cells[c]) == cell_addr(
            invocation_exit(sj),
            sj.args,
            p,
            x.w.cells[c],
        )
    &&& protected(r, jk.0, jk.1, cells_bytes(invocation_exit(sj), sj.args, p, x.w.cells))
}

/// What `point_carried` asks of the guards and the lane at a point, and of the step and the element
/// that it names.
#[verifier::opaque]
spec fn names_carried(sj: PlanInvocation, sk: PlanInvocation, x: TwoViews, p: Point) -> bool {
    &&& point_ok(invocation_exit(sj), sj.args, x.w, p) && eval_linear(sk.args, p, x.v.lane)
        == eval_linear(sj.args, p, x.w.lane)
    &&& target_id(invocation_exit(sj), sj.args, sj.names, x.s, p) is Some && target_id(
        invocation_entry(sk),
        sk.args,
        sk.names,
        x.t,
        p,
    ) == target_id(invocation_exit(sj), sj.args, sj.names, x.s, p)
}

/// `cells_carried`, from the one cell of each view.
proof fn lemma_restored_cells(d: Deployment, r: Run, at: (int, int), z: RestoredValue, p: Point)
    requires
        restored_value_offloaded(d, r, at, z) && in_box(
            r.invocations[at.0].args,
            p,
            two_views(d, r, at, z).v.rank,
            two_views(d, r, at, z).v.bounds,
        ),
    ensures
        cells_carried(r, (z.offload_record, at.0), two_views(d, r, at, z), p),
{
    lemma_restored_forms(d, r, at, z);
    lemma_restored_cell(d, r, at, z, p);
    reveal(cells_carried);
}

/// `names_carried`, from `restored_value_offloaded`.
proof fn lemma_restored_target(d: Deployment, r: Run, at: (int, int), z: RestoredValue, p: Point)
    requires
        restored_value_offloaded(d, r, at, z) && in_box(
            r.invocations[at.0].args,
            p,
            two_views(d, r, at, z).v.rank,
            two_views(d, r, at, z).v.bounds,
        ),
    ensures
        names_carried(
            r.invocations[z.offload_record],
            r.invocations[at.0],
            two_views(d, r, at, z),
            p,
        ),
{
    let (x, sk, sj) = (
        two_views(d, r, at, z),
        r.invocations[at.0],
        r.invocations[z.offload_record],
    );
    lemma_restored_forms(d, r, at, z);
    lemma_restored_element(d, r, at, z, p);
    lemma_restored_id(invocation_entry(sk), sk, x.t, z.restore_params, p);
    lemma_restored_id(invocation_exit(sj), sj, x.s, z.offload_params, p);
    reveal(names_carried);
}

/// `point_carried`, from its clauses.
proof fn lemma_point_put(d: Deployment, r: Run, at: (int, int), z: RestoredValue, p: Point)
    requires
        entry_of(d, r, at.0)[at.1] is Stores && exit_of(
            d,
            r,
            z.offload_record,
        )[z.offload_exit_fact] is Stores,
        two_views(d, r, at, z).v.codec == two_views(d, r, at, z).w.codec && two_views(
            d,
            r,
            at,
            z,
        ).v.cells.len() == two_views(d, r, at, z).w.cells.len(),
        cells_carried(r, (z.offload_record, at.0), two_views(d, r, at, z), p) && names_carried(
            r.invocations[z.offload_record],
            r.invocations[at.0],
            two_views(d, r, at, z),
            p,
        ),
    ensures
        point_carried(d, r, at, p, z.offload_record, z.offload_exit_fact, p),
{
    reveal(cells_carried);
    reveal(names_carried);
    reveal(point_carried);
}

/// **The source of each point is the same point of the offloaded value.**
proof fn lemma_restored_point(d: Deployment, r: Run, at: (int, int), z: RestoredValue, p: Point)
    requires
        restored_value_offloaded(d, r, at, z),
        entry_of(d, r, at.0)[at.1] matches MemAssert::Stores { view, .. } && in_box(
            r.invocations[at.0].args,
            p,
            view.rank,
            view.bounds,
        ),
    ensures
        point_carried(d, r, at, p, z.offload_record, z.offload_exit_fact, p),
{
    lemma_restored_forms(d, r, at, z);
    lemma_restored_cells(d, r, at, z, p);
    lemma_restored_target(d, r, at, z, p);
    lemma_point_put(d, r, at, z, p);
}

/// **A value restored from the host's memory has its source**: the exit fact of the record that
/// offloaded it.
pub proof fn lemma_restored_value_source(d: Deployment, r: Run, at: (int, int), z: RestoredValue)
    requires
        restored_value_offloaded(d, r, at, z),
    ensures
        entry_sourced(d, r, at.0, at.1),
{
    let ((k, x), sk) = (at, r.invocations[at.0]);
    assert(0 <= z.offload_record < k && 0 <= z.offload_exit_fact < exit_of(
        d,
        r,
        z.offload_record,
    ).len() && entry_of(d, r, k)[x] is Stores) by {
        reveal(restored_value_offloaded);
        reveal(same_copied_value);
    }
    if let MemAssert::Stores { view, target } = entry_of(d, r, k)[x] {
        assert(view.guards.len() == 0) by {
            reveal(restored_value_offloaded);
            reveal(same_copied_value);
        }
        assert forall|p: Point| #[trigger]
            in_box(sk.args, p, view.rank, view.bounds) implies guards_defined(
            invocation_entry(sk),
            sk.args,
            p,
            view.guards,
        ) && (guards_hold(invocation_entry(sk), sk.args, p, view.guards) ==> exists|
            j: int,
            y: int,
            p0: Point,
        |
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                d,
                r,
                (k, x),
                p,
                j,
                y,
                p0,
            )) by {
            lemma_restored_point(d, r, at, z, p);
            assert(point_carried(d, r, (k, x), p, z.offload_record, z.offload_exit_fact, p));
        }
    }
    reveal(points_sourced);
    reveal(entry_carried);
}

// ---------------------------------------------------------------- From what the session keeps
/// **Both records use one slot, and nothing was stored there in between**: the host cache buffer
/// `ae.0` of record `jk.1` has the same base address as the host cache buffer `ae.1` of record
/// `jk.0`, and no record between the two stored into its first `n` bytes. The path shows this,
/// since it knows the slots and every record in between.
#[verifier::opaque]
pub open spec fn slot_kept(r: Run, jk: (int, int), ae: (BufferId, BufferId), n: nat) -> bool {
    let (sj, sk) = (r.invocations[jk.0], r.invocations[jk.1]);
    &&& sk.args.base.contains_key(ae.0) && sj.args.base.contains_key(ae.1) && sk.args.base[ae.0]
        == sj.args.base[ae.1]
    &&& protected(r, jk.0, jk.1, byte_range(sk.args.base[ae.0], n))
}

/// **What the plans say of the two facts**, for any records: they are about the same value, and all
/// of it lies in the first `z.bytes` bytes.
// verus-lint: allow(no-new-open-spec): two opaque facts of the plans, which the session keeps with the record
pub open spec fn facts_in_host_cache(a: AssertData, e: AssertData, z: RestoredValue) -> bool {
    same_copied_value(a.den(), e.den(), z.restore_params, z.offload_params) && in_piece(
        a.den(),
        z.bytes as int,
    )
}

/// **Entry fact `at.1` of record `at.0` has its source**, by the plan data `dx`. The plans say that
/// both facts are about one value, the session that each row has one name in both records, and the
/// path that both use one slot.
pub proof fn lemma_restored_fact_sourced(
    dx: DeploymentData,
    r: Run,
    at: (int, int),
    z: RestoredValue,
)
    requires
        0 <= z.offload_record < at.0 < r.invocations.len() && r.invocations[at.0].plan
            < dx.plans@.len() && r.invocations[z.offload_record].plan < dx.plans@.len(),
        0 <= at.1 < dx.plans@[r.invocations[at.0].plan as int].entry@.len() && 0
            <= z.offload_exit_fact
            < dx.plans@[r.invocations[z.offload_record].plan as int].exit@.len(),
        facts_in_host_cache(
            dx.plans@[r.invocations[at.0].plan as int].entry@[at.1],
            dx.plans@[r.invocations[z.offload_record].plan as int].exit@[z.offload_exit_fact],
            z,
        ),
        z.restore_params.params_are_there(r.invocations[at.0].args)
            && z.offload_params.params_are_there(r.invocations[z.offload_record].args),
        forall|i: int|
            0 <= i
                < dx.plans@[r.invocations[at.0].plan as int].entry@[at.1].den()->Stores_view.bounds[0].constant
                ==> (#[trigger] names_row(r.invocations[at.0], z.restore_params, i)) is Some
                && names_row(r.invocations[at.0], z.restore_params, i) == names_row(
                r.invocations[z.offload_record],
                z.offload_params,
                i,
            ),
        slot_kept(
            r,
            (z.offload_record, at.0),
            (
                BufferId(buffer_of(dx.plans@[r.invocations[at.0].plan as int].entry@[at.1]) as nat),
                BufferId(
                    buffer_of(
                        dx.plans@[r.invocations[z.offload_record].plan as int].exit@[z.offload_exit_fact],
                    ) as nat,
                ),
            ),
            z.bytes,
        ),
    ensures
        entry_sourced(dx.den(), r, at.0, at.1),
{
    let (p, o) = (
        dx.plans@[r.invocations[at.0].plan as int],
        dx.plans@[r.invocations[z.offload_record].plan as int],
    );
    let (a, e) = (p.entry@[at.1], o.exit@[z.offload_exit_fact]);
    assert(entry_of(dx.den(), r, at.0)[at.1] == a.den() && entry_of(dx.den(), r, at.0).len()
        == p.entry@.len() && exit_of(dx.den(), r, z.offload_record)[z.offload_exit_fact] == e.den()
        && exit_of(dx.den(), r, z.offload_record).len() == o.exit@.len()) by {
        reveal(PlanData::den);
        assert(dx.den().plans[r.invocations[at.0].plan as int] == p.den()
            && dx.den().plans[r.invocations[z.offload_record].plan as int] == o.den());
    }
    assert(a.den() is Stores && e.den() is Stores && a.den()->Stores_view.cells.len() == 1
        && e.den()->Stores_view.cells.len() == 1 && a.den()->Stores_view.rank
        == e.den()->Stores_view.rank) by {
        reveal(same_copied_value);
    }
    lemma_buffer_of(a);
    lemma_buffer_of(e);
    let (v, t) = (a.den()->Stores_view, a.den()->Stores_target);
    assert(in_slot(r.invocations[at.0].args, v, z.bytes) && has_elements(
        r.invocations[at.0].args,
        v,
        t,
    )) by {
        reveal(in_piece);
        reveal(in_slot);
        reveal(has_elements);
    }
    assert(restored_value_offloaded(dx.den(), r, at, z)) by {
        reveal(slot_kept);
        reveal(restored_value_offloaded);
    }
    lemma_restored_value_source(dx.den(), r, at, z);
}

/// The buffer of a fact's one cell is the same in the plan's data and in its denotation.
proof fn lemma_buffer_of(a: AssertData)
    requires
        a.den() is Stores && a.den()->Stores_view.cells.len() == 1,
    ensures
        a.den()->Stores_view.cells[0].buffer == BufferId(buffer_of(a) as nat),
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    assert(a is Stores);
    assert(a.den()->Stores_view.cells[0] == a->Stores_view.cells@[0].den());
}

} // verus!
