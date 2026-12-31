//! **Whether a unit copies a block of a GPU's bytes elsewhere, asked of the plan's data**
//! (`check_copied_out`): a page to the host's memory. The copy's event may write one block of
//! bytes, and each of its outputs lies in the block just where its input lies in the block that the
//! copy reads. Then it has a result, whatever the page holds (`block_copy`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::block_copy::*;
use super::frame::*;
use super::homes::*;
use super::met::*;
use coral_runtime_session::execution_state::serial::build::*;
use coral_runtime_session::execution_state::serial::can::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::values::can_good;
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The form
/// The terms from number `i` on are of the first `n` parameters.
pub open spec fn params_from(ts: Seq<(int, Var)>, i: int, n: nat) -> bool {
    forall|x: int| i <= x < ts.len() ==> ((#[trigger] ts[x]).1 matches Var::Param(p) && p.0 < n)
}

/// The terms `a` from number `i` on are the terms `b` from number `j` on.
pub open spec fn same_tail(a: Seq<(int, Var)>, i: int, b: Seq<(int, Var)>, j: int) -> bool {
    a.len() - i == b.len() - j && forall|x: int|
        i <= x < a.len() ==> #[trigger] a[x] == b[x - i + j]
}

/// One cell of one byte a point, in a row, from a place that the parameters say.
pub open spec fn byte_cells(cs: Seq<Cell>, params: nat) -> bool {
    let l = cs[0].offset.linear;
    &&& cs.len() == 1 && cs[0].dtype.width == 1 && cs[0].offset.words.len() == 0
    &&& l.constant == 0 && l.stride_terms.len() == 0 && l.terms.len() >= 1
    &&& l.terms[0] == (1int, Var::Dim(DimId(0))) && params_from(l.terms, 1, params)
}

/// The view has `n` points in one row, and no guard.
pub open spec fn byte_row(v: View, n: nat) -> bool {
    v.rank == 1 && v.bounds.len() == 1 && v.bounds[0] == lin_c(n as int) && v.guards.len() == 0
}

/// The bound is a number.
pub open spec fn is_number(l: Linear) -> bool {
    l.terms.len() == 0 && l.stride_terms.len() == 0
}

/// How many terms of the offset `l` say where in the block its cell is. The others are those of the
/// block `r`.
pub open spec fn own_terms(l: Linear, r: Cell) -> int {
    l.terms.len() - (r.offset.linear.terms.len() - 1)
}

/// Cell `c` stands in the block of `r`: its last terms are those that say where the block is.
pub open spec fn in_block(c: Cell, r: Cell) -> bool {
    let l = c.offset.linear;
    &&& c.buffer == r.buffer && c.offset.words.len() == 0 && l.stride_terms.len() == 0
    &&& own_terms(l, r) >= 0 && same_tail(l.terms, own_terms(l, r), r.offset.linear.terms, 1)
}

/// The cell `c` of each point of the box is in the block's `n` bytes.
#[verifier::opaque]
pub open spec fn stays_in(c: Cell, r: Cell, bounds: Seq<Linear>, n: nat) -> bool {
    let l = c.offset.linear;
    forall|args: Args, pt: Point| #[trigger]
        in_box(args, pt, 3, bounds) ==> (sum_terms(
            args,
            pt,
            l.terms,
            own_terms(l, r) as nat,
        ) matches Some(a) && 0 <= l.constant + a && l.constant + a + c.dtype.width <= n)
}

/// **Output `x` has each element of port `q`, in the block of `w` just where the port has it in the
/// block of `r`.**
#[verifier::opaque]
pub open spec fn moved_with(q: Port, x: Output, r: Cell, w: Cell, n: nat) -> bool {
    let (v, u) = (q.view, x.view);
    let (c, e) = (v.cells[0], u.cells[0]);
    let own = own_terms(c.offset.linear, r);
    &&& v.rank == 3 && v.bounds.len() == 3 && u.rank == 3 && u.bounds == v.bounds
    &&& v.guards.len() == 0 && u.guards.len() == 0 && v.cells.len() == 1 && u.cells.len() == 1
    &&& c.dtype == e.dtype && v.codec == u.codec && v.lane == u.lane && plain_read(v)
    &&& q.zero.len() == 0 && q.pin.get() is None && q.members.linear == v.bounds[1]
    &&& q.members.words.len() == 0 && is_number(v.bounds[1]) && is_number(v.bounds[2])
    &&& in_block(c, r) && in_block(e, w) && own_terms(e.offset.linear, w) == own
    &&& c.offset.linear.constant == e.offset.linear.constant && forall|t: int|
        0 <= t < own ==> #[trigger] c.offset.linear.terms[t] == e.offset.linear.terms[t]
    &&& stays_in(c, r, v.bounds, n)
}

/// The cell of the block that the copy reads.
pub open spec fn from_cell(k: KernelContract) -> Cell {
    k.events[0].reads[0].cells[0]
}

/// The cell of the block that it writes.
pub open spec fn to_cell(k: KernelContract) -> Cell {
    k.events[0].writes[0].write_units[0]
}

/// **The contract copies one block of `n` bytes to another, and each of its outputs is one input,
/// moved with the block.**
#[verifier::opaque]
pub open spec fn copies_block(k: KernelContract, params: nat, n: nat) -> bool {
    let e = k.events[0];
    &&& k.events.len() == 1 && e.launches.len() <= 1 && e.int_pre.len() == 0 && e.int_post.len()
        == 0
    &&& k.body.len() == 0 && e.reads.len() == 1 && e.writes.len() == 1
    &&& byte_row(e.reads[0], n) && byte_row(e.writes[0], n)
    &&& byte_cells(e.reads[0].cells, params) && byte_cells(e.writes[0].write_units, params)
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Input(p)
            && p < k.inputs.len() && moved_with(
            k.inputs[p as int],
            k.outputs[o],
            from_cell(k),
            to_cell(k),
            n,
        ))
}

// ---------------------------------------------------------------- Where the blocks are
/// The sum of `n` terms from number `i` on, which read no coordinate.
pub open spec fn param_sum(args: Args, ts: Seq<(int, Var)>, i: int, n: nat) -> Option<int>
    decreases n,
{
    if n == 0 {
        Some(0)
    } else {
        match (
            param_sum(args, ts, i, (n - 1) as nat),
            var_val(args, Seq::empty(), ts[i + n - 1].1),
        ) {
            (Some(r), Some(x)) => Some(r + ts[i + n - 1].0 * x),
            _ => None,
        }
    }
}

/// Parameters in their ranges have a sum, and it is what these terms add at every point.
proof fn lemma_param_sum(args: Args, pt: Point, ts: Seq<(int, Var)>, i: int, n: nat, ps: Seq<Ivl>)
    requires
        0 <= i && i + n <= ts.len() && params_from(ts, i, ps.len()) && params_in(args, ps),
    ensures
        param_sum(args, ts, i, n) is Some,
        sum_terms(args, pt, ts, i as nat) matches Some(a) ==> sum_terms(
            args,
            pt,
            ts,
            (i + n) as nat,
        ) == Some(a + param_sum(args, ts, i, n)->0),
    decreases n,
{
    if n > 0 {
        lemma_param_sum(args, pt, ts, i, (n - 1) as nat, ps);
        lemma_params_ints(args, ps);
        assert(ts[i + n - 1].1 is Param);
    }
}

/// The same terms have the same sum.
proof fn lemma_same_sum(args: Args, a: Seq<(int, Var)>, i: int, b: Seq<(int, Var)>, j: int, n: nat)
    requires
        same_tail(a, i, b, j) && 0 <= i && i + n <= a.len(),
    ensures
        param_sum(args, a, i, n) == param_sum(args, b, j, n),
    decreases n,
{
    if n > 0 {
        lemma_same_sum(args, a, i, b, j, (n - 1) as nat);
        assert(a[i + n - 1] == b[j + n - 1]);
    }
}

/// The first `n` terms of two lists that are alike there have the same sum.
proof fn lemma_same_start(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= a.len() && n <= b.len() && forall|t: int| 0 <= t < n ==> #[trigger] a[t] == b[t],
    ensures
        sum_terms(args, pt, a, n) == sum_terms(args, pt, b, n),
    decreases n,
{
    if n > 0 {
        lemma_same_start(args, pt, a, b, (n - 1) as nat);
        assert(a[n - 1] == b[n - 1]);
    }
}

/// The first byte of the block that the cell `c` runs through.
pub open spec fn block_at(args: Args, c: Cell) -> Addr {
    let ts = c.offset.linear.terms;
    addr_plus(args.base[c.buffer], param_sum(args, ts, 1, (ts.len() - 1) as nat)->0)
}

/// Point `d` of the row is byte `d` of the block.
proof fn lemma_byte_at(m: Mem, args: Args, cs: Seq<Cell>, ps: Seq<Ivl>, d: int)
    requires
        byte_cells(cs, ps.len()) && params_in(args, ps) && args.base.contains_key(cs[0].buffer),
    ensures
        cell_addr(m, args, seq![d], cs[0]) == Some(addr_plus(block_at(args, cs[0]), d)),
{
    let ts = cs[0].offset.linear.terms;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(var_val(args, seq![d], ts[0].1) == Some(d));
    vstd::arithmetic::mul::lemma_mul_basics(d);
    assert(ts[0].0 * d == d);
    assert(sum_terms(args, seq![d], ts, 0) == Some(0int));
    assert(sum_terms(args, seq![d], ts, 1) == Some(d));
    lemma_param_sum(args, seq![d], ts, 1, (ts.len() - 1) as nat, ps);
}

/// A cell that stands in the block of `r` is as far into it as its own terms say.
proof fn lemma_cell_at(m: Mem, args: Args, pt: Point, c: Cell, rs: Seq<Cell>, ps: Seq<Ivl>)
    requires
        byte_cells(rs, ps.len()) && in_block(c, rs[0]) && params_in(args, ps)
            && args.base.contains_key(rs[0].buffer),
        sum_terms(
            args,
            pt,
            c.offset.linear.terms,
            own_terms(c.offset.linear, rs[0]) as nat,
        ) is Some,
    ensures
        cell_addr(m, args, pt, c) == Some(
            addr_plus(
                block_at(args, rs[0]),
                c.offset.linear.constant + sum_terms(
                    args,
                    pt,
                    c.offset.linear.terms,
                    own_terms(c.offset.linear, rs[0]) as nat,
                )->0,
            ),
        ),
{
    let (ts, r) = (c.offset.linear.terms, rs[0].offset.linear.terms);
    let (own, n) = (own_terms(c.offset.linear, rs[0]), (r.len() - 1) as nat);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(params_from(ts, own, ps.len())) by {
        assert forall|x: int| own <= x < ts.len() implies ((#[trigger] ts[x]).1 matches Var::Param(
            p,
        ) && p.0 < ps.len()) by {
            assert(ts[x] == r[x - own + 1]);
        }
    }
    lemma_param_sum(args, pt, ts, own, n, ps);
    lemma_same_sum(args, ts, own, r, 1, n);
}

// ---------------------------------------------------------------- The page's copy is one of a
// block
/// Each byte of the block is one point of the row `v`.
proof fn lemma_in_row(args: Args, v: View, n: nat, d: int)
    requires
        byte_row(v, n) && 0 <= d < n,
    ensures
        in_box(args, seq![d], v.rank, v.bounds),
{
    lemma_const_at(args, seq![d], n as int);
}

/// The block that it writes is one that its event may write.
proof fn lemma_stores_in(k: KernelContract, args: Args, ps: Seq<Ivl>, n: nat, m: Mem)
    requires
        copies_block(k, ps.len(), n) && params_in(args, ps),
        args.base.contains_key(to_cell(k).buffer),
    ensures
        byte_range(block_at(args, to_cell(k)), n).subset_of(
            views_write_bytes(m, args, k.events[0].writes),
        ),
{
    let (w, b) = (k.events[0].writes[0], block_at(args, to_cell(k)));
    assert(byte_row(w, n) && byte_cells(w.write_units, ps.len()) && k.events[0].writes.len() == 1)
        by {
        reveal(copies_block);
    }
    assert forall|x: Addr| #[trigger] byte_range(b, n).contains(x) implies views_write_bytes(
        m,
        args,
        k.events[0].writes,
    ).contains(x) by {
        let d = x.offset - b.offset;
        lemma_byte_at(m, args, w.write_units, ps, d);
        lemma_in_row(args, w, n, d);
        assert(cell_bytes(m, args, seq![d], w.write_units[0]).contains(x));
        assert(cells_bytes(m, args, seq![d], w.write_units).contains(x));
        assert(point_ok(m, args, w, seq![d]));
        assert(view_write_bytes(m, args, k.events[0].writes[0]).contains(x));
    }
}

/// Both cells of a value stand at the same place of their blocks, and in them.
proof fn lemma_same_place(
    (q, x): (Port, Output),
    (rs, ws): (Seq<Cell>, Seq<Cell>),
    args: Args,
    ps: Seq<Ivl>,
    n: nat,
    pt: Point,
) -> (at: int)
    requires
        moved_with(q, x, rs[0], ws[0], n) && in_box(args, pt, 3, x.view.bounds),
        byte_cells(rs, ps.len()) && byte_cells(ws, ps.len()) && params_in(args, ps),
        args.base.contains_key(rs[0].buffer) && args.base.contains_key(ws[0].buffer),
    ensures
        stands_at(
            (q.view.cells[0], x.view.cells[0]),
            args,
            pt,
            (block_at(args, rs[0]), block_at(args, ws[0])),
            n,
            at,
        ),
{
    reveal(moved_with);
    let (c, e) = (q.view.cells[0], x.view.cells[0]);
    let own = own_terms(c.offset.linear, rs[0]) as nat;
    assert(sum_terms(args, pt, c.offset.linear.terms, own) matches Some(a) && 0
        <= c.offset.linear.constant + a && c.offset.linear.constant + a + c.dtype.width <= n) by {
        reveal(stays_in);
    }
    lemma_same_start(args, pt, c.offset.linear.terms, e.offset.linear.terms, own);
    assert forall|m: Mem|
        (#[trigger] cell_addr(m, args, pt, c)) == Some(
            addr_plus(
                block_at(args, rs[0]),
                c.offset.linear.constant + sum_terms(args, pt, c.offset.linear.terms, own)->0,
            ),
        ) by {
        lemma_cell_at(m, args, pt, c, rs, ps);
    }
    assert forall|m: Mem|
        (#[trigger] cell_addr(m, args, pt, e)) == Some(
            addr_plus(
                block_at(args, ws[0]),
                c.offset.linear.constant + sum_terms(args, pt, c.offset.linear.terms, own)->0,
            ),
        ) by {
        lemma_cell_at(m, args, pt, e, ws, ps);
    }
    c.offset.linear.constant + sum_terms(args, pt, c.offset.linear.terms, own)->0
}

/// A bound that is a number has that value everywhere.
proof fn lemma_number(args: Args, pt: Point, l: Linear)
    requires
        is_number(l),
    ensures
        eval_linear(args, pt, l) == Some(l.constant),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The member that it is of is one of the port's, and has as many elements as the box says.
proof fn lemma_in_member(
    (q, x): (Port, Output),
    (r, w): (Cell, Cell),
    n: nat,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        moved_with(q, x, r, w, n) && in_box(args, pt, 3, x.view.bounds),
    ensures
        q.view.rank == 3 && q.view.guards.len() == 0 && q.zero.len() == 0 && q.view.bounds
            == x.view.bounds,
        0 <= pt[1] < member_count(m, args, q, pt[0]),
        0 <= pt[2] < member_len(args, q.view, pt[0], pt[1]),
{
    reveal(moved_with);
    let (b1, b2) = (q.view.bounds[1], q.view.bounds[2]);
    lemma_number(args, pt, b1);
    lemma_number(args, pt, b2);
    lemma_number(args, seq![pt[0]], b1);
    lemma_number(args, seq![pt[0], pt[1]], b2);
    reveal_with_fuel(sum_words, 1);
}

/// Each output has its elements where its port has them.
proof fn lemma_same_places(
    (q, x): (Port, Output),
    (rs, ws): (Seq<Cell>, Seq<Cell>),
    args: Args,
    ps: Seq<Ivl>,
    n: nat,
)
    requires
        moved_with(q, x, rs[0], ws[0], n) && byte_cells(rs, ps.len()) && byte_cells(ws, ps.len()),
        params_in(args, ps) && args.base.contains_key(rs[0].buffer) && args.base.contains_key(
            ws[0].buffer,
        ),
    ensures
        same_places(q, x, args, (block_at(args, rs[0]), block_at(args, ws[0])), n),
{
    let ab = (block_at(args, rs[0]), block_at(args, ws[0]));
    let ce = (q.view.cells[0], x.view.cells[0]);
    assert forall|pt: Point| #[trigger] in_box(args, pt, 3, x.view.bounds) implies (exists|at: int|
     #[trigger]
        stands_at(ce, args, pt, ab, n, at)) && forall|m: Mem| #[trigger]
        in_member(q, args, m, pt) by {
        let at = lemma_same_place((q, x), (rs, ws), args, ps, n, pt);
        assert(stands_at(ce, args, pt, ab, n, at));
        assert forall|m: Mem| #[trigger] in_member(q, args, m, pt) by {
            lemma_in_member((q, x), (rs[0], ws[0]), n, m, args, pt);
        }
    }
    reveal(moved_with);
    reveal(same_places);
}

/// **A contract that copies a block copies it from the one place to the other.**
proof fn lemma_moves(k: KernelContract, args: Args, ps: Seq<Ivl>, n: nat)
    requires
        copies_block(k, ps.len(), n) && params_in(args, ps),
        args.base.contains_key(from_cell(k).buffer) && args.base.contains_key(to_cell(k).buffer),
    ensures
        moves_block(k, args, (block_at(args, from_cell(k)), block_at(args, to_cell(k))), n),
        k.events.len() == 1,
{
    let ab = (block_at(args, from_cell(k)), block_at(args, to_cell(k)));
    let e = k.events[0];
    assert forall|m: Mem|
        byte_range(ab.1, n).subset_of(#[trigger] views_write_bytes(m, args, e.writes)) by {
        lemma_stores_in(k, args, ps, n, m);
    }
    reveal(copies_block);
    assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).source is Input
        && 0 <= copy_source(k, o) < k.inputs.len() && same_places(
        k.inputs[copy_source(k, o)],
        k.outputs[o],
        args,
        ab,
        n,
    ) by {
        lemma_same_places(
            (k.inputs[copy_source(k, o)], k.outputs[o]),
            (e.reads[0].cells, e.writes[0].write_units),
            args,
            ps,
            n,
        );
    }
    reveal(moves_block);
}

// ---------------------------------------------------------------- The unit
/// **Unit `u` of plan `q` can go on well** at every argument that the plan admits, whatever the
/// GPUs hold and whatever the operators mean.
#[verifier::opaque]
pub open spec fn always_can(d: Deployment, q: nat, u: int) -> bool {
    forall|sem: Sem, args: Args, g: Mem|
        args_ok(d, q, args) ==> #[trigger] can_good(sem, d, q, u, args, g)
}

/// The unit's contract copies a block of bytes.
#[verifier::opaque]
pub open spec fn copies_a_block(d: Deployment, q: nat, u: int) -> bool {
    exists|params: nat, n: nat| #[trigger] copies_block(contract_of(d, q, u), params, n)
}

/// The unit copies a block, and so it can always go on well.
pub open spec fn block_shown(d: Deployment, q: nat, u: int) -> bool {
    always_can(d, q, u) && copies_a_block(d, q, u)
}

/// A contract that computes, or that writes its bytes by several at a time, is none of these.
pub proof fn lemma_no_block(d: Deployment, q: nat, u: int)
    requires
        contract_of(d, q, u).body.len() > 0 || to_cell(contract_of(d, q, u)).dtype.width != 1,
    ensures
        !copies_a_block(d, q, u),
{
    reveal(copies_a_block);
    reveal(copies_block);
}

/// It is so of a unit whose contract copies a block of a GPU's.
proof fn lemma_copy_can(d: DeploymentData, q: int, u: int, n: nat)
    requires
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        copies_block(contract_of(d.den(), q as nat, u), d.plans@[q].frame.params@.len(), n),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
        forall|args: Args| #[trigger]
            args_ok(d.den(), q as nat, args) ==> args.base.contains_key(
                from_cell(contract_of(d.den(), q as nat, u)).buffer,
            ) && args.base.contains_key(to_cell(contract_of(d.den(), q as nat, u)).buffer) && gpus(
                d.den().devices,
            ).contains(args.base[from_cell(contract_of(d.den(), q as nat, u)).buffer].device),
    ensures
        always_can(d.den(), q as nat, u),
{
    let (dd, k, f) = (d.den(), contract_of(d.den(), q as nat, u), d.plans@[q].frame);
    let near = gpus(dd.devices);
    assert forall|sem: Sem, args: Args, g: Mem|
        args_ok(dd, q as nat, args) implies #[trigger] can_good(sem, dd, q as nat, u, args, g) by {
        coral_plan_analysis::inside::lemma_frame_params(dd, q as nat, args, f);
        let m0 = choose|m0: Mem| #[trigger] gpus_hold(dd, m0, g);
        let ab = (block_at(args, from_cell(k)), block_at(args, to_cell(k)));
        let x = block_copy(ab, m0, n);
        lemma_moves(k, args, f.params@, n);
        assert forall|m: Mem| #[trigger] gpus_hold(dd, m, g) implies one_is_good(
            sem,
            k,
            args,
            x,
            IMap::empty(),
            m,
        ) by {
            assert(gpus_hold(dd, m0, g));
            lemma_gpus_agree(dd, m0, m, g, near);
            lemma_block_good(sem, k, args, ab, n, near, (m0, m));
        }
        lemma_unit_can(sem, (dd, q as nat, u), args, g, x, IMap::empty());
    }
    reveal(always_can);
}

// ---------------------------------------------------------------- Asked of the data
/// `params_from`.
fn check_params_from(l: &LinearData, i: usize, params: usize) -> (r: bool)
    ensures
        r ==> params_from(l.den().terms, i as int, params as nat),
{
    let mut x = i;
    while x < l.terms.len()
        invariant
            i <= x,
            forall|y: int|
                i <= y < x && y < l.terms@.len() ==> (
                #[trigger] l.den().terms[y].1 matches Var::Param(p) && p.0 < params),
        decreases l.terms@.len() - x,
    {
        match &l.terms[x].1 {
            VarData::Param(p) if p.0 < params as u64 => {},
            _ => return false,
        }
        assert(l.den().terms[x as int] == (
            l.terms@[x as int].0 as int,
            l.terms@[x as int].1.den(),
        ));
        x += 1;
    }
    true
}

/// Whether the terms `a` from number `i` on, `n` of them, are the terms `b` from number `j` on.
fn check_terms(a: &LinearData, i: usize, b: &LinearData, j: usize, n: usize) -> (r: bool)
    ensures
        r ==> i + n <= a.terms@.len() && j + n <= b.terms@.len() && forall|x: int|
            i <= x < i + n ==> #[trigger] a.den().terms[x] == b.den().terms[x - i + j],
{
    let (la, lb) = (a.terms.len(), b.terms.len());
    if i > la || j > lb || n > la - i || n > lb - j {
        return false;
    }
    let mut x: usize = 0;
    while x < n
        invariant
            la == a.terms@.len() && lb == b.terms@.len(),
            x <= n && i + n <= a.terms@.len() && j + n <= b.terms@.len(),
            forall|y: int|
                i <= y < i + x ==> #[trigger] a.den().terms[y] == b.den().terms[y - i + j],
        decreases n - x,
    {
        let (s, t) = (&a.terms[i + x], &b.terms[j + x]);
        if s.0 != t.0 || !var_eq(&s.1, &t.1) {
            return false;
        }
        assert(a.den().terms[i + x] == (s.0 as int, s.1.den()));
        assert(b.den().terms[j + x] == (t.0 as int, t.1.den()));
        x += 1;
    }
    true
}

/// `byte_cells`.
fn check_byte_cells(cs: &Vec<CellData>, params: usize) -> (r: bool)
    ensures
        r ==> byte_cells(cells_den(cs@), params as nat),
{
    if cs.len() != 1 {
        return false;
    }
    let (c, l) = (&cs[0], &cs[0].offset.linear);
    if c.width != 1 || !c.offset.words.is_empty() || l.constant != 0 || !l.stride_terms.is_empty()
        || l.terms.is_empty() {
        return false;
    }
    assert(cells_den(cs@)[0] == c.den());
    assert(l.den().terms[0] == (l.terms@[0].0 as int, l.terms@[0].1.den()));
    l.terms[0].0 == 1 && matches!(l.terms[0].1, VarData::Dim(0)) && check_params_from(l, 1, params)
}

/// `byte_row`, of as many points as it says.
fn check_byte_row(v: &ViewData) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> byte_row(v.den(), n as nat),
{
    proof {
        reveal(ViewData::den);
    }
    if v.rank != 1 || v.bounds.len() != 1 || !v.guards.is_empty() || v.bounds[0].constant < 0
        || !check_is_constant_linear(&v.bounds[0], v.bounds[0].constant as i128) {
        return None;
    }
    assert(v.den().bounds[0] == v.bounds@[0].den());
    Some(v.bounds[0].constant as u64)
}

/// `in_block`.
fn check_in_block(c: &CellData, r: &CellData) -> (ok: bool)
    ensures
        ok ==> in_block(c.den(), r.den()) && own_terms(c.offset.linear.den(), r.den())
            == c.offset.linear.terms@.len() - (r.offset.linear.terms@.len() - 1),
{
    let (l, b) = (&c.offset.linear, &r.offset.linear);
    if c.buffer.0 != r.buffer.0 || !c.offset.words.is_empty() || !l.stride_terms.is_empty()
        || b.terms.is_empty() || l.terms.len() < b.terms.len() - 1 {
        return false;
    }
    let n = b.terms.len() - 1;
    check_terms(l, l.terms.len() - n, b, 1, n)
}

/// `is_number`.
fn check_number(l: &LinearData) -> (r: bool)
    ensures
        r == is_number(l.den()),
{
    l.terms.is_empty() && l.stride_terms.is_empty()
}

/// `stays_in`.
fn check_stays_in(c: &CellData, r: &CellData, bounds: &Vec<LinearData>, n: u64) -> (ok: bool)
    requires
        own_terms(c.offset.linear.den(), r.den()) >= 0 && r.offset.linear.terms@.len() >= 1,
        c.offset.linear.stride_terms@.len() == 0,
    ensures
        ok ==> stays_in(c.den(), r.den(), linears_den(bounds@), n as nat),
{
    if bounds.len() != 3 {
        return false;
    }
    let mut ds: Vec<Ivl> = Vec::new();
    let mut d: usize = 0;
    while d < 3
        invariant
            d <= 3 && bounds@.len() == 3 && ds@.len() == d,
            forall|x: int|
                0 <= x < d ==> is_number((#[trigger] bounds@[x]).den()) && ds@[x].0 == 0 && ds@[x].1
                    + 1 == bounds@[x].constant,
        decreases 3 - d,
    {
        let b = &bounds[d];
        if !check_number(b) || b.constant < 1 {
            return false;
        }
        ds.push((0, b.constant - 1));
        d += 1;
    }
    let mut l = copy_linear(&c.offset.linear);
    let own = c.offset.linear.terms.len() - (r.offset.linear.terms.len() - 1);
    assert(l.terms@.len() == l.den().terms.len() && l.den().terms.len()
        == c.offset.linear.den().terms.len());
    let ghost whole = l;
    l.terms.truncate(own);
    let none: Vec<Ivl> = Vec::new();
    let Some(x) = linear_range(&l, &none, &ds) else {
        return false;
    };
    if x.0 < 0 || c.width > n || x.1 as i128 > (n - c.width) as i128 {
        return false;
    }
    proof {
        let (t, cl) = (l.den(), c.offset.linear.den());
        assert(t.stride_terms.len() == 0) by {
            assert(l.stride_terms@.len() == whole.den().stride_terms.len());
        }
        assert forall|args: Args, pt: Point| #[trigger]
            in_box(args, pt, 3, linears_den(bounds@)) implies (sum_terms(
            args,
            pt,
            cl.terms,
            own as nat,
        ) matches Some(a) && 0 <= cl.constant + a && cl.constant + a + c.width <= n) by {
            assert(in_ranges(args, pt, none@, ds@)) by {
                reveal(in_ranges);
                reveal(params_in);
                assert forall|y: int| 0 <= y < 3 implies within(#[trigger] pt[y], ds@[y]) by {
                    let b = linears_den(bounds@)[y];
                    assert(b == bounds@[y].den());
                    assert(eval_linear(args, pt, b) == Some(b.constant)) by {
                        reveal_with_fuel(sum_terms, 1);
                        reveal_with_fuel(sum_strides, 1);
                    }
                }
            }
            assert forall|y: int| 0 <= y < own implies #[trigger] t.terms[y] == cl.terms[y] by {
                assert(l.terms@[y] == whole.terms@[y]);
                assert(whole.den().terms[y] == cl.terms[y]);
            }
            lemma_same_start(args, pt, t.terms, cl.terms, own as nat);
            reveal_with_fuel(sum_strides, 1);
            assert(val_in(eval_linear(args, pt, t), x));
        }
        reveal(stays_in);
    }
    true
}

/// `moved_with`.
fn check_moved_with(q: &PortData, x: &OutputData, r: &CellData, w: &CellData, n: u64) -> (ok: bool)
    requires
        r.offset.linear.terms@.len() >= 1,
    ensures
        ok ==> moved_with(q.den(), x.den(), r.den(), w.den(), n as nat),
{
    let (v, u) = (&q.view, &x.view);
    proof {
        reveal(ViewData::den);
        lemma_no_pin();
    }
    if v.rank != 3 || v.bounds.len() != 3 || u.rank != 3 || !linears_eq(&u.bounds, &v.bounds)
        || !v.guards.is_empty() || !u.guards.is_empty() || v.cells.len() != 1 || u.cells.len() != 1
        || v.codec != u.codec || !linear_eq(&v.lane, &u.lane) || !check_is_constant_linear(
        &v.lane,
        0,
    ) {
        return false;
    }
    if !q.zero.is_empty() || q.pin.is_some() || !q.members.words.is_empty() || !linear_eq(
        &q.members.linear,
        &v.bounds[1],
    ) || !check_number(&v.bounds[1]) || !check_number(&v.bounds[2]) {
        return false;
    }
    let (c, e) = (&v.cells[0], &u.cells[0]);
    if c.width != e.width || !check_in_block(c, r) || !check_in_block(e, w) {
        return false;
    }
    let (l, o) = (&c.offset.linear, &e.offset.linear);
    let own = l.terms.len() - (r.offset.linear.terms.len() - 1);
    if w.offset.linear.terms.is_empty() || o.terms.len() - (w.offset.linear.terms.len() - 1) != own
        || l.constant != o.constant || !check_terms(l, 0, o, 0, own) {
        return false;
    }
    assert(v.den().cells[0] == c.den() && u.den().cells[0] == e.den());
    assert(v.den().bounds[1] == v.bounds@[1].den() && v.den().bounds[2] == v.bounds@[2].den());
    let r = check_stays_in(c, r, &v.bounds, n);
    proof {
        reveal(moved_with);
    }
    r
}

/// `copies_block`, for the number of bytes that the contract's event says; with the buffer that it
/// copies from and the one that it copies to.
fn check_copies_block(k: &ContractData, params: usize) -> (r: Option<(u64, BufferIx, BufferIx)>)
    ensures
        r matches Some((n, a, b)) ==> copies_block(k.den(), params as nat, n as nat) && from_cell(
            k.den(),
        ).buffer == BufferId(a.0 as nat) && to_cell(k.den()).buffer == BufferId(b.0 as nat),
{
    if k.events.len() != 1 || !k.body.is_empty() {
        return None;
    }
    let e = &k.events[0];
    if e.launches.len() > 1 || !e.int_pre.is_empty() || !e.int_post.is_empty() || e.reads.len() != 1
        || e.writes.len() != 1 {
        return None;
    }
    let (r, w) = (&e.reads[0], &e.writes[0]);
    let n = check_byte_row(r)?;
    if check_byte_row(w)? != n || !check_byte_cells(&r.cells, params) || !check_byte_cells(
        &w.write_units,
        params,
    ) {
        return None;
    }
    let (rc, wc) = (&r.cells[0], &w.write_units[0]);
    let ghost kd = k.den();
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(ViewData::den);
        assert(kd.events[0] == e.den());
        assert(e.den().reads[0] == r.den() && e.den().writes[0] == w.den());
        assert(from_cell(kd) == rc.den() && to_cell(kd) == wc.den());
        assert(rc.den().offset.linear.terms.len() == rc.offset.linear.terms@.len());
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && kd == k.den() && rc.offset.linear.terms@.len() >= 1,
            from_cell(kd) == rc.den() && to_cell(kd) == wc.den(),
            kd.inputs.len() == k.inputs@.len() && kd.outputs.len() == k.outputs@.len(),
            forall|x: int|
                0 <= x < o ==> ((#[trigger] kd.outputs[x]).source matches Operand::Input(p) && p
                    < kd.inputs.len() && moved_with(
                    kd.inputs[p as int],
                    kd.outputs[x],
                    from_cell(kd),
                    to_cell(kd),
                    n as nat,
                )),
        decreases k.outputs@.len() - o,
    {
        let x = &k.outputs[o];
        let OperandData::Input(p) = &x.source else {
            return None;
        };
        if *p >= k.inputs.len() as u64 || !check_moved_with(&k.inputs[*p as usize], x, rc, wc, n) {
            return None;
        }
        proof {
            reveal(ContractData::den);
            assert(kd.outputs[o as int] == x.den());
            assert(kd.inputs[*p as int] == k.inputs@[*p as int].den());
        }
        o += 1;
    }
    proof {
        reveal(copies_block);
    }
    Some((n, rc.buffer, wc.buffer))
}

/// **Whether unit `u` of plan `q` copies a block of a GPU's bytes elsewhere**, a page to the host's
/// memory: then it can go on well from whatever the GPUs hold.
pub fn check_copied_out(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        r ==> block_shown(d.den(), q as nat, u as int),
{
    let p = &d.plans[q];
    let c = p.units[u].contract.0;
    if c >= d.contracts.len() as u64 {
        return false;
    }
    let k = &d.contracts[c as usize];
    let Some(copied) = check_copies_block(k, p.frame.params.len()) else {
        return false;
    };
    let (a, b) = (copied.1, copied.2);
    if a.0 >= p.frame.buffers.len() as u64 || b.0 >= p.frame.buffers.len() as u64
        || !check_buffer_on_gpu(a, &p.frame, &d.devices) {
        return false;
    }
    proof {
        let dd = d.den();
        assert(contract_of(dd, q as nat, u as int) == k.den() && dd.plans[q as int].frame
            == p.frame.den() && dd.devices =~= d.devices@.map_values(|x: DeviceData| x.den())) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        assert forall|args: Args| #[trigger]
            args_ok(dd, q as nat, args) implies args.base.contains_key(from_cell(k.den()).buffer)
            && args.base.contains_key(to_cell(k.den()).buffer) && gpus(dd.devices).contains(
            args.base[from_cell(k.den()).buffer].device,
        ) by {
            coral_plan_analysis::inside::lemma_frame_params(dd, q as nat, args, p.frame);
            assert(coral_plan_analysis::inside::buf_ready(args, p.frame, a.0 as int));
            assert(coral_plan_analysis::inside::buf_ready(args, p.frame, b.0 as int));
        }
        lemma_copy_can(*d, q as int, u as int, copied.0 as nat);
        reveal(copies_a_block);
    }
    true
}

} // verus!
