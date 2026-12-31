//! **A copy meets its contract.** For a contract of the copy form (one byte range read and one
//! written; each output its port moved into one buffer at one byte shift), a run that left every
//! byte of the reads at its moved address, and changed nothing else, meets the contract in the
//! core's sense (`lemma_copy_meets`). No codec is unfolded: a moved view has the same points, each
//! moved cell holds the same bytes, so each value decodes alike.
//!
//! The premises beside the run are facts the plan verifier gives: every port cell lies in what the
//! event reads (`ports_in_reads`), the port's member and element counts are its view's bounds 1 and
//! 2 and name no coordinate (`counts_are_bounds`), and a port element is one point
//! (`ports_single`). An integer fact after the copy is a premise of the run: an upload's is
//! evaluated on the staged bytes, and that of a copy to a host follows from the moved bytes
//! (`arrives::lemma_arrives`).
use coral_spec::execution::memory::{BufferId, Linear};
#[cfg(verus_keep_ghost)]
use {
    super::{moved_cell, moved_cells, moved_view, param_shift, view_in, view_word_free},
    super::{args_name, copies_port, copy_form, moves_at, one_copy_launch, plain_port, ports_move},
    coral_plan_ir::data::{affines_den, ContractData},
    crate::devices::lemma_contract_den,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides
#[cfg(verus_keep_ghost)]
use {
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::{*, View},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;

verus! {

// ---------------------------------------------------------------- The statement
/// **The copy form in the core's terms**: one event, no body; port `j` is plain, reads no memory in
/// its guards and offsets and lies in buffer `mv.source`; output `j` copies port `j`, for every
/// item, and is its view moved into `mv.destination` by `mv.shift`. The event's own views are the
/// copied ranges (one flat byte view read, one written).
pub closed spec fn core_copy(k: KernelContract, mv: CopyMove) -> bool {
    &&& param_shift(mv.shift)
    &&& k.events.len() == 1
    &&& k.body.len() == 0
    &&& k.outputs.len() == k.inputs.len()
    &&& forall|j: int|
        0 <= j < k.inputs.len() ==> (#[trigger] k.inputs[j]).zero.len() == 0
            && k.inputs[j].mirror is None && k.inputs[j].pin == no_pin() && view_word_free(
            k.inputs[j].view,
        ) && view_in(k.inputs[j].view, mv.source)
    &&& forall|j: int|
        0 <= j < k.outputs.len() ==> (#[trigger] k.outputs[j]).source == Operand::Input(j as nat)
            && k.outputs[j].live.len() == 0 && k.outputs[j].view == moved_view(
            k.inputs[j].view,
            mv.destination,
            mv.shift,
        )
}

/// **Every port cell is copied**: every byte port `j` covers before the copy lies in what the event
/// reads. The plan check gives it (`ports_inside`, by `inside::lemma_ports_in_reads`).
pub closed spec fn ports_in_reads(k: KernelContract, ev: UnitEvent) -> bool {
    forall|j: int, y: Addr|
        #![trigger view_footprint(ev.events[0].m0, ev.args, k.inputs[j].view).contains(y)]
        0 <= j < k.inputs.len() && view_footprint(
            ev.events[0].m0,
            ev.args,
            k.inputs[j].view,
        ).contains(y) ==> views_footprint(ev.events[0].m0, ev.args, k.events[0].reads).contains(y)
}

/// A bound that names no coordinate of the point: its terms are parameters.
pub closed spec fn point_free(l: Linear) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|t: int| 0 <= t < l.terms.len() ==> (#[trigger] l.terms[t]).1 is Param
}

/// **Port counts are bounds**: port `j`'s view has rank at least 3 with its bounds in order, its
/// member count is bound 1 and its element count bound 2, and neither names a coordinate; so every
/// point of the view is a member element.
pub closed spec fn counts_are_bounds(k: KernelContract) -> bool {
    forall|j: int|
        0 <= j < k.inputs.len() ==> {
            let v = (#[trigger] k.inputs[j]).view;
            &&& v.rank >= 3 && v.bounds.len() == v.rank && bounds_in_order(v)
            &&& point_free(v.bounds[1]) && point_free(v.bounds[2])
            &&& k.inputs[j].members == Affine { linear: v.bounds[1], words: seq![] }
        }
}

/// **How a copy moves bytes**: from buffer `src` into buffer `buf`, by the shift `sh` (a constant
/// plus parameter terms).
pub ghost struct CopyMove {
    /// The buffer read.
    pub source: BufferId,
    /// The buffer written.
    pub destination: BufferId,
    /// The shift, in bytes.
    pub shift: Linear,
}

/// The shift's value under `args`: it names no coordinate, so it is one number at every point.
// verus-lint: allow(no-new-open-spec): part of `copy_run`, the run statement the runner proves byte by byte
pub open spec fn shift_val(args: Args, mv: CopyMove) -> int {
    eval_linear(args, Seq::empty(), mv.shift).unwrap()
}

/// Byte `y` of buffer `mv.source` at its moved address in `mv.destination`, the shift's value
/// further on.
// verus-lint: allow(no-new-open-spec): part of `copy_run`, the run statement the runner proves byte by byte
pub open spec fn moved_addr(args: Args, mv: CopyMove, y: Addr) -> Addr {
    Addr {
        device: args.base[mv.destination].device,
        offset: y.offset - args.base[mv.source].offset + args.base[mv.destination].offset
            + shift_val(args, mv),
    }
}

/// Byte `x1` of `m1` has the state of byte `x0` of `m0`: initialized alike, and if so equal.
// verus-lint: allow(no-new-open-spec): part of `copy_run`, the run statement the runner proves byte by byte
pub open spec fn same_byte(m1: Mem, x1: Addr, m0: Mem, x0: Addr) -> bool {
    &&& m1.bytes.contains_key(x1) <==> m0.bytes.contains_key(x0)
    &&& m0.bytes.contains_key(x0) ==> m1.bytes[x1] == m0.bytes[x0]
}

/// **A copy run**: one event; every byte the reads cover has its state at its moved address after
/// the event, initialized or not; it loaded only what the reads cover, stored only into the writes'
/// units, and changed nothing else; and if its integer preconditions held, so do its integer facts
/// after (an upload's, or those of a copy to a host).
#[verifier::opaque]
pub open spec fn copy_run(k: KernelContract, mv: CopyMove, ev: UnitEvent) -> bool {
    let (e, se, args) = (k.events[0], ev.events[0], ev.args);
    &&& ev.events.len() == 1
    &&& args.base.contains_key(mv.source) && args.base.contains_key(mv.destination)
    &&& eval_linear(args, Seq::empty(), mv.shift) is Some
    &&& forall|y: Addr|
        views_footprint(se.m0, args, e.reads).contains(y) ==> same_byte(
            se.m1,
            #[trigger] moved_addr(args, mv, y),
            se.m0,
            y,
        )
    &&& se.loads.subset_of(views_footprint(se.m0, args, e.reads))
    &&& se.stores.subset_of(views_write_bytes(se.m0, args, e.writes))
    &&& same_outside(se.m0, se.m1, se.stores)
    &&& ints_hold(e.int_pre, se.m0, args) ==> ints_hold(e.int_post, se.m1, args)
}

// ---------------------------------------------------------------- Moved views
/// An affine term that loads no word has the same value in every memory.
proof fn lemma_word_free(m0: Mem, m1: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m1, args, pt, a) == eval_affine(m0, args, pt, a),
        eval_affine(m0, args, pt, a) == eval_linear(args, pt, a.linear),
{
}

/// A view whose guards load no word has the same points in every memory, and so does its moved
/// view.
proof fn lemma_moved_point(m0: Mem, m1: Mem, args: Args, v: View, mv: CopyMove, pt: Point)
    requires
        view_word_free(v),
    ensures
        point_ok(m1, args, moved_view(v, mv.destination, mv.shift), pt) == point_ok(
            m0,
            args,
            v,
            pt,
        ),
{
    let w = moved_view(v, mv.destination, mv.shift);
    assert(w.guards == v.guards && w.bounds == v.bounds && w.rank == v.rank);
    assert forall|g: int| 0 <= g < v.guards.len() implies #[trigger] eval_affine(
        m1,
        args,
        pt,
        v.guards[g],
    ) == eval_affine(m0, args, pt, v.guards[g]) by {
        lemma_word_free(m0, m1, args, pt, v.guards[g]);
    }
    if guards_hold(m0, args, pt, v.guards) {
        assert forall|g: int| 0 <= g < v.guards.len() implies match #[trigger] eval_affine(
            m1,
            args,
            pt,
            v.guards[g],
        ) {
            Some(x) => x >= 0,
            None => false,
        } by {
            assert(eval_affine(m1, args, pt, v.guards[g]) == eval_affine(
                m0,
                args,
                pt,
                v.guards[g],
            ));
        }
    }
    if guards_hold(m1, args, pt, v.guards) {
        assert forall|g: int| 0 <= g < v.guards.len() implies match #[trigger] eval_affine(
            m0,
            args,
            pt,
            v.guards[g],
        ) {
            Some(x) => x >= 0,
            None => false,
        } by {
            assert(eval_affine(m1, args, pt, v.guards[g]) == eval_affine(
                m0,
                args,
                pt,
                v.guards[g],
            ));
        }
    }
}

/// Two term lists summed in a row: the first `k <= a.len()` terms of `a + b` are those of `a`.
pub proof fn lemma_sum_prefix(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, k: nat)
    requires
        k <= a.len(),
    ensures
        sum_terms(args, pt, a + b, k) == sum_terms(args, pt, a, k),
    decreases k,
{
    if k > 0 {
        lemma_sum_prefix(args, pt, a, b, (k - 1) as nat);
        assert((a + b)[k - 1] == a[k - 1]);
    }
}

/// The sum of `a + b`'s first `a.len() + n` terms is `a`'s sum plus `b`'s first `n`, when both have
/// one.
pub proof fn lemma_sum_concat(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= b.len(),
        sum_terms(args, pt, a, a.len()) is Some,
        sum_terms(args, pt, b, n) is Some,
    ensures
        sum_terms(args, pt, a + b, a.len() + n) == Some(
            sum_terms(args, pt, a, a.len()).unwrap() + sum_terms(args, pt, b, n).unwrap(),
        ),
    decreases n,
{
    if n == 0 {
        lemma_sum_prefix(args, pt, a, b, a.len());
    } else {
        lemma_sum_concat(args, pt, a, b, (n - 1) as nat);
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
    }
}

/// Once `a + b`'s sum over all of `a` has no value, no longer prefix has one.
proof fn lemma_sum_none(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= b.len(),
        sum_terms(args, pt, a, a.len()) is None,
    ensures
        sum_terms(args, pt, a + b, a.len() + n) is None,
    decreases n,
{
    if n == 0 {
        lemma_sum_prefix(args, pt, a, b, a.len());
    } else {
        lemma_sum_none(args, pt, a, b, (n - 1) as nat);
    }
}

/// A moved cell is the shift's value further on, in buffer `mv.destination`: its address is the
/// cell's, moved.
pub proof fn lemma_moved_cell_addr(m0: Mem, m1: Mem, args: Args, mv: CopyMove, c: Cell, pt: Point)
    requires
        c.offset.words.len() == 0,
        c.buffer == mv.source,
        param_shift(mv.shift),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
    ensures
        cell_addr(m0, args, pt, c) matches Some(a) ==> cell_addr(
            m1,
            args,
            pt,
            moved_cell(c, mv.destination, mv.shift),
        ) == Some(moved_addr(args, mv, a)),
        cell_addr(m0, args, pt, c) is None ==> cell_addr(
            m1,
            args,
            pt,
            moved_cell(c, mv.destination, mv.shift),
        ) is None,
        moved_cell(c, mv.destination, mv.shift).dtype == c.dtype,
{
    let d = moved_cell(c, mv.destination, mv.shift);
    lemma_word_free(m0, m1, args, pt, c.offset);
    lemma_word_free(m0, m1, args, pt, d.offset);
    assert(point_free(mv.shift));
    lemma_point_free(args, mv.shift, pt, Seq::empty());
    if cell_addr(m0, args, pt, c) is Some {
        let (l, s) = (c.offset.linear, mv.shift);
        assert(s.stride_terms.len() == 0);
        assert(eval_linear(args, pt, s) == Some(
            s.constant + sum_terms(args, pt, s.terms, s.terms.len()).unwrap(),
        ));
        lemma_sum_concat(args, pt, l.terms, s.terms, s.terms.len());
        assert(d.offset.linear.terms == l.terms + s.terms && d.offset.linear.stride_terms
            == l.stride_terms);
        assert(d.offset.linear.terms.len() == l.terms.len() + s.terms.len());
    } else {
        let (l, s) = (c.offset.linear, mv.shift);
        assert(d.offset.linear.terms == l.terms + s.terms && d.offset.linear.stride_terms
            == l.stride_terms);
        if sum_terms(args, pt, l.terms, l.terms.len()) is None {
            lemma_sum_none(args, pt, l.terms, s.terms, s.terms.len());
        }
    }
}

/// **A moved cell holds the cell's bytes**, initialized alike, at a point where the cell's bytes
/// are all copied.
pub proof fn lemma_moved_cell_value(m0: Mem, m1: Mem, args: Args, mv: CopyMove, c: Cell, pt: Point)
    requires
        c.offset.words.len() == 0,
        c.buffer == mv.source,
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        param_shift(mv.shift),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        cell_addr(m0, args, pt, c) is Some,
        forall|y: Addr|
            cell_bytes(m0, args, pt, c).contains(y) ==> same_byte(
                m1,
                #[trigger] moved_addr(args, mv, y),
                m0,
                y,
            ),
    ensures
        cell_value(m1, args, pt, moved_cell(c, mv.destination, mv.shift)) == cell_value(
            m0,
            args,
            pt,
            c,
        ),
{
    lemma_moved_cell_addr(m0, m1, args, mv, c, pt);
    let a = cell_addr(m0, args, pt, c).unwrap();
    let a1 = moved_addr(args, mv, a);
    let w = c.dtype.width;
    assert forall|b: int| 0 <= b < w implies same_byte(
        m1,
        #[trigger] addr_plus(a1, b),
        m0,
        addr_plus(a, b),
    ) by {
        assert(cell_bytes(m0, args, pt, c).contains(addr_plus(a, b)));
        assert(moved_addr(args, mv, addr_plus(a, b)) == addr_plus(a1, b));
    }
    if forall|b: int| 0 <= b < w ==> #[trigger] m0.bytes.contains_key(addr_plus(a, b)) {
        assert forall|b: int| 0 <= b < w implies #[trigger] m1.bytes.contains_key(
            addr_plus(a1, b),
        ) by {
            assert(same_byte(m1, addr_plus(a1, b), m0, addr_plus(a, b)));
        }
        assert(Seq::new(w, |b: int| m1.bytes[addr_plus(a1, b)]) =~= Seq::new(
            w,
            |b: int| m0.bytes[addr_plus(a, b)],
        )) by {
            assert forall|b: int| 0 <= b < w implies m1.bytes[addr_plus(a1, b)]
                == m0.bytes[addr_plus(a, b)] by {
                assert(same_byte(m1, addr_plus(a1, b), m0, addr_plus(a, b)));
            }
        }
    } else {
        let b = choose|b: int| 0 <= b < w && !m0.bytes.contains_key(#[trigger] addr_plus(a, b));
        assert(same_byte(m1, addr_plus(a1, b), m0, addr_plus(a, b)));
        assert(!m1.bytes.contains_key(addr_plus(a1, b)));
    }
}

/// **A moved view decodes alike**: at a point of read `v`, the moved view's value after the copy is
/// `v`'s before.
proof fn lemma_moved_scalar(
    cx: CodecEnv,
    m0: Mem,
    m1: Mem,
    args: Args,
    v: View,
    mv: CopyMove,
    pt: Point,
)
    requires
        view_word_free(v),
        view_in(v, mv.source),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        param_shift(mv.shift),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        point_ok(m0, args, v, pt),
        forall|y: Addr|
            view_footprint(m0, args, v).contains(y) ==> same_byte(
                m1,
                #[trigger] moved_addr(args, mv, y),
                m0,
                y,
            ),
    ensures
        view_scalar(cx, m1, args, moved_view(v, mv.destination, mv.shift), pt) == view_scalar(
            cx,
            m0,
            args,
            v,
            pt,
        ),
{
    let w = moved_view(v, mv.destination, mv.shift);
    assert forall|kk: int| 0 <= kk < v.cells.len() implies #[trigger] cell_value(
        m1,
        args,
        pt,
        w.cells[kk],
    ) == cell_value(m0, args, pt, v.cells[kk]) by {
        let c = v.cells[kk];
        assert(w.cells[kk] == moved_cell(c, mv.destination, mv.shift));
        if cell_addr(m0, args, pt, c) is Some {
            assert forall|y: Addr| cell_bytes(m0, args, pt, c).contains(y) implies same_byte(
                m1,
                #[trigger] moved_addr(args, mv, y),
                m0,
                y,
            ) by {
                assert(cells_bytes(m0, args, pt, v.cells).contains(y));
                assert(view_footprint(m0, args, v).contains(y));
            }
            lemma_moved_cell_value(m0, m1, args, mv, c, pt);
        } else {
            lemma_moved_cell_addr(m0, m1, args, mv, c, pt);
            lemma_word_free(m0, m1, args, pt, c.offset);
            lemma_word_free(m0, m1, args, pt, w.cells[kk].offset);
        }
    }
    assert(w.lane == v.lane && w.codec == v.codec && w.cells.len() == v.cells.len());
    if forall|kk: int|
        0 <= kk < v.cells.len() ==> (#[trigger] cell_value(m0, args, pt, v.cells[kk])) is Some {
        assert forall|kk: int| 0 <= kk < w.cells.len() implies (#[trigger] cell_value(
            m1,
            args,
            pt,
            w.cells[kk],
        )) is Some by {
            assert(cell_value(m1, args, pt, w.cells[kk]) == cell_value(m0, args, pt, v.cells[kk]));
        }
        assert(Seq::new(w.cells.len(), |kk: int| cell_value(m1, args, pt, w.cells[kk]).unwrap())
            =~= Seq::new(v.cells.len(), |kk: int| cell_value(m0, args, pt, v.cells[kk]).unwrap()))
            by {
            assert forall|kk: int| 0 <= kk < v.cells.len() implies cell_value(
                m1,
                args,
                pt,
                w.cells[kk],
            ).unwrap() == cell_value(m0, args, pt, v.cells[kk]).unwrap() by {
                assert(cell_value(m1, args, pt, w.cells[kk]) == cell_value(
                    m0,
                    args,
                    pt,
                    v.cells[kk],
                ));
            }
        }
    } else {
        let kk = choose|kk: int|
            0 <= kk < v.cells.len() && !((#[trigger] cell_value(
                m0,
                args,
                pt,
                v.cells[kk],
            )) is Some);
        assert(cell_value(m1, args, pt, w.cells[kk]) == cell_value(m0, args, pt, v.cells[kk]));
    }
}

// ---------------------------------------------------------------- Points of a port and its output
/// A bound that names no coordinate has one value at every point.
pub proof fn lemma_point_free(args: Args, l: Linear, p: Point, q: Point)
    requires
        point_free(l),
    ensures
        eval_linear(args, p, l) == eval_linear(args, q, l),
{
    lemma_terms_free(args, l, p, q, l.terms.len());
}

/// The first `n` terms of a bound that names no coordinate sum alike at every point.
pub proof fn lemma_terms_free(args: Args, l: Linear, p: Point, q: Point, n: nat)
    requires
        point_free(l),
        n <= l.terms.len(),
    ensures
        sum_terms(args, p, l.terms, n) == sum_terms(args, q, l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_free(args, l, p, q, (n - 1) as nat);
        assert(l.terms[n - 1].1 is Param);
    }
}

/// **An output point is a port point**: a point of output `j` after the copy is a point of port `j`
/// before it, inside the port's member and element counts, and its value is the port's element
/// there.
proof fn lemma_out_point(
    cx: CodecEnv,
    k: KernelContract,
    mv: CopyMove,
    ev: UnitEvent,
    j: int,
    pt: Point,
)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
        0 <= j < k.outputs.len(),
        point_ok(ev.events[0].m1, ev.args, k.outputs[j].view, pt),
    ensures
        pt.len() >= 3,
        point_ok(ev.events[0].m0, ev.args, k.inputs[j].view, pt),
        0 <= pt[1] < member_count(ev.events[0].m0, ev.args, k.inputs[j], pt[0]),
        0 <= pt[2] < member_len(ev.args, k.inputs[j].view, pt[0], pt[1]),
        view_scalar(cx, ev.events[0].m1, ev.args, k.outputs[j].view, pt) == elem_at(
            cx,
            ev.events[0].m0,
            ev.args,
            k.inputs[j],
            pt[0],
            pt[1],
            pt[2],
        ),
{
    lemma_out_counts(k, mv, ev, j, pt);
    lemma_out_value(cx, k, mv, ev, j, pt);
}

/// A point of output `j` after the copy is a point of port `j` before it, inside the port's counts.
proof fn lemma_out_counts(k: KernelContract, mv: CopyMove, ev: UnitEvent, j: int, pt: Point)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        0 <= j < k.outputs.len(),
        point_ok(ev.events[0].m1, ev.args, k.outputs[j].view, pt),
    ensures
        pt.len() >= 3,
        point_ok(ev.events[0].m0, ev.args, k.inputs[j].view, pt),
        0 <= pt[1] < member_count(ev.events[0].m0, ev.args, k.inputs[j], pt[0]),
        0 <= pt[2] < member_len(ev.args, k.inputs[j].view, pt[0], pt[1]),
{
    let (args, m0, m1) = (ev.args, ev.events[0].m0, ev.events[0].m1);
    let v = k.inputs[j].view;
    assert(k.outputs[j].view == moved_view(v, mv.destination, mv.shift) && view_word_free(v));
    lemma_moved_point(m0, m1, args, v, mv, pt);
    assert(v.rank >= 3 && v.bounds.len() == v.rank && point_free(v.bounds[1]) && point_free(
        v.bounds[2],
    ));
    assert(eval_linear(args, pt, v.bounds[1]) is Some && eval_linear(
        args,
        pt,
        v.bounds[2],
    ) is Some);
    lemma_point_free(args, v.bounds[1], pt, seq![pt[0]]);
    lemma_point_free(args, v.bounds[2], pt, seq![pt[0], pt[1]]);
    lemma_no_pin();
    lemma_word_free(m0, m0, args, seq![pt[0]], k.inputs[j].members);
}

/// The value at a point of output `j` after the copy is port `j`'s element there before it.
proof fn lemma_out_value(
    cx: CodecEnv,
    k: KernelContract,
    mv: CopyMove,
    ev: UnitEvent,
    j: int,
    pt: Point,
)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
        0 <= j < k.outputs.len(),
        pt.len() >= 3,
        point_ok(ev.events[0].m0, ev.args, k.inputs[j].view, pt),
    ensures
        view_scalar(cx, ev.events[0].m1, ev.args, k.outputs[j].view, pt) == elem_at(
            cx,
            ev.events[0].m0,
            ev.args,
            k.inputs[j],
            pt[0],
            pt[1],
            pt[2],
        ),
{
    reveal(copy_run);
    let (e, args, m0, m1) = (k.events[0], ev.args, ev.events[0].m0, ev.events[0].m1);
    let v = k.inputs[j].view;
    assert(k.outputs[j].view == moved_view(v, mv.destination, mv.shift) && view_word_free(v)
        && view_in(v, mv.source));
    assert forall|y: Addr| view_footprint(m0, args, v).contains(y) implies same_byte(
        m1,
        #[trigger] moved_addr(args, mv, y),
        m0,
        y,
    ) by {
        assert(views_footprint(m0, args, e.reads).contains(y));
    }
    lemma_moved_scalar(cx, m0, m1, args, v, mv, pt);
    assert(at_ije(m0, args, v, pt[0], pt[1], pt[2], pt));
    lemma_elem_single(cx, k, args, m0, j, pt[0], pt[1], pt[2], pt);
}

// ---------------------------------------------------------------- From the plan data
/// `mv` is a move the copy form names: its source, target and shift.
pub closed spec fn form_names(kd: ContractData, mv: CopyMove) -> bool {
    let e = kd.events@[0];
    param_shift(mv.shift) && moves_at(e, mv.source, mv.destination, mv.shift) && ports_move(
        kd,
        mv.source,
        mv.destination,
        mv.shift,
    ) && args_name(e.launches@[0], e.reads@[0], mv.source, mv.destination, mv.shift)
}

/// The copy form names a move.
pub proof fn lemma_form_move(kd: ContractData) -> (mv: CopyMove)
    requires
        copy_form(kd),
    ensures
        form_names(kd, mv),
{
    let e = kd.events@[0];
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(kd, src, buf, sh) && args_name(
            e.launches@[0],
            e.reads@[0],
            src,
            buf,
            sh,
        );
    CopyMove { source: src, destination: buf, shift: sh }
}

/// **The copy form of plan data is the copy form of the contract it denotes**: with the source,
/// target and shift `copy_form` names (`form_names`).
pub proof fn lemma_core_copy(kd: ContractData, mv: CopyMove)
    requires
        copy_form(kd),
        form_names(kd, mv),
        kd.outputs@.len() <= u64::MAX,
    ensures
        core_copy(kd.den(), mv),
{
    let e = kd.events@[0];
    let (src, buf, sh) = (mv.source, mv.destination, mv.shift);
    let k = kd.den();
    lemma_contract_den(kd);
    assert(one_copy_launch(kd));
    assert forall|j: int| 0 <= j < k.inputs.len() implies (#[trigger] k.inputs[j]).zero.len() == 0
        && k.inputs[j].mirror is None && k.inputs[j].pin == no_pin() && view_word_free(
        k.inputs[j].view,
    ) && view_in(k.inputs[j].view, mv.source) by {
        assert(plain_port(kd.inputs@[j]));
        assert(k.inputs[j] == kd.inputs@[j].den());
    }
    assert forall|j: int| 0 <= j < k.outputs.len() implies (#[trigger] k.outputs[j]).source
        == Operand::Input(j as nat) && k.outputs[j].live.len() == 0 && k.outputs[j].view
        == moved_view(k.inputs[j].view, mv.destination, mv.shift) by {
        let (od, pd) = (kd.outputs@[j], kd.inputs@[j]);
        assert(copies_port(od, j as u64));
        assert(k.outputs[j] == od.den() && k.inputs[j] == pd.den());
        assert(od.den().live == affines_den(od.live@) && affines_den(od.live@).len()
            == od.live@.len());
        assert(view_word_free(pd.view.den()) && od.view.den() == moved_view(
            pd.view.den(),
            buf,
            sh,
        ));
    }
}

// ---------------------------------------------------------------- Items
/// The run's one event, its memories and its buffers.
proof fn lemma_run_basics(k: KernelContract, mv: CopyMove, ev: UnitEvent)
    requires
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
    ensures
        ev.events.len() == 1,
        entry(ev) == ev.events[0].m0 && exit(ev) == ev.events[0].m1,
{
    reveal(copy_run);
}

/// **A point of output `o` holds member `pt[1]`'s element `pt[2]`**, whenever that member decodes.
proof fn lemma_out_holds(
    cx: CodecEnv,
    k: KernelContract,
    mv: CopyMove,
    ev: UnitEvent,
    o: int,
    pt: Point,
)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
        0 <= o < k.outputs.len(),
        point_ok(ev.events[0].m1, ev.args, k.outputs[o].view, pt),
        pt.len() >= 3 ==> member_tensor(
            cx,
            ev.events[0].m0,
            ev.args,
            k.inputs[o],
            pt[0],
            pt[1],
        ) is Some,
    ensures
        pt.len() >= 3,
        0 <= pt[1] < member_count(ev.events[0].m0, ev.args, k.inputs[o], pt[0]),
        ({
            let t = member_tensor(cx, ev.events[0].m0, ev.args, k.inputs[o], pt[0], pt[1]).unwrap();
            &&& 0 <= pt[2] < t.len()
            &&& view_scalar(cx, ev.events[0].m1, ev.args, k.outputs[o].view, pt) == Some(
                Scalar::Finite(t[pt[2]]),
            )
        }),
{
    lemma_out_point(cx, k, mv, ev, o, pt);
    let m0 = ev.events[0].m0;
    assert(elem_at(cx, m0, ev.args, k.inputs[o], pt[0], pt[1], pt[2]) matches Some(
        Scalar::Finite(_),
    ));
}

/// **Item `i` is correct** when its inputs decode: the copy has no body, and output `o` holds port
/// `o`'s members.
proof fn lemma_item_ok(sem: Sem, k: KernelContract, mv: CopyMove, ev: UnitEvent, i: int)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some,
    ensures
        item_ok(sem, k, ev, i),
{
    lemma_run_basics(k, mv, ev);
    let (cx, m0, args) = (sem.codecs, ev.events[0].m0, ev.args);
    let ins = item_inputs(cx, m0, args, k, i).unwrap();
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        args,
        #[trigger] k.outputs[o],
        i,
        operand_vals(k, ev, ins, i, k.outputs[o].source),
    ) by {
        assert(port_tensors(cx, m0, args, k.inputs[o], i) is Some);
        let vals = port_tensors(cx, m0, args, k.inputs[o], i).unwrap();
        assert(operand_vals(k, ev, ins, i, k.outputs[o].source) == vals);
        assert forall|pt: Point| #[trigger]
            point_ok(exit(ev), args, k.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i implies {
            &&& 0 <= pt[1] < vals.len()
            &&& 0 <= pt[2] < vals[pt[1]].len()
            &&& view_scalar(cx, exit(ev), args, k.outputs[o].view, pt) == Some(
                Scalar::Finite(vals[pt[1]][pt[2]]),
            )
        } by {
            lemma_out_point(cx, k, mv, ev, o, pt);
            assert(member_tensor(cx, m0, args, k.inputs[o], i, pt[1]) is Some);
            lemma_out_holds(cx, k, mv, ev, o, pt);
        }
    }
}

/// **Every output copies exactly** at item `i`: each point holds its member's element whenever the
/// member decodes.
proof fn lemma_copies(sem: Sem, k: KernelContract, mv: CopyMove, ev: UnitEvent, i: int)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
    ensures
        copies_exact(sem.codecs, k, ev, i),
{
    lemma_run_basics(k, mv, ev);
    let (cx, m0, args) = (sem.codecs, ev.events[0].m0, ev.args);
    assert forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
            entry(ev),
            args,
            k.inputs[copy_source(k, o)],
            i,
        ) && member_tensor(
            cx,
            entry(ev),
            args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ) is Some implies {
        let t = member_tensor(cx, entry(ev), args, k.inputs[copy_source(k, o)], i, pt[1]).unwrap();
        &&& 0 <= pt[2] < t.len()
        &&& view_scalar(cx, exit(ev), args, k.outputs[o].view, pt) == Some(Scalar::Finite(t[pt[2]]))
    } by {
        assert(copy_source(k, o) == o);
        lemma_out_holds(cx, k, mv, ev, o, pt);
    }
}

/// An item whose inputs do not decode is faulted.
proof fn lemma_faulted_without_inputs(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) is None,
    ensures
        item_faulted(sem.codecs, k, ev, i),
{
}

/// The copy form has one event.
proof fn lemma_one_event(k: KernelContract, mv: CopyMove)
    requires
        core_copy(k, mv),
    ensures
        k.events.len() == 1,
{
}

/// **The event is physically safe**: what the run gives.
proof fn lemma_copy_event(k: KernelContract, mv: CopyMove, ev: UnitEvent)
    requires
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
    ensures
        event_ok(k.events[0], ev.args, ev.events[0]),
{
    reveal(copy_run);
}

/// Item `i`'s two clauses of `meets`.
spec fn item_clauses(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i) ==> item_ok(
        sem,
        k,
        ev,
        i,
    )
    &&& copies_exact(sem.codecs, k, ev, i)
}

/// **`meets` from one safe event and every item's clauses**, for any contract.
proof fn lemma_meets_of(sem: Sem, k: KernelContract, ev: UnitEvent)
    requires
        ev.events.len() == 1 && k.events.len() == 1,
        event_ok(k.events[0], ev.args, ev.events[0]),
        forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> #[trigger] item_clauses(sem, k, ev, i),
    ensures
        meets(k, sem, ev),
{
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
    // One trigger group per conjunct: each conjunct of `meets` is checked on its own, and only its
    // own terms appear.
    assert forall|i: int|
        #![trigger item_ok(sem, k, ev, i)]
        #![trigger item_faulted(sem.codecs, k, ev, i)]
        #![trigger copies_exact(sem.codecs, k, ev, i)]
        0 <= i < item_count(entry(ev), ev.args, k) implies {
        &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i) ==> item_ok(
            sem,
            k,
            ev,
            i,
        )
        &&& copies_exact(sem.codecs, k, ev, i)
    } by {
        assert(item_clauses(sem, k, ev, i));
    }
}

/// **A copy meets its contract.**
pub proof fn lemma_copy_meets(sem: Sem, k: KernelContract, mv: CopyMove, ev: UnitEvent)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
    ensures
        meets(k, sem, ev),
{
    lemma_run_basics(k, mv, ev);
    lemma_copy_event(k, mv, ev);
    lemma_one_event(k, mv);
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) implies #[trigger] item_clauses(
        sem,
        k,
        ev,
        i,
    ) by {
        lemma_item_clauses(sem, k, mv, ev, i);
    }
    lemma_meets_of(sem, k, ev);
}

/// Item `i`'s clauses hold for a copy.
proof fn lemma_item_clauses(sem: Sem, k: KernelContract, mv: CopyMove, ev: UnitEvent, i: int)
    requires
        core_copy(k, mv),
        counts_are_bounds(k),
        ports_single(k, ev.args, ev.events[0].m0),
        copy_run(k, mv, ev),
        ports_in_reads(k, ev),
    ensures
        item_clauses(sem, k, ev, i),
{
    if item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some {
        lemma_item_ok(sem, k, mv, ev, i);
    } else {
        lemma_faulted_without_inputs(sem, k, ev, i);
    }
    lemma_copies(sem, k, mv, ev, i);
}

} // verus!
pub mod fixed;
pub mod inside;
pub mod named;
pub mod plan;
pub mod run;
pub mod stored;
