//! **Every port cell lies in the bytes the copy reads**: the plan check's `ports_inside` (each port
//! cell inside the read block over the port's box, at every argument in the frame's parameter
//! ranges) gives `ports_in_reads` of the contract it denotes, at a run whose arguments lie in those
//! ranges.
#[cfg(verus_keep_ghost)]
use {
    super::ports_in_reads,
    super::{lemma_point_free, lemma_sum_concat, point_free},
    crate::copy::{
        block_first, block_read, copy_form, moves_at, ports_inside, ports_move, view_in,
        view_word_free,
    },
    coral_plan_ir::data::{linears_den, views_den, CellData, ContractData, FrameData, ViewData},
    crate::devices::lemma_contract_den,
    coral_plan_analysis::ranges::{params_in, Ivl},
    coral_plan_analysis::room::at_box,
    coral_plan_analysis::span::within,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::View,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A view with no index word reads no index-word byte: its footprint is the cells at its points.
pub proof fn lemma_footprint_cells(m: Mem, args: Args, v: View, y: Addr) -> (pt: Point)
    requires
        view_word_free(v),
        view_footprint(m, args, v).contains(y),
    ensures
        in_box(args, pt, v.rank, v.bounds),
        guards_hold(m, args, pt, v.guards),
        cells_bytes(m, args, pt, v.cells).contains(y),
{
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(y)
            || cells_reads(args, pt, v.cells).contains(y) || cells_reads(
            args,
            pt,
            v.write_units,
        ).contains(y) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
            m,
            args,
            pt,
            v.cells,
        ).contains(y)));
    assert(!guards_reads(args, pt, v.guards).contains(y)) by {
        if guards_reads(args, pt, v.guards).contains(y) {
            let k = choose|k: int|
                0 <= k < v.guards.len() && #[trigger] affine_reads(args, pt, v.guards[k]).contains(
                    y,
                );
            assert(v.guards[k].words.len() == 0);
        }
    }
    assert(!cells_reads(args, pt, v.cells).contains(y)) by {
        if cells_reads(args, pt, v.cells).contains(y) {
            let k = choose|k: int|
                0 <= k < v.cells.len() && #[trigger] affine_reads(
                    args,
                    pt,
                    v.cells[k].offset,
                ).contains(y);
            assert(v.cells[k].offset.words.len() == 0);
        }
    }
    assert(!cells_reads(args, pt, v.write_units).contains(y)) by {
        if cells_reads(args, pt, v.write_units).contains(y) {
            let k = choose|k: int|
                0 <= k < v.write_units.len() && #[trigger] affine_reads(
                    args,
                    pt,
                    v.write_units[k].offset,
                ).contains(y);
            assert(v.write_units[k].offset.words.len() == 0);
        }
    }
    pt
}

/// The read block's cell at element `q`: the block's first byte plus `w * q`, when the first byte
/// evaluates.
pub proof fn lemma_block_at(args: Args, r: ViewData, q: int)
    requires
        block_read(r),
        eval_linear(args, seq![q], block_first(r)) is Some,
    ensures
        eval_linear(args, seq![q], r.cells@[0].offset.linear.den()) == Some(
            eval_linear(args, seq![q], block_first(r))->Some_0 + r.cells@[0].width as int * q,
        ),
{
    let l = r.cells@[0].offset.linear.den();
    let first = block_first(r);
    let pt = seq![q];
    let head = seq![l.terms[0]];
    let rest = l.terms.subrange(1, l.terms.len() as int);
    assert(l.terms =~= head + rest);
    assert(l.terms[0] == (r.cells@[0].width as int, Var::Dim(DimId(0))));
    assert(sum_terms(args, pt, head, 1) == Some(r.cells@[0].width as int * q)) by {
        assert(sum_terms(args, pt, head, 0) == Some(0int));
    }
    assert(sum_terms(args, pt, rest, rest.len()) is Some) by {
        assert(first.terms == rest);
    }
    lemma_sum_concat(args, pt, head, rest, rest.len());
    assert(l.stride_terms.len() == 0);
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// **A byte inside the read block is a byte the read loads**: with `lo` the block's first byte and
/// `top` its count, any `y` from the source's base plus `lo` up to `w * top` bytes on lies in the
/// cell of one point of the read view.
pub proof fn lemma_in_block(m: Mem, args: Args, r: ViewData, src: BufferId, y: Addr)
    requires
        block_read(r),
        view_in(r.den(), src),
        args.base.contains_key(src),
        eval_linear(args, seq![0int], block_first(r)) is Some,
        eval_linear(args, seq![0int], r.bounds@[0].den()) is Some,
        ({
            let (lo, top, w) = (
                eval_linear(args, seq![0int], block_first(r))->Some_0,
                eval_linear(args, seq![0int], r.bounds@[0].den())->Some_0,
                r.cells@[0].width as int,
            );
            let b = args.base[src];
            y.device == b.device && b.offset + lo <= y.offset < b.offset + lo + w * top
        }),
    ensures
        view_footprint(m, args, r.den()).contains(y),
{
    let b = args.base[src];
    let first = block_first(r);
    let top_l = r.bounds@[0].den();
    let w = r.cells@[0].width as int;
    let lo = eval_linear(args, seq![0int], first)->Some_0;
    let top = eval_linear(args, seq![0int], top_l)->Some_0;
    let off = y.offset - b.offset - lo;
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    assert(top > 0) by {
        if top <= 0 {
            vstd::arithmetic::mul::lemma_mul_inequality(top, 0, w);
        }
    }
    coral_math::index::lemma_index_digits(off as nat, top as nat, w as nat);
    let q = off / w;
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q);
    let pt = seq![q];
    // The first byte and the count name parameters only: one value at every point.
    assert(point_free(first) && point_free(top_l)) by {
        assert(forall|t: int|
            0 <= t < first.terms.len() ==> (#[trigger] first.terms[t]).1 is Param);
        assert(forall|t: int|
            0 <= t < top_l.terms.len() ==> (#[trigger] top_l.terms[t]).1 is Param);
    }
    lemma_point_free(args, first, seq![0int], pt);
    lemma_point_free(args, top_l, seq![0int], pt);
    lemma_block_at(args, r, q);
    lemma_read_point(m, args, r, src, y, q);
}

/// **The read view's point `q` holds byte `y`** when `y` is the `y - lo - w * q`-th byte of cell
/// `q`.
pub proof fn lemma_read_point(m: Mem, args: Args, r: ViewData, src: BufferId, y: Addr, q: int)
    requires
        block_read(r),
        view_in(r.den(), src),
        args.base.contains_key(src),
        0 <= q,
        eval_linear(args, seq![q], r.bounds@[0].den()) matches Some(top) && q < top,
        eval_linear(args, seq![q], block_first(r)) is Some,
        eval_linear(args, seq![q], r.cells@[0].offset.linear.den()) == Some(
            eval_linear(args, seq![q], block_first(r))->Some_0 + r.cells@[0].width as int * q,
        ),
        ({
            let lo = eval_linear(args, seq![q], block_first(r))->Some_0;
            let w = r.cells@[0].width as int;
            let b = args.base[src];
            y.device == b.device && b.offset + lo + w * q <= y.offset < b.offset + lo + w * q + w
        }),
    ensures
        view_footprint(m, args, r.den()).contains(y),
{
    reveal(ViewData::den);
    let rv = r.den();
    let pt = seq![q];
    let top_l = r.bounds@[0].den();
    let w = r.cells@[0].width as int;
    let lo = eval_linear(args, pt, block_first(r))->Some_0;
    assert(rv.bounds =~= seq![top_l]);
    assert(in_box(args, pt, rv.rank, rv.bounds));
    assert(rv.guards.len() == 0);
    assert(guards_hold(m, args, pt, rv.guards));
    let cell = rv.cells[0];
    assert(cell == r.cells@[0].den());
    assert(cell.buffer == src);
    assert(eval_affine(m, args, pt, cell.offset) == Some(lo + w * q)) by {
        assert(cell.offset.words.len() == 0);
    }
    assert(cell_bytes(m, args, pt, cell).contains(y));
    assert(cells_bytes(m, args, pt, rv.cells).contains(y));
}

/// The copy form's source buffer: the read and port `j` lie in it, and neither loads an index word.
pub proof fn lemma_form_src(kd: ContractData, j: int) -> (src: BufferId)
    requires
        copy_form(kd),
        0 <= j < kd.inputs@.len(),
    ensures
        block_read(kd.events@[0].reads@[0]),
        view_word_free(kd.events@[0].reads@[0].den()) && view_in(
            kd.events@[0].reads@[0].den(),
            src,
        ),
        view_word_free(kd.inputs@[j].view.den()) && view_in(kd.inputs@[j].view.den(), src),
{
    let e = kd.events@[0];
    let (src, buf, sh) = choose|src: BufferId, buf: BufferId, sh: Linear|
        crate::copy::param_shift(sh) && moves_at(e, src, buf, sh) && ports_move(kd, src, buf, sh)
            && crate::copy::args_name(e.launches@[0], e.reads@[0], src, buf, sh);
    src
}

/// **A byte of a cell inside the block is a byte the block's view reads**: `cell` is the cell and
/// the box that `within` speaks of, `at` a point of the box and a byte of the cell there.
pub proof fn lemma_cell_in_block(
    m: Mem,
    args: Args,
    ps: Seq<Ivl>,
    r: ViewData,
    cell: (CellData, Seq<Linear>),
    at: (Point, Addr),
)
    requires
        block_read(r),
        view_in(r.den(), BufferId(cell.0.buffer.0 as nat)),
        params_in(args, ps),
        in_box(args, at.0, cell.1.len(), cell.1),
        cell.0.offset.words@.len() == 0,
        within(
            ps,
            block_first(r),
            r.bounds@[0].den(),
            r.cells@[0].width as int,
            cell.0.offset.linear.den(),
            cell.1,
            cell.0.width as int,
        ),
        cell_bytes(m, args, at.0, cell.0.den()).contains(at.1),
    ensures
        view_footprint(m, args, r.den()).contains(at.1),
{
    let (c, bs) = cell;
    let (pt, y) = at;
    let src = BufferId(c.buffer.0 as nat);
    let (first, top_l) = (block_first(r), r.bounds@[0].den());
    let (l, w) = (c.offset.linear.den(), r.cells@[0].width as int);
    assert(c.den().offset.words.len() == 0);
    assert(args.base.contains_key(src));
    assert(at_box(args, pt, bs));
    assert({
        &&& eval_linear(args, pt, l) is Some && eval_linear(args, pt, first) is Some && eval_linear(
            args,
            pt,
            top_l,
        ) is Some
        &&& eval_linear(args, pt, first)->Some_0 <= eval_linear(args, pt, l)->Some_0
        &&& eval_linear(args, pt, l)->Some_0 + c.width as int <= eval_linear(
            args,
            pt,
            first,
        )->Some_0 + w * eval_linear(args, pt, top_l)->Some_0
    }) by {
        reveal(within);
    }
    assert(point_free(first) && point_free(top_l)) by {
        assert(forall|t: int|
            0 <= t < first.terms.len() ==> (#[trigger] first.terms[t]).1 is Param);
        assert(forall|t: int|
            0 <= t < top_l.terms.len() ==> (#[trigger] top_l.terms[t]).1 is Param);
    }
    lemma_point_free(args, first, pt, seq![0int]);
    lemma_point_free(args, top_l, pt, seq![0int]);
    lemma_in_block(m, args, r, src, y);
}

/// **One byte of a port is a byte of the read block**: a byte `y` that port `j` reads lies in the
/// read block, given the plan check at this run's arguments.
pub proof fn lemma_port_byte(kd: ContractData, f: FrameData, m: Mem, args: Args, j: int, y: Addr)
    requires
        copy_form(kd),
        ports_inside(f, kd),
        params_in(args, f.params@),
        0 <= j < kd.inputs@.len(),
        view_footprint(m, args, kd.inputs@[j].view.den()).contains(y),
    ensures
        view_footprint(m, args, kd.events@[0].reads@[0].den()).contains(y),
{
    let r = kd.events@[0].reads@[0];
    let src = lemma_form_src(kd, j);
    let pv = kd.inputs@[j].view.den();
    let pt = lemma_footprint_cells(m, args, pv, y);
    let c = choose|c: int|
        0 <= c < pv.cells.len() && #[trigger] cell_bytes(m, args, pt, pv.cells[c]).contains(y);
    reveal(ViewData::den);
    assert(pv.cells[c] == kd.inputs@[j].view.cells@[c].den());
    assert(kd.inputs@[j].view.cells@[c].den().buffer == src);
    assert(pv.cells[c].offset.words.len() == 0);
    assert(args.base.contains_key(src));
    assert(pv.bounds == linears_den(kd.inputs@[j].view.bounds@));
    assert(coral_plan_analysis::room::at_box(args, pt, linears_den(kd.inputs@[j].view.bounds@)));
    lemma_cell_in_block(
        m,
        args,
        f.params@,
        r,
        (kd.inputs@[j].view.cells@[c], linears_den(kd.inputs@[j].view.bounds@)),
        (pt, y),
    );
}

/// **Every port cell lies in the copy's read**: from the plan check (`ports_inside`) and a run
/// whose arguments lie in the frame's parameter ranges.
pub proof fn lemma_ports_in_reads(kd: ContractData, f: FrameData, ev: UnitEvent)
    requires
        copy_form(kd),
        ports_inside(f, kd),
        params_in(ev.args, f.params@),
        ev.events.len() >= 1,
    ensures
        ports_in_reads(kd.den(), ev),
{
    let k = kd.den();
    let (m, args) = (ev.events[0].m0, ev.args);
    lemma_contract_den(kd);
    assert(k.events[0].reads == views_den(kd.events@[0].reads@)) by {
        reveal(coral_plan_ir::data::EventData::den);
    }
    assert(k.events[0].reads[0] == kd.events@[0].reads@[0].den());
    assert forall|j: int, y: Addr|
        #![trigger view_footprint(m, args, k.inputs[j].view).contains(y)]
        0 <= j < k.inputs.len() && view_footprint(m, args, k.inputs[j].view).contains(
            y,
        ) implies views_footprint(m, args, k.events[0].reads).contains(y) by {
        assert(k.inputs[j].view == kd.inputs@[j].view.den());
        lemma_port_byte(kd, f, m, args, j, y);
    }
}

} // verus!
