//! **An output of a copy lies in what the copy may write** (`lemma_copy_unit_outputs`): a byte of
//! the output is the moved byte of a port, which lies in the block that is copied
//! (`lemma_output_moved`), and the copy writes the moved byte of each byte of that block
//! (`lemma_moved_written`). `outputs::check_outputs` reads it, for the contracts that
//! `check_copies` has judged.
#[cfg(verus_keep_ghost)]
use {
    super::inside::{lemma_footprint_cells, lemma_port_byte},
    super::named::lemma_moved_back,
    super::run::lemma_sum_none_right,
    super::{
        form_names, lemma_form_move, lemma_moved_cell_addr, lemma_point_free, moved_addr,
        point_free, CopyMove,
    },
    crate::copy::ends::lemma_ends_listed,
    crate::copy::host::lemma_host_copy_listed,
    crate::copy::{
        block_read, copies_ok, copy_form, is_copy, moved_cell, moved_cells, moved_view, moves_at,
        names_peer, param_shift, plan_copies_ok, ports_inside, ports_move, unit_copy_ok,
        unit_judged, view_in, view_word_free, write_of,
    },
    crate::devices::{lemma_contract_den, lemma_unit_contract, lemma_view_den},
    crate::outputs::{byte_may_be_written, output_bytes_covered_by_writes},
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_ir::data::{
        cells_den, ContractData, DeploymentData, EventData, FrameData, OutputData, ViewData,
    },
    coral_plan_ir::facts::lemma_event_den,
    coral_plan_analysis::inside::{buf_ready, lemma_frame_params},
    coral_plan_analysis::ranges::params_in,
    coral_spec::execution::plan_verifier::args_ok,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::View,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Both ends of the copy have an address at `args`.
spec fn ends_based(kd: ContractData, args: Args) -> bool {
    let e = kd.events@[0];
    &&& args.base.contains_key(BufferId(e.reads@[0].cells@[0].buffer.0 as nat))
    &&& args.base.contains_key(BufferId(e.writes@[0].cells@[0].buffer.0 as nat))
}

/// Where a moved cell has an address, the shift has a value.
proof fn lemma_shift_known(mv: CopyMove, args: Args, m: Mem, c: Cell, pt: Point)
    requires
        param_shift(mv.shift),
        c.offset.words.len() == 0,
        cell_addr(m, args, pt, moved_cell(c, mv.destination, mv.shift)) is Some,
    ensures
        eval_linear(args, Seq::empty(), mv.shift) is Some,
{
    let (l, s) = (c.offset.linear, mv.shift);
    let w = moved_cell(c, mv.destination, mv.shift);
    assert(w.offset.linear.terms == l.terms + s.terms && w.offset.linear.terms.len()
        == l.terms.len() + s.terms.len());
    assert(eval_linear(args, pt, w.offset.linear) is Some);
    if sum_terms(args, pt, s.terms, s.terms.len()) is None {
        lemma_sum_none_right(args, pt, l.terms, s.terms, s.terms.len());
    }
    assert(point_free(s));
    lemma_point_free(args, s, pt, Seq::empty());
    assert(eval_linear(args, pt, s) is Some);
}

/// The copy's read is in its source buffer and its write in its destination, so both buffers have
/// an address.
proof fn lemma_move_based(kd: ContractData, mv: CopyMove, args: Args)
    requires
        copy_form(kd) && form_names(kd, mv) && ends_based(kd, args),
    ensures
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
{
    let e = kd.events@[0];
    let (r, w) = (e.reads@[0], e.writes@[0]);
    lemma_view_den(r);
    lemma_view_den(w);
    assert(block_read(r) && moves_at(e, mv.source, mv.destination, mv.shift));
    assert(view_in(r.den(), mv.source) && w.den() == write_of(r.den(), mv.destination, mv.shift));
    assert(r.den().cells[0] == r.cells@[0].den());
    assert(w.den().cells[0] == moved_cell(r.den().cells[0], mv.destination, mv.shift));
    assert(cells_den(w.cells@).len() == w.cells@.len() && w.den().cells[0] == w.cells@[0].den());
}

/// **A byte of an output is the moved byte of a port**: byte `x` of output `o`, at the arguments
/// and the end memory `am`, is byte `y` of the copy's read, moved.
proof fn lemma_output_moved(
    kd: ContractData,
    f: FrameData,
    mv: CopyMove,
    am: (Args, Mem),
    o: int,
    pt: Point,
    x: Addr,
) -> (y: Addr)
    requires
        copy_form(kd) && form_names(kd, mv) && ports_inside(f, kd) && params_in(am.0, f.params@)
            && ends_based(kd, am.0),
        0 <= o < kd.outputs@.len(),
        point_ok(am.1, am.0, kd.outputs@[o].view.den(), pt) && cells_bytes(
            am.1,
            am.0,
            pt,
            kd.outputs@[o].view.den().cells,
        ).contains(x),
    ensures
        view_footprint(am.1, am.0, kd.events@[0].reads@[0].den()).contains(y) && moved_addr(
            am.0,
            mv,
            y,
        ) == x,
        eval_linear(am.0, Seq::empty(), mv.shift) is Some,
{
    let (args, end) = am;
    lemma_move_based(kd, mv, args);
    let (pv, ov) = (kd.inputs@[o].view.den(), kd.outputs@[o].view.den());
    assert(ports_move(kd, mv.source, mv.destination, mv.shift));
    assert(ov == moved_view(pv, mv.destination, mv.shift) && view_word_free(pv) && view_in(
        pv,
        mv.source,
    ));
    let c = choose|c: int|
        0 <= c < ov.cells.len() && #[trigger] cell_bytes(end, args, pt, ov.cells[c]).contains(x);
    assert(ov.cells[c] == moved_cell(pv.cells[c], mv.destination, mv.shift));
    lemma_shift_known(mv, args, end, pv.cells[c], pt);
    assert(view_footprint(end, args, ov).contains(x));
    let y = lemma_moved_back(mv, args, end, pv, x);
    lemma_port_byte(kd, f, end, args, o, y);
    y
}

/// **The copy may write the moved byte of each byte that it reads**, from any memory: neither of
/// its views reads an index word.
proof fn lemma_moved_written(kd: ContractData, mv: CopyMove, args: Args, m: Mem, end: Mem, y: Addr)
    requires
        copy_form(kd) && form_names(kd, mv) && ends_based(kd, args) && eval_linear(
            args,
            Seq::empty(),
            mv.shift,
        ) is Some,
        view_footprint(end, args, kd.events@[0].reads@[0].den()).contains(y),
    ensures
        view_write_bytes(m, args, kd.events@[0].writes@[0].den()).contains(moved_addr(args, mv, y)),
{
    lemma_move_based(kd, mv, args);
    let x = moved_addr(args, mv, y);
    let (e, rd) = (kd.events@[0], kd.events@[0].reads@[0]);
    let r = rd.den();
    lemma_view_den(rd);
    assert(block_read(rd) && moves_at(e, mv.source, mv.destination, mv.shift) && view_word_free(r)
        && view_in(r, mv.source));
    let w = e.writes@[0].den();
    assert(w == write_of(r, mv.destination, mv.shift));
    let at = lemma_footprint_cells(end, args, r, y);
    let b = choose|b: int|
        0 <= b < r.cells.len() && #[trigger] cell_bytes(end, args, at, r.cells[b]).contains(y);
    lemma_moved_cell_addr(end, m, args, mv, r.cells[b], at);
    assert(w.write_units[b] == moved_cell(r.cells[b], mv.destination, mv.shift));
    assert(cell_bytes(m, args, at, w.write_units[b]).contains(x));
    assert(w.guards.len() == 0);
    assert(point_ok(m, args, w, at) && cells_bytes(m, args, at, w.write_units).contains(x));
}

/// The frame gives both ends of a judged copy an address, and its ports lie in the block.
proof fn lemma_judged_copy(d: DeploymentData, q: int, u: int, args: Args)
    requires
        copies_ok(d) && input_bounds_ok(d) && 0 <= q < d.plans@.len() && 0 <= u
            < d.plans@[q].units@.len() && args_ok(d.den(), q as nat, args),
        is_copy(d.devices@, d.contracts@[d.plans@[q].units@[u].contract.0 as int]),
    ensures
        ({
            let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
            let f = d.plans@[q].frame;
            copy_form(k) && ports_inside(f, k) && params_in(args, f.params@) && ends_based(k, args)
        }),
{
    lemma_bounds_unit(d, q, u);
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    let f = d.plans@[q].frame;
    assert(plan_copies_ok(d, q) && unit_judged(d, q, u));
    lemma_unit_contract(d, q, u);
    lemma_frame_params(d.den(), q as nat, args, f);
    let (s, t) = (
        k.events@[0].reads@[0].cells@[0].buffer.0,
        k.events@[0].writes@[0].cells@[0].buffer.0,
    );
    assert(ports_inside(f, k) && s < f.buffers@.len() && t < f.buffers@.len()) by {
        if names_peer(k) {
            reveal(unit_copy_ok);
            lemma_ends_listed(f, k);
        } else {
            lemma_host_copy_listed(d.devices@, f, k);
        }
    }
    assert(buf_ready(args, f, s as int) && buf_ready(args, f, t as int));
}

/// **Each byte of each output of a copy that a plan runs is one that the copy may write**, at every
/// argument that the plan admits and any memories: no view of a copy reads an index word.
pub proof fn lemma_copy_unit_outputs(
    d: DeploymentData,
    q: int,
    u: int,
    args: Args,
    at: Seq<Mem>,
    end: Mem,
)
    requires
        copies_ok(d) && input_bounds_ok(d) && 0 <= q < d.plans@.len() && 0 <= u
            < d.plans@[q].units@.len() && args_ok(d.den(), q as nat, args),
        is_copy(d.devices@, d.contracts@[d.plans@[q].units@[u].contract.0 as int]),
    ensures
        output_bytes_covered_by_writes(
            d.contracts@[d.plans@[q].units@[u].contract.0 as int].den(),
            args,
            at,
            end,
        ),
{
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    let f = d.plans@[q].frame;
    reveal(output_bytes_covered_by_writes);
    lemma_judged_copy(d, q, u, args);
    lemma_contract_den(k);
    lemma_event_den(k.events@[0]);
    let mv = lemma_form_move(k);
    assert forall|o: int, pt: Point, x: Addr|
        0 <= o < k.den().outputs.len() && #[trigger] point_ok(
            end,
            args,
            k.den().outputs[o].view,
            pt,
        ) && #[trigger] cells_bytes(end, args, pt, k.den().outputs[o].view.cells).contains(
            x,
        ) implies byte_may_be_written(k.den(), args, at, x) by {
        assert(k.den().outputs[o] == k.outputs@[o].den());
        assert(k.outputs@[o].den().view == k.outputs@[o].view.den());
        let y = lemma_output_moved(k, f, mv, (args, end), o, pt, x);
        lemma_moved_written(k, mv, args, at[0], end, y);
        reveal(byte_may_be_written);
        assert(k.den().events[0] == k.events@[0].den() && k.den().events[0].writes[0]
            == k.events@[0].writes@[0].den());
        assert(views_write_bytes(at[0], args, k.den().events[0].writes).contains(x));
    }
}

} // verus!
