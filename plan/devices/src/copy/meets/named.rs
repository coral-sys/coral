//! **A copy writes exactly the range its launch names**: at its arguments, the bytes a copy-form
//! event may store are the bytes from the address its destination pointer receives, as many as its
//! length word says, at every memory (`lemma_copy_writes_named`). The engine reads it with the call
//! the runner sent (`copy_sent`, one pair `(from, to)`). Likewise the bytes it reads are those from
//! the address its source pointer receives, as many (`lemma_copy_reads_named`), and each read byte
//! goes to the same place after the destination's address (`lemma_moved_named`). So an upload reads
//! its slot, the bytes that the fill left there.
#[cfg(verus_keep_ghost)]
use {
    super::inside::{lemma_block_at, lemma_footprint_cells, lemma_in_block},
    super::{
        form_names, lemma_form_move, lemma_moved_cell_addr, lemma_point_free, lemma_sum_concat,
        lemma_sum_prefix, moved_addr, point_free, shift_val, CopyMove,
    },
    crate::copy::{
        args_name, block_first, block_len, block_read, copy_form, moved_cell, moved_first,
        moved_view, moves_at, param_shift, copies_ok, is_copy, names_peer, plan_copies_ok,
        ports_inside, ports_move, unit_judged, scaled, view_in, view_word_free, write_of,
    },
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_ir::data::{
        ContractData, DeploymentData, FrameData, LaunchData, OutputData, PlanData, ViewData,
    },
    crate::devices::lemma_contract_den,
    coral_plan_ir::facts::{lemma_event_den, lemma_launch_den},
    coral_plan_analysis::inside::lemma_frame_params,
    coral_plan_analysis::ranges::params_in,
    coral_spec::execution::plan_verifier::{args_ok, contract_of},
    coral_spec::execution::kernel_contract::{views_footprint, views_write_bytes, ArgSlot},
    coral_spec::execution::memory::View,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::{received, SlotWord},
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// When `a + b`'s first `a.len() + n` terms sum, so do all of `a` and the first `n` of `b`.
proof fn lemma_sum_split(args: Args, pt: Point, a: Seq<(int, Var)>, b: Seq<(int, Var)>, n: nat)
    requires
        n <= b.len(),
        sum_terms(args, pt, a + b, a.len() + n) is Some,
    ensures
        sum_terms(args, pt, a, a.len()) is Some,
        sum_terms(args, pt, b, n) is Some,
    decreases n,
{
    if n == 0 {
        lemma_sum_prefix(args, pt, a, b, a.len());
    } else {
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
        lemma_sum_split(args, pt, a, b, (n - 1) as nat);
    }
}

/// The first `n` terms of `l` scaled by `k` sum to `k` times their sum.
proof fn lemma_scaled_sum(args: Args, pt: Point, l: Linear, k: int, n: nat)
    requires
        n <= l.terms.len(),
    ensures
        sum_terms(args, pt, scaled(l, k).terms, n) == match sum_terms(args, pt, l.terms, n) {
            Some(v) => Some(k * v),
            None => None,
        },
    decreases n,
{
    if n == 0 {
        assert(k * 0 == 0);
    } else {
        lemma_scaled_sum(args, pt, l, k, (n - 1) as nat);
        let (t, st) = (l.terms[n - 1], scaled(l, k).terms);
        assert(st[n - 1] == (k * t.0, t.1));
        let (prev, xv) = (sum_terms(args, pt, l.terms, (n - 1) as nat), var_val(args, pt, t.1));
        assert(sum_terms(args, pt, l.terms, n) == match (prev, xv) {
            (Some(r), Some(x)) => Some(r + t.0 * x),
            _ => None,
        });
        assert(sum_terms(args, pt, st, n) == match (sum_terms(args, pt, st, (n - 1) as nat), xv) {
            (Some(r), Some(x)) => Some(r + (k * t.0) * x),
            _ => None,
        });
        if prev is Some && xv is Some {
            let (r, x) = (prev->Some_0, xv->Some_0);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add(k, r, t.0 * x);
            vstd::arithmetic::mul::lemma_mul_is_associative(k, t.0, x);
            assert(k * (r + t.0 * x) == k * r + (k * t.0) * x);
        }
    }
}

/// `l` scaled by `k` is `k` times `l`, when `l` has no stride term.
proof fn lemma_scaled_eval(args: Args, pt: Point, l: Linear, k: int)
    requires
        l.stride_terms.len() == 0,
    ensures
        eval_linear(args, pt, scaled(l, k)) == match eval_linear(args, pt, l) {
            Some(v) => Some(k * v),
            None => None,
        },
{
    lemma_scaled_sum(args, pt, l, k, l.terms.len());
    if let Some(v) = sum_terms(args, pt, l.terms, l.terms.len()) {
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(k, l.constant, v);
    }
}

/// The copy's shape that the lemmas below read, bundled so that each pays for it only where it
/// reveals it: the read block `r`, the shift naming parameters only, and the write view (rank one,
/// one bound, no guard, one write unit, the read's cell moved into `mv.destination`).
#[verifier::opaque]
closed spec fn shaped(kd: ContractData, mv: CopyMove) -> bool {
    let r = kd.events@[0].reads@[0];
    let c = r.cells@[0].den();
    let wv = kd.den().events[0].writes[0];
    &&& block_read(r) && param_shift(mv.shift)
    &&& kd.den().events.len() == 1 && kd.den().events[0].writes.len() == 1
    &&& wv.rank == 1 && wv.bounds == seq![r.bounds@[0].den()] && wv.guards.len() == 0
    &&& wv.write_units == seq![moved_cell(c, mv.destination, mv.shift)]
    &&& c.buffer == mv.source && c.offset.words.len() == 0 && c.dtype.width == r.cells@[0].width
    &&& c.offset.linear == r.cells@[0].offset.linear.den()
}

/// The copy's one launch names the moved range (`args_name`).
#[verifier::opaque]
closed spec fn launch_named(kd: ContractData, mv: CopyMove) -> bool {
    let e = kd.events@[0];
    e.launches@.len() == 1 && args_name(
        e.launches@[0],
        e.reads@[0],
        mv.source,
        mv.destination,
        mv.shift,
    )
}

/// The copy form gives the launch's naming.
proof fn lemma_launch_named(kd: ContractData, mv: CopyMove)
    requires
        copy_form(kd),
        form_names(kd, mv),
    ensures
        launch_named(kd, mv),
{
    reveal(launch_named);
}

/// The copy's read block `r` and the view its event writes: rank one, one bound, no guard, and one
/// write unit, the read's cell moved into `mv.destination`.
proof fn lemma_write_view(kd: ContractData, mv: CopyMove)
    requires
        copy_form(kd),
        form_names(kd, mv),
    ensures
        shaped(kd, mv),
{
    reveal(ViewData::den);
    let e = kd.events@[0];
    let r = e.reads@[0];
    lemma_contract_den(kd);
    lemma_event_den(e);
    assert(e.reads@.len() == 1 && e.writes@.len() == 1 && block_read(r));
    assert(moves_at(e, mv.source, mv.destination, mv.shift));
    let rv = r.den();
    assert(kd.den().events[0].writes[0] == e.writes@[0].den());
    assert(e.writes@[0].den() == write_of(rv, mv.destination, mv.shift));
    assert(view_in(rv, mv.source));
    assert(rv.cells[0] == r.cells@[0].den());
    assert(rv.bounds =~= seq![r.bounds@[0].den()]);
    let wv = write_of(rv, mv.destination, mv.shift);
    assert(wv.write_units =~= seq![moved_cell(rv.cells[0], mv.destination, mv.shift)]);
    assert(param_shift(mv.shift));
    reveal(shaped);
}

/// The copy's one launch, denoted: a source pointer into `mv.source`, a destination pointer into
/// `mv.destination` at the block's first byte moved, and the block's length as an 8-byte scalar,
/// none loading a word.
proof fn lemma_launch_slots(kd: ContractData, mv: CopyMove)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
    ensures
        ({
            let r = kd.events@[0].reads@[0];
            let sl = kd.den().events[0].launches[0].slots;
            &&& sl.len() == 3
            &&& sl[0] matches ArgSlot::Ptr { buffer, offset } && buffer == mv.source
                && offset.words.len() == 0 && offset.linear == block_first(r)
            &&& sl[1] matches ArgSlot::Ptr { buffer, offset } && buffer == mv.destination
                && offset.words.len() == 0 && offset.linear == moved_first(r, mv.shift)
            &&& sl[2] matches ArgSlot::Scalar { value, width } && width == 8 && value.words.len()
                == 0 && value.linear == block_len(r)
        }),
{
    reveal(LaunchData::den);
    reveal(shaped);
    reveal(launch_named);
    let e = kd.events@[0];
    let l = e.launches@[0];
    lemma_contract_den(kd);
    lemma_event_den(e);
    assert(kd.den().events[0].launches[0] == l.den());
    assert(l.den().slots[0] == l.args@[0].den());
    assert(l.den().slots[1] == l.args@[1].den());
    assert(l.den().slots[2] == l.args@[2].den());
}

/// The source pointer received an address, so the source buffer has a base.
proof fn lemma_launch_src(kd: ContractData, mv: CopyMove, args: Args, m: Mem)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[0] matches SlotWord::Ptr(Some(_)),
    ensures
        args.base.contains_key(mv.source),
{
    reveal(received);
    lemma_launch_slots(kd, mv);
}

/// **The destination pointer's address**: the target's base plus the block's first byte plus the
/// shift.
proof fn lemma_launch_dst(kd: ContractData, mv: CopyMove, args: Args, m: Mem, to: Addr)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[1] == SlotWord::Ptr(Some(to)),
    ensures
        ({
            let r = kd.events@[0].reads@[0];
            let (lo, s) = (
                eval_linear(args, Seq::empty(), block_first(r)),
                eval_linear(args, Seq::empty(), mv.shift),
            );
            &&& args.base.contains_key(mv.destination)
            &&& lo is Some && s is Some
            &&& to == Addr {
                device: args.base[mv.destination].device,
                offset: args.base[mv.destination].offset + lo->Some_0 + s->Some_0,
            }
        }),
{
    reveal(received);
    lemma_launch_slots(kd, mv);
    reveal(shaped);
    let r = kd.events@[0].reads@[0];
    let pt = Seq::<int>::empty();
    let (first, sh) = (block_first(r), mv.shift);
    assert(sh.stride_terms.len() == 0 && first.stride_terms.len() == 0);
    assert(eval_linear(args, pt, moved_first(r, sh)) is Some);
    lemma_sum_split(args, pt, first.terms, sh.terms, sh.terms.len());
    lemma_sum_concat(args, pt, first.terms, sh.terms, sh.terms.len());
}

/// **The length word**: the cell width times the block's count.
proof fn lemma_launch_len(kd: ContractData, mv: CopyMove, args: Args, m: Mem, n: int)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[2] == SlotWord::Scalar(Some(n), 8),
    ensures
        ({
            let r = kd.events@[0].reads@[0];
            let top = eval_linear(args, Seq::empty(), r.bounds@[0].den());
            top is Some && n == r.cells@[0].width as int * top->Some_0
        }),
{
    reveal(received);
    lemma_launch_slots(kd, mv);
    reveal(shaped);
    let r = kd.events@[0].reads@[0];
    let top_l = r.bounds@[0].den();
    assert(top_l.stride_terms.len() == 0);
    lemma_scaled_eval(args, Seq::empty(), top_l, r.cells@[0].width as int);
}

/// The copy's read view: its one read is the block `r`, in `mv.source`, loading no word.
#[verifier::opaque]
closed spec fn read_shaped(kd: ContractData, mv: CopyMove) -> bool {
    let r = kd.events@[0].reads@[0];
    &&& block_read(r) && kd.den().events.len() == 1
    &&& kd.den().events[0].reads == seq![r.den()]
    &&& view_in(r.den(), mv.source) && view_word_free(r.den())
}

/// The copy form gives the read view's shape.
proof fn lemma_read_view(kd: ContractData, mv: CopyMove)
    requires
        copy_form(kd),
        form_names(kd, mv),
    ensures
        read_shaped(kd, mv),
{
    let e = kd.events@[0];
    lemma_contract_den(kd);
    lemma_event_den(e);
    assert(e.reads@.len() == 1 && block_read(e.reads@[0]));
    assert(moves_at(e, mv.source, mv.destination, mv.shift));
    assert(kd.den().events[0].reads =~= seq![e.reads@[0].den()]);
    reveal(read_shaped);
}

/// **The source pointer's address**: the source's base plus the block's first byte.
proof fn lemma_launch_from(kd: ContractData, mv: CopyMove, args: Args, m: Mem, from: Addr)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[0] == SlotWord::Ptr(Some(from)),
    ensures
        ({
            let lo = eval_linear(args, Seq::empty(), block_first(kd.events@[0].reads@[0]));
            &&& args.base.contains_key(mv.source) && lo is Some
            &&& from == Addr {
                device: args.base[mv.source].device,
                offset: args.base[mv.source].offset + lo->Some_0,
            }
        }),
{
    reveal(received);
    lemma_launch_slots(kd, mv);
}

/// **The write unit at point `[q]`**: `w * q` bytes after the destination pointer's address.
proof fn lemma_write_cell(kd: ContractData, mv: CopyMove, args: Args, m: Mem, q: int)
    requires
        shaped(kd, mv),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), block_first(kd.events@[0].reads@[0])) is Some,
        eval_linear(args, Seq::empty(), mv.shift) is Some,
    ensures
        ({
            let r = kd.events@[0].reads@[0];
            let lo = eval_linear(args, Seq::empty(), block_first(r))->Some_0;
            let s = eval_linear(args, Seq::empty(), mv.shift)->Some_0;
            cell_addr(m, args, seq![q], kd.den().events[0].writes[0].write_units[0]) == Some(
                Addr {
                    device: args.base[mv.destination].device,
                    offset: args.base[mv.destination].offset + lo + s + r.cells@[0].width as int
                        * q,
                },
            )
        }),
{
    let r = kd.events@[0].reads@[0];
    let first = block_first(r);
    reveal(shaped);
    assert(point_free(first)) by {
        assert(forall|t: int|
            0 <= t < first.terms.len() ==> (#[trigger] first.terms[t]).1 is Param);
    }
    lemma_point_free(args, first, Seq::empty(), seq![q]);
    lemma_block_at(args, r, q);
    let c = r.cells@[0].den();
    assert(param_shift(mv.shift));
    lemma_moved_cell_addr(m, m, args, mv, c, seq![q]);
}

/// **A point of the write view is `[q]` with `q` below the block's count.**
proof fn lemma_write_point(kd: ContractData, mv: CopyMove, args: Args, m: Mem, pt: Point)
    requires
        shaped(kd, mv),
        point_ok(m, args, kd.den().events[0].writes[0], pt),
        eval_linear(args, Seq::empty(), kd.events@[0].reads@[0].bounds@[0].den()) is Some,
    ensures
        pt == seq![pt[0]],
        0 <= pt[0] < eval_linear(
            args,
            Seq::empty(),
            kd.events@[0].reads@[0].bounds@[0].den(),
        )->Some_0,
{
    let top_l = kd.events@[0].reads@[0].bounds@[0].den();
    reveal(shaped);
    let wv = kd.den().events[0].writes[0];
    assert(wv.bounds[0] == top_l);
    assert(point_free(top_l)) by {
        assert(forall|t: int|
            0 <= t < top_l.terms.len() ==> (#[trigger] top_l.terms[t]).1 is Param);
    }
    lemma_point_free(args, top_l, Seq::empty(), pt);
    assert(pt =~= seq![pt[0]]);
}

/// What `lemma_copy_writes_named` reads off the call: the launch's three words at `args`.
// verus-lint: allow(no-new-open-spec): the call's three words; a reader states them from the call it sent (copy_sent)
pub open spec fn names_range(kd: ContractData, args: Args, m: Mem, to: Addr, n: int) -> bool {
    let words = received(kd.den().events[0].launches[0], args, m);
    &&& words[0] matches SlotWord::Ptr(Some(_))
    &&& words[1] == SlotWord::Ptr(Some(to))
    &&& words[2] == SlotWord::Scalar(Some(n), 8)
}

/// Every byte the write view may store lies in the named range.
proof fn lemma_writes_in(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    to: Addr,
    n: int,
    x: Addr,
)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
        names_range(kd, args, m, to, n),
        0 <= n,
        views_write_bytes(m, args, kd.den().events[0].writes).contains(x),
    ensures
        byte_range(to, n as nat).contains(x),
{
    reveal(shaped);
    lemma_launch_src(kd, mv, args, m);
    lemma_launch_dst(kd, mv, args, m, to);
    lemma_launch_len(kd, mv, args, m, n);
    let r = kd.events@[0].reads@[0];
    let w = r.cells@[0].width as int;
    let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
    let ws = kd.den().events[0].writes;
    let wv = ws[0];
    let k = choose|k: int|
        0 <= k < ws.len() && #[trigger] view_write_bytes(m, args, ws[k]).contains(x);
    assert(k == 0);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, wv, pt) && cells_bytes(m, args, pt, wv.write_units).contains(x);
    lemma_write_point(kd, mv, args, m, pt);
    let q = pt[0];
    let j = choose|j: int|
        0 <= j < wv.write_units.len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            wv.write_units[j],
        ).contains(x);
    assert(j == 0);
    lemma_write_cell(kd, mv, args, m, q);
    assert(wv.write_units[0].dtype.width == w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, top, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, q, 1);
}

/// Every byte of the named range is a byte the write view may store.
proof fn lemma_writes_cover(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    to: Addr,
    n: int,
    x: Addr,
)
    requires
        shaped(kd, mv),
        launch_named(kd, mv),
        names_range(kd, args, m, to, n),
        0 <= n,
        byte_range(to, n as nat).contains(x),
    ensures
        views_write_bytes(m, args, kd.den().events[0].writes).contains(x),
{
    reveal(shaped);
    lemma_launch_src(kd, mv, args, m);
    lemma_launch_dst(kd, mv, args, m, to);
    lemma_launch_len(kd, mv, args, m, n);
    let r = kd.events@[0].reads@[0];
    let w = r.cells@[0].width as int;
    let top_l = r.bounds@[0].den();
    let top = eval_linear(args, Seq::empty(), top_l)->Some_0;
    let ws = kd.den().events[0].writes;
    let wv = ws[0];
    let off = x.offset - to.offset;
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    assert(top > 0) by {
        if top <= 0 {
            vstd::arithmetic::mul::lemma_mul_inequality(top, 0, w);
        }
    }
    coral_math::index::lemma_index_digits(off as nat, top as nat, w as nat);
    let q = off / w;
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q);
    lemma_write_cell(kd, mv, args, m, q);
    let pt = seq![q];
    assert(point_free(top_l)) by {
        assert(forall|t: int|
            0 <= t < top_l.terms.len() ==> (#[trigger] top_l.terms[t]).1 is Param);
    }
    lemma_point_free(args, top_l, Seq::empty(), pt);
    assert(wv.bounds[0] == top_l);
    assert(in_box(args, pt, wv.rank, wv.bounds));
    assert(guards_hold(m, args, pt, wv.guards));
    assert(wv.write_units[0].dtype.width == w);
    assert(cell_bytes(m, args, pt, wv.write_units[0]).contains(x));
    assert(cells_bytes(m, args, pt, wv.write_units).contains(x));
    assert(point_ok(m, args, wv, pt));
    assert(view_write_bytes(m, args, ws[0]).contains(x));
}

/// **A copy-form event's write bytes at `args` are the destination range its launch names**: from
/// the address its destination pointer receives, as many bytes as its length word, at every memory
/// `m`.
pub proof fn lemma_copy_writes_named(kd: ContractData, args: Args, m: Mem, to: Addr, n: int)
    requires
        copy_form(kd),
        names_range(kd, args, m, to, n),
        0 <= n,
    ensures
        views_write_bytes(m, args, kd.den().events[0].writes) == byte_range(to, n as nat),
{
    let mv = lemma_form_move(kd);
    lemma_write_view(kd, mv);
    lemma_launch_named(kd, mv);
    let (ws, range) = (kd.den().events[0].writes, byte_range(to, n as nat));
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, ws).contains(x) == range.contains(x) by {
        if views_write_bytes(m, args, ws).contains(x) {
            lemma_writes_in(kd, mv, args, m, to, n, x);
        }
        if range.contains(x) {
            lemma_writes_cover(kd, mv, args, m, to, n, x);
        }
    }
    assert(views_write_bytes(m, args, ws) =~= range);
}

/// **A point of the read view is `[q]`, `q` below the block's count, and its cell is `w * q` bytes
/// after the block's first byte.**
proof fn lemma_read_point_at(kd: ContractData, mv: CopyMove, args: Args, m: Mem, pt: Point)
    requires
        read_shaped(kd, mv),
        in_box(args, pt, kd.den().events[0].reads[0].rank, kd.den().events[0].reads[0].bounds),
        args.base.contains_key(mv.source),
        eval_linear(args, Seq::empty(), block_first(kd.events@[0].reads@[0])) is Some,
        eval_linear(args, Seq::empty(), kd.events@[0].reads@[0].bounds@[0].den()) is Some,
    ensures
        ({
            let r = kd.events@[0].reads@[0];
            let lo = eval_linear(args, Seq::empty(), block_first(r))->Some_0;
            let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
            &&& pt == seq![pt[0]] && 0 <= pt[0] < top
            &&& kd.den().events[0].reads[0].cells == seq![r.cells@[0].den()]
            &&& cell_addr(m, args, pt, r.cells@[0].den()) == Some(
                addr_plus(args.base[mv.source], lo + r.cells@[0].width as int * pt[0]),
            )
            &&& r.cells@[0].den().dtype.width == r.cells@[0].width
        }),
{
    reveal(read_shaped);
    reveal(ViewData::den);
    let r = kd.events@[0].reads@[0];
    let rv = r.den();
    let top_l = r.bounds@[0].den();
    let first = block_first(r);
    assert(rv.bounds =~= seq![top_l]);
    assert(point_free(top_l) && point_free(first)) by {
        assert(forall|t: int|
            0 <= t < top_l.terms.len() ==> (#[trigger] top_l.terms[t]).1 is Param);
        assert(forall|t: int|
            0 <= t < first.terms.len() ==> (#[trigger] first.terms[t]).1 is Param);
    }
    lemma_point_free(args, top_l, Seq::empty(), pt);
    assert(eval_linear(args, pt, rv.bounds[0]) == eval_linear(args, pt, top_l));
    assert(pt =~= seq![pt[0]]);
    let q = pt[0];
    lemma_point_free(args, first, Seq::empty(), seq![q]);
    lemma_block_at(args, r, q);
    let c = r.cells@[0].den();
    assert(rv.cells =~= seq![c]);
    assert(view_in(rv, mv.source));
    assert(c == rv.cells[0]);
    assert(eval_affine(m, args, seq![q], c.offset) == eval_linear(args, seq![q], c.offset.linear))
        by {
        assert(c.offset.words.len() == 0);
    }
}

/// Every byte the read view may load lies in the range from the source pointer's address.
proof fn lemma_reads_in(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    from: Addr,
    n: int,
    y: Addr,
)
    requires
        shaped(kd, mv),
        read_shaped(kd, mv),
        launch_named(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[0] == SlotWord::Ptr(Some(from)),
        received(kd.den().events[0].launches[0], args, m)[2] == SlotWord::Scalar(Some(n), 8),
        views_footprint(m, args, kd.den().events[0].reads).contains(y),
    ensures
        byte_range(from, n as nat).contains(y),
{
    lemma_launch_from(kd, mv, args, m, from);
    lemma_launch_len(kd, mv, args, m, n);
    let r = kd.events@[0].reads@[0];
    let w = r.cells@[0].width as int;
    let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
    let rs = kd.den().events[0].reads;
    assert(rs.len() == 1 && view_word_free(rs[0])) by {
        reveal(read_shaped);
    }
    let k = choose|k: int|
        0 <= k < rs.len() && #[trigger] view_footprint(m, args, rs[k]).contains(y);
    assert(k == 0);
    let pt = lemma_footprint_cells(m, args, rs[0], y);
    lemma_read_point_at(kd, mv, args, m, pt);
    let q = pt[0];
    let cs = rs[0].cells;
    let j = choose|j: int|
        0 <= j < cs.len() && #[trigger] cell_bytes(m, args, pt, cs[j]).contains(y);
    assert(j == 0);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, top, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, q, 1);
}

/// Every byte of the range from the source pointer's address is a byte the read view may load.
proof fn lemma_reads_cover(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    from: Addr,
    n: int,
    y: Addr,
)
    requires
        shaped(kd, mv),
        read_shaped(kd, mv),
        launch_named(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[0] == SlotWord::Ptr(Some(from)),
        received(kd.den().events[0].launches[0], args, m)[2] == SlotWord::Scalar(Some(n), 8),
        0 <= n,
        byte_range(from, n as nat).contains(y),
    ensures
        views_footprint(m, args, kd.den().events[0].reads).contains(y),
{
    lemma_launch_from(kd, mv, args, m, from);
    lemma_launch_len(kd, mv, args, m, n);
    reveal(read_shaped);
    let r = kd.events@[0].reads@[0];
    let top_l = r.bounds@[0].den();
    let first = block_first(r);
    assert(point_free(top_l) && point_free(first)) by {
        assert(forall|t: int|
            0 <= t < top_l.terms.len() ==> (#[trigger] top_l.terms[t]).1 is Param);
        assert(forall|t: int|
            0 <= t < first.terms.len() ==> (#[trigger] first.terms[t]).1 is Param);
    }
    lemma_point_free(args, top_l, Seq::empty(), seq![0int]);
    lemma_point_free(args, first, Seq::empty(), seq![0int]);
    let top = eval_linear(args, Seq::empty(), top_l)->Some_0;
    let lo = eval_linear(args, Seq::empty(), first)->Some_0;
    let b = args.base[mv.source];
    assert(eval_linear(args, seq![0int], first) == Some(lo));
    assert(eval_linear(args, seq![0int], top_l) == Some(top));
    assert(y.device == b.device && b.offset + lo <= y.offset < b.offset + lo
        + r.cells@[0].width as int * top);
    assert(block_read(r) && view_in(r.den(), mv.source));
    lemma_in_block(m, args, r, mv.source, y);
    assert(kd.den().events[0].reads[0] == r.den());
}

/// **A copy-form event reads exactly the range its launch names**: from the address its source
/// pointer receives, as many bytes as its length word, at every memory `m`.
pub proof fn lemma_copy_reads_named(kd: ContractData, args: Args, m: Mem, from: Addr, n: int)
    requires
        copy_form(kd),
        received(kd.den().events[0].launches[0], args, m)[0] == SlotWord::Ptr(Some(from)),
        received(kd.den().events[0].launches[0], args, m)[2] == SlotWord::Scalar(Some(n), 8),
        0 <= n,
    ensures
        views_footprint(m, args, kd.den().events[0].reads) == byte_range(from, n as nat),
{
    let mv = lemma_form_move(kd);
    lemma_write_view(kd, mv);
    lemma_read_view(kd, mv);
    lemma_launch_named(kd, mv);
    let (rs, range) = (kd.den().events[0].reads, byte_range(from, n as nat));
    assert forall|y: Addr| #[trigger]
        views_footprint(m, args, rs).contains(y) == range.contains(y) by {
        if views_footprint(m, args, rs).contains(y) {
            lemma_reads_in(kd, mv, args, m, from, n, y);
        }
        if range.contains(y) {
            lemma_reads_cover(kd, mv, args, m, from, n, y);
        }
    }
    assert(views_footprint(m, args, rs) =~= range);
}

/// **A copy whose two pointers have values has its buffers' bases and its shift**: each is a term
/// of a pointer.
pub proof fn lemma_copy_placed(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    from: Addr,
    to: Addr,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[0] == SlotWord::Ptr(Some(from)),
        received(kd.den().events[0].launches[0], args, m)[1] == SlotWord::Ptr(Some(to)),
    ensures
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
{
    lemma_write_view(kd, mv);
    lemma_launch_named(kd, mv);
    lemma_launch_from(kd, mv, args, m, from);
    lemma_launch_dst(kd, mv, args, m, to);
}

/// **Each read byte goes to the same place after the destination's address**: with `from` and `to`
/// the two pointers' addresses, the copy's move takes byte `y` to `to` plus `y - from`.
pub proof fn lemma_moved_named(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    from: Addr,
    to: Addr,
    y: Addr,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        received(kd.den().events[0].launches[0], args, m)[0] == SlotWord::Ptr(Some(from)),
        received(kd.den().events[0].launches[0], args, m)[1] == SlotWord::Ptr(Some(to)),
    ensures
        moved_addr(args, mv, y) == (Addr {
            device: to.device,
            offset: to.offset + (y.offset - from.offset),
        }),
{
    lemma_write_view(kd, mv);
    lemma_launch_named(kd, mv);
    lemma_launch_from(kd, mv, args, m, from);
    lemma_launch_dst(kd, mv, args, m, to);
}

/// A moved view loads no word when the view loads none.
proof fn lemma_moved_free(mv: CopyMove, v: View)
    requires
        view_word_free(v),
    ensures
        view_word_free(moved_view(v, mv.destination, mv.shift)),
{
    let w = moved_view(v, mv.destination, mv.shift);
    assert forall|c: int| 0 <= c < w.cells.len() implies (#[trigger] w.cells[c]).offset.words.len()
        == 0 by {
        assert(v.cells[c].offset.words.len() == 0);
    }
    assert forall|c: int| 0 <= c < w.write_units.len() implies (
    #[trigger] w.write_units[c]).offset.words.len() == 0 by {
        assert(v.write_units[c].offset.words.len() == 0);
    }
}

/// A byte of a moved cell is the moved address of a byte of the cell itself.
proof fn lemma_moved_cell_back(mv: CopyMove, args: Args, m: Mem, c: Cell, pt: Point, x: Addr) -> (y:
    Addr)
    requires
        c.offset.words.len() == 0 && c.buffer == mv.source,
        param_shift(mv.shift),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        cell_bytes(m, args, pt, moved_cell(c, mv.destination, mv.shift)).contains(x),
    ensures
        cell_bytes(m, args, pt, c).contains(y),
        moved_addr(args, mv, y) == x,
{
    hide(cell_addr);
    lemma_moved_cell_addr(m, m, args, mv, c, pt);
    let a = cell_addr(m, args, pt, c)->Some_0;
    addr_plus(a, x.offset - moved_addr(args, mv, a).offset)
}

/// A byte a moved view reads is the moved address of a byte the view itself reads.
pub(super) proof fn lemma_moved_back(mv: CopyMove, args: Args, m: Mem, v: View, x: Addr) -> (y:
    Addr)
    requires
        view_word_free(v),
        view_in(v, mv.source),
        param_shift(mv.shift),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        view_footprint(m, args, moved_view(v, mv.destination, mv.shift)).contains(x),
    ensures
        view_footprint(m, args, v).contains(y),
        moved_addr(args, mv, y) == x,
{
    let w = moved_view(v, mv.destination, mv.shift);
    lemma_moved_free(mv, v);
    let pt = lemma_footprint_cells(m, args, w, x);
    let c = choose|c: int|
        0 <= c < w.cells.len() && #[trigger] cell_bytes(m, args, pt, w.cells[c]).contains(x);
    assert(w.cells[c] == moved_cell(v.cells[c], mv.destination, mv.shift));
    let y = lemma_moved_cell_back(mv, args, m, v.cells[c], pt, x);
    assert(cells_bytes(m, args, pt, v.cells).contains(y));
    y
}

/// **Every byte an output's view reads lies in the destination range the launch names**: from the
/// address its destination pointer receives, as many bytes as its length word. So a slot that the
/// copy fills whole holds all of the output, whatever the arguments. `at` is the output, `to` the
/// range's first address and length.
pub proof fn lemma_output_in_named(
    kd: ContractData,
    f: FrameData,
    args: Args,
    m: Mem,
    at: int,
    to: (Addr, int),
)
    requires
        copy_form(kd),
        ports_inside(f, kd),
        params_in(args, f.params@),
        names_range(kd, args, m, to.0, to.1),
        0 <= to.1,
        0 <= at < kd.outputs@.len(),
    ensures
        view_footprint(m, args, kd.outputs@[at].view.den()).subset_of(
            byte_range(to.0, to.1 as nat),
        ),
{
    let mv = lemma_form_move(kd);
    let pv = kd.inputs@[at].view.den();
    assert(kd.outputs@[at].view.den() == moved_view(pv, mv.destination, mv.shift) && view_word_free(
        pv,
    ) && view_in(pv, mv.source) && param_shift(mv.shift));
    assert forall|x: Addr| #[trigger]
        view_footprint(m, args, kd.outputs@[at].view.den()).contains(x) implies byte_range(
        to.0,
        to.1 as nat,
    ).contains(x) by {
        lemma_output_byte(kd, mv, (args, m), f, at, to, x);
    }
}

/// One byte of it. `am` is the arguments and the memory.
proof fn lemma_output_byte(
    kd: ContractData,
    mv: CopyMove,
    am: (Args, Mem),
    f: FrameData,
    at: int,
    to: (Addr, int),
    x: Addr,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        ports_inside(f, kd),
        params_in(am.0, f.params@),
        names_range(kd, am.0, am.1, to.0, to.1),
        0 <= to.1,
        0 <= at < kd.inputs@.len(),
        view_word_free(kd.inputs@[at].view.den()) && view_in(kd.inputs@[at].view.den(), mv.source)
            && param_shift(mv.shift),
        view_footprint(
            am.1,
            am.0,
            moved_view(kd.inputs@[at].view.den(), mv.destination, mv.shift),
        ).contains(x),
    ensures
        byte_range(to.0, to.1 as nat).contains(x),
{
    let (args, m) = am;
    let from = received(kd.den().events[0].launches[0], args, m)[0]->Ptr_0->Some_0;
    lemma_write_view(kd, mv);
    lemma_launch_named(kd, mv);
    lemma_launch_from(kd, mv, args, m, from);
    lemma_launch_dst(kd, mv, args, m, to.0);
    let y = lemma_moved_back(mv, args, m, kd.inputs@[at].view.den(), x);
    super::inside::lemma_port_byte(kd, f, m, args, at, y);
    lemma_read_view(kd, mv);
    assert(kd.den().events[0].reads[0] == kd.events@[0].reads@[0].den()
        && kd.den().events[0].reads.len() == 1) by {
        reveal(read_shaped);
    }
    assert(views_footprint(m, args, kd.den().events[0].reads).contains(y));
    lemma_copy_reads_named(kd, args, m, from, to.1);
    lemma_moved_named(kd, mv, args, m, from, to.0, y);
}

/// `lemma_output_in_named` for unit `u.1` of plan `u.0` of a deployment whose copies the check
/// passed, in the core's words: the unit's one launch names a peer, and at the record's arguments
/// it receives the range `to`.
pub proof fn lemma_unit_output_named(
    d: DeploymentData,
    u: (int, int),
    args: Args,
    m: Mem,
    at: int,
    to: (Addr, int),
)
    requires
        copies_ok(d),
        input_bounds_ok(d),
        0 <= u.0 < d.plans@.len(),
        0 <= u.1 < d.plans@[u.0].units@.len(),
        args_ok(d.den(), u.0 as nat, args),
        ({
            let k = contract_of(d.den(), u.0 as nat, u.1);
            let words = received(k.events[0].launches[0], args, m);
            &&& k.events.len() == 1 && k.events[0].launches.len() == 1
                && k.events[0].launches[0].peer is Some
            &&& words[0] is Ptr && words[0]->Ptr_0 is Some && words[1] == SlotWord::Ptr(Some(to.0))
                && words[2] == SlotWord::Scalar(Some(to.1), 8)
            &&& 0 <= at < k.outputs.len()
        }),
        0 <= to.1,
    ensures
        view_footprint(m, args, contract_of(d.den(), u.0 as nat, u.1).outputs[at].view).subset_of(
            byte_range(to.0, to.1 as nat),
        ),
{
    let p = d.plans@[u.0];
    let c = p.units@[u.1].contract.0 as int;
    let kd = d.contracts@[c];
    lemma_bounds_unit(d, u.0, u.1);
    assert(c < d.contracts@.len() && contract_of(d.den(), u.0 as nat, u.1) == kd.den()) by {
        reveal(PlanData::den);
    }
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    lemma_launch_den(kd.events@[0].launches@[0]);
    assert(kd.events@[0].launches@[0].peer is Some);
    assert(names_peer(kd) && is_copy(d.devices@, kd));
    assert(plan_copies_ok(d, u.0));
    assert(unit_judged(d, u.0, u.1));
    assert(ports_inside(p.frame, kd)) by {
        reveal(crate::copy::unit_copy_ok);
    }
    assert(d.den().plans[u.0].frame == p.frame.den()) by {
        reveal(PlanData::den);
    }
    lemma_frame_params(d.den(), u.0 as nat, args, p.frame);
    assert(kd.den().outputs[at] == kd.outputs@[at].den());
    assert(kd.outputs@[at].den().view == kd.outputs@[at].view.den()) by {
        reveal(OutputData::den);
    }
    lemma_output_in_named(kd, p.frame, args, m, at, to);
}

/// `lemma_copy_writes_named` for unit `u.1` of plan `u.0` of a deployment whose copies the check
/// passed, in the core's words: the unit's one launch names a peer, and at the record's arguments
/// it receives the range `to`.
pub proof fn lemma_unit_writes_named(
    d: DeploymentData,
    u: (int, int),
    args: Args,
    m: Mem,
    to: (Addr, int),
)
    requires
        copies_ok(d),
        input_bounds_ok(d),
        0 <= u.0 < d.plans@.len(),
        0 <= u.1 < d.plans@[u.0].units@.len(),
        ({
            let k = contract_of(d.den(), u.0 as nat, u.1);
            let words = received(k.events[0].launches[0], args, m);
            &&& k.events.len() == 1 && k.events[0].launches.len() == 1
                && k.events[0].launches[0].peer is Some
            &&& words[0] is Ptr && words[0]->Ptr_0 is Some && words[1] == SlotWord::Ptr(Some(to.0))
                && words[2] == SlotWord::Scalar(Some(to.1), 8)
        }),
        0 <= to.1,
    ensures
        views_write_bytes(m, args, contract_of(d.den(), u.0 as nat, u.1).events[0].writes)
            == byte_range(to.0, to.1 as nat),
{
    let c = d.plans@[u.0].units@[u.1].contract.0 as int;
    let kd = d.contracts@[c];
    lemma_bounds_unit(d, u.0, u.1);
    assert(c < d.contracts@.len() && contract_of(d.den(), u.0 as nat, u.1) == kd.den()) by {
        reveal(PlanData::den);
    }
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    lemma_launch_den(kd.events@[0].launches@[0]);
    assert(kd.events@[0].launches@[0].peer is Some);
    assert(names_peer(kd) && is_copy(d.devices@, kd));
    assert(plan_copies_ok(d, u.0));
    assert(unit_judged(d, u.0, u.1));
    lemma_copy_writes_named(kd, args, m, to.0, to.1);
}

} // verus!
