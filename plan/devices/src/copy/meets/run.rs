//! **A byte copy is a copy run**: a run that moved the `n` bytes from address `s` to address `d`
//! (the three words the copy's launch receives), loaded only from `s` on and stored only from `d`
//! on, is `copy_run` of the contract. The block's footprint is exactly those bytes: every byte the
//! read covers lies in `[s, s + n)` and moves to the same place from `d`, and every byte of
//! `[d, d + n)` is a write byte. Whoever runs the copy states the bytes (the host fill kernel); the
//! integer facts after it stay its own to earn.
#[cfg(verus_keep_ghost)]
use {
    super::inside::{lemma_block_at, lemma_footprint_cells, lemma_in_block},
    super::{
        copy_run, form_names, lemma_moved_cell_addr, lemma_point_free, lemma_sum_concat,
        moved_addr, point_free, same_byte, shift_val, CopyMove,
    },
    crate::copy::{
        args_name, block_first, block_len, block_read, copy_form, moved_cell, moved_first,
        moves_at, param_shift, ptr_at, scalar_of, scaled, view_in, view_word_free, write_of,
    },
    coral_plan_ir::data::{ArgData, ContractData, EventData, LaunchData, ViewData},
    crate::devices::lemma_contract_den,
    coral_plan_ir::facts::lemma_event_den,
    coral_spec::execution::plan_verifier::{cells_in, event_touches, view_touches},
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::View,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::{event_writes_buffer, received, SlotWord},
};
use coral_spec::execution::memory::Addr;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The three words a copy's launch receives: the source's first byte `s`, the destination's `d`,
/// and `n` bytes.
// verus-lint: allow(no-new-open-spec): the words a host kernel records; the fill kernel compares its own with them
pub open spec fn copy_words(s: Addr, d: Addr, n: nat) -> Seq<SlotWord> {
    seq![SlotWord::Ptr(Some(s)), SlotWord::Ptr(Some(d)), SlotWord::Scalar(Some(n as int), 8)]
}

/// The bytes a copy moves: `n` from `s` to `d`.
pub ghost struct CopyRun {
    /// The source's first byte.
    pub source: Addr,
    /// The destination's first byte.
    pub destination: Addr,
    /// The bytes moved.
    pub bytes: nat,
}

/// `k` times each term: their sum is `k` times theirs.
proof fn lemma_sum_scaled(args: Args, pt: Point, ts: Seq<(int, Var)>, k: int, n: nat)
    requires
        n <= ts.len(),
    ensures
        sum_terms(args, pt, ts.map_values(|t: (int, Var)| (k * t.0, t.1)), n) == (match sum_terms(
            args,
            pt,
            ts,
            n,
        ) {
            Some(v) => Some(k * v),
            None => None,
        }),
    decreases n,
{
    if n == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(k);
    } else {
        lemma_sum_scaled(args, pt, ts, k, (n - 1) as nat);
        let u = ts.map_values(|t: (int, Var)| (k * t.0, t.1));
        assert(u[n - 1] == (k * ts[n - 1].0, ts[n - 1].1));
        match (sum_terms(args, pt, ts, (n - 1) as nat), var_val(args, pt, ts[n - 1].1)) {
            (Some(r), Some(x)) => {
                vstd::arithmetic::mul::lemma_mul_is_distributive_add(k, r, ts[n - 1].0 * x);
                vstd::arithmetic::mul::lemma_mul_is_associative(k, ts[n - 1].0, x);
            },
            _ => {},
        }
    }
}

/// Once `b`'s first `n` terms have no sum, neither has `a + b` over `a` and them.
pub(super) proof fn lemma_sum_none_right(
    args: Args,
    pt: Point,
    a: Seq<(int, Var)>,
    b: Seq<(int, Var)>,
    n: nat,
)
    requires
        n <= b.len(),
        sum_terms(args, pt, b, n) is None,
    ensures
        sum_terms(args, pt, a + b, a.len() + n) is None,
    decreases n,
{
    if n > 0 {
        assert((a + b)[a.len() + n - 1] == b[n - 1]);
        if sum_terms(args, pt, b, (n - 1) as nat) is None {
            lemma_sum_none_right(args, pt, a, b, (n - 1) as nat);
        }
    }
}

// ---------------------------------------------------------------- The form's parts a run reads
/// The read's part of the copy form: one word-free block in the source buffer, the contract's one
/// event reads it, and the shift names parameters only.
#[verifier::opaque]
pub closed spec fn copy_read_form(kd: ContractData, mv: CopyMove) -> bool {
    let r = kd.events@[0].reads@[0];
    &&& kd.events@.len() >= 1 && kd.events@[0].reads@.len() >= 1
    &&& block_read(r) && param_shift(mv.shift) && view_in(r.den(), mv.source) && view_word_free(
        r.den(),
    )
    &&& kd.den().events.len() == 1 && kd.den().events[0].reads == seq![r.den()]
}

/// The launch's part: it names the moved range.
#[verifier::opaque]
pub closed spec fn copy_launch_form(kd: ContractData, mv: CopyMove) -> bool {
    let e = kd.events@[0];
    &&& kd.events@.len() >= 1 && e.reads@.len() >= 1 && e.launches@.len() >= 1
    &&& args_name(e.launches@[0], e.reads@[0], mv.source, mv.destination, mv.shift)
    &&& kd.den().events.len() == 1 && kd.den().events[0].launches.len() >= 1
    &&& kd.den().events[0].launches[0] == e.launches@[0].den()
}

/// The write's part: the contract's one event writes the read moved.
#[verifier::opaque]
pub closed spec fn copy_write_form(kd: ContractData, mv: CopyMove) -> bool {
    let e = kd.events@[0];
    &&& kd.events@.len() >= 1 && e.reads@.len() >= 1 && e.writes@.len() >= 1
    &&& kd.den().events.len() == 1 && kd.den().events[0].writes == seq![
        write_of(e.reads@[0].den(), mv.destination, mv.shift),
    ]
}

/// The parts of the copy form a run reads.
// verus-lint: allow(no-new-open-spec): the conjunction of three opaque parts; each lemma reveals the part it reads
pub open spec fn copy_forms(kd: ContractData, mv: CopyMove) -> bool {
    copy_read_form(kd, mv) && copy_launch_form(kd, mv) && copy_write_form(kd, mv)
}

/// The copy form, and the move it names, give its parts.
pub proof fn lemma_form_bits(kd: ContractData, mv: CopyMove)
    requires
        copy_form(kd),
        form_names(kd, mv),
    ensures
        copy_forms(kd, mv),
{
    reveal(copy_read_form);
    reveal(copy_launch_form);
    reveal(copy_write_form);
    let e = kd.events@[0];
    lemma_contract_den(kd);
    lemma_event_den(e);
    assert(moves_at(e, mv.source, mv.destination, mv.shift));
    assert(kd.den().events[0].reads =~= seq![e.reads@[0].den()]);
    assert(kd.den().events[0].writes =~= seq![e.writes@[0].den()]);
}

/// The two buffers of the move are the read's and the write's, and the write has one cell.
pub proof fn lemma_move_ids(kd: ContractData, mv: CopyMove)
    requires
        copy_forms(kd, mv),
    ensures
        mv.source == BufferId(kd.events@[0].reads@[0].cells@[0].buffer.0 as nat),
        kd.events@[0].writes@[0].cells@.len() >= 1,
        mv.destination == BufferId(kd.events@[0].writes@[0].cells@[0].buffer.0 as nat),
{
    reveal(copy_read_form);
    reveal(copy_write_form);
    let e = kd.events@[0];
    let r = e.reads@[0];
    lemma_contract_den(kd);
    lemma_event_den(e);
    reveal(ViewData::den);
    assert(r.den().cells[0] == r.cells@[0].den());
    assert(kd.den().events[0].writes[0] == e.writes@[0].den());
    assert(e.writes@[0].den().cells.len() == 1);
    assert(e.writes@[0].den().cells[0] == e.writes@[0].cells@[0].den());
}

/// **A copy touches two buffers**: the one that it reads its block from, and the one that it
/// writes.
pub proof fn lemma_copy_touches(kd: ContractData, mv: CopyMove)
    requires
        copy_form(kd),
        form_names(kd, mv),
    ensures
        forall|b: BufferId| #[trigger]
            event_touches(kd.den().events[0], b) ==> b == mv.source || b == mv.destination,
        forall|b: BufferId| #[trigger]
            event_writes_buffer(kd.den().events[0], b) ==> b == mv.destination,
{
    lemma_form_bits(kd, mv);
    reveal(copy_read_form);
    reveal(copy_write_form);
    let e = kd.den().events[0];
    let r = kd.events@[0].reads@[0].den();
    let w = write_of(r, mv.destination, mv.shift);
    assert(e.reads == seq![r] && e.writes == seq![w]);
    assert(view_word_free(w) && view_in(w, mv.destination));
    assert forall|b: BufferId| #[trigger] event_touches(e, b) implies b == mv.source || b
        == mv.destination by {
        if exists|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) {
            assert(view_touches(r, b));
        } else {
            assert(view_touches(w, b));
        }
    }
    assert forall|b: BufferId| #[trigger] event_writes_buffer(e, b) implies b == mv.destination by {
        reveal(event_writes_buffer);
        let k = choose|k: int|
            0 <= k < e.writes.len() && cells_in(#[trigger] e.writes[k].write_units, b);
        assert(e.writes[k] == w);
    }
}

// ---------------------------------------------------------------- The launch's words
/// What one slot of a launch receives (the core's `received`, slot by slot).
#[verifier::opaque]
pub open spec fn slot_word(s: ArgSlot, args: Args, m: Mem) -> SlotWord {
    match s {
        ArgSlot::Ptr { buffer, offset } => SlotWord::Ptr(
            match eval_affine(m, args, Seq::empty(), offset) {
                Some(o) => if args.base.contains_key(buffer) {
                    Some(
                        Addr {
                            device: args.base[buffer].device,
                            offset: args.base[buffer].offset + o,
                        },
                    )
                } else {
                    None
                },
                None => None,
            },
        ),
        ArgSlot::Scalar { value, width } => SlotWord::Scalar(
            eval_affine(m, args, Seq::empty(), value),
            width,
        ),
        ArgSlot::Null => SlotWord::Null,
    }
}

/// `received` slot by slot.
proof fn lemma_received_slot(l: Launch, args: Args, m: Mem, k: int)
    requires
        0 <= k < l.slots.len(),
    ensures
        received(l, args, m)[k] == slot_word(l.slots[k], args, m),
{
    reveal(received);
    reveal(slot_word);
}

/// A pointer slot at offset `o` of buffer `b` that receives `x`: `b` has a base, `o` evaluates, `x`
/// is the base plus it.
proof fn lemma_ptr_word(a: ArgData, b: BufferId, o: Linear, args: Args, m: Mem, x: Addr)
    requires
        ptr_at(a, b, o),
        slot_word(a.den(), args, m) == SlotWord::Ptr(Some(x)),
    ensures
        args.base.contains_key(b),
        eval_linear(args, Seq::empty(), o) matches Some(v) && x == addr_plus(args.base[b], v),
{
    reveal(slot_word);
    assert(a->Ptr_offset.den().words =~= Seq::<(int, Word)>::empty());
}

/// A scalar slot of value `o` that receives `n`: `o` evaluates to `n`.
proof fn lemma_scalar_word(a: ArgData, o: Linear, args: Args, m: Mem, n: nat)
    requires
        scalar_of(a, o),
        slot_word(a.den(), args, m) == SlotWord::Scalar(Some(n as int), 8),
    ensures
        eval_linear(args, Seq::empty(), o) == Some(n as int),
{
    reveal(slot_word);
    assert(a->Scalar_value.den().words =~= Seq::<(int, Word)>::empty());
}

/// The moved first byte is the first byte plus the shift, when both evaluate.
proof fn lemma_moved_first(r: ViewData, sh: Linear, args: Args)
    requires
        block_read(r),
        param_shift(sh),
        eval_linear(args, Seq::empty(), block_first(r)) is Some,
        eval_linear(args, Seq::empty(), moved_first(r, sh)) is Some,
    ensures
        eval_linear(args, Seq::empty(), sh) is Some,
        eval_linear(args, Seq::empty(), moved_first(r, sh)) == Some(
            eval_linear(args, Seq::empty(), block_first(r))->Some_0 + eval_linear(
                args,
                Seq::empty(),
                sh,
            )->Some_0,
        ),
{
    let pt = Seq::<int>::empty();
    let (f, g) = (block_first(r), moved_first(r, sh));
    assert(sh.stride_terms.len() == 0 && f.stride_terms.len() == 0 && g.stride_terms.len() == 0);
    assert(g.terms == f.terms + sh.terms);
    if sum_terms(args, pt, sh.terms, sh.terms.len()) is None {
        lemma_sum_none_right(args, pt, f.terms, sh.terms, sh.terms.len());
    }
    lemma_sum_concat(args, pt, f.terms, sh.terms, sh.terms.len());
}

/// The block's length is its width times its count.
proof fn lemma_block_len(r: ViewData, args: Args, n: nat)
    requires
        block_read(r),
        eval_linear(args, Seq::empty(), block_len(r)) == Some(n as int),
    ensures
        eval_linear(args, Seq::empty(), r.bounds@[0].den()) matches Some(top) && n
            == r.cells@[0].width as int * top,
{
    let pt = Seq::<int>::empty();
    let c = r.bounds@[0].den();
    let w = r.cells@[0].width as int;
    lemma_sum_scaled(args, pt, c.terms, w, c.terms.len());
    assert(c.stride_terms.len() == 0);
    assert(scaled(c, w).stride_terms.len() == 0);
    match sum_terms(args, pt, c.terms, c.terms.len()) {
        Some(t) => {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add(w, c.constant, t);
        },
        None => {},
    }
}

/// The block's first byte and count name parameters only: one value at every point.
proof fn lemma_block_free(r: ViewData, args: Args)
    requires
        block_read(r),
    ensures
        forall|pt: Point| #[trigger]
            eval_linear(args, pt, block_first(r)) == eval_linear(
                args,
                Seq::empty(),
                block_first(r),
            ),
        forall|pt: Point| #[trigger]
            eval_linear(args, pt, r.bounds@[0].den()) == eval_linear(
                args,
                Seq::empty(),
                r.bounds@[0].den(),
            ),
{
    let (f, c) = (block_first(r), r.bounds@[0].den());
    assert(point_free(f) && point_free(c)) by {
        assert(forall|t: int| 0 <= t < f.terms.len() ==> (#[trigger] f.terms[t]).1 is Param);
        assert(forall|t: int| 0 <= t < c.terms.len() ==> (#[trigger] c.terms[t]).1 is Param);
    }
    assert forall|q: Point| #[trigger]
        eval_linear(args, q, f) == eval_linear(args, Seq::empty(), f) by {
        lemma_point_free(args, f, q, Seq::empty());
    }
    assert forall|q: Point| #[trigger]
        eval_linear(args, q, c) == eval_linear(args, Seq::empty(), c) by {
        lemma_point_free(args, c, q, Seq::empty());
    }
}

/// **Where the block lies under `args`**: both buffers have a base, the shift evaluates, the
/// source's first byte `s` is the source buffer's base plus the block's first byte `lo`, the
/// destination's `d` is the target's plus `lo` and the shift, the length `n` is the width times the
/// count, and the first byte and count are one value at every point.
#[verifier::opaque]
pub open spec fn block_at(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    s: Addr,
    d: Addr,
    n: nat,
) -> bool {
    let r = kd.events@[0].reads@[0];
    &&& args.base.contains_key(mv.source) && args.base.contains_key(mv.destination)
    &&& eval_linear(args, Seq::empty(), mv.shift) is Some
    &&& eval_linear(args, Seq::empty(), block_first(r)) matches Some(lo) && s == addr_plus(
        args.base[mv.source],
        lo,
    ) && d == addr_plus(args.base[mv.destination], lo + shift_val(args, mv))
    &&& eval_linear(args, Seq::empty(), r.bounds@[0].den()) matches Some(top) && n
        == r.cells@[0].width as int * top
    &&& forall|pt: Point| #[trigger]
        eval_linear(args, pt, block_first(r)) == eval_linear(args, Seq::empty(), block_first(r))
    &&& forall|pt: Point| #[trigger]
        eval_linear(args, pt, r.bounds@[0].den()) == eval_linear(
            args,
            Seq::empty(),
            r.bounds@[0].den(),
        )
}

/// The launch's three slots as data, and the words they receive.
proof fn lemma_launch_slots(kd: ContractData, mv: CopyMove, args: Args, m: Mem, sp: CopyRun)
    requires
        copy_launch_form(kd, mv),
        received(kd.den().events[0].launches[0], args, m) == copy_words(
            sp.source,
            sp.destination,
            sp.bytes,
        ),
    ensures
        kd.events@[0].launches@[0].args@.len() == 3,
        ptr_at(
            kd.events@[0].launches@[0].args@[0],
            mv.source,
            block_first(kd.events@[0].reads@[0]),
        ),
        ptr_at(
            kd.events@[0].launches@[0].args@[1],
            mv.destination,
            moved_first(kd.events@[0].reads@[0], mv.shift),
        ),
        scalar_of(kd.events@[0].launches@[0].args@[2], block_len(kd.events@[0].reads@[0])),
        slot_word(kd.events@[0].launches@[0].args@[0].den(), args, m) == SlotWord::Ptr(
            Some(sp.source),
        ),
        slot_word(kd.events@[0].launches@[0].args@[1].den(), args, m) == SlotWord::Ptr(
            Some(sp.destination),
        ),
        slot_word(kd.events@[0].launches@[0].args@[2].den(), args, m) == SlotWord::Scalar(
            Some(sp.bytes as int),
            8,
        ),
{
    reveal(copy_launch_form);
    let l = kd.events@[0].launches@[0];
    reveal(LaunchData::den);
    assert(l.den().slots == l.args@.map_values(|a: ArgData| a.den()));
    lemma_received_slot(l.den(), args, m, 0);
    lemma_received_slot(l.den(), args, m, 1);
    lemma_received_slot(l.den(), args, m, 2);
}

/// The launch's three words under `args`: the source pointer, the destination pointer and the
/// length.
proof fn lemma_slot_words(kd: ContractData, mv: CopyMove, args: Args, m: Mem, sp: CopyRun)
    requires
        copy_launch_form(kd, mv),
        received(kd.den().events[0].launches[0], args, m) == copy_words(
            sp.source,
            sp.destination,
            sp.bytes,
        ),
    ensures
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), block_first(kd.events@[0].reads@[0])) matches Some(lo)
            && sp.source == addr_plus(args.base[mv.source], lo),
        eval_linear(
            args,
            Seq::empty(),
            moved_first(kd.events@[0].reads@[0], mv.shift),
        ) matches Some(g) && sp.destination == addr_plus(args.base[mv.destination], g),
        eval_linear(args, Seq::empty(), block_len(kd.events@[0].reads@[0])) == Some(
            sp.bytes as int,
        ),
{
    lemma_launch_slots(kd, mv, args, m, sp);
    let r = kd.events@[0].reads@[0];
    let l = kd.events@[0].launches@[0];
    lemma_ptr_word(l.args@[0], mv.source, block_first(r), args, m, sp.source);
    lemma_ptr_word(l.args@[1], mv.destination, moved_first(r, mv.shift), args, m, sp.destination);
    lemma_scalar_word(l.args@[2], block_len(r), args, m, sp.bytes);
}

/// **The launch's words name the block** (`block_at`).
pub proof fn lemma_block_facts(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    s: Addr,
    d: Addr,
    n: nat,
)
    requires
        copy_read_form(kd, mv),
        copy_launch_form(kd, mv),
        received(kd.den().events[0].launches[0], args, m) == copy_words(s, d, n),
    ensures
        block_at(kd, mv, args, s, d, n),
{
    lemma_slot_words(kd, mv, args, m, CopyRun { source: s, destination: d, bytes: n });
    reveal(copy_read_form);
    reveal(block_at);
    let r = kd.events@[0].reads@[0];
    lemma_moved_first(r, mv.shift, args);
    lemma_block_len(r, args, n);
    lemma_block_free(r, args);
}

/// **The launch's words name the block**: for a caller with the copy form.
pub proof fn lemma_block_words(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m: Mem,
    s: Addr,
    d: Addr,
    n: nat,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        received(kd.den().events[0].launches[0], args, m) == copy_words(s, d, n),
    ensures
        block_at(kd, mv, args, s, d, n),
        mv.source == BufferId(kd.events@[0].reads@[0].cells@[0].buffer.0 as nat),
        kd.events@[0].writes@[0].cells@.len() >= 1,
        mv.destination == BufferId(kd.events@[0].writes@[0].cells@[0].buffer.0 as nat),
{
    lemma_form_bits(kd, mv);
    lemma_block_facts(kd, mv, args, m, s, d, n);
    lemma_move_ids(kd, mv);
}

/// **A copy whose write sits at its read's offset moves by nothing**: its shift is 0 under any
/// arguments.
pub proof fn lemma_no_shift(kd: ContractData, mv: CopyMove, args: Args)
    requires
        copy_form(kd),
        form_names(kd, mv),
        kd.events@[0].writes@[0].cells@.len() >= 1,
        kd.events@[0].writes@[0].cells@[0].offset.den()
            == kd.events@[0].reads@[0].cells@[0].offset.den(),
    ensures
        eval_linear(args, Seq::empty(), mv.shift) == Some(0int),
{
    let e = kd.events@[0];
    let r = e.reads@[0];
    assert(block_read(r));
    assert(moves_at(e, mv.source, mv.destination, mv.shift));
    assert(param_shift(mv.shift));
    reveal(ViewData::den);
    let rv = r.den();
    assert(e.writes@[0].den() == write_of(rv, mv.destination, mv.shift));
    assert(rv.cells.len() == 1);
    assert(e.writes@[0].den().cells[0] == e.writes@[0].cells@[0].den());
    assert(rv.cells[0] == r.cells@[0].den());
    let o = rv.cells[0].offset.linear;
    let mo = moved_cell(rv.cells[0], mv.destination, mv.shift).offset.linear;
    assert(mo == o);
    assert(mo.terms.len() == o.terms.len() + mv.shift.terms.len());
    assert(mv.shift.terms.len() == 0 && mv.shift.constant == 0);
}

// ---------------------------------------------------------------- The block's bytes
/// The block's first byte is `lo` and its count `top` at every point.
#[verifier::opaque]
pub open spec fn block_vals(r: ViewData, args: Args, lo: int, top: int) -> bool {
    &&& forall|pt: Point| #[trigger] eval_linear(args, pt, block_first(r)) == Some(lo)
    &&& forall|pt: Point| #[trigger] eval_linear(args, pt, r.bounds@[0].den()) == Some(top)
}

/// `block_at` gives the block's first byte and count at every point.
proof fn lemma_block_vals(kd: ContractData, mv: CopyMove, args: Args, sp: CopyRun)
    requires
        block_at(kd, mv, args, sp.source, sp.destination, sp.bytes),
    ensures
        block_vals(
            kd.events@[0].reads@[0],
            args,
            eval_linear(args, Seq::empty(), block_first(kd.events@[0].reads@[0]))->Some_0,
            eval_linear(args, Seq::empty(), kd.events@[0].reads@[0].bounds@[0].den())->Some_0,
        ),
{
    reveal(block_at);
    reveal(block_vals);
}

/// **A byte the read covers lies in one cell**: cell `q` of the block, from the source's base plus
/// `lo + w * q`.
proof fn lemma_read_cell(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m0: Mem,
    lo: int,
    top: int,
    y: Addr,
) -> (q: int)
    requires
        copy_read_form(kd, mv),
        block_vals(kd.events@[0].reads@[0], args, lo, top),
        args.base.contains_key(mv.source),
        view_footprint(m0, args, kd.events@[0].reads@[0].den()).contains(y),
    ensures
        0 <= q < top,
        y.device == args.base[mv.source].device,
        args.base[mv.source].offset + lo + kd.events@[0].reads@[0].cells@[0].width as int * q
            <= y.offset < args.base[mv.source].offset + lo
            + kd.events@[0].reads@[0].cells@[0].width as int * q
            + kd.events@[0].reads@[0].cells@[0].width as int,
{
    reveal(copy_read_form);
    reveal(block_vals);
    let r = kd.events@[0].reads@[0];
    let pt = lemma_footprint_cells(m0, args, r.den(), y);
    reveal(ViewData::den);
    let rv = r.den();
    let q = pt[0];
    let w = r.cells@[0].width as int;
    assert(rv.bounds[0] == r.bounds@[0].den());
    assert(eval_linear(args, pt, rv.bounds[0]) == Some(top));
    assert(pt =~= seq![q]);
    lemma_block_at(args, r, q);
    let ck = choose|ck: int|
        0 <= ck < rv.cells.len() && #[trigger] cell_bytes(m0, args, pt, rv.cells[ck]).contains(y);
    assert(ck == 0);
    let cell = rv.cells[0];
    assert(cell == r.cells@[0].den());
    assert(cell_addr(m0, args, pt, cell) == Some(addr_plus(args.base[mv.source], lo + w * q)));
    q
}

/// **A byte the read covers lies in `[s, s + n)` and moves to its place from `d`.**
proof fn lemma_read_byte(kd: ContractData, mv: CopyMove, args: Args, m0: Mem, sp: CopyRun, y: Addr)
    requires
        copy_read_form(kd, mv),
        block_at(kd, mv, args, sp.source, sp.destination, sp.bytes),
        view_footprint(m0, args, kd.events@[0].reads@[0].den()).contains(y),
    ensures
        byte_range(sp.source, sp.bytes).contains(y),
        moved_addr(args, mv, y) == addr_plus(sp.destination, y.offset - sp.source.offset),
{
    let r = kd.events@[0].reads@[0];
    lemma_block_vals(kd, mv, args, sp);
    reveal(block_at);
    let lo = eval_linear(args, Seq::empty(), block_first(r))->Some_0;
    let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
    let w = r.cells@[0].width as int;
    let q = lemma_read_cell(kd, mv, args, m0, lo, top, y);
    let b = args.base[mv.source].offset;
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, top, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(w, q, 1);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q + 1);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    vstd::arithmetic::mul::lemma_mul_nonnegative(w, q);
}

/// **The moved cell at element `q` holds the moved bytes of cell `q`**, at a point of the write
/// view.
proof fn lemma_write_cell(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m0: Mem,
    lo: int,
    top: int,
    q: int,
)
    requires
        copy_read_form(kd, mv),
        block_vals(kd.events@[0].reads@[0], args, lo, top),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        0 <= q < top,
    ensures
        write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift).write_units.len() == 1,
        point_ok(
            m0,
            args,
            write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift),
            seq![q],
        ),
        cell_bytes(
            m0,
            args,
            seq![q],
            write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift).write_units[0],
        ) == byte_range(
            moved_addr(
                args,
                mv,
                addr_plus(
                    args.base[mv.source],
                    lo + kd.events@[0].reads@[0].cells@[0].width as int * q,
                ),
            ),
            kd.events@[0].reads@[0].cells@[0].width as nat,
        ),
{
    reveal(copy_read_form);
    reveal(block_vals);
    let r = kd.events@[0].reads@[0];
    reveal(ViewData::den);
    let rv = r.den();
    let wv = write_of(rv, mv.destination, mv.shift);
    let w = r.cells@[0].width as int;
    let pt = seq![q];
    lemma_block_at(args, r, q);
    let cell = rv.cells[0];
    assert(cell == r.cells@[0].den());
    assert(cell_addr(m0, args, pt, cell) == Some(addr_plus(args.base[mv.source], lo + w * q)));
    lemma_moved_cell_addr(m0, m0, args, mv, cell, pt);
    assert(wv.write_units[0] == moved_cell(cell, mv.destination, mv.shift));
    assert(rv.bounds =~= seq![r.bounds@[0].den()]);
    assert(in_box(args, pt, wv.rank, wv.bounds));
}

/// **A byte of `[d, d + n)` lies in the moved cell `q`.**
proof fn lemma_written_byte_in_moved_cell(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    sp: CopyRun,
    x: Addr,
) -> (q: int)
    requires
        block_at(kd, mv, args, sp.source, sp.destination, sp.bytes),
        byte_range(sp.destination, sp.bytes).contains(x),
    ensures
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        0 <= q < eval_linear(args, Seq::empty(), kd.events@[0].reads@[0].bounds@[0].den())->Some_0,
        byte_range(
            moved_addr(
                args,
                mv,
                addr_plus(
                    args.base[mv.source],
                    eval_linear(args, Seq::empty(), block_first(kd.events@[0].reads@[0]))->Some_0
                        + kd.events@[0].reads@[0].cells@[0].width as int * q,
                ),
            ),
            kd.events@[0].reads@[0].cells@[0].width as nat,
        ).contains(x),
{
    reveal(block_at);
    let r = kd.events@[0].reads@[0];
    let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
    let w = r.cells@[0].width as int;
    let off = x.offset - sp.destination.offset;
    if top <= 0 {
        vstd::arithmetic::mul::lemma_mul_inequality(top, 0, w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
        vstd::arithmetic::mul::lemma_mul_basics(w);
    }
    if w == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(top);
    }
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    coral_math::index::lemma_index_digits(off as nat, top as nat, w as nat);
    let q = off / w;
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q);
    q
}

/// **Every byte of `[d, d + n)` is a write byte**: the moved cell at element `q` covers it.
proof fn lemma_write_byte(kd: ContractData, mv: CopyMove, args: Args, m0: Mem, sp: CopyRun, x: Addr)
    requires
        copy_read_form(kd, mv),
        block_at(kd, mv, args, sp.source, sp.destination, sp.bytes),
        byte_range(sp.destination, sp.bytes).contains(x),
    ensures
        view_write_bytes(
            m0,
            args,
            write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift),
        ).contains(x),
{
    let r = kd.events@[0].reads@[0];
    lemma_block_vals(kd, mv, args, sp);
    let q = lemma_written_byte_in_moved_cell(kd, mv, args, sp, x);
    let wv = write_of(r.den(), mv.destination, mv.shift);
    let lo = eval_linear(args, Seq::empty(), block_first(r))->Some_0;
    let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
    lemma_write_cell(kd, mv, args, m0, lo, top, q);
    let pt = seq![q];
    assert(cell_bytes(m0, args, pt, wv.write_units[0]).contains(x));
    assert(cells_bytes(m0, args, pt, wv.write_units).contains(x));
}

/// **A byte of `[s, s + n)` is a byte the read covers.**
proof fn lemma_load_byte(kd: ContractData, mv: CopyMove, args: Args, m0: Mem, sp: CopyRun, y: Addr)
    requires
        copy_read_form(kd, mv),
        block_at(kd, mv, args, sp.source, sp.destination, sp.bytes),
        byte_range(sp.source, sp.bytes).contains(y),
    ensures
        view_footprint(m0, args, kd.events@[0].reads@[0].den()).contains(y),
{
    reveal(copy_read_form);
    reveal(block_at);
    let r = kd.events@[0].reads@[0];
    assert(eval_linear(args, seq![0int], block_first(r)) == eval_linear(
        args,
        Seq::empty(),
        block_first(r),
    ));
    assert(eval_linear(args, seq![0int], r.bounds@[0].den()) == eval_linear(
        args,
        Seq::empty(),
        r.bounds@[0].den(),
    ));
    vstd::arithmetic::mul::lemma_mul_is_commutative(
        r.cells@[0].width as int,
        eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0,
    );
    lemma_in_block(m0, args, r, mv.source, y);
}

/// A write byte is a byte of the moved cell at some element `q` of the block.
proof fn lemma_write_pt(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m0: Mem,
    lo: int,
    top: int,
    x: Addr,
) -> (q: int)
    requires
        copy_read_form(kd, mv),
        block_vals(kd.events@[0].reads@[0], args, lo, top),
        view_write_bytes(
            m0,
            args,
            write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift),
        ).contains(x),
    ensures
        0 <= q < top,
        cell_bytes(
            m0,
            args,
            seq![q],
            moved_cell(kd.events@[0].reads@[0].den().cells[0], mv.destination, mv.shift),
        ).contains(x),
{
    let r = kd.events@[0].reads@[0];
    reveal(copy_read_form);
    reveal(block_vals);
    reveal(ViewData::den);
    let rv = r.den();
    let wv = write_of(rv, mv.destination, mv.shift);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m0, args, wv, pt) && cells_bytes(m0, args, pt, wv.write_units).contains(x);
    assert(rv.bounds[0] == r.bounds@[0].den());
    assert(eval_linear(args, pt, wv.bounds[0]) == Some(top));
    let q = pt[0];
    assert(pt =~= seq![q]);
    let ck = choose|ck: int|
        0 <= ck < wv.write_units.len() && #[trigger] cell_bytes(
            m0,
            args,
            pt,
            wv.write_units[ck],
        ).contains(x);
    assert(ck == 0);
    assert(wv.write_units[0] == moved_cell(rv.cells[0], mv.destination, mv.shift));
    q
}

/// The moved cell at element `q` is `w` bytes from the moved address of cell `q`.
proof fn lemma_write_addr(kd: ContractData, mv: CopyMove, args: Args, m0: Mem, lo: int, q: int)
    requires
        copy_read_form(kd, mv),
        forall|pt: Point| #[trigger]
            eval_linear(args, pt, block_first(kd.events@[0].reads@[0])) == Some(lo),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
    ensures
        cell_bytes(
            m0,
            args,
            seq![q],
            moved_cell(kd.events@[0].reads@[0].den().cells[0], mv.destination, mv.shift),
        ) == byte_range(
            moved_addr(
                args,
                mv,
                addr_plus(
                    args.base[mv.source],
                    lo + kd.events@[0].reads@[0].cells@[0].width as int * q,
                ),
            ),
            kd.events@[0].reads@[0].cells@[0].width as nat,
        ),
{
    let r = kd.events@[0].reads@[0];
    reveal(copy_read_form);
    reveal(ViewData::den);
    let pt = seq![q];
    lemma_block_at(args, r, q);
    let cell = r.den().cells[0];
    assert(cell == r.cells@[0].den());
    assert(cell_addr(m0, args, pt, cell) == Some(
        addr_plus(args.base[mv.source], lo + r.cells@[0].width as int * q),
    ));
    lemma_moved_cell_addr(m0, m0, args, mv, cell, pt);
}

/// **A write byte lies in one moved cell**: cell `q` of the block, moved.
proof fn lemma_write_point(
    kd: ContractData,
    mv: CopyMove,
    args: Args,
    m0: Mem,
    lo: int,
    top: int,
    x: Addr,
) -> (q: int)
    requires
        copy_read_form(kd, mv),
        block_vals(kd.events@[0].reads@[0], args, lo, top),
        args.base.contains_key(mv.source) && args.base.contains_key(mv.destination),
        eval_linear(args, Seq::empty(), mv.shift) is Some,
        view_write_bytes(
            m0,
            args,
            write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift),
        ).contains(x),
    ensures
        0 <= q < top,
        byte_range(
            moved_addr(
                args,
                mv,
                addr_plus(
                    args.base[mv.source],
                    lo + kd.events@[0].reads@[0].cells@[0].width as int * q,
                ),
            ),
            kd.events@[0].reads@[0].cells@[0].width as nat,
        ).contains(x),
{
    let q = lemma_write_pt(kd, mv, args, m0, lo, top, x);
    assert(forall|pt: Point| #[trigger]
        eval_linear(args, pt, block_first(kd.events@[0].reads@[0])) == Some(lo)) by {
        reveal(block_vals);
    }
    lemma_write_addr(kd, mv, args, m0, lo, q);
    q
}

/// **A write byte lies in `[d, d + n)`**: the moved cell at element `q` is the destination's first
/// byte plus `w * q`.
proof fn lemma_write_in(kd: ContractData, mv: CopyMove, args: Args, m0: Mem, sp: CopyRun, x: Addr)
    requires
        copy_read_form(kd, mv),
        block_at(kd, mv, args, sp.source, sp.destination, sp.bytes),
        view_write_bytes(
            m0,
            args,
            write_of(kd.events@[0].reads@[0].den(), mv.destination, mv.shift),
        ).contains(x),
    ensures
        byte_range(sp.destination, sp.bytes).contains(x),
{
    let r = kd.events@[0].reads@[0];
    lemma_block_vals(kd, mv, args, sp);
    reveal(block_at);
    let lo = eval_linear(args, Seq::empty(), block_first(r))->Some_0;
    let top = eval_linear(args, Seq::empty(), r.bounds@[0].den())->Some_0;
    let w = r.cells@[0].width as int;
    let q = lemma_write_point(kd, mv, args, m0, lo, top, x);
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, top, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(w, q, 1);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, q + 1);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, top);
    vstd::arithmetic::mul::lemma_mul_nonnegative(w, q);
}

/// **A copy's footprint is its byte range**: every byte of `[s, s + n)` is one the read covers, and
/// the write bytes are exactly `[d, d + n)`, when the launch's words are `s`, `d` and `n`.
pub proof fn lemma_copy_footprint(kd: ContractData, mv: CopyMove, args: Args, m0: Mem, sp: CopyRun)
    requires
        copy_form(kd),
        form_names(kd, mv),
        received(kd.den().events[0].launches[0], args, m0) == copy_words(
            sp.source,
            sp.destination,
            sp.bytes,
        ),
    ensures
        byte_range(sp.source, sp.bytes).subset_of(
            views_footprint(m0, args, kd.den().events[0].reads),
        ),
        views_write_bytes(m0, args, kd.den().events[0].writes) == byte_range(
            sp.destination,
            sp.bytes,
        ),
{
    lemma_form_bits(kd, mv);
    lemma_block_facts(kd, mv, args, m0, sp.source, sp.destination, sp.bytes);
    let rd = kd.events@[0].reads@[0].den();
    let wv = write_of(rd, mv.destination, mv.shift);
    assert(kd.den().events[0].reads == seq![rd] && kd.den().events[0].writes == seq![wv]) by {
        reveal(copy_read_form);
        reveal(copy_write_form);
    }
    assert forall|y: Addr| byte_range(sp.source, sp.bytes).contains(y) implies views_footprint(
        m0,
        args,
        kd.den().events[0].reads,
    ).contains(y) by {
        lemma_load_byte(kd, mv, args, m0, sp, y);
        assert(view_footprint(m0, args, kd.den().events[0].reads[0]).contains(y));
    }
    assert forall|x: Addr|
        byte_range(sp.destination, sp.bytes).contains(x) implies views_write_bytes(
        m0,
        args,
        kd.den().events[0].writes,
    ).contains(x) by {
        lemma_write_byte(kd, mv, args, m0, sp, x);
        assert(view_write_bytes(m0, args, kd.den().events[0].writes[0]).contains(x));
    }
    assert forall|x: Addr|
        views_write_bytes(m0, args, kd.den().events[0].writes).contains(x) implies byte_range(
        sp.destination,
        sp.bytes,
    ).contains(x) by {
        let k = choose|k: int|
            0 <= k < kd.den().events[0].writes.len() && #[trigger] view_write_bytes(
                m0,
                args,
                kd.den().events[0].writes[k],
            ).contains(x);
        assert(k == 0);
        lemma_write_in(kd, mv, args, m0, sp, x);
    }
    assert(views_write_bytes(m0, args, kd.den().events[0].writes) =~= byte_range(
        sp.destination,
        sp.bytes,
    ));
}

/// **A byte copy is a copy run**: the launch's words are `s`, `d` and `n`; every byte of
/// `[s, s + n)` has its state at the same place from `d` after the event; the event loaded only
/// from `[s, s + n)`, stored only into `[d, d + n)` and changed nothing else; and its integer facts
/// after hold when those before did (the caller's).
pub proof fn lemma_byte_copy_run(
    kd: ContractData,
    mv: CopyMove,
    ev: UnitEvent,
    s: Addr,
    d: Addr,
    n: nat,
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        ev.events.len() == 1,
        received(kd.den().events[0].launches[0], ev.args, ev.events[0].m0) == copy_words(s, d, n),
        forall|i: int|
            0 <= i < n ==> #[trigger] same_byte(
                ev.events[0].m1,
                addr_plus(d, i),
                ev.events[0].m0,
                addr_plus(s, i),
            ),
        ev.events[0].loads.subset_of(byte_range(s, n)),
        ev.events[0].stores.subset_of(byte_range(d, n)),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
        ints_hold(kd.den().events[0].int_pre, ev.events[0].m0, ev.args) ==> ints_hold(
            kd.den().events[0].int_post,
            ev.events[0].m1,
            ev.args,
        ),
    ensures
        copy_run(kd.den(), mv, ev),
{
    lemma_form_bits(kd, mv);
    let args = ev.args;
    let m0 = ev.events[0].m0;
    let m1 = ev.events[0].m1;
    lemma_block_facts(kd, mv, args, m0, s, d, n);
    run_from_bytes(kd, mv, ev, s, d, n);
}

/// Every byte the read covers has its state at its moved address.
proof fn lemma_run_moved(kd: ContractData, mv: CopyMove, ev: UnitEvent, sp: CopyRun)
    requires
        copy_read_form(kd, mv),
        block_at(kd, mv, ev.args, sp.source, sp.destination, sp.bytes),
        ev.events.len() == 1,
        forall|i: int|
            0 <= i < sp.bytes ==> #[trigger] same_byte(
                ev.events[0].m1,
                addr_plus(sp.destination, i),
                ev.events[0].m0,
                addr_plus(sp.source, i),
            ),
    ensures
        forall|y: Addr|
            views_footprint(ev.events[0].m0, ev.args, kd.den().events[0].reads).contains(y)
                ==> same_byte(
                ev.events[0].m1,
                #[trigger] moved_addr(ev.args, mv, y),
                ev.events[0].m0,
                y,
            ),
{
    let rd = kd.events@[0].reads@[0].den();
    assert(kd.den().events[0].reads == seq![rd]) by {
        reveal(copy_read_form);
    }
    let reads = kd.den().events[0].reads;
    assert forall|y: Addr|
        views_footprint(ev.events[0].m0, ev.args, reads).contains(y) implies same_byte(
        ev.events[0].m1,
        #[trigger] moved_addr(ev.args, mv, y),
        ev.events[0].m0,
        y,
    ) by {
        let k = choose|k: int|
            0 <= k < reads.len() && #[trigger] view_footprint(
                ev.events[0].m0,
                ev.args,
                reads[k],
            ).contains(y);
        assert(k == 0);
        lemma_read_byte(kd, mv, ev.args, ev.events[0].m0, sp, y);
        let i = y.offset - sp.source.offset;
        assert(addr_plus(sp.source, i) == y);
        assert(same_byte(
            ev.events[0].m1,
            addr_plus(sp.destination, i),
            ev.events[0].m0,
            addr_plus(sp.source, i),
        ));
    }
}

/// The event loaded only bytes the read covers.
proof fn lemma_run_loads(kd: ContractData, mv: CopyMove, ev: UnitEvent, sp: CopyRun)
    requires
        copy_read_form(kd, mv),
        block_at(kd, mv, ev.args, sp.source, sp.destination, sp.bytes),
        ev.events.len() == 1,
        ev.events[0].loads.subset_of(byte_range(sp.source, sp.bytes)),
    ensures
        ev.events[0].loads.subset_of(
            views_footprint(ev.events[0].m0, ev.args, kd.den().events[0].reads),
        ),
{
    let rd = kd.events@[0].reads@[0].den();
    assert(kd.den().events[0].reads == seq![rd]) by {
        reveal(copy_read_form);
    }
    assert forall|y: Addr| ev.events[0].loads.contains(y) implies views_footprint(
        ev.events[0].m0,
        ev.args,
        kd.den().events[0].reads,
    ).contains(y) by {
        lemma_load_byte(kd, mv, ev.args, ev.events[0].m0, sp, y);
        assert(view_footprint(ev.events[0].m0, ev.args, kd.den().events[0].reads[0]).contains(y));
    }
}

/// The event stored only write bytes.
proof fn lemma_run_stores(kd: ContractData, mv: CopyMove, ev: UnitEvent, sp: CopyRun)
    requires
        copy_read_form(kd, mv),
        copy_write_form(kd, mv),
        block_at(kd, mv, ev.args, sp.source, sp.destination, sp.bytes),
        ev.events.len() == 1,
        ev.events[0].stores.subset_of(byte_range(sp.destination, sp.bytes)),
    ensures
        ev.events[0].stores.subset_of(
            views_write_bytes(ev.events[0].m0, ev.args, kd.den().events[0].writes),
        ),
{
    let rd = kd.events@[0].reads@[0].den();
    assert(kd.den().events[0].writes == seq![write_of(rd, mv.destination, mv.shift)]) by {
        reveal(copy_write_form);
    }
    assert forall|x: Addr| ev.events[0].stores.contains(x) implies views_write_bytes(
        ev.events[0].m0,
        ev.args,
        kd.den().events[0].writes,
    ).contains(x) by {
        lemma_write_byte(kd, mv, ev.args, ev.events[0].m0, sp, x);
        assert(view_write_bytes(ev.events[0].m0, ev.args, kd.den().events[0].writes[0]).contains(
            x,
        ));
    }
}

/// `lemma_byte_copy_run`, from the form's parts.
proof fn run_from_bytes(kd: ContractData, mv: CopyMove, ev: UnitEvent, s: Addr, d: Addr, n: nat)
    requires
        copy_forms(kd, mv),
        block_at(kd, mv, ev.args, s, d, n),
        ev.events.len() == 1,
        forall|i: int|
            0 <= i < n ==> #[trigger] same_byte(
                ev.events[0].m1,
                addr_plus(d, i),
                ev.events[0].m0,
                addr_plus(s, i),
            ),
        ev.events[0].loads.subset_of(byte_range(s, n)),
        ev.events[0].stores.subset_of(byte_range(d, n)),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
        ints_hold(kd.den().events[0].int_pre, ev.events[0].m0, ev.args) ==> ints_hold(
            kd.den().events[0].int_post,
            ev.events[0].m1,
            ev.args,
        ),
    ensures
        copy_run(kd.den(), mv, ev),
{
    let sp = CopyRun { source: s, destination: d, bytes: n };
    lemma_run_moved(kd, mv, ev, sp);
    lemma_run_loads(kd, mv, ev, sp);
    lemma_run_stores(kd, mv, ev, sp);
    assert(ev.args.base.contains_key(mv.source) && ev.args.base.contains_key(mv.destination)
        && eval_linear(ev.args, Seq::empty(), mv.shift) is Some) by {
        reveal(block_at);
    }
    reveal(copy_run);
}

} // verus!
