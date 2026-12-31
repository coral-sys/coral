//! **Where a packed output stores the cached position of one token** (`lemma_position_stored`): the
//! point of the output, and its place in the buffer, once the token's slot is known.
//!
//! `packed_out` says that every live token has points and no other has one. A reader of the same
//! cached positions, another unit of the same record, needs the way back: token `t` whose slot is
//! the place that closes cached position `r` of page `g` stores element `e` at the point
//! `packed_point`, and the cell there is `base + pb * g + rb * r + w * e`. The slot is read twice,
//! where the unit starts, since the facts that bound it are the first event's, and where it ends,
//! since that is the memory a unit's outputs are spoken of in.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use crate::packed_out::*;
use crate::page_out::*;
use crate::paged_read::*;
use crate::unit_packed_out::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_block_in_pool};
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The slot word of a packed view.
// verus-lint: allow(no-new-open-spec): the word of one guard
pub open spec fn packed_slot(w: View) -> Word {
    w.guards[0].words[0].1
}

/// The places a cached position of a packed view.
// verus-lint: allow(no-new-open-spec): the number of one guard
pub open spec fn packed_places(w: View) -> int {
    w.guards[3].linear.terms[0].0
}

/// The cached positions a page of a packed view.
// verus-lint: allow(no-new-open-spec): the number of one bound
pub open spec fn packed_positions(w: View) -> int {
    w.bounds[5].constant
}

/// The point of token `at.0`, element `at.1`, in cached position `at.3` of page `at.2`.
// verus-lint: allow(no-new-open-spec): six coordinates
pub open spec fn packed_point(pp: int, at: (int, int, int, int)) -> Point {
    seq![at.0, 0, at.1, 1 + pp * at.2 + at.3, at.2, at.3]
}

/// A cell's place in its buffer: `n.0 + n.1 * page + n.2 * position + n.3 * element`.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn packed_place(n: (int, int, int, int)) -> Linear {
    dims_lin(n.0, seq![(n.1, 4), (n.2, 5), (n.3, 2)])
}

/// The slot whose token stores in cached position `at.3` of page `at.2`: the place that closes that
/// cached position.
#[verifier::opaque]
pub open spec fn position_slot(w: View, at: (int, int, int, int)) -> int {
    closing_place(packed_places(w), packed_positions(w) * at.2 + at.3)
}

/// Where element `at.1` of that cached position lies in the buffer, by the numbers `n`.
#[verifier::opaque]
pub open spec fn cell_place(n: (int, int, int, int), at: (int, int, int, int)) -> int {
    n.0 + n.1 * at.2 + n.2 * at.3 + n.3 * at.1
}

/// The view says its own numbers.
proof fn lemma_packed_numbers(x: PackedWriteForm)
    requires
        x.ok(),
    ensures
        packed_slot(x.v) == x.t && packed_places(x.v) == x.k && packed_positions(x.v) == x.g.pp,
        2 <= x.k && 0 < x.g.pp && linear_dims_below(x.t.index, 1) && linear_dims_below(x.items, 0),
        x.v.guards == packed_guards(x.t, x.k, x.g.pp) && x.v.write_units.len() == 1,
        x.v.write_units[0].offset.linear == packed_place((x.g.base, x.g.pb, x.g.rb, x.g.w)),
{
    reveal(PackedWriteForm::ok);
    assert(x.v.guards[0].words[0] == (1int, x.t));
    assert(x.v.guards[3] == slot_under(x.t, -1, x.k));
    assert(x.v.guards[3].linear.terms[0] == (x.k, Var::Dim(DimId(3))));
}

/// One place in the buffer has one set of numbers.
proof fn lemma_place_numbers(a: (int, int, int, int), b: (int, int, int, int))
    requires
        packed_place(a) == packed_place(b),
    ensures
        a == b,
{
    let (s, t) = (packed_place(a), packed_place(b));
    assert(s.constant == a.0 && t.constant == b.0);
    assert(s.terms[0].0 == a.1 && s.terms[1].0 == a.2 && s.terms[2].0 == a.3);
    assert(t.terms[0].0 == b.1 && t.terms[1].0 == b.2 && t.terms[2].0 == b.3);
}

/// An output that `unit_packed_out` accepted.
pub ghost struct PackedOutput {
    /// The plan's frame.
    pub f: FrameData,
    /// The unit's contract.
    pub k: ContractData,
    /// The unit's binding.
    pub b: BindingData,
    /// The output.
    pub o: int,
    /// The elements of a value.
    pub len: u64,
    /// Facts that hold where the unit starts.
    pub pre: Seq<AssertData>,
}

impl PackedOutput {
    /// Its view.
    // verus-lint: allow(no-new-open-spec): one field
    pub open spec fn stored(self) -> View {
        self.k.outputs@[self.o].view.den()
    }

    /// The arguments are the frame's, and the output's facts hold at `m`.
    #[verifier::opaque]
    pub open spec fn starts(self, m: Mem, args: Args) -> bool {
        &&& params_in(args, self.f.params@) && ints_hold(asserts_den(self.pre), m, args)
        &&& forall|x: int| 0 <= x < self.f.buffers@.len() ==> #[trigger] buf_ready(args, self.f, x)
    }
}

/// The three facts about the slots, where the unit starts, and a page count.
proof fn lemma_slots_held(y: PackedOutput, p: (PackedWriteForm, int), m: Mem, args: Args)
    requires
        out_packed(y.f, y.k, y.b, y.o, y.len, y.pre, p) && y.starts(m, args),
    ensures
        p.0.slots(m, args, p.1) && (page_count(args, p.0.g) matches Some(n) && n >= 1),
{
    reveal(PackedOutput::starts);
    reveal(out_packed);
    reveal(slots_listed);
    let (x, pre) = (p.0, y.pre);
    lemma_listed_fact(m, args, pre, slot_least(x.items, x.t, p.1));
    lemma_listed_fact(m, args, pre, slot_low(x.items, x.places(), x.t));
    lemma_listed_fact(m, args, pre, slot_distinct(x.items, x.t));
    reveal(pages_some);
}

/// The buffer of a packed output is one of the frame's.
proof fn lemma_packed_based(y: PackedOutput, p: (PackedWriteForm, int), m: Mem, args: Args)
    requires
        out_packed(y.f, y.k, y.b, y.o, y.len, y.pre, p) && y.starts(m, args),
    ensures
        args.base.contains_key(p.0.v.write_units[0].buffer),
{
    reveal(PackedOutput::starts);
    reveal(out_packed);
    let (f, v) = (y.f, y.k.outputs@[y.o].view);
    lemma_packed_numbers(p.0);
    assert(v.write_units@.len() == 1 && v.den().write_units[0] == v.write_units@[0].den()) by {
        reveal(ViewData::den);
    }
    assert(v.write_units@[0].buffer.0 < f.buffers@.len()) by {
        reveal(view_fits);
        reveal(cells_fit);
    }
    assert(buf_ready(args, f, v.write_units@[0].buffer.0 as int));
}

/// The point is one of the view's, where the token's slot is the place that closes the point's
/// cached position.
proof fn lemma_point_stored(x: PackedWriteForm, m: Mem, args: Args, at: (int, int, int, int))
    requires
        x.ok() && x.there(args, at.0),
        0 <= at.1 < x.g.ne && 0 <= at.2 && 0 <= at.3 < x.g.pp,
        at.2 < page_count(args, x.g)->Some_0 && 0 <= x.g.pp * at.2 + at.3 < x.g.pp * page_count(
            args,
            x.g,
        )->Some_0,
        word_value(m, args, seq![at.0], x.t) == Some(closing_place(x.k, x.g.pp * at.2 + at.3)),
    ensures
        point_ok(m, args, x.v, packed_point(x.g.pp, at)),
{
    let pt = packed_point(x.g.pp, at);
    lemma_packed_numbers(x);
    lemma_packed_box(args, x, pt);
    lemma_slot_at(m, args, pt, x.t);
    lemma_packed_stored(m, args, x.t, x.k, x.g.pp, pt);
}

/// The cached position is one of the pool's, by the facts about the slots.
proof fn lemma_position_in_pool(
    x: PackedWriteForm,
    low: int,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
)
    requires
        x.ok() && x.slots(m, args, low) && x.there(args, at.0),
        0 <= at.2 && 0 <= at.3 < x.g.pp,
        word_value(m, args, seq![at.0], x.t) == Some(closing_place(x.k, x.g.pp * at.2 + at.3)),
    ensures
        at.2 < page_count(args, x.g)->Some_0 && 0 <= x.g.pp * at.2 + at.3 < x.g.pp * page_count(
            args,
            x.g,
        )->Some_0,
{
    lemma_packed_numbers(x);
    let _ = lemma_slot_of(m, args, x, low, at.0);
    lemma_block_in_pool(x.k, x.g.pp, page_count(args, x.g)->Some_0, (at.2, at.3));
}

/// The numbers of an accepted output, with what holds of them where the unit starts.
proof fn lemma_accepted(y: PackedOutput, m: Mem, args: Args) -> (p: (PackedWriteForm, int))
    requires
        out_is_packed(y.f, y.k, y.b, y.o, y.len, y.pre) && y.starts(m, args),
    ensures
        p.0.ok() && p.0.v == y.stored() && y.len == p.0.g.ne && y.k.items.den().linear == p.0.items,
        p.0.slots(m, args, p.1) && (page_count(args, p.0.g) matches Some(n) && n >= 1),
        args.base.contains_key(p.0.v.write_units[0].buffer),
{
    reveal(out_is_packed);
    let p = choose|p: (PackedWriteForm, int)| #[trigger]
        out_packed(y.f, y.k, y.b, y.o, y.len, y.pre, p);
    lemma_slots_held(y, p, m, args);
    lemma_packed_based(y, p, m, args);
    reveal(out_packed);
    p
}

/// The point is one of the view's where the unit ends, by the slot at both ends of the unit.
proof fn lemma_point_there(
    x: PackedWriteForm,
    low: int,
    ms: (Mem, Mem),
    args: Args,
    at: (int, int, int, int),
)
    requires
        x.ok() && x.slots(ms.0, args, low) && (page_count(args, x.g) matches Some(n) && n >= 1),
        eval_linear(args, Seq::empty(), x.items) matches Some(c) && 0 <= at.0 < c,
        0 <= at.1 < x.g.ne && 0 <= at.2 && 0 <= at.3 < x.g.pp,
        word_value(ms.0, args, seq![at.0], x.t) == Some(position_slot(x.v, at)) && word_value(
            ms.1,
            args,
            seq![at.0],
            x.t,
        ) == Some(position_slot(x.v, at)),
    ensures
        point_ok(ms.1, args, x.v, packed_point(x.g.pp, at)),
{
    reveal(position_slot);
    lemma_packed_numbers(x);
    lemma_position_in_pool(x, low, ms.0, args, at);
    lemma_point_stored(x, ms.1, args, at);
}

/// The point's cell, by the cached position's page and its element.
proof fn lemma_cell_stored(
    x: PackedWriteForm,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
    n: (int, int, int, int),
)
    requires
        x.ok() && x.v.write_units[0].offset.linear == packed_place(n),
    ensures
        eval_affine(m, args, packed_point(x.g.pp, at), x.v.write_units[0].offset) == Some(
            cell_place(n, at),
        ),
{
    reveal(cell_place);
    let pt = packed_point(x.g.pp, at);
    lemma_packed_numbers(x);
    lemma_place_numbers(n, (x.g.base, x.g.pb, x.g.rb, x.g.w));
    lemma_packed_cell(m, args, x, pt);
    assert(pt[4] == at.2 && pt[5] == at.3 && pt[2] == at.1);
}

/// **Token `at.0` stores element `at.1` of its value in cached position `at.3` of page `at.2`**,
/// where its slot is the place that closes that cached position: at the point `packed_point`, in
/// the cell that the view's numbers `n` give. `ms`: the memory where the unit starts, and the one
/// where it ends.
pub proof fn lemma_position_stored(
    y: PackedOutput,
    ms: (Mem, Mem),
    args: Args,
    at: (int, int, int, int),
    n: (int, int, int, int),
)
    requires
        out_is_packed(y.f, y.k, y.b, y.o, y.len, y.pre) && y.starts(ms.0, args),
        eval_linear(args, Seq::empty(), y.k.items.den().linear) matches Some(c) && 0 <= at.0 < c,
        ({
            let w = y.stored();
            &&& 0 <= at.1 < y.len && 0 <= at.2 && 0 <= at.3 < packed_positions(w)
            &&& word_value(ms.0, args, seq![at.0], packed_slot(w)) == Some(position_slot(w, at))
                && word_value(ms.1, args, seq![at.0], packed_slot(w)) == Some(position_slot(w, at))
            &&& w.write_units[0].offset.linear == packed_place(n)
        }),
    ensures
        ({
            let w = y.stored();
            let pt = packed_point(packed_positions(w), at);
            &&& point_ok(ms.1, args, w, pt) && w.write_units.len() == 1 && args.base.contains_key(
                w.write_units[0].buffer,
            )
            &&& eval_affine(ms.1, args, pt, w.write_units[0].offset) == Some(cell_place(n, at))
        }),
{
    let (p, w) = (lemma_accepted(y, ms.0, args), y.stored());
    let (x, low) = p;
    lemma_packed_numbers(x);
    lemma_point_there(x, low, ms, args, at);
    lemma_cell_stored(x, ms.1, args, at, n);
}

} // verus!
