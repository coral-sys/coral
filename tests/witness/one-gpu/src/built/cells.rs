//! **What a kernel's event of the builder reads, writes and receives, for any arguments**: the
//! cells of one value and no other byte of its buffer, a pointer to any byte of a buffer, and a
//! number. Nothing here reads a plan, a run or a slot. The copies of whole blocks have `copies`'
//! lemmas.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*,
    super::world::number_word,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::*,
    crate::fits::{lemma_num, lemma_number_in, lemma_number_of, lemma_scalar},
    crate::values::{lemma_plain, lemma_term, lemma_terms},
    vstd::arithmetic::mul::lemma_mul_basics,
};
use super::data::ValuePlace;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Which bytes
/// The bytes of the value at `p`, one item's, where its buffer begins at `base`.
pub open spec fn value_bytes(base: Addr, p: ValuePlace) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            x.device == base.device && base.offset + p.first <= x.offset < base.offset + p.first
                + p.count * p.width,
    )
}

/// How many they are, for a place whose count and width are known.
pub(crate) proof fn lemma_value_len(p: ValuePlace, n: int, w: int)
    requires
        p.count == n && p.width == w,
    ensures
        p.count * p.width == n * w,
{
}

/// Such a place: its numbers have 4 or 8 bytes.
pub open spec fn place_ok(p: ValuePlace) -> bool {
    0 <= p.count && (p.width == 4 || p.width == 8)
}

// ---------------------------------------------------------------- One value's cells
/// The points of one item's value are its numbers.
proof fn lemma_one_item(m: Mem, a: Args, p: ValuePlace, pt: Point)
    ensures
        ({
            let v = full(p);
            &&& in_box(a, pt, v.rank, v.bounds) <==> pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0
                <= pt[2] < p.count
            &&& point_ok(m, a, v, pt) <==> pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2]
                < p.count
        }),
{
    let v = full(p);
    let n = p.count as int;
    lemma_num(m, a, pt, 1);
    lemma_num(m, a, pt, n);
    assert(v.bounds.len() == 3 && v.bounds[0] == num(1) && v.bounds[1] == num(1) && v.bounds[2]
        == num(n));
    if pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < n {
        assert forall|k: int|
            #![trigger eval_linear(a, pt, v.bounds[k])]
            0 <= k < 3 implies match eval_linear(a, pt, v.bounds[k]) {
            Some(b) => 0 <= pt[k] < b,
            None => false,
        } by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
    if in_box(a, pt, v.rank, v.bounds) {
        assert(eval_linear(a, pt, v.bounds[0]) == Some(1int));
        assert(eval_linear(a, pt, v.bounds[1]) == Some(1int));
        assert(eval_linear(a, pt, v.bounds[2]) == Some(n));
    }
}

/// The bytes of a value's one cell at a point of item 0, whose offset loads no word.
proof fn lemma_cell(m: Mem, a: Args, p: ValuePlace, pt: Point, x: Addr)
    requires
        a.base.contains_key(BufferId(p.buffer as nat)),
        pt.len() == 3 && pt[0] == 0,
    ensures
        ({
            let base = a.base[BufferId(p.buffer as nat)];
            let at = base.offset + p.first + p.width as int * pt[2];
            cells_bytes(m, a, pt, seq![value_cell(p)]).contains(x) <==> x.device == base.device
                && at <= x.offset < at + p.width
        }),
        !cells_reads(a, pt, seq![value_cell(p)]).contains(x),
{
    let (c, w, e) = (value_cell(p), p.width as int, pt[2]);
    let cs = seq![c];
    if p.stride == 0 {
        lemma_term(a, pt, p.first as int, w, dim(2), e);
    } else {
        lemma_terms(a, pt, p.first as int, p.stride as int, dim(0), 0, w, dim(2), e);
        lemma_mul_basics(p.stride as int);
    }
    lemma_plain(m, a, pt, c.offset.linear);
    assert(eval_affine(m, a, pt, c.offset) == Some(p.first + w * e));
    assert(cs.len() == 1 && cs[0] == c && c.offset.words.len() == 0);
    let base = a.base[BufferId(p.buffer as nat)];
    assert(cell_addr(m, a, pt, cs[0]) == Some(addr_plus(base, p.first + w * e)));
    if cells_bytes(m, a, pt, cs).contains(x) {
        let k = choose|k: int|
            0 <= k < cs.len() && #[trigger] cell_bytes(m, a, pt, cs[k]).contains(x);
        assert(k == 0);
    }
    if x.device == base.device && base.offset + p.first + w * e <= x.offset < base.offset + p.first
        + w * e + w {
        assert(cell_bytes(m, a, pt, cs[0]).contains(x));
    }
}

/// **The view of a value reads and writes that value's bytes**, at any memory.
pub(crate) proof fn lemma_cells_read(m: Mem, a: Args, p: ValuePlace)
    requires
        place_ok(p) && a.base.contains_key(BufferId(p.buffer as nat)),
    ensures
        view_footprint(m, a, full(p)) == value_bytes(a.base[BufferId(p.buffer as nat)], p),
        view_write_bytes(m, a, full(p)) == value_bytes(a.base[BufferId(p.buffer as nat)], p),
{
    let v = full(p);
    let base = a.base[BufferId(p.buffer as nat)];
    let (w, n) = (p.width as int, p.count as int);
    let s = value_bytes(base, p);
    assert(v.cells == seq![value_cell(p)] && v.write_units == v.cells && v.guards.len() == 0);
    assert forall|x: Addr| #[trigger] s.contains(x) implies view_footprint(m, a, v).contains(x)
        && view_write_bytes(m, a, v).contains(x) by {
        let d = x.offset - base.offset - p.first;
        let pt: Point = seq![0int, 0int, d / w];
        lemma_number_of(d, w, n);
        lemma_one_item(m, a, p, pt);
        lemma_cell(m, a, p, pt, x);
        assert(in_box(a, pt, v.rank, v.bounds) && guards_hold(m, a, pt, v.guards));
        assert(point_ok(m, a, v, pt));
    }
    assert forall|x: Addr| #[trigger] view_footprint(m, a, v).contains(x) implies s.contains(x) by {
        let pt = choose|pt: Point| #[trigger]
            in_box(a, pt, v.rank, v.bounds) && (guards_reads(a, pt, v.guards).contains(x)
                || cells_reads(a, pt, v.cells).contains(x) || cells_reads(
                a,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m, a, pt, v.guards) && cells_bytes(
                m,
                a,
                pt,
                v.cells,
            ).contains(x)));
        lemma_one_item(m, a, p, pt);
        lemma_cell(m, a, p, pt, x);
        assert(!guards_reads(a, pt, v.guards).contains(x));
        lemma_number_in(pt[2], w, n);
    }
    assert forall|x: Addr| #[trigger] view_write_bytes(m, a, v).contains(x) implies s.contains(
        x,
    ) by {
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, a, v, pt) && cells_bytes(m, a, pt, v.write_units).contains(x);
        lemma_one_item(m, a, p, pt);
        lemma_cell(m, a, p, pt, x);
        lemma_number_in(pt[2], w, n);
    }
    assert(view_footprint(m, a, v) =~= s);
    assert(view_write_bytes(m, a, v) =~= s);
}

/// It touches its buffer alone.
pub(crate) proof fn lemma_cells_touch(p: ValuePlace, b: BufferId)
    ensures
        view_touches(full(p), b) <==> b == BufferId(p.buffer as nat),
        cells_in(full(p).write_units, b) <==> b == BufferId(p.buffer as nat),
{
    let v = full(p);
    assert(v.cells.len() == 1 && v.cells[0] == value_cell(p) && v.write_units.len() == 1
        && v.write_units[0] == value_cell(p));
    assert(v.cells[0].buffer == BufferId(p.buffer as nat) && v.cells[0].offset.words.len() == 0);
}

/// Three views read what each reads.
pub(crate) proof fn lemma_three_reads(m: Mem, a: Args, vs: Seq<View>)
    requires
        vs.len() == 3,
    ensures
        views_footprint(m, a, vs) == view_footprint(m, a, vs[0]).union(
            view_footprint(m, a, vs[1]),
        ).union(view_footprint(m, a, vs[2])),
{
    let s = view_footprint(m, a, vs[0]).union(view_footprint(m, a, vs[1])).union(
        view_footprint(m, a, vs[2]),
    );
    assert forall|x: Addr| #[trigger] views_footprint(m, a, vs).contains(x) implies s.contains(
        x,
    ) by {
        let i = choose|i: int|
            0 <= i < vs.len() && #[trigger] view_footprint(m, a, vs[i]).contains(x);
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(views_footprint(m, a, vs) =~= s);
}

// ---------------------------------------------------------------- What a call receives
/// Byte `at` of buffer `b`, as a call receives it.
pub open spec fn pointer_to(a: Args, b: u64, at: int) -> SlotWord {
    SlotWord::Ptr(Some(addr_plus(a.base[BufferId(b as nat)], at)))
}

/// **A pointer into a buffer is the address of that byte.** With `at` 0 it is `start_of`'s.
pub(crate) proof fn lemma_pointer_in(l: Launch, a: Args, m: Mem, i: int, b: u64, at: int)
    requires
        0 <= i < l.slots.len() && l.slots[i] == start_in(b as nat, at),
        a.base.contains_key(BufferId(b as nat)),
    ensures
        received(l, a, m)[i] == pointer_to(a, b, at),
{
    reveal(received);
    lemma_num(m, a, Seq::empty(), at);
}

/// A number that the call names is that number.
pub(crate) proof fn lemma_number(l: Launch, a: Args, m: Mem, i: int, n: int)
    requires
        0 <= i < l.slots.len() && l.slots[i] == number_slot(n),
    ensures
        received(l, a, m)[i] == number_word(n),
{
    lemma_num(m, a, Seq::empty(), n);
    lemma_scalar(l, a, m, i, plain(num(n)), 8, n);
}

} // verus!
