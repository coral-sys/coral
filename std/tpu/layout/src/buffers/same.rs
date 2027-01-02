//! **Whether two layouts are one** ([`compared`]). One part of a server may check a program against
//! one layout while another part uploads the arrays by a second. Where this says yes, each chip has
//! the same bytes of a buffer under both (`lemma_same`).
use super::running::same_digit;
use super::*;
use vstd::prelude::*;

verus! {

/// **What a chip has under one layout it has under the other.**
pub proof fn lemma_same(a: Layout, b: Layout, k: int, s: int, c: int, bytes: Seq<u8>)
    requires
        same(a, b),
        0 <= k < a.lasting@.len(),
        0 <= s < a.lasting@[k].buffer_layout.stretches@.len(),
    ensures
        a.lasting@[k].name == b.lasting@[k].name,
        a.lasting@[k].kind == b.lasting@[k].kind,
        all_bytes(a.lasting@[k].buffer_layout) == all_bytes(b.lasting@[k].buffer_layout),
        part_in(a.lasting@[k].buffer_layout, s, c, bytes) == part_in(
            b.lasting@[k].buffer_layout,
            s,
            c,
            bytes,
        ),
{
    let (x, y) = (a.lasting@[k], b.lasting@[k]);
    assert(same_lasting(x, y));
    let (p, q) = (x.buffer_layout, y.buffer_layout);
    lemma_same_begins(p, q, p.stretches@.len() as int);
    lemma_same_begins(p, q, s);
    assert(same_stretch_layout(p.stretches@[s], q.stretches@[s]));
    lemma_same_part(p.stretches@[s], q.stretches@[s], c, stretch(p, s, bytes));
    assert(stretch(p, s, bytes) =~= stretch(q, s, bytes)) by {
        reveal(stretch);
        reveal(byte_in);
    }
}

/// **Of two layouts that are one, one is right as the other is**, and each entry has its name and
/// as many stretches in both.
pub proof fn lemma_same_right(a: Layout, b: Layout)
    requires
        same(a, b),
    ensures
        a.lasting@.len() == b.lasting@.len(),
        layout_right(a) ==> layout_right(b),
        forall|k: int|
            0 <= k < a.lasting@.len() ==> (#[trigger] a.lasting@[k]).name == b.lasting@[k].name
                && a.lasting@[k].buffer_layout.stretches@.len()
                == b.lasting@[k].buffer_layout.stretches@.len(),
{
    assert forall|k: int| 0 <= k < a.lasting@.len() implies (#[trigger] a.lasting@[k]).name
        == b.lasting@[k].name && a.lasting@[k].buffer_layout.stretches@.len()
        == b.lasting@[k].buffer_layout.stretches@.len() by {
        assert(same_lasting(a.lasting@[k], b.lasting@[k]));
    }
    if layout_right(a) {
        assert(layout_right(b)) by {
            reveal(layout_right);
            assert forall|k: int| 0 <= k < b.lasting@.len() implies all_fit(
                (#[trigger] b.lasting@[k]).buffer_layout,
            ) by {
                let (x, y) = (a.lasting@[k], b.lasting@[k]);
                assert(same_lasting(x, y));
                reveal(all_fit);
                assert forall|s: int| 0 <= s < y.buffer_layout.stretches@.len() implies fits(
                    #[trigger] y.buffer_layout.stretches@[s],
                ) && cells(y.buffer_layout.stretches@[s]) % (y.buffer_layout.blocks as int)
                    == 0 by {
                    assert(same_stretch_layout(
                        x.buffer_layout.stretches@[s],
                        y.buffer_layout.stretches@[s],
                    ));
                    lemma_same_fits(x.buffer_layout.stretches@[s], y.buffer_layout.stretches@[s]);
                }
            }
            assert forall|j: int, k: int, n: int| #[trigger]
                is_entry(b, j, n) && #[trigger] is_entry(b, k, n) implies j == k by {
                assert(same_lasting(a.lasting@[j], b.lasting@[j]));
                assert(same_lasting(a.lasting@[k], b.lasting@[k]));
                assert(is_entry(a, j, n) && is_entry(a, k, n));
            }
        }
    }
}

/// Where a stretch begins.
proof fn lemma_same_begins(p: BufferLayout, q: BufferLayout, n: int)
    requires
        p.blocks == q.blocks,
        n <= p.stretches@.len() == q.stretches@.len(),
        forall|j: int|
            0 <= j < p.stretches@.len() ==> same_stretch_layout(
                #[trigger] p.stretches@[j],
                #[trigger] q.stretches@[j],
            ),
    ensures
        begins(p, n) == begins(q, n),
    decreases n,
{
    if 0 < n {
        lemma_same_begins(p, q, n - 1);
        assert(same_stretch_layout(p.stretches@[n - 1], q.stretches@[n - 1]));
    }
}

proof fn lemma_same_fits(a: StretchLayout, b: StretchLayout)
    requires
        same_stretch_layout(a, b),
        fits(a),
    ensures
        fits(b),
{
    reveal(fits);
    assert forall|g: int, i: int| #[trigger] stands(b, g, i) implies stands(a, g, i) by {}
    assert forall|i: int| 0 <= i < b.digits@.len() implies #[trigger] placed(b, i) by {
        assert(placed(a, i));
        if !is_chip(a, i) {
            let g = choose|g: int| stands(a, g, i);
            assert(stands(b, g, i));
        }
    }
}

/// Of one stretch.
pub proof fn lemma_same_part(a: StretchLayout, b: StretchLayout, c: int, bytes: Seq<u8>)
    requires
        same_stretch_layout(a, b),
    ensures
        fits(a) == fits(b),
        shape(a) == shape(b),
        array_bytes(a) == array_bytes(b),
        buffer_bytes(a) == buffer_bytes(b),
        part(a, c, bytes) == part(b, c, bytes),
{
    assert(shape(a) =~= shape(b));
    if fits(a) {
        lemma_same_fits(a, b);
    }
    if fits(b) {
        lemma_same_fits(b, a);
    }
    assert forall|y: Seq<int>| cell_at(a, c, y) == #[trigger] cell_at(b, c, y) by {
        reveal(cell_at);
        assert(digits_at(a, c, y) =~= digits_at(b, c, y));
    }
    reveal(part);
    assert(part(a, c, bytes) =~= part(b, c, bytes));
}

fn same_lengths(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len(),
            i <= a@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            assert(a@[i as int] != b@[i as int]);
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Whether two layouts of a stretch are equal.
pub fn compared_stretch(a: &StretchLayout, b: &StretchLayout) -> (r: bool)
    ensures
        r == same_stretch_layout(*a, *b),
{
    if a.element != b.element || !same_lengths(a.digits.as_slice(), b.digits.as_slice()) || a.chip
        != b.chip || a.array.len() != b.array.len() {
        return false;
    }
    let mut g: usize = 0;
    while g < a.array.len()
        invariant
            a.array@.len() == b.array@.len(),
            g <= a.array@.len(),
            forall|j: int| 0 <= j < g ==> #[trigger] a.array@[j] == b.array@[j],
        decreases a.array@.len() - g,
    {
        if !same_digit(a.array[g], b.array[g]) {
            assert(a.array@[g as int] != b.array@[g as int]);
            return false;
        }
        g += 1;
    }
    assert(a.array@ =~= b.array@);
    true
}

fn same_kind(a: BufferKind, b: BufferKind) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (BufferKind::Weight, BufferKind::Weight)
        | (BufferKind::MadeNew, BufferKind::MadeNew) => true,
        (BufferKind::InPlace { stays: x }, BufferKind::InPlace { stays: y }) => x == y,
        _ => false,
    }
}

fn compared_lasting(a: &Lasting, b: &Lasting) -> (r: bool)
    ensures
        r == same_lasting(*a, *b),
{
    let (p, q) = (&a.buffer_layout.stretches, &b.buffer_layout.stretches);
    if a.name != b.name || a.buffer_layout.blocks != b.buffer_layout.blocks || !same_kind(
        a.kind,
        b.kind,
    ) || p.len() != q.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < p.len()
        invariant
            p@ == a.buffer_layout.stretches@ && q@ == b.buffer_layout.stretches@,
            p@.len() == q@.len(),
            k <= p@.len(),
            forall|j: int| 0 <= j < k ==> same_stretch_layout(#[trigger] p@[j], #[trigger] q@[j]),
        decreases p@.len() - k,
    {
        if !compared_stretch(&p[k], &q[k]) {
            assert(!same_stretch_layout(p@[k as int], q@[k as int]));
            return false;
        }
        k += 1;
    }
    true
}

/// **Whether two layouts are one.**
pub fn compared(a: &Layout, b: &Layout) -> (r: bool)
    ensures
        r == same(*a, *b),
{
    if a.lasting.len() != b.lasting.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < a.lasting.len()
        invariant
            a.lasting@.len() == b.lasting@.len(),
            k <= a.lasting@.len(),
            forall|j: int|
                0 <= j < k ==> same_lasting(#[trigger] a.lasting@[j], #[trigger] b.lasting@[j]),
        decreases a.lasting@.len() - k,
    {
        if !compared_lasting(&a.lasting[k], &b.lasting[k]) {
            assert(!same_lasting(a.lasting@[k as int], b.lasting@[k as int]));
            return false;
        }
        k += 1;
    }
    true
}

} // verus!
