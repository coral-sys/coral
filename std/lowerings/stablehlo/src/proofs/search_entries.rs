//! **The entries of a chip's part of each text, out of the index's pages** (`entries` in
//! [`crate::emit::search`]): which cells of the store stand at a place (`lemma_entry_at`).
//!
//! A text's pages are listed, and page `k` of them belongs to part `k mod parts`. So the lists are
//! laid out in turns, one of each part, and turned, so that a chip takes those of its part at once.
//! Place `j` is then line `j mod each` of the listed page `j / each * parts + part`.
//!
//! An entry's number is its code times its scale, both as the store has them: a code of FP8 or its
//! bits, a scale as a number, as the bits of one, or as its exponent alone (`code_read`,
//! `scale_read`). Nothing is asked of what is stored: a cell that has no number gives none.
#[cfg(verus_keep_ghost)]
use super::{array_places::lemma_place_of, indices::lemma_two, last_rows::*, store::*};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Number, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The sizes
/// The sizes of the index and of what is read out of it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct IndexSizes {
    /// Pages of the store.
    pub stored: u64,
    /// Entries of a page.
    pub each: u64,
    /// Numbers of an entry.
    pub width: u64,
    /// Texts.
    pub texts: u64,
    /// Pages of a part that a text has room for.
    pub pages: u64,
    /// Parts of a text.
    pub parts: u64,
}

impl IndexSizes {
    /// The places of a part.
    pub(crate) open spec fn places(self) -> int {
        self.pages * self.each
    }

    /// Each array has its length.
    // verus-lint: allow(no-new-open-spec): the sizes of an index, which a public promise names
    pub open(crate) spec fn fit(self) -> bool {
        &&& 0 < self.each && 0 < self.parts && 0 < self.stored
        &&& self.pages * self.parts <= u64::MAX && self.pages * self.each <= u64::MAX
    }

    /// The pages listed for a part of each text.
    pub(crate) open spec fn own(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.texts, self.pages] }
    }

    /// An entry a line, page by page.
    pub(crate) open spec fn paged(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.texts, self.pages, self.each, self.width] }
    }

    /// An entry a place.
    // verus-lint: allow(no-new-open-spec): the sizes of an index, which a public promise names
    pub open(crate) spec fn placed(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.texts, self.places() as u64, self.width] }
    }

    /// A number an entry, page by page.
    pub(crate) open spec fn lines(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.texts, self.pages, self.each] }
    }
}

/// The index, as the program takes it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct IndexArrays {
    /// `[stored, each, width]`.
    pub codes: HloMeaning,
    /// `[stored, each]`.
    pub scales: HloMeaning,
    /// `[texts, pages * parts]`.
    pub lists: HloMeaning,
    /// The types of a code and of a scale.
    pub kept: (Element, Element),
}

// ---------------------------------------------------------------- What a stored cell reads as
/// The number of a code that is kept in this type: a number of FP8, or the bits of one.
pub(crate) open spec fn code_read(w: RunStart, from: Element, n: HloNum) -> HloNum {
    converted(
        if from is F8E4M3Fn {
            n
        } else {
            rebitten(w.decode, n, from, Element::F8E4M3Fn)
        },
        Element::Bf16,
    )
}

/// The bits of the f32 that a byte stands for as its exponent: of 2^-127 for byte 0.
pub(crate) open spec fn exponent_bits(n: HloNum) -> HloNum {
    let place = two(
        BinaryOperation::Multiply,
        Element::U32,
        converted(n, Element::U32),
        number(Number::Int(0x80_0000i64), Element::U32),
    );
    two(
        BinaryOperation::Maximum,
        Element::U32,
        place,
        number(Number::Int(0x40_0000i64), Element::U32),
    )
}

/// The number of a scale that is kept in this type: a number, the bits of an f32, or its exponent.
pub(crate) open spec fn scale_read(w: RunStart, from: Element, n: HloNum) -> HloNum {
    if from is Bf16 {
        n
    } else if from is U8 {
        converted(rebitten(w.decode, exponent_bits(n), Element::U32, Element::F32), Element::Bf16)
    } else if from is U32 {
        converted(rebitten(w.decode, n, from, Element::F32), Element::Bf16)
    } else {
        converted(n, Element::Bf16)
    }
}

/// Every element of `out` is what the scale at the same place reads as.
#[verifier::opaque]
pub(crate) open spec fn scales_read(from: Element, out: HloMeaning, x: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.exact ==> #[trigger] (out(w).at)(c, i) == scale_read(w, from, (x(w).at)(c, i))
}

// ---------------------------------------------------------------- Which page
/// The pages of chip `c`'s part, `[texts, pages]`: the lists in turns, turned, and its row.
pub(crate) open spec fn own_pages(
    z: IndexSizes,
    lists: HloMeaning,
    part: HloMeaning,
) -> HloMeaning {
    let (e, in_turns) = (Element::I32, seq![z.texts, z.pages, z.parts]);
    means::take_rows(
        means::transpose(
            seq![2usize, 0, 1],
            means::reshape(lists, Ty { element: e, shape: in_turns }),
            Ty { element: e, shape: seq![z.parts, z.texts, z.pages] },
        ),
        part,
        z.own(),
    )
}

/// The place of an index of three numbers.
pub(crate) proof fn lemma_flat_three(s: Seq<u64>, i: HloIndex)
    requires
        s.len() == 3 && i.len() == 3,
    ensures
        flat(s, i) == (i[0] * s[1] + i[1]) * s[2] + i[2],
{
    lemma_flat_one(s[0], i[0]);
    lemma_flat_more(seq![s[0]], seq![i[0]], s[1], i[1]);
    lemma_flat_more(seq![s[0], s[1]], seq![i[0], i[1]], s[2], i[2]);
    assert(seq![s[0]].push(s[1]) =~= seq![s[0], s[1]]);
    assert(seq![i[0]].push(i[1]) =~= seq![i[0], i[1]]);
    assert(seq![s[0], s[1]].push(s[2]) =~= s);
    assert(seq![i[0], i[1]].push(i[2]) =~= i);
}

/// Number `k` of the turns is the lists' number `k * parts + p`.
proof fn lemma_in_turns(z: IndexSizes, (t, k, p): (int, int, int))
    requires
        z.fit() && 0 <= t < z.texts && 0 <= k < z.pages && 0 <= p < z.parts,
    ensures
        0 <= k * z.parts + p < z.pages * z.parts,
        unflat(
            seq![z.texts, (z.pages * z.parts) as u64],
            flat(seq![z.texts, z.pages, z.parts], seq![t, k, p]),
        ) == seq![t, k * z.parts + p],
{
    let (pages, parts) = (z.pages as int, z.parts as int);
    lemma_mul_inequality(k + 1, pages, parts);
    lemma_mul_is_distributive_add_other_way(parts, k, 1);
    lemma_mul_basics(parts);
    lemma_mul_nonnegative(k, parts);
    lemma_flat_three(seq![z.texts, z.pages, z.parts], seq![t, k, p]);
    lemma_mul_is_distributive_add_other_way(parts, t * pages, k);
    lemma_mul_is_associative(t, pages, parts);
    lemma_two(z.texts, (z.pages * z.parts) as u64, t, k * parts + p);
}

/// **The page at place `k` of part `p`** is number `k * parts + p` of the text's list.
proof fn lemma_own_page(
    z: IndexSizes,
    (lists, part): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (t, k, p): (int, int, int),
)
    requires
        z.fit() && 0 <= t < z.texts && 0 <= k < z.pages && 0 <= p < z.parts,
        lists(w).ty.shape == seq![z.texts, (z.pages * z.parts) as u64],
        part(w).ty.shape.len() == 0,
        (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
    ensures
        told_at(own_pages(z, lists, part)(w), c, (t, k)) == told_at(
            lists(w),
            c,
            (t, k * z.parts + p),
        ),
{
    let (perm, i) = (seq![2usize, 0, 1], seq![p, t, k]);
    lemma_in_turns(z, (t, k, p));
    assert(seq![t, k].take(0) =~= Seq::<int>::empty());
    assert(seq![p] + seq![t, k].skip(0) =~= i);
    assert(perm.index_of(0usize) == 1 && perm.index_of(1usize) == 2 && perm.index_of(2usize) == 0)
        by {
        assert(perm[0] == 2usize && perm[1] == 0usize && perm[2] == 1usize);
        assert(perm.contains(0usize) && perm.contains(1usize) && perm.contains(2usize));
    }
    assert(Seq::new(3, |d: int| i[perm.index_of(d as usize)]) =~= seq![t, k, p]);
}

// ---------------------------------------------------------------- What stands at a place
/// The numbers of the entries, `[texts, places, width]`: the codes `codes` and the scales `scales`
/// of the pages that were taken, as numbers, multiplied and laid place by place.
pub(crate) open spec fn entries_made(
    z: IndexSizes,
    (codes, scales): (HloMeaning, HloMeaning),
) -> HloMeaning {
    let to = z.paged(Element::Bf16);
    means::reshape(
        means::binary(
            BinaryOperation::Multiply,
            codes,
            means::broadcast(seq![0usize, 1, 2], scales, to),
            to,
        ),
        z.placed(Element::Bf16),
    )
}

/// The codes of some pages, as numbers.
pub(crate) open spec fn codes_made(z: IndexSizes, from: Element, taken: HloMeaning) -> HloMeaning {
    let to = z.paged(Element::Bf16);
    if from is F8E4M3Fn {
        means::convert(taken, to)
    } else {
        means::convert(means::bits_as(taken, z.paged(Element::F8E4M3Fn)), to)
    }
}

/// The cell of the store that stands at place `j` of text `t`, for part `p`: the page that the
/// text's list names, and the line.
pub(crate) open spec fn listed_page(z: IndexSizes, j: int, p: int) -> int {
    j / z.each as int * z.parts + p
}

/// **`out` has at each place of a part the entry that the text's list names there**, as code times
/// scale: in each exact run, for each chip that is told its part, wherever the list has a page of
/// the store.
#[verifier::opaque]
pub open(crate) spec fn entries_stand(
    z: IndexSizes,
    x: IndexArrays,
    part: HloMeaning,
    out: HloMeaning,
) -> bool {
    forall|at: (RunStart, int), of: (int, int), i: (int, int, int)| #[trigger]
        entry_stands(z, x, part, out, at, of, i)
}

/// The same of one number of one entry.
pub(crate) open spec fn entry_stands(
    z: IndexSizes,
    x: IndexArrays,
    part: HloMeaning,
    out: HloMeaning,
    (w, c): (RunStart, int),
    (p, page): (int, int),
    (t, j, e): (int, int, int),
) -> bool {
    let line = j % z.each as int;
    w.exact && (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p) && 0 <= p < z.parts && 0 <= t
        < z.texts && 0 <= j < z.places() && 0 <= e < z.width && told_at(
        (x.lists)(w),
        c,
        (t, listed_page(z, j, p)),
    ) == HloNum::Int(page) && 0 <= page < z.stored ==> number_at(out(w), c, (t, j), e) == two(
        BinaryOperation::Multiply,
        Element::Bf16,
        code_read(w, x.kept.0, number_at((x.codes)(w), c, (page, line), e)),
        scale_read(w, x.kept.1, told_at((x.scales)(w), c, (page, line))),
    )
}

/// Place `j` is line `j mod each` of page `j / each`.
proof fn lemma_placed(z: IndexSizes, (t, j, e): (int, int, int))
    requires
        z.fit() && 0 <= t < z.texts && 0 <= j < z.places() && 0 <= e < z.width,
    ensures
        ({
            let (k, line) = (j / z.each as int, j % z.each as int);
            &&& 0 <= k < z.pages && 0 <= line < z.each
            &&& unflat(
                z.paged(Element::Bf16).shape,
                flat(z.placed(Element::Bf16).shape, seq![t, j, e]),
            ) == seq![t, k, line, e]
        }),
{
    let (each, pages, width) = (z.each as int, z.pages as int, z.width as int);
    let (k, line) = (j / each, j % each);
    lemma_on_its_page(j, pages, each);
    lemma_fundamental_div_mod(j, each);
    lemma_mul_is_commutative(each, k);
    let (i, shape) = (seq![t, k, line, e], z.paged(Element::Bf16).shape);
    lemma_flat_four(shape, i);
    lemma_flat_three(z.placed(Element::Bf16).shape, seq![t, j, e]);
    // ((t x pages + k) x each + line) is t x places + j.
    lemma_mul_is_distributive_add_other_way(each, t * pages, k);
    lemma_mul_is_associative(t, pages, each);
    assert(inside(shape, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < 4 implies 0 <= #[trigger] i[d] < shape[d] by {
            assert(d == 0 || d == 1 || d == 2 || d == 3);
        }
    }
    lemma_place_of(shape, i);
}

/// **What the text makes of the index at one place.**
pub(crate) proof fn lemma_entry_at(
    z: IndexSizes,
    x: IndexArrays,
    (part, scales): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (p, page): (int, int),
    (t, j, e): (int, int, int),
)
    requires
        z.fit() && (x.lists)(w).ty.shape == seq![z.texts, (z.pages * z.parts) as u64],
        (x.codes)(w).ty == (Ty { element: x.kept.0, shape: seq![z.stored, z.each, z.width] }),
        (x.scales)(w).ty.shape == seq![z.stored, z.each] && part(w).ty.shape.len() == 0,
        ({
            let own = own_pages(z, x.lists, part);
            scales_read(x.kept.1, scales, means::take_rows(x.scales, own, z.lines(x.kept.1)))
        }),
    ensures
        ({
            let taken = means::take_rows(x.codes, own_pages(z, x.lists, part), z.paged(x.kept.0));
            let out = entries_made(z, (codes_made(z, x.kept.0, taken), scales));
            entry_stands(z, x, part, out, (w, c), (p, page), (t, j, e))
        }),
{
    let own = own_pages(z, x.lists, part);
    let taken = means::take_rows(x.codes, own, z.paged(x.kept.0));
    let (k, line) = (j / z.each as int, j % z.each as int);
    if w.exact && (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p) && 0 <= p < z.parts && 0
        <= t < z.texts && 0 <= j < z.places() && 0 <= e < z.width && told_at(
        (x.lists)(w),
        c,
        (t, listed_page(z, j, p)),
    ) == HloNum::Int(page) && 0 <= page < z.stored {
        lemma_placed(z, (t, j, e));
        lemma_own_page(z, (x.lists, part), (w, c), (t, k, p));
        assert((own(w).at)(c, seq![t, k]) == HloNum::Int(page));
        let (i, two) = (seq![t, k, line, e], seq![t, k]);
        assert(i.take(2) =~= two && seq![page] + i.skip(2) =~= seq![page, line, e]);
        assert((taken(w).at)(c, i) == number_at((x.codes)(w), c, (page, line), e));
        let (thrice, dims) = (seq![t, k, line], seq![0usize, 1, 2]);
        assert(Seq::new(3, |d: int| i[dims[d] as int]) =~= thrice);
        assert(thrice.take(2) =~= two && seq![page] + thrice.skip(2) =~= seq![page, line]);
        reveal(scales_read);
        assert((scales(w).at)(c, thrice) == scale_read(
            w,
            x.kept.1,
            told_at((x.scales)(w), c, (page, line)),
        ));
    }
}

} // verus!
