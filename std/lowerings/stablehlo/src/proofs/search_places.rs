//! **Which entry of a text stands at each place of a chip's part, and who may read it**
//! (`lemma_number_at`, `lemma_seen_at`): what the text of [`crate::emit::search`] makes of the
//! places' numbers is the operator's `entry_at`, and a row may read the entries below its count of
//! closed ones.
//!
//! All numbers are whole and of 32 bits. None runs over, since an i32 counts the entries of a text
//! over all parts and a part has whole pages (`PlacesText::fits`).
#[cfg(verus_keep_ghost)]
use super::{last_rows::lemma_on_its_page, last_rows_text::*};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::entry_at;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// The sizes that the text has.
pub ghost struct PlacesText {
    /// Rows.
    pub rows: u64,
    /// Places of a part.
    pub places: u64,
    /// Parts of a text.
    pub parts: u64,
    /// Entries of a page.
    pub each: u64,
}

impl PlacesText {
    /// A part is whole pages, and an i32 counts the entries of a text.
    pub(crate) open spec fn fits(self) -> bool {
        &&& 0 < self.each <= i32::MAX && 0 < self.parts <= i32::MAX
        &&& self.places as int % self.each as int == 0 && self.places * self.parts <= i32::MAX
    }

    /// `[places]` of an i32.
    pub(crate) open spec fn line(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.places] }
    }

    /// `[rows, places]`, of any element.
    pub(crate) open spec fn laid(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.rows, self.places] }
    }
}

/// Which page of its part each place is on.
pub(crate) open spec fn page_of_place(z: PlacesText) -> HloMeaning {
    with_number(BinaryOperation::Divide, means::iota(0, z.line()), z.each as i64, z.line())
}

/// Which place of the page it is.
pub(crate) open spec fn place_within(z: PlacesText) -> HloMeaning {
    means::binary(
        BinaryOperation::Subtract,
        means::iota(0, z.line()),
        with_number(BinaryOperation::Multiply, page_of_place(z), z.each as i64, z.line()),
        z.line(),
    )
}

/// Which page of the text that page is.
pub(crate) open spec fn page_of_text(z: PlacesText, part: HloMeaning) -> HloMeaning {
    means::binary(
        BinaryOperation::Add,
        with_number(BinaryOperation::Multiply, page_of_place(z), z.parts as i64, z.line()),
        means::broadcast(Seq::<usize>::empty(), part, z.line()),
        z.line(),
    )
}

/// Which entry of the text stands at each place.
pub(crate) open spec fn entry_numbers(z: PlacesText, part: HloMeaning) -> HloMeaning {
    means::binary(
        BinaryOperation::Add,
        with_number(BinaryOperation::Multiply, page_of_text(z, part), z.each as i64, z.line()),
        place_within(z),
        z.line(),
    )
}

/// Whether each row may read it.
// verus-lint: allow(no-new-open-spec): who may read which entry, which a public promise names
pub open(crate) spec fn seen_entries(
    z: PlacesText,
    (closed, part): (HloMeaning, HloMeaning),
) -> HloMeaning {
    let t = z.laid(Element::I32);
    means::compare(
        Order::Lt,
        means::broadcast(seq![1usize], entry_numbers(z, part), t),
        means::broadcast(seq![0usize], closed, t),
        z.laid(Element::Bool),
    )
}

/// An entry of a part is one of the text, as many as all parts have places for.
proof fn lemma_entry_inside(z: PlacesText, p: int, j: int)
    requires
        z.fits() && 0 <= p < z.parts && 0 <= j < z.places,
    ensures
        ({
            let (a, each, parts) = (j / z.each as int, z.each as int, z.parts as int);
            &&& 0 <= a && a * each + j % each == j && 0 <= j % each < each && 0 <= a * each
            &&& 0 <= a * parts && 0 <= a * parts + p && (a * parts + p + 1) * each <= z.places
                * z.parts
            &&& a * parts + p < z.places * z.parts && 0 <= (a * parts + p) * each
        }),
{
    let (each, parts, m) = (z.each as int, z.parts as int, z.places as int / z.each as int);
    let a = j / each;
    lemma_fundamental_div_mod(z.places as int, each);
    lemma_mul_is_commutative(each, m);
    assert(z.places == m * each);
    lemma_on_its_page(j, m, each);
    lemma_fundamental_div_mod(j, each);
    lemma_mul_is_commutative(each, a);
    lemma_mul_nonnegative(a, parts);
    // Its page is below all pages of all parts.
    lemma_mul_inequality(a + 1, m, parts);
    lemma_mul_is_distributive_add_other_way(parts, a, 1);
    lemma_mul_basics(parts);
    let page = a * parts + p;
    assert(page + 1 <= m * parts);
    lemma_mul_inequality(page + 1, m * parts, each);
    lemma_mul_is_associative(m, parts, each);
    lemma_mul_is_commutative(parts, each);
    lemma_mul_is_associative(m, each, parts);
    lemma_mul_nonnegative(page, each);
    lemma_mul_inequality(1, each, page + 1);
    lemma_mul_is_commutative(each, page + 1);
    lemma_mul_basics(page + 1);
}

/// **The number at a place is the operator's `entry_at`.**
pub(crate) proof fn lemma_number_at(
    z: PlacesText,
    part: HloMeaning,
    (w, c): (RunStart, int),
    (p, j): (int, int),
)
    requires
        z.fits() && 0 <= p < z.parts && 0 <= j < z.places,
        (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
    ensures
        (entry_numbers(z, part)(w).at)(c, seq![j]) == HloNum::Int(
            entry_at(z.each as nat, z.parts as nat, p, j),
        ),
        0 <= entry_at(z.each as nat, z.parts as nat, p, j) < z.places * z.parts,
{
    let (t, i, each, parts) = (z.line(), seq![j], z.each as int, z.parts as int);
    let (a, at) = (j / each, (w, c, seq![j]));
    lemma_entry_inside(z, p, j);
    lemma_mul_inequality(1, parts, z.places as int);
    lemma_mul_is_commutative(parts, z.places as int);
    lemma_mul_basics(z.places as int);
    lemma_place_within(z, (w, c), j);
    let page = page_of_place(z);
    lemma_cell_with(BinaryOperation::Multiply, (page, z.parts as i64, t), at);
    lemma_i32(a, parts);
    let before = with_number(BinaryOperation::Multiply, page, z.parts as i64, t);
    let own = means::broadcast(Seq::<usize>::empty(), part, t);
    assert((own(w).at)(c, i) == HloNum::Int(p)) by {
        assert(Seq::new(0, |d: int| i[Seq::<usize>::empty()[d] as int]) =~= Seq::<int>::empty());
    }
    lemma_cell_of_two(BinaryOperation::Add, (before, own, t), at);
    lemma_i32(a * parts, p);
    let of_text = page_of_text(z, part);
    assert((of_text(w).at)(c, i) == HloNum::Int(a * parts + p));
    lemma_cell_with(BinaryOperation::Multiply, (of_text, z.each as i64, t), at);
    lemma_mul_is_distributive_add_other_way(each, a * parts + p, 1);
    lemma_mul_basics(each);
    lemma_i32(a * parts + p, each);
    let begins = with_number(BinaryOperation::Multiply, of_text, z.each as i64, t);
    lemma_cell_of_two(BinaryOperation::Add, (begins, place_within(z), t), at);
    lemma_i32((a * parts + p) * each, j % each);
}

/// The page of its part that a place is on, and where on it.
proof fn lemma_place_within(z: PlacesText, (w, c): (RunStart, int), j: int)
    requires
        z.fits() && 0 <= j < z.places <= i32::MAX,
    ensures
        (page_of_place(z)(w).at)(c, seq![j]) == HloNum::Int(j / z.each as int),
        (place_within(z)(w).at)(c, seq![j]) == HloNum::Int(j % z.each as int),
{
    let (t, i, each) = (z.line(), seq![j], z.each as int);
    let (a, at) = (j / each, (w, c, seq![j]));
    lemma_entry_inside(z, 0, j);
    let place = means::iota(0, t);
    assert((place(w).at)(c, i) == HloNum::Int(j)) by {
        reveal(converted);
    }
    lemma_cell_with(BinaryOperation::Divide, (place, z.each as i64, t), at);
    lemma_i32(j, each);
    let page = page_of_place(z);
    lemma_cell_with(BinaryOperation::Multiply, (page, z.each as i64, t), at);
    lemma_i32(a, each);
    let begins = with_number(BinaryOperation::Multiply, page, z.each as i64, t);
    lemma_cell_of_two(BinaryOperation::Subtract, (place, begins, t), at);
    lemma_i32(j, a * each);
}

/// **A row may read the entry just where its number is below the row's count.**
pub(crate) proof fn lemma_seen_at(
    z: PlacesText,
    (closed, part): (HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (t, j): (int, int),
    (p, n): (int, int),
)
    requires
        z.fits() && 0 <= p < z.parts && 0 <= j < z.places,
        (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
        index_at(closed(w), c, t) == HloNum::Int(n),
    ensures
        (seen_entries(z, (closed, part))(w).at)(c, seq![t, j]) == truth(
            entry_at(z.each as nat, z.parts as nat, p, j) < n,
        ),
{
    let (of, i) = (z.laid(Element::I32), seq![t, j]);
    lemma_number_at(z, part, (w, c), (p, j));
    let numbers = means::broadcast(seq![1usize], entry_numbers(z, part), of);
    let ends = means::broadcast(seq![0usize], closed, of);
    assert((numbers(w).at)(c, i) == (entry_numbers(z, part)(w).at)(c, seq![j])) by {
        assert(Seq::new(1, |d: int| i[seq![1usize][d] as int]) =~= seq![j]);
    }
    assert((ends(w).at)(c, i) == index_at(closed(w), c, t)) by {
        assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![t]);
    }
    reveal(compared);
}

} // verus!
