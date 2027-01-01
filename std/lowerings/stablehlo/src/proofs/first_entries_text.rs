//! **The text of [`crate::emit::reads::entries_in_reach`] finds the pages of a request's entries,
//! and says who sees what** (`lemma_finds_entries`): what its operations make, as one value each,
//! and that it is what [`super::first_entries`] asks of a text.
#[cfg(verus_keep_ghost)]
use super::{first_entries::*, last_rows::*, last_rows_text::*};
#[cfg(verus_keep_ghost)]
use crate::emit::reads::held_by;
use crate::emit::reads::EntriesText;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The values on the way
impl EntriesText {
    /// The same as the statement has them.
    pub(crate) open spec fn sizes(self) -> EntryPages {
        EntryPages {
            groups: self.groups as int,
            rows: self.rows as int,
            from: self.from as int,
            pages: self.pages as int,
            lists: ListSizes {
                requests: self.requests as int,
                listed: self.listed as int,
                page: self.each as int,
            },
        }
    }

    /// The lists have the pages, and an i32 counts every entry on them and all of the lists.
    pub(crate) open spec fn fits(self) -> bool {
        &&& 0 < self.each && 0 < self.pages && self.from + self.pages <= self.listed
        &&& self.listed <= i32::MAX && (self.from + self.pages) * self.each <= i32::MAX
        &&& self.places == self.pages * self.each && self.before == self.from * self.each
        &&& self.requests * self.listed <= i32::MAX
    }

    /// `[groups, pages]` of an i32.
    pub(crate) open spec fn laid(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.groups, self.pages] }
    }

    /// `[groups, rows, places]`, of any element.
    pub(crate) open spec fn all(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.groups, self.rows, self.places] }
    }
}

/// Which page of the list each is.
pub(crate) open spec fn entry_pages(z: EntriesText) -> HloMeaning {
    with_number(BinaryOperation::Add, means::iota(1, z.laid()), z.from as i64, z.laid())
}

/// The pages.
pub(crate) open spec fn entry_pages_found(
    z: EntriesText,
    (q, lists): (EntriesAsked, HloMeaning),
) -> HloMeaning {
    let number = held_by(entry_pages(z), (0, (z.listed - 1) as i64), z.laid());
    list_entry((z.requests, z.listed), (q.request, number, lists), z.laid())
}

/// Which places a row sees.
pub(crate) open spec fn entries_seen(z: EntriesText, q: EntriesAsked) -> HloMeaning {
    let (t, b) = (z.all(Element::I32), z.all(Element::Bool));
    means::select(
        means::broadcast(seq![0usize, 1usize], q.counts, b),
        means::compare(
            Order::Lt,
            with_number(BinaryOperation::Add, means::iota(2, t), z.before as i64, t),
            means::broadcast(seq![0usize, 1usize], q.closed, t),
            b,
        ),
        means::constant(Number::Int(0), b),
        b,
    )
}

// ---------------------------------------------------------------- One cell
/// The page that place `n` of a group's pages has.
proof fn lemma_entry_page(
    z: EntriesText,
    (q, lists): (EntriesAsked, HloMeaning),
    (w, c): (RunStart, int),
    (g, n, r): (int, int, int),
)
    requires
        z.fits() && lists(w).ty.shape == seq![z.requests, z.listed],
        is_group_of(q, (w, c), g, r) && 0 <= r < z.requests && 0 <= n < z.pages,
    ensures
        told_at(entry_pages_found(z, (q, lists))(w), c, (g, n)) == (lists(w).at)(
            c,
            seq![r, z.from + n],
        ),
{
    let (t, i) = (z.laid(), seq![g, n]);
    assert((means::iota(1, t)(w).at)(c, i) == HloNum::Int(n)) by {
        reveal(converted);
    }
    lemma_cell_with(BinaryOperation::Add, (means::iota(1, t), z.from as i64, t), (w, c, i));
    lemma_i32(n, z.from as int);
    let ends = (0i64, (z.listed - 1) as i64);
    let number = held_by(entry_pages(z), ends, t);
    lemma_held(entry_pages(z), ends, t, (w, c, i));
    assert((number(w).at)(c, i) == HloNum::Int(z.from + n));
    lemma_list_entry(
        (z.requests, z.listed),
        (q.request, number, lists),
        t,
        (w, c),
        (g, n),
        (r, z.from + n),
    );
}

/// Whether row `i` of a group sees place `k`.
proof fn lemma_entry_seen(
    z: EntriesText,
    q: EntriesAsked,
    (w, c): (RunStart, int),
    (g, i, k): (int, int, int),
)
    requires
        z.fits() && 0 <= k < z.places,
    ensures
        ({
            let (yes, of) = (told_at((q.counts)(w), c, (g, i)), told_at((q.closed)(w), c, (g, i)));
            let told = number_at(entries_seen(z, q)(w), c, (g, i), k);
            &&& yes == truth(false) ==> told == truth(false)
            &&& yes == truth(true) && of is Int ==> told == truth(z.before + k < of->Int_0)
        }),
{
    let (t, b, x) = (z.all(Element::I32), z.all(Element::Bool), seq![g, i, k]);
    let of = told_at((q.closed)(w), c, (g, i));
    assert(Seq::new(2, |d: int| x[seq![0usize, 1usize][d] as int]) =~= seq![g, i]);
    let on = means::broadcast(seq![0usize, 1usize], q.counts, b);
    assert((on(w).at)(c, x) == told_at((q.counts)(w), c, (g, i)));
    assert((means::constant(Number::Int(0), b)(w).at)(c, x) == truth(false)) by {
        reveal(number);
    }
    lemma_mul_is_distributive_add_other_way(z.each as int, z.from as int, z.pages as int);
    lemma_mul_nonnegative(z.from as int, z.each as int);
    let place = means::iota(2, t);
    assert((place(w).at)(c, x) == HloNum::Int(k)) by {
        reveal(converted);
    }
    lemma_cell_with(BinaryOperation::Add, (place, z.before as i64, t), (w, c, x));
    lemma_i32(k, z.before as int);
    let entry = with_number(BinaryOperation::Add, place, z.before as i64, t);
    let closed = means::broadcast(seq![0usize, 1usize], q.closed, t);
    assert((entry(w).at)(c, x) == HloNum::Int(z.before + k) && (closed(w).at)(c, x) == of);
    let near = means::compare(Order::Lt, entry, closed, b);
    if of is Int {
        assert((near(w).at)(c, x) == truth(z.before + k < of->Int_0)) by {
            reveal(compared);
        }
    }
    reveal(select);
}

/// **The text finds the pages, and says who sees what.**
pub(crate) proof fn lemma_finds_entries(z: EntriesText, (q, lists): (EntriesAsked, HloMeaning))
    requires
        z.fits() && forall|w: RunStart|
            (#[trigger] lists(w)).ty.shape == seq![z.requests, z.listed],
    ensures
        finds_entries(
            z.sizes(),
            (q, lists),
            (entry_pages_found(z, (q, lists)), entries_seen(z, q)),
        ),
{
    reveal(finds_entries_of);
    let (read, sees, s) = (entry_pages_found(z, (q, lists)), entries_seen(z, q), z.sizes());
    reveal(finds_entries);
    assert forall|w: RunStart, c: int, g: int, r: int| #[trigger]
        is_group_of(q, (w, c), g, r) && 0 <= g < s.groups && 0 <= r
            < s.lists.requests implies finds_entries_of(
        s,
        (q, lists),
        (read, sees),
        (w, c),
        (g, r),
    ) by {
        assert forall|n: int| 0 <= n < s.pages implies #[trigger] told_at(read(w), c, (g, n)) == (
        lists(w).at)(c, seq![r, s.from + n]) by {
            lemma_entry_page(z, (q, lists), (w, c), (g, n, r));
        }
        assert forall|i: int, k: int| 0 <= i < s.rows && 0 <= k < s.places() implies {
            let (yes, of) = (told_at((q.counts)(w), c, (g, i)), told_at((q.closed)(w), c, (g, i)));
            let told = #[trigger] number_at(sees(w), c, (g, i), k);
            &&& yes == truth(false) ==> told == truth(false)
            &&& yes == truth(true) && of is Int ==> told == truth(s.before() + k < of->Int_0)
        } by {
            lemma_entry_seen(z, q, (w, c), (g, i, k));
        }
    }
}

} // verus!
