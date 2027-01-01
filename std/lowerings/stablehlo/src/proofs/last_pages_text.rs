//! **The text of [`crate::emit::reads`] finds the pages that a group of rows reads, says who sees
//! what, and takes them** (`lemma_finds_pages`, `lemma_takes_pages`): what its operations make, as
//! one value each, and that it is what [`super::last_pages`] asks of a text.
//!
//! Of the pages behind the end of a list nothing is said: the text takes the list's last one there.
//! No position on the way is past what an i32 counts, by the sizes alone (`PagesText::fits`).
#[cfg(verus_keep_ghost)]
use super::{
    array_places::lemma_place_of, drawn::lemma_truths, indices::lemma_two, last_pages::*,
    last_rows::*, last_rows_text::*,
};
#[cfg(verus_keep_ghost)]
use crate::emit::reads::held_by;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Order};
use crate::emit::reads::PagesText;
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound,
    },
    mul::{
        lemma_mul_basics, lemma_mul_equality_converse, lemma_mul_inequality,
        lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The values on the way
impl PagesText {
    /// The same as the statement has them.
    pub(crate) open spec fn sizes(self) -> PageSizes {
        PageSizes {
            groups: self.groups as int,
            rows: self.rows as int,
            window: self.window as int,
            pages: self.pages as int,
            lists: ListSizes {
                requests: self.requests as int,
                listed: self.listed as int,
                page: self.page as int,
            },
        }
    }

    /// Each is some, and an i32 counts every position of every page looked at, and all entries of
    /// the lists.
    pub(crate) open spec fn fits(self) -> bool {
        &&& 0 < self.window <= i32::MAX && 0 < self.page <= i32::MAX && 0 < self.listed <= i32::MAX
        &&& self.places == self.pages * self.page
        &&& (self.listed + self.pages) * self.page <= i32::MAX
        &&& self.requests * self.listed <= i32::MAX
    }

    /// `[groups]` of an i32.
    pub(crate) open spec fn one(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.groups] }
    }

    /// `[groups, pages]`.
    pub(crate) open spec fn laid(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.groups, self.pages] }
    }

    /// `[groups, pages, page]`.
    pub(crate) open spec fn cut(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.groups, self.pages, self.page] }
    }

    /// `[groups, places]`.
    pub(crate) open spec fn line(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.groups, self.places] }
    }

    /// `[groups, rows, places]`, of any element.
    pub(crate) open spec fn all(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.groups, self.rows, self.places] }
    }
}

/// The first page that each group reads.
pub(crate) open spec fn first_page(z: PagesText, first: HloMeaning) -> HloMeaning {
    let t = z.one();
    let back = with_number(BinaryOperation::Subtract, first, (z.window - 1) as i64, t);
    with_number(
        BinaryOperation::Divide,
        with_number(BinaryOperation::Maximum, back, 0, t),
        z.page as i64,
        t,
    )
}

/// Which page of the list each is.
pub(crate) open spec fn page_numbers(z: PagesText, first: HloMeaning) -> HloMeaning {
    let t = z.laid();
    means::binary(
        BinaryOperation::Add,
        means::broadcast(seq![0usize], first_page(z, first), t),
        means::iota(1, t),
        t,
    )
}

/// The pages.
pub(crate) open spec fn pages_found(
    z: PagesText,
    (q, lists): (GroupedRows, HloMeaning),
) -> HloMeaning {
    let t = z.laid();
    let number = held_by(page_numbers(z, q.first), (0, (z.listed - 1) as i64), t);
    list_entry((z.requests, z.listed), (q.request, number, lists), t)
}

/// The position that each place stands for, in pages of these numbers.
pub(crate) open spec fn positions_on(z: PagesText, number: HloMeaning) -> HloMeaning {
    let begins = with_number(BinaryOperation::Multiply, number, z.page as i64, z.laid());
    means::reshape(
        means::binary(
            BinaryOperation::Add,
            means::broadcast(seq![0usize, 1usize], begins, z.cut()),
            means::iota(2, z.cut()),
            z.cut(),
        ),
        z.line(),
    )
}

/// The same in the pages that are read.
pub(crate) open spec fn positions_read(z: PagesText, first: HloMeaning) -> HloMeaning {
    positions_on(z, page_numbers(z, first))
}

/// How far each place's `position` is before each row's `own`.
pub(crate) open spec fn far_back(
    z: PagesText,
    own: HloMeaning,
    position: HloMeaning,
) -> HloMeaning {
    let t = z.all(Element::I32);
    means::binary(
        BinaryOperation::Subtract,
        means::broadcast(seq![0usize, 1usize], own, t),
        means::broadcast(seq![0usize, 2usize], position, t),
        t,
    )
}

/// Whether that is no less than nothing and less than a window.
pub(crate) open spec fn is_near(z: PagesText, back: HloMeaning) -> HloMeaning {
    let (t, b) = (z.all(Element::I32), z.all(Element::Bool));
    means::binary(
        BinaryOperation::And,
        means::compare(Order::Ge, back, means::constant(Number::Int(0), t), b),
        means::compare(Order::Lt, back, means::constant(Number::Int(z.window as i64), t), b),
        b,
    )
}

/// Which places a row sees, of these positions.
pub(crate) open spec fn sees_of(
    z: PagesText,
    (own, counts): (HloMeaning, HloMeaning),
    position: HloMeaning,
) -> HloMeaning {
    let b = z.all(Element::Bool);
    means::select(
        means::broadcast(seq![0usize, 1usize], counts, b),
        is_near(z, far_back(z, own, position)),
        means::constant(Number::Int(0), b),
        b,
    )
}

/// Who sees what.
pub(crate) open spec fn sees_found(z: PagesText, q: GroupedRows) -> HloMeaning {
    sees_of(z, (q.own, q.counts), positions_read(z, q.first))
}

// ---------------------------------------------------------------- One cell
/// The larger of two integers.
proof fn lemma_larger(a: int, b: int)
    ensures
        two(BinaryOperation::Maximum, Element::I32, HloNum::Int(a), HloNum::Int(b)) == HloNum::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
{
    reveal(two);
    reveal(two_integers);
}

/// The first page of a group whose first row stands at `o`, and the pages behind it.
proof fn lemma_page_cells(
    z: PagesText,
    first: HloMeaning,
    (w, c): (RunStart, int),
    (g, n, o): (int, int, int),
)
    requires
        z.fits() && 0 <= n < z.pages && 0 <= o < z.listed * z.page,
        index_at(first(w), c, g) == HloNum::Int(o),
    ensures
        ({
            let from = oldest(o, z.window as int) / z.page as int;
            &&& 0 <= from < z.listed && 0 <= (from + n) * z.page && (from + n + 1) * z.page
                <= i32::MAX
            &&& (page_numbers(z, first)(w).at)(c, seq![g, n]) == HloNum::Int(from + n)
        }),
{
    let (t, l, i, page) = (z.one(), z.laid(), seq![g, n], z.page as int);
    let (old, back) = (oldest(o, z.window as int), (z.window - 1) as i64);
    let from = old / page;
    lemma_most_positions(z, o);
    lemma_on_its_page(old, z.listed as int, page);
    lemma_mul_inequality(from + n + 1, z.listed + z.pages, page);
    lemma_mul_nonnegative(from + n, page);
    lemma_mul_inequality(1, page, from + n + 1);
    lemma_mul_is_commutative(from + n + 1, page);
    lemma_mul_basics(from + n + 1);
    let at = (w, c, seq![g]);
    lemma_cell_with(BinaryOperation::Subtract, (first, back, t), at);
    lemma_i32(o, back as int);
    let less = with_number(BinaryOperation::Subtract, first, back, t);
    lemma_cell_with(BinaryOperation::Maximum, (less, 0i64, t), at);
    lemma_larger(o - back, 0);
    let begins = with_number(BinaryOperation::Maximum, less, 0i64, t);
    assert((begins(w).at)(c, seq![g]) == HloNum::Int(old));
    lemma_cell_with(BinaryOperation::Divide, (begins, z.page as i64, t), at);
    lemma_i32(old, page);
    assert((first_page(z, first)(w).at)(c, seq![g]) == HloNum::Int(from));
    let wide = means::broadcast(seq![0usize], first_page(z, first), l);
    assert((wide(w).at)(c, i) == HloNum::Int(from)) by {
        assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![g]);
    }
    assert((means::iota(1, l)(w).at)(c, i) == HloNum::Int(n)) by {
        reveal(converted);
    }
    lemma_cell_of_two(BinaryOperation::Add, (wide, means::iota(1, l), l), (w, c, i));
    lemma_i32(from, n);
}

/// A position that the lists have room for is one that an i32 counts.
proof fn lemma_most_positions(z: PagesText, o: int)
    requires
        z.fits() && 0 <= o < z.listed * z.page,
    ensures
        o <= i32::MAX && z.listed * z.page <= i32::MAX,
{
    lemma_mul_inequality(z.listed as int, z.listed + z.pages, z.page as int);
}

/// A place of a line of pages, by page and place on it.
proof fn lemma_cut_line((groups, pages, page, places): (u64, u64, u64, u64), g: int, k: int)
    requires
        places == pages * page && 0 <= g < groups && 0 <= k < places && 0 < page,
    ensures
        0 <= k / page as int && k / (page as int) < pages && 0 <= k % page as int && k % (
        page as int) < page && k == (k / page as int) * page + k % page as int,
        unflat(seq![groups, pages, page], flat(seq![groups, places], seq![g, k])) == seq![
            g,
            k / page as int,
            k % page as int,
        ],
{
    let (n, s, p) = (k / page as int, k % page as int, page as int);
    lemma_on_its_page(k, pages as int, p);
    lemma_fundamental_div_mod(k, p);
    lemma_mul_is_commutative(p, n);
    lemma_two(groups, places, g, k);
    lemma_two(groups, pages, g, n);
    let m = g * places + k;
    lemma_mul_is_associative(g, pages as int, p);
    lemma_mul_is_distributive_add_other_way(p, g * pages, n);
    assert(m == (g * pages + n) * p + s);
    lemma_fundamental_div_mod_converse(m, p, g * pages + n, s);
    let shape = seq![groups, pages, page];
    assert(shape.drop_last() =~= seq![groups, pages]);
    assert(unflat(shape, m) == unflat(shape.drop_last(), m / p).push(m % p));
    assert(seq![g, n].push(s) =~= seq![g, n, s]);
}

/// The position that place `k` of a group stands for.
proof fn lemma_position_read(
    z: PagesText,
    first: HloMeaning,
    (w, c): (RunStart, int),
    (g, k, o): (int, int, int),
)
    requires
        z.fits() && 0 <= g < z.groups && 0 <= k < z.places && 0 <= o < z.listed * z.page,
        index_at(first(w), c, g) == HloNum::Int(o),
    ensures
        ({
            let j = (oldest(o, z.window as int) / z.page as int) * z.page + k;
            0 <= j <= i32::MAX && (positions_read(z, first)(w).at)(c, seq![g, k]) == HloNum::Int(j)
        }),
{
    let (l, u, page) = (z.laid(), z.cut(), z.page as int);
    let (n, s) = (k / page, k % page);
    let (from, i) = (oldest(o, z.window as int) / page, seq![g, n, s]);
    lemma_cut_line((z.groups, z.pages, z.page, z.places), g, k);
    lemma_page_cells(z, first, (w, c), (g, n, o));
    let number = page_numbers(z, first);
    lemma_cell_with(BinaryOperation::Multiply, (number, z.page as i64, l), (w, c, seq![g, n]));
    lemma_mul_is_distributive_add_other_way(page, from + n, 1);
    lemma_mul_basics(page);
    lemma_i32(from + n, page);
    let begins = with_number(BinaryOperation::Multiply, number, z.page as i64, l);
    let wide = means::broadcast(seq![0usize, 1usize], begins, u);
    assert((wide(w).at)(c, i) == HloNum::Int((from + n) * page)) by {
        assert(Seq::new(2, |d: int| i[seq![0usize, 1usize][d] as int]) =~= seq![g, n]);
    }
    assert((means::iota(2, u)(w).at)(c, i) == HloNum::Int(s)) by {
        reveal(converted);
    }
    lemma_cell_of_two(BinaryOperation::Add, (wide, means::iota(2, u), u), (w, c, i));
    lemma_i32((from + n) * page, s);
    lemma_mul_is_distributive_add_other_way(page, from, n);
    let whole = means::binary(BinaryOperation::Add, wide, means::iota(2, u), u);
    assert(whole(w).ty.shape == u.shape);
}

/// Whether row `i` of a group sees place `k`.
proof fn lemma_sees_cell(
    z: PagesText,
    q: GroupedRows,
    (w, c): (RunStart, int),
    (g, i, k): (int, int, int),
    o: int,
)
    requires
        z.fits() && 0 <= g < z.groups && 0 <= i < z.rows && 0 <= k < z.places && 0 <= o < z.listed
            * z.page,
        index_at((q.first)(w), c, g) == HloNum::Int(o),
    ensures
        ({
            let j = (oldest(o, z.window as int) / z.page as int) * z.page + k;
            let (yes, at) = (told_at((q.counts)(w), c, (g, i)), told_at((q.own)(w), c, (g, i)));
            let told = number_at(sees_found(z, q)(w), c, (g, i), k);
            &&& yes == truth(false) ==> told == truth(false)
            &&& yes == truth(true) && at is Int && 0 <= at->Int_0 < z.listed * z.page ==> told
                == truth(at->Int_0 - z.window < j <= at->Int_0)
        }),
{
    let (t, b, x) = (z.all(Element::I32), z.all(Element::Bool), seq![g, i, k]);
    let (counts, own) = (told_at((q.counts)(w), c, (g, i)), told_at((q.own)(w), c, (g, i)));
    let j = (oldest(o, z.window as int) / z.page as int) * z.page + k;
    let on = means::broadcast(seq![0usize, 1usize], q.counts, b);
    let two_of = Seq::new(2, |d: int| x[seq![0usize, 1usize][d] as int]);
    assert(two_of =~= seq![g, i]);
    assert((on(w).at)(c, x) == counts);
    assert((means::constant(Number::Int(0), b)(w).at)(c, x) == truth(false)) by {
        reveal(number);
    }
    reveal(select);
    if counts == truth(true) && own is Int && 0 <= own->Int_0 < z.listed * z.page {
        let v = own->Int_0;
        lemma_most_positions(z, v);
        lemma_position_read(z, q.first, (w, c), (g, k, o));
        let rows = means::broadcast(seq![0usize, 1usize], q.own, t);
        let places = means::broadcast(seq![0usize, 2usize], positions_read(z, q.first), t);
        assert((rows(w).at)(c, x) == own);
        assert((places(w).at)(c, x) == HloNum::Int(j)) by {
            assert(Seq::new(2, |d: int| x[seq![0usize, 2usize][d] as int]) =~= seq![g, k]);
        }
        lemma_cell_of_two(BinaryOperation::Subtract, (rows, places, t), (w, c, x));
        lemma_i32(v, j);
        let back = far_back(z, q.own, positions_read(z, q.first));
        assert((back(w).at)(c, x) == HloNum::Int(v - j));
        let (none, end) = (
            means::constant(Number::Int(0), t),
            means::constant(Number::Int(z.window as i64), t),
        );
        let (before, near) = (
            means::compare(Order::Ge, back, none, b),
            means::compare(Order::Lt, back, end, b),
        );
        assert((before(w).at)(c, x) == truth(v - j >= 0) && (near(w).at)(c, x) == truth(
            v - j < z.window,
        )) by {
            reveal(number);
            reveal(compared);
        }
        lemma_truths(v - j >= 0, v - j < z.window);
        assert((is_near(z, back)(w).at)(c, x) == truth(v - j >= 0 && v - j < z.window));
    }
}

/// **The text finds the pages, and says who sees what.**
pub(crate) proof fn lemma_finds_pages(z: PagesText, (q, lists): (GroupedRows, HloMeaning))
    requires
        z.fits() && forall|w: RunStart|
            (#[trigger] lists(w)).ty.shape == seq![z.requests, z.listed],
    ensures
        finds_pages(z.sizes(), (q, lists), (pages_found(z, (q, lists)), sees_found(z, q))),
{
    let (read, sees, s) = (pages_found(z, (q, lists)), sees_found(z, q), z.sizes());
    reveal(finds_pages);
    assert forall|w: RunStart, c: int, g: int, r: int, o: int| #[trigger]
        begins_at(q, (w, c), g, (r, o)) && 0 <= g < s.groups && 0 <= r < s.lists.requests && 0 <= o
            < s.lists.listed * s.lists.page implies finds_group(
        s,
        (q, lists),
        (read, sees),
        (w, c),
        (g, r, oldest(o, s.window) / s.lists.page),
    ) by {
        let from = oldest(o, s.window) / s.lists.page;
        assert forall|n: int|
            0 <= n < s.pages && from + n < s.lists.listed implies #[trigger] told_at(
            read(w),
            c,
            (g, n),
        ) == (lists(w).at)(c, seq![r, from + n]) by {
            lemma_page_cells(z, q.first, (w, c), (g, n, o));
            let (named, ends) = (page_numbers(z, q.first), (0i64, (z.listed - 1) as i64));
            let number = held_by(named, ends, z.laid());
            lemma_held(named, ends, z.laid(), (w, c, seq![g, n]));
            assert((number(w).at)(c, seq![g, n]) == HloNum::Int(from + n));
            lemma_list_entry(
                (z.requests, z.listed),
                (q.request, number, lists),
                z.laid(),
                (w, c),
                (g, n),
                (r, from + n),
            );
        }
        assert forall|i: int, k: int| 0 <= i < s.rows && 0 <= k < s.places() implies {
            let (yes, own) = (told_at((q.counts)(w), c, (g, i)), told_at((q.own)(w), c, (g, i)));
            let j = from * s.lists.page + k;
            let told = #[trigger] number_at(sees(w), c, (g, i), k);
            &&& yes == truth(false) ==> told == truth(false)
            &&& yes == truth(true) && own is Int && 0 <= own->Int_0 < s.lists.listed * s.lists.page
                ==> told == truth(own->Int_0 - s.window < j <= own->Int_0)
        } by {
            lemma_sees_cell(z, q, (w, c), (g, i, k), o);
        }
    }
}

// ---------------------------------------------------------------- The numbers of the pages
/// An index of a shape is one of its first dimensions and one of the rest.
proof fn lemma_lead(lead: Seq<u64>, rest: Seq<u64>, q: int, s: int)
    requires
        0 <= s < volume(rest),
    ensures
        volume(lead + rest) == volume(lead) * volume(rest),
        unflat(lead + rest, q * volume(rest) + s) == unflat(lead, q) + unflat(rest, s),
    decreases rest.len(),
{
    if rest.len() == 0 {
        assert(lead + rest =~= lead);
        assert(unflat(lead, q) + Seq::<int>::empty() =~= unflat(lead, q));
        lemma_mul_basics(q);
        lemma_mul_basics(volume(lead));
    } else {
        let (front, n) = (rest.drop_last(), rest.last() as int);
        let v = volume(front);
        assert(0 < n) by {
            lemma_mul_basics(v);
        }
        assert((lead + rest).drop_last() =~= lead + front && (lead + rest).last() == rest.last());
        lemma_fundamental_div_mod(s, n);
        lemma_mod_bound(s, n);
        lemma_div_pos_is_pos(s, n);
        assert(s / n < v) by {
            lemma_mul_is_commutative(n, s / n);
            if s / n >= v {
                lemma_mul_inequality(v, s / n, n);
            }
        }
        lemma_lead(lead, front, q, s / n);
        lemma_mul_is_associative(volume(lead), v, n);
        lemma_mul_is_associative(q, v, n);
        lemma_mul_is_distributive_add_other_way(n, q * v, s / n);
        lemma_mul_is_commutative(n, s / n);
        let k = q * volume(rest) + s;
        assert(k == (q * v + s / n) * n + s % n);
        lemma_fundamental_div_mod_converse(k, n, q * v + s / n, s % n);
        assert(unflat(lead + rest, k) == unflat(lead + front, k / n).push(k % n));
        assert(unflat(lead, q) + unflat(front, s / n).push(s % n) =~= (unflat(lead, q) + unflat(
            front,
            s / n,
        )).push(s % n));
    }
}

/// The sizes of a pool that is read by whole pages.
pub ghost struct PoolOfPages {
    /// Its type; its first dimension are the pages.
    pub t: Ty,
    /// Positions of a page.
    pub page: u64,
    /// Numbers of a position.
    pub wide: u64,
}

impl PoolOfPages {
    /// What a page has behind its number.
    pub(crate) open spec fn rest(self) -> Seq<u64> {
        self.t.shape.skip(1)
    }

    /// A page is `page` positions of `wide` numbers each, and there are some.
    pub(crate) open spec fn fits(self) -> bool {
        &&& !float_format(self.t.element) && 0 < self.t.shape.len() && 0 < self.t.shape[0]
        &&& 0 < self.page && 0 < self.wide
        &&& volume(self.t.shape) == (self.t.shape[0] * self.page) * self.wide
    }
}

/// A page has the numbers of its positions.
proof fn lemma_page_volume(k: PoolOfPages)
    requires
        k.fits(),
    ensures
        volume(k.rest()) == k.page * k.wide,
        k.t.shape == seq![k.t.shape[0]] + k.rest(),
{
    let (m, v, x) = (k.t.shape[0] as int, volume(k.rest()), k.page * k.wide);
    assert(k.t.shape =~= seq![k.t.shape[0]] + k.rest());
    lemma_volume_of_lead(seq![k.t.shape[0]], k.rest());
    assert(volume(seq![k.t.shape[0]]) == m) by {
        reveal_with_fuel(volume, 2);
        assert(seq![k.t.shape[0]].drop_last() =~= Seq::<u64>::empty());
    }
    lemma_mul_is_associative(m, k.page as int, k.wide as int);
    lemma_mul_equality_converse(m, v, x);
}

/// The elements of a shape are those of its first dimensions, each with those of the rest.
proof fn lemma_volume_of_lead(lead: Seq<u64>, rest: Seq<u64>)
    ensures
        volume(lead + rest) == volume(lead) * volume(rest),
    decreases rest.len(),
{
    if rest.len() == 0 {
        assert(lead + rest =~= lead);
        lemma_mul_basics(volume(lead));
    } else {
        assert((lead + rest).drop_last() =~= lead + rest.drop_last());
        lemma_volume_of_lead(lead, rest.drop_last());
        lemma_mul_is_associative(volume(lead), volume(rest.drop_last()), rest.last() as int);
    }
}

/// Number `e` of place `k` of what was read, by the page and the place on it.
proof fn lemma_taken_cell(
    x: PoolOfPages,
    (pool, pages_of): (HloMeaning, HloMeaning),
    (groups, pages, places): (u64, u64, u64),
    (w, c): (RunStart, int),
    (g, k, e, n): (int, int, int, int),
)
    requires
        x.fits() && pool(w).ty == x.t && pages_of(w).ty.shape == seq![groups, pages],
        places == pages * x.page && 0 <= g < groups && 0 <= k < places && 0 <= e < x.wide,
        told_at(pages_of(w), c, (g, k / x.page as int)) == HloNum::Int(n) && 0 <= n < x.t.shape[0],
    ensures
        ({
            let read = Ty { element: x.t.element, shape: seq![groups, pages] + x.rest() };
            let at = unflat(read.shape, flat(seq![groups, places, x.wide], seq![g, k, e]));
            (means::take_rows(pool, pages_of, read)(w).at)(c, at) == (pool(w).at)(
                c,
                in_line(x.t.shape, x.wide as int, n * x.page + k % x.page as int, e),
            )
        }),
{
    let (page, wide, m) = (x.page as int, x.wide as int, x.t.shape[0]);
    let (p, s, rest) = (k / page, k % page, x.rest());
    let (v, r) = (page * wide, s * wide + e);
    let read = Ty { element: x.t.element, shape: seq![groups, pages] + rest };
    lemma_page_volume(x);
    lemma_cut_line((groups, pages, x.page, places), g, k);
    lemma_line_inside(s, e, page, wide);
    // Where the number is of all that was read, and which page and place that is.
    let target = seq![groups, places, x.wide];
    let f = flat(target, seq![g, k, e]);
    assert(f == (g * pages + p) * v + r) by {
        assert(target.drop_last() =~= seq![groups, places]);
        assert(seq![g, k, e].drop_last() =~= seq![g, k]);
        lemma_two(groups, places, g, k);
        assert(f == (g * places + k) * wide + e);
        lemma_mul_is_associative(g, pages as int, page);
        lemma_mul_is_distributive_add_other_way(page, g * pages, p);
        assert(g * places + k == (g * pages + p) * page + s);
        lemma_mul_is_distributive_add_other_way(wide, (g * pages + p) * page, s);
        lemma_mul_is_associative(g * pages + p, page, wide);
    }
    lemma_lead(seq![groups, pages], rest, g * pages + p, r);
    lemma_two(groups, pages, g, p);
    let (at, inner) = (unflat(read.shape, f), unflat(rest, r));
    assert(at == seq![g, p] + inner);
    assert(at.take(2) =~= seq![g, p] && at.skip(2) =~= inner);
    // The same number of the pool.
    let place = (n * page + s) * wide + e;
    assert(place == n * v + r) by {
        lemma_mul_is_distributive_add_other_way(wide, n * page, s);
        lemma_mul_is_associative(n, page, wide);
    }
    lemma_lead(seq![m], rest, n, r);
    assert(unflat(seq![m], n) =~= seq![n]) by {
        reveal_with_fuel(unflat, 2);
        lemma_fundamental_div_mod_converse(n, m as int, 0, n);
    }
}

/// **The text takes the pages**: a gather of whole pages, and what was fetched cut into positions.
pub(crate) proof fn lemma_takes_pages(
    x: PoolOfPages,
    (pool, pages_of): (HloMeaning, HloMeaning),
    (groups, pages, places): (u64, u64, u64),
    seen: HloMeaning,
)
    requires
        x.fits() && places == pages * x.page,
        forall|w: RunStart| (#[trigger] pool(w)).ty == x.t,
        forall|w: RunStart| (#[trigger] pages_of(w)).ty.shape == seq![groups, pages],
        ({
            let read = Ty { element: x.t.element, shape: seq![groups, pages] + x.rest() };
            let to = Ty { element: x.t.element, shape: seq![groups, places, x.wide] };
            let taken = means::take_rows(pool, pages_of, read);
            seen == means::reshape(taken, to) || (read.shape == to.shape && seen == taken)
        }),
    ensures
        forall|z: PageSizes|
            z.groups == groups && z.pages == pages && z.lists.page == x.page
                ==> #[trigger] takes_pages(
                z,
                (pool, x.wide as int, x.t.shape[0] * x.page),
                pages_of,
                seen,
            ),
{
    let (page, wide, m) = (x.page as int, x.wide as int, x.t.shape[0]);
    let read = Ty { element: x.t.element, shape: seq![groups, pages] + x.rest() };
    let target = seq![groups, places, x.wide];
    reveal(takes_pages);
    assert forall|w: RunStart, c: int, g: int, k: int, e: int|
        0 <= g < groups && 0 <= k < places && 0 <= e < wide implies {
        let of = told_at(pages_of(w), c, (g, k / page));
        let line = of->Int_0 * page + k % page;
        let told = #[trigger] number_at(seen(w), c, (g, k), e);
        of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * page <= m * page ==> told == (pool(w).at)(
            c,
            in_line(pool(w).ty.shape, wide, line, e),
        )
    } by {
        let of = told_at(pages_of(w), c, (g, k / page));
        let n = of->Int_0;
        if of is Int && 0 <= n && (n + 1) * page <= m * page {
            assert(n < m) by {
                if n >= m {
                    lemma_mul_inequality(m + 1, n + 1, page);
                    lemma_mul_is_distributive_add_other_way(page, m as int, 1);
                    lemma_mul_basics(page);
                }
            }
            lemma_taken_cell(x, (pool, pages_of), (groups, pages, places), (w, c), (g, k, e, n));
            assert(pool(w).ty == x.t);
            if read.shape == target {
                assert(inside(target, seq![g, k, e])) by {
                    reveal(inside);
                }
                lemma_place_of(target, seq![g, k, e]);
            }
        }
    }
}

} // verus!
