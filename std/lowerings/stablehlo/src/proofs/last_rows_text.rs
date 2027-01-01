//! **The text of [`crate::emit::reads`] finds the lines of a request's last positions, and takes
//! them** (`lemma_finds_lines`, `lemma_takes_lines`): what its operations make, as one value each,
//! and that it is what [`super::last_rows`] asks of a text.
//!
//! Every number on the way is an integer of 32 bits. That none runs over follows from the sizes:
//! the positions that a list has room for, the entries of all lists and the positions of the pool
//! are counted by an i32 each.
#[cfg(verus_keep_ghost)]
use super::{indices::lemma_two, last_rows::*};
#[cfg(verus_keep_ghost)]
use crate::emit::reads::held_by;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_basics, lemma_div_is_ordered_by_denominator, lemma_div_pos_is_pos},
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The values on the way
/// The sizes that the text has.
pub ghost struct ReadSizes {
    /// Rows that it reads for.
    pub rows: u64,
    /// Places of each.
    pub places: u64,
    /// Positions of a page.
    pub page: u64,
    /// Requests.
    pub requests: u64,
    /// Pages of a list.
    pub listed: u64,
}

impl ReadSizes {
    /// `[rows, places]` of an i32.
    pub(crate) open spec fn laid(self) -> Ty {
        Ty { element: Element::I32, shape: seq![self.rows, self.places] }
    }

    /// The same of truth values.
    pub(crate) open spec fn told(self) -> Ty {
        Ty { element: Element::Bool, shape: seq![self.rows, self.places] }
    }

    /// Each is some, and an i32 counts it, all entries of the lists too.
    pub(crate) open spec fn fits(self) -> bool {
        &&& 0 < self.places <= i32::MAX && 0 < self.page <= i32::MAX && 0 < self.listed
        &&& self.requests * self.listed <= i32::MAX
    }
}

/// `x` and one number at every place.
pub(crate) open spec fn with_number(
    op: BinaryOperation,
    x: HloMeaning,
    n: i64,
    t: Ty,
) -> HloMeaning {
    means::binary(op, x, means::constant(Number::Int(n), t), t)
}

/// The position that each place stands for.
pub(crate) open spec fn position_found(z: ReadSizes, own: HloMeaning) -> HloMeaning {
    let t = z.laid();
    means::binary(
        BinaryOperation::Add,
        with_number(
            BinaryOperation::Subtract,
            means::broadcast(seq![0usize], own, t),
            (z.places - 1) as i64,
            t,
        ),
        means::iota(1, t),
        t,
    )
}

/// Whether it is one.
pub(crate) open spec fn there_found(z: ReadSizes, own: HloMeaning) -> HloMeaning {
    means::compare(
        Order::Ge,
        position_found(z, own),
        means::constant(Number::Int(0), z.laid()),
        z.told(),
    )
}

/// The position, or 0 where there is none.
pub(crate) open spec fn safe_position(z: ReadSizes, own: HloMeaning) -> HloMeaning {
    means::select(
        there_found(z, own),
        position_found(z, own),
        means::constant(Number::Int(0), z.laid()),
        z.laid(),
    )
}

/// Which page of the list.
pub(crate) open spec fn list_page(z: ReadSizes, own: HloMeaning) -> HloMeaning {
    with_number(BinaryOperation::Divide, safe_position(z, own), z.page as i64, z.laid())
}

/// Where on it.
pub(crate) open spec fn on_page(z: ReadSizes, own: HloMeaning) -> HloMeaning {
    means::binary(
        BinaryOperation::Subtract,
        safe_position(z, own),
        with_number(BinaryOperation::Multiply, list_page(z, own), z.page as i64, z.laid()),
        z.laid(),
    )
}

/// The line of the pool.
pub(crate) open spec fn line_found(
    z: ReadSizes,
    (request, own, lists): (HloMeaning, HloMeaning, HloMeaning),
) -> HloMeaning {
    means::binary(
        BinaryOperation::Add,
        with_number(
            BinaryOperation::Multiply,
            list_entry((z.requests, z.listed), (request, list_page(z, own), lists), z.laid()),
            z.page as i64,
            z.laid(),
        ),
        on_page(z, own),
        z.laid(),
    )
}

// ---------------------------------------------------------------- One cell
/// Two integers of 32 bits, where what is made of them fits.
pub(crate) proof fn lemma_i32(a: int, b: int)
    ensures
        ({
            let (x, y, e) = (HloNum::Int(a), HloNum::Int(b), Element::I32);
            let fits = |n: int| i32::MIN <= n <= i32::MAX;
            &&& fits(a + b) ==> two(BinaryOperation::Add, e, x, y) == HloNum::Int(a + b)
            &&& fits(a - b) ==> two(BinaryOperation::Subtract, e, x, y) == HloNum::Int(a - b)
            &&& fits(a * b) ==> two(BinaryOperation::Multiply, e, x, y) == HloNum::Int(a * b)
            &&& 0 <= a <= i32::MAX && 0 < b ==> two(BinaryOperation::Divide, e, x, y)
                == HloNum::Int(a / b)
        }),
{
    reveal(two);
    reveal(two_integers);
    if 0 <= a <= i32::MAX && 0 < b {
        lemma_div_pos_is_pos(a, b);
        lemma_div_is_ordered_by_denominator(a, 1, b);
        lemma_div_basics(a);
    }
}

/// **A known integer held between two bounds by a minimum and a maximum** is the one that a clamp
/// gives, with no run of a clamp in it.
pub(crate) proof fn lemma_held(
    x: HloMeaning,
    (least, most): (i64, i64),
    t: Ty,
    (w, c, i): (RunStart, int, HloIndex),
)
    requires
        t.element is I32 && i32::MIN <= least <= most <= i32::MAX,
        (x(w).at)(c, i) is Int,
    ensures
        (held_by(x, (least, most), t)(w).at)(c, i) == HloNum::Int(
            between((x(w).at)(c, i)->Int_0, (least as int, most as int)),
        ),
{
    let below = with_number(BinaryOperation::Minimum, x, most, t);
    lemma_cell_with(BinaryOperation::Minimum, (x, most, t), (w, c, i));
    lemma_cell_with(BinaryOperation::Maximum, (below, least, t), (w, c, i));
    reveal(two);
    reveal(two_integers);
}

/// A cell of two values worked together.
pub(crate) proof fn lemma_cell_of_two(
    op: BinaryOperation,
    (x, y, t): (HloMeaning, HloMeaning, Ty),
    (w, c, i): (RunStart, int, HloIndex),
)
    requires
        t.element is I32,
    ensures
        (means::binary(op, x, y, t)(w).at)(c, i) == two(
            op,
            Element::I32,
            (x(w).at)(c, i),
            (y(w).at)(c, i),
        ),
{
}

/// A cell of a value and one number.
pub(crate) proof fn lemma_cell_with(
    op: BinaryOperation,
    (x, n, t): (HloMeaning, i64, Ty),
    (w, c, i): (RunStart, int, HloIndex),
)
    requires
        t.element is I32 && i32::MIN <= n <= i32::MAX,
    ensures
        (means::constant(Number::Int(n), t)(w).at)(c, i) == HloNum::Int(n as int),
        (with_number(op, x, n, t)(w).at)(c, i) == two(
            op,
            Element::I32,
            (x(w).at)(c, i),
            HloNum::Int(n as int),
        ),
{
    reveal(number);
    lemma_cell_of_two(op, (x, means::constant(Number::Int(n), t), t), (w, c, i));
}

/// Where a place stands: its position, whether it is one, and its page and place on it.
proof fn lemma_position_cells(
    z: ReadSizes,
    own: HloMeaning,
    (w, c): (RunStart, int),
    (u, p, o): (int, int, int),
)
    requires
        z.fits() && 0 <= p < z.places && 0 <= o <= i32::MAX,
        index_at(own(w), c, u) == HloNum::Int(o),
    ensures
        ({
            let (i, j) = (seq![u, p], o - (z.places - 1) + p);
            &&& (there_found(z, own)(w).at)(c, i) == truth(0 <= j)
            &&& 0 <= j ==> (list_page(z, own)(w).at)(c, i) == HloNum::Int(j / z.page as int)
            &&& 0 <= j ==> (on_page(z, own)(w).at)(c, i) == HloNum::Int(j % z.page as int)
        }),
{
    let (t, i, at) = (z.laid(), seq![u, p], (w, c, seq![u, p]));
    let (back, j) = ((z.places - 1) as i64, o - (z.places - 1) + p);
    let wide = means::broadcast(seq![0usize], own, t);
    assert((wide(w).at)(c, i) == HloNum::Int(o)) by {
        assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![u]);
    }
    lemma_cell_with(BinaryOperation::Subtract, (wide, back, t), at);
    lemma_i32(o, back as int);
    let first = with_number(BinaryOperation::Subtract, wide, back, t);
    assert((means::iota(1, t)(w).at)(c, i) == HloNum::Int(p)) by {
        reveal(converted);
    }
    lemma_cell_of_two(BinaryOperation::Add, (first, means::iota(1, t), t), at);
    lemma_i32(o - back, p);
    let position = position_found(z, own);
    assert((position(w).at)(c, i) == HloNum::Int(j));
    lemma_cell_with(BinaryOperation::Add, (position, 0i64, t), at);
    assert((there_found(z, own)(w).at)(c, i) == truth(0 <= j)) by {
        reveal(compared);
    }
    if 0 <= j {
        let safe = safe_position(z, own);
        assert((safe(w).at)(c, i) == HloNum::Int(j)) by {
            reveal(select);
        }
        lemma_cell_with(BinaryOperation::Divide, (safe, z.page as i64, t), at);
        lemma_i32(j, z.page as int);
        let q = j / z.page as int;
        assert((list_page(z, own)(w).at)(c, i) == HloNum::Int(q));
        lemma_cell_with(BinaryOperation::Multiply, (list_page(z, own), z.page as i64, t), at);
        let page = z.page as int;
        lemma_mul_inequality(1, page, j + 1);
        lemma_mul_is_commutative(page, j + 1);
        lemma_mul_basics(j + 1);
        lemma_on_its_page(j, j + 1, page);
        lemma_i32(q, z.page as int);
        let before = with_number(BinaryOperation::Multiply, list_page(z, own), z.page as i64, t);
        lemma_cell_of_two(BinaryOperation::Subtract, (safe, before, t), at);
        lemma_i32(j, q * z.page);
    }
}

/// Entry `number` of its request's own list, at each place: the lists laid out one behind the
/// other, and one gather.
pub(crate) open spec fn list_entry(
    (requests, listed): (u64, u64),
    (request, number, lists): (HloMeaning, HloMeaning, HloMeaning),
    laid: Ty,
) -> HloMeaning {
    let all = Ty { element: Element::I32, shape: seq![(requests * listed) as u64] };
    let begins = with_number(
        BinaryOperation::Multiply,
        means::broadcast(seq![0usize], request, laid),
        listed as i64,
        laid,
    );
    means::take_rows(
        means::reshape(lists, all),
        means::binary(BinaryOperation::Add, begins, number, laid),
        laid,
    )
}

/// The entry of the lists that a place has: the one of this number in its request's own list.
pub(crate) proof fn lemma_list_entry(
    (requests, listed): (u64, u64),
    (request, number, lists): (HloMeaning, HloMeaning, HloMeaning),
    t: Ty,
    (w, c): (RunStart, int),
    (u, p): (int, int),
    (r, q): (int, int),
)
    requires
        t.element is I32 && t.shape.len() == 2 && requests * listed <= i32::MAX,
        0 <= r < requests && 0 <= q < listed,
        index_at(request(w), c, u) == HloNum::Int(r),
        (number(w).at)(c, seq![u, p]) == HloNum::Int(q),
        lists(w).ty.shape == seq![requests, listed],
    ensures
        (list_entry((requests, listed), (request, number, lists), t)(w).at)(c, seq![u, p]) == (
        lists(w).at)(c, seq![r, q]),
{
    let (i, at) = (seq![u, p], (w, c, seq![u, p]));
    let all = Ty { element: Element::I32, shape: seq![(requests * listed) as u64] };
    let (wide, n) = (means::broadcast(seq![0usize], request, t), r * listed + q);
    assert((wide(w).at)(c, i) == HloNum::Int(r)) by {
        assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![u]);
    }
    lemma_two(requests, listed, r, q);
    lemma_mul_inequality(1, requests as int, listed as int);
    lemma_mul_basics(listed as int);
    lemma_mul_nonnegative(r, listed as int);
    lemma_cell_with(BinaryOperation::Multiply, (wide, listed as i64, t), at);
    lemma_i32(r, listed as int);
    let list = with_number(BinaryOperation::Multiply, wide, listed as i64, t);
    lemma_cell_of_two(BinaryOperation::Add, (list, number, t), at);
    lemma_i32(r * listed, q);
    let (flat_lists, entry) = (
        means::reshape(lists, all),
        means::binary(BinaryOperation::Add, list, number, t),
    );
    assert((entry(w).at)(c, i) == HloNum::Int(n));
    assert((flat_lists(w).at)(c, seq![n]) == (lists(w).at)(c, seq![r, q])) by {
        reveal_with_fuel(flat, 2);
        let one = all.shape;
        assert(one.drop_last() =~= Seq::<u64>::empty() && seq![n].drop_last() =~= Seq::<
            int,
        >::empty());
        assert(flat(one, seq![n]) == n);
    }
    assert(entry(w).ty.shape.len() == 2);
    assert(i.take(2) =~= i && seq![n] + i.skip(2) =~= seq![n]);
}

/// **The text finds the lines.**
pub(crate) proof fn lemma_finds_lines(
    z: ReadSizes,
    (request, own, lists): (HloMeaning, HloMeaning, HloMeaning),
)
    requires
        z.fits() && forall|w: RunStart|
            (#[trigger] lists(w)).ty.shape == seq![z.requests, z.listed],
    ensures
        finds_lines(
            (z.rows as int, z.places as int),
            ListSizes { requests: z.requests as int, listed: z.listed as int, page: z.page as int },
            (request, own, lists),
            (there_found(z, own), line_found(z, (request, own, lists))),
        ),
{
    let (there, line) = (there_found(z, own), line_found(z, (request, own, lists)));
    let (t, page) = (z.laid(), z.page as int);
    reveal(finds_lines);
    assert forall|w: RunStart, c: int, u: int, p: int|
        #![trigger told_at(there(w), c, (u, p))]
        #![trigger told_at(line(w), c, (u, p))]
        0 <= u < z.rows && 0 <= p < z.places implies {
        let (o, q) = (index_at(own(w), c, u), index_at(request(w), c, u));
        let j = o->Int_0 - (z.places - 1) + p;
        let of = (lists(w).at)(c, seq![q->Int_0, j / page]);
        z.listed * page <= i32::MAX && o is Int && q is Int && 0 <= o->Int_0 < z.listed * page && 0
            <= q->Int_0 < z.requests ==> {
            &&& told_at(there(w), c, (u, p)) == truth(0 <= j)
            &&& 0 <= j && of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * page <= i32::MAX
                ==> told_at(line(w), c, (u, p)) == HloNum::Int(of->Int_0 * page + j % page)
        }
    } by {
        let (o, q) = (index_at(own(w), c, u), index_at(request(w), c, u));
        let j = o->Int_0 - (z.places - 1) + p;
        if z.listed * page <= i32::MAX && o is Int && q is Int && 0 <= o->Int_0 < z.listed * page
            && 0 <= q->Int_0 < z.requests {
            lemma_position_cells(z, own, (w, c), (u, p, o->Int_0));
            let of = (lists(w).at)(c, seq![q->Int_0, j / page]);
            if 0 <= j && of is Int && 0 <= of->Int_0 && (of->Int_0 + 1) * page <= i32::MAX {
                let (g, i) = (of->Int_0, seq![u, p]);
                lemma_on_its_page(j, z.listed as int, page);
                lemma_list_entry(
                    (z.requests, z.listed),
                    (request, list_page(z, own), lists),
                    t,
                    (w, c),
                    (u, p),
                    (q->Int_0, j / page),
                );
                let pages = list_entry(
                    (z.requests, z.listed),
                    (request, list_page(z, own), lists),
                    t,
                );
                lemma_mul_is_distributive_add_other_way(page, g, 1);
                lemma_mul_basics(page);
                lemma_mul_nonnegative(g, page);
                lemma_cell_with(BinaryOperation::Multiply, (pages, z.page as i64, t), (w, c, i));
                lemma_i32(g, page);
                let begins = with_number(BinaryOperation::Multiply, pages, z.page as i64, t);
                lemma_cell_of_two(BinaryOperation::Add, (begins, on_page(z, own), t), (w, c, i));
                lemma_i32(g * page, j % page);
            }
        }
    }
}

// ---------------------------------------------------------------- The numbers at the lines
/// **The text takes the lines**: the pool laid out by positions, and one gather.
pub proof fn lemma_takes_lines(
    (rows, places): (u64, u64),
    (pool, wide, lines): (HloMeaning, u64, u64),
    (laid, line): (HloMeaning, HloMeaning),
    t: Ty,
)
    requires
        !float_format(t.element) && 0 < wide && forall|w: RunStart| (#[trigger] pool(w)).ty == t,
        volume(t.shape) == lines * wide,
        laid == means::reshape(pool, Ty { element: t.element, shape: seq![lines, wide] }) || (laid
            == pool && t.shape == seq![lines, wide]),
        forall|w: RunStart| (#[trigger] line(w)).ty.shape == seq![rows, places],
    ensures
        takes_lines(
            (rows as int, places as int),
            (pool, wide as int, lines as int),
            line,
            means::take_rows(
                laid,
                line,
                Ty { element: t.element, shape: seq![rows, places, wide] },
            ),
        ),
{
    let to = Ty { element: t.element, shape: seq![rows, places, wide] };
    let seen = means::take_rows(laid, line, to);
    reveal(takes_lines);
    assert forall|w: RunStart, c: int, u: int, p: int, e: int| #[trigger]
        number_at(seen(w), c, (u, p), e) == (pool(w).at)(
            c,
            in_line(pool(w).ty.shape, wide as int, told_at(line(w), c, (u, p))->Int_0, e),
        ) || !(0 <= u < rows && 0 <= p < places && 0 <= e < wide && told_at(
            line(w),
            c,
            (u, p),
        ) is Int && 0 <= told_at(line(w), c, (u, p))->Int_0 < lines) by {
        let at = told_at(line(w), c, (u, p));
        if 0 <= u < rows && 0 <= p < places && 0 <= e < wide && at is Int && 0 <= at->Int_0
            < lines {
            let (n, i) = (at->Int_0, seq![u, p, e]);
            assert(line(w).ty.shape.len() == 2);
            assert(i.take(2) =~= seq![u, p] && seq![n] + i.skip(2) =~= seq![n, e]);
            lemma_two(lines, wide, n, e);
            assert(laid(w).ty.shape[0] == lines);
            assert((laid(w).at)(c, seq![n, e]) == (pool(w).at)(
                c,
                in_line(t.shape, wide as int, n, e),
            ));
        }
    }
}

} // verus!
