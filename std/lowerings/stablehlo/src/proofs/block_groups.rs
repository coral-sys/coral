//! **The rows of a step in groups, and their results back** (`crate::emit::blocks::groups`): with
//! tables as the contract asks for them (`seats_right`), each live row stands in the group that
//! its seat names and gets that group's result.
//!
//! - **In** (`laid_out`): at EVERY place of a group stands some row of the step, and it counts
//!   there exactly where its seat is that group. So a row that stands behind a group's end, or in a
//!   group that nobody uses, counts nowhere but in its own.
//! - **Back** (`rows_back`): a live row's numbers are those at its own place. Of a dead row nothing
//!   is said.
//! - **Together** (`lemma_rows_back`): if each place that counts has what its row is to have, each
//!   live row gets what it is to have. Behind that no groups are left.
//!
//! A group in use begins with its first row (`begin_with_their_first`). That it is of one request
//! is the contract's to say ([`super::block_told`]), and what follows is in [`super::block_step`].
#[cfg(verus_keep_ghost)]
use super::last_rows_text::lemma_held;
#[cfg(verus_keep_ghost)]
use crate::emit::reads::held_by;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Number, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The tables
/// How many rows a step has, how many groups of how many rows, and how many single rows.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct GroupSizes {
    /// The rows of the step.
    pub rows: u64,
    /// The groups.
    pub groups: u64,
    /// The rows of a group.
    pub many: u64,
    /// The rows that are computed by themselves.
    pub singles: u64,
}

/// The host's tables, as the program has them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct SeatTables {
    /// The first row of each group.
    pub start: HloMeaning,
    /// The single rows.
    pub alone: HloMeaning,
    /// The group of each row, or the number of groups and its place among the single ones.
    pub seat: HloMeaning,
}

impl GroupSizes {
    /// All numbers that the program makes of the tables are i32.
    pub(crate) open spec fn fit(self) -> bool {
        &&& 0 < self.rows && 0 < self.groups && self.rows + self.many <= i32::MAX
        &&& self.groups <= i32::MAX && self.singles <= i32::MAX
        &&& self.groups * self.many + self.singles <= i32::MAX
    }

    /// The type of a list of `n`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn list(self, n: u64) -> Ty {
        Ty { element: Element::I32, shape: seq![n] }
    }
}

/// Entry `t` of a table.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn entry(x: HloMeaning, (w, c): (RunStart, int), t: int) -> int {
    index_at(x(w), c, t)->Int_0
}

/// The seat of row `t` is one, and it is the right one.
// verus-lint: allow(no-new-open-spec): the words of a premise, which a reader has to see
pub open spec fn seat_fits(z: GroupSizes, x: SeatTables, at: (RunStart, int), t: int) -> bool {
    let s = entry(x.seat, at, t);
    &&& 0 <= s < z.groups + z.singles
    &&& if s < z.groups {
        0 <= entry(x.start, at, s) <= t < entry(x.start, at, s) + z.many
    } else {
        entry(x.alone, at, s - z.groups) == t
    }
}

/// **The contract's facts about the three tables**, with `n` live rows: each is a table of integers
/// in its range, for dead rows and unused groups too, each live row has its seat, and a dead one
/// has none. Else it could count in a group, and what it reads would have to be numbers for the
/// sake of the group's other rows.
#[verifier::opaque]
pub open spec fn seats_right(z: GroupSizes, x: SeatTables, at: (RunStart, int), n: int) -> bool {
    &&& 0 <= n <= z.rows
    &&& forall|g: int|
        0 <= g < z.groups ==> (#[trigger] index_at((x.start)(at.0), at.1, g)) is Int && -1 <= entry(
            x.start,
            at,
            g,
        ) < n
    &&& forall|k: int|
        0 <= k < z.singles ==> (#[trigger] index_at((x.alone)(at.0), at.1, k)) is Int && -1
            <= entry(x.alone, at, k) < n
    &&& forall|t: int|
        0 <= t < z.rows ==> (#[trigger] index_at((x.seat)(at.0), at.1, t)) is Int && -1 <= entry(
            x.seat,
            at,
            t,
        ) < z.groups + z.singles && (n <= t ==> entry(x.seat, at, t) == -1)
    &&& forall|t: int| 0 <= t < n ==> #[trigger] seat_fits(z, x, at, t)
}

/// The tables have the program's types.
#[verifier::opaque]
pub open spec fn tables_typed(z: GroupSizes, x: SeatTables) -> bool {
    &&& forall|w: RunStart| (#[trigger] (x.start)(w)).ty == z.list(z.groups)
    &&& forall|w: RunStart| (#[trigger] (x.alone)(w)).ty == z.list(z.singles)
    &&& forall|w: RunStart| (#[trigger] (x.seat)(w)).ty == z.list(z.rows)
}

/// Where row `t` is computed: its group and its place there, or its place among the single ones.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn own_place(z: GroupSizes, x: SeatTables, at: (RunStart, int), t: int) -> (
    int,
    int,
) {
    let s = entry(x.seat, at, t);
    if s < z.groups {
        (s, t - entry(x.start, at, s))
    } else {
        (s - z.groups, 0)
    }
}

// ---------------------------------------------------------------- What the program lays out
/// Which row stands at place `p` of group `m`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn row_there(row: HloMeaning, (w, c): (RunStart, int), (m, p): (int, int)) -> HloNum {
    (row(w).at)(c, seq![m, p])
}

/// At place `p` of group `m` stands some row of the step, and it counts there exactly where its
/// seat is the group's, which is `m` behind the seat `first`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn place_holds(
    z: GroupSizes,
    x: SeatTables,
    (row, counts): (HloMeaning, HloMeaning),
    at: (RunStart, int),
    (m, p): (int, int),
    first: int,
) -> bool {
    let k = row_there(row, at, (m, p));
    &&& k is Int && 0 <= k->Int_0 < z.rows
    &&& row_there(counts, at, (m, p)) == truth(entry(x.seat, at, k->Int_0) == first + m)
}

/// **The rows as they stand in `lists` groups of `many`**, whose seats begin with `first`: every
/// place has a row, and every live row that has such a seat stands at its own place.
#[verifier::opaque]
pub open spec fn laid_out(
    z: GroupSizes,
    x: SeatTables,
    laid: (HloMeaning, HloMeaning),
    (first, lists, many): (int, u64, u64),
) -> bool {
    forall|at: (RunStart, int), n: int| #[trigger]
        seats_right(z, x, at, n) ==> {
            &&& forall|m: int, p: int|
                0 <= m < lists && 0 <= p < many ==> #[trigger] place_holds(
                    z,
                    x,
                    laid,
                    at,
                    (m, p),
                    first,
                )
            &&& forall|t: int|
                #![trigger own_place(z, x, at, t)]
                0 <= t < n && first <= entry(x.seat, at, t) < first + lists ==> row_there(
                    laid.0,
                    at,
                    own_place(z, x, at, t),
                ) == HloNum::Int(t)
        }
}

/// Number `i` of row `t` of an array of any shape.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn row_number(x: HloValue, c: int, t: int, i: HloIndex) -> HloNum {
    (x.at)(c, seq![t] + i)
}

/// Number `i` of what place `p` of group `m` got, where the groups lie one behind the other.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn of_place(
    x: HloValue,
    many: u64,
    c: int,
    (m, p): (int, int),
    i: HloIndex,
) -> HloNum {
    row_number(x, c, m * many + p, i)
}

/// Number `i` of what row `t` got, in a group or by itself.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn got(
    z: GroupSizes,
    x: SeatTables,
    (of_groups, of_singles): (HloMeaning, HloMeaning),
    at: (RunStart, int),
    t: int,
    i: HloIndex,
) -> HloNum {
    let (w, c) = at;
    if entry(x.seat, at, t) < z.groups {
        of_place(of_groups(w), z.many, c, own_place(z, x, at, t), i)
    } else {
        row_number(of_singles(w), c, own_place(z, x, at, t).0, i)
    }
}

/// **Each live row of `out` has the numbers that it got at its own place.**
#[verifier::opaque]
pub open spec fn rows_back(
    z: GroupSizes,
    x: SeatTables,
    of: (HloMeaning, HloMeaning),
    out: HloMeaning,
) -> bool {
    forall|at: (RunStart, int), n: int, t: int, i: HloIndex|
        #![trigger seats_right(z, x, at, n), row_number(out(at.0), at.1, t, i)]
        at.0.exact && seats_right(z, x, at, n) && 0 <= t < n ==> row_number(out(at.0), at.1, t, i)
            == got(z, x, of, at, t, i)
}

// ---------------------------------------------------------------- Single numbers
/// Two integers of 32 bits, where what is made of them fits.
proof fn lemma_two_i32(a: int, b: int)
    ensures
        ({
            let (x, y, e) = (HloNum::Int(a), HloNum::Int(b), Element::I32);
            let fits = |n: int| i32::MIN <= n <= i32::MAX;
            &&& fits(a + b) ==> two(BinaryOperation::Add, e, x, y) == HloNum::Int(a + b)
            &&& fits(a - b) ==> two(BinaryOperation::Subtract, e, x, y) == HloNum::Int(a - b)
            &&& fits(a * b) ==> two(BinaryOperation::Multiply, e, x, y) == HloNum::Int(a * b)
            &&& compared(Order::Eq, x, y) == truth(a == b)
            &&& compared(Order::Lt, x, y) == truth(a < b)
        }),
{
    reveal(two);
    reveal(two_integers);
    reveal(compared);
}

/// A small integer that is laid out as one of 32 bits.
proof fn lemma_laid_integer(n: int)
    requires
        0 <= n <= i32::MAX,
    ensures
        converted(HloNum::Int(n), Element::I32) == HloNum::Int(n),
{
    reveal(converted);
}

/// **What is gathered by rows is what each row has.**
pub(crate) proof fn lemma_gathered(
    (x, row): (HloMeaning, HloMeaning),
    to: Ty,
    (w, c): (RunStart, int),
    (m, p): (int, int),
    i: HloIndex,
)
    requires
        w.exact || !crate::ir::float_format(to.element),
        row(w).ty.shape.len() == 2,
        row_there(row, (w, c), (m, p)) matches HloNum::Int(k) && 0 <= k < x(w).ty.shape[0],
    ensures
        (means::take_rows(x, row, to)(w).at)(c, seq![m, p] + i) == row_number(
            x(w),
            c,
            row_there(row, (w, c), (m, p))->Int_0,
            i,
        ),
{
    let all = seq![m, p] + i;
    assert(all.take(2) =~= seq![m, p]);
    assert(all.skip(2) =~= i);
}

// ---------------------------------------------------------------- In
/// The type of `lists` groups of `many`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn laid_type(lists: u64, many: u64) -> Ty {
    Ty { element: Element::I32, shape: seq![lists, many] }
}

/// The bounds of a place among `n`.
pub(crate) open spec fn ends(n: u64) -> (i64, i64) {
    (0, (n - 1) as i64)
}

/// Which row stands where in the groups: from each group's first row on, held to the rows that
/// there are, the first one and each.
pub(crate) open spec fn rows_of_groups(z: GroupSizes, start: HloMeaning) -> HloMeaning {
    let to = laid_type(z.groups, z.many);
    let first = held_by(start, ends(z.rows), z.list(z.groups));
    held_by(
        means::binary(
            BinaryOperation::Add,
            means::broadcast(seq![0usize], first, to),
            means::iota(1, to),
            to,
        ),
        ends(z.rows),
        to,
    )
}

/// Which single row stands where.
pub(crate) open spec fn rows_of_singles(z: GroupSizes, lone: HloMeaning) -> HloMeaning {
    let to = laid_type(z.singles, 1);
    held_by(means::reshape(lone, to), ends(z.rows), to)
}

/// Whether the seat of the row that stands there is `own`.
pub(crate) open spec fn seat_is(
    seat: HloMeaning,
    row: HloMeaning,
    own: HloMeaning,
    to: Ty,
) -> HloMeaning {
    means::compare(
        Order::Eq,
        means::take_rows(seat, row, to),
        own,
        Ty { element: Element::Bool, shape: to.shape },
    )
}

/// The seat of a place, once it is known which row stands there.
proof fn lemma_counts(
    z: GroupSizes,
    x: SeatTables,
    (row, own): (HloMeaning, HloMeaning),
    to: Ty,
    at: (RunStart, int),
    n: int,
    (m, p, s): (int, int, int),
)
    requires
        seats_right(z, x, at, n) && tables_typed(z, x) && to.element is I32,
        row(at.0).ty.shape.len() == 2,
        row_there(row, at, (m, p)) matches HloNum::Int(k) && 0 <= k < z.rows,
        row_there(own, at, (m, p)) == HloNum::Int(s + m),
    ensures
        place_holds(z, x, (row, seat_is(x.seat, row, own, to)), at, (m, p), s),
{
    let k = row_there(row, at, (m, p))->Int_0;
    assert((x.seat)(at.0).ty.shape[0] == z.rows) by {
        reveal(tables_typed);
    }
    let none = Seq::<int>::empty();
    assert(seq![m, p] + none =~= seq![m, p]);
    assert(seq![k] + none =~= seq![k]);
    lemma_gathered((x.seat, row), to, at, (m, p), none);
    assert(index_at((x.seat)(at.0), at.1, k) is Int) by {
        reveal(seats_right);
    }
    lemma_two_i32(entry(x.seat, at, k), s + m);
}

/// **The groups are laid out so.**
pub(crate) proof fn lemma_groups_laid(z: GroupSizes, x: SeatTables)
    requires
        0 < z.rows && z.rows + z.many <= i32::MAX && z.groups <= i32::MAX && tables_typed(z, x),
    ensures
        ({
            let (row, to) = (rows_of_groups(z, x.start), laid_type(z.groups, z.many));
            laid_out(
                z,
                x,
                (row, seat_is(x.seat, row, means::iota(0, to), to)),
                (0, z.groups, z.many),
            )
        }),
{
    let (row, to) = (rows_of_groups(z, x.start), laid_type(z.groups, z.many));
    let own = means::iota(0, to);
    let laid = (row, seat_is(x.seat, row, own, to));
    assert forall|at: (RunStart, int), n: int| #[trigger] seats_right(z, x, at, n) implies {
        &&& forall|m: int, p: int|
            0 <= m < z.groups && 0 <= p < z.many ==> #[trigger] place_holds(
                z,
                x,
                laid,
                at,
                (m, p),
                0,
            )
        &&& forall|t: int|
            #![trigger own_place(z, x, at, t)]
            0 <= t < n && 0 <= entry(x.seat, at, t) < 0 + z.groups ==> row_there(
                laid.0,
                at,
                own_place(z, x, at, t),
            ) == HloNum::Int(t)
    } by {
        assert forall|m: int, p: int|
            0 <= m < z.groups && 0 <= p < z.many implies #[trigger] place_holds(
            z,
            x,
            laid,
            at,
            (m, p),
            0,
        ) by {
            lemma_row_of_group(z, x, at, n, (m, p));
            lemma_laid_integer(m);
            lemma_counts(z, x, (row, own), to, at, n, (m, p, 0));
        }
        assert forall|t: int|
            #![trigger own_place(z, x, at, t)]
            0 <= t < n && 0 <= entry(x.seat, at, t) < 0 + z.groups implies row_there(
            laid.0,
            at,
            own_place(z, x, at, t),
        ) == HloNum::Int(t) by {
            assert(n <= z.rows && seat_fits(z, x, at, t)) by {
                reveal(seats_right);
            }
            lemma_row_of_group(z, x, at, n, own_place(z, x, at, t));
        }
    }
    reveal(laid_out);
}

/// **A group in use begins with its first row**, whether that row counts there or not.
#[verifier::opaque]
pub open spec fn begin_with_their_first(z: GroupSizes, x: SeatTables, row: HloMeaning) -> bool {
    forall|at: (RunStart, int), n: int, m: int|
        #![trigger seats_right(z, x, at, n), row_there(row, at, (m, 0))]
        seats_right(z, x, at, n) && 0 <= m < z.groups && 0 <= entry(x.start, at, m) ==> row_there(
            row,
            at,
            (m, 0),
        ) == HloNum::Int(entry(x.start, at, m))
}

/// **The groups that are laid out begin so.**
pub(crate) proof fn lemma_groups_begin(z: GroupSizes, x: SeatTables)
    requires
        0 < z.rows && 0 < z.many && z.rows + z.many <= i32::MAX && tables_typed(z, x),
    ensures
        begin_with_their_first(z, x, rows_of_groups(z, x.start)),
{
    let row = rows_of_groups(z, x.start);
    assert forall|at: (RunStart, int), n: int, m: int|
        #![trigger seats_right(z, x, at, n), row_there(row, at, (m, 0))]
        seats_right(z, x, at, n) && 0 <= m < z.groups && 0 <= entry(
            x.start,
            at,
            m,
        ) implies row_there(row, at, (m, 0)) == HloNum::Int(entry(x.start, at, m)) by {
        lemma_row_of_group(z, x, at, n, (m, 0));
        assert(index_at((x.start)(at.0), at.1, m) is Int && entry(x.start, at, m) < n <= z.rows)
            by {
            reveal(seats_right);
        }
    }
    reveal(begin_with_their_first);
}

/// Which row stands at a place of a group: `p` behind the group's first, as far as there are rows.
proof fn lemma_row_of_group(
    z: GroupSizes,
    x: SeatTables,
    at: (RunStart, int),
    n: int,
    (m, p): (int, int),
)
    requires
        0 < z.rows && z.rows + z.many <= i32::MAX && tables_typed(z, x) && seats_right(z, x, at, n),
        0 <= m < z.groups && 0 <= p < z.many,
    ensures
        ({
            let k = row_there(rows_of_groups(z, x.start), at, (m, p));
            &&& k is Int && 0 <= k->Int_0 < z.rows
            &&& 0 <= entry(x.start, at, m) && entry(x.start, at, m) + p < z.rows ==> k
                == HloNum::Int(entry(x.start, at, m) + p)
        }),
{
    let ((w, c), to, bounds) = (at, laid_type(z.groups, z.many), ends(z.rows));
    let first = held_by(x.start, bounds, z.list(z.groups));
    let (spread, place) = (means::broadcast(seq![0usize], first, to), means::iota(1, to));
    let sum = means::binary(BinaryOperation::Add, spread, place, to);
    let i = seq![m, p];
    assert(index_at((x.start)(w), c, m) is Int) by {
        reveal(seats_right);
    }
    lemma_held(x.start, bounds, z.list(z.groups), (w, c, seq![m]));
    assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![m]);
    lemma_laid_integer(p);
    let a = (first(w).at)(c, seq![m])->Int_0;
    lemma_two_i32(a, p);
    assert((sum(w).at)(c, i) == HloNum::Int(a + p));
    lemma_held(sum, bounds, to, (w, c, i));
}

/// **The single rows are laid out so**, each as a group of its own.
pub(crate) proof fn lemma_singles_laid(z: GroupSizes, x: SeatTables)
    requires
        0 < z.rows <= i32::MAX && z.groups + z.singles <= i32::MAX && tables_typed(z, x),
    ensures
        ({
            let (row, to) = (rows_of_singles(z, x.alone), laid_type(z.singles, 1));
            laid_out(
                z,
                x,
                (row, seat_is(x.seat, row, seats_of_singles(z), to)),
                (z.groups as int, z.singles, 1),
            )
        }),
{
    let (row, to) = (rows_of_singles(z, x.alone), laid_type(z.singles, 1));
    let own = seats_of_singles(z);
    let laid = (row, seat_is(x.seat, row, own, to));
    assert forall|at: (RunStart, int), n: int| #[trigger] seats_right(z, x, at, n) implies {
        &&& forall|m: int, p: int|
            0 <= m < z.singles && 0 <= p < 1 ==> #[trigger] place_holds(
                z,
                x,
                laid,
                at,
                (m, p),
                z.groups as int,
            )
        &&& forall|t: int|
            #![trigger own_place(z, x, at, t)]
            0 <= t < n && z.groups <= entry(x.seat, at, t) < z.groups + z.singles ==> row_there(
                laid.0,
                at,
                own_place(z, x, at, t),
            ) == HloNum::Int(t)
    } by {
        assert forall|m: int, p: int|
            0 <= m < z.singles && 0 <= p < 1 implies #[trigger] place_holds(
            z,
            x,
            laid,
            at,
            (m, p),
            z.groups as int,
        ) by {
            lemma_row_alone(z, x, at, n, m);
            lemma_laid_integer(m);
            lemma_two_i32(m, z.groups as int);
            reveal(number);
            assert(row_there(own, at, (m, p)) == HloNum::Int(m + z.groups));
            lemma_counts(z, x, (row, own), to, at, n, (m, p, z.groups as int));
        }
        assert forall|t: int|
            #![trigger own_place(z, x, at, t)]
            0 <= t < n && z.groups <= entry(x.seat, at, t) < z.groups + z.singles implies row_there(
            laid.0,
            at,
            own_place(z, x, at, t),
        ) == HloNum::Int(t) by {
            assert(n <= z.rows && seat_fits(z, x, at, t)) by {
                reveal(seats_right);
            }
            lemma_row_alone(z, x, at, n, own_place(z, x, at, t).0);
        }
    }
    reveal(laid_out);
}

/// The seats of the single rows: behind those of all groups.
pub(crate) open spec fn seats_of_singles(z: GroupSizes) -> HloMeaning {
    let to = laid_type(z.singles, 1);
    means::binary(
        BinaryOperation::Add,
        means::iota(0, to),
        means::constant(Number::Int(z.groups as i64), to),
        to,
    )
}

/// Which row stands alone at place `m`: the one that the table names, if it names one.
proof fn lemma_row_alone(z: GroupSizes, x: SeatTables, at: (RunStart, int), n: int, m: int)
    requires
        0 < z.rows <= i32::MAX && tables_typed(z, x) && seats_right(z, x, at, n),
        0 <= m < z.singles,
    ensures
        ({
            let k = row_there(rows_of_singles(z, x.alone), at, (m, 0));
            &&& k is Int && 0 <= k->Int_0 < z.rows
            &&& 0 <= entry(x.alone, at, m) < z.rows ==> k == HloNum::Int(entry(x.alone, at, m))
        }),
{
    let ((w, c), to) = (at, laid_type(z.singles, 1));
    let given = means::reshape(x.alone, to);
    assert((x.alone)(w).ty == z.list(z.singles)) by {
        reveal(tables_typed);
    }
    crate::proofs::indices::lemma_two(z.singles, 1, m, 0);
    let one = seq![z.singles];
    assert(inside(one, seq![m])) by {
        reveal(inside);
    }
    crate::proofs::array_places::lemma_place_of(one, seq![m]);
    assert(flat(one, seq![m]) == m) by {
        reveal_with_fuel(flat, 2);
    }
    lemma_mul_basics(m);
    assert((given(w).at)(c, seq![m, 0]) == index_at((x.alone)(w), c, m));
    assert(index_at((x.alone)(w), c, m) is Int) by {
        reveal(seats_right);
    }
    lemma_held(given, ends(z.rows), to, (w, c, seq![m, 0]));
}

// ---------------------------------------------------------------- Back
/// Where each row's numbers lie, the groups one behind the other and the single rows behind them:
/// a seat is held to the groups that there are.
pub(crate) open spec fn places_of_rows(z: GroupSizes, x: SeatTables) -> HloMeaning {
    let to = z.list(z.rows);
    let all = |n: int| means::constant(Number::Int(n as i64), to);
    let two = |op: BinaryOperation, a: HloMeaning, b: HloMeaning| means::binary(op, a, b, to);
    let group = held_by(x.seat, ends(z.groups), to);
    let place = two(
        BinaryOperation::Subtract,
        means::iota(0, to),
        means::take_rows(x.start, group, to),
    );
    let in_group = two(
        BinaryOperation::Add,
        two(BinaryOperation::Multiply, group, all(z.many as int)),
        place,
    );
    let as_single = two(
        BinaryOperation::Add,
        all(z.groups * z.many),
        two(BinaryOperation::Subtract, x.seat, all(z.groups as int)),
    );
    let is_grouped = means::compare(
        Order::Lt,
        x.seat,
        all(z.groups as int),
        Ty { element: Element::Bool, shape: to.shape },
    );
    means::select(is_grouped, in_group, as_single, to)
}

/// The constants of the places.
proof fn lemma_constants(z: GroupSizes)
    requires
        z.fit(),
    ensures
        number(Number::Int(z.many as i64), Element::I32) == HloNum::Int(z.many as int),
        number(Number::Int(z.groups as i64), Element::I32) == HloNum::Int(z.groups as int),
        number(Number::Int((z.groups * z.many) as i64), Element::I32) == HloNum::Int(
            z.groups * z.many,
        ),
{
    lemma_mul_nonnegative(z.groups as int, z.many as int);
    reveal(number);
}

/// The first row of the group that a row's seat is held to: its own, if it is in one.
proof fn lemma_first_of_row(z: GroupSizes, x: SeatTables, at: (RunStart, int), (n, t): (int, int))
    requires
        z.fit() && tables_typed(z, x) && seats_right(z, x, at, n) && 0 <= t < n,
    ensures
        ({
            let to = z.list(z.rows);
            let group = held_by(x.seat, ends(z.groups), to);
            let (g, s) = ((group(at.0).at)(at.1, seq![t]), entry(x.seat, at, t));
            let first = (means::take_rows(x.start, group, to)(at.0).at)(at.1, seq![t]);
            &&& g is Int && 0 <= g->Int_0 < z.groups && (s < z.groups ==> g->Int_0 == s)
            &&& first == HloNum::Int(entry(x.start, at, g->Int_0)) && -1 <= first->Int_0 < n
        }),
{
    let ((w, c), to, i) = (at, z.list(z.rows), seq![t]);
    let group = held_by(x.seat, ends(z.groups), to);
    assert(n <= z.rows && index_at((x.seat)(w), c, t) is Int && seat_fits(z, x, at, t)) by {
        reveal(seats_right);
    }
    assert((x.start)(w).ty == z.list(z.groups) && (x.seat)(w).ty == to) by {
        reveal(tables_typed);
    }
    lemma_held(x.seat, ends(z.groups), to, (w, c, i));
    let g = (group(w).at)(c, i)->Int_0;
    assert(index_at((x.start)(w), c, g) is Int && -1 <= entry(x.start, at, g) < n) by {
        reveal(seats_right);
    }
    assert(i.take(1) =~= i);
    assert(seq![clamped(g, z.groups as int)] + i.skip(1) =~= seq![g]);
}

/// **Where a live row's numbers lie.**
proof fn lemma_place_of_row(z: GroupSizes, x: SeatTables, at: (RunStart, int), (n, t): (int, int))
    requires
        z.fit() && tables_typed(z, x) && seats_right(z, x, at, n) && 0 <= t < n,
    ensures
        ({
            let (s, own) = (entry(x.seat, at, t), own_place(z, x, at, t));
            index_at(places_of_rows(z, x)(at.0), at.1, t) == HloNum::Int(
                if s < z.groups {
                    own.0 * z.many + own.1
                } else {
                    z.groups * z.many + own.0
                },
            )
        }),
{
    let ((w, c), to, i) = (at, z.list(z.rows), seq![t]);
    let s = entry(x.seat, at, t);
    let group = held_by(x.seat, ends(z.groups), to);
    assert(n <= z.rows && index_at((x.seat)(w), c, t) is Int && seat_fits(z, x, at, t)) by {
        reveal(seats_right);
    }
    lemma_first_of_row(z, x, at, (n, t));
    let g = (group(w).at)(c, i)->Int_0;
    let first = entry(x.start, at, g);
    lemma_laid_integer(t);
    lemma_mul_inequality(g, z.groups - 1, z.many as int);
    lemma_mul_nonnegative(g, z.many as int);
    lemma_mul_is_distributive_add_other_way(z.many as int, z.groups - 1, 1);
    lemma_mul_basics(z.many as int);
    lemma_constants(z);
    lemma_two_i32(t, first);
    lemma_two_i32(g, z.many as int);
    lemma_two_i32(g * z.many, t - first);
    lemma_two_i32(s, z.groups as int);
    lemma_two_i32(z.groups * z.many, s - z.groups);
    reveal(select);
}

/// **The numbers come back to their rows.**
pub(crate) proof fn lemma_back(
    z: GroupSizes,
    x: SeatTables,
    of: (HloMeaning, HloMeaning),
    (all, out): (Ty, Ty),
)
    requires
        z.fit() && tables_typed(z, x),
        forall|w: RunStart|
            (#[trigger] (of.0)(w)).ty.shape.len() > 0 && (of.0)(w).ty.shape[0] == z.groups * z.many,
        forall|w: RunStart|
            (#[trigger] (of.1)(w)).ty.shape.len() > 0 && (of.1)(w).ty.shape[0] == z.singles,
        all.shape.len() > 0 && all.shape[0] == z.groups * z.many + z.singles,
    ensures
        rows_back(
            z,
            x,
            of,
            means::take_rows(
                means::concatenate(0, seq![of.0, of.1], all),
                places_of_rows(z, x),
                out,
            ),
        ),
{
    let results = means::concatenate(0, seq![of.0, of.1], all);
    let (places, made) = (
        places_of_rows(z, x),
        means::take_rows(results, places_of_rows(z, x), out),
    );
    assert forall|at: (RunStart, int), n: int, t: int, i: HloIndex|
        #![trigger seats_right(z, x, at, n), row_number(made(at.0), at.1, t, i)]
        at.0.exact && seats_right(z, x, at, n) && 0 <= t < n implies row_number(
        made(at.0),
        at.1,
        t,
        i,
    ) == got(z, x, of, at, t, i) by {
        let ((w, c), s, own) = (at, entry(x.seat, at, t), own_place(z, x, at, t));
        lemma_place_of_row(z, x, at, (n, t));
        assert(seat_fits(z, x, at, t)) by {
            reveal(seats_right);
        }
        let k = index_at(places(w), c, t)->Int_0;
        let idx = seq![t] + i;
        assert(idx.take(1) =~= seq![t]);
        assert(idx.skip(1) =~= i);
        assert(0 <= k < all.shape[0]) by {
            if s < z.groups {
                lemma_mul_inequality(s + 1, z.groups as int, z.many as int);
                lemma_mul_is_distributive_add_other_way(z.many as int, s, 1);
                lemma_mul_basics(z.many as int);
                lemma_mul_nonnegative(s, z.many as int);
            } else {
                lemma_mul_nonnegative(z.groups as int, z.many as int);
            }
        }
        assert(places(w).ty == z.list(z.rows)) by {
            reveal(select);
        }
        assert(row_number(made(w), c, t, i) == (results(w).at)(c, seq![k] + i));
        let parts = means::all_in(seq![of.0, of.1], w);
        assert(parts =~= seq![(of.0)(w), (of.1)(w)]);
        assert(parts.drop_first() =~= seq![(of.1)(w)]);
        reveal_with_fuel(behind, 3);
        let first = z.groups * z.many;
        if s < z.groups {
            assert(k < first) by {
                lemma_mul_inequality(s + 1, z.groups as int, z.many as int);
                lemma_mul_is_distributive_add_other_way(z.many as int, s, 1);
                lemma_mul_basics(z.many as int);
            }
        } else {
            assert((seq![k] + i).update(0, k - first) =~= seq![own.0] + i);
        }
    }
    reveal(rows_back);
}

// ---------------------------------------------------------------- Together
/// A live row stands at its own place and counts there.
pub(crate) proof fn lemma_own_place(
    z: GroupSizes,
    x: SeatTables,
    laid: (HloMeaning, HloMeaning),
    (first, lists, many): (int, u64, u64),
    (at, n, t): ((RunStart, int), int, int),
    (m, p): (int, int),
)
    requires
        seats_right(z, x, at, n) && laid_out(z, x, laid, (first, lists, many)) && 0 <= t < n,
        own_place(z, x, at, t) == (m, p) && entry(x.seat, at, t) == first + m,
        0 <= m < lists && 0 <= p < many,
    ensures
        row_there(laid.0, at, (m, p)) == HloNum::Int(t),
        row_there(laid.1, at, (m, p)) == truth(true),
{
    reveal(laid_out);
    assert(place_holds(z, x, laid, at, (m, p), first));
    assert(row_there(laid.0, at, own_place(z, x, at, t)) == HloNum::Int(t));
}

/// **If each place that counts has what its row is to have, each live row gets what it is to
/// have**: `want` is number `i` of row `k`.
pub(crate) proof fn lemma_rows_back(
    z: GroupSizes,
    x: SeatTables,
    (groups, singles): ((HloMeaning, HloMeaning), (HloMeaning, HloMeaning)),
    (of, out): ((HloMeaning, HloMeaning), HloMeaning),
    want: spec_fn(int, HloIndex) -> HloNum,
    (at, n): ((RunStart, int), int),
)
    requires
        at.0.exact && seats_right(z, x, at, n) && rows_back(z, x, of, out),
        laid_out(z, x, groups, (0, z.groups, z.many)),
        laid_out(z, x, singles, (z.groups as int, z.singles, 1)),
        forall|m: int, p: int, i: HloIndex|
            0 <= m < z.groups && 0 <= p < z.many && row_there(groups.1, at, (m, p)) == truth(true)
                && row_there(groups.0, at, (m, p))->Int_0 < n ==> #[trigger] of_place(
                (of.0)(at.0),
                z.many,
                at.1,
                (m, p),
                i,
            ) == want(row_there(groups.0, at, (m, p))->Int_0, i),
        forall|m: int, i: HloIndex|
            0 <= m < z.singles && row_there(singles.1, at, (m, 0)) == truth(true) && row_there(
                singles.0,
                at,
                (m, 0),
            )->Int_0 < n ==> #[trigger] row_number((of.1)(at.0), at.1, m, i) == want(
                row_there(singles.0, at, (m, 0))->Int_0,
                i,
            ),
    ensures
        forall|t: int, i: HloIndex|
            0 <= t < n ==> #[trigger] row_number(out(at.0), at.1, t, i) == want(t, i),
{
    assert forall|t: int, i: HloIndex| 0 <= t < n implies #[trigger] row_number(
        out(at.0),
        at.1,
        t,
        i,
    ) == want(t, i) by {
        let (s, own) = (entry(x.seat, at, t), own_place(z, x, at, t));
        assert(seat_fits(z, x, at, t)) by {
            reveal(seats_right);
        }
        assert(row_number(out(at.0), at.1, t, i) == got(z, x, of, at, t, i)) by {
            reveal(rows_back);
        }
        let (m, p) = own;
        if s < z.groups {
            let sizes = (0, z.groups, z.many);
            lemma_own_place(z, x, groups, sizes, (at, n, t), (m, p));
            assert(of_place((of.0)(at.0), z.many, at.1, (m, p), i) == want(t, i));
        } else {
            let sizes = (z.groups as int, z.singles, 1);
            lemma_own_place(z, x, singles, sizes, (at, n, t), (m, p));
            assert(row_number((of.1)(at.0), at.1, m, i) == want(t, i));
        }
    }
}

/// **A row that counts somewhere is a live one.**
pub(crate) proof fn lemma_counts_live(
    z: GroupSizes,
    x: SeatTables,
    laid: (HloMeaning, HloMeaning),
    (first, lists, many): (int, u64, u64),
    (at, n): ((RunStart, int), int),
    (m, p): (int, int),
)
    requires
        seats_right(z, x, at, n) && laid_out(z, x, laid, (first, lists, many)) && 0 <= first,
        0 <= m < lists && 0 <= p < many && row_there(laid.1, at, (m, p)) == truth(true),
    ensures
        0 <= row_there(laid.0, at, (m, p))->Int_0 < n,
{
    reveal(laid_out);
    assert(place_holds(z, x, laid, at, (m, p), first));
    let k = row_there(laid.0, at, (m, p))->Int_0;
    reveal(seats_right);
    assert(index_at((x.seat)(at.0), at.1, k) is Int);
}

} // verus!
