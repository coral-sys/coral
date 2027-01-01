//! **A sum with three words of a launch's tables, in whatever order it has them** (`is_three`): the
//! port with the entries from before the step says so when a block was closed then, and an operand
//! that goes on with the step's own entries says so which row made the last one. A part's own
//! contract and a unit that was put together of parts write the same words in another order.
use super::super::bytes::named::Lies;
use super::super::paged::terms::{is_entry, six, Six};
#[cfg(verus_keep_ghost)]
use super::super::paged::terms::{lemma_stands_at, stands_at};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::paged_port::word_of;
use coral_plan_schema::data::AffineWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// So many times one word of a table: the word that the row's coordinate counts (0) or the
/// request's (3), or so many behind it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableWord {
    /// How often.
    pub times: i64,
    /// The table.
    pub at: Lies,
    /// The coordinate, and how far behind it.
    pub by: (u64, i64),
}

impl TableWord {
    /// Which of the table's words it is at a point.
    pub(crate) open spec fn place(self, pt: Point) -> int {
        pt[self.by.0 as int] + self.by.1
    }

    /// Memory has it.
    pub(crate) open spec fn known(self, m: Mem, args: Args, pt: Point) -> bool {
        let a = self.at.array();
        args.base.contains_key(a.buffer) && element_bytes(
            m,
            a.begins(args),
            a.element,
            self.place(pt),
        ) is Some
    }

    /// What it adds.
    pub(crate) open spec fn adds(self, m: Mem, args: Args, pt: Point) -> int {
        self.times * word_of(self.at.array(), m, args, self.place(pt))
    }
}

/// **The sum is these factors and these three words**, wherever memory has the words.
#[verifier::opaque]
pub(crate) open spec fn says_three(
    a: Affine,
    f: Six,
    (x, y, z): (TableWord, TableWord, TableWord),
    rank: int,
) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == rank && x.known(m, args, pt) && y.known(m, args, pt) && z.known(m, args, pt)
            ==> #[trigger] eval_affine(m, args, pt, a) == Some(
            f.at(pt) + x.adds(m, args, pt) + y.adds(m, args, pt) + z.adds(m, args, pt),
        )
}

/// Word `k` of the sum is that one.
#[verifier::opaque]
spec fn has_word(a: Affine, k: int, w: TableWord, rank: int) -> bool {
    &&& 0 <= k < a.words.len() && a.words[k].0 == w.times
    &&& stands_at(w.at.array(), a.words[k].1, (w.by.0 as int, w.by.1 as int), rank)
}

/// Which of the sum's words is that one.
fn find_word(a: &AffineWire, w: &TableWord, rank: u64) -> (r: Option<usize>)
    requires
        4 <= rank <= 6 && (w.by.0 == 0 || w.by.0 == 3),
    ensures
        r matches Some(k) ==> has_word(read_affine(*a), k as int, *w, rank as int),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words.len() && 4 <= rank <= 6 && (w.by.0 == 0 || w.by.0 == 3),
        decreases a.words.len() - k,
    {
        if a.words[k].0 == w.times && is_entry(&w.at, &a.words[k].1, w.by, rank) {
            proof {
                let own = read_affine(*a);
                assert(own.words[k as int] == (
                    a.words@[k as int].0 as int,
                    read_word(a.words@[k as int].1),
                ));
                reveal(has_word);
            }
            return Some(k);
        }
        k += 1;
    }
    None
}

/// What a word of the sum adds at a point.
proof fn lemma_word_adds(
    a: Affine,
    (k, w): (int, TableWord),
    rank: int,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        has_word(a, k, w, rank) && pt.len() == rank && w.known(m, args, pt),
    ensures
        word_value(m, args, pt, a.words[k].1) matches Some(v) && a.words[k].0 * v == w.adds(
            m,
            args,
            pt,
        ),
{
    reveal(has_word);
    lemma_stands_at(
        w.at.array(),
        a.words[k].1,
        (w.by.0 as int, w.by.1 as int),
        rank,
        (m, args, pt),
    );
}

/// The sum of three words that memory has.
proof fn lemma_sum_of_three(
    ws: Seq<(int, Word)>,
    (m, args, pt): (Mem, Args, Point),
    of: spec_fn(int) -> int,
)
    requires
        ws.len() == 3,
        forall|n: int|
            0 <= n < 3 ==> (word_value(m, args, pt, (#[trigger] ws[n]).1) matches Some(v) && of(n)
                == ws[n].0 * v),
    ensures
        sum_words(m, args, pt, ws, 3) == Some(of(0) + of(1) + of(2)),
{
    assert(word_value(m, args, pt, ws[0].1) is Some && of(0) == ws[0].0 * word_value(
        m,
        args,
        pt,
        ws[0].1,
    )->0);
    assert(word_value(m, args, pt, ws[1].1) is Some && of(1) == ws[1].0 * word_value(
        m,
        args,
        pt,
        ws[1].1,
    )->0);
    assert(word_value(m, args, pt, ws[2].1) is Some && of(2) == ws[2].0 * word_value(
        m,
        args,
        pt,
        ws[2].1,
    )->0);
    reveal_with_fuel(sum_words, 4);
}

/// Three numbers in any order.
proof fn lemma_any_order(of: spec_fn(int) -> int, (i, j, k): (int, int, int))
    requires
        0 <= i < 3 && 0 <= j < 3 && 0 <= k < 3 && i != j && j != k && i != k,
    ensures
        of(i) + of(j) + of(k) == of(0) + of(1) + of(2),
{
    assert(i == 0 || i == 1 || i == 2);
    assert(j == 0 || j == 1 || j == 2);
    assert(k == 0 || k == 1 || k == 2);
}

/// Three words in any order add what they add.
proof fn lemma_three(
    a: Affine,
    f: Six,
    (x, y, z): (TableWord, TableWord, TableWord),
    (i, j, k): (int, int, int),
    rank: int,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        a.words.len() == 3 && i != j && j != k && i != k && pt.len() == rank,
        has_word(a, i, x, rank) && has_word(a, j, y, rank) && has_word(a, k, z, rank),
        x.known(m, args, pt) && y.known(m, args, pt) && z.known(m, args, pt),
        eval_linear(args, pt, a.linear) == Some(f.at(pt)),
    ensures
        eval_affine(m, args, pt, a) == Some(
            f.at(pt) + x.adds(m, args, pt) + y.adds(m, args, pt) + z.adds(m, args, pt),
        ),
{
    let (p, q, r) = (x.adds(m, args, pt), y.adds(m, args, pt), z.adds(m, args, pt));
    lemma_word_adds(a, (i, x), rank, (m, args, pt));
    lemma_word_adds(a, (j, y), rank, (m, args, pt));
    lemma_word_adds(a, (k, z), rank, (m, args, pt));
    assert(0 <= i < 3 && 0 <= j < 3 && 0 <= k < 3) by {
        reveal(has_word);
    }
    let of = |n: int|
        if n == i {
            p
        } else if n == j {
            q
        } else {
            r
        };
    assert forall|n: int| 0 <= n < 3 implies (word_value(
        m,
        args,
        pt,
        (#[trigger] a.words[n]).1,
    ) matches Some(v) && of(n) == a.words[n].0 * v) by {
        assert(n == i || n == j || n == k);
    }
    lemma_sum_of_three(a.words, (m, args, pt), of);
    lemma_any_order(of, (i, j, k));
}

/// Whether the sum is these factors and these three words, in any order.
pub(crate) fn is_three(
    a: &AffineWire,
    rank: u64,
    f: &Six,
    (x, y, z): (TableWord, TableWord, TableWord),
) -> (r: bool)
    requires
        4 <= rank <= 6,
        x.by.0 == 0 || x.by.0 == 3,
        y.by.0 == 0 || y.by.0 == 3,
        z.by.0 == 0 || z.by.0 == 3,
    ensures
        r ==> says_three(read_affine(*a), *f, (x, y, z), rank as int),
{
    match six(&a.linear, rank) {
        Some(own) if own.same(f) => {},
        _ => return false,
    }
    if a.words.len() != 3 {
        return false;
    }
    let (Some(i), Some(j), Some(k)) = (
        find_word(a, &x, rank),
        find_word(a, &y, rank),
        find_word(a, &z, rank),
    ) else {
        return false;
    };
    if i == j || j == k || i == k {
        return false;
    }
    proof {
        let own = read_affine(*a);
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank && x.known(m, args, pt) && y.known(m, args, pt) && z.known(
                m,
                args,
                pt,
            ) implies #[trigger] eval_affine(m, args, pt, own) == Some(
            f.at(pt) + x.adds(m, args, pt) + y.adds(m, args, pt) + z.adds(m, args, pt),
        ) by {
            lemma_three(
                own,
                *f,
                (x, y, z),
                (i as int, j as int, k as int),
                rank as int,
                (m, args, pt),
            );
        }
        reveal(says_three);
    }
    true
}

} // verus!
