//! **What is told of the attention over a request's last rows and over entries of its closed
//! blocks**, by values alone (`attends_entries`), in the form of [`super::block_told`]: each number
//! of a live row's result is the mean over the kept rows of its window and over the entries that it
//! reads, with the sink's share in the mean.
//!
//! **A row reads all of its closed entries, or those whose bits a choice has set** ([`Truths`]). So
//! one statement serves `coral/attend-blocks` with entries and `coral/attend-taken-blocks`. Of the
//! bits it is asked that they are there for every row of the request, that none is set behind a
//! row's closed entries, and that a row has no more of them than the choice takes: the text looks
//! at no count of closed entries where it has truths, and it has room for so many entries of a row.
//!
//! **Every closed entry of every row of the request has to be numbers**, read or not: the rows of a
//! group are multiplied with the same entries, and 0 times what is no number is no number. What the
//! pages hold behind the closed entries is not asked to be anything.
#[cfg(verus_keep_ghost)]
use crate::meaning::num::HloNum;
use crate::meaning::{ops::HloValue, HloMeaning, RunStart};
use crate::proofs::block_told::{KeptLines, WindowAsked};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::PagedCall, block_node::*, block_rounds::*, block_told::*, rows::real_of,
};
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, sum::*};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::Meaning;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{kept_row, over_read, pull, AttendBlocks},
    taken::{as_names, is_taken_by, names_for, with_names, AttendTakenBlocks},
};
#[cfg(verus_keep_ghost)]
use coral_real_axioms::exp;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::{arithmetic::power2::pow2, set_lib::set_int_range};
use vstd::prelude::*;

verus! {

/// A step's tables of entries, on one chip in one run.
pub ghost struct EntryCall {
    /// Entries of a page.
    pub page: int,
    /// Pages that a request's list names.
    pub listed: int,
    /// Pages of the pool.
    pub pages: int,
    /// The pages of each request's entries, `[requests, listed]`.
    pub lists: HloValue,
    /// How many blocks of its request are closed at each row, one number a row.
    pub closed: HloValue,
    /// The chip.
    pub chip: int,
}

impl EntryCall {
    /// Page `p` of the list of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn page_of(self, r: int, p: int) -> HloNum {
        (self.lists.at)(self.chip, seq![r, p])
    }

    /// How many blocks are closed at row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn closed_at(self, t: int) -> HloNum {
        (self.closed.at)(self.chip, seq![t])
    }

    /// That number.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn has(self, t: int) -> int {
        self.closed_at(t)->Int_0
    }

    /// The line of the pool at which entry `k` of request `r` stands.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn line(self, r: int, k: int) -> int {
        self.page_of(r, k / self.page)->Int_0 * self.page + k % self.page
    }

    /// For each live row and its request: the list names pages of the pool, and the row has a
    /// number of closed entries for which the list has room.
    #[verifier::opaque]
    pub open spec fn right(self, calls: PagedCall, live: int) -> bool {
        &&& 0 < self.page && 0 <= self.listed
        &&& forall|t: int, r: int|
            0 <= t < live && #[trigger] calls.is_row_of(t, r) ==> {
                &&& self.closed_at(t) is Int && 0 <= self.has(t) <= self.listed * self.page
                &&& forall|p: int|
                    0 <= p < self.listed ==> (#[trigger] self.page_of(r, p)) is Int && 0
                        <= self.page_of(r, p)->Int_0 < self.pages
            }
    }
}

/// The entries that a choice has taken, a bit for each: entry `k` of a row by bit `k % 32` of its
/// number `k / 32`.
pub ghost struct Truths {
    /// `[rows, many]`, whole numbers of 32 bits.
    pub words: HloMeaning,
    /// Numbers of a row.
    pub many: int,
    /// So many entries a row has taken at the most.
    pub most: nat,
}

impl Truths {
    /// Entry `k` of row `t` is taken.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn takes(self, at: (RunStart, int), t: int, k: int) -> bool {
        at2((self.words)(at.0), at.1, t, k / 32)->Int_0 / pow2((k % 32) as nat) as int % 2 == 1
    }

    /// The entries that row `t` has taken.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn taken(self, at: (RunStart, int), t: int) -> Set<int> {
        set_int_range(0, 32 * self.many).filter(|k: int| self.takes(at, t, k))
    }

    /// Row `t`'s numbers are whole ones of 32 bits, name none of the entries from number `closed`
    /// on, and not more than the choice takes.
    #[verifier::opaque]
    pub open spec fn right(self, at: (RunStart, int), t: int, closed: int) -> bool {
        &&& forall|p: int|
            0 <= p < self.many ==> (#[trigger] at2(
                (self.words)(at.0),
                at.1,
                t,
                p,
            ) matches HloNum::Int(n) && 0 <= n < 0x1_0000_0000)
        &&& forall|k: int| closed <= k < 32 * self.many ==> !#[trigger] self.takes(at, t, k)
        &&& closed <= 32 * self.many && self.taken(at, t).len() <= self.most
    }
}

/// What the rows of a step ask, of their window and of entries.
pub ghost struct BlocksAsked {
    /// The window's part, with the queries and the sinks.
    pub near: WindowAsked,
    /// The entries' numbers, by the lines of their pool.
    pub entries: KeptLines,
    /// The step's tables of entries.
    pub far: spec_fn(RunStart, int) -> EntryCall,
    /// The entries that each row has taken; without them it reads all that are closed.
    pub taken: Option<Truths>,
}

impl BlocksAsked {
    /// Whether row `t` reads its closed entry `k`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn reads(self, at: (RunStart, int), t: int, k: int) -> bool {
        self.taken matches Some(x) ==> x.takes(at, t, k)
    }

    /// **What every row of request `r` in the step has taken is right**, for the rows of a group
    /// are read together.
    #[verifier::opaque]
    pub open spec fn choice_known(self, at: (RunStart, int), r: int) -> bool {
        self.taken matches Some(x) ==> forall|t: int| #[trigger]
            (self.near.calls)(at.0, at.1).is_row_of(t, r) ==> x.right(
                at,
                t,
                (self.far)(at.0, at.1).has(t),
            )
    }

    /// Number `e` of entry `k` of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn number(self, at: (RunStart, int), r: int, k: int, e: int) -> HloNum {
        (self.entries.number)(at.0, at.1, (self.far)(at.0, at.1).line(r, k), e)
    }

    /// That entry.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn entry(self, at: (RunStart, int), r: int, k: int) -> Tensor {
        Seq::new(self.near.width as nat, |e: int| real_of(self.number(at, r, k, e)))
    }

    /// The exponential of the score of `x`, a kept row or an entry, for head `h` of row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn pulls(self, at: (RunStart, int), (t, h): (int, int)) -> spec_fn(
        Tensor,
    ) -> real {
        |x: Tensor| exp(scores(self.near.asks(at, t, h), self.near.width as u64)(x))
    }

    /// **The sum of `f` over what row `t` of request `r` reads**: the kept rows of its window, and
    /// those of its closed entries that it reads.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn over(
        self,
        at: (RunStart, int),
        (t, r): (int, int),
        f: spec_fn(Tensor) -> real,
    ) -> real {
        let own = (self.near.calls)(at.0, at.1).position(t, r);
        sum_range(|j: int| f(self.near.row(at, r, j)), reads_from(own, self.near.window), own + 1)
            + sum_range(
            |k: int|
                if self.reads(at, t, k) {
                    f(self.entry(at, r, k))
                } else {
                    0real
                },
            0,
            (self.far)(at.0, at.1).has(t),
        )
    }

    /// **Number `e` of what head `h` of row `t` is to get.**
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn answer(self, at: (RunStart, int), (t, r, h): (int, int, int), e: int) -> real {
        let pulls = self.pulls(at, (t, h));
        self.over(at, (t, r), |x: Tensor| pulls(x) * x[e]) / (self.over(at, (t, r), pulls) + exp(
            real_of(sink_at((self.near.sink)(at.0), at.1, h)),
        ))
    }

    /// **The entries of request `r` are numbers**, as many as are closed at any row of it in the
    /// step.
    #[verifier::opaque]
    pub open spec fn entries_known(self, at: (RunStart, int), r: int) -> bool {
        forall|t: int, k: int, e: int|
            #![trigger (self.near.calls)(at.0, at.1).is_row_of(t, r), self.number(at, r, k, e)]
            (self.near.calls)(at.0, at.1).is_row_of(t, r) && 0 <= k < (self.far)(at.0, at.1).has(t)
                && 0 <= e < self.near.width ==> self.number(at, r, k, e) is Real
    }

    /// The step's tables are as a contract asks them, `live` rows being the step's.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn tables_hold(self, at: (RunStart, int), live: int) -> bool {
        &&& self.near.tables_hold(at, live)
        &&& (self.far)(at.0, at.1).right((self.near.calls)(at.0, at.1), live)
    }
}

/// **The attention of each live row over its window and its entries**: `out` is
/// `[rows, heads * width]`, a row's heads one behind the other.
#[verifier::opaque]
pub open spec fn attends_entries(a: BlocksAsked, out: HloMeaning) -> bool {
    let n = a.near;
    forall|at: (RunStart, int), live: int, t: int, r: int, i: int|
        #![trigger a.tables_hold(at, live), (n.calls)(at.0, at.1).is_row_of(t, r), at2(out(at.0), at.1, t, i)]
        at.0.exact && a.tables_hold(at, live) && (n.calls)(at.0, at.1).is_row_of(t, r)
            && n.row_known(at, t) && n.request_known(at, r) && a.entries_known(at, r)
            && a.choice_known(at, r) && 0 <= i < n.heads * n.width ==> at2(out(at.0), at.1, t, i)
            == HloNum::Real(a.answer(at, (t, r, i / n.width), i % n.width))
}

// ---------------------------------------------------------------- The operators' inputs
/// The window's part of an operator's words.
pub(crate) open spec fn near_words(w: Seq<nat>) -> Seq<nat> {
    seq![w[0], w[1], w[2], w[3], w[4], 0, 0, w[7]]
}

/// The inputs as if the entries were the rows of a window.
pub(crate) open spec fn entries_as_rows(ins: Seq<Seq<Tensor>>) -> Seq<Seq<Tensor>> {
    seq![ins[0], ins[1], ins[5], ins[6], ins[7]]
}

/// **The six lists make the kept rows and the entries that row `t` of request `r` reads**, the
/// oldest first.
#[verifier::opaque]
pub(crate) open spec fn all_lists_make(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
) -> bool {
    &&& w.len() == 8 && words_of_window(a.near, near_words(w)) && 1 <= w[5] && 8 <= ins.len()
    &&& lists_make(a.near, (near_words(w), ins.take(5)), at, (t, r))
    &&& ins[5].len() == (a.far)(at.0, at.1).has(t)
    &&& forall|k: int|
        0 <= k < ins[5].len() ==> #[trigger] kept_row(near_words(w), entries_as_rows(ins), 2, k)
            == a.entry(at, r, k)
}

/// A kept row of the window, and an entry, from the operator's own inputs.
proof fn lemma_same_rows(w: Seq<nat>, ins: Seq<Seq<Tensor>>, m: int)
    requires
        w.len() == 8 && 8 <= ins.len(),
    ensures
        kept_row(w, ins, 2, m) == kept_row(near_words(w), ins.take(5), 2, m),
        kept_row(w, ins, 5, m) == kept_row(near_words(w), entries_as_rows(ins), 2, m),
{
    let (v, near, far) = (near_words(w), ins.take(5), entries_as_rows(ins));
    assert(near[2] == ins[2] && near[3] == ins[3] && near[4] == ins[4]);
    assert(far[2] == ins[5] && far[3] == ins[6] && far[4] == ins[7]);
    assert(kept_row(w, ins, 2, m) =~= kept_row(v, near, 2, m));
    assert(kept_row(w, ins, 5, m) =~= kept_row(v, far, 2, m));
}

/// What the operator sums over its entries: by all of them, or by a choice of numbers.
spec fn entries_sum(w: Seq<nat>, ins: Seq<Seq<Tensor>>, f: spec_fn(Tensor) -> real) -> real {
    let entry = |j: int| f(kept_row(w, ins, 5, j));
    if w[5] == 0 {
        0real
    } else if w[6] == 0 {
        sum_range(entry, 0, ins[5].len() as int)
    } else {
        sum_range(
            |c: int|
                if c < ins[5].len() && 0 <= ins[8][0][c].floor() < ins[5].len() {
                    entry(ins[8][0][c].floor())
                } else {
                    0real
                },
            0,
            w[6] as int,
        )
    }
}

/// The operator's sum is that over the positions of the window, and that over its entries.
proof fn lemma_sum_in_two(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    f: spec_fn(Tensor) -> real,
)
    requires
        all_lists_make(a, (w, ins), at, (t, r)),
    ensures
        ({
            let own = (a.near.calls)(at.0, at.1).position(t, r);
            over_read(w, ins, f) == sum_range(
                |j: int| f(a.near.row(at, r, j)),
                reads_from(own, a.near.window),
                own + 1,
            ) + entries_sum(w, ins, f)
        }),
{
    reveal(all_lists_make);
    let (v, near) = (near_words(w), ins.take(5));
    let g = |j: int| f(a.near.row(at, r, j));
    lemma_over_window(a.near, (v, near), at, (t, r), (f, g));
    reveal(over_read);
    assert(near[2] == ins[2]);
    let n = ins[2].len() as int;
    let last = if n <= w[4] {
        n
    } else {
        w[4] as int
    };
    let (mine, theirs) = (|m: int| f(kept_row(w, ins, 2, m)), |m: int| f(kept_row(v, near, 2, m)));
    assert forall|m: int| n - last <= m < n implies #[trigger] mine(m) == theirs(m) by {
        lemma_same_rows(w, ins, m);
    }
    lemma_sum_range_ext(mine, theirs, n - last, n);
}

/// The sum over all entries, where a row reads each of its closed ones.
proof fn lemma_all_entries(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    f: spec_fn(Tensor) -> real,
)
    requires
        all_lists_make(a, (w, ins), at, (t, r)) && w[6] == 0,
        forall|k: int| 0 <= k < ins[5].len() ==> #[trigger] a.reads(at, t, k),
    ensures
        over_read(w, ins, f) == a.over(at, (t, r), f),
{
    lemma_sum_in_two(a, (w, ins), at, (t, r), f);
    reveal(all_lists_make);
    let (entry, told) = (
        |j: int| f(kept_row(w, ins, 5, j)),
        |k: int|
            if a.reads(at, t, k) {
                f(a.entry(at, r, k))
            } else {
                0real
            },
    );
    assert forall|k: int| 0 <= k < ins[5].len() implies #[trigger] entry(k) == told(k) by {
        lemma_same_rows(w, ins, k);
        assert(a.reads(at, t, k));
    }
    lemma_sum_range_ext(entry, told, 0, ins[5].len() as int);
}

/// The sum over the entries that a choice's truths take.
proof fn lemma_taken_entries(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    f: spec_fn(Tensor) -> real,
)
    requires
        all_lists_make(a, (w, ins), at, (t, r)) && ins.len() == 9 && 1 <= ins[8].len(),
        forall|k: int|
            0 <= k < ins[5].len() ==> #[trigger] a.reads(at, t, k) == is_taken_by(ins[8][0], k),
    ensures
        over_read(with_names(w, ins[5].len()), names_for(ins), f) == a.over(at, (t, r), f),
{
    let n = ins[5].len();
    let (v, named) = (with_names(w, n), names_for(ins));
    assert(named.take(5) =~= ins.take(5) && entries_as_rows(named) =~= entries_as_rows(ins)
        && near_words(v) =~= near_words(w) && named[5] == ins[5]);
    assert(all_lists_make(a, (v, named), at, (t, r))) by {
        reveal(all_lists_make);
    }
    lemma_sum_in_two(a, (v, named), at, (t, r), f);
    reveal(all_lists_make);
    let names = as_names(ins[8][0], n);
    assert(named[8][0] == names);
    let told = |k: int|
        if a.reads(at, t, k) {
            f(a.entry(at, r, k))
        } else {
            0real
        };
    if n == 0 {
        lemma_sum_range_empty(told, 0, 0);
        lemma_sum_range_empty(|j: int| f(kept_row(v, named, 5, j)), 0, 0);
    } else {
        let entry = |j: int| f(kept_row(v, named, 5, j));
        let chosen = |c: int|
            if c < named[5].len() && 0 <= named[8][0][c].floor() < named[5].len() {
                entry(named[8][0][c].floor())
            } else {
                0real
            };
        assert forall|c: int| 0 <= c < n implies #[trigger] chosen(c) == told(c) by {
            lemma_same_rows(v, named, c);
            assert(a.reads(at, t, c) == is_taken_by(ins[8][0], c));
            assert((c as real).floor() == c && (-1real).floor() == -1);
        }
        lemma_sum_range_ext(chosen, told, 0, n as int);
    }
}

/// **The number of `coral/attend-blocks` with entries is the one that is told**, where a row reads
/// all of its closed entries.
pub(crate) proof fn lemma_all_answer(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    i: int,
)
    requires
        all_lists_make(a, (w, ins), at, (t, r)) && w[6] == 0,
        forall|k: int| 0 <= k < ins[5].len() ==> #[trigger] a.reads(at, t, k),
        0 <= i < a.near.heads * a.near.width,
    ensures
        <AttendBlocks as Meaning>::at(w, ins, i) == a.answer(
            at,
            (t, r, i / a.near.width),
            i % a.near.width,
        ),
{
    let (q, one, all) = lemma_asked_head(a, (w, ins), at, (t, r), i);
    lemma_all_entries(a, (w, ins), at, (t, r), one);
    lemma_all_entries(a, (w, ins), at, (t, r), all);
}

/// **The number of `coral/attend-taken-blocks` is the one that is told**, where a row reads the
/// closed entries whose truths are set.
pub(crate) proof fn lemma_taken_answer(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    i: int,
)
    requires
        all_lists_make(a, (w, ins), at, (t, r)) && ins.len() == 9 && 1 <= ins[8].len(),
        forall|k: int|
            0 <= k < ins[5].len() ==> #[trigger] a.reads(at, t, k) == is_taken_by(ins[8][0], k),
        0 <= i < a.near.heads * a.near.width,
    ensures
        <AttendTakenBlocks as Meaning>::at(w, ins, i) == a.answer(
            at,
            (t, r, i / a.near.width),
            i % a.near.width,
        ),
{
    let (q, one, all) = lemma_asked_head(a, (w, ins), at, (t, r), i);
    lemma_taken_entries(a, (w, ins), at, (t, r), one);
    lemma_taken_entries(a, (w, ins), at, (t, r), all);
    assert(names_for(ins)[0] == ins[0] && names_for(ins)[1] == ins[1]);
}

/// The head of number `i`: its query and its sink are those that are told of, and what the operator
/// sums over its rows is what the statement sums.
proof fn lemma_asked_head(
    a: BlocksAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    i: int,
) -> (of: (Tensor, spec_fn(Tensor) -> real, spec_fn(Tensor) -> real))
    requires
        all_lists_make(a, (w, ins), at, (t, r)),
        0 <= i < a.near.heads * a.near.width,
    ensures
        ({
            let (h, e) = (i / a.near.width, i % a.near.width);
            let (q, one, all) = of;
            &&& w[1] == a.near.width && q == row(ins[0][0], w[1], h as nat)
            &&& ins[1][0][h] == real_of(sink_at((a.near.sink)(at.0), at.1, h))
            &&& one == (|x: Tensor| pull(q, x, w[1]) * x[e])
            &&& all == (|x: Tensor| pull(q, x, w[1]))
            &&& all == a.pulls(at, (t, h))
            &&& one == (|x: Tensor| a.pulls(at, (t, h))(x) * x[e])
        }),
{
    let n = a.near;
    let (h, e) = (i / n.width, i % n.width);
    reveal(all_lists_make);
    assert(0 <= h < n.heads && 0 <= e < n.width) by {
        crate::proofs::last_rows::lemma_on_its_page(i, n.heads, n.width);
    }
    let q = row(ins[0][0], w[1], h as nat);
    let near = ins.take(5);
    assert(near[0] == ins[0] && near[1] == ins[1] && near_words(w)[1] == w[1]);
    lemma_head_asked(n, (near_words(w), near), at, (t, r), h as nat);
    let (one, all) = (|x: Tensor| pull(q, x, w[1]) * x[e], |x: Tensor| pull(q, x, w[1]));
    let pulls = a.pulls(at, (t, h));
    assert forall|x: Tensor| #[trigger] pull(q, x, w[1]) == pulls(x) by {}
    assert(all =~= pulls);
    assert(one =~= (|x: Tensor| pulls(x) * x[e]));
    (q, one, all)
}

} // verus!
