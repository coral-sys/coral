//! **The block table as the engine keeps it** ([`BlockTable`]): the words that the GPUs hold, row
//! by row, and whether they hold them yet. Batched request `s` finds its pages in row `s` of the
//! table.
//!
//! A record's pages change the table in two steps. `BlockTable::plan_change` only looks: it says
//! what the words would be and which runs bring the GPUs there. The words become the table's own
//! when all the records that carry them were submitted (`TablesInFlight::settle`). A step that is
//! refused between the two leaves no trace: the next look finds the same changes again, because it
//! compares with what was sent and not with what was asked.
//!
//! **A batched request whose list did not change is not looked at.** The table keeps for each of
//! its rows the number of the list that stands there (`BatchPages::marks`), and a batched request
//! that comes with the same number has the same pages (`marks_agree`). So a step costs one
//! comparison for each batched request, and one for each page of those whose list changed. **A row
//! that a step does not use keeps its list and its number**, since nothing is written over it: 32
//! batched requests, then one, then the 32 again look at no old page of those that rested.
#[cfg(verus_keep_ghost)]
use super::table_runs::{rows_in_order, runs_apart, slot_rows};
#[cfg(verus_keep_ghost)]
use super::device_table::{TableUpdate, holds_words, of_table, run_right, update_of};
use super::device_table::TableRun;
#[cfg(verus_keep_ghost)]
use super::record_cells::{
    lemma_vouchers_agree, lists_vouched, marks_agree, same_voucher, vouchers_joined,
};
use super::record_cells::{voucher_again, ListAt, MovedList, ListVoucher, ListsInTable, BatchPages};
use super::table_runs::build_runs_to_send;
use coral_collections::lent::LentLists;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;
use vstd::slice::slice_subrange;

mod rows;
mod front;

use rows::same_words;
use coral_plan_input_tables::word::put_word;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use rows::{
    lemma_below_put, lemma_had_next, lemma_next_patch, lemma_one_more, lemma_one_number,
    lemma_others_rest, lemma_patched, lemma_put_outside, lemma_renumbered, lemma_row_below,
    lemma_row_noted, lemma_row_put, lemma_rows_kept, lemma_run_inside, lemma_run_right,
    lemma_runs_sent, lemma_stands_after, lemma_vouched_after, lemma_word_put, lemma_word_room,
    lemma_zeros,
};
#[cfg(verus_keep_ghost)]
pub(super) use rows::lemma_patched_fills;

verus! {

/// The block table: its words, and the same words as the bytes that a record sends.
pub struct BlockTable {
    words: Vec<u32>,
    bytes: Vec<u8>,
    rows: usize,
    width: usize,
    pool: u32,
    held: bool,
    /// How many entries of each table row the last submitted step uses. What stands after them is
    /// older, and may be another request's page.
    used: Vec<usize>,
    /// For each row of the table the number of the list that stands there, whichever step sent it,
    /// and how many pages the list has. Number 0: the list has none.
    marks: Vec<ListAt>,
    /// What the numbers stand for.
    voucher: Tracked<Option<ListVoucher>>,
    /// The lists that stand in the table's rows.
    standing_lists: Ghost<ListsInTable>,
    /// For each batched request of the last submitted step the entry from which its pages stand
    /// nowhere else among those of the step (`pages_lone`).
    own: Vec<usize>,
    /// For each batched request of the last submitted step how many pages of its request stand
    /// before the first entry of its row: those that had left it when the step was made.
    gone: Vec<u32>,
}

/// What a step does to the table: the words that change, each with its place, in the order of the
/// table, and the runs that bring the GPUs' copies up to date.
pub struct TableNext {
    pub(super) changes: Vec<(usize, u32)>,
    pub(super) runs_to_send: Vec<TableRun>,
    /// How many pages each batched request of the step has.
    pub(super) used: Vec<usize>,
    /// The rows of the table that get another list, or a longer or shorter one, each with that
    /// list's number and length. It is empty if nothing moved.
    pub(super) marks: Vec<MovedList>,
    pub(super) voucher: Tracked<Option<ListVoucher>>,
    /// The place in each batched request's list from which its pages are its own alone.
    pub(super) own: Vec<usize>,
    /// How many pages each batched request's list leaves out in front.
    pub(super) gone: Vec<u32>,
}

/// How many pages each batched request of `pages` has.
// verus-lint: allow(no-new-open-spec): one length a row
pub open spec fn counts_of(pages: LentLists<u32>) -> Seq<usize> {
    Seq::new(pages@.len(), |s: int| pages@[s].len() as usize)
}

/// `counts_of`, read off the lists.
fn count_listed_pages(pages: &LentLists<'_, u32>) -> (r: Vec<usize>)
    ensures
        r@ == counts_of(*pages),
        forall|s: int| 0 <= s < pages@.len() ==> #[trigger] r@[s] == pages@[s].len(),
{
    let mut r: Vec<usize> = Vec::with_capacity(pages.lists());
    let mut s: usize = 0;
    while s < pages.lists()
        invariant
            s <= pages@.len() && r@.len() == s && forall|k: int|
                0 <= k < s ==> #[trigger] r@[k] == pages@[k].len(),
        decreases pages@.len() - s,
    {
        let n = pages.list(s).len();
        r.push(n);
        s += 1;
    }
    assert(r@ =~= counts_of(*pages));
    r
}

/// The numbers and lengths of `rows` rows in which no list stands.
fn no_lists(rows: usize) -> (r: Vec<ListAt>)
    ensures
        r@.len() == rows && forall|s: int| 0 <= s < rows ==> #[trigger] r@[s] == (0u64, 0usize),
{
    let mut r: Vec<ListAt> = Vec::with_capacity(rows);
    while r.len() < rows
        invariant
            r@.len() <= rows && forall|s: int|
                0 <= s < r@.len() ==> #[trigger] r@[s] == (0u64, 0usize),
        decreases rows - r@.len(),
    {
        r.push((0, 0));
    }
    r
}

/// What a record's pages do to the table: the words that change, the rows that have such a word,
/// and the rows whose list has another number or length.
type Changed = (Vec<(usize, u32)>, Vec<usize>, Vec<MovedList>);

/// `words` with the changes `c` made.
#[verifier::opaque]
pub open spec fn patched(words: Seq<u32>, c: Seq<(usize, u32)>) -> Seq<u32>
    decreases c.len(),
{
    if c.len() == 0 {
        words
    } else {
        patched(words, c.drop_last()).update(c.last().0 as int, c.last().1)
    }
}

/// The changes `c` are of a table of `len` words, in order, and each puts a page of a pool of
/// `pool` there.
#[verifier::opaque]
pub open spec fn changes_ok(c: Seq<(usize, u32)>, len: int, pool: int) -> bool {
    &&& forall|k: int| 0 <= k < c.len() ==> (#[trigger] c[k]).0 < len && c[k].1 < pool
    &&& forall|k: int, l: int| 0 <= k < l < c.len() ==> (#[trigger] c[k]).0 < (#[trigger] c[l]).0
}

/// Each word is a page of a pool of `pool` pages.
#[verifier::opaque]
pub open spec fn words_below(words: Seq<u32>, pool: int) -> bool {
    forall|i: int| 0 <= i < words.len() ==> #[trigger] words[i] < pool
}

/// Every page of `pages` is in the table `words`, whose rows have `width` entries: page `j` of
/// batched request `s` is entry `j` of row `s`.
// verus-lint: allow(no-new-open-spec): the opaque sentence for all the rows
pub open spec fn pages_there(words: Seq<u32>, width: int, pages: LentLists<u32>) -> bool {
    pages_in_table_below(words, width, pages, pages@.len() as int)
}

/// The pages of the first `n` rows are in the table.
#[verifier::opaque]
pub open spec fn pages_in_table_below(
    words: Seq<u32>,
    width: int,
    pages: LentLists<u32>,
    n: int,
) -> bool {
    forall|s: int, j: int|
        0 <= s < n && 0 <= j < pages@[s].len() ==> #[trigger] page_at(words, width, pages, s, j)
}

/// The list `list` stands at the beginning of row `s`.
#[verifier::opaque]
spec fn list_stands(words: Seq<u32>, width: int, s: int, list: Seq<u32>) -> bool {
    list.len() <= width && forall|j: int|
        0 <= j < list.len() ==> words[width * s + j] == #[trigger] list[j]
}

/// The step with the pages `pages` has some in row `s`.
// verus-lint: allow(no-new-open-spec): which rows a step writes, said once
pub open spec fn has_row(pages: LentLists<u32>, s: int) -> bool {
    0 <= s < pages@.len() && pages@[s].len() > 0
}

/// **A row that the step does not have is as it was**: `b` is `a` in every row without pages of
/// `pages`.
#[verifier::opaque]
pub open spec fn other_table_rows_unchanged(
    a: Seq<u32>,
    b: Seq<u32>,
    width: int,
    pages: LentLists<u32>,
) -> bool {
    a.len() == b.len() && forall|s: int, j: int|
        0 <= s && 0 <= j < width && width * s + j < a.len() && !has_row(pages, s)
            ==> #[trigger] b[width * s + j] == a[width * s + j]
}

/// Each change lies in a row that the step has.
#[verifier::opaque]
spec fn changes_had(c: Seq<(usize, u32)>, width: int, pages: LentLists<u32>) -> bool {
    forall|k: int| 0 <= k < c.len() ==> place_had(width, pages, (#[trigger] c[k]).0 as int)
}

/// Word `i` lies in such a row.
spec fn place_had(width: int, pages: LentLists<u32>, i: int) -> bool {
    exists|s: int| #[trigger] has_row(pages, s) && width * s <= i < width * s + width
}

/// Entry `j` of row `s`.
// verus-lint: allow(no-new-open-spec): the term that `pages_lone` is matched on
pub open spec fn entry_of(words: Seq<u32>, width: int, s: int, j: int) -> u32 {
    words[width * s + j]
}

/// **Each page of row `s` from entry `own[s]` on stands nowhere else in the rows of a step**, of
/// which row `x` has `used[x]` pages: in no other row, and not twice in its own.
#[verifier::opaque]
pub open spec fn pages_lone(
    words: Seq<u32>,
    width: int,
    used: Seq<usize>,
    own: Seq<usize>,
) -> bool {
    &&& own.len() == used.len()
    &&& forall|s: int, j: int, x: int, k: int|
        #![trigger entry_of(words, width, s, j), entry_of(words, width, x, k)]
        0 <= s < used.len() && own[s] <= j < used[s] && 0 <= x < used.len() && 0 <= k < used[x] && (
        s != x || j != k) ==> entry_of(words, width, s, j) != entry_of(words, width, x, k)
}

/// The lists that stand in the table are the step's, so what their owner says of them is true of
/// the table's words.
proof fn lemma_pages_lone(words: Seq<u32>, width: int, pages: BatchPages)
    requires
        pages_there(words, width, pages.units) && pages.lone(),
    ensures
        pages_lone(words, width, counts_of(pages.units), pages.owns()),
{
    reveal(pages_lone);
    reveal(pages_in_table_below);
    reveal(BatchPages::lone);
    let (used, own) = (counts_of(pages.units), pages.owns());
    assert forall|s: int, j: int, x: int, k: int|
        #![trigger entry_of(words, width, s, j), entry_of(words, width, x, k)]
        0 <= s < used.len() && own[s] <= j < used[s] && 0 <= x < used.len() && 0 <= k < used[x] && (
        s != x || j != k) implies entry_of(words, width, s, j) != entry_of(words, width, x, k) by {
        assert(page_at(words, width, pages.units, s, j) && page_at(
            words,
            width,
            pages.units,
            x,
            k,
        ));
        assert(pages.units@[s][j] != pages.units@[x][k]);
    }
}

/// Page `j` of batched request `s` is entry `j` of row `s`.
// verus-lint: allow(no-new-open-spec): one word's place and value
pub open spec fn page_at(
    words: Seq<u32>,
    width: int,
    pages: LentLists<u32>,
    s: int,
    j: int,
) -> bool {
    j < width && 0 <= width * s + j < words.len() && words[width * s + j] == pages@[s][j]
}

impl BlockTable {
    /// The words that the last submitted update left on the GPUs, once `held`.
    pub closed spec fn words(self) -> Seq<u32> {
        self.words@
    }

    /// The entries of a row.
    pub closed spec fn width(self) -> int {
        self.width as int
    }

    /// The rows.
    pub closed spec fn rows(self) -> int {
        self.rows as int
    }

    /// The pages of the pool.
    pub closed spec fn pool(self) -> int {
        self.pool as int
    }

    /// The GPUs hold the words: an update was submitted.
    pub closed spec fn held(self) -> bool {
        self.held
    }

    /// How many entries of each table row are pages of the last submitted step. The entries after
    /// them are of older steps, maybe of another request.
    pub closed spec fn used(self) -> Seq<usize> {
        self.used@
    }

    /// For each batched request of the last submitted step the entry from which its pages are its
    /// own alone.
    pub closed spec fn own(self) -> Seq<usize> {
        self.own@
    }

    /// **How many pages of its request each batched request of the last submitted step had given
    /// back when that step was made**: entry `j` of its row is page `gone()[s] + j` of the request.
    /// A request may have given back more since. That changes no word of the table, so whoever
    /// reads the table counts by this number.
    pub closed spec fn gone(self) -> Seq<u32> {
        self.gone@
    }

    /// **After a step the noted list of each row stands in it**, whichever step brought it, and the
    /// pages that a batched request of the last step has alone stand nowhere else among that
    /// step's. Before the first step no row has a number.
    pub closed spec fn stands(self) -> bool {
        &&& self.held ==> pages_lone(self.words@, self.width as int, self.used@, self.own@)
        &&& self.marks@.len() == self.rows
        &&& self.held ==> forall|s: int|
            0 <= s < self.rows ==> list_stands(
                self.words@,
                self.width as int,
                s,
                #[trigger] self.standing_lists@.get(s),
            ) && self.marks@[s].1 == self.standing_lists@.get(s).len()
        &&& !self.held ==> forall|s: int|
            0 <= s < self.rows ==> #[trigger] self.marks@[s] == (0u64, 0usize)
    }

    /// **The issuer `id` gave the number of each list that stands in the table.**
    pub closed spec fn vouched(self, id: Loc) -> bool {
        self.held ==> lists_vouched(self.marks@, self.standing_lists@, self.voucher@, id)
    }

    /// **One issuer gave the numbers in the table and those of `pages`**, so the same number stands
    /// for the same list; and each page that `pages` says is a request's own is listed nowhere else
    /// (`BatchPages::lone`).
    #[verifier::opaque]
    pub open spec fn goes_with(self, pages: BatchPages) -> bool {
        pages.lone() && (self.held() ==> exists|id: Loc| #[trigger]
            self.vouched(id) && pages.vouched(id))
    }

    /// If a batched request comes with the number of the list that stands in its row, the two lists
    /// agree as far as both go.
    spec fn same_there(self, pages: BatchPages) -> bool {
        self.held ==> marks_agree(self.marks@, self.standing_lists@, pages)
    }

    proof fn lemma_goes(
        self,
        pages: BatchPages,
        tracked had: &Option<ListVoucher>,
        tracked has: &Option<ListVoucher>,
    )
        requires
            self.goes_with(pages) && *had == self.voucher@ && *has == pages.voucher@,
        ensures
            self.same_there(pages),
    {
        reveal(BlockTable::goes_with);
        if self.held {
            let id = choose|id: Loc| #[trigger] self.vouched(id) && pages.vouched(id);
            lemma_vouchers_agree(self.marks@, self.standing_lists@, pages, had, has, id);
        }
    }

    /// A table that no GPU holds stands trivially.
    pub proof fn lemma_unsent(self)
        requires
            self.wf() && !self.held(),
        ensures
            self.stands(),
    {
        reveal(BlockTable::wf);
    }

    /// A table that no GPU holds has no numbers to vouch for.
    pub proof fn lemma_unsent_vouched(self, id: Loc)
        requires
            !self.held(),
        ensures
            self.vouched(id),
    {
    }

    /// `used` of row `s`; 0 for a row that the last step did not have.
    pub fn used_of(&self, s: usize) -> (n: usize)
        ensures
            n == if s < self.used().len() {
                self.used()[s as int]
            } else {
                0
            },
    {
        if s < self.used.len() {
            self.used[s]
        } else {
            0
        }
    }

    /// `gone` of row `s`; 0 for a row that the last step did not have.
    pub fn gone_of(&self, s: usize) -> (n: u32)
        ensures
            n == if s < self.gone().len() {
                self.gone()[s as int]
            } else {
                0
            },
    {
        if s < self.gone.len() {
            self.gone[s]
        } else {
            0
        }
    }

    /// `own` of row `s`; 0 for a row that the last step did not have.
    pub(super) fn exclusive_from_at(&self, s: usize) -> (n: usize)
        ensures
            s < self.own().len() ==> n == self.own()[s as int],
    {
        if s < self.own.len() {
            self.own[s]
        } else {
            0
        }
    }

    /// `pages_lone` of the words that the GPUs have.
    pub(super) proof fn lemma_lone(self)
        requires
            self.stands() && self.held(),
        ensures
            pages_lone(self.words(), self.width(), self.used(), self.own()),
    {
    }

    /// Entry `j` of row `s`, as the last submitted update left it. `None`: the table has no such
    /// entry.
    pub fn entry(&self, s: usize, j: usize) -> (r: Option<u32>)
        ensures
            r matches Some(u) ==> j < self.width() && self.width() * s + j < self.words().len() && u
                == self.words()[self.width() * s + j],
    {
        let i = self.width.checked_mul(s)?.checked_add(j)?;
        if j < self.width && i < self.words.len() {
            Some(self.words[i])
        } else {
            None
        }
    }

    /// Whether an update was submitted.
    pub(super) fn is_sent(&self) -> (b: bool)
        ensures
            b == self.held(),
    {
        self.held
    }

    /// The bytes are the words', and each word is a page of the pool. Each row has a place for its
    /// list's number, and of a table that no GPU holds no row has one.
    #[verifier::opaque]
    pub closed spec fn wf(self) -> bool {
        &&& holds_words(self.bytes@, 0, self.words@.len() as int, self.words@)
        &&& self.words@.len() == self.width * self.rows && 0 < self.rows
        &&& 0 < self.width && self.pool <= 0x8000_0000 && 4 * self.words@.len() <= usize::MAX
        &&& 0 < self.pool && words_below(self.words@, self.pool as int)
        &&& self.marks@.len() == self.rows
        &&& !self.held ==> forall|s: int|
            0 <= s < self.rows ==> #[trigger] self.marks@[s] == (0u64, 0usize)
    }

    /// The rows, and the entries of one.
    pub fn size(&self) -> (r: (usize, usize))
        requires
            self.wf(),
        ensures
            0 < r.0 == self.rows() && 0 < r.1 == self.width(),
    {
        proof {
            reveal(BlockTable::wf);
        }
        (self.rows, self.width)
    }

    /// The words, row by row.
    pub(super) fn entries(&self) -> (r: &[u32])
        requires
            self.wf(),
        ensures
            r@ == self.words() && r@.len() == self.width() * self.rows(),
    {
        proof {
            self.lemma_words();
        }
        self.words.as_slice()
    }

    /// The table has the words of its rows.
    pub(super) proof fn lemma_words(self)
        requires
            self.wf(),
        ensures
            self.words().len() == self.width() * self.rows(),
    {
        reveal(BlockTable::wf);
    }

    /// The pages of the pool.
    pub fn pages(&self) -> (r: u32)
        requires
            self.wf(),
        ensures
            0 < r && r == self.pool(),
    {
        proof {
            reveal(BlockTable::wf);
        }
        self.pool
    }

    /// A table of `rows` rows of `width` entries, for a pool of `pool` pages. No GPU holds it yet,
    /// so the first step sends all of it. `None`: a number is 0 or too large.
    pub fn open(pool: u32, rows: usize, width: usize) -> (t: Option<BlockTable>)
        ensures
            t matches Some(t) ==> t.wf() && !t.held() && t.width() == width && t.rows() == rows,
            t matches Some(t) ==> t.pool() == pool,
    {
        if pool == 0 || pool > 0x8000_0000 || rows == 0 || width == 0 {
            return None;
        }
        let n = rows.checked_mul(width)?;
        if n > usize::MAX / 4 {
            return None;
        }
        proof {
            lemma_mul_is_commutative(rows as int, width as int);
        }
        let words = vec![0u32; n];
        let bytes = vec![0u8; 4 * n];
        proof {
            reveal(BlockTable::wf);
            lemma_zeros(bytes@, words@);
            reveal(words_below);
        }
        Some(
            BlockTable {
                words,
                bytes,
                rows,
                width,
                pool,
                held: false,
                used: Vec::new(),
                marks: no_lists(rows),
                voucher: Tracked(None),
                standing_lists: Ghost(ListsInTable { of: |s: int| Seq::empty() }),
                own: Vec::new(),
                gone: Vec::new(),
            },
        )
    }

    /// **The table after one step whose batched request `s` has the pages `lists[s]`, those from
    /// place `own[s]` on alone.** It is for callers that check a pass without a session, as the
    /// tests of the plans do. `None`: there is no such table, the lists do not fit it, or a page
    /// that is said to be a batched request's own also stands at another place.
    pub fn after_step(
        pool: u32,
        rows: usize,
        width: usize,
        lists: &[&[u32]],
        own: Vec<usize>,
    ) -> (t: Option<BlockTable>)
        ensures
            t matches Some(t) ==> t.wf() && t.stands() && t.held(),
    {
        let mut units = LentLists::with_capacity(lists.len());
        let mut s: usize = 0;
        while s < lists.len()
            decreases lists@.len() - s,
        {
            units.push_list(lists[s]);
            s += 1;
        }
        let mut pages = BatchPages::whole(units);
        pages.own = own;
        if !pages.check_own_pages_unshared() {
            return None;
        }
        let mut t = Self::open(pool, rows, width)?;
        proof {
            t.lemma_unsent();
            reveal(BlockTable::goes_with);
        }
        let n = match t.plan_change(0, &pages) {
            Ok(n) => n,
            Err(_) => return None,
        };
        t.submitted(&n.changes, (n.used, n.own, n.gone, &n.marks), n.voucher, Ghost(pages));
        Some(t)
    }

    /// The words that a record's pages change, in order, the rows that have such a word, and the
    /// rows whose list has another number or length. If a row already has the list, only the pages
    /// after the noted end are looked at (`front`), and none if the list did not grow. `Err`: the
    /// batched request whose pages do not fit: it is past the last row, has more pages than a row
    /// has room for, or names a page that is not in the pool.
    fn changes(&self, given: &BatchPages<'_>) -> (r: Result<Changed, usize>)
        requires
            self.wf() && self.stands() && self.same_there(*given),
        ensures
            r matches Ok((c, rows, moved)) ==> {
                &&& self.numbers_right(moved@, *given)
                &&& given.units@.len() <= self.rows() && other_table_rows_unchanged(
                    self.words(),
                    patched(self.words(), c@),
                    self.width(),
                    given.units,
                )
                &&& changes_ok(c@, self.words().len() as int, self.pool())
                &&& pages_there(patched(self.words(), c@), self.width(), given.units)
                &&& rows_in_order(rows@, self.rows()) && changes_in(c@, rows@, self.width())
                &&& rows@.len() == 0 ==> c@.len() == 0
            },
    {
        let pages = &given.units;
        let len = self.words.len();
        let mut out: Vec<(usize, u32)> = Vec::new();
        let mut rows: Vec<usize> = Vec::new();
        let mut moved: Vec<MovedList> = Vec::new();
        let mut s: usize = 0;
        // The first word of row `s`.
        let mut at: usize = 0;
        proof {
            reveal(BlockTable::wf);
            reveal(changes_ok);
            reveal(pages_in_table_below);
            reveal(rows_in_order);
            reveal(changes_in);
            reveal(changes_had);
            reveal(rows_within);
            reveal(renumbered);
            lemma_mul_basics(self.width());
        }
        proof {
            lemma_one_more(self.words(), Seq::empty(), 0, 0);
            assert(out@ =~= Seq::empty());
            assert(renumbered(self.marks@, moved@) =~= list_numbers_set_below(
                self.marks@,
                *given,
                0,
            ));
        }
        while s < pages.lists()
            invariant
                self.wf() && self.stands() && self.same_there(*given) && *pages == given.units,
                s <= pages@.len() && s <= self.rows() && changes_had(out@, self.width(), *pages),
                rows_within(moved@, self.marks@.len() as int) && renumbered(self.marks@, moved@)
                    == list_numbers_set_below(self.marks@, *given, s as int),
                at == self.width() * s && at <= len == self.words().len(),
                changes_ok(out@, len as int, self.pool()),
                forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k]).0 < at,
                rows_in_order(rows@, self.rows()) && changes_in(out@, rows@, self.width()),
                forall|k: int| 0 <= k < rows@.len() ==> #[trigger] rows@[k] < s,
                rows@.len() == 0 ==> out@.len() == 0,
                pages_in_table_below(patched(self.words(), out@), self.width(), *pages, s as int),
            decreases pages@.len() - s,
        {
            if len - at < self.width {
                return Err(s);
            }
            proof {
                reveal(BlockTable::wf);
                lemma_mul_is_distributive_add(self.width(), s as int, 1);
                lemma_row_below(self, s as int);
            }
            let row = pages.list(s);
            let k = if s < given.marks.len() {
                given.marks[s]
            } else {
                0
            };
            let (was, has) = (self.marks[s], row.len());
            // The list that stands there, with the same number of pages. This is the case for most
            // rows of most steps.
            if k != 0 && was.0 == k && was.1 == has {
                proof {
                    self.lemma_row_rests(*given, s as int, out@);
                    assert(list_numbers_set_below(self.marks@, *given, s + 1)
                        =~= list_numbers_set_below(self.marks@, *given, s as int));
                }
            } else {
                let front = self.front(given, s);
                let ghost (had, noted) = ((out@, rows@), moved@);
                let n = out.len();
                if has > 0 && (was.0 != k || was.1 != has) {
                    moved.push((s, (k, has)));
                }
                proof {
                    lemma_renumbered(self.marks@, noted, moved@, *given, s as int);
                }
                if has > self.width || !self.row_changes(
                    &mut out,
                    (s, at),
                    (row, front),
                    Ghost(*pages),
                ) {
                    return Err(s);
                }
                proof {
                    lemma_had_next(had.0, out@, self.width(), *pages, s as int);
                }
                if out.len() > n {
                    rows.push(s);
                    proof {
                        lemma_row_noted(had, (out@, rows@), s, (self.width(), self.rows()));
                    }
                } else {
                    assert(out@ =~= had.0);
                }
            }
            at += self.width;
            s += 1;
        }
        proof {
            lemma_others_rest(self.words(), out@, self.width(), *pages);
            assert(list_numbers_set_below(self.marks@, *given, s as int) =~= Seq::new(
                self.marks@.len(),
                |x: int| mark_after(self.marks@, *given, x),
            ));
        }
        Ok((out, rows, moved))
    }

    /// Adds the words that batched request `on.0`'s pages `of.0` change, in the row of the table
    /// that begins at word `on.1`, where the first `of.1` of them stand already. `false`: one is no
    /// page of the pool.
    fn row_changes(
        &self,
        out: &mut Vec<(usize, u32)>,
        on: (usize, usize),
        of: (&[u32], usize),
        pages: Ghost<LentLists<'_, u32>>,
    ) -> (ok: bool)
        requires
            self.wf(),
            on.0 < pages@@.len() && pages@@[on.0 as int] == of.0@ && of.0@.len() <= self.width(),
            of.1 <= of.0@.len() && forall|k: int|
                0 <= k < of.1 ==> self.words()[on.1 + k] == #[trigger] of.0@[k],
            on.1 == self.width() * on.0 && on.1 + self.width() <= self.words().len(),
            changes_ok(old(out)@, self.words().len() as int, self.pool()),
            forall|k: int| 0 <= k < old(out)@.len() ==> (#[trigger] old(out)@[k]).0 < on.1,
            pages_in_table_below(
                patched(self.words(), old(out)@),
                self.width(),
                pages@,
                on.0 as int,
            ),
        ensures
            ok ==> {
                &&& old(out)@.is_prefix_of(final(out)@)
                &&& forall|k: int|
                    old(out)@.len() <= k < final(out)@.len() ==> on.1 <= (
                    #[trigger] final(out)@[k]).0
                &&& changes_ok(final(out)@, self.words().len() as int, self.pool())
                &&& forall|k: int|
                    0 <= k < final(out)@.len() ==> (#[trigger] final(out)@[k]).0 < on.1
                        + self.width()
                &&& pages_in_table_below(
                    patched(self.words(), final(out)@),
                    self.width(),
                    pages@,
                    on.0 + 1,
                )
                &&& of.0@.len() == 0 ==> final(out)@ == old(out)@
            },
    {
        let ((s, at), (row, front)) = (on, of);
        let n = self.words.len();
        let ghost o = out@;
        // Another list stood there, or none is known to. The first pages may still be the same, so
        // each is compared.
        let mut j = if front > 0 {
            front
        } else {
            self.same_start(at, row)
        };
        proof {
            assert forall|k: int| 0 <= k < j implies patched(self.words(), out@)[at + k]
                == #[trigger] row@[k] by {
                lemma_patched(self.words(), out@, at + k);
                assert(self.words()[at + k] == row@[k]);
            }
        }
        while j < row.len()
            invariant
                self.wf(),
                j <= row@.len() <= self.width(),
                s < pages@@.len() && pages@@[s as int] == row@,
                at == self.width() * s && at + self.width() <= n == self.words().len(),
                changes_ok(out@, n as int, self.pool()),
                o.is_prefix_of(out@),
                forall|k: int| o.len() <= k < out@.len() ==> at <= (#[trigger] out@[k]).0,
                forall|k: int| 0 <= k < out@.len() ==> (#[trigger] out@[k]).0 < at + j,
                pages_in_table_below(patched(self.words(), out@), self.width(), pages@, s as int),
                forall|k: int|
                    0 <= k < j ==> patched(self.words(), out@)[at + k] == #[trigger] row@[k],
                row@.len() == 0 ==> out@ == o,
            decreases row@.len() - j,
        {
            let u = row[j];
            if u >= self.pool {
                return false;
            }
            let ghost had = out@;
            proof {
                lemma_patched(self.words(), had, at + j);
            }
            if self.words[at + j] != u {
                out.push((at + j, u));
                proof {
                    reveal(changes_ok);
                    lemma_one_more(self.words(), had, (at + j) as usize, u);
                }
            }
            proof {
                lemma_rows_kept(
                    patched(self.words(), had),
                    patched(self.words(), out@),
                    self.width(),
                    pages@,
                    s as int,
                    j as int,
                );
            }
            j += 1;
        }
        proof {
            lemma_patched(self.words(), out@, at as int);
            lemma_row_put(patched(self.words(), out@), self.width(), pages@, s as int);
        }
        true
    }

    /// How many of `row`'s first pages equal the table's words from `at` on, counted in whole
    /// stretches. Most steps change no page of a row, or add one at its end.
    fn same_start(&self, at: usize, row: &[u32]) -> (j: usize)
        requires
            at + row@.len() <= self.words().len(),
        ensures
            j <= row@.len(),
            forall|k: int| 0 <= k < j ==> self.words()[at + k] == #[trigger] row@[k],
    {
        let len = self.words.len();
        let mut j: usize = 0;
        while j < row.len()
            invariant
                j <= row@.len(),
                at + row@.len() <= len == self.words().len(),
                forall|k: int| 0 <= k < j ==> self.words()[at + k] == #[trigger] row@[k],
            decreases row@.len() - j,
        {
            let left = row.len() - j;
            let n = if left < STRETCH {
                left
            } else {
                STRETCH
            };
            let (had, new) = (
                slice_subrange(self.words.as_slice(), at + j, at + j + n),
                slice_subrange(row, j, j + n),
            );
            if !same_words(had, new) {
                return j;
            }
            proof {
                assert forall|k: int| 0 <= k < j + n implies self.words()[at + k]
                    == #[trigger] row@[k] by {
                    if k >= j {
                        assert(had@[k - j] == new@[k - j]);
                    }
                }
            }
            j += n;
        }
        j
    }

    /// The rows `row .. row + rows` with the changes made, to be sent as a run of table `at`.
    fn run(&self, at: usize, on: (usize, usize), changes: &[(usize, u32)]) -> (w: TableRun)
        requires
            self.wf(),
            on.0 + on.1 <= self.rows(),
            changes_ok(changes@, self.words().len() as int, self.pool()),
        ensures
            w.spec_table() == at && w.spec_first_row() == on.0 && w.spec_row_count() == on.1
                && run_right(w, self.width(), patched(self.words(), changes@)),
    {
        proof {
            reveal(BlockTable::wf);
            reveal(holds_words);
            lemma_run_inside(self, on);
        }
        let (first, count) = (self.width * on.0, self.width * on.1);
        let part = slice_subrange(self.bytes.as_slice(), 4 * first, 4 * (first + count));
        let mut bytes: Vec<u8> = Vec::with_capacity(part.len());
        bytes.extend_from_slice(part);
        proof {
            assert(bytes@ =~= part@);
            lemma_run_right(self.bytes@, self.words@, first as int, count as int, bytes@);
            assert(changes@.take(0) =~= Seq::empty());
            lemma_one_more(self.words(), Seq::empty(), 0, 0);
        }
        let mut k: usize = 0;
        while k < changes.len()
            invariant
                self.wf(),
                k <= changes@.len(),
                first + count <= self.words().len() <= usize::MAX,
                changes_ok(changes@, self.words().len() as int, self.pool()),
                holds_words(
                    bytes@,
                    first as int,
                    count as int,
                    patched(self.words(), changes@.take(k as int)),
                ),
            decreases changes@.len() - k,
        {
            let (i, u) = changes[k];
            let ghost words = patched(self.words(), changes@.take(k as int));
            proof {
                lemma_next_patch(self, changes@, k as int);
            }
            if first <= i && i - first < count {
                let ghost before = bytes@;
                let ghost of = (first as int, count as int, words);
                proof {
                    lemma_word_room(bytes@, of, (i - first) as int);
                }
                let _ = bytes.len();
                put_word(bytes.as_mut_slice(), 4 * (i - first), WordKindData::I32, u as i64);
                proof {
                    lemma_word_put((before, bytes@), of, (i - first) as int, u);
                }
            } else {
                proof {
                    lemma_put_outside(bytes@, (first as int, count as int, words), i as int, u);
                }
            }
            k += 1;
        }
        proof {
            assert(changes@.take(k as int) =~= changes@);
        }
        TableRun::new(at, on.0, on.1, bytes)
    }

    /// **What brings the GPUs' copies up to a record's pages**, as a few runs of whole rows. It
    /// changes nothing in this table. A batched request without pages is not in the record, and its
    /// row is left alone. If the GPUs hold the table, the runs that contain every changed row are
    /// sent (`build_runs_to_send`), and none if no row changed. Otherwise the whole table is sent
    /// as one run. `at`: the table's number among the session's. `Err`: the batched request whose
    /// pages do not fit.
    pub(super) fn plan_change(&self, at: usize, pages: &BatchPages<'_>) -> (r: Result<
        TableNext,
        usize,
    >)
        requires
            self.wf() && self.stands() && self.goes_with(*pages),
        ensures
            r matches Ok(n) ==> {
                let after = patched(self.words(), n.changes@);
                &&& changes_ok(n.changes@, self.words().len() as int, self.pool())
                &&& update_of(
                    TableUpdate {
                        before: self.words(),
                        after,
                        width: self.width(),
                        held: self.held(),
                        sent: n.runs_to_send@,
                    },
                )
                &&& slots_fit(n.runs_to_send@, self.rows()) && of_table(n.runs_to_send@, at as int)
                &&& pages.units@.len() <= self.rows() && other_table_rows_unchanged(
                    self.words(),
                    after,
                    self.width(),
                    pages.units,
                )
                &&& pages_there(after, self.width(), pages.units) && n.used@ == counts_of(
                    pages.units,
                ) && self.numbers_right(n.marks@, *pages) && same_voucher(
                    n.voucher@,
                    pages.voucher@,
                )
                &&& n.own@ == pages.owns() && n.gone@ == pages.firsts() && pages.lone()
            },
    {
        proof {
            self.lemma_goes(*pages, self.voucher.borrow(), pages.voucher.borrow());
            assert(pages.lone()) by {
                reveal(BlockTable::goes_with);
            }
        }
        let (changes, rows, moved) = self.changes(pages)?;
        let runs = if self.held {
            build_runs_to_send(rows.as_slice(), self.rows)
        } else {
            self.whole()
        };
        let mut sent: Vec<TableRun> = Vec::with_capacity(runs.len());
        let mut k: usize = 0;
        while k < runs.len()
            invariant
                self.wf(),
                k <= runs@.len() && sent@.len() == k,
                forall|x: int| 0 <= x < k ==> (#[trigger] sent@[x]).spec_table() == at,
                runs_apart(runs@, self.rows()),
                changes_ok(changes@, self.words().len() as int, self.pool()),
                forall|x: int|
                    0 <= x < k ==> run_sends_rows(
                        #[trigger] sent@[x],
                        runs@[x],
                        self.width(),
                        patched(self.words(), changes@),
                    ),
            decreases runs@.len() - k,
        {
            proof {
                reveal(runs_apart);
                assert(runs@[k as int].0 + runs@[k as int].1 <= self.rows());
            }
            sent.push(self.run(at, runs[k], changes.as_slice()));
            k += 1;
        }
        proof {
            lemma_runs_sent(*self, changes@, rows@, runs@, sent@);
            reveal(of_table);
        }
        Ok(
            TableNext {
                changes,
                runs_to_send: sent,
                used: count_listed_pages(&pages.units),
                marks: moved,
                voucher: voucher_again(&pages.voucher),
                own: pages.collect_own_starts(),
                gone: pages.collect_firsts(),
            },
        )
    }

    /// The whole table as one run.
    fn whole(&self) -> (runs: Vec<(usize, usize)>)
        requires
            self.wf(),
        ensures
            runs@ == seq![(0usize, self.rows)] && runs_apart(runs@, self.rows()),
    {
        let runs = vec![(0, self.rows)];
        proof {
            reveal(BlockTable::wf);
            reveal(runs_apart);
            assert(runs@ =~= seq![(0usize, self.rows)]);
        }
        runs
    }

    /// Notes that the update with the changes `c` was submitted, by a step with the pages `pages`:
    /// from here on the table's words are the changed ones. `rows.0`: how many pages each batched
    /// request has. `rows.1`: the place from which they are its own alone. `rows.2`: how many pages
    /// its list leaves out in front. `rows.3`: the rows of the table that get another number or
    /// length. Every other row keeps the list that stands there, and its number.
    pub(super) fn submitted(
        &mut self,
        c: &[(usize, u32)],
        rows: (Vec<usize>, Vec<usize>, Vec<u32>, &[MovedList]),
        Tracked(voucher): Tracked<Option<ListVoucher>>,
        Ghost(pages): Ghost<BatchPages<'_>>,
    )
        requires
            old(self).wf() && old(self).stands(),
            changes_ok(c@, old(self).words().len() as int, old(self).pool()),
            pages.units@.len() <= old(self).rows() && other_table_rows_unchanged(
                old(self).words(),
                patched(old(self).words(), c@),
                old(self).width(),
                pages.units,
            ),
            pages_there(patched(old(self).words(), c@), old(self).width(), pages.units) && rows.0@
                == counts_of(pages.units) && old(self).numbers_right(rows.3@, pages)
                && same_voucher(voucher, pages.voucher@),
            rows.1@ == pages.owns() && rows.2@ == pages.firsts() && pages.lone(),
        ensures
            final(self).wf() && final(self).held() && final(self).width() == old(self).width()
                && final(self).rows() == old(self).rows(),
            final(self).words() == patched(old(self).words(), c@),
            final(self).pool() == old(self).pool() && final(self).used() == rows.0@
                && final(self).own() == rows.1@ && final(self).gone() == rows.2@
                && final(self).stands(),
            forall|id: Loc|
                old(self).vouched(id) && pages.vouched(id) ==> #[trigger] final(self).vouched(id),
    {
        let ghost o = *self;
        proof {
            assert(c@.take(0) =~= Seq::empty());
            lemma_one_more(o.words(), Seq::empty(), 0, 0);
        }
        let mut k: usize = 0;
        while k < c.len()
            invariant
                self.wf() && o.wf(),
                k <= c@.len(),
                self.width() == o.width() && self.pool() == o.pool() && self.rows() == o.rows(),
                self.marks == o.marks && self.voucher == o.voucher && self.standing_lists
                    == o.standing_lists && self.held == o.held,
                changes_ok(c@, o.words().len() as int, o.pool()),
                self.words() == patched(o.words(), c@.take(k as int)),
            decreases c@.len() - k,
        {
            let (i, u) = c[k];
            proof {
                reveal(BlockTable::wf);
                lemma_next_patch(&o, c@, k as int);
            }
            let ghost words = self.words@;
            let ghost before = self.bytes@;
            let ghost of = (0int, words.len() as int, words);
            proof {
                lemma_word_room(self.bytes@, of, i as int);
            }
            let _ = self.bytes.len();
            put_word(self.bytes.as_mut_slice(), 4 * i, WordKindData::I32, u as i64);
            proof {
                lemma_word_put((before, self.bytes@), of, i as int, u);
            }
            self.words.set(i, u);
            proof {
                lemma_below_put(words, self.pool(), i as int, u);
            }
            k += 1;
        }
        proof {
            reveal(BlockTable::wf);
            assert(c@.take(k as int) =~= c@);
        }
        self.renumber(rows.3);
        let had = voucher_again(&self.voucher);
        self.voucher = Tracked(
            vouchers_joined(
                had.get(),
                voucher,
                exists|s: int| 0 <= s < pages.units@.len() && #[trigger] pages.marked(s) is Some,
            ),
        );
        self.held = true;
        self.used = rows.0;
        self.own = rows.1;
        self.gone = rows.2;
        self.standing_lists = Ghost(stood_after(o, pages));
        proof {
            reveal(BlockTable::wf);
            assert(self.marks@ == Seq::new(
                o.marks@.len(),
                |s: int| mark_after(o.marks@, pages, s),
            ));
            lemma_pages_lone(self.words@, self.width as int, pages);
            lemma_stands_after(o, *self, c@, pages);
            assert forall|id: Loc|
                o.vouched(id) && pages.vouched(id) implies #[trigger] self.vouched(id) by {
                lemma_vouched_after(o, *self, had@, voucher, pages, id);
            }
        }
    }

    /// Gives the rows `moved` their new numbers, and changes nothing else.
    fn renumber(&mut self, moved: &[MovedList])
        requires
            rows_within(moved@, old(self).marks@.len() as int),
        ensures
            *final(self) == (BlockTable { marks: final(self).marks, ..*old(self) })
                && final(self).marks@ == renumbered(old(self).marks@, moved@),
    {
        let ghost o = *self;
        let mut m: usize = 0;
        proof {
            reveal(renumbered);
            assert(moved@.take(0) =~= Seq::empty());
        }
        while m < moved.len()
            invariant
                m <= moved@.len() && rows_within(moved@, o.marks@.len() as int),
                *self == (BlockTable { marks: self.marks, ..o }),
                self.marks@.len() == o.marks@.len() && self.marks@ == renumbered(
                    o.marks@,
                    moved@.take(m as int),
                ),
            decreases moved@.len() - m,
        {
            let (s, k) = moved[m];
            proof {
                reveal(rows_within);
                assert(moved@[m as int] == (s, k));
                assert(moved@.take(m + 1) =~= moved@.take(m as int).push((s, k)));
                lemma_one_number(o.marks@, moved@.take(m as int), (s, k));
            }
            self.marks.set(s, k);
            m += 1;
        }
        proof {
            assert(moved@.take(m as int) =~= moved@);
        }
    }

    /// **`moved` has every row whose list has another number or length after the step `pages`**:
    /// once these are set, the table's numbers are those of the lists that then stand there.
    pub(super) closed spec fn numbers_right(
        self,
        moved: Seq<MovedList>,
        pages: BatchPages,
    ) -> bool {
        &&& rows_within(moved, self.marks@.len() as int)
        &&& renumbered(self.marks@, moved) == Seq::new(
            self.marks@.len(),
            |s: int| mark_after(self.marks@, pages, s),
        )
    }
}

/// `marks` with the numbers `moved` set, one after another.
#[verifier::opaque]
spec fn renumbered(marks: Seq<ListAt>, moved: Seq<MovedList>) -> Seq<ListAt>
    decreases moved.len(),
{
    if moved.len() == 0 {
        marks
    } else {
        renumbered(marks, moved.drop_last()).update(moved.last().0 as int, moved.last().1)
    }
}

/// Each new number is for one of the first `n` rows.
#[verifier::opaque]
spec fn rows_within(moved: Seq<MovedList>, n: int) -> bool {
    forall|k: int| 0 <= k < moved.len() ==> (#[trigger] moved[k]).0 < n
}

/// The numbers after the step `pages` for the first `n` rows, and the old numbers for the others.
spec fn list_numbers_set_below(marks: Seq<ListAt>, pages: BatchPages, n: int) -> Seq<ListAt> {
    Seq::new(
        marks.len(),
        |s: int|
            if s < n {
                mark_after(marks, pages, s)
            } else {
                marks[s]
            },
    )
}

/// The number and length of the list in row `s` after the step `pages`: those of the step's list if
/// the step has the row, otherwise the old ones.
spec fn mark_after(marks: Seq<ListAt>, pages: BatchPages, s: int) -> ListAt {
    if !has_row(pages.units, s) {
        marks[s]
    } else {
        (
            if s < pages.marks@.len() {
                pages.marks@[s]
            } else {
                0
            },
            pages.units@[s].len() as usize,
        )
    }
}

/// The lists that stand in the table `o` after the step `pages`.
spec fn stood_after(o: BlockTable, pages: BatchPages) -> ListsInTable {
    ListsInTable {
        of: |s: int|
            if has_row(pages.units, s) {
                pages.units@[s]
            } else if o.held {
                o.standing_lists@.get(s)
            } else {
                Seq::empty()
            },
    }
}

/// How many words `same_start` compares together.
const STRETCH: usize = 64;

/// Every change lies in one of the rows.
#[verifier::opaque]
spec fn changes_in(c: Seq<(usize, u32)>, rows: Seq<usize>, width: int) -> bool {
    forall|k: int| 0 <= k < c.len() ==> place_in(rows, width, (#[trigger] c[k]).0 as int)
}

/// Word `i` lies in one of the rows.
spec fn place_in(rows: Seq<usize>, width: int, i: int) -> bool {
    exists|x: int|
        0 <= x < rows.len() && width * (#[trigger] rows[x]) <= i < width * rows[x] + width
}

/// `w` sends the run `r` of `words`.
spec fn run_sends_rows(w: TableRun, r: (usize, usize), width: int, words: Seq<u32>) -> bool {
    w.spec_first_row() == r.0 && w.spec_row_count() == r.1 && run_right(w, width, words)
}

/// Each run has a length that a staging slot for a table of `total` rows may have.
#[verifier::opaque]
pub open spec fn slots_fit(sent: Seq<TableRun>, total: int) -> bool {
    forall|x: int| 0 <= x < sent.len() ==> slot_rows((#[trigger] sent[x]).spec_row_count(), total)
}

} // verus!
#[cfg(test)]
mod tests;
