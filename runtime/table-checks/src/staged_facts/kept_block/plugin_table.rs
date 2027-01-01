//! **A plugin's own table in the kept block** ([`PluginBlockTable`]), found for a plan at its
//! startup. At each step the engine asks it for each word and writes every word of its columns,
//! before it writes its own tables.
//!
//! Its columns lie beside the engine's and in the block (`beside`), so the engine's tables still
//! end where they did, and its words stay when the engine writes its own (`lemma_held_stays`). What
//! a kernel's contract states of its words is judged on the finished block, as each fact that no
//! law gives (`ask_facts`).
use super::rows::BatchSource;
use super::block::BlockColumn;
#[cfg(verus_keep_ghost)]
use super::block::columns;
#[cfg(verus_keep_ghost)]
use super::writer::{lemma_beside_word, lemma_none_written, lemma_one_written};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_dataflow::block_table::{BlockTable, OwnSteps, OwnToken};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::block_table::table_written;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::only_columns;
use coral_plan_input_tables::column::{put, Column};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{
    apart, lemma_column_stays, lemma_only_next, lemma_only_same, only, word_of,
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::word::fits;
use coral_plan_ir::data::kind_width;
use coral_plan_input_tables::layout::columns_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::layout::laid_out;
use vstd::prelude::*;

verus! {

/// The name of the refusal of a plugin's table whose columns share a byte with the engine's
/// tables or with each other.
pub const PLUGIN_APART: &str =
    "a column of a plugin's table shares a byte with a table of the engine's or with another column";

/// The name of the refusal of a plugin's table with a column that leaves the block.
pub const PLUGIN_OUTSIDE: &str = "a column of a plugin's table lies outside the block";

/// The name of the refusal of a plugin's table with a gap between the words of a column, or with
/// fewer words than the plan can have batch tokens.
pub const PLUGIN_ROWS: &str =
    "a column of a plugin's table has fewer words than the plan has batch tokens, or bytes between its words";

/// **A plugin's table and its columns**, listed once at verified startup. It has no `Clone`: the
/// plan has one block, and that block has one table.
pub struct PluginBlockTable<T> {
    /// The table.
    pub table: T,
    /// Its columns.
    pub columns: Vec<Column>,
}

impl<T: BlockTable> PluginBlockTable<T> {
    /// It was found for a block of `len` bytes, and `columns` are its columns, each in the block.
    pub closed spec fn fits(self, len: int) -> bool {
        &&& self.columns@ == self.table.columns()
        &&& forall|k: int| 0 <= k < self.columns@.len() ==> (#[trigger] self.columns@[k]).wf(len)
    }

    /// Its columns lie beside the plan's tables `ts` in a block of `len` bytes: no byte belongs to
    /// a word of two of them, and every word is in the block.
    pub closed spec fn beside(self, ts: Seq<BlockColumn>, len: int) -> bool {
        self.fits(len) && laid_out(columns(ts) + self.columns@, len)
    }

    /// What `beside` says.
    pub proof fn lemma_beside(self, ts: Seq<BlockColumn>, len: int)
        requires
            self.beside(ts, len),
        ensures
            self.fits(len) && laid_out(columns(ts) + self.columns@, len),
            self.columns@ == self.table.columns(),
    {
    }

    /// Its own columns share no byte with each other.
    proof fn lemma_own_apart(self, ts: Seq<BlockColumn>, len: int)
        requires
            self.beside(ts, len),
        ensures
            own_apart(self.columns@, len),
    {
        reveal(laid_out);
        let (n, all) = (columns(ts).len() as int, columns(ts) + self.columns@);
        assert forall|i: int, k: int|
            0 <= i < self.columns@.len() && 0 <= k < self.columns@.len() && i != k implies apart(
            #[trigger] self.columns@[i],
            #[trigger] self.columns@[k],
        ) by {
            assert(all[n + i] == self.columns@[i] && all[n + k] == self.columns@[k]);
        }
    }

    /// Whether each of its columns lies in a block of `len` bytes. A table that Verus has read has
    /// shown it; of another one it is asked.
    pub fn lies_inside(&self, len: usize) -> (r: bool) {
        let mut k: usize = 0;
        while k < self.columns.len()
            decreases self.columns@.len() - k,
        {
            let c = &self.columns[k];
            let end = (c.n as u128).checked_mul(c.step as u128);
            match end {
                Some(end) if end <= len as u128 && c.at as u128 <= len as u128 - end => {},
                _ => return false,
            }
            k += 1;
        }
        true
    }

    /// Whether each of its columns has a word for each of `most` batch tokens, and no byte between
    /// two words.
    pub fn has_rows(&self, most: i64) -> (r: bool) {
        let mut k: usize = 0;
        while k < self.columns.len()
            decreases self.columns@.len() - k,
        {
            let c = &self.columns[k];
            if c.step != kind_width(&c.kind) as usize || (c.n as i128) < (most as i128) {
                return false;
            }
            k += 1;
        }
        true
    }

    /// **Takes `table`**, found for a plan whose block has `len` bytes, with its columns.
    pub fn of(table: T, len: Ghost<int>) -> (r: PluginBlockTable<T>)
        requires
            forall|k: int|
                0 <= k < table.columns().len() ==> (#[trigger] table.columns()[k]).wf(len@),
        ensures
            r.fits(len@),
    {
        let columns = table.list_columns();
        PluginBlockTable { table, columns }
    }

    /// `beside`, once at verified startup: whether its columns share no byte with the plan's
    /// tables `ts` or with each other, and lie in the block.
    pub fn is_beside(&self, ts: &[BlockColumn], len: usize) -> (r: bool)
        requires
            self.fits(len as int),
        ensures
            r ==> self.beside(ts@, len as int),
    {
        let mut all: Vec<Column> = Vec::new();
        let mut i: usize = 0;
        while i < ts.len()
            invariant
                i <= ts@.len() && all@.len() == i && forall|k: int|
                    0 <= k < i ==> #[trigger] all@[k] == ts@[k].at,
            decreases ts@.len() - i,
        {
            all.push(ts[i].at);
            i += 1;
        }
        assert(all@ =~= columns(ts@));
        let mut i: usize = 0;
        while i < self.columns.len()
            invariant
                i <= self.columns@.len() && all@ == columns(ts@) + self.columns@.subrange(
                    0,
                    i as int,
                ),
            decreases self.columns@.len() - i,
        {
            all.push(self.columns[i]);
            i += 1;
            assert(all@ =~= columns(ts@) + self.columns@.subrange(0, i as int));
        }
        assert(self.columns@.subrange(0, self.columns@.len() as int) =~= self.columns@);
        columns_apart(all.as_slice(), len)
    }

    /// **Where its columns lie**: of each its first byte and the byte after its last word, for the
    /// check of what the plan's contracts load (`check_no_plugin_index`).
    pub fn spans(&self, len: Ghost<int>) -> (r: Vec<(usize, usize)>)
        requires
            self.fits(len@) && len@ <= usize::MAX,
        ensures
            spans_are(self.columns@, r@),
    {
        let mut r: Vec<(usize, usize)> = Vec::new();
        let mut k: usize = 0;
        while k < self.columns.len()
            invariant
                self.fits(len@) && len@ <= usize::MAX && k <= self.columns@.len() && r@.len() == k,
                forall|x: int| 0 <= x < k ==> span_is(self.columns@[x], #[trigger] r@[x]),
            decreases self.columns@.len() - k,
        {
            let c = self.columns[k];
            assert(c.wf(len@));
            if c.n > 0 {
                let width = kind_width(&c.kind) as usize;
                r.push((c.at, c.at + (c.n - 1) * c.step + width));
            } else {
                r.push((c.at, c.at));
            }
            k += 1;
        }
        r
    }

    /// **Writes every word of its columns** for the batch, and nothing else. What stood there
    /// before is not read and does not stay.
    pub(super) fn write_in<R: BatchSource>(
        &self,
        b: &mut [u8],
        batch: &R,
        Ghost(ts): Ghost<Seq<BlockColumn>>,
    )
        requires
            self.beside(ts, old(b)@.len() as int) && batch.wf(),
        ensures
            only_columns(old(b)@, final(b)@, self.columns@),
            table_written(self.table, final(b)@, own_tokens(batch.batch())),
    {
        let ghost old = b@;
        let ghost all = own_tokens(batch.batch());
        let ghost len = b@.len() as int;
        proof {
            lemma_none_written(old, self.columns@);
            reveal(columns_written);
            self.lemma_own_apart(ts, len);
        }
        let mut k: usize = 0;
        while k < self.columns.len()
            invariant
                k <= self.columns@.len() && self.fits(len) && own_apart(self.columns@, len),
                b@.len() == len == old.len() && batch.wf() && all == own_tokens(batch.batch()),
                only_columns(old, b@, self.columns@),
                columns_written(self.table, b@, all, k as int),
            decreases self.columns@.len() - k,
        {
            let ghost before = b@;
            self.write_column(b, batch, k);
            proof {
                lemma_one_written(old, before, b@, self.columns@, k as int);
                lemma_columns_stay(self.table, before, b@, all, k as int, len);
            }
            k += 1;
        }
        proof {
            lemma_all_written(self.table, b@, all);
        }
    }

    /// Writes every word of column `k`.
    fn write_column<R: BatchSource>(&self, b: &mut [u8], batch: &R, k: usize)
        requires
            self.fits(old(b)@.len() as int) && k < self.columns@.len() && batch.wf(),
        ensures
            only(old(b)@, final(b)@, self.columns@[k as int]) && final(b)@.len() == old(b)@.len(),
            column_written(self.table, final(b)@, own_tokens(batch.batch()), k as int),
    {
        let c = self.columns[k];
        let ghost all = own_tokens(batch.batch());
        let ghost old = b@;
        proof {
            lemma_only_same(b@, c);
            assert(c == self.columns@[k as int] && c.wf(b@.len() as int));
            reveal(words_written);
        }
        let requests = batch.request_count();
        let (mut s, mut x): (usize, usize) = (0, 0);
        while s < requests && x < c.n
            invariant
                s <= requests && requests == batch.batch().requests@.len() && batch.wf(),
                x <= c.n && c == self.columns@[k as int] && k < self.columns@.len(),
                self.fits(b@.len() as int) && c.wf(b@.len() as int) && b@.len() == old.len(),
                all == own_tokens(batch.batch()),
                x < c.n ==> x == tokens_upto(batch.batch(), s as int),
                x == c.n ==> c.n <= tokens_upto(batch.batch(), requests as int),
                only(old, b@, c),
                words_written(self.table, b@, all, k as int, x as int),
            decreases requests - s,
        {
            let (before, count) = batch.steps(s);
            let own = OwnSteps { before, count };
            let mut j: usize = 0;
            let ghost first = x as int;
            while j < count && x < c.n
                invariant
                    s < requests && requests == batch.batch().requests@.len() && batch.wf(),
                    own.before == batch.batch().requests@[s as int].old,
                    own.count == batch.batch().requests@[s as int].count && own.count == count,
                    j <= count && x == first + j && x <= c.n,
                    first == tokens_upto(batch.batch(), s as int),
                    c == self.columns@[k as int] && k < self.columns@.len(),
                    self.fits(b@.len() as int) && c.wf(b@.len() as int) && b@.len() == old.len(),
                    all == own_tokens(batch.batch()),
                    only(old, b@, c),
                    words_written(self.table, b@, all, k as int, x as int),
                decreases count - j,
            {
                let v = self.table.give_token_word(k, own, j);
                let ghost mid = b@;
                proof {
                    lemma_own_token(batch.batch(), s as int, j as int);
                }
                put(b, &c, x, v);
                proof {
                    lemma_only_next(old, mid, b@, c);
                    lemma_next_word(self.table, mid, b@, all, k as int, x as int);
                }
                j += 1;
                x += 1;
            }
            proof {
                lemma_tokens_upto_rise(batch.batch(), s as int + 1, requests as int);
            }
            s += 1;
        }
        proof {
            lemma_own_tokens_len(batch.batch());
        }
        let v = if x < c.n {
            self.table.give_empty_word(k)
        } else {
            0
        };
        while x < c.n
            invariant
                x <= c.n && c == self.columns@[k as int] && k < self.columns@.len(),
                self.fits(b@.len() as int) && c.wf(b@.len() as int) && b@.len() == old.len(),
                x < c.n ==> all.len() <= x && v == self.table.empty_word(k as int) && fits(
                    c.kind,
                    v as int,
                ),
                only(old, b@, c),
                words_written(self.table, b@, all, k as int, x as int),
            decreases c.n - x,
        {
            let ghost mid = b@;
            put(b, &c, x, v);
            proof {
                lemma_only_next(old, mid, b@, c);
                lemma_next_word(self.table, mid, b@, all, k as int, x as int);
            }
            x += 1;
        }
        proof {
            lemma_words_are_column(self.table, b@, all, k as int);
        }
    }
}

/// `s` is from the first byte of `c` to the one after its last word.
pub closed spec fn span_is(c: Column, s: (usize, usize)) -> bool {
    c.n > 0 ==> s.0 == c.at && s.1 == c.first(c.n - 1) + c.width()
}

/// `spans` has one for each column.
pub closed spec fn spans_are(columns: Seq<Column>, spans: Seq<(usize, usize)>) -> bool {
    spans.len() == columns.len() && forall|k: int|
        0 <= k < columns.len() ==> span_is(columns[k], #[trigger] spans[k])
}

/// There are as many spans as columns.
pub proof fn lemma_spans_len(columns: Seq<Column>, spans: Seq<(usize, usize)>)
    requires
        spans_are(columns, spans),
    ensures
        spans.len() == columns.len(),
{
}

/// A byte of a word of column `k` is in its span.
pub proof fn lemma_in_span(columns: Seq<Column>, spans: Seq<(usize, usize)>, k: int, i: int, j: int)
    requires
        spans_are(columns, spans) && 0 <= k < columns.len() && columns[k].has(i, j),
    ensures
        spans[k].0 <= j < spans[k].1,
{
    let c = columns[k];
    assert(span_is(c, spans[k]));
    vstd::arithmetic::mul::lemma_mul_inequality(i, c.n - 1, c.step as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(i, c.step as int);
}

/// The batch tokens of a record as a table's words speak of them, in the order of the rows: those
/// of the first batched request, then those of the next.
pub closed spec fn own_tokens(batch: Batch) -> Seq<OwnToken> {
    tokens_of(batch, batch.requests@.len() as int)
}

/// Those of the first `s` batched requests.
pub closed spec fn tokens_of(batch: Batch, s: int) -> Seq<OwnToken>
    decreases s,
{
    if s <= 0 {
        Seq::empty()
    } else {
        let e = batch.requests@[s - 1];
        tokens_of(batch, s - 1) + Seq::new(
            e.count as nat,
            |j: int| OwnToken { own: OwnSteps { before: e.old, count: e.count }, place: j },
        )
    }
}

/// How many they are.
spec fn tokens_upto(batch: Batch, s: int) -> int {
    tokens_of(batch, s).len() as int
}

proof fn lemma_tokens_upto_rise(batch: Batch, s: int, n: int)
    requires
        0 <= s <= n,
    ensures
        tokens_upto(batch, s) <= tokens_upto(batch, n),
        forall|x: int|
            0 <= x < tokens_upto(batch, s) ==> #[trigger] tokens_of(batch, s)[x] == tokens_of(
                batch,
                n,
            )[x],
    decreases n - s,
{
    if s < n {
        lemma_tokens_upto_rise(batch, s, n - 1);
    }
}

proof fn lemma_own_tokens_len(batch: Batch)
    ensures
        own_tokens(batch).len() == tokens_upto(batch, batch.requests@.len() as int),
{
}

/// Token `j` of batched request `s` stands behind the tokens of those before it.
proof fn lemma_own_token(batch: Batch, s: int, j: int)
    requires
        0 <= s < batch.requests@.len() && 0 <= j < batch.requests@[s].count,
    ensures
        tokens_upto(batch, s) + j < own_tokens(batch).len(),
        own_tokens(batch)[tokens_upto(batch, s) + j] == (OwnToken {
            own: OwnSteps { before: batch.requests@[s].old, count: batch.requests@[s].count },
            place: j,
        }),
{
    lemma_tokens_upto_rise(batch, s + 1, batch.requests@.len() as int);
    let x = tokens_upto(batch, s) + j;
    assert(tokens_of(batch, s + 1)[x] == own_tokens(batch)[x]);
}

/// Each two of the columns share no byte, and each lies in the block.
spec fn own_apart(cs: Seq<Column>, len: int) -> bool {
    &&& forall|i: int| 0 <= i < cs.len() ==> (#[trigger] cs[i]).wf(len)
    &&& forall|i: int, k: int|
        0 <= i < cs.len() && 0 <= k < cs.len() && i != k ==> apart(
            #[trigger] cs[i],
            #[trigger] cs[k],
        )
}

/// The word that `t` has at `x` of column `k`.
spec fn word_due<T: BlockTable>(t: T, ts: Seq<OwnToken>, k: int, x: int) -> int {
    if x < ts.len() {
        t.token_word(k, ts[x].own, ts[x].place)
    } else {
        t.empty_word(k)
    }
}

/// The first `n` words of column `k` are written.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
#[verifier::opaque]
spec fn words_written<T: BlockTable>(t: T, b: Seq<u8>, ts: Seq<OwnToken>, k: int, n: int) -> bool {
    forall|x: int| 0 <= x < n ==> #[trigger] word_of(b, t.columns()[k], x) == word_due(t, ts, k, x)
}

/// One more word of column `k` is written, and those before it stay.
proof fn lemma_next_word<T: BlockTable>(
    t: T,
    old: Seq<u8>,
    new: Seq<u8>,
    ts: Seq<OwnToken>,
    k: int,
    n: int,
)
    requires
        words_written(t, old, ts, k, n) && word_of(new, t.columns()[k], n) == word_due(t, ts, k, n),
        forall|x: int|
            0 <= x < n ==> #[trigger] word_of(new, t.columns()[k], x) == word_of(
                old,
                t.columns()[k],
                x,
            ),
    ensures
        words_written(t, new, ts, k, n + 1),
{
    reveal(words_written);
}

/// A column with all its words written is written.
proof fn lemma_words_are_column<T: BlockTable>(t: T, b: Seq<u8>, ts: Seq<OwnToken>, k: int)
    requires
        words_written(t, b, ts, k, t.columns()[k].n as int),
    ensures
        column_written(t, b, ts, k),
{
    reveal(words_written);
    reveal(column_written);
}

/// Column `k` is written.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
#[verifier::opaque]
spec fn column_written<T: BlockTable>(t: T, b: Seq<u8>, ts: Seq<OwnToken>, k: int) -> bool {
    forall|x: int|
        0 <= x < t.columns()[k].n ==> #[trigger] word_of(b, t.columns()[k], x) == word_due(
            t,
            ts,
            k,
            x,
        )
}

/// The first `n` columns are written.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
#[verifier::opaque]
spec fn columns_written<T: BlockTable>(t: T, b: Seq<u8>, ts: Seq<OwnToken>, n: int) -> bool {
    forall|k: int, x: int|
        0 <= k < n && 0 <= x < t.columns()[k].n ==> #[trigger] word_of(b, t.columns()[k], x)
            == word_due(t, ts, k, x)
}

/// A table with all its columns written is written.
proof fn lemma_all_written<T: BlockTable>(t: T, b: Seq<u8>, ts: Seq<OwnToken>)
    requires
        columns_written(t, b, ts, t.columns().len() as int),
    ensures
        table_written(t, b, ts),
{
    reveal(table_written);
    reveal(columns_written);
}

/// One more column is written, and those before it stay.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
proof fn lemma_columns_stay<T: BlockTable>(
    t: T,
    old: Seq<u8>,
    new: Seq<u8>,
    ts: Seq<OwnToken>,
    n: int,
    len: int,
)
    requires
        0 <= n < t.columns().len() && own_apart(t.columns(), len) && old.len() == len,
        only(old, new, t.columns()[n]) && columns_written(t, old, ts, n) && column_written(
            t,
            new,
            ts,
            n,
        ),
    ensures
        columns_written(t, new, ts, n + 1),
{
    reveal(columns_written);
    reveal(column_written);
    assert forall|k: int, x: int|
        0 <= k < n + 1 && 0 <= x < t.columns()[k].n implies #[trigger] word_of(
        new,
        t.columns()[k],
        x,
    ) == word_due(t, ts, k, x) by {
        if k < n {
            lemma_column_stays(old, new, t.columns()[n], t.columns()[k], x);
        }
    }
}

/// **What a plugin's table says**, without its type: its columns, the word of each batch token, and
/// the word where none runs.
pub ghost struct TableClaims {
    /// The columns.
    pub columns: Seq<Column>,
    /// The word of a column for a batch token.
    pub word: spec_fn(int, OwnToken) -> int,
    /// The word of a column where no token runs.
    pub empty: spec_fn(int) -> int,
}

/// What `t` says, if the plan has such a table.
pub closed spec fn claims_of<T: BlockTable>(t: Option<PluginBlockTable<T>>) -> Option<TableClaims> {
    match t {
        Some(t) => Some(
            TableClaims {
                columns: t.table.columns(),
                word: |k: int, x: OwnToken| t.table.token_word(k, x.own, x.place),
                empty: |k: int| t.table.empty_word(k),
            },
        ),
        None => None,
    }
}

/// **Block `b` holds every word that the plan's own table `c` says for the batch.** So each word
/// hangs on its own token's request alone (`lemma_word_hangs_on_its_own_request`).
// verus-lint: allow(bytes): the block's bytes, which the engine fills
#[verifier::opaque]
pub open spec fn table_held(c: Option<TableClaims>, b: Seq<u8>, batch: Batch) -> bool {
    c matches Some(c) ==> forall|k: int, x: int|
        0 <= k < c.columns.len() && 0 <= x < c.columns[k].n ==> #[trigger] word_of(
            b,
            c.columns[k],
            x,
        ) == if x < own_tokens(batch).len() {
            (c.word)(k, own_tokens(batch)[x])
        } else {
            (c.empty)(k)
        }
}

/// Its columns lie beside the plan's tables `ts`.
pub closed spec fn claims_beside(c: Option<TableClaims>, ts: Seq<BlockColumn>, len: int) -> bool {
    c matches Some(c) ==> laid_out(columns(ts) + c.columns, len)
}

/// What is said of a table names the columns that were listed of it.
pub proof fn lemma_claims_columns<T: BlockTable>(t: Option<PluginBlockTable<T>>, len: int)
    requires
        t matches Some(t) ==> t.fits(len),
    ensures
        claims_of(t) is Some <==> t is Some,
        t matches Some(t) ==> claims_of(Some(t))->Some_0.columns == t.columns@,
{
}

/// The columns of a plan's own table `t` lie beside the engine's `ts`, if it has one. If it has
/// none, any block holds what is asked of it.
pub(super) proof fn lemma_claims_beside<T: BlockTable>(
    t: Option<PluginBlockTable<T>>,
    ts: Seq<BlockColumn>,
    len: int,
)
    requires
        t matches Some(t) ==> t.beside(ts, len),
    ensures
        claims_beside(claims_of(t), ts, len),
        t is None ==> forall|b: Seq<u8>, batch: Batch| #[trigger]
            table_held(claims_of(t), b, batch),
{
    reveal(table_held);
}

/// What `table_held` says of a table by its type.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
pub proof fn lemma_held_is_written<T: BlockTable>(t: PluginBlockTable<T>, b: Seq<u8>, batch: Batch)
    ensures
        table_held(claims_of(Some(t)), b, batch) <==> table_written(t.table, b, own_tokens(batch)),
{
    reveal(table_held);
    reveal(table_written);
    let c = claims_of(Some(t))->Some_0;
    let ts = own_tokens(batch);
    if table_held(claims_of(Some(t)), b, batch) {
        assert forall|k: int, x: int|
            0 <= k < t.table.columns().len() && 0 <= x
                < t.table.columns()[k].n implies #[trigger] word_of(b, t.table.columns()[k], x)
            == if x < ts.len() {
            t.table.token_word(k, ts[x].own, ts[x].place)
        } else {
            t.table.empty_word(k)
        } by {
            assert(word_of(b, c.columns[k], x) == word_of(b, t.table.columns()[k], x));
        }
    }
}

/// **The table's words stay when the engine writes its own tables `ts`.**
// verus-lint: allow(bytes): the block's bytes, which the engine fills
pub(super) proof fn lemma_held_stays(
    c: Option<TableClaims>,
    ts: Seq<BlockColumn>,
    (old, new): (Seq<u8>, Seq<u8>),
    batch: Batch,
)
    requires
        claims_beside(c, ts, old.len() as int) && only_columns(old, new, columns(ts)),
        table_held(c, old, batch),
    ensures
        table_held(c, new, batch),
{
    reveal(table_held);
    reveal(laid_out);
    if let Some(c) = c {
        let all = columns(ts) + c.columns;
        assert forall|k: int, x: int|
            0 <= k < c.columns.len() && 0 <= x < c.columns[k].n implies #[trigger] word_of(
            new,
            c.columns[k],
            x,
        ) == word_of(old, c.columns[k], x) by {
            assert(all[columns(ts).len() + k] == c.columns[k]);
            assert forall|i: int| 0 <= i < columns(ts).len() implies apart(
                #[trigger] columns(ts)[i],
                c.columns[k],
            ) by {
                assert(all[i] == columns(ts)[i]);
            }
            lemma_beside_word(old, new, columns(ts), c.columns[k], x);
        }
    }
}

/// The same when one table of them is written.
// verus-lint: allow(bytes): the block's bytes, which the engine fills
pub(super) proof fn lemma_held_stays_one(
    c: Option<TableClaims>,
    ts: Seq<BlockColumn>,
    k: int,
    (old, new): (Seq<u8>, Seq<u8>),
    batch: Batch,
)
    requires
        claims_beside(c, ts, old.len() as int) && 0 <= k < ts.len() && only(old, new, ts[k].at),
        table_held(c, old, batch),
    ensures
        table_held(c, new, batch),
{
    lemma_none_written(old, columns(ts));
    assert(columns(ts)[k] == ts[k].at);
    lemma_one_written(old, old, new, columns(ts), k);
    lemma_held_stays(c, ts, (old, new), batch);
}

} // verus!
