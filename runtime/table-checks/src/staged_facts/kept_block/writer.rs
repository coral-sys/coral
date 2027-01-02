//! **A plugin's writer of tables in the kept block** ([`PluginTableWriter`]), found for a plan at
//! its startup. It fills its columns of the empty block once, and at each step it overwrites what
//! it left there itself.
//!
//! What it says of its words is kept with the plan's columns as plain statements
//! ([`WriterClaims`]). So the code that lends the block or gives it back can speak of them without
//! the writer's type, which stays in the plan's side.
use super::rows::BatchSource;
use super::super::unit_rows::BatchOnLoan;
#[cfg(verus_keep_ghost)]
use super::super::{
    record_group::CheckedStep,
    record_keys::InvocationKeys,
    record_states::SpecUnitWords,
    unit_rows::{are_own_tables, seen_of},
    written::{
        block::{gives_of, tokens_came},
        own_laws::{laws_promised, own_wrote},
    },
};
use super::super::written::ways::IntermediateStatePlan;
#[cfg(verus_keep_ghost)]
use super::block::{columns, column_ends_at, column_end, ends_are, BlockColumn};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::Column;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{apart, lemma_column_stays, lemma_place, only, word_of},
    layout::laid_out,
    table::empty_from,
};
use coral_plan_dataflow::guarded_words::GuardedLaw;
use coral_plan_dataflow::table_writer::{ChosenPlan, OwnTables, WriterBatchCounts, TableWriter};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::{only_columns, owner_gives, steps_before, BatchOfUnits};
use vstd::prelude::*;

verus! {

/// **What a plugin's writer says of a plan's block**: its columns, what their words are, and what
/// the words after them are.
pub ghost struct WriterClaims {
    /// The store whose units its tables name, by its place in the list of the stores of units.
    pub store: usize,
    /// The plan that it was found for.
    pub plan: ChosenPlan<'static>,
    /// Its columns.
    pub columns: Seq<Column>,
    /// What its words are, for this batch.
    pub written: spec_fn(Seq<u8>, WriterBatchCounts) -> bool,
    /// The columns hold nothing of a batched request after the first so many, and there are no more
    /// of them than the plan allows.
    pub stands: spec_fn(Seq<u8>, int) -> bool,
}

/// Each word of the columns `cs` is the same in both blocks.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn same_columns(old: Seq<u8>, new: Seq<u8>, cs: Seq<Column>) -> bool {
    forall|k: int, i: int|
        0 <= k < cs.len() && 0 <= i < cs[k].n ==> #[trigger] word_of(new, cs[k], i) == word_of(
            old,
            cs[k],
            i,
        )
}

impl WriterClaims {
    /// The batched requests of `batch`, with what the stores say of them in `said`, as the writer's
    /// proof sees them.
    // verus-lint: allow(no-new-open-spec): one lookup
    pub open spec fn seen(self, said: Seq<SpecUnitWords>, batch: Batch) -> WriterBatchCounts {
        seen_of(said[self.store as int], batch)
    }

    /// What the writer was found for: the engine's own tables of the store, the store, the tokens
    /// of a page, the most tokens of a record, and the store's last unit.
    // verus-lint: allow(no-new-open-spec): five fields, side by side
    pub open spec fn numbers(self) -> (OwnTables, usize, u32, u32, u32) {
        (self.plan.own, self.store, self.plan.page, self.plan.most, self.plan.units)
    }

    /// `written` and `stands` depend on the words of its own columns alone.
    #[verifier::opaque]
    pub open spec fn alone(self) -> bool {
        &&& forall|old: Seq<u8>, new: Seq<u8>, v: WriterBatchCounts|
            #![trigger (self.written)(old, v), (self.written)(new, v)]
            (self.written)(old, v) && old.len() == self.plan.len == new.len() && same_columns(
                old,
                new,
                self.columns,
            ) ==> (self.written)(new, v)
        &&& forall|old: Seq<u8>, new: Seq<u8>, n: int|
            #![trigger (self.stands)(old, n), (self.stands)(new, n)]
            (self.stands)(old, n) && old.len() == self.plan.len == new.len() && same_columns(
                old,
                new,
                self.columns,
            ) ==> (self.stands)(new, n)
    }

    /// **Its columns lie beside the plan's own tables `ts`** in a block of `len` bytes: no byte
    /// belongs to a word of both.
    #[verifier::opaque]
    pub open spec fn beside(self, ts: Seq<BlockColumn>, len: int) -> bool {
        self.alone() && self.plan.len == len && laid_out(columns(ts) + self.columns, len)
    }

    /// What the writer says still holds after another table is written.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    pub(super) proof fn lemma_stays(self, ts: Seq<BlockColumn>, old: Seq<u8>, new: Seq<u8>)
        requires
            self.beside(ts, old.len() as int) && only_columns(old, new, columns(ts)),
        ensures
            forall|v: WriterBatchCounts|
                (self.written)(old, v) ==> #[trigger] (self.written)(new, v),
            forall|n: int| (self.stands)(old, n) ==> #[trigger] (self.stands)(new, n),
    {
        reveal(WriterClaims::beside);
        reveal(laid_out);
        let (cs, all) = (columns(ts), columns(ts) + self.columns);
        assert(new.len() == old.len()) by {
            reveal(only_columns);
        }
        assert forall|k: int, i: int|
            0 <= k < self.columns.len() && 0 <= i < self.columns[k].n implies #[trigger] word_of(
            new,
            self.columns[k],
            i,
        ) == word_of(old, self.columns[k], i) by {
            assert(all[cs.len() + k] == self.columns[k]);
            assert forall|x: int| 0 <= x < cs.len() implies apart(
                #[trigger] cs[x],
                self.columns[k],
            ) by {
                assert(all[x] == cs[x]);
            }
            lemma_beside_word(old, new, cs, self.columns[k], i);
        }
        assert(same_columns(old, new, self.columns)) by {
            reveal(same_columns);
        }
        reveal(WriterClaims::alone);
        assert forall|v: WriterBatchCounts| (self.written)(old, v) implies #[trigger] (
        self.written)(new, v) by {}
        assert forall|n: int| (self.stands)(old, n) implies #[trigger] (self.stands)(new, n) by {}
    }

    /// The plan's tables still end where they did after the writer writes its own words.
    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    pub(super) proof fn lemma_ends_stay(
        self,
        ts: Seq<BlockColumn>,
        old: Seq<u8>,
        new: Seq<u8>,
        u: (int, int, int),
        late: (int, int),
    )
        requires
            self.beside(ts, old.len() as int) && only_columns(old, new, self.columns) && ends_are(
                old,
                ts,
                u,
                late,
            ),
        ensures
            ends_are(new, ts, u, late),
    {
        reveal(WriterClaims::beside);
        lemma_ends_beside(ts, self.columns, old, new, u, late);
    }
}

/// **The plan's tables still end where they did after columns `cs` beside them are written.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_ends_beside(
    ts: Seq<BlockColumn>,
    cs: Seq<Column>,
    old: Seq<u8>,
    new: Seq<u8>,
    u: (int, int, int),
    late: (int, int),
)
    requires
        laid_out(columns(ts) + cs, old.len() as int) && only_columns(old, new, cs) && ends_are(
            old,
            ts,
            u,
            late,
        ),
    ensures
        ends_are(new, ts, u, late),
{
    reveal(laid_out);
    let (own, all) = (columns(ts), columns(ts) + cs);
    assert forall|t: int, w: (int, int, int)|
        0 <= t < ts.len() && column_ends_at(old, ts[t], w) implies #[trigger] column_ends_at(
        new,
        ts[t],
        w,
    ) by {
        assert(all[t] == own[t] && own[t] == ts[t].at);
        assert forall|k: int| 0 <= k < cs.len() implies apart(#[trigger] cs[k], ts[t].at) by {
            assert(all[own.len() + k] == cs[k]);
        }
        lemma_end_beside(old, new, cs, ts[t], w);
    }
}

/// A column that shares no byte with any of `cs` still has its words when only those columns were
/// written.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_beside_word(
    old: Seq<u8>,
    new: Seq<u8>,
    cs: Seq<Column>,
    d: Column,
    i: int,
)
    requires
        only_columns(old, new, cs) && (forall|k: int|
            0 <= k < cs.len() ==> apart(#[trigger] cs[k], d)) && d.wf(old.len() as int) && 0 <= i
            < d.n,
    ensures
        word_of(new, d, i) == word_of(old, d, i),
{
    reveal(only_columns);
    reveal(word_of);
    lemma_place(d, old.len() as int, i);
    let (at, w) = (d.first(i), d.width());
    assert(new.subrange(at, at + w) =~= old.subrange(at, at + w)) by {
        assert forall|j: int| at <= j < at + w implies #[trigger] new[j] == old[j] by {
            assert(d.has(i, j));
            assert forall|k: int, x: int| 0 <= k < cs.len() implies !#[trigger] cs[k].has(x, j) by {
                assert(apart(cs[k], d));
                reveal(apart);
            }
        }
    }
}

/// Such a column also ends where it did.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_end_beside(
    old: Seq<u8>,
    new: Seq<u8>,
    cs: Seq<Column>,
    t: BlockColumn,
    u: (int, int, int),
)
    requires
        only_columns(old, new, cs) && (forall|k: int|
            0 <= k < cs.len() ==> apart(#[trigger] cs[k], t.at)) && t.at.wf(old.len() as int)
            && column_ends_at(old, t, u),
    ensures
        column_ends_at(new, t, u),
{
    reveal(column_ends_at);
    reveal(empty_from);
    let (end, empty) = column_end(t.what, u);
    assert forall|k: int| end <= k < t.at.n && 0 <= k implies #[trigger] word_of(new, t.at, k)
        == empty by {
        lemma_beside_word(old, new, cs, t.at, k);
        assert(word_of(old, t.at, k) == empty);
    }
}

/// If nothing is written, only words of `cs` changed.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_none_written(b: Seq<u8>, cs: Seq<Column>)
    ensures
        only_columns(b, b, cs),
{
    reveal(only_columns);
}

/// If one more column of `cs` is written, still only words of `cs` changed.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_one_written(
    old: Seq<u8>,
    mid: Seq<u8>,
    new: Seq<u8>,
    cs: Seq<Column>,
    k: int,
)
    requires
        only_columns(old, mid, cs) && 0 <= k < cs.len() && only(mid, new, cs[k]),
    ensures
        only_columns(old, new, cs),
{
    reveal(only_columns);
    reveal(only);
    assert forall|j: int|
        0 <= j < old.len() && (forall|x: int, i: int|
            0 <= x < cs.len() ==> !#[trigger] cs[x].has(i, j)) implies #[trigger] new[j]
        == old[j] by {
        assert(mid[j] == old[j]);
        assert(forall|i: int| !#[trigger] cs[k].has(i, j));
    }
}

/// **What a writer asks of a step's batch**: the owner of the units gives them, and the plan has
/// room for the batch.
#[verifier::opaque]
pub open spec fn batch_for<R: BatchSource>(own: Option<WriterClaims>, batch: &R) -> bool {
    own matches Some(s) ==> {
        let (said, n) = (batch.said(s.store as int), batch.batch().requests@.len() as int);
        let v = seen_of(said, batch.batch());
        &&& s.store < batch.unit_stores() && said.writes.len() == n * 2 && v.counts.len() == n
            <= s.plan.own.rows
        &&& owner_gives(v, s.plan.page as int, s.plan.units as int) && steps_before(v.counts, n)
            <= s.plan.most
    }
}

/// **The writer's words in `b` are what it writes for the batch of the step `g`.** A plan without a
/// writer says nothing.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills; `wrote`, which is opaque, of the step's own fields
pub open spec fn writer_wrote(own: Option<WriterClaims>, b: Seq<u8>, g: CheckedStep) -> bool {
    *g.keys matches InvocationKeys::Tokens(batch) ==> own_wrote(own, b, gives_of(g, *batch))
}

/// What the writer wrote in `old` is also in `new`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn wrote_stays(own: Option<WriterClaims>, old: Seq<u8>, new: Seq<u8>) -> bool {
    own matches Some(s) ==> forall|v: WriterBatchCounts|
        (s.written)(old, v) ==> #[trigger] (s.written)(new, v)
}

/// The late tokens belong to the same batch, so they leave what the writer wrote for it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_wrote_came(
    own: Option<WriterClaims>,
    b: (Seq<u8>, Seq<u8>),
    g0: CheckedStep,
    g: CheckedStep,
)
    requires
        writer_wrote(own, b.0, g0) && tokens_came(g0, g) && wrote_stays(own, b.0, b.1),
    ensures
        writer_wrote(own, b.1, g),
{
    reveal(own_wrote);
    reveal(wrote_stays);
    reveal(tokens_came);
}

/// If nothing is written, what the writer wrote stays.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_wrote_same(own: Option<WriterClaims>, b: Seq<u8>)
    ensures
        wrote_stays(own, b, b),
{
    reveal(wrote_stays);
}

/// **A writer and the plan that it was found for.** It has no `Clone`: the plan has one block, and
/// that block has one writer.
pub struct PluginTableWriter<W> {
    writer: W,
    /// See `WriterClaims::numbers`.
    numbers: (OwnTables, usize, u32, u32, u32),
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: what it was found for"))]
    found: Ghost<ChosenPlan<'static>>,
}

/// **A writer as a plan's verified startup takes it**: with the laws that its words meet, and with
/// its columns, which the check of what the plan reads has to know.
pub struct OwnTablesWriter<W> {
    /// The writer.
    pub writer: PluginTableWriter<W>,
    /// The laws. Each is true of a block that holds its words and the engine's.
    pub laws: Vec<GuardedLaw>,
    /// The columns.
    pub columns: Vec<Column>,
}

/// What the writer of a plan says; a plan without one says nothing.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn says_of<W: TableWriter>(w: Option<PluginTableWriter<W>>) -> Option<WriterClaims> {
    match w {
        Some(w) => Some(w.says()),
        None => None,
    }
}

/// The writer, if there is one, is right for its plan.
// verus-lint: allow(no-new-open-spec): one case
pub open spec fn writer_right<W: TableWriter>(w: Option<PluginTableWriter<W>>) -> bool {
    w matches Some(w) ==> w.right()
}

impl<W: TableWriter> PluginTableWriter<W> {
    /// See [`WriterClaims`].
    pub closed spec fn says(self) -> WriterClaims {
        let (w, plan) = (self.writer, self.found@);
        WriterClaims {
            store: self.numbers.1,
            plan,
            columns: w.columns(),
            written: |b: Seq<u8>, v: WriterBatchCounts| w.written(b, v),
            stands: |b: Seq<u8>, n: int| 0 <= n <= plan.own.rows && w.stands(b, n),
        }
    }

    /// The writer belongs to the plan, and its numbers are the plan's.
    pub closed spec fn right(self) -> bool {
        self.writer.of(self.found@) && self.numbers == self.says().numbers() && 0 < self.found@.page
    }

    /// **Takes `writer`, found for the plan `p`** (`TableWriter::find`), whose own tables are those
    /// of the store `k` (`own_tables`), with its laws and its columns. `None`: a page holds no
    /// token, or the plan and the store name different last units.
    pub fn of(writer: W, k: &IntermediateStatePlan, p: &ChosenPlan<'_>) -> (r: Option<
        OwnTablesWriter<W>,
    >)
        requires
            writer.of(*p) && are_own_tables(*k, p.own),
        ensures
            r matches Some(x) ==> {
                &&& x.writer.right() && x.writer.says().store == k.of.w.store
                    && x.writer.says().plan == *p && x.writer.says().columns == writer.columns()
                    && x.columns@ == writer.columns()
                &&& laws_promised(x.writer.says(), x.laws@) && forall|
                    b: Seq<u8>,
                    v: WriterBatchCounts,
                | #[trigger]
                    (x.writer.says().written)(b, v) == writer.written(b, v)
            },
    {
        if p.page == 0 || p.units != k.of.most {
            return None;
        }
        let (laws, columns) = (writer.laws(p), writer.list_columns());
        let x = PluginTableWriter {
            writer,
            numbers: (p.own, k.of.w.store, p.page, p.most, p.units),
            found: Ghost(*p),
        };
        proof {
            reveal(laws_promised);
        }
        Some(OwnTablesWriter { writer: x, laws, columns })
    }

    /// The numbers that it was found for (`WriterClaims::numbers`).
    pub(in super::super) fn numbers(&self) -> (n: (OwnTables, usize, u32, u32, u32))
        requires
            self.right(),
        ensures
            n == self.says().numbers() && 0 < n.2,
    {
        self.numbers
    }

    /// Its columns.
    pub(super) fn columns(&self) -> (cs: Vec<Column>)
        ensures
            cs@ == self.says().columns,
    {
        self.writer.list_columns()
    }

    /// What it says depends on its own columns alone, by the trait's two lemmas.
    pub(super) proof fn lemma_alone(self)
        requires
            self.right(),
        ensures
            self.says().alone(),
    {
        let (s, w, p) = (self.says(), self.writer, self.found@);
        reveal(WriterClaims::alone);
        reveal(same_columns);
        assert forall|old: Seq<u8>, new: Seq<u8>, v: WriterBatchCounts|
            #![trigger (s.written)(old, v), (s.written)(new, v)]
            (s.written)(old, v) && old.len() == s.plan.len == new.len() && same_columns(
                old,
                new,
                s.columns,
            ) implies (s.written)(new, v) by {
            w.lemma_stays(old, new, v, p);
        }
        assert forall|old: Seq<u8>, new: Seq<u8>, n: int|
            #![trigger (s.stands)(old, n), (s.stands)(new, n)]
            (s.stands)(old, n) && old.len() == s.plan.len == new.len() && same_columns(
                old,
                new,
                s.columns,
            ) implies (s.stands)(new, n) by {
            w.lemma_stands_stays(old, new, n, p);
        }
    }

    /// Fills its columns of an empty block, once.
    pub(super) fn open_in(&self, b: &mut [u8])
        requires
            self.right() && old(b)@.len() == self.says().plan.len,
        ensures
            final(b)@.len() == old(b)@.len() && only_columns(
                old(b)@,
                final(b)@,
                self.says().columns,
            ),
            (self.says().stands)(final(b)@, 0),
    {
        self.writer.open(b, Ghost(self.found@));
        proof {
            reveal(only_columns);
        }
    }

    /// **Writes the words of one step**, over those of the last step that wrote into this block,
    /// which had `was` batched requests.
    pub(super) fn write_in<R: BatchSource>(&self, b: &mut [u8], batch: &R, was: usize)
        requires
            self.right() && old(b)@.len() == self.says().plan.len && batch.wf() && batch_for(
                Some(self.says()),
                batch,
            ),
            (self.says().stands)(old(b)@, was as int),
        ensures
            final(b)@.len() == old(b)@.len() && only_columns(
                old(b)@,
                final(b)@,
                self.says().columns,
            ),
            (self.says().written)(
                final(b)@,
                seen_of(batch.said(self.says().store as int), batch.batch()),
            ),
            (self.says().stands)(final(b)@, batch.batch().requests@.len() as int),
    {
        proof {
            reveal(batch_for);
            reveal(only_columns);
        }
        let lent = BatchOnLoan { batch, store: self.numbers.1 };
        self.writer.write(b, &lent, was, Ghost(self.found@));
    }
}

} // verus!
