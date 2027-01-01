//! **The block that is kept from record to record** ([`ReusedBlock`]). Each plan has one. It knows
//! how much of each column the plan's last record used, so nothing is written anew when a step of
//! another plan runs in between.
use super::block::{check_kind_allowed, write_block, write_late, BlockColumn, Used, ColumnContent};
#[cfg(verus_keep_ghost)]
use super::{
    block::{columns, column_ends_at, column_end, ends_are, room_in, says, used_by, kind_allowed},
    tables_written::{all_room, tables_match_batch},
};
use super::rows::{check_word_fits, BatchSource};
use super::tables::tables_of;
#[cfg(verus_keep_ghost)]
use super::tables::tables_right;
use super::super::record_writer::PlanBlockWriter;
#[cfg(verus_keep_ghost)]
use super::super::unit_rows::seen_of;
use super::plugin_table::PluginBlockTable;
use super::writer::{PluginTableWriter, WriterClaims};
#[cfg(verus_keep_ghost)]
use super::writer::{
    lemma_ends_beside, lemma_none_written, lemma_one_written, batch_for, says_of, writer_right,
    wrote_stays,
};
#[cfg(verus_keep_ghost)]
use super::super::record_cells::tokens_before;
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::{fill, Column};
use coral_plan_input_tables::layout::columns_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{apart, only},
    layout::laid_out,
    table::{empty_from, lemma_empty_stays, lemma_zeros},
    word::fits,
};
use coral_plan_dataflow::block_table::BlockTable;
use super::plugin_table::TableClaims;
#[cfg(verus_keep_ghost)]
use super::plugin_table::{
    claims_of, lemma_claims_beside, lemma_held_is_written, lemma_held_stays, table_held,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::table_writer::only_columns;
use coral_plan_dataflow::table_writer::TableWriter;
use vstd::prelude::*;

verus! {

/// A plan's tables and the length of its block.
pub struct BlockColumns {
    /// The tables. No two of them share a byte.
    pub tables: Vec<BlockColumn>,
    /// The length of the block, in bytes.
    pub len: usize,
    /// The input whose tokens come late, if the plan has one, and the table that holds them. They
    /// are written when they are there (`ReusedBlock::write_late_tokens`).
    pub late: Option<(usize, usize)>,
    /// What a plugin's writer says of the columns that are its own, if the plan has such a writer
    /// (`take_writer`).
    pub own: Ghost<Option<WriterClaims>>,
    /// What the plugin's own table of the block says, if the plan has one.
    pub plugin: Ghost<Option<TableClaims>>,
}

/// Table `t` holds values of input `x`.
// verus-lint: allow(no-new-open-spec): one case of a table
pub open spec fn of_input(t: BlockColumn, x: usize) -> bool {
    ||| t.what matches ColumnContent::Leaf(y, _, _) && y == x
    ||| t.what matches ColumnContent::Whole(y, _) && y == x
}

/// The late input, if there is one.
// verus-lint: allow(no-new-open-spec): the first of two
pub open spec fn late_of(late: Option<(usize, usize)>) -> Option<usize> {
    match late {
        Some(l) => Some(l.0),
        None => None,
    }
}

impl BlockColumns {
    /// `now`, the same columns with what the plan's own table says, is right too: that table is no
    /// part of `wf`.
    pub(super) proof fn lemma_with_table(self, now: BlockColumns)
        requires
            self.wf() && now == (BlockColumns { plugin: now.plugin, ..self }),
        ensures
            now.wf(),
    {
        reveal(BlockColumns::wf);
    }

    /// The tables lie in the block, and the empty word of each fits its kind.
    #[verifier::opaque]
    pub open spec fn wf(&self) -> bool {
        &&& laid_out(columns(self.tables@), self.len as int)
        &&& forall|i: int| 0 <= i < self.tables@.len() ==> empty_fits(#[trigger] self.tables@[i])
        &&& self.late matches Some(l) ==> l.1 < self.tables@.len() && self.tables@[l.1 as int].what
            == ColumnContent::Leaf(l.0, false, 0) && forall|i: int|
            0 <= i < self.tables@.len() && i != l.1 ==> !of_input(#[trigger] self.tables@[i], l.0)
        &&& self.own@ matches Some(s) ==> s.beside(self.tables@, self.len as int)
    }

    /// The place of the late table, or the number of tables if the plan has none.
    // verus-lint: allow(no-new-open-spec): one choice, which each use unfolds
    pub open spec fn late_at(&self) -> int {
        match self.late {
            Some(l) => l.1 as int,
            None => self.tables@.len() as int,
        }
    }

    /// The late input.
    pub fn late_input(&self) -> (x: Option<usize>)
        ensures
            x == late_of(self.late),
    {
        let (x, _) = self.late?;
        Some(x)
    }

    /// `late_at`.
    pub fn late_table(&self) -> (k: usize)
        ensures
            k == self.late_at(),
    {
        match self.late {
            Some(l) => l.1,
            None => self.tables.len(),
        }
    }

    /// **Makes `x` the input whose tokens come late**: one element for each token. `false`: no
    /// table holds this input alone, and nothing changes.
    pub fn take_late(&mut self, x: usize) -> (r: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf() && final(self).tables == old(self).tables && final(self).len == old(
                self,
            ).len && final(self).own == old(self).own && final(self).plugin == old(self).plugin,
            r ==> (final(self).late matches Some(l) && l.0 == x),
            !r ==> final(self).late == old(self).late,
    {
        let mut at: Option<usize> = None;
        let mut k: usize = 0;
        while k < self.tables.len()
            invariant
                k <= self.tables@.len() && *self == *old(self) && self.wf() && (at matches Some(l)
                    ==> l < k && self.tables@[l as int].what == ColumnContent::Leaf(x, false, 0)),
                forall|i: int|
                    0 <= i < k && at != Some(i as usize) ==> !of_input(
                        #[trigger] self.tables@[i],
                        x,
                    ),
            decreases self.tables@.len() - k,
        {
            if let ColumnContent::Leaf(y, picked, j) = self.tables[k].what {
                if y == x {
                    if picked || j != 0 || at.is_some() {
                        return false;
                    }
                    at = Some(k);
                }
            }
            if let ColumnContent::Whole(y, _) = self.tables[k].what {
                if y == x {
                    return false;
                }
            }
            k += 1;
        }
        let Some(k) = at else { return false };
        self.late = Some((x, k));
        proof {
            reveal(BlockColumns::wf);
        }
        true
    }

    /// **Gives the writer `w` columns of its own in the block**, once, at verified startup.
    /// `false`: one of them shares a byte with another column or leaves the block, and nothing
    /// changes.
    pub fn take_writer<W: TableWriter>(&mut self, w: &PluginTableWriter<W>) -> (r: bool)
        requires
            old(self).wf() && w.right() && w.says().plan.len == old(self).len,
        ensures
            final(self).wf() && final(self).tables == old(self).tables && final(self).len == old(
                self,
            ).len && final(self).late == old(self).late && final(self).plugin == old(self).plugin,
            final(self).own@ == if r {
                Some(w.says())
            } else {
                old(self).own@
            },
    {
        let mut all: Vec<Column> = Vec::new();
        let mut i: usize = 0;
        while i < self.tables.len()
            invariant
                i <= self.tables@.len() && all@.len() == i && *self == *old(self) && forall|k: int|
                    0 <= k < i ==> #[trigger] all@[k] == self.tables@[k].at,
            decreases self.tables@.len() - i,
        {
            all.push(self.tables[i].at);
            i += 1;
        }
        let mut own = w.columns();
        assert(all@ =~= columns(self.tables@));
        all.append(&mut own);
        if !columns_apart(all.as_slice(), self.len) {
            return false;
        }
        self.own = Ghost(Some(w.says()));
        proof {
            w.lemma_alone();
            reveal(WriterClaims::beside);
            reveal(BlockColumns::wf);
        }
        true
    }
}

impl BlockColumns {
    /// **The tables of the plan that `w` writes**, made once for each plan, at verified startup.
    /// `None`: this writer cannot serve the plan (`tables_of`).
    pub fn open(w: &PlanBlockWriter) -> (r: Option<BlockColumns>)
        ensures
            r matches Some(p) ==> p.wf() && p.len == w.block_len && tables_right(p.tables@, *w)
                && p.late is None && p.own@ is None && p.plugin@ is None,
    {
        proof {
            reveal(BlockColumns::wf);
            reveal(laid_out);
        }
        let tables = tables_of(w)?;
        let mut i: usize = 0;
        while i < tables.len()
            invariant
                i <= tables@.len() && forall|k: int|
                    0 <= k < i ==> empty_fits(#[trigger] tables@[k]),
            decreases tables@.len() - i,
        {
            if let ColumnContent::List(x, _) = tables[i].what {
                if x.n as usize > tables[i].at.n {
                    return None;
                }
            }
            if let ColumnContent::Whole(_, n) = tables[i].what {
                if n > tables[i].at.n {
                    return None;
                }
            }
            if let ColumnContent::Cut(_, n) = tables[i].what {
                if n > tables[i].at.n {
                    return None;
                }
            }
            if let ColumnContent::Beside(x) = tables[i].what {
                if x.n as usize > tables[i].at.n {
                    return None;
                }
            }
            if !check_kind_allowed(&tables[i]) || !check_word_fits(
                tables[i].at.kind,
                empty_word(tables[i].what),
            ) {
                return None;
            }
            i += 1;
        }
        Some(
            BlockColumns {
                tables,
                len: w.block_len,
                late: None,
                own: Ghost(None),
                plugin: Ghost(None),
            },
        )
    }
}

/// The empty word of a table, by `column_end`: -1 in a table of cells, the number itself in a table
/// that is the same in every record, and 0 in every other.
fn empty_word(w: ColumnContent) -> (v: i64)
    ensures
        column_end(w, (0, 0, 0)).1 == v && (w is List || w is Whole || w is Cut || w is Beside
            || column_end(w, (0, 0, 0)).0 == 0),
{
    proof {
        if let ColumnContent::Unit(_, x) = w {
            vstd::arithmetic::mul::lemma_mul_basics(x.keeps as int);
        }
    }
    match w {
        ColumnContent::Slots(_, _) => -1,
        ColumnContent::Word(v) => v,
        _ => 0,
    }
}

/// Only a client input's table may consist of bytes (`kind_allowed`). The table's empty word is a
/// word of its kind. The column of a list or of a whole input is at least as long as the list or
/// the input.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn empty_fits(t: BlockColumn) -> bool {
    &&& kind_allowed(t) && fits(t.at.kind, column_end(t.what, (0, 0, 0)).1)
    &&& match t.what {
        ColumnContent::List(x, _) => x.n <= t.at.n,
        ColumnContent::Whole(_, n) => n <= t.at.n,
        ColumnContent::Cut(_, n) => n <= t.at.n,
        ColumnContent::Beside(x) => x.n <= t.at.n,
        _ => true,
    }
}

/// **Where the used words of a plan's block end**. After them, each column holds its empty word.
#[derive(Clone, Copy)]
pub struct ColumnEnds {
    /// What the last record used of every column but the late one.
    used: Used,
    /// How many words of the late column are used: those of the last record that got its late
    /// tokens.
    late: usize,
}

impl ColumnEnds {
    /// `b` is a block of plan `p` whose used words end there.
    // verus-lint: allow(bytes): the block's bytes, which the writer fills
    pub closed spec fn ends(self, b: Seq<u8>, p: BlockColumns) -> bool {
        &&& b.len() == p.len
        &&& ends_are(
            b,
            p.tables@,
            (self.used.requests as int, self.used.steps as int, self.used.outputs as int),
            (p.late_at(), self.late as int),
        )
        &&& p.own@ matches Some(s) ==> (s.stands)(b, self.used.requests as int)
    }
}

/// The one block of a plan (see the module). It has no `Clone`: its bytes are in one place, here or
/// in the record that they were lent to.
pub struct ReusedBlock {
    bytes: Vec<u8>,
    ends: ColumnEnds,
}

/// The empty block of a plan: every word of every column is the empty one.
fn empty_block(p: &BlockColumns) -> (b: Vec<u8>)
    requires
        p.wf(),
    ensures
        b@.len() == p.len && ends_are(b@, p.tables@, (0, 0, 0), (p.late_at(), 0)),
{
    proof {
        reveal(BlockColumns::wf);
        reveal(laid_out);
    }
    let mut b: Vec<u8> = vec![0u8; p.len];
    let ghost (ts, cs) = (p.tables@, columns(p.tables@));
    let mut i: usize = 0;
    proof {
        assert forall|k: int| 0 <= k < ts.len() implies empty_from(
            b@,
            (#[trigger] ts[k]).at,
            0,
            0,
        ) by {
            assert(cs[k].wf(b@.len() as int));
            lemma_zeros(b@, cs[k]);
        }
    }
    while i < p.tables.len()
        invariant
            p.wf() && i <= ts.len() && ts == p.tables@ && cs == columns(ts) && b@.len() == p.len,
            forall|k: int| 0 <= k < i ==> column_ends_at(b@, #[trigger] ts[k], (0, 0, 0)),
            forall|k: int| i <= k < ts.len() ==> empty_from(b@, (#[trigger] ts[k]).at, 0, 0),
        decreases ts.len() - i,
    {
        let t = &p.tables[i];
        let ghost mid = b@;
        proof {
            reveal(BlockColumns::wf);
            reveal(laid_out);
            assert(cs[i as int].wf(b@.len() as int) && empty_fits(ts[i as int]));
        }
        let empty = empty_word(t.what);
        if empty != 0 {
            fill(b.as_mut_slice(), &t.at, 0, t.at.n, empty);
            proof {
                reveal(BlockColumns::wf);
                reveal(laid_out);
                assert forall|k: int| 0 <= k < i implies column_ends_at(
                    b@,
                    #[trigger] ts[k],
                    (0, 0, 0),
                ) by {
                    assert(apart(cs[i as int], cs[k]) && cs[k].wf(mid.len() as int)
                        && column_ends_at(mid, ts[k], (0, 0, 0)));
                    reveal(column_ends_at);
                    let (end, empty) = column_end(ts[k].what, (0, 0, 0));
                    lemma_empty_stays(mid, b@, cs[i as int], cs[k], end, empty);
                }
                assert forall|k: int| i < k < ts.len() implies empty_from(
                    b@,
                    (#[trigger] ts[k]).at,
                    0,
                    0,
                ) by {
                    assert(apart(cs[i as int], cs[k]) && cs[k].wf(mid.len() as int));
                    lemma_empty_stays(mid, b@, cs[i as int], cs[k], 0, 0);
                }
            }
        }
        proof {
            assert(column_ends_at(b@, ts[i as int], (0, 0, 0))) by {
                reveal(column_ends_at);
                reveal(empty_from);
            }
        }
        i += 1;
    }
    b
}

impl ReusedBlock {
    /// It is a block of plan `p`, whose columns end where the last record left them.
    pub closed spec fn inv(&self, p: BlockColumns) -> bool {
        self.ends.ends(self.bytes@, p)
    }

    /// Its last record had as many batched requests, tokens and outputs as `rows`.
    pub closed spec fn counts_match<R: BatchSource>(&self, batch: &R) -> bool {
        used_by(batch) == (
            self.ends.used.requests as int,
            self.ends.used.steps as int,
            self.ends.used.outputs as int,
        )
    }

    /// Its bytes.
    // verus-lint: allow(bytes): the block's bytes, which the writer fills
    pub closed spec fn block(&self) -> Seq<u8> {
        self.bytes@
    }

    /// How much of the block a record uses depends on the batch alone, not on the values.
    pub proof fn lemma_used_same<R: BatchSource, S: BatchSource>(&self, a: &R, b: &S)
        requires
            self.counts_match(a) && a.batch() == b.batch(),
        ensures
            self.counts_match(b),
    {
    }

    /// The empty block of plan `p`, made once, at verified startup. `w` is the plan's own writer,
    /// if it has one.
    pub fn of<W: TableWriter>(p: &BlockColumns, w: &Option<PluginTableWriter<W>>) -> (k:
        ReusedBlock)
        requires
            p.wf() && writer_right(*w) && p.own@ == says_of(*w),
        ensures
            k.inv(*p),
    {
        let mut bytes = empty_block(p);
        if let Some(w) = w {
            let ghost old = bytes@;
            proof {
                reveal(BlockColumns::wf);
                assert(w.says().plan.len == p.len) by {
                    reveal(WriterClaims::beside);
                }
            }
            w.open_in(bytes.as_mut_slice());
            proof {
                w.says().lemma_ends_stay(p.tables@, old, bytes@, (0, 0, 0), (p.late_at(), 0));
            }
        }
        ReusedBlock {
            bytes,
            ends: ColumnEnds { used: Used { requests: 0, steps: 0, outputs: 0 }, late: 0 },
        }
    }

    /// Its bytes and where they end, for the record that they go out with.
    pub(in super::super) fn lend(self) -> (r: (Vec<u8>, ColumnEnds))
        ensures
            r.0@ == self.block(),
            forall|p: BlockColumns| #[trigger] self.inv(p) ==> r.1.ends(r.0@, p),
    {
        (self.bytes, self.ends)
    }

    /// The block again, from what `lend` gave.
    pub(in super::super) fn back(bytes: Vec<u8>, ends: ColumnEnds) -> (k: ReusedBlock)
        ensures
            forall|p: BlockColumns| #[trigger] ends.ends(bytes@, p) ==> k.inv(p),
    {
        ReusedBlock { bytes, ends }
    }

    /// The bytes.
    pub fn bytes(&self) -> (b: &[u8])
        ensures
            b@ == self.block(),
    {
        self.bytes.as_slice()
    }

    /// **Writes the block of a record of its plan `p`**, except for the late tokens. Every other
    /// table then says what `rows` say, and the late one keeps the tokens of an older record until
    /// `write_late_tokens`. Only the record's own words are written, and those that the last record
    /// used beyond them. The plan's own writer `w` overwrites what it left there itself.
    pub fn write_record<R: BatchSource, W: TableWriter>(
        &mut self,
        p: &BlockColumns,
        w: &Option<PluginTableWriter<W>>,
        batch: &R,
    ) -> (used: Used)
        requires
            old(self).inv(*p) && p.wf() && batch.wf() && all_room(p.tables@, batch, p.late_at()),
            writer_right(*w) && p.own@ == says_of(*w) && batch_for(p.own@, batch),
            tokens_before(batch.batch(), batch.batch().requests@.len() as int) <= i32::MAX,
            forall|s: int|
                0 <= s < batch.batch().requests@.len()
                    ==> #[trigger] batch.batch().requests@[s].outputs_inside(),
        ensures
            final(self).inv(*p) && final(self).block().len() == p.len,
            tables_match_batch(final(self).block(), p.tables@, batch, p.late_at())
                && final(self).counts_match(batch),
            used_by(batch) == (used.requests as int, used.steps as int, used.outputs as int),
            p.own@ is None ==> only_columns(
                old(self).block(),
                final(self).block(),
                columns(p.tables@),
            ),
            p.own@ matches Some(s) ==> (s.written)(
                final(self).block(),
                seen_of(batch.said(s.store as int), batch.batch()),
            ),
    {
        let was = self.ends.used;
        if let Some(w) = w {
            let ghost old = self.bytes@;
            proof {
                assert(w.says().beside(p.tables@, p.len as int)) by {
                    reveal(BlockColumns::wf);
                }
                assert(w.says().plan.len == p.len) by {
                    reveal(WriterClaims::beside);
                }
            }
            w.write_in(self.bytes.as_mut_slice(), batch, was.requests);
            proof {
                w.says().lemma_ends_stay(
                    p.tables@,
                    old,
                    self.bytes@,
                    (was.requests as int, was.steps as int, was.outputs as int),
                    (p.late_at(), self.ends.late as int),
                );
            }
        }
        let ghost mid = self.bytes@;
        proof {
            reveal(BlockColumns::wf);
            reveal(laid_out);
            reveal(tables_match_batch);
            reveal(all_room);
        }
        let now = write_block(
            self.bytes.as_mut_slice(),
            p.tables.as_slice(),
            batch,
            &was,
            p.late_table(),
            Ghost(self.ends.late as int),
        );
        self.ends.used = now;
        proof {
            if let Some(s) = p.own@ {
                s.lemma_stays(p.tables@, mid, self.bytes@);
            }
        }
        now
    }

    /// **Lets the plan's own table `t` write its columns** for a record of `batch`, before the
    /// engine writes its tables (`write_record`). They lie beside the engine's, so those still end
    /// where the last record left them.
    pub fn write_table<R: BatchSource, T: BlockTable>(
        &mut self,
        p: &BlockColumns,
        t: &PluginBlockTable<T>,
        batch: &R,
    )
        requires
            old(self).inv(*p) && batch.wf() && t.beside(p.tables@, p.len as int) && p.own@ is None,
        ensures
            final(self).inv(*p) && final(self).block().len() == old(self).block().len(),
            table_held(claims_of(Some(*t)), final(self).block(), batch.batch()),
            forall|b: &R| old(self).counts_match(b) ==> #[trigger] final(self).counts_match(b),
    {
        let ghost old = *self;
        proof {
            t.lemma_beside(p.tables@, p.len as int);
        }
        t.write_in(self.bytes.as_mut_slice(), batch, Ghost(p.tables@));
        proof {
            lemma_held_is_written(*t, self.bytes@, batch.batch());
            self.lemma_columns_beside(old, *p, t.columns@);
        }
    }

    /// The block `old` with words written in columns `cs` beside the plan's tables is still a block
    /// of the plan, and its tables end where they did.
    proof fn lemma_columns_beside(self, old: ReusedBlock, p: BlockColumns, cs: Seq<Column>)
        requires
            old.inv(p) && p.own@ is None && self.ends == old.ends,
            laid_out(columns(p.tables@) + cs, p.len as int),
            only_columns(old.block(), self.block(), cs),
        ensures
            self.inv(p) && self.block().len() == old.block().len(),
    {
        let used = self.ends.used;
        lemma_ends_beside(
            p.tables@,
            cs,
            old.bytes@,
            self.bytes@,
            (used.requests as int, used.steps as int, used.outputs as int),
            (p.late_at(), self.ends.late as int),
        );
        assert(self.bytes@.len() == old.bytes@.len()) by {
            reveal(only_columns);
        }
    }

    /// The words of the plan's own table `t`, if it has one, stand in the block as they stood in
    /// `old`, after which only the engine's tables were written.
    pub(super) proof fn lemma_table_stays<T: BlockTable>(
        self,
        old: ReusedBlock,
        p: BlockColumns,
        t: Option<PluginBlockTable<T>>,
        batch: Batch,
    )
        requires
            self.inv(p),
            t matches Some(x) ==> x.beside(p.tables@, p.len as int) && only_columns(
                old.block(),
                self.block(),
                columns(p.tables@),
            ) && table_held(claims_of(t), old.block(), batch),
        ensures
            table_held(claims_of(t), self.block(), batch),
    {
        lemma_claims_beside(t, p.tables@, p.len as int);
        if t is Some {
            assert(old.block().len() == p.len) by {
                reveal(only_columns);
            }
            lemma_held_stays(claims_of(t), p.tables@, (old.block(), self.block()), batch);
        }
    }

    /// **Writes the late tokens of that record** into the late table `k`; they are the one input of
    /// `rows`. They replace the tokens of the last record that had such, and nothing of those is
    /// left after them.
    pub fn write_late_tokens<R: BatchSource>(&mut self, p: &BlockColumns, k: usize, batch: &R)
        requires
            old(self).inv(*p) && p.wf() && batch.wf() && old(self).counts_match(batch)
                && p.late is Some && k == p.late_at(),
            room_in(
                BlockColumn { at: p.tables@[k as int].at, what: ColumnContent::Leaf(0, false, 0) },
                batch,
            ),
            forall|s: int|
                0 <= s < batch.batch().requests@.len()
                    ==> #[trigger] batch.batch().requests@[s].outputs_inside(),
        ensures
            final(self).inv(*p) && final(self).block().len() == old(self).block().len() && only(
                old(self).block(),
                final(self).block(),
                p.tables@[k as int].at,
            ),
            says(
                final(self).block(),
                BlockColumn { at: p.tables@[k as int].at, what: ColumnContent::Leaf(0, false, 0) },
                batch,
            ),
            wrote_stays(p.own@, old(self).block(), final(self).block()),
    {
        let ghost old = self.bytes@;
        proof {
            reveal(BlockColumns::wf);
        }
        let (used, late) = (self.ends.used, self.ends.late);
        write_late(
            self.bytes.as_mut_slice(),
            p.tables.as_slice(),
            k,
            batch,
            late,
            used.steps,
            Ghost((used.requests as int, used.steps as int, used.outputs as int)),
        );
        self.ends.late = used.steps;
        proof {
            reveal(wrote_stays);
            if let Some(s) = p.own@ {
                lemma_none_written(old, columns(p.tables@));
                lemma_one_written(old, old, self.bytes@, columns(p.tables@), k as int);
                s.lemma_stays(p.tables@, old, self.bytes@);
            }
        }
    }
}

} // verus!
