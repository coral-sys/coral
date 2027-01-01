//! **Which units the batched requests of a record read and write in a store, by the staged words.**
//! A plan that keeps a value for each request reads three words for each batched request: `from`,
//! the unit with what the request had before; `to`, the unit for what this record leaves; and
//! `has`, whether there is anything to read. `units_say` compares every row of the plan's class
//! with the words that the store gave for the batch. A live row has its own words. A
//! row after the last live one has three zeros, which name the unit that belongs to nobody and say
//! that nothing is read. `kept_block::units` writes them.
use coral_collections::ragged::Ragged;
use coral_spec::model::value::WordKindData;
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{invocation_entry, invocation_exit, PlanInvocation};
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use crate::batch::BatchEntry;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
#[cfg(verus_keep_ghost)]
use crate::frame_names::{first_token_index, BatchedRequest};
#[cfg(verus_keep_ghost)]
use {
    super::page_words::{table_word, table_words},
    coral_math::index::lemma_table_entry,
};

verus! {

/// What the kernels are told that one batched request reads: the unit, the cell in it, and whether
/// there is anything to read. Where the request writes is in a list of its own
/// (`UnitWordsByStore`).
#[derive(Clone, Copy)]
pub struct RequestStateRead {
    /// The unit with the older state.
    pub from: usize,
    /// The cell of that unit; 0 in a store whose units have one cell.
    pub cell: usize,
    /// Whether there is a state to read.
    pub has: bool,
}

/// What one store says of a record.
pub ghost struct SpecUnitWords {
    /// What each batched request reads.
    pub reads: Seq<RequestStateRead>,
    /// The units that the batched requests write, one request after the other. Each has as many as
    /// the plan's table gives it (`StoreTableSet::keeps`). The kind of the store says which of a
    /// request's steps stands in which.
    pub writes: Seq<usize>,
    /// The table of the batch tokens before which each batched request leaves a state on the way,
    /// for a plan whose kernels have one: 0, then a token index for each row of the class, live or
    /// not.
    pub cuts: Seq<usize>,
}

impl SpecUnitWords {
    /// What is said of a record whose plan does not have the store: nothing.
    // verus-lint: allow(no-new-open-spec): empty lists
    pub open spec fn nothing() -> SpecUnitWords {
        SpecUnitWords { reads: Seq::empty(), writes: Seq::empty(), cuts: Seq::empty() }
    }
}

impl SpecUnitWords {
    /// Each batched request writes the unit that it reads.
    #[verifier::opaque]
    pub open spec fn stays(self) -> bool {
        self.reads.len() == self.writes.len() && forall|d: int|
            0 <= d < self.reads.len() ==> #[trigger] self.writes[d] == self.reads[d].from
    }
}

/// **What the stores say of a record.** Each list has one entry for each store.
pub struct UnitWordsByStore {
    /// What the batched requests read.
    pub reads: Ragged<RequestStateRead>,
    /// The units that they write.
    pub writes: Ragged<usize>,
    /// The batch tokens before which they leave a state on the way. There is an entry for each
    /// store up to the last one that has such a table.
    pub cuts: Ragged<usize>,
}

impl UnitWordsByStore {
    /// The table of cuts of store `g` (`SpecUnitWords::cuts`): empty after the last store that has
    /// one.
    // verus-lint: allow(no-new-open-spec): a lookup that ends where the lists do
    pub open spec fn cuts_of(self, g: int) -> Seq<usize> {
        if g < self.cuts@.len() {
            self.cuts@[g]
        } else {
            Seq::empty()
        }
    }

    /// What each store says. If the lists differ in length, the shorter one decides how many stores
    /// there are.
    // verus-lint: allow(no-new-open-spec): two lists side by side
    pub open spec fn den(self) -> Seq<SpecUnitWords> {
        Seq::new(
            if self.reads@.len() <= self.writes@.len() {
                self.reads@.len()
            } else {
                self.writes@.len()
            },
            |g: int|
                SpecUnitWords {
                    reads: self.reads@[g],
                    writes: self.writes@[g],
                    cuts: self.cuts_of(g),
                },
        )
    }

    /// The words of no store.
    #[allow(clippy::new_without_default, reason = "as `Ragged`, which it is made of")]
    pub fn new() -> (r: UnitWordsByStore)
        ensures
            r.den() == Seq::<SpecUnitWords>::empty() && r.even(),
    {
        let r = UnitWordsByStore {
            reads: Ragged::new(),
            writes: Ragged::new(),
            cuts: Ragged::new(),
        };
        assert(r.den() =~= Seq::<SpecUnitWords>::empty());
        r
    }

    /// The first two lists are for the same number of stores, and the third is for no more.
    // verus-lint: allow(no-new-open-spec): one equation
    pub open spec fn even(self) -> bool {
        self.reads@.len() == self.writes@.len() >= self.cuts@.len()
    }

    /// How many stores there are.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.den().len(),
    {
        let (r, w) = (self.reads.rows(), self.writes.rows());
        if r <= w {
            r
        } else {
            w
        }
    }

    /// The table of cuts of store `g`.
    pub fn cuts_table(&self, g: usize) -> (c: &[usize])
        ensures
            c@ == self.cuts_of(g as int),
    {
        if g < self.cuts.rows() {
            self.cuts.row(g)
        } else {
            let none: &[usize] = &[];
            assert(none@ =~= Seq::empty());
            none
        }
    }

    /// Adds one store. Without a table of cuts the third list stays as it is, so a record whose
    /// plan has none allocates nothing for it.
    pub fn push(&mut self, reads: Vec<RequestStateRead>, writes: Vec<usize>, cuts: Vec<usize>)
        requires
            old(self).even(),
        ensures
            final(self).even() && final(self).den() == old(self).den().push(
                SpecUnitWords { reads: reads@, writes: writes@, cuts: cuts@ },
            ),
    {
        let g = self.reads.rows();
        self.reads.append_row(reads);
        self.writes.append_row(writes);
        if !cuts.is_empty() {
            // The stores before it have no table.
            while self.cuts.rows() < g
                invariant
                    self.reads@ == old(self).reads@.push(reads@) && self.writes@ == old(
                        self,
                    ).writes@.push(writes@) && g == old(self).reads@.len(),
                    old(self).cuts@.len() <= self.cuts@.len() <= g && forall|i: int|
                        0 <= i < self.cuts@.len() ==> #[trigger] self.cuts@[i] == old(self).cuts_of(
                            i,
                        ),
                decreases g - self.cuts@.len(),
            {
                self.cuts.append_row(Vec::new());
            }
            self.cuts.append_row(cuts);
        } else {
            assert(cuts@ =~= Seq::empty());
        }
        assert(self.den() =~= old(self).den().push(
            SpecUnitWords { reads: reads@, writes: writes@, cuts: cuts@ },
        ));
    }
}

/// The tables of one store in a plan. They may share a buffer with others or lie each in its own.
#[derive(Clone, Copy)]
pub struct StoreTableSet {
    /// The units that are read.
    pub from: TableAt,
    /// The units that are written, `keeps` words for each row. `word_place` says where word `j` of
    /// row `b` stands.
    pub to: TableAt,
    /// 1 where there is something to read, 0 elsewhere.
    pub has: TableAt,
    /// The cell that is read in each unit, for a plan whose kernels are told it. `None`: they read
    /// cell 0, and the store must have said so.
    pub cell: Option<TableAt>,
    /// The kind of the tables of units and of the cells.
    pub kind: WordKindData,
    /// The kind of `has`.
    pub has_kind: WordKindData,
    /// How many batched requests the class has room for, live or not: as many as the kernel reads.
    pub requests: u32,
    /// How many units each batched request is told to write.
    pub keeps: u32,
    /// The table of the batch tokens before which each batched request leaves a state on the way,
    /// and its kind of words. It has one extra entry at the front (`SpecUnitWords::cuts`). With it
    /// a batched request writes two units.
    pub cut: Option<(TableAt, WordKindData)>,
}

/// Where word `j` of row `b` stands in the table of the units that are written: row after row; or,
/// for a plan with states on the way, in two parts, first the units of these and then those of the
/// last states, each part as long as the class.
// verus-lint: allow(no-new-open-spec): one of two sums
pub open spec fn word_place(t: StoreTableSet, b: int, j: int) -> int {
    if t.cut is Some {
        b + j * t.requests
    } else {
        b * t.keeps + j
    }
}

/// **Where a plan's kernels are told what each batched request reads and writes in a store.** The
/// kind of the store says it, and verified startup checks it (`stores_opened`).
#[derive(Clone, Copy)]
pub struct StoreTables {
    /// The tables in the host's inbox, which no event writes.
    pub inbox: StoreTableSet,
    /// The parameter that says for how many batched requests the kernels run.
    pub live: u64,
    /// Where the steps of each batched request start among the batch tokens, in the inbox; `None`
    /// for a plan whose batched requests run one step each. The upload of the other tables sends it
    /// too, to the same place in each copy (`starts_copy`). The table lies in a part of the block
    /// in which some other table of the plan is judged (`states_in`, or the cells'). A table in a
    /// part of its own is refused as unjudged.
    pub starts: Option<(TableAt, WordKindData)>,
    /// The plan takes pieces of prompts together with requests that have proposed tokens
    /// (`request_stated`).
    pub pieces: bool,
}

/// **A GPU's copy of a store's tables.** The inbox has them once. Each GPU whose kernels read them
/// has a copy of its own, sent by its own upload.
#[derive(Clone, Copy)]
pub struct StoreCopy {
    /// The tables in the copy.
    pub at: StoreTableSet,
    /// The event that uploads them: its unit, and its place there.
    pub upload: (u32, u32),
}

impl StoreCopy {
    /// The upload, as a place in a record.
    // verus-lint: allow(no-new-open-spec): two casts
    pub open spec fn by(self) -> (int, int) {
        (self.upload.0 as int, self.upload.1 as int)
    }
}

/// The copies of the tables of all stores, one list for each store.
pub type StoreCopies = Ragged<StoreCopy>;

/// The buffers of the cells of all stores, one list for each store.
pub type CellBuffers = Ragged<u64>;

/// What row `b` is told that it reads: the store's words for a live row, and zeros after the last
/// live one.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the live rows do
pub open spec fn state_read_at(w: Seq<RequestStateRead>, b: int) -> (int, int, int) {
    if 0 <= b < w.len() {
        (
            w[b].from as int,
            w[b].cell as int,
            if w[b].has {
                1
            } else {
                0
            },
        )
    } else {
        (0, 0, 0)
    }
}

/// Word `i` of the units that are written: the store's, or zero after its last one.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the list does
pub open spec fn unit_at(w: Seq<usize>, i: int) -> int {
    if 0 <= i < w.len() {
        w[i] as int
    } else {
        0
    }
}

/// **The words of one store's tables, as numbers**: what its kernels are told of each row of the
/// class. What they say (`units_say`) speaks of these values alone, so the block, the inbox and
/// each copy say the same where their words are equal.
pub ghost struct UnitTableWords {
    /// The unit that each row reads, `requests` words.
    pub from: Seq<int>,
    /// The cell that each row reads in it, `requests` words, where the plan has that table.
    pub cell: Option<Seq<int>>,
    /// 1 where there is something to read, 0 elsewhere, `requests` words.
    pub has: Seq<int>,
    /// The units that the rows write, `requests * keeps` words (`word_place`).
    pub to: Seq<int>,
    /// The batch tokens before which the rows leave a state on the way, `requests + 1` words, where
    /// the plan has that table.
    pub cut: Option<Seq<int>>,
    /// Where the steps of each row start, `requests + 1` words, where the plan has that table.
    pub starts: Option<Seq<int>>,
}

/// **The words of a store's tables `t` and of its starts `s` in memory `m`**, if all of them are
/// there.
#[verifier::opaque]
pub open spec fn store_words_at(
    m: Mem,
    args: Args,
    t: StoreTableSet,
    s: Option<(TableAt, WordKindData)>,
) -> Option<UnitTableWords> {
    let n = t.requests as nat;
    let cell = match t.cell {
        Some(c) => table_words(m, args, c, t.kind, n),
        None => Some(Seq::empty()),
    };
    let cut = match t.cut {
        Some(c) => table_words(m, args, c.0, c.1, n + 1),
        None => Some(Seq::empty()),
    };
    let starts = match s {
        Some(c) => table_words(m, args, c.0, c.1, n + 1),
        None => Some(Seq::empty()),
    };
    match (
        table_words(m, args, t.from, t.kind, n),
        table_words(m, args, t.has, t.has_kind, n),
        table_words(m, args, t.to, t.kind, (t.requests * t.keeps) as nat),
        cell,
        cut,
        starts,
    ) {
        (Some(from), Some(has), Some(to), Some(c), Some(x), Some(st)) => Some(
            UnitTableWords {
                from,
                has,
                to,
                cell: if t.cell is Some {
                    Some(c)
                } else {
                    None
                },
                cut: if t.cut is Some {
                    Some(x)
                } else {
                    None
                },
                starts: if s is Some {
                    Some(st)
                } else {
                    None
                },
            },
        ),
        _ => None,
    }
}

/// Word by word, `store_words_at` holds the tables' words in `m`.
pub proof fn lemma_store_words_at(
    m: Mem,
    args: Args,
    t: StoreTableSet,
    s: Option<(TableAt, WordKindData)>,
)
    ensures
        store_words_at(m, args, t, s) matches Some(w) ==> {
            &&& w.from.len() == t.requests && w.has.len() == t.requests && w.to.len() == t.requests
                * t.keeps
            &&& (w.cell is Some <==> t.cell is Some) && (w.cut is Some <==> t.cut is Some) && (
            w.starts is Some <==> s is Some)
            &&& forall|b: int|
                0 <= b < t.requests ==> #[trigger] table_word(m, args, t.from, t.kind, b) == Some(
                    w.from[b],
                )
            &&& forall|b: int|
                0 <= b < t.requests ==> #[trigger] table_word(m, args, t.has, t.has_kind, b)
                    == Some(w.has[b])
            &&& forall|i: int|
                0 <= i < t.requests * t.keeps ==> #[trigger] table_word(m, args, t.to, t.kind, i)
                    == Some(w.to[i])
            &&& t.cell matches Some(c) ==> forall|b: int|
                0 <= b < t.requests ==> #[trigger] table_word(m, args, c, t.kind, b) == Some(
                    w.cell->0[b],
                )
            &&& t.cut matches Some(c) ==> forall|b: int|
                0 <= b <= t.requests ==> #[trigger] table_word(m, args, c.0, c.1, b) == Some(
                    w.cut->0[b],
                )
            &&& s matches Some(c) ==> forall|b: int|
                0 <= b <= t.requests ==> #[trigger] table_word(m, args, c.0, c.1, b) == Some(
                    w.starts->0[b],
                )
        },
{
    reveal(store_words_at);
    reveal(table_words);
    lemma_mul_nonnegative(t.requests as int, t.keeps as int);
}

/// Word `j` of row `b` is the store's, in a table of two parts.
// verus-lint: allow(no-new-open-spec): one word, by a name to find it with
pub open spec fn part_says(
    w: UnitTableWords,
    writes: Seq<usize>,
    room: (int, int),
    b: int,
    j: int,
) -> bool {
    w.to[b + j * room.0] == unit_at(writes, b * room.1 + j)
}

/// Each row of the class is told what it reads: the store's words for a live row (`reads`), and
/// zeros after the last one. Without a table of cells, the store gave cell 0.
#[verifier::opaque]
pub open spec fn reads_say(w: UnitTableWords, reads: Seq<RequestStateRead>, n: int) -> bool {
    forall|b: int|
        0 <= b < n ==> {
            let x = #[trigger] state_read_at(reads, b);
            &&& w.from[b] == x.0 && w.has[b] == x.2
            &&& match w.cell {
                Some(c) => c[b] == x.1,
                None => x.1 == 0,
            }
        }
}

/// Every word of the units that are written is the store's (`writes`), or zero after its last one,
/// in rows of `room.1` words; in a table of two parts, part `j` has word `j` of each of the
/// `room.0` rows.
#[verifier::opaque]
pub open spec fn writes_say(w: UnitTableWords, writes: Seq<usize>, room: (int, int)) -> bool {
    if w.cut is Some {
        forall|b: int, j: int|
            0 <= b < room.0 && 0 <= j < room.1 ==> #[trigger] part_says(w, writes, room, b, j)
    } else {
        units_listed(w.to, writes, room.0 * room.1)
    }
}

/// **What a table of units holds**, of `n` words: the units `units`, and 0 past the last one.
#[verifier::opaque]
pub open spec fn units_listed(ws: Seq<int>, units: Seq<usize>, n: int) -> bool {
    forall|i: int| 0 <= i < n ==> #[trigger] ws[i] == unit_at(units, i)
}

/// The table of the mid-prompt states has the store's numbers, for a plan that has it: one word
/// more than the class has rows.
#[verifier::opaque]
pub open spec fn cuts_say(cut: Option<Seq<int>>, cuts: Seq<usize>, n: int) -> bool {
    cut matches Some(c) ==> cuts.len() == n + 1 && forall|b: int|
        0 <= b <= n ==> #[trigger] c[b] == cuts[b] as int
}

/// **What a table of starts holds**, for `n` batched requests of room: `n + 1` words; word `b` is
/// the number of batch tokens before batched request `b`, and past the last one all of them. The
/// cell and unit tables (`words_say`, `units_say`), the writers and the laws all say it.
#[verifier::opaque]
pub open spec fn starts_say(w: Seq<int>, batch: Seq<BatchedRequest>, n: int) -> bool {
    w.len() == n + 1 && forall|b: int|
        0 <= b <= n ==> #[trigger] w[b] == first_token_index(
            batch,
            if b < batch.len() {
                b
            } else {
                batch.len() as int
            },
        )
}

/// **What the words of one store's tables say**, of a class of `room.0` rows that each write
/// `room.1` units: each row is told the unit and the cell that the store gave it to read and
/// whether there is anything to read, the units that the store gave it to write, where it leaves a
/// state on the way and where its steps start (`starts_say`; without a table of starts, each
/// batched request runs one step). The writer says it of the words that it writes
/// (`store_words_of`), the check and every reader of the words in memory (`store_words_at`).
#[verifier::opaque]
pub open spec fn units_say(
    w: Option<UnitTableWords>,
    said: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    room: (int, int),
) -> bool {
    w matches Some(w) && {
        &&& said.reads.len() <= room.0 && said.writes.len() == said.reads.len() * room.1
            && batch.len() <= room.0
        &&& w.from.len() == room.0 && w.has.len() == room.0 && w.to.len() == room.0 * room.1
        &&& (w.cell matches Some(c) ==> c.len() == room.0) && (w.cut matches Some(c) ==> c.len()
            == room.0 + 1)
        &&& reads_say(w, said.reads, room.0) && writes_say(w, said.writes, room)
        &&& cuts_say(w.cut, said.cuts, room.0)
        &&& match w.starts {
            Some(s) => starts_say(s, batch, room.0),
            None => forall|b: int| 0 <= b < batch.len() ==> (#[trigger] batch[b]).count == 1,
        }
    }
}

/// The room of the tables `t`: rows, and units that each row writes.
// verus-lint: allow(no-new-open-spec): two fields, which every reader of `units_say` unfolds
pub open spec fn room(t: StoreTableSet) -> (int, int) {
    (t.requests as int, t.keeps as int)
}

/// Where the state on the way of batched request `b` stands: before the batch token that entry `b +
/// 1` of the table names. Fewer of the request's tokens than all come before it. Nothing is said of
/// a batched request that leaves none.
// verus-lint: allow(no-new-open-spec): one entry
pub open spec fn cut_said(
    cuts: Seq<usize>,
    batch: Seq<BatchedRequest>,
    keeps: int,
    b: int,
) -> bool {
    batch[b].way matches Some(w) ==> keeps == 2 && w < batch[b].count && b + 1 < cuts.len()
        && cuts[b + 1] == first_token_index(batch, b) + w
}

/// Each batched request leaves a mid-prompt state just where the plan's kernels have such a table.
#[verifier::opaque]
pub open spec fn intermediate_states_match_table(cut: bool, batch: Seq<BatchedRequest>) -> bool {
    forall|b: int| 0 <= b < batch.len() ==> (#[trigger] batch[b]).way is Some == cut
}

/// Batched request `b` is one that a plan with the tables `t` can take. A plan that takes pieces
/// has a table of starts and takes any request. In any other plan with several units for each
/// request, and no state on the way, a request must have a state before it and no more steps than
/// units.
// verus-lint: allow(no-new-open-spec): two comparisons of one row
pub open spec fn request_stated(t: StoreTables, batch: Seq<BatchedRequest>, b: int) -> bool {
    let (n, keeps) = (batch[b].count, t.inbox.keeps);
    if t.pieces {
        keeps > 1 && t.starts is Some && t.inbox.cut is None
    } else {
        keeps == 1 || t.inbox.cut is Some || (n <= keeps && batch[b].before() is Some)
    }
}

/// `request_stated` holds of every batched request.
#[verifier::opaque]
pub open spec fn batch_stated(t: StoreTables, batch: Seq<BatchedRequest>) -> bool {
    forall|b: int| 0 <= b < batch.len() ==> #[trigger] request_stated(t, batch, b)
}

/// The table of starts in the copy `c`: at the place that it has in the inbox, in the buffer of the
/// copy.
// verus-lint: allow(no-new-open-spec): one table at the place of another, which a kind's check compares whole
pub open spec fn starts_copy(t: StoreTables, c: StoreCopy) -> Option<(TableAt, WordKindData)> {
    match t.starts {
        Some(s) => Some((TableAt { buf: c.at.to.buf, at: s.0.at }, s.1)),
        None => None,
    }
}

/// The plan has none of the stores that the library lists.
#[verifier::opaque]
pub open spec fn no_store(at: Seq<Option<StoreTables>>) -> bool {
    forall|g: int| 0 <= g < at.len() ==> #[trigger] at[g] is None
}

/// Whether the plan has none of the stores (`no_store`).
pub fn has_no_store(at: &[Option<StoreTables>]) -> (r: bool)
    ensures
        r ==> no_store(at@),
{
    let mut g: usize = 0;
    while g < at.len()
        invariant
            g <= at@.len(),
            forall|h: int| 0 <= h < g ==> #[trigger] at@[h] is None,
        decreases at@.len() - g,
    {
        if at[g].is_some() {
            return false;
        }
        g += 1;
    }
    proof {
        reveal(no_store);
    }
    true
}

/// **The parameter that says how many batched requests the kernels of a store run is the size of
/// the batch**, `n`, for each store that the plan has.
#[verifier::opaque]
pub open spec fn lives_counted(at: Seq<Option<StoreTables>>, params: Seq<i64>, n: int) -> bool {
    forall|g: int|
        0 <= g < at.len() ==> (#[trigger] at[g] matches Some(t) ==> t.live < params.len()
            && params[t.live as int] == n)
}

/// Whether `lives_counted` holds.
pub fn lives_count(at: &[Option<StoreTables>], params: &[i64], n: usize) -> (r: bool)
    ensures
        r ==> lives_counted(at@, params@, n as int),
{
    let mut g: usize = 0;
    while g < at.len()
        invariant
            g <= at@.len(),
            forall|h: int|
                0 <= h < g ==> (#[trigger] at@[h] matches Some(t) ==> t.live < params@.len()
                    && params@[t.live as int] == n),
        decreases at@.len() - g,
    {
        if let Some(t) = &at[g] {
            if t.live >= params.len() as u64 {
                return false;
            }
            let v = params[t.live as usize];
            if v < 0 || v as u64 != n as u64 {
                return false;
            }
        }
        g += 1;
    }
    proof {
        reveal(lives_counted);
    }
    true
}

/// **The batched requests are such as the tables of each store that the plan has speak of**
/// ([`batch_stated`]).
#[verifier::opaque]
pub open spec fn all_stated(at: Seq<Option<StoreTables>>, batch: Seq<BatchedRequest>) -> bool {
    forall|g: int|
        0 <= g < at.len() ==> (#[trigger] at[g] matches Some(t) ==> batch_stated(t, batch))
}

/// Whether a plan with the tables `t` can take every batched request (`batch_stated`).
fn speaks_of(t: &StoreTables, batch: &Batch) -> (r: bool)
    requires
        batch.wf(),
    ensures
        r ==> batch_stated(*t, batch.den()),
{
    let keeps = t.inbox.keeps as usize;
    if t.pieces && (keeps <= 1 || t.starts.is_none() || t.inbox.cut.is_some()) {
        return false;
    }
    proof {
        batch.lemma_batch();
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
    }
    let mut b: usize = 0;
    while b < batch.requests.len()
        invariant
            b <= batch.requests@.len() == batch.den().len() && keeps == t.inbox.keeps && batch.wf(),
            forall|x: int|
                0 <= x < batch.requests@.len() ==> {
                    let (d, r) = (#[trigger] batch.den()[x], batch.requests@[x]);
                    d.chain == r.chain@ && d.count == r.count && r.wf()
                },
            t.pieces ==> keeps > 1 && t.starts is Some && t.inbox.cut is None,
            forall|x: int| 0 <= x < b ==> #[trigger] request_stated(*t, batch.den(), x),
        decreases batch.requests@.len() - b,
    {
        let request = &batch.requests[b];
        proof {
            reveal(BatchEntry::wf);
            assert(batch.den()[b as int].chain == request.chain@ && request.wf());
        }
        let good = if t.pieces {
            true
        } else {
            // The one state of a request without a state before it is in the last place, which such
            // a plan does not read.
            keeps == 1 || t.inbox.cut.is_some() || (request.count <= keeps && request.old > 0)
        };
        if !good {
            return false;
        }
        assert(request_stated(*t, batch.den(), b as int));
        b += 1;
    }
    proof {
        reveal(batch_stated);
    }
    true
}

/// Whether the tables of each store can take every batched request (`all_stated`).
pub fn speak_of(at: &[Option<StoreTables>], batch: &Batch) -> (r: bool)
    requires
        batch.wf(),
    ensures
        r ==> all_stated(at@, batch.den()),
{
    let mut g: usize = 0;
    while g < at.len()
        invariant
            g <= at@.len() && batch.wf(),
            forall|h: int|
                0 <= h < g ==> (#[trigger] at@[h] matches Some(t) ==> batch_stated(t, batch.den())),
        decreases at@.len() - g,
    {
        if let Some(t) = &at[g] {
            if !speaks_of(t, batch) {
                return false;
            }
        }
        g += 1;
    }
    proof {
        reveal(all_stated);
    }
    true
}

/// Some store's table lies in buffer `b`.
#[verifier::opaque]
pub open spec fn states_in(at: Seq<Option<StoreTables>>, b: u64) -> bool {
    exists|g: int|
        0 <= g < at.len() && (#[trigger] at[g] matches Some(t) && (t.inbox.from.buf == b
            || t.inbox.to.buf == b || t.inbox.has.buf == b || (t.inbox.cell matches Some(c) && c.buf
            == b)))
}

/// Whether some store's table lies in buffer `b` (`states_in`).
pub fn has_state(at: &[Option<StoreTables>], b: u64) -> (r: bool)
    ensures
        r ==> states_in(at@, b),
{
    let mut g: usize = 0;
    while g < at.len()
        decreases at@.len() - g,
    {
        if let Some(t) = &at[g] {
            let by_cell = match &t.inbox.cell {
                Some(c) => c.buf == b,
                None => false,
            };
            if t.inbox.from.buf == b || t.inbox.to.buf == b || t.inbox.has.buf == b || by_cell {
                proof {
                    reveal(states_in);
                    assert(at@[g as int] is Some);
                }
                return true;
            }
        }
        g += 1;
    }
    false
}

/// **The words say it for the whole of record `st`**: at its entry, before and after each of its
/// events, and at its exit. True of the host's inbox, which no event writes. Of the GPU's copy it
/// is true only after the upload (`units_from_upload`).
#[verifier::opaque]
pub open spec fn units_in_run(
    st: PlanInvocation,
    t: (StoreTableSet, Option<(TableAt, WordKindData)>),
    w: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    &&& units_say(store_words_at(invocation_entry(st), st.args, t.0, t.1), w, batch, room(t.0))
    &&& units_say(store_words_at(invocation_exit(st), st.args, t.0, t.1), w, batch, room(t.0))
    &&& forall|u: int, e: int|
        #![trigger st.units[u].events[e]]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() ==> units_say(
            store_words_at(st.units[u].events[e].m0, st.args, t.0, t.1),
            w,
            batch,
            room(t.0),
        ) && units_say(
            store_words_at(st.units[u].events[e].m1, st.args, t.0, t.1),
            w,
            batch,
            room(t.0),
        )
}

/// Event `e` of unit `u` is the event `by` (its unit and its place there), or comes after it.
// verus-lint: allow(no-new-open-spec): one comparison of two places
pub open spec fn from_event(by: (int, int), u: int, e: int) -> bool {
    by.0 < u || by.0 == u && by.1 <= e
}

/// **The words say it from event `by` of record `st` on**: after that event, before and after each
/// later one, and at the record's exit. True of the GPU's copy, whose one writer is the upload
/// `by`. Before it the copy has the words of the record before.
#[verifier::opaque]
pub open spec fn units_from_upload(
    st: PlanInvocation,
    by: (int, int),
    t: (StoreTableSet, Option<(TableAt, WordKindData)>),
    w: SpecUnitWords,
    batch: Seq<BatchedRequest>,
) -> bool {
    &&& units_say(store_words_at(invocation_exit(st), st.args, t.0, t.1), w, batch, room(t.0))
    &&& forall|u: int, e: int|
        #![trigger st.units[u].events[e]]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() && from_event(by, u, e)
            ==> units_say(
            store_words_at(st.units[u].events[e].m1, st.args, t.0, t.1),
            w,
            batch,
            room(t.0),
        ) && ((u, e) != by ==> units_say(
            store_words_at(st.units[u].events[e].m0, st.args, t.0, t.1),
            w,
            batch,
            room(t.0),
        ))
}

/// What batched request `b` is told that it reads: the unit and the cell that the store gave for
/// it, and whether there is anything to read.
pub proof fn lemma_state_words(
    m: Mem,
    args: Args,
    t: (StoreTableSet, Option<(TableAt, WordKindData)>),
    w: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        units_say(store_words_at(m, args, t.0, t.1), w, batch, room(t.0)),
        0 <= b < w.reads.len(),
    ensures
        table_word(m, args, t.0.from, t.0.kind, b) == Some(w.reads[b].from as int),
        t.0.cell matches Some(c) ==> table_word(m, args, c, t.0.kind, b) == Some(
            w.reads[b].cell as int,
        ),
        t.0.cell is None ==> w.reads[b].cell == 0,
        table_word(m, args, t.0.has, t.0.has_kind, b) == Some(
            if w.reads[b].has {
                1int
            } else {
                0
            },
        ),
{
    reveal(units_say);
    reveal(reads_say);
    lemma_store_words_at(m, args, t.0, t.1);
    assert(state_read_at(w.reads, b) == state_read_at(w.reads, b));
}

/// What batched request `b` is told that it writes: word `j` of its own `keeps`.
pub proof fn lemma_unit_words(
    m: Mem,
    args: Args,
    t: (StoreTableSet, Option<(TableAt, WordKindData)>),
    w: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    bj: (int, int),
)
    requires
        units_say(store_words_at(m, args, t.0, t.1), w, batch, room(t.0)),
        0 <= bj.0 < w.reads.len() && 0 <= bj.1 < t.0.keeps,
    ensures
        0 <= bj.0 * t.0.keeps + bj.1 < w.writes.len(),
        table_word(m, args, t.0.to, t.0.kind, word_place(t.0, bj.0, bj.1)) == Some(
            w.writes[bj.0 * t.0.keeps + bj.1] as int,
        ),
{
    reveal(units_say);
    reveal(writes_say);
    reveal(units_listed);
    lemma_store_words_at(m, args, t.0, t.1);
    let (x, (b, j)) = (t.0, bj);
    let ws = store_words_at(m, args, t.0, t.1)->Some_0;
    let (n, k, r) = (w.reads.len() as int, x.keeps as int, x.requests as int);
    lemma_mul_nonnegative(b, k);
    lemma_mul_inequality(b + 1, n, k);
    lemma_mul_inequality(n, r, k);
    lemma_mul_is_distributive_add_other_way(k, b, 1);
    assert(0 <= b * k && b * k + k <= n * k <= r * k);
    if x.cut is Some {
        assert(part_says(ws, w.writes, room(x), b, j));
        lemma_table_entry(r, j, b, k);
        vstd::arithmetic::mul::lemma_mul_is_commutative(r, j);
    } else {
        assert(ws.to[b * k + j] == unit_at(w.writes, b * k + j));
    }
}

/// What the table of the states on the way has for batched request `b`: the batch token before
/// which it leaves one.
pub proof fn lemma_cut_word(
    m: Mem,
    args: Args,
    t: (StoreTableSet, Option<(TableAt, WordKindData)>),
    w: SpecUnitWords,
    batch: Seq<BatchedRequest>,
    b: int,
)
    requires
        units_say(store_words_at(m, args, t.0, t.1), w, batch, room(t.0)) && t.0.cut is Some,
        0 <= b < batch.len() <= t.0.requests && cut_said(w.cuts, batch, t.0.keeps as int, b)
            && batch[b].way is Some,
    ensures
        table_word(m, args, (t.0.cut->0).0, (t.0.cut->0).1, b + 1) == Some(
            first_token_index(batch, b) + batch[b].way->0,
        ),
{
    reveal(units_say);
    reveal(cuts_say);
    lemma_store_words_at(m, args, t.0, t.1);
}

/// Where the steps of row `b` start, in the table of starts `t.1`; without one, each batched
/// request runs one step.
pub proof fn lemma_start_word(
    m: Mem,
    args: Args,
    t: (StoreTableSet, Option<(TableAt, WordKindData)>),
    w: SpecUnitWords,
    batch: Seq<BatchedRequest>,
)
    requires
        units_say(store_words_at(m, args, t.0, t.1), w, batch, room(t.0)),
    ensures
        batch.len() <= t.0.requests,
        t.1 matches Some(s) ==> forall|b: int|
            0 <= b <= t.0.requests ==> #[trigger] table_word(m, args, s.0, s.1, b) == Some(
                first_token_index(
                    batch,
                    if b < batch.len() {
                        b
                    } else {
                        batch.len() as int
                    },
                ),
            ),
        t.1 is None ==> forall|b: int| 0 <= b < batch.len() ==> (#[trigger] batch[b]).count == 1,
{
    reveal(units_say);
    reveal(starts_say);
    lemma_store_words_at(m, args, t.0, t.1);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{speak_of, StoreTableSet, StoreTables};
    use crate::batch::{Batch, BatchEntry, OutputSteps};
    use coral_plan_units::paged_read::TableAt;
    use coral_spec::model::value::WordKindData::I32;
    use vstd::prelude::Ghost;

    /// A batch from pairs: how many steps each batched request had before the record, and how many
    /// it runs in it.
    fn batch(entries: &[(usize, usize)]) -> Batch {
        let entry = |&(old, count): &(usize, usize)| BatchEntry {
            first: 1,
            count,
            old,
            gives: OutputSteps::last(count, count > 0),
            way: None,
            chain: Ghost::assume_new(),
        };
        Batch {
            requests: entries.iter().map(entry).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        }
    }

    /// A request with more steps than units, or without a state before it, goes only to a plan that
    /// takes pieces. With one unit for each request any request goes.
    #[test]
    fn a_plan_is_given_the_rows_that_its_tables_speak_of() {
        let at = |x| TableAt { buf: 5, at: x };
        let tables = |keeps, starts: bool, pieces| {
            let inbox = StoreTableSet {
                from: at(0),
                to: at(8),
                has: at(16),
                cell: None,
                kind: I32,
                has_kind: I32,
                requests: 4,
                keeps,
                cut: None,
            };
            [
                None,
                Some(StoreTables {
                    inbox,
                    live: 0,
                    starts: starts.then_some((at(24), I32)),
                    pieces,
                }),
            ]
        };
        let (last, each, both) = (
            tables(1, true, false),
            tables(4, true, false),
            tables(4, true, true),
        );
        for (entries, goes) in [
            (&[(7, 4), (0, 1)][..], [true, false, true]),
            (&[(7, 4), (3, 1)], [true; 3]),
            (&[(7, 1), (7, 5)], [true, false, true]),
            (&[(7, 1), (0, 5)], [true, false, true]),
            (&[(7, 1), (0, 4)], [true, false, true]),
        ] {
            assert_eq!(
                [&last, &each, &both].map(|t| speak_of(t, &batch(entries))),
                goes,
                "{entries:?}"
            );
        }
        // A plan that takes pieces has several units for each request, and says where the requests
        // start.
        for wrong in [tables(1, true, true), tables(4, false, true)] {
            assert!(!speak_of(&wrong, &batch(&[(7, 5)])));
        }
        // It has no state on the way either.
        let mut cut = tables(4, true, true);
        if let Some(t) = &mut cut[1] {
            t.inbox.cut = Some((at(32), I32));
        }
        assert!(!speak_of(&cut, &batch(&[(7, 5)])));
        assert!(
            speak_of(&[None], &batch(&[(0, 9)])),
            "the plan does not have the store"
        );
    }
}
