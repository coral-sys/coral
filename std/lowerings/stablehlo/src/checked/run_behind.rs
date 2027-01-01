//! **One run of a row's entries behind the step's own store of them** (`lemma_run_told`): the
//! launch stores the entries of the blocks that its rows close, and a node of the same launch reads
//! all entries that are closed at a row. The contract lists the entries from before the step, by a
//! port, and behind them the rows of the node that makes the new ones, one a block. Both are the
//! same numbers, so the node's operand is what the pool has behind the store.
//!
//! An entry may lie in parts: its codes and the bytes of its scales in one pool, its turned numbers
//! in another. Each part is a run (`RunStored`) with a store, a port and a node of its own, and
//! what is said here is said of one.
//!
//! **A row has no fewer entries in the whole list than the port shows**, and the whole list has as
//! many as blocks are closed at the row: both are said of each item, and not left to the sums of
//! the contract.
#[cfg(verus_keep_ghost)]
use super::attended::{
    said::word,
    step::rows_stand,
    tables::{call_has, lemma_flat_two},
};
#[cfg(verus_keep_ghost)]
use super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::closed::{closed_are, is_row_of, seen_at};
#[cfg(verus_keep_ghost)]
use super::entries::{
    asked::{all_stand, as_closed, as_step, has_room, AskedBeside},
    before::*,
    counted::*,
    EntriesSeen,
};
use super::entry_stores::{EntryPool, EntryStore};
#[cfg(verus_keep_ghost)]
use super::entry_stores::{lemma_step_tables, lemma_stores_the_step, table_value};
use super::kept_lines::KeptAs;
#[cfg(verus_keep_ghost)]
use super::kept_lines::lines_as;
#[cfg(verus_keep_ghost)]
use super::listed_brought::listed_in;
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::pool::flat::lemma_param;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::ByteReading,
    num::*,
    readings::{reads_by, CellReading},
    requests::*,
    unit::*,
    RunStart,
};
use crate::meaning::HloMeaning;
use crate::proofs::{entries_shown::EntryRun, paged_port::RequestOf};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::number_in,
    attention::*,
    compose::*,
    entries_shown::*,
    entry_behind::*,
    entry_powers::*,
    first_entries::*,
    for_some::entry_is,
    last_rows::{in_line, lemma_on_its_page},
    lists::*,
    lists_by::*,
    pages_shown::{read_as, rows_are},
    paged_port::{power_known, word_of},
    row_store::*,
    rows::*,
};
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    kernel_contract::*,
    memory::{Affine, Args, Mem},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_sub,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was found
/// A run of each entry's numbers, and the store that brings those of the step.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct RunStored {
    /// The store, and the pool that it goes to.
    pub store: (EntryStore, EntryPool),
    /// The module's values.
    pub f: ModuleValues,
    /// The pool as the store left it.
    pub left: HloMeaning,
    /// Where the run stands in the pool.
    pub run: EntryRun,
    /// How its integers are numbers, and the codec by which the contract reads them.
    pub read: (KeptAs, CodecId),
    /// The pages of each request's entries, how many blocks are closed at each row, and the first
    /// row of each request.
    pub tables: (HloMeaning, HloMeaning, HloMeaning),
    /// Each row's request.
    pub who: RequestOf,
    /// The node that makes the run's numbers.
    pub node: HloMeaning,
}

impl RunStored {
    /// The chip.
    pub(crate) open spec fn chip(self) -> int {
        self.store.0.chip
    }

    /// The pool as it was before the step, and the program's tables.
    pub(crate) open spec fn values(self) -> EntryValues {
        EntryValues { array: self.store.1.pool, lists: self.tables.0, closed: self.tables.1 }
    }

    /// The values by which a row's entries are counted.
    pub(crate) open spec fn counts(self) -> StepNumbers {
        StepNumbers {
            closed: self.tables.1,
            slots: (self.f.m)(self.store.0.note.slots),
            starts: self.tables.2,
            block: self.store.0.note.block as int,
            chip: self.chip(),
        }
    }

    /// How many entries a row's request had before the step.
    pub(crate) open spec fn old(self) -> FirstRow {
        self.counts().old(self.who)
    }

    /// The store and the read behind it, in one launch.
    pub(crate) open spec fn behind(self, r: ProgramLaunch) -> EntriesAfterStore {
        self.store.0.behind(self.f, self.store.1, (r.m0, r.args))
    }

    /// The run's numbers of the first `many` entries of a row's request, as `pool` has them.
    pub(crate) open spec fn entries_in(
        self,
        pool: HloMeaning,
        page: u64,
        many: FirstRow,
    ) -> ListMeaning {
        |w: RunStart, c: int, i: int|
            lines_as(
                w,
                entries_of(
                    (pool(w), self.run.wide),
                    ((self.tables.0)(w), page as int, c),
                    (self.who)(w, i),
                    (0, many(w, i)),
                ),
                (self.run.first, self.run.many as int),
                (self.run.array.element, self.read.0),
            )
    }

    /// Those from before the step, in the pool as it was.
    pub(crate) open spec fn before(self, page: u64) -> ListMeaning {
        self.entries_in(self.store.1.pool, page, self.old())
    }

    /// **All that are closed at the row, in the pool as the step's store left it.**
    pub(crate) open spec fn told(self, page: u64) -> ListMeaning {
        self.entries_in(self.left, page, self.counts().many())
    }

    /// The contract's list: the entries from before the step, and the node's rows behind them.
    pub(crate) open spec fn listed(self, page: u64) -> ListMeaning {
        gone_on_by(
            self.before(page),
            self.node,
            (self.counts().many(), self.counts().last()),
            self.store.0.note.block as int,
        )
    }

    /// The contract reads the pool's integers as the program does.
    pub(crate) open spec fn is_read(self, rd: ByteReading) -> bool {
        match self.read.0 {
            KeptAs::Bits(of) => of == self.run.of && self.read.1 == (rd.codec)(of),
            KeptAs::Power => self.run.array.element is U8 && reads_by(
                rd,
                self.read.1,
                CellReading::Power,
            ),
        }
    }

    /// The store is one of the step's entries, by the step's tables.
    #[verifier::opaque]
    pub(crate) open spec fn is_the_steps(
        self,
        u: Lowered,
        (t, b): (EntriesSeen, AskedBeside),
    ) -> bool {
        let (e, k) = self.store;
        &&& e.found((u.p, u.k), self.f, k) && same_step(e, (t, b)) && stands_in(u, (t, b))
        &&& 0 < t.page && 0 < b.block && t.page * b.block <= u64::MAX && t.table.element is I32
        &&& stores_rows(
            k.k,
            e.made,
            RowArrays { pool: k.pool, slots: e.slots_listed(self.f), new: k.new },
            self.left,
        )
        &&& forall|r: ProgramLaunch| #[trigger]
            u.happened(r) ==> ints_hold(u.k.events[0].int_pre, r.m0, r.args)
        &&& rows_are(u, t.tables().shown(self.run, self.read.1), self.who)
        &&& counts_told(
            u,
            (t, b),
            self.who,
            (self.old(), self.counts().many(), self.counts().last()),
        )
    }

    /// **The run is one of the numbers that the store brings**, and the program has the pool, the
    /// tables and as many rows as the step.
    #[verifier::opaque]
    pub(crate) open spec fn is_brought(
        self,
        (u, n): (Lowered, int),
        t: EntriesSeen,
        (shape, rows): (Seq<u64>, u64),
    ) -> bool {
        let (e, k, x) = (self.store.0, self.store.1, self.run);
        &&& holds_entries(u, (t.tables(), x), self.values(), self.chip(), (shape, rows))
        &&& entries_fit((t.tables(), x), shape) && u.rd.codecs == u.sem.codecs && self.is_read(u.rd)
        &&& k.k.t.shape == shape && k.k.wide == x.wide && k.k.first <= x.first && x.first + x.many
            <= k.k.first + k.k.many
        &&& forall|w: RunStart| (#[trigger] (self.left)(w)).ty.shape == shape
        &&& forall|w: RunStart|
            {
                let ty = (#[trigger] (self.node)(w)).ty;
                float_format(ty.element) && ty.shape.len() == 2 && ty.shape[1] == x.many
            }
        &&& listed_in(
            u,
            (n, self.chip()),
            (k.new, self.node, (self.f.m)(e.note.which)),
            (e.made as int, x.first - k.k.first, x.many as int),
            (x.array.element, self.read.0),
        )
        &&& forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < rows
    }
}

/// Operand `a` of node `n` is a port over the run's entries from before the step, and goes on with
/// the rows of the run's node, which comes before it and is on the same chip.
pub(crate) open spec fn run_goes_on(
    u: Lowered,
    (n, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
) -> bool {
    &&& 0 <= n < u.k.body.len() && 0 <= a < u.k.body[n].args.len()
    &&& u.k.body[n].args[a] == (Operand::Extended { init: o.0, body: o.1, count: o.2, own: o.3 })
    &&& o.0 < u.k.inputs.len() && o.1 < n && u.nodes[n].chip == g.chip()
    &&& u.nodes[o.1 as int].chip == g.chip() && u.nodes[o.1 as int].m == g.node
    &&& is_before_port(u.k.inputs[o.0 as int], (t, b), (g.run, g.read.1))
    &&& goes_on_by_blocks((o.2, o.3), (t, b))
}

// ---------------------------------------------------------------- What the port shows
/// Two lists that are the same for every item are shown by a port alike.
proof fn lemma_port_same(
    u: Lowered,
    (p, c): (int, int),
    of: Element,
    (x, y): (ListMeaning, ListMeaning),
)
    requires
        u.port_lists(p, c, of, x),
        forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) ==> x(u.start(r), c, i) == y(u.start(r), c, i),
    ensures
        u.port_lists(p, c, of, y),
{
    reveal(Lowered::port_lists);
}

/// The bytes of scales that the port shows are the powers that the pool's bytes name.
proof fn lemma_powers_before(
    u: Lowered,
    n: int,
    p: nat,
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)) && g.read.0 is Power,
        p < u.k.inputs.len() && is_before_port(u.k.inputs[p as int], (t, b), (g.run, g.read.1)),
    ensures
        u.port_lists(
            p as int,
            g.chip(),
            g.run.of,
            powers_list((t.tables(), g.run), g.values(), g.who, g.old()),
        ),
{
    let (own, x, codec, c) = (t.tables(), g.run, g.read.1, g.chip());
    let s = shown_before((t, b), x, codec);
    let l = powers_list((own, x), g.values(), g.who, g.old());
    reveal(RunStored::is_the_steps);
    reveal(RunStored::is_brought);
    lemma_rows_before(u, (t, b), (x, codec), g.who);
    assert(float_format(x.of) && width(x.of) == width(x.array.element)) by {
        reveal(entries_fit);
        reveal(run_fits);
    }
    assert(read_as(s, Element::U8) == x.array);
    assert(lists_the_powers(u, (s, x.array), g.who, (l, c))) by {
        reveal(lists_the_powers);
        assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
            let (w, q) = (u.start(r), (g.who)(u.start(r), i));
            &&& l(w, c, i).len() == s.many(r.m0, r.args, i, q)
            &&& forall|j: int|
                0 <= j < l(w, c, i).len() ==> (#[trigger] l(w, c, i)[j]).len() == s.dim
            &&& forall|j: int, e: int|
                0 <= j < l(w, c, i).len() && 0 <= e < s.dim ==> #[trigger] l(w, c, i)[j].get(e)
                    == power_known(
                    number_in(
                        x.array,
                        u,
                        r,
                        (s.place)(r.m0, r.args, (q, (s.from)(r.m0, r.args, i, q) + j, e)),
                    ),
                )
        } by {
            let (w, q) = (u.start(r), (g.who)(u.start(r), i));
            lemma_row_has(u, (t, b), g, (r, i));
            reveal(counts_told);
            reveal(entries_of);
            assert forall|j: int, e: int|
                0 <= j < l(w, c, i).len() && 0 <= e < s.dim implies #[trigger] l(w, c, i)[j].get(e)
                == power_known(
                number_in(
                    x.array,
                    u,
                    r,
                    (s.place)(r.m0, r.args, (q, (s.from)(r.m0, r.args, i, q) + j, e)),
                ),
            ) by {
                lemma_power_placed(
                    u,
                    (own, x, codec),
                    g.values(),
                    c,
                    (shape, rows),
                    (g.who, g.old()),
                    (r, i, j, e),
                );
            }
        }
    }
    lemma_powers_shown(u, p, (s, x.array), g.who, (l, c), x.of);
}

/// **The port shows the run's numbers in the pool as it was.**
proof fn lemma_run_before(
    u: Lowered,
    n: int,
    p: nat,
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        p < u.k.inputs.len() && is_before_port(u.k.inputs[p as int], (t, b), (g.run, g.read.1)),
    ensures
        u.port_lists(p as int, g.chip(), g.run.of, g.before(t.page)),
{
    let (own, x, c, of) = (t.tables(), g.run, g.chip(), g.run.of);
    let mine = g.before(t.page);
    match g.read.0 {
        KeptAs::Bits(_) => {
            assert(u.port_lists(p as int, c, of, old_list((own, x), g.values(), g.who, g.old())))
                by {
                reveal(RunStored::is_the_steps);
                reveal(RunStored::is_brought);
                lemma_before_listed(
                    u,
                    p,
                    (t, b, x),
                    g.values(),
                    c,
                    (shape, rows),
                    (g.who, g.old(), g.counts().many(), g.counts().last()),
                );
            }
            let l = old_list((own, x), g.values(), g.who, g.old());
            assert(g.read.0 == KeptAs::Bits(x.of)) by {
                reveal(RunStored::is_brought);
            }
            assert forall|r: ProgramLaunch, i: int|
                u.happened(r) && #[trigger] u.item(r, i) implies l(u.start(r), c, i) == mine(
                u.start(r),
                c,
                i,
            ) by {
                let (one, two) = (l(u.start(r), c, i), mine(u.start(r), c, i));
                assert(one.len() == two.len());
                assert forall|j: int| 0 <= j < one.len() implies one[j] == two[j] by {
                    assert(one[j] =~= two[j]);
                }
                assert(one =~= two);
            }
            lemma_port_same(u, (p as int, c), of, (l, mine));
        },
        KeptAs::Power => {
            lemma_powers_before(u, n, p, (t, b), g, (shape, rows));
            let l = powers_list((own, x), g.values(), g.who, g.old());
            assert forall|r: ProgramLaunch, i: int|
                u.happened(r) && #[trigger] u.item(r, i) implies l(u.start(r), c, i) == mine(
                u.start(r),
                c,
                i,
            ) by {
                let (one, two) = (l(u.start(r), c, i), mine(u.start(r), c, i));
                assert(one.len() == two.len());
                assert forall|j: int| 0 <= j < one.len() implies one[j] == two[j] by {
                    assert(one[j] =~= two[j]);
                }
                assert(one =~= two);
            }
            lemma_port_same(u, (p as int, c), of, (l, mine));
        },
    }
}

// ---------------------------------------------------------------- A row in the step
/// What the tables of a launch have of an item: it is a row of its request, and how many entries
/// the request had and the row has.
proof fn lemma_row_has(
    u: Lowered,
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (r, i): (ProgramLaunch, int),
)
    requires
        g.is_the_steps(u, (t, b)) && u.happened(r) && u.item(r, i),
    ensures
        ({
            let (w, m, args) = (u.start(r), r.m0, r.args);
            let (q, h, n) = ((g.who)(w, i), (g.old())(w, i), (g.counts().many())(w, i));
            &&& t.tables().has_row(m, args, i, q) && 0 <= q < t.requests
            &&& h == word_of(b.before.array(), m, args, q)
            &&& n == word_of(t.closed.array(), m, args, i)
            &&& 0 <= h <= n <= t.listed * t.page
        }),
{
    let (w, m, args) = (u.start(r), r.m0, r.args);
    let q = (g.who)(w, i);
    reveal(RunStored::is_the_steps);
    assert(t.tables().has_row(m, args, i, q)) by {
        reveal(rows_are);
        assert(t.tables().shown(g.run, g.read.1).is_row(m, args, i, q));
    }
    assert(has_room(t, b, args) && all_stand((t, b), m, args) && t.tables().sound(m, args)) by {
        reveal(stands_in);
    }
    lemma_sound_before((t, b), m, args);
    lemma_maker_there((t, b), (m, args), (i, q));
    reveal(counts_told);
    assert(word_of(t.closed.array(), m, args, i) <= t.listed * t.page) by {
        reveal(EntryTables::sound);
    }
}

/// **The row in the words of the step**: whose it is, how its blocks lie among its positions, and
/// which row closed the last of them.
#[verifier::opaque]
spec fn is_cut(
    y: ReadAfterStore,
    block: int,
    (i, q): (int, int),
    (h, n, last): (int, int, int),
) -> bool {
    &&& y.call.is_row_of(i, q) && 0 <= q < y.served
    &&& block * h <= y.had(q) < block * h + block && block * n <= y.call.position(i, q) + 1
    &&& last == y.call.start(q) + (block * n - 1 - y.had(q))
}

/// Such a cut is how the tables of a launch have the row.
proof fn lemma_row_cut(
    u: Lowered,
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (r, i): (ProgramLaunch, int),
)
    requires
        g.is_the_steps(u, (t, b)) && u.happened(r) && u.item(r, i),
    ensures
        ({
            let (w, s) = (u.start(r), g.counts());
            is_cut(
                g.behind(r).steps,
                b.block as int,
                (i, (g.who)(w, i)),
                ((g.old())(w, i), (s.many())(w, i), (s.last())(w, i)),
            )
        }),
{
    let (w, m, args, block) = (u.start(r), r.m0, r.args, b.block as int);
    let (q, y, own) = ((g.who)(w, i), g.behind(r).steps, as_step(t, b));
    let (e, k) = g.store;
    let z = e.said.0;
    lemma_row_has(u, (t, b), g, (r, i));
    reveal(RunStored::is_the_steps);
    lemma_step_tables(e, (u.p, u.k), (g.f, k), (m, args));
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(has_room(t, b, args) && all_stand((t, b), m, args) && t.tables().sound(m, args)) by {
        reveal(stands_in);
    }
    lemma_sound_before((t, b), m, args);
    assert(own.first(m, args, q) is Some && own.first(m, args, q + 1) is Some) by {
        reveal(rows_stand);
    }
    assert(own.len(m, args, q) is Some) by {
        reveal(super::attended::step::lengths_stand);
    }
    assert(z.first(m, args, q) is Some && z.first(m, args, q + 1) is Some && z.len(
        m,
        args,
        q,
    ) is Some);
    let c = e.call((m, args));
    assert(c.start(q) == z.first(m, args, q)->0 && c.start(q + 1) == z.first(m, args, q + 1)->0
        && c.len(q) == z.len(m, args, q)->0) by {
        reveal(call_has);
    }
    let (h, n) = (word_of(b.before.array(), m, args, q), word_of(t.closed.array(), m, args, i));
    let seen = seen_at(own, m, args, (i, q));
    assert(y.had(q) == had_before((t, b), (m, args), q) && y.call.position(i, q) + 1 == seen);
    assert(block * h <= y.had(q) < block * h + block) by {
        reveal(sound_before);
        assert(t.tables().is_live(args, q));
        assert(old_ones_counted((t, b), (m, args), q));
    }
    assert(is_row_of(own, m, args, (i, q)));
    assert(word(as_closed(t, b).up_to.array(), m, args, i) == Some(seen / block)) by {
        reveal(closed_are);
        assert(own.first(m, args, q) is Some);
    }
    lemma_fundamental_div_mod(seen, block);
    lemma_mod_bound(seen, block);
    reveal(counts_told);
    reveal(is_cut);
}

/// The row that made entry `k` is the one that closes block `k`.
proof fn lemma_closes(
    x: EntriesAfterStore,
    (i, q): (int, int),
    (h, n, last): (int, int, int),
    k: int,
)
    requires
        is_cut(x.steps, x.k.block, (i, q), (h, n, last)) && 0 < x.k.block && 0 <= k < n,
    ensures
        x.steps.call.is_row_of(i, q) && 0 <= q < x.steps.served && x.is_closed((i, q), k),
        k < h ==> x.closes_at(k) < x.steps.had(q),
        h <= k ==> x.steps.had(q) <= x.closes_at(k) && made_by(last, x.k.block, n, k)
            == x.steps.call.start(q) + (x.closes_at(k) - x.steps.had(q)),
{
    let block = x.k.block;
    reveal(is_cut);
    lemma_mul_is_commutative(block, k + 1);
    lemma_mul_is_distributive_sub(block, n, k + 1);
    assert(n - 1 - k == n - (k + 1));
    lemma_mul_is_commutative(block, n);
    lemma_mul_inequality(k + 1, n, block);
    if k < h {
        lemma_mul_is_commutative(block, h);
        lemma_mul_inequality(k + 1, h, block);
    } else {
        lemma_mul_is_commutative(block, h + 1);
        lemma_mul_is_distributive_add(block, h, 1);
        lemma_mul_basics(block);
        lemma_mul_inequality(h + 1, k + 1, block);
    }
}

// ---------------------------------------------------------------- One number
/// The store is the step's, in each launch.
proof fn lemma_run_stored(
    u: Lowered,
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    r: ProgramLaunch,
)
    requires
        g.is_the_steps(u, (t, b)) && u.happened(r),
    ensures
        ({
            let y = g.behind(r);
            &&& y.stores_the_step(u.start(r)) && stores_rows(y.k, y.made, y.a, g.left)
            &&& y.k == g.store.1.k && y.a.pool == g.store.1.pool && y.a.new == g.store.1.new
            &&& y.made == g.store.0.made && y.which == (g.f.m)(g.store.0.note.which)
            &&& y.steps.call.chip == g.chip() && y.page == t.page && y.k.block == b.block
        }),
{
    let ((e, k), run) = (g.store, (r.args, r.m0, true, r.own));
    reveal(RunStored::is_the_steps);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_stores_the_step(e, (u.p, u.rd, u.k), (g.f, k), run);
}

/// A table of the launch as a value has its words in their order.
proof fn lemma_table_word(
    at: Lies,
    (a, b): (u64, u64),
    (m, args): (Mem, Args),
    (c, q, p): (int, int, int),
)
    ensures
        (table_value(at, seq![a, b], (m, args)).at)(c, seq![q, p]) == HloNum::Int(
            word_of(at.array(), m, args, q * b + p),
        ),
{
    lemma_flat_two(a, b, q, p);
}

/// The line of an entry is the same by the program's lists and by the step's table.
proof fn lemma_same_place(
    (u, n): (Lowered, int),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
    (r, i, k): (ProgramLaunch, int, int),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        u.happened(r) && u.item(r, i) && 0 <= k < t.listed * t.page,
    ensures
        ({
            let (w, q) = (u.start(r), (g.who)(u.start(r), i));
            entry_line(((g.tables.0)(w), g.chip()), t.page as int, (q, k)) == g.behind(r).line(q, k)
        }),
{
    let (w, q, m, args) = (u.start(r), (g.who)(u.start(r), i), r.m0, r.args);
    lemma_row_has(u, (t, b), g, (r, i));
    let (y, listed) = (g.behind(r), seq![t.requests, t.listed]);
    assert(y.steps.call.xs[2] == table_value(t.table, listed, (m, args)) && y.page == t.page
        && y.steps.call.chip == g.chip()) by {
        reveal(RunStored::is_the_steps);
    }
    assert(holds_entries(u, (t.tables(), g.run), g.values(), g.chip(), (shape, rows))
        && entries_fit((t.tables(), g.run), shape) && 0 <= i < rows) by {
        reveal(RunStored::is_brought);
    }
    lemma_entry_words(u, (t.tables(), g.run), g.values(), g.chip(), (shape, rows), (r, i), (q, k));
    lemma_on_its_page(k, t.listed as int, t.page as int);
    lemma_table_word(t.table, (t.requests, t.listed), (m, args), (g.chip(), q, k / t.page as int));
}

/// **What the pool has of an entry behind the store**, number `e` of the run, by the store's own
/// words: and whether the entry's block was closed before the step, or by which row.
proof fn lemma_entry_found(
    (u, n): (Lowered, int),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
    (r, i): (ProgramLaunch, int),
    (k, e): (int, int),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        u.happened(r) && u.item(r, i) && 0 <= k < (g.counts().many())(u.start(r), i) && 0 <= e
            < g.run.many,
    ensures
        ({
            let (w, y, c, x) = (u.start(r), g.behind(r), g.chip(), g.run);
            let (q, s, h) = ((g.who)(w, i), g.counts(), (g.old())(w, i));
            let found = ((g.left)(w).at)(c, in_line(shape, x.wide, y.line(q, k), x.first + e));
            &&& (g.told(t.page))(w, c, i)[k].get(e) == g.read.0.number(w, x.array.element, found)
            &&& y.is_entry(w, (q, k, x.first + e), found)
            &&& k < h ==> y.closes_at(k) < y.steps.had(q)
            &&& h <= k ==> y.steps.had(q) <= y.closes_at(k) && made_by(
                (s.last())(w, i),
                b.block as int,
                (s.many())(w, i),
                k,
            ) == y.steps.call.start(q) + (y.closes_at(k) - y.steps.had(q))
        }),
{
    let (w, y, c, x) = (u.start(r), g.behind(r), g.chip(), g.run);
    let (q, s) = ((g.who)(w, i), g.counts());
    let cut = ((g.old())(w, i), (s.many())(w, i), (s.last())(w, i));
    lemma_row_has(u, (t, b), g, (r, i));
    lemma_row_cut(u, (t, b), g, (r, i));
    lemma_run_stored(u, (t, b), g, r);
    assert(0 < b.block) by {
        reveal(RunStored::is_the_steps);
    }
    lemma_closes(y, (i, q), cut, k);
    lemma_same_place((u, n), (t, b), g, (shape, rows), (r, i, k));
    assert(y.k.t.shape == shape && y.k.wide == x.wide && ((g.left)(w)).ty.shape == shape && 0
        <= x.first + e < x.wide) by {
        reveal(RunStored::is_brought);
        reveal(entries_fit);
        reveal(run_fits);
    }
    lemma_entry_behind(y, g.left, w, (i, q), (k, x.first + e));
    reveal(entries_of);
}

/// **An entry from before the step is read as it was**: the port's number is the one that the pool
/// has behind the store.
proof fn lemma_old_number(
    (u, n): (Lowered, int),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
    (r, i): (ProgramLaunch, int),
    (k, e): (int, int),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        u.happened(r) && u.item(r, i) && 0 <= k < (g.old())(u.start(r), i) && 0 <= e < g.run.many,
    ensures
        (g.told(t.page))(u.start(r), g.chip(), i)[k].get(e) == (g.before(t.page))(
            u.start(r),
            g.chip(),
            i,
        )[k].get(e),
{
    let (w, y, x) = (u.start(r), g.behind(r), g.run);
    lemma_row_has(u, (t, b), g, (r, i));
    lemma_run_stored(u, (t, b), g, r);
    lemma_entry_found((u, n), (t, b), g, (shape, rows), (r, i), (k, e));
    lemma_same_place((u, n), (t, b), g, (shape, rows), (r, i, k));
    assert(y.k.t.shape == shape && y.k.wide == x.wide && 0 <= x.first + e < x.wide && ((
    g.store.1.pool)(w)).ty.shape == shape) by {
        reveal(RunStored::is_brought);
        reveal(entries_fit);
        reveal(run_fits);
        reveal(holds_entries);
        reveal(crate::proofs::array_places::numbers_of);
    }
    reveal(entries_of);
}

/// One number of a made row that the store is given.
proof fn lemma_listed_at(
    u: Lowered,
    (b, chip): (int, int),
    (new, node, which): (HloMeaning, HloMeaning, HloMeaning),
    (rows, at, many): (int, int, int),
    kept: (Element, KeptAs),
    (r, p, t, e): (ProgramLaunch, int, int, int),
)
    requires
        listed_in(u, (b, chip), (new, node, which), (rows, at, many), kept),
        u.happened(r) && u.item(r, t) && u.request_known(r, t, b) && 0 <= p < rows && 0 <= e < many,
        entry_is(which, u.start(r), chip, (p, t)),
    ensures
        kept.1.number(u.start(r), kept.0, cell(new(u.start(r)), chip, p, at + e)) == cell(
            node(u.start(r)),
            chip,
            t,
            e,
        ),
{
    reveal(listed_in);
}

/// **An entry of a block that the step closed is the node's row**, of the row that closed it.
proof fn lemma_new_number(
    (u, n): (Lowered, int),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
    (r, i): (ProgramLaunch, int),
    (k, e): (int, int),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        u.happened(r) && u.item(r, i) && 0 <= e < g.run.many,
        (g.old())(u.start(r), i) <= k < (g.counts().many())(u.start(r), i),
        ({
            let (w, s) = (u.start(r), g.counts());
            let h = made_by((s.last())(w, i), b.block as int, (s.many())(w, i), k);
            u.item(r, h) && u.request_known(r, h, n)
        }),
    ensures
        ({
            let (w, s) = (u.start(r), g.counts());
            let h = made_by((s.last())(w, i), b.block as int, (s.many())(w, i), k);
            (g.told(t.page))(w, g.chip(), i)[k].get(e) == cell((g.node)(w), g.chip(), h, e)
        }),
{
    let (w, y, c, x) = (u.start(r), g.behind(r), g.chip(), g.run);
    let (q, s, at) = ((g.who)(w, i), g.counts(), x.first - g.store.1.k.first);
    let h = made_by((s.last())(w, i), b.block as int, (s.many())(w, i), k);
    let which = (g.f.m)(g.store.0.note.which);
    lemma_row_has(u, (t, b), g, (r, i));
    lemma_run_stored(u, (t, b), g, r);
    lemma_entry_found((u, n), (t, b), g, (shape, rows), (r, i), (k, e));
    let brought = (g.store.0.made as int, at, x.many as int);
    assert(y.k.brings(x.first + e) && listed_in(
        u,
        (n, c),
        (g.store.1.new, g.node, which),
        brought,
        (x.array.element, g.read.0),
    )) by {
        reveal(RunStored::is_brought);
    }
    let p = choose|p: int| #[trigger] y.is_made_for(w, (p, h));
    assert(y.is_made_for(w, (p, h)));
    assert(entry_is(which, w, c, (p, h))) by {
        reveal(entry_is);
    }
    assert(x.first + e - y.k.first == at + e);
    lemma_listed_at(
        u,
        (n, c),
        (g.store.1.new, g.node, which),
        brought,
        (x.array.element, g.read.0),
        (r, p, h, e),
    );
}

// ---------------------------------------------------------------- A row, and the node
/// What the contract's sums say of one item, and that the rows that made its new entries are
/// known where the item's request is.
proof fn lemma_makers_known(
    u: Lowered,
    (n, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (r, i, k): (ProgramLaunch, int, int),
)
    requires
        g.is_the_steps(u, (t, b)) && run_goes_on(u, (n, a), o, (t, b), g),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, n),
        (g.old())(u.start(r), i) <= k < (g.counts().many())(u.start(r), i),
    ensures
        ({
            let (w, s) = (u.start(r), g.counts());
            let h = made_by((s.last())(w, i), b.block as int, (s.many())(w, i), k);
            u.item(r, h) && u.request_known(r, h, n) && is_row((g.node)(w), g.chip(), h)
        }),
{
    let (w, s, x) = (u.start(r), g.counts(), (t, b, g.run));
    let (old, many, last) = (g.old(), s.many(), s.last());
    let h = made_by(last(w, i), b.block as int, many(w, i), k);
    reveal(RunStored::is_the_steps);
    lemma_goes_on_so(u, (o.0, o.2, o.3), x, g.read.1, (g.who, old, many, last));
    lemma_old_members(u, o.0, x, g.read.1, (g.who, old, many, last), (r, i));
    assert(o.3.every == b.block) by {
        reveal(goes_on_by_blocks);
    }
    reveal(goes_on_so);
    lemma_maker_told(u, (n, a), o, (r, i), (many(w, i), last(w, i), k));
    assert(rows_with(u.k, u.unit(r), h, h)) by {
        reveal(rows_with);
    }
    assert(u.nodes_known(r, h, n)) by {
        reveal(Lowered::request_known);
    }
    assert(u.node_known(r, h, o.1 as int)) by {
        reveal(Lowered::nodes_known);
    }
}

/// **The contract's list of a known row is what the pool has behind the store**, and every number
/// of it is one.
proof fn lemma_row_told(
    u: Lowered,
    (n, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
    (r, i): (ProgramLaunch, int),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        run_goes_on(u, (n, a), o, (t, b), g),
        u.port_lists(o.0 as int, g.chip(), g.run.of, g.before(t.page)),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, n),
    ensures
        ({
            let l = (g.told(t.page))(u.start(r), g.chip(), i);
            l == (g.listed(t.page))(u.start(r), g.chip(), i) && is_list(g.run.of, l)
        }),
{
    let (w, c, s, many) = (u.start(r), g.chip(), g.counts(), g.run.many as int);
    let (told, all, old) = (
        (g.told(t.page))(w, c, i),
        (g.listed(t.page))(w, c, i),
        (g.before(t.page))(w, c, i),
    );
    let (h, m, block) = ((g.old())(w, i), (s.many())(w, i), b.block as int);
    let maker = |k: int| made_by((s.last())(w, i), block, m, k);
    lemma_row_has(u, (t, b), g, (r, i));
    assert(g.store.0.note.block == b.block) by {
        reveal(RunStored::is_the_steps);
    }
    assert(told.len() == m && old.len() == h && all.len() == m) by {
        reveal(entries_of);
    }
    assert((g.node)(w).ty.shape.len() == 2 && (g.node)(w).ty.shape[1] == many && float_format(
        (g.node)(w).ty.element,
    ) && float_format(g.run.of)) by {
        reveal(RunStored::is_brought);
        reveal(entries_fit);
        reveal(run_fits);
    }
    assert(is_list(g.run.of, old)) by {
        reveal(Lowered::port_lists);
    }
    assert forall|k: int| 0 <= k < m implies told[k] == all[k] && forall|e: int|
        0 <= e < told[k].len() ==> is_known(g.run.of, #[trigger] told[k].get(e)) by {
        assert(told[k].len() == many);
        if k < h {
            assert(all[k] == old[k] && old[k].len() == many);
            assert forall|e: int| 0 <= e < many implies #[trigger] told[k].get(e) == old[k].get(
                e,
            ) by {
                lemma_old_number((u, n), (t, b), g, (shape, rows), (r, i), (k, e));
            }
            reveal(is_list);
        } else {
            let row = maker(k);
            assert(h + (k - h) == k);
            assert(all[k] == numbers_of_row((g.node)(w), c, row));
            lemma_makers_known(u, (n, a), o, (t, b), g, (r, i, k));
            assert forall|e: int| 0 <= e < many implies #[trigger] told[k].get(e) == all[k].get(e)
                && is_known(g.run.of, told[k].get(e)) by {
                lemma_new_number((u, n), (t, b), g, (shape, rows), (r, i), (k, e));
                reveal(is_row);
                assert(is_known((g.node)(w).ty.element, cell((g.node)(w), c, row, e)));
            }
        }
        assert(told[k] =~= all[k]);
    }
    assert(told =~= all);
    reveal(is_list);
}

/// **The operand is the run's numbers of all entries that are closed at the row**, in the pool as
/// the step's own store left it. Of each item whose request is known they are numbers, as many
/// entries as blocks are closed at it, and no fewer than the port shows.
pub(crate) proof fn lemma_run_told(
    u: Lowered,
    (n, a): (int, int),
    o: (nat, nat, Affine, OwnItems),
    (t, b): (EntriesSeen, AskedBeside),
    g: RunStored,
    (shape, rows): (Seq<u64>, u64),
)
    requires
        g.is_the_steps(u, (t, b)) && g.is_brought((u, n), t, (shape, rows)),
        run_goes_on(u, (n, a), o, (t, b), g),
    ensures
        u.operand_is(n, a, OperandMeaning::List(g.run.of, g.told(t.page))),
        forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) ==> {
                let w = u.start(r);
                let l = (g.told(t.page))(w, g.chip(), i);
                &&& l.len() == word_of(t.closed.array(), r.m0, r.args, i)
                &&& member_count(r.m0, r.args, u.k.inputs[o.0 as int], i) <= l.len()
                &&& u.request_known(r, i, n) ==> is_list(g.run.of, l)
            },
{
    reveal(tensors_at);
    let (c, s, of) = (g.chip(), g.counts(), g.run.of);
    let (old, many, last, x) = (g.old(), s.many(), s.last(), (t, b, g.run));
    lemma_run_before(u, n, o.0, (t, b), g, (shape, rows));
    assert(o.3.every == b.block) by {
        reveal(goes_on_by_blocks);
    }
    assert(g.store.0.note.block == b.block) by {
        reveal(RunStored::is_the_steps);
    }
    assert(goes_on_so(u, (o.0, o.2, o.3), (many, last))) by {
        reveal(RunStored::is_the_steps);
        lemma_goes_on_so(u, (o.0, o.2, o.3), x, g.read.1, (g.who, old, many, last));
    }
    assert(u.operand_is(n, a, OperandMeaning::List(of, g.listed(t.page)))) by {
        assert(float_format(of) && forall|w: RunStart|
            float_format((#[trigger] (g.node)(w)).ty.element)) by {
            reveal(RunStored::is_brought);
            reveal(entries_fit);
            reveal(run_fits);
        }
        lemma_extended_by(u, (n, a), o, (of, g.before(t.page)), (many, last));
    }
    assert(u.operand_is(n, a, OperandMeaning::List(of, g.told(t.page)))) by {
        reveal(Lowered::operand_is);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, n) && #[trigger] u.nodes_known(
                r,
                i,
                n,
            ) implies u.operand_there(
            (r, i),
            (n, a),
            OperandMeaning::List(of, g.told(t.page)),
            u.nodes[n].chip,
        ) by {
            assert(u.request_known(r, i, n)) by {
                reveal(Lowered::sources_known);
            }
            lemma_row_told(u, (n, a), o, (t, b), g, (shape, rows), (r, i));
            assert(u.operand_there(
                (r, i),
                (n, a),
                OperandMeaning::List(of, g.listed(t.page)),
                u.nodes[n].chip,
            ));
        }
    }
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let w = u.start(r);
        let l = (g.told(t.page))(w, c, i);
        &&& l.len() == word_of(t.closed.array(), r.m0, r.args, i)
        &&& member_count(r.m0, r.args, u.k.inputs[o.0 as int], i) <= l.len()
        &&& u.request_known(r, i, n) ==> is_list(of, l)
    } by {
        lemma_row_has(u, (t, b), g, (r, i));
        assert((g.told(t.page))(u.start(r), c, i).len() == many(u.start(r), i)) by {
            reveal(entries_of);
        }
        assert(member_count(r.m0, r.args, u.k.inputs[o.0 as int], i) == old(u.start(r), i)) by {
            reveal(RunStored::is_the_steps);
            lemma_old_members(u, o.0, x, g.read.1, (g.who, old, many, last), (r, i));
        }
        if u.request_known(r, i, n) {
            lemma_row_told(u, (n, a), o, (t, b), g, (shape, rows), (r, i));
        }
    }
}

} // verus!
