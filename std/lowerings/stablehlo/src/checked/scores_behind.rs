//! **The scores of V4's search behind the step's own stores** (`lemma_behind_told`): the launch
//! stores the codes and the scales of the blocks that its rows close, and the search reads the
//! index that is then there. The contract lists for a row the entries from before the step, by a
//! port, and behind them those that the step's nodes make, one a block.
//!
//! Each half of it has its own place: that the two stores are the step's ([`super::entry_stores`]),
//! what the port shows and where the operand goes on (`super::entries::before`), how many old
//! entries there are (`super::entries::counted`), and that the bytes in the store are the nodes'
//! numbers (`super::listed_brought`). Here they are put together in the words of
//! [`crate::proofs::search_index_behind`], for one row of one launch.
#[cfg(verus_keep_ghost)]
use super::attended::{
    is_array,
    said::word,
    step::{pages_stand, rows_stand},
    tables::{call_has, lemma_flat_two},
};
#[cfg(verus_keep_ghost)]
use super::closed::{closed_are, is_row_of, seen_at};
#[cfg(verus_keep_ghost)]
use super::entries::{
    asked::{all_stand, as_step, has_room, AskedBeside},
    before::*,
    counted::*,
    EntriesSeen,
};
use super::entries_kept::EntriesFound;
#[cfg(verus_keep_ghost)]
use super::entry_stores::*;
#[cfg(verus_keep_ghost)]
use super::kept_lines::KeptAs;
#[cfg(verus_keep_ghost)]
use super::listed_brought::listed_in;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::pool::flat::lemma_param;
use super::stored_rows::StoredRowsNote;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, RunStart};
use crate::meaning::HloMeaning;
use crate::proofs::{
    paged_port::RequestOf,
    search_entries::{IndexArrays, IndexSizes},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::numbers_of,
    attention::*,
    compose::*,
    entries_shown::*,
    entry_behind::*,
    first_entries::*,
    for_some::entry_is,
    last_rows::{in_line, lemma_line_inside, lemma_on_its_page, number_at, told_at},
    lists::*,
    lists_by::*,
    norm::regrouped,
    pages_shown::rows_are,
    paged_port::word_of,
    row_store::*,
    rows::*,
    search_entries::*,
    search_index_behind::*,
    search_list::ClosedEntries,
    search_told::*,
    store::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use coral_spec::execution::{kernel_contract::OwnItems, memory::Affine};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was found
/// The two stores of one step, as the finder has them: each its note, and what the step says of it.
pub(crate) struct StoresFound {
    /// The store of the codes.
    pub codes: (StoredRowsNote, EntriesFound),
    /// That of the scales.
    pub scales: (StoredRowsNote, EntriesFound),
}

/// The sizes of the index, and the program's values that the scores read.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct ReadBehind {
    /// The sizes.
    pub z: IndexSizes,
    /// The index: the stores' values in its shape, and the lists.
    pub index: IndexArrays,
    /// How many entries each row may read, and the first row of each request.
    pub counts: (HloMeaning, HloMeaning),
    /// Each row's text, by the program's starts.
    pub who: RequestOf,
    /// The nodes that make the codes and the scales.
    pub nodes: (HloMeaning, HloMeaning),
    /// The chip.
    pub chip: int,
}

impl StoresFound {
    /// The store of the codes, and the pool that it goes to.
    pub(crate) open spec fn of_codes(self, f: ModuleValues, chip: int) -> (EntryStore, EntryPool) {
        let (k, g) = self.codes;
        (g.store(k.rows, chip), entry_pool(k, f, g.note.block as int))
    }

    /// That of the scales.
    pub(crate) open spec fn of_scales(self, f: ModuleValues, chip: int) -> (EntryStore, EntryPool) {
        let (k, g) = self.scales;
        (g.store(k.rows, chip), entry_pool(k, f, g.note.block as int))
    }

    /// **Both are stores of one step**, in a module with these values: the scales go by the very
    /// tables and slots that the codes go by.
    pub(crate) open spec fn is_step(
        self,
        (p, k): (Program, KernelContract),
        f: ModuleValues,
        chip: int,
    ) -> bool {
        let ((a, g), (b, h)) = (self.codes, self.scales);
        &&& 0 <= chip < p.chips && a.holds(f) && b.holds(f) && 0 < a.rows && a.rows == b.rows
        &&& g.note.value == a.slots && g.right((p, k), f, (a.rows, a.places, chip))
        &&& h.note.value == b.slots && h.right((p, k), f, (b.rows, b.places, chip))
        &&& h == (EntriesFound { note: h.note, ..g })
        &&& h.note.which == g.note.which && h.note.block == g.note.block
        &&& (f.m)(h.note.slots) == (f.m)(g.note.slots) && f.ty(h.note.slots) == f.ty(g.note.slots)
    }

    /// **The index is what the two stores left**, an entry a line of each: all its codes, and its
    /// one scale. Each array is its store's value in the index's shape, or that very value where
    /// the pool has this shape already.
    pub(crate) open spec fn fills(self, f: ModuleValues, x: ReadBehind) -> bool {
        let ((a, g), (b, _), z) = (self.codes, self.scales, x.z);
        &&& a.wide == z.width && a.first == 0 && a.many == z.width && b.wide == 1 && b.first == 0
            && b.many == 1
        &&& g.sizes.1 == z.stored && g.sizes.2 == z.each && z.fit()
        &&& f.ty(a.pool).element is U8 && f.ty(b.pool).element is U32 && x.index.kept == (
            Element::U8,
            Element::U32,
        )
        &&& regrouped(
            x.index.codes,
            (f.m)(a.value),
            f.ty(a.value).shape,
            Ty { element: Element::U8, shape: seq![z.stored, z.each, z.width] },
        )
        &&& regrouped(
            x.index.scales,
            (f.m)(b.value),
            f.ty(b.value).shape,
            Ty { element: Element::U32, shape: seq![z.stored, z.each] },
        )
    }

    /// The stores and the index behind them, in one launch.
    pub(crate) open spec fn behind(self, f: ModuleValues, x: ReadBehind) -> spec_fn(
        ProgramLaunch,
    ) -> IndexBehind {
        let ((a, k), (b, j)) = (self.of_codes(f, x.chip), self.of_scales(f, x.chip));
        |r: ProgramLaunch|
            IndexBehind {
                z: x.z,
                codes: a.behind(f, k, (r.m0, r.args)),
                scales: b.behind(f, j, (r.m0, r.args)),
                left: ((f.m)(self.codes.0.value), (f.m)(self.scales.0.value)),
                index: x.index,
            }
    }
}

/// The numbers that a row's entries are counted by.
pub(crate) open spec fn counts_of(s: StoresFound, f: ModuleValues, x: ReadBehind) -> StepNumbers {
    StepNumbers {
        closed: x.counts.0,
        slots: (f.m)(s.codes.1.note.slots),
        starts: x.counts.1,
        block: s.codes.1.note.block as int,
        chip: x.chip,
    }
}

/// The run of an entry's codes in the pool as it was, and its one scale.
pub(crate) open spec fn runs_of(
    (codes, scales): (super::bytes::named::Lies, super::bytes::named::Lies),
    z: IndexSizes,
) -> (EntryRun, EntryRun) {
    (
        EntryRun {
            array: codes.array(),
            of: Element::F8E4M3Fn,
            wide: z.width as int,
            first: 0,
            many: z.width as nat,
        },
        EntryRun { array: scales.array(), of: Element::F32, wide: 1, first: 0, many: 1 },
    )
}

/// The contract's two lists: the pools' entries from before the step, and the nodes' behind them.
pub(crate) open spec fn lists_of(
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, runs): (EntriesSeen, (EntryRun, EntryRun)),
) -> ListsBehind {
    let n = counts_of(s, f, x);
    let values = |pool: HloMeaning|
        EntryValues { array: pool, lists: x.index.lists, closed: x.counts.0 };
    ListsBehind {
        old: (
            old_list((t.tables(), runs.0), values((f.m)(s.codes.0.pool)), x.who, n.old(x.who)),
            old_list((t.tables(), runs.1), values((f.m)(s.scales.0.pool)), x.who, n.old(x.who)),
        ),
        nodes: x.nodes,
        many: n.many(),
        last: n.last(),
    }
}

/// **All that the check finds of a unit**, but for the two stores' bytes.
pub(crate) open spec fn is_behind(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b): (EntriesSeen, AskedBeside),
) -> bool {
    &&& s.is_step((u.p, u.k), f, x.chip) && s.fills(f, x) && same_step(
        s.of_codes(f, x.chip).0,
        (t, b),
    )
    &&& stands_in(u, (t, b)) && t.requests == x.z.texts && t.listed == x.z.pages * x.z.parts
    &&& forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> ints_hold(u.k.events[0].int_pre, r.m0, r.args)
    &&& is_array(u, x.index.lists, t.table, x.chip, seq![t.requests, t.listed])
    &&& t.table.element is I32
}

// ---------------------------------------------------------------- One launch
/// The stores of a launch are of one step, and of the index's sizes.
proof fn lemma_one_step(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b): (EntriesSeen, AskedBeside),
    r: ProgramLaunch,
)
    requires
        is_behind(u, s, f, x, (t, b)),
    ensures
        ({
            let y = (s.behind(f, x))(r);
            y.is_one_step() && y.sized()
        }),
{
    let y = (s.behind(f, x))(r);
    let ((e, k), (d, j)) = (s.of_codes(f, x.chip), s.of_scales(f, x.chip));
    assert(e.said == d.said && e.sizes == d.sizes && e.made == d.made);
    assert(y.codes.steps == y.scales.steps);
}

/// Each of the two stores is the step's, and the index is what it left.
proof fn lemma_both_stored(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b): (EntriesSeen, AskedBeside),
    r: ProgramLaunch,
)
    requires
        is_behind(u, s, f, x, (t, b)) && u.happened(r),
    ensures
        ({
            let (w, y) = (u.start(r), (s.behind(f, x))(r));
            &&& y.codes.stores_the_step(w) && y.scales.stores_the_step(w)
            &&& stores_rows(y.codes.k, y.codes.made, y.codes.a, y.left.0)
            &&& stores_rows(y.scales.k, y.scales.made, y.scales.a, y.left.1)
        }),
{
    let ((a, g), (b2, h)) = (s.codes, s.scales);
    let run = (r.args, r.m0, true, r.own);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_found_store((g, a), (u.p, u.k), f, x.chip);
    lemma_found_store((h, b2), (u.p, u.k), f, x.chip);
    let ((e, k), (d, j)) = (s.of_codes(f, x.chip), s.of_scales(f, x.chip));
    lemma_stores_the_step(e, (u.p, u.rd, u.k), (f, k), run);
    lemma_stores_the_step(d, (u.p, u.rd, u.k), (f, j), run);
}

/// The lists of pages are the step's own table, and the index has the stores' numbers.
proof fn lemma_left_is_read(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b): (EntriesSeen, AskedBeside),
    r: ProgramLaunch,
)
    requires
        is_behind(u, s, f, x, (t, b)) && u.happened(r),
        forall|w: RunStart| (#[trigger] (f.m)(s.codes.0.value)(w)).ty == f.ty(s.codes.0.value),
        forall|w: RunStart| (#[trigger] (f.m)(s.scales.0.value)(w)).ty == f.ty(s.scales.0.value),
    ensures
        (s.behind(f, x))(r).reads_what_is_left(u.start(r)),
        forall|q: int, p: int|
            0 <= q < t.requests && 0 <= p < t.listed ==> #[trigger] told_at(
                (x.index.lists)(u.start(r)),
                x.chip,
                (q, p),
            ) == HloNum::Int(word_of(t.table.array(), r.m0, r.args, q * t.listed + p)),
{
    let (w, y, z, m, args) = (u.start(r), (s.behind(f, x))(r), x.z, r.m0, r.args);
    let lists = y.codes.steps.call.xs[2];
    assert(w.exact) by {
        reveal(world);
    }
    assert(f.ty(s.codes.0.value) == f.ty(s.codes.0.pool) && f.ty(s.scales.0.value) == f.ty(
        s.scales.0.pool,
    )) by {
        reveal(StoredRowsNote::holds);
    }
    assert forall|p: int, l: int, i: int|
        0 <= p < z.stored && 0 <= l < z.each && 0 <= i < z.width implies #[trigger] number_at(
        (x.index.codes)(w),
        x.chip,
        (p, l),
        i,
    ) == ((y.left.0)(w).at)(
        x.chip,
        in_line(y.codes.k.t.shape, z.width as int, p * z.each + l, i),
    ) by {
        lemma_codes_laid((z, Element::U8), (x.index.codes, y.left.0), w, (x.chip, p, l, i));
    }
    assert forall|p: int, l: int| 0 <= p < z.stored && 0 <= l < z.each implies #[trigger] told_at(
        (x.index.scales)(w),
        x.chip,
        (p, l),
    ) == ((y.left.1)(w).at)(x.chip, in_line(y.scales.k.t.shape, 1, p * z.each + l, 0)) by {
        lemma_scales_laid((z, Element::U32), (x.index.scales, y.left.1), w, (x.chip, p, l));
    }
    assert forall|q: int, p: int|
        0 <= q < t.requests && 0 <= p < t.listed implies #[trigger] told_at(
        (x.index.lists)(w),
        x.chip,
        (q, p),
    ) == HloNum::Int(word_of(t.table.array(), m, args, q * t.listed + p)) && (lists.at)(
        x.chip,
        seq![q, p],
    ) == HloNum::Int(word_of(t.table.array(), m, args, q * t.listed + p)) by {
        let own = as_step(t, b);
        let (shape, at) = (seq![t.requests, t.listed], seq![q, p]);
        lemma_flat_two(t.requests, t.listed, q, p);
        lemma_line_inside(q, p, t.requests as int, t.listed as int);
        assert(inside(shape, at)) by {
            reveal(inside);
            assert forall|d: int| 0 <= d < 2 implies 0 <= #[trigger] at[d] < shape[d] by {
                assert(d == 0 || d == 1);
            }
        }
        assert(own.listing(m, args, q * t.listed + p) is Some) by {
            reveal(stands_in);
            reveal(pages_stand);
        }
        reveal(is_array);
        reveal(numbers_of);
    }
    reveal(IndexBehind::reads_what_is_left);
}

/// The row in the words of the step: whose it is, its position, and what its request had.
proof fn lemma_row_in_step(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b): (EntriesSeen, AskedBeside),
    (r, i, q): (ProgramLaunch, int, int),
)
    requires
        is_behind(u, s, f, x, (t, b)) && u.happened(r) && t.tables().has_row(r.m0, r.args, i, q),
    ensures
        ({
            let (y, m, args) = ((s.behind(f, x))(r).codes.steps, r.m0, r.args);
            &&& y.call.is_row_of(i, q) && 0 <= q < y.served && q < x.z.texts
            &&& y.call.position(i, q) + 1 == seen_at(as_step(t, b), m, args, (i, q))
            &&& y.had(q) == had_before((t, b), (m, args), q)
            &&& y.call.start(q) == word_of(t.starts.array(), m, args, q)
        }),
{
    let (g, m, args) = (s.codes.1, r.m0, r.args);
    let (e, k) = s.of_codes(f, x.chip);
    let z = e.said.0;
    lemma_found_store((g, s.codes.0), (u.p, u.k), f, x.chip);
    lemma_step_tables(e, (u.p, u.k), (f, k), (m, args));
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(z.first(m, args, q) is Some && z.first(m, args, q + 1) is Some) by {
        reveal(stands_in);
        reveal(rows_stand);
        assert(as_step(t, b).first(m, args, q) is Some);
    }
    assert(z.len(m, args, q) is Some) by {
        reveal(stands_in);
        reveal(super::attended::step::lengths_stand);
        assert(as_step(t, b).len(m, args, q) is Some);
    }
    reveal(call_has);
    let c = e.call((m, args));
    assert(c.start(q) == z.first(m, args, q)->0 && c.start(q + 1) == z.first(m, args, q + 1)->0
        && c.len(q) == z.len(m, args, q)->0);
}

/// The contract's lists from before the step have as many entries as are counted.
proof fn lemma_before_len(
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, runs): (EntriesSeen, (EntryRun, EntryRun)),
    (w, i): (RunStart, int),
)
    requires
        0 <= counts_of(s, f, x).old(x.who)(w, i),
    ensures
        ({
            let (of, h) = (
                lists_of(s, f, x, (t, runs)).before((w, x.chip, i)),
                counts_of(s, f, x).old(x.who)(w, i),
            );
            of.codes.len() == h && of.scales.len() == h
        }),
{
    reveal(entries_of);
}

/// The closed blocks of a row, by its position.
proof fn lemma_closed_there(
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    (i, q): (int, int),
)
    requires
        has_room(t, b, args) && all_stand((t, b), m, args) && t.tables().has_row(m, args, i, q),
    ensures
        word_of(t.closed.array(), m, args, i) == seen_at(as_step(t, b), m, args, (i, q)) / (
        b.block as int),
{
    let own = as_step(t, b);
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(own.first(m, args, q) is Some && own.first(m, args, q + 1) is Some) by {
        reveal(rows_stand);
    }
    assert(is_row_of(own, m, args, (i, q)));
    assert(word(t.closed.array(), m, args, i) == Some(
        seen_at(own, m, args, (i, q)) / (b.block as int),
    )) by {
        reveal(closed_are);
        assert(own.first(m, args, q) is Some);
    }
}

/// The blocks of a request and of a row, as multiples of a block.
proof fn lemma_cut_numbers(block: int, (h, had): (int, int), (n, seen): (int, int))
    requires
        0 < block && block * h <= had < block * h + block && n == seen / block,
    ensures
        h * block <= had < (h + 1) * block && n * block <= seen && n * block == block * n,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(block, h);
    vstd::arithmetic::mul::lemma_mul_is_commutative(block, n);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(block, h, 1);
    vstd::arithmetic::mul::lemma_mul_basics(block);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(seen, block);
    vstd::arithmetic::div_mod::lemma_mod_bound(seen, block);
}

/// How many blocks the request had closed and how many are closed at the row, by positions.
proof fn lemma_cut_there(
    (t, b): (EntriesSeen, AskedBeside),
    (m, args): (Mem, Args),
    (i, q): (int, int),
)
    requires
        has_room(t, b, args) && all_stand((t, b), m, args) && t.tables().sound(m, args),
        t.tables().has_row(m, args, i, q) && 0 < b.block && t.page * b.block <= u64::MAX,
    ensures
        ({
            let (h, n) = (
                word_of(b.before.array(), m, args, q),
                word_of(t.closed.array(), m, args, i),
            );
            let (had, seen) = (
                had_before((t, b), (m, args), q),
                seen_at(as_step(t, b), m, args, (i, q)),
            );
            &&& 0 <= h <= n <= t.listed * t.page && h * b.block <= had < (h + 1) * b.block
            &&& n * b.block <= seen && n * b.block == b.block * n
        }),
{
    lemma_sound_before((t, b), m, args);
    lemma_maker_there((t, b), (m, args), (i, q));
    let (h, n) = (word_of(b.before.array(), m, args, q), word_of(t.closed.array(), m, args, i));
    let had = had_before((t, b), (m, args), q);
    assert(b.block * h <= had < b.block * h + b.block) by {
        reveal(sound_before);
        assert(t.tables().is_live(args, q));
        assert(old_ones_counted((t, b), (m, args), q));
    }
    lemma_closed_there((t, b), (m, args), (i, q));
    lemma_cut_numbers(b.block as int, (h, had), (n, seen_at(as_step(t, b), m, args, (i, q))));
    assert(n <= t.listed * t.page) by {
        reveal(EntryTables::sound);
        assert(t.tables().has_row(m, args, i, q));
    }
}

/// **How the row's list is cut at the step.**
proof fn lemma_list_cut(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b, runs): (EntriesSeen, AskedBeside, (EntryRun, EntryRun)),
    (r, i): (ProgramLaunch, int),
)
    requires
        is_behind(u, s, f, x, (t, b)) && u.happened(r) && u.item(r, i),
        t.tables().has_row(r.m0, r.args, i, (x.who)(u.start(r), i)) && 0 < b.block && t.page
            * b.block <= u64::MAX,
        counts_told(
            u,
            (t, b),
            x.who,
            ({
                let n = counts_of(s, f, x);
                (n.old(x.who), n.many(), n.last())
            }),
        ),
    ensures
        ({
            let (w, y) = (u.start(r), (s.behind(f, x))(r));
            let (q, g) = ((x.who)(w, i), lists_of(s, f, x, (t, runs)));
            let h = counts_of(s, f, x).old(x.who)(w, i);
            &&& y.list_goes_on(g, w, (i, q)) && 0 <= h <= (g.many)(w, i) <= t.listed * t.page
            &&& g.before((w, x.chip, i)).codes.len() == h
        }),
{
    let (w, y, m, args) = (u.start(r), (s.behind(f, x))(r), r.m0, r.args);
    let (q, g, block) = ((x.who)(w, i), lists_of(s, f, x, (t, runs)), b.block as int);
    let own = as_step(t, b);
    lemma_row_in_step(u, s, f, x, (t, b), (r, i, q));
    assert(has_room(t, b, args) && all_stand((t, b), m, args) && t.tables().sound(m, args)) by {
        reveal(stands_in);
    }
    lemma_cut_there((t, b), (m, args), (i, q));
    let (h, n) = (word_of(b.before.array(), m, args, q), word_of(t.closed.array(), m, args, i));
    assert(h == counts_of(s, f, x).old(x.who)(w, i) && n == (g.many)(w, i) && (g.last)(w, i)
        == last_maker((t, b), (m, args), (i, q))) by {
        reveal(counts_told);
    }
    lemma_before_len(s, f, x, (t, runs), (w, i));
    assert(y.codes.closes_at(n - 1) == block * n - 1) by {
        assert((n - 1 + 1) * block == n * block);
    }
    assert(y.closing_row(q, n - 1) == (g.last)(w, i));
}

/// **A number that the port shows is that of the pool before the step**, at the line that the
/// step's table has for the entry.
proof fn lemma_old_number(
    (w, chip): (RunStart, int),
    (t, run): (EntryTables, EntryRun),
    (v, lists): (EntryValues, HloValue),
    (who, old): (RequestOf, FirstRow),
    (i, m, e): (int, int, int),
)
    requires
        0 <= m < old(w, i) <= t.listed * t.page && 0 <= e < run.many && 0 < t.page && 0 <= run.first
            && run.first + run.many <= run.wide,
        forall|p: int|
            0 <= p < t.listed ==> #[trigger] told_at(lists, chip, (who(w, i), p)) == told_at(
                (v.lists)(w),
                chip,
                (who(w, i), p),
            ),
    ensures
        (old_list((t, run), v, who, old))(w, chip, i).len() == old(w, i),
        (old_list((t, run), v, who, old))(w, chip, i)[m].get(e) == rebitten(
            w.decode,
            ((v.array)(w).at)(
                chip,
                in_line(
                    (v.array)(w).ty.shape,
                    run.wide,
                    entry_line((lists, chip), t.page, (who(w, i), m)),
                    run.first + e,
                ),
            ),
            run.array.element,
            run.of,
        ),
{
    reveal(entries_of);
    lemma_on_its_page(m, t.listed, t.page);
    let p = m / t.page;
    assert(told_at(lists, chip, (who(w, i), p)) == told_at((v.lists)(w), chip, (who(w, i), p)));
}

/// **The port's numbers are those that the two pools had before the step.**
proof fn lemma_old_read(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    (t, b, lie): (EntriesSeen, AskedBeside, (super::bytes::named::Lies, super::bytes::named::Lies)),
    (r, i): (ProgramLaunch, int),
)
    requires
        is_behind(u, s, f, x, (t, b)) && u.happened(r) && lie.0.element is U8
            && lie.1.element is U32,
        forall|w: RunStart| (#[trigger] (f.m)(s.codes.0.pool)(w)).ty == f.ty(s.codes.0.pool),
        forall|w: RunStart| (#[trigger] (f.m)(s.scales.0.pool)(w)).ty == f.ty(s.scales.0.pool),
        forall|q: int, p: int|
            0 <= q < t.requests && 0 <= p < t.listed ==> #[trigger] told_at(
                (x.index.lists)(u.start(r)),
                x.chip,
                (q, p),
            ) == HloNum::Int(word_of(t.table.array(), r.m0, r.args, q * t.listed + p)),
        0 <= (x.who)(u.start(r), i) < t.requests && 0 < t.page && 0 < x.z.width,
        0 <= counts_of(s, f, x).old(x.who)(u.start(r), i) <= t.listed * t.page,
    ensures
        ({
            let (w, g) = (u.start(r), lists_of(s, f, x, (t, runs_of(lie, x.z))));
            ((s.behind(f, x))(r)).old_is_read(g, w, (i, (x.who)(w, i)))
        }),
{
    let (w, y, c) = (u.start(r), (s.behind(f, x))(r), x.chip);
    let (q, runs) = ((x.who)(w, i), runs_of(lie, x.z));
    let (g, old) = (lists_of(s, f, x, (t, runs)), counts_of(s, f, x).old(x.who));
    let lists = y.codes.steps.call.xs[2];
    let given = g.before((w, c, i));
    lemma_before_len(s, f, x, (t, runs), (w, i));
    assert forall|p: int| 0 <= p < t.listed implies #[trigger] told_at(lists, c, (q, p)) == told_at(
        (x.index.lists)(w),
        c,
        (q, p),
    ) by {
        lemma_flat_two(t.requests, t.listed, q, p);
        assert(told_at((x.index.lists)(w), c, (q, p)) == HloNum::Int(
            word_of(t.table.array(), r.m0, r.args, q * t.listed + p),
        ));
    }
    let of = |pool: HloMeaning|
        EntryValues { array: pool, lists: x.index.lists, closed: x.counts.0 };
    let (one, two) = (of((f.m)(s.codes.0.pool)), of((f.m)(s.scales.0.pool)));
    assert forall|m: int| 0 <= m < given.codes.len() implies ({
        let line = #[trigger] y.codes.line(q, m);
        &&& forall|e: int|
            0 <= e < x.z.width ==> #[trigger] y.is_code(
                w,
                given,
                (m, e),
                ((y.codes.a.pool)(w).at)(c, in_line(y.codes.k.t.shape, y.codes.k.wide, line, e)),
            )
        &&& y.is_scale(
            w,
            given,
            m,
            ((y.scales.a.pool)(w).at)(c, in_line(y.scales.k.t.shape, y.scales.k.wide, line, 0)),
        )
    }) by {
        let line = y.codes.line(q, m);
        reveal(converted);
        lemma_old_number((w, c), (t.tables(), runs.1), (two, lists), (x.who, old), (i, m, 0));
        assert forall|e: int| 0 <= e < x.z.width implies #[trigger] y.is_code(
            w,
            given,
            (m, e),
            ((y.codes.a.pool)(w).at)(c, in_line(y.codes.k.t.shape, y.codes.k.wide, line, e)),
        ) by {
            lemma_old_number((w, c), (t.tables(), runs.0), (one, lists), (x.who, old), (i, m, e));
        }
    }
}

/// One number that a made row brings, by the word of the check.
proof fn lemma_one_brought(
    u: Lowered,
    (b, chip): (int, int),
    (new, node, which): (HloMeaning, HloMeaning, HloMeaning),
    (rows, at, many): (int, int, int),
    (kept, by): (Element, KeptAs),
    (r, q, i, e): (ProgramLaunch, int, int, int),
)
    requires
        listed_in(u, (b, chip), (new, node, which), (rows, at, many), (kept, by)),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b) && 0 <= q < rows,
        entry_is(which, u.start(r), chip, (q, i)) && 0 <= e < many,
    ensures
        by.number(u.start(r), kept, cell(new(u.start(r)), chip, q, at + e)) == cell(
            node(u.start(r)),
            chip,
            i,
            e,
        ),
{
    reveal(listed_in);
}

/// A row that is made for a row of the step is the one that the list names for it.
proof fn lemma_made_by_list(
    (s, f, x): (StoresFound, ModuleValues, ReadBehind),
    r: ProgramLaunch,
    w: RunStart,
    (q, i): (int, int),
)
    requires
        (s.behind(f, x))(r).codes.is_made_for(w, (q, i)),
    ensures
        entry_is((f.m)(s.codes.1.note.which), w, x.chip, (q, i)),
        0 <= q < s.codes.0.rows,
{
    let ((e, k), a, which) = (
        s.of_codes(f, x.chip),
        (s.behind(f, x))(r).codes,
        (f.m)(s.codes.1.note.which),
    );
    assert(a == e.behind(f, k, (r.m0, r.args)));
    assert(e.made == s.codes.0.rows && e.note == s.codes.1.note && e.chip == x.chip);
    assert(a.which == which);
    assert(a.made == s.codes.0.rows);
    assert(a.steps.call.chip == x.chip);
    assert(index_at(which(w), x.chip, q) == HloNum::Int(i));
    reveal(entry_is);
}

/// **What a made row brings reads back as the nodes' numbers.**
proof fn lemma_new_read(
    u: Lowered,
    s: StoresFound,
    f: ModuleValues,
    x: ReadBehind,
    g: ListsBehind,
    b: int,
    (r, q, i): (ProgramLaunch, int, int),
)
    requires
        s.fills(f, x) && g.nodes == x.nodes && u.happened(r) && u.item(r, i) && u.request_known(
            r,
            i,
            b,
        ),
        s.codes.1.note.which == s.scales.1.note.which && s.codes.0.rows == s.scales.0.rows,
        listed_in(
            u,
            (b, x.chip),
            ((f.m)(s.codes.0.new), x.nodes.0, (f.m)(s.codes.1.note.which)),
            (s.codes.0.rows as int, 0, x.z.width as int),
            (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
        ),
        listed_in(
            u,
            (b, x.chip),
            ((f.m)(s.scales.0.new), x.nodes.1, (f.m)(s.codes.1.note.which)),
            (s.codes.0.rows as int, 0, 1),
            (Element::U32, KeptAs::Bits(Element::F32)),
        ),
        (s.behind(f, x))(r).codes.is_made_for(u.start(r), (q, i)),
        (x.nodes.0)(u.start(r)).ty.shape.len() == 2 && (x.nodes.0)(u.start(r)).ty.shape[1]
            == x.z.width && (x.nodes.1)(u.start(r)).ty.shape.len() == 2 && (x.nodes.1)(
            u.start(r),
        ).ty.shape[1] == 1,
    ensures
        (s.behind(f, x))(r).new_reads_back(g, u.start(r), (q, i)),
{
    let (w, y, c) = (u.start(r), (s.behind(f, x))(r), x.chip);
    let own = g.made((w, c, i));
    let (which, rows) = ((f.m)(s.codes.1.note.which), s.codes.0.rows as int);
    lemma_made_by_list((s, f, x), r, w, (q, i));
    let codes = ((f.m)(s.codes.0.new), x.nodes.0, which);
    let scales = ((f.m)(s.scales.0.new), x.nodes.1, which);
    let (of_codes, of_scales) = (KeptAs::Bits(Element::F8E4M3Fn), KeptAs::Bits(Element::F32));
    assert forall|e: int| 0 <= e < x.z.width implies #[trigger] y.is_code(
        w,
        own,
        (0, e),
        cell((y.codes.a.new)(w), c, q, e),
    ) by {
        lemma_one_brought(
            u,
            (b, c),
            codes,
            (rows, 0, x.z.width as int),
            (Element::U8, of_codes),
            (r, q, i, e),
        );
        assert(own.codes[0].get(e) == cell((x.nodes.0)(w), c, i, e));
        reveal(converted);
    }
    lemma_one_brought(u, (b, c), scales, (rows, 0, 1), (Element::U32, of_scales), (r, q, i, 0));
    assert(own.scales[0].get(0) == cell((x.nodes.1)(w), c, i, 0));
    reveal(converted);
}

// ---------------------------------------------------------------- The unit
/// The two operands of node `b`: port, node, count and own items of each.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct GoesBehind {
    /// The codes.
    pub codes: (nat, nat, Affine, OwnItems),
    /// The scales.
    pub scales: (nat, nat, Affine, OwnItems),
}

/// **What the check finds of the operands and of the bytes.**
pub(crate) open spec fn reads_behind(
    u: Lowered,
    b: int,
    (s, f): (StoresFound, ModuleValues),
    x: ReadBehind,
    (t, w, lie): (EntriesSeen, AskedBeside, (super::bytes::named::Lies, super::bytes::named::Lies)),
    o: GoesBehind,
) -> bool {
    let (runs, which, rows) = (
        runs_of(lie, x.z),
        (f.m)(s.codes.1.note.which),
        s.codes.0.rows as int,
    );
    &&& x.chip == u.nodes[b].chip && u.rd.codecs == u.sem.codecs
    &&& goes_behind(u, (b, 2), o.codes, (t, w), runs.0) && goes_behind(
        u,
        (b, 3),
        o.scales,
        (t, w),
        runs.1,
    )
    &&& x.nodes == (u.nodes[o.codes.1 as int].m, u.nodes[o.scales.1 as int].m)
    &&& listed_in(
        u,
        (b, x.chip),
        ((f.m)(s.codes.0.new), x.nodes.0, which),
        (rows, 0, x.z.width as int),
        (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
    )
    &&& listed_in(
        u,
        (b, x.chip),
        ((f.m)(s.scales.0.new), x.nodes.1, which),
        (rows, 0, 1),
        (Element::U32, KeptAs::Bits(Element::F32)),
    )
}

/// The types of the pools and of the nodes' values.
pub(crate) open spec fn typed_behind(s: StoresFound, f: ModuleValues, x: ReadBehind) -> bool {
    let ((a, _), (b, _)) = (s.codes, s.scales);
    &&& forall|w: RunStart| (#[trigger] (f.m)(a.value)(w)).ty == f.ty(a.value)
    &&& forall|w: RunStart| (#[trigger] (f.m)(b.value)(w)).ty == f.ty(b.value)
    &&& forall|w: RunStart| (#[trigger] (f.m)(a.pool)(w)).ty == f.ty(a.pool)
    &&& forall|w: RunStart| (#[trigger] (f.m)(b.pool)(w)).ty == f.ty(b.pool)
    &&& forall|w: RunStart| is_wide((#[trigger] (x.nodes.0)(w)).ty, x.z.width as int)
    &&& forall|w: RunStart| is_wide((#[trigger] (x.nodes.1)(w)).ty, 1)
}

/// Rows of so many floats.
pub(crate) open spec fn is_wide(t: Ty, many: int) -> bool {
    t.shape.len() == 2 && t.shape[1] == many && crate::ir::float_format(t.element)
}

/// The three functions by which a row's entries are counted.
pub(crate) open spec fn three_of(s: StoresFound, f: ModuleValues, x: ReadBehind) -> (
    FirstRow,
    FirstRow,
    FirstRow,
) {
    let n = counts_of(s, f, x);
    (n.old(x.who), n.many(), n.last())
}

/// **The row that the step closed a block with is the reader or one that it takes from**, and the
/// row made for it reads back as the nodes' numbers.
proof fn lemma_further_read(
    u: Lowered,
    b: int,
    (s, f): (StoresFound, ModuleValues),
    x: ReadBehind,
    (t, w, lie): (EntriesSeen, AskedBeside, (super::bytes::named::Lies, super::bytes::named::Lies)),
    o: GoesBehind,
    (r, i, p, m): (ProgramLaunch, int, int, int),
)
    requires
        s.fills(f, x) && s.is_step((u.p, u.k), f, x.chip) && typed_behind(s, f, x),
        reads_behind(u, b, (s, f), x, (t, w, lie), o),
        s.codes.1.note.block == w.block && 0 < w.block,
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b),
        ({
            let (at, y, (_, many, last)) = (u.start(r), (s.behind(f, x))(r), three_of(s, f, x));
            let (q, g) = ((x.who)(at, i), lists_of(s, f, x, (t, runs_of(lie, x.z))));
            &&& goes_on_so(u, (o.codes.0, o.codes.2, o.codes.3), (many, last))
            &&& y.list_goes_on(g, at, (i, q)) && y.codes.k.block == w.block
            &&& g.before((at, x.chip, i)).codes.len() == member_count(
                r.m0,
                r.args,
                u.k.inputs[o.codes.0 as int],
                i,
            )
            &&& g.before((at, x.chip, i)).codes.len() <= m < (g.many)(at, i)
            &&& y.codes.is_made_for(at, (p, y.closing_row(q, m)))
        }),
    ensures
        ({
            let (at, y) = (u.start(r), (s.behind(f, x))(r));
            let (q, g) = ((x.who)(at, i), lists_of(s, f, x, (t, runs_of(lie, x.z))));
            y.new_reads_back(g, at, (p, y.closing_row(q, m)))
        }),
{
    let (at, y) = (u.start(r), (s.behind(f, x))(r));
    let (q, g) = ((x.who)(at, i), lists_of(s, f, x, (t, runs_of(lie, x.z))));
    let (_, many, last) = three_of(s, f, x);
    let (n, h) = (many(at, i), y.closing_row(q, m));
    lemma_maker_closes(y, g, at, (i, q), m);
    assert(o.codes.3.every == w.block) by {
        reveal(goes_on_by_blocks);
    }
    assert(made_by(last(at, i), o.codes.3.every as int, n, m) == h);
    assert(carry_eval(r.m0, r.args, u.k, o.codes.0, o.codes.2, i) == Some(n) && carry_eval(
        r.m0,
        r.args,
        u.k,
        o.codes.0,
        o.codes.3.last,
        i,
    ) == Some(last(at, i)) && 0 <= h <= i) by {
        reveal(goes_on_so);
    }
    lemma_maker_told(u, (b, 2), o.codes, (r, i), (n, last(at, i), m));
    assert(is_wide((x.nodes.0)(at).ty, x.z.width as int) && is_wide((x.nodes.1)(at).ty, 1));
    lemma_new_read(u, s, f, x, g, b, (r, p, h));
}

/// The two stores are the step's, and the scores read what they left.
proof fn lemma_stores_are_read(
    u: Lowered,
    (s, f): (StoresFound, ModuleValues),
    x: ReadBehind,
    (t, w): (EntriesSeen, AskedBeside),
    r: ProgramLaunch,
)
    requires
        is_behind(u, s, f, x, (t, w)) && typed_behind(s, f, x) && u.happened(r),
    ensures
        ({
            let (at, y) = (u.start(r), (s.behind(f, x))(r));
            &&& y.is_one_step() && y.sized() && y.reads_what_is_left(at)
            &&& y.codes.stores_the_step(at) && y.scales.stores_the_step(at)
            &&& stores_rows(y.codes.k, y.codes.made, y.codes.a, y.left.0)
            &&& stores_rows(y.scales.k, y.scales.made, y.scales.a, y.left.1)
        }),
        forall|q: int, p: int|
            0 <= q < t.requests && 0 <= p < t.listed ==> #[trigger] told_at(
                (x.index.lists)(u.start(r)),
                x.chip,
                (q, p),
            ) == HloNum::Int(word_of(t.table.array(), r.m0, r.args, q * t.listed + p)),
{
    lemma_one_step(u, s, f, x, (t, w), r);
    lemma_both_stored(u, s, f, x, (t, w), r);
    lemma_left_is_read(u, s, f, x, (t, w), r);
}

/// **One row of one launch goes on as the index's proof asks.**
proof fn lemma_row_goes_on(
    u: Lowered,
    b: int,
    (s, f): (StoresFound, ModuleValues),
    x: ReadBehind,
    (t, w, lie): (EntriesSeen, AskedBeside, (super::bytes::named::Lies, super::bytes::named::Lies)),
    o: GoesBehind,
    (r, i): (ProgramLaunch, int),
)
    requires
        is_behind(u, s, f, x, (t, w)) && typed_behind(s, f, x) && reads_behind(
            u,
            b,
            (s, f),
            x,
            (t, w, lie),
            o,
        ),
        lie.0.element is U8 && lie.1.element is U32 && 0 < x.z.width && 0 < t.page,
        0 < w.block && t.page * w.block <= u64::MAX,
        rows_are(u, t.tables().shown(runs_of(lie, x.z).0, (u.rd.codec)(Element::F8E4M3Fn)), x.who),
        counts_told(u, (t, w), x.who, three_of(s, f, x)),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b),
        ({
            let (_, many, last) = three_of(s, f, x);
            goes_on_so(u, (o.codes.0, o.codes.2, o.codes.3), (many, last))
        }),
    ensures
        ({
            let (at, g) = (u.start(r), lists_of(s, f, x, (t, runs_of(lie, x.z))));
            (s.behind(f, x))(r).row_goes_on(g, at, (i, (x.who)(at, i)))
        }),
{
    let (at, y, runs) = (u.start(r), (s.behind(f, x))(r), runs_of(lie, x.z));
    let (q, g, codec) = (
        (x.who)(at, i),
        lists_of(s, f, x, (t, runs)),
        (u.rd.codec)(Element::F8E4M3Fn),
    );
    let (old, many, last) = three_of(s, f, x);
    lemma_old_members(u, o.codes.0, (t, w, runs.0), codec, (x.who, old, many, last), (r, i));
    lemma_stores_are_read(u, (s, f), x, (t, w), r);
    lemma_list_cut(u, s, f, x, (t, w, runs), (r, i));
    lemma_row_in_step(u, s, f, x, (t, w), (r, i, q));
    lemma_old_read(u, s, f, x, (t, w, lie), (r, i));
    assert forall|p: int, m: int|
        #![trigger y.codes.is_made_for(at, (p, y.closing_row(q, m)))]
        g.before((at, y.chip(), i)).codes.len() <= m < (g.many)(at, i) && y.codes.is_made_for(
            at,
            (p, y.closing_row(q, m)),
        ) implies y.new_reads_back(g, at, (p, y.closing_row(q, m))) by {
        lemma_further_read(u, b, (s, f), x, (t, w, lie), o, (r, i, p, m));
    }
    reveal(IndexBehind::row_goes_on);
}

/// What the node is told: the index, and the two lists that go on with the step's own entries.
pub(crate) open spec fn told_behind(
    (s, f): (StoresFound, ModuleValues),
    x: ReadBehind,
    (t, lie): (EntriesSeen, (super::bytes::named::Lies, super::bytes::named::Lies)),
) -> IndexTold {
    let (g, block) = (lists_of(s, f, x, (t, runs_of(lie, x.z))), s.codes.1.note.block as int);
    IndexTold {
        z: x.z,
        index: x.index,
        closed: x.counts.0,
        who: x.who,
        codes: g.codes(block),
        scales: g.scales(block),
    }
}

/// **Each row that the node is asked for has its entries in the index that the step's own stores
/// left**, as the contract's two lists have them.
pub(crate) proof fn lemma_behind_told(
    u: Lowered,
    b: int,
    (s, f): (StoresFound, ModuleValues),
    x: ReadBehind,
    (t, w, lie): (EntriesSeen, AskedBeside, (super::bytes::named::Lies, super::bytes::named::Lies)),
    o: GoesBehind,
    rows: u64,
)
    requires
        is_behind(u, s, f, x, (t, w)) && typed_behind(s, f, x) && reads_behind(
            u,
            b,
            (s, f),
            x,
            (t, w, lie),
            o,
        ),
        lie.0.element is U8 && lie.1.element is U32 && 0 < x.z.width && 0 < t.page,
        0 < w.block && t.page * w.block <= u64::MAX,
        rows_are(u, t.tables().shown(runs_of(lie, x.z).0, (u.rd.codec)(Element::F8E4M3Fn)), x.who),
        counts_told(u, (t, w), x.who, three_of(s, f, x)),
        is_array(u, x.counts.0, t.closed, x.chip, seq![rows]) && t.closed.element is I32,
        forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) ==> 0 <= i < rows,
    ensures
        index_told(u, b, told_behind((s, f), x, (t, lie)), x.chip),
{
    let runs = runs_of(lie, x.z);
    let (g, block, told) = (
        lists_of(s, f, x, (t, runs)),
        s.codes.1.note.block as int,
        told_behind((s, f), x, (t, lie)),
    );
    let (old, many, last) = three_of(s, f, x);
    let at = s.behind(f, x);
    lemma_goes_on_so(
        u,
        (o.codes.0, o.codes.2, o.codes.3),
        (t, w, runs.0),
        (u.rd.codec)(Element::F8E4M3Fn),
        (x.who, old, many, last),
    );
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies {
        let (v, y) = (u.start(r), at(r));
        &&& y.z == told.z && y.index == told.index && y.chip() == x.chip && y.codes.k.block == block
        &&& y.row_goes_on(g, v, (i, (told.who)(v, i)))
        &&& index_at((told.closed)(v), x.chip, i) == HloNum::Int((g.many)(v, i))
    } by {
        assert(u.item(r, i) && 0 <= i < rows);
        assert(u.request_known(r, i, b)) by {
            reveal(Lowered::sources_known);
        }
        lemma_row_goes_on(u, b, (s, f), x, (t, w, lie), o, (r, i));
        lemma_old_members(
            u,
            o.codes.0,
            (t, w, runs.0),
            (u.rd.codec)(Element::F8E4M3Fn),
            (x.who, old, many, last),
            (r, i),
        );
        assert(element_bytes(r.m0, t.closed.array().begins(r.args), t.closed.element, i) is Some)
            by {
            reveal(stands_in);
            reveal(EntryTables::sound);
            assert(t.tables().has_row(r.m0, r.args, i, (x.who)(u.start(r), i)));
        }
        lemma_word_there(u, (x.counts.0, t.closed), (x.chip, rows, i), r);
    }
    lemma_told_behind(u, b, (told, g, block), at, x.chip);
}

} // verus!
