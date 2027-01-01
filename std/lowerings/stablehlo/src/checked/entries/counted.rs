//! **How many old entries a row has, and which row made its last one, by the program's own values**
//! (`lemma_counts_told`). The contract says both by the requests' lengths, and a text that finds
//! its entries by their count is given no lengths. But the store has a slot for each row, and a
//! slot is as far into its block as the row's position is. With the closed blocks that is the
//! position itself, and with the request's first row the number of positions from before the step.
#[cfg(verus_keep_ghost)]
use super::super::attended::{
    is_array,
    said::word,
    step::{rows_placed, rows_stand},
};
#[cfg(verus_keep_ghost)]
use super::super::closed::{closed_are, is_row_of, seen_at};
#[cfg(verus_keep_ghost)]
use super::super::entries_kept::{lemma_list_names_once, lemma_tables_in_run};
#[cfg(verus_keep_ghost)]
use super::super::entry_stores::{EntryPool, EntryStore};
#[cfg(verus_keep_ghost)]
use super::super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::lemma_param;
#[cfg(verus_keep_ghost)]
use super::{
    asked::{all_stand, as_closed, as_step, has_room, AskedBeside},
    before::*,
    EntriesSeen,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::launched, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::numbers_of,
    compose::*,
    entries_shown::EntryRun,
    lists::FirstRow,
    pages_shown::rows_are,
    paged_port::{word_of, RequestOf},
    store::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::{kernel_contract::ints_hold, memory::*},
    model::eval::CodecId,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_multiples_vanish},
    mul::{lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_sub},
};
use vstd::prelude::*;

verus! {

/// The values by which a program counts entries, on one chip.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct StepNumbers {
    /// How many blocks are closed at each row.
    pub closed: HloMeaning,
    /// The slot of each row, among positions.
    pub slots: HloMeaning,
    /// The first row of each request.
    pub starts: HloMeaning,
    /// Positions of a block.
    pub block: int,
    /// The chip.
    pub chip: int,
}

impl StepNumbers {
    /// How many blocks are closed at a row.
    pub(crate) open spec fn many(self) -> FirstRow {
        |w: RunStart, i: int| index_at((self.closed)(w), self.chip, i)->Int_0
    }

    /// How many positions of an open block a row sees.
    pub(crate) open spec fn open_ones(self, w: RunStart, i: int) -> int {
        (slot_of((self.slots)(w), self.chip, i) + 1) % self.block
    }

    /// The row that closed the last of its blocks.
    pub(crate) open spec fn last(self) -> FirstRow {
        |w: RunStart, i: int| i - self.open_ones(w, i)
    }

    /// How many blocks its request had closed before the step.
    pub(crate) open spec fn old(self, who: RequestOf) -> FirstRow {
        |w: RunStart, i: int|
            (self.block * index_at((self.closed)(w), self.chip, i)->Int_0 + self.open_ones(w, i) - (
            i + 1 - index_at((self.starts)(w), self.chip, who(w, i))->Int_0)) / self.block
    }
}

/// The store's facts and the port's speak of the same tables.
pub(crate) open spec fn same_step(e: EntryStore, (t, b): (EntriesSeen, AskedBeside)) -> bool {
    let (s, c) = (e.said.0, e.said.1);
    &&& s.lens == b.lens && s.starts == t.starts && s.table == t.table && s.rows == t.rows
    &&& s.served == t.served && s.requests == t.requests && s.listed == t.listed
    &&& e.sizes.2 == t.page && e.note.block == b.block && c.up_to == t.closed
}

/// A slot is as far into its block as the row's position into the position's.
proof fn lemma_into_block((slot, j, on): (int, int, int), (page, block, whole): (int, int, int))
    requires
        0 < block && 0 < page && page == whole * block && slot == page * on + j % page,
    ensures
        (slot + 1) % block == (j + 1) % block,
{
    let more = on - j / page;
    lemma_fundamental_div_mod(j, page);
    lemma_mul_is_distributive_sub(page, on, j / page);
    lemma_mul_is_commutative(whole, block);
    lemma_mul_is_associative(block, whole, more);
    lemma_mod_multiples_vanish(whole * more, j + 1, block);
    assert(slot + 1 == block * (whole * more) + (j + 1));
}

/// The value of an argument at one of its numbers is the word of memory.
pub(crate) proof fn lemma_word_there(
    u: Lowered,
    (v, at): (HloMeaning, super::super::bytes::named::Lies),
    (c, long, n): (int, u64, int),
    r: ProgramLaunch,
)
    requires
        is_array(u, v, at, c, seq![long]) && u.happened(r) && 0 <= n < long && at.element is I32,
        element_bytes(r.m0, at.array().begins(r.args), at.element, n) is Some,
    ensures
        index_at(v(u.start(r)), c, n) == HloNum::Int(word_of(at.array(), r.m0, r.args, n)),
{
    lemma_patterns(at.element, element_bytes(r.m0, at.array().begins(r.args), at.element, n)->0);
    lemma_flat_one(long, n);
    assert(inside(seq![long], seq![n])) by {
        reveal(inside);
    }
    reveal(is_array);
    reveal(numbers_of);
}

/// **The three numbers of a row, by its slot.**
proof fn lemma_row_counted(
    (u, e): (Lowered, EntryStore),
    (f, of): (ModuleValues, EntryPool),
    (t, b): (EntriesSeen, AskedBeside),
    s: StepNumbers,
    (r, i, q): (ProgramLaunch, int, int),
)
    requires
        e.found((u.p, u.k), f, of) && same_step(e, (t, b)) && u.happened(r),
        ints_hold(u.k.events[0].int_pre, r.m0, r.args),
        s.slots == (f.m)(e.note.slots) && s.block == b.block && s.chip == e.chip,
        has_room(t, b, r.args) && all_stand((t, b), r.m0, r.args),
        t.tables().has_row(r.m0, r.args, i, q),
    ensures
        ({
            let (w, m, args) = (u.start(r), r.m0, r.args);
            let closed = word_of(t.closed.array(), m, args, i);
            let seen = seen_at(as_step(t, b), m, args, (i, q));
            &&& s.block * closed + s.open_ones(w, i) == seen
            &&& i - s.open_ones(w, i) == last_maker((t, b), (m, args), (i, q))
            &&& seen - (i + 1 - word_of(t.starts.array(), m, args, q)) == had_before(
                (t, b),
                (m, args),
                q,
            )
            &&& 0 <= i < e.sizes.0 && word(t.closed.array(), m, args, i) is Some
        }),
{
    let (w, m, args, run) = (u.start(r), r.m0, r.args, (r.args, r.m0, true, r.own));
    let ((z, c, l), (rows, pages, page)) = (e.said, e.sizes);
    let (own, block) = (as_step(t, b), b.block as int);
    assert(launched(u.p, u.k, args, m)) by {
        reveal(Lowered::happened);
    }
    lemma_list_names_once(u.k, (z, c, l), (e.words, rows, pages), (m, args));
    lemma_tables_in_run(
        (u.p, u.k),
        (f, e.note),
        e.tables,
        (rows, e.made, e.chip),
        (z, c, l),
        (e.words, pages),
        (u.rd, run, e.chip),
    );
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(z.first(m, args, q) is Some && z.first(m, args, q + 1) is Some) by {
        reveal(rows_stand);
    }
    assert(is_row_of(z, m, args, (i, q)));
    let (seen, j) = (seen_at(z, m, args, (i, q)), seen_at(z, m, args, (i, q)) - 1);
    assert(z.len(m, args, q) is Some && word(t.closed.array(), m, args, i) == Some(seen / block))
        by {
        reveal(closed_are);
        assert(z.first(m, args, q) is Some);
    }
    vstd::arithmetic::mul::lemma_mul_strictly_positive(page as int, block);
    super::super::entries_kept::lemma_position_listed(z, (m, args), (i, q));
    assert(z.slot(m, args, i) == Some(z.row_at(m, args, q, j))) by {
        reveal(rows_placed);
        assert(z.first(m, args, q) is Some);
    }
    assert(index_at((s.slots)(w), e.chip, i) is Int);
    let on = z.listing(m, args, q * z.listed + j / z.page as int)->0;
    lemma_into_block(
        (slot_of((s.slots)(w), e.chip, i), j, on),
        (z.page as int, block, page as int),
    );
    lemma_fundamental_div_mod(seen, block);
}

/// **The three are what the contract says**, in each launch of the unit.
pub(crate) proof fn lemma_counts_told(
    (u, e): (Lowered, EntryStore),
    (f, of): (ModuleValues, EntryPool),
    (t, b): (EntriesSeen, AskedBeside),
    (x, codec): (EntryRun, CodecId),
    (s, who): (StepNumbers, RequestOf),
)
    requires
        e.found((u.p, u.k), f, of) && same_step(e, (t, b)),
        s.slots == (f.m)(e.note.slots) && s.block == b.block && s.chip == e.chip,
        stands_in(u, (t, b)) && rows_are(u, t.tables().shown(x, codec), who),
        forall|r: ProgramLaunch| #[trigger]
            u.happened(r) ==> ints_hold(u.k.events[0].int_pre, r.m0, r.args),
        is_array(u, s.closed, t.closed, e.chip, seq![e.sizes.0]),
        is_array(u, s.starts, t.starts, e.chip, seq![(t.requests + 1) as u64]) && t.requests
            < u64::MAX,
        t.closed.element is I32 && t.starts.element is I32,
    ensures
        counts_told(u, (t, b), who, (s.old(who), s.many(), s.last())),
{
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let (w, at) = (u.start(r), (r.m0, r.args));
        &&& s.old(who)(w, i) == word_of(b.before.array(), r.m0, r.args, who(w, i))
        &&& s.many()(w, i) == word_of(t.closed.array(), r.m0, r.args, i)
        &&& s.last()(w, i) == last_maker((t, b), at, (i, who(w, i)))
    } by {
        let (w, m, args) = (u.start(r), r.m0, r.args);
        let q = who(w, i);
        assert(t.tables().has_row(m, args, i, q)) by {
            reveal(rows_are);
            assert(t.tables().shown(x, codec).is_row(m, args, i, q));
        }
        assert(has_room(t, b, args) && all_stand((t, b), m, args)) by {
            reveal(stands_in);
        }
        lemma_row_counted((u, e), (f, of), (t, b), s, (r, i, q));
        lemma_param(t.served, args, Seq::empty());
        let (own, c) = (as_step(t, b), as_closed(t, b));
        assert(own.first(m, args, q) is Some) by {
            reveal(rows_stand);
        }
        lemma_word_there(u, (s.closed, t.closed), (e.chip, e.sizes.0, i), r);
        lemma_word_there(u, (s.starts, t.starts), (e.chip, (t.requests + 1) as u64, q), r);
        assert(word(c.before.array(), m, args, q) == Some(own.had(m, args, q) / s.block)) by {
            reveal(super::super::closed::before_are);
        }
        assert(own.had(m, args, q) == had_before((t, b), (m, args), q));
    }
    reveal(counts_told);
}

} // verus!
