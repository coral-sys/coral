//! **The slots that a store of rows goes by are as it asks them**, from what a contract says of the
//! step's table of slots (`slots_fit` of [`super::rows_left`]):
//! - for a store of all rows of the step, whose slots are the table's words (`lemma_table_fits`);
//! - for a store of the rows that a list of the host names (`lemma_listed_asked`): a list that
//!   names no row twice gives slots of which no two are alike, and an entry that names none has no
//!   slot.
#[cfg(verus_keep_ghost)]
use super::{rows_left::*, row_store::*, store::*, stored::*};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, RunsOwn};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use vstd::prelude::*;

verus! {

/// **A store of all rows by the step's table.** `t` says where the table lies and how many
/// positions its slots are of; of a pool it says nothing else here.
pub proof fn lemma_table_fits(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    (t, s): (PoolStore, RowsLeft),
)
    requires
        table_lies(p, k, t) && slots_said(k, t.at) && launch_fits(k, t.at),
        s.a.slots == t.kept.slots && s.chip == t.chip,
        t.at.places() == s.k.places * s.k.block,
    ensures
        slots_fit(p, rd, k, s),
{
    reveal(slots_fit);
    assert forall|run: (Args, Mem, bool, RunsOwn)| #[trigger]
        launched(p, k, run.0, run.1) implies exists|live: int| #[trigger]
        s.k.asked(
            (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            p.chips,
            (s.chip, live),
        ) by {
        lemma_table_asked(p, rd, k, t, run);
        lemma_table_asked_everywhere(p, rd, k, t, run);
        let live = live_rows(k, run.1, run.0);
        assert(s.k.asked(
            (s.a.slots)(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)),
            p.chips,
            (s.chip, live),
        ));
    }
}

/// Entry `k` of the list, where it is known.
// verus-lint: allow(no-new-open-spec): a number by name, which the lemmas below unfold
pub open spec fn named_row(which: HloValue, c: int, k: int) -> int {
    index_at(which, c, k)->Int_0
}

/// **The list names rows of the step, none twice**, on chip `c`; an entry below 0 names none.
#[verifier::opaque]
pub open spec fn names_rows_once(which: HloValue, c: int, rows: int) -> bool {
    &&& forall|k: int|
        0 <= k < which.ty.shape[0] ==> (#[trigger] index_at(which, c, k)) is Int && named_row(
            which,
            c,
            k,
        ) < rows
    &&& forall|k: int, l: int|
        0 <= k < which.ty.shape[0] && 0 <= l < which.ty.shape[0] && k != l && named_row(which, c, k)
            >= 0 ==> #[trigger] named_row(which, c, k) != #[trigger] named_row(which, c, l)
}

/// **`listed` has the slots of the rows that the list names**, and -1 for an entry that names none.
#[verifier::opaque]
pub open spec fn has_named_slots(
    listed: HloValue,
    (slots, which): (HloValue, HloValue),
    c: int,
) -> bool {
    &&& listed.ty.shape == which.ty.shape && listed.ty.element == slots.ty.element
    &&& forall|k: int|
        0 <= k < which.ty.shape[0] ==> #[trigger] index_at(listed, c, k) == if named_row(
            which,
            c,
            k,
        ) < 0 {
            HloNum::Int(-1)
        } else {
            index_at(slots, c, named_row(which, c, k))
        }
}

/// **The slots of named rows are as a store asks them**, if those of all rows are.
pub proof fn lemma_listed_asked(
    (slots, which, listed): (HloValue, HloValue, HloValue),
    (c, live): (int, int),
    places: int,
)
    requires
        slots_asked(slots, c, live, places) && 0 < places,
        names_rows_once(which, c, slots.ty.shape[0] as int),
        has_named_slots(listed, (slots, which), c),
    ensures
        slots_asked(listed, c, which.ty.shape[0] as int, places),
{
    let (rows, many) = (slots.ty.shape[0] as int, which.ty.shape[0] as int);
    lemma_all_slots(slots, c, live, places);
    reveal(slots_right);
    reveal(names_rows_once);
    reveal(has_named_slots);
    assert forall|k: int| 0 <= k < many implies {
        let (r, s) = (named_row(which, c, k), slot_of(listed, c, k));
        &&& (#[trigger] index_at(listed, c, k)) is Int && s < places
        &&& s >= 0 ==> 0 <= r < rows && index_at(slots, c, r) == HloNum::Int(s)
    } by {
        let r = named_row(which, c, k);
        assert(index_at(which, c, k) is Int);
        if r >= 0 {
            assert(index_at(slots, c, r) is Int);
        }
    }
    assert(slots_known(listed, c)) by {
        reveal(slots_known);
    }
    assert(slots_in_pool(listed, c, many, places)) by {
        reveal(slots_in_pool);
        assert forall|k: int|
            0 <= k < many && 0 <= #[trigger] slot_of(listed, c, k) implies slot_of(listed, c, k)
            < places by {
            assert(index_at(listed, c, k) is Int);
        }
    }
    assert(slots_apart(listed, c, many)) by {
        reveal(slots_apart);
        assert forall|k: int, l: int|
            0 <= k < l < many && 0 <= #[trigger] slot_of(listed, c, k) implies slot_of(listed, c, k)
            != #[trigger] slot_of(listed, c, l) by {
            assert(index_at(listed, c, k) is Int && index_at(listed, c, l) is Int);
            if slot_of(listed, c, k) == slot_of(listed, c, l) {
                let (r, q) = (named_row(which, c, k), named_row(which, c, l));
                assert(r != q);
                assert(index_at(slots, c, r) == index_at(slots, c, q));
            }
        }
    }
    assert(none_past(listed, c, many)) by {
        reveal(none_past);
    }
    reveal(slots_asked);
}

} // verus!
