//! **What a walk has written out already** ([`Seen`]). Several lines may read one value, and
//! several more read each of those. A walk that goes back along every way to a value then takes
//! twice as long with each line that reads the value before it twice. This remembers each element
//! with its entry, and each number with its form, so that a walk goes back from it once.
//!
//! **A product, a reduction and a sum over the chips have no entry** (`DigitNeed::Sum`). The terms
//! of a sum would stand over digits of its own, and an entry that was written under one sum would
//! be of no use under another. So sums inside each other would again take a time that doubles with
//! each.
//!
//! What is remembered stays true: a table only grows, and no entry changes (`walk::lemma_then`).
//! It is true for the digits over which it was written, and only who asks over those digits gets
//! it.
use crate::kept::{same_place, same_places, same_sizes};
#[cfg(verus_keep_ghost)]
use crate::kept::{lemma_places_alike, place_alike, places_alike};
use crate::lines::*;
use crate::place_words::copied_sizes;
#[cfg(verus_keep_ghost)]
use crate::place_words::{lemma_tells_then, tells};
use crate::places::{copied, IndexForm};
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::value::RunInputs;
use crate::walk::*;
#[cfg(verus_keep_ghost)]
use crate::written_out::lemma_alike_spots;
use vstd::prelude::*;

verus! {

/// An element, by its value and its place over these digits.
pub(crate) struct SeenElement {
    pub(crate) v: usize,
    pub(crate) chip: IndexForm,
    pub(crate) place: Vec<IndexForm>,
    pub(crate) digits: Vec<u64>,
    /// Where the one before it in the same row of [`Seen`] stands, counted from 1, or 0 if there is
    /// none. It only says where to look.
    pub(crate) before: usize,
}

/// The elements that are written out, each with its entry, and the numbers that are known as a
/// form, each with the form.
pub(crate) struct Seen {
    pub(crate) entries: Vec<(SeenElement, usize)>,
    pub(crate) told: Vec<(SeenElement, IndexForm)>,
    /// The values are dealt into `ROWS` rows. This is the last one of each row in each list,
    /// counted from 1.
    pub(crate) last_entry: Vec<usize>,
    pub(crate) last_told: Vec<usize>,
}

/// How many rows there are to look in.
const ROWS: usize = 256;

/// The element itself, without its digits.
spec fn spot_of(x: SeenElement) -> ElementPlace {
    spot(x.v as int, x.chip, x.place@)
}

/// The same value at the same place.
spec fn is_alike(x: ElementPlace, y: ElementPlace) -> bool {
    x.v == y.v && place_alike(x.chip, y.chip) && places_alike(x.place, y.place)
}

/// The entry has the value of this element in this table.
#[verifier::opaque]
spec fn is_wrote(t: ProgramText, table: EntryTable, x: (SeenElement, usize)) -> bool {
    asked(t, table, x.0.digits@).stands_for(x.1 as int, spot_of(x.0))
}

/// The element is the whole number that the form is.
#[verifier::opaque]
spec fn is_told(t: ProgramText, table: EntryTable, x: (SeenElement, IndexForm)) -> bool {
    tells(asked(t, table, x.0.digits@), spot_of(x.0), x.1)
}

/// **All that is remembered is true** in this table.
#[verifier::opaque]
pub(crate) closed spec fn all_seen(t: ProgramText, table: EntryTable, seen: Seen) -> bool {
    &&& forall|k: int|
        0 <= k < seen.entries@.len() ==> is_wrote(t, table, #[trigger] seen.entries@[k])
    &&& forall|k: int| 0 <= k < seen.told@.len() ==> is_told(t, table, #[trigger] seen.told@[k])
}

/// It is so in a table that has grown too.
pub(crate) proof fn lemma_seen_on(t: ProgramText, a: EntryTable, b: EntryTable, seen: Seen)
    requires
        all_seen(t, a, seen) && in_order(a.entries@, a.named@) && grown(a, b),
    ensures
        all_seen(t, b, seen),
{
    reveal(all_seen);
    reveal(asked);
    assert forall|k: int| 0 <= k < seen.entries@.len() implies is_wrote(
        t,
        b,
        #[trigger] seen.entries@[k],
    ) by {
        let x = seen.entries@[k];
        assert(is_wrote(t, a, x));
        reveal(is_wrote);
        let (w, u) = (asked(t, a, x.0.digits@), asked(t, b, x.0.digits@));
        lemma_asked_table(w);
        lemma_then_sees(w, u);
        assert(u.stands_for(x.1 as int, spot_of(x.0)));
    }
    assert forall|k: int| 0 <= k < seen.told@.len() implies is_told(
        t,
        b,
        #[trigger] seen.told@[k],
    ) by {
        let x = seen.told@[k];
        assert(is_told(t, a, x));
        reveal(is_told);
        let (w, u) = (asked(t, a, x.0.digits@), asked(t, b, x.0.digits@));
        lemma_asked_table(w);
        lemma_tells_then(w, u, spot_of(x.0), x.1);
    }
}

/// What is known of an element is known of a copy of it, and by a copy of the form.
proof fn lemma_told_alike(
    w: WalkContext,
    (x, y): (ElementPlace, ElementPlace),
    (p, q): (IndexForm, IndexForm),
)
    requires
        tells(w, x, p) && w.sees(y) && is_alike(x, y) && place_alike(q, p),
    ensures
        tells(w, y, q),
{
    reveal(IndexForm::value);
    reveal(place_alike);
    reveal(sees);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies w.has(s, y, at)
        == w.has(s, x, at) && q.value(w.words(s), at) == p.value(w.words(s), at) by {
        lemma_places_alike(x.place, y.place, w.words(s), at);
        lemma_spot(x, w.t, s, w.words(s), at);
        lemma_spot(y, w.t, s, w.words(s), at);
    }
}

/// A copy has the element for its copy.
proof fn lemma_alike_back(x: ElementPlace, y: ElementPlace)
    requires
        is_alike(y, x),
    ensures
        is_alike(x, y),
{
    reveal(place_alike);
    reveal(places_alike);
    assert forall|d: int| 0 <= d < x.place.len() implies place_alike(
        #[trigger] x.place[d],
        y.place[d],
    ) by {
        assert(place_alike(y.place[d], x.place[d]));
    }
}

/// An element that is found among those written out has the entry that is remembered.
proof fn lemma_found(t: ProgramText, table: EntryTable, seen: Seen, k: int, x: ElementPlace)
    requires
        all_seen(t, table, seen) && 0 <= k < seen.entries@.len(),
        is_alike(spot_of(seen.entries@[k].0), x),
        asked(t, table, seen.entries@[k].0.digits@).sees(x),
    ensures
        asked(t, table, seen.entries@[k].0.digits@).stands_for(seen.entries@[k].1 as int, x),
{
    reveal(all_seen);
    reveal(is_wrote);
    let of = seen.entries@[k];
    assert(is_wrote(t, table, of));
    lemma_alike_spots(asked(t, table, of.0.digits@), spot_of(of.0), x);
}

/// A number that is found has the form that is remembered, and a copy of it.
proof fn lemma_found_told(
    (t, table): (ProgramText, EntryTable),
    seen: Seen,
    k: int,
    (x, p): (ElementPlace, IndexForm),
)
    requires
        all_seen(t, table, seen) && 0 <= k < seen.told@.len(),
        is_alike(spot_of(seen.told@[k].0), x) && place_alike(p, seen.told@[k].1),
        asked(t, table, seen.told@[k].0.digits@).sees(x),
    ensures
        tells(asked(t, table, seen.told@[k].0.digits@), x, p),
{
    reveal(all_seen);
    reveal(is_told);
    let of = seen.told@[k];
    assert(is_told(t, table, of));
    lemma_told_alike(asked(t, table, of.0.digits@), (spot_of(of.0), x), (of.1, p));
}

/// One element more, with its entry.
proof fn lemma_one_more_written(
    (t, table): (ProgramText, EntryTable),
    (was, now): (Seen, Seen),
    x: ElementPlace,
    (of, n): (SeenElement, usize),
)
    requires
        all_seen(t, table, was) && is_alike(spot_of(of), x),
        asked(t, table, of.digits@).stands_for(n as int, x),
        now.entries@ == was.entries@.push((of, n)) && now.told@ == was.told@,
    ensures
        all_seen(t, table, now),
{
    let (w, y) = (asked(t, table, of.digits@), spot_of(of));
    lemma_asked_table(w);
    lemma_alike_back(x, y);
    lemma_alike_spots(w, y, x);
    lemma_alike_spots(w, x, y);
    assert(is_wrote(t, table, (of, n))) by {
        reveal(is_wrote);
    }
    reveal(all_seen);
    assert forall|k: int| 0 <= k < now.entries@.len() implies is_wrote(
        t,
        table,
        #[trigger] now.entries@[k],
    ) by {
        if k < was.entries@.len() {
            assert(now.entries@[k] == was.entries@[k]);
        }
    }
}

/// One number more, with its form.
proof fn lemma_one_more_told(
    (t, table): (ProgramText, EntryTable),
    (was, now): (Seen, Seen),
    (x, p): (ElementPlace, IndexForm),
    (of, q): (SeenElement, IndexForm),
)
    requires
        all_seen(t, table, was) && is_alike(spot_of(of), x) && place_alike(q, p),
        tells(asked(t, table, of.digits@), x, p),
        now.told@ == was.told@.push((of, q)) && now.entries@ == was.entries@,
    ensures
        all_seen(t, table, now),
{
    let (w, y) = (asked(t, table, of.digits@), spot_of(of));
    lemma_asked_table(w);
    lemma_alike_back(x, y);
    lemma_alike_spots(w, y, x);
    lemma_told_alike(w, (x, y), (p, q));
    assert(is_told(t, table, (of, q))) by {
        reveal(is_told);
    }
    reveal(all_seen);
    assert forall|k: int| 0 <= k < now.told@.len() implies is_told(
        t,
        table,
        #[trigger] now.told@[k],
    ) by {
        if k < was.told@.len() {
            assert(now.told@[k] == was.told@[k]);
        }
    }
}

/// Rows with none in them.
fn empty_rows() -> Vec<usize> {
    let mut all: Vec<usize> = Vec::new();
    while all.len() < ROWS
        decreases ROWS - all.len(),
    {
        all.push(0);
    }
    all
}

/// Nothing is remembered yet.
pub(crate) fn nothing_seen() -> (r: Seen)
    ensures
        forall|t: ProgramText, table: EntryTable| #[trigger] all_seen(t, table, r),
{
    reveal(all_seen);
    Seen {
        entries: Vec::new(),
        told: Vec::new(),
        last_entry: empty_rows(),
        last_told: empty_rows(),
    }
}

/// Whether it is this element, over these digits.
fn is_it(
    x: &SeenElement,
    digits: &[u64],
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
) -> (r: bool)
    ensures
        r ==> x.digits@ == digits@ && is_alike(spot_of(*x), spot(v as int, *chip, place@)),
{
    reveal(spot);
    x.v == v && same_sizes(&x.digits, digits) && same_place(&x.chip, chip) && same_places(
        &x.place,
        place,
    )
}

/// The entry of this element, if it is written out already.
#[verifier::loop_isolation(false)]
pub(crate) fn written(
    Ghost(on): Ghost<(ProgramText, EntryTable)>,
    seen: &Seen,
    digits: &[u64],
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
) -> (r: Option<usize>)
    requires
        all_seen(on.0, on.1, *seen),
        asked(on.0, on.1, digits@).sees(spot(v as int, *chip, place@)),
    ensures
        r matches Some(n) ==> asked(on.0, on.1, digits@).stands_for(
            n as int,
            spot(v as int, *chip, place@),
        ),
{
    let mut at = last_of(&seen.last_entry, v);
    let mut left = seen.entries.len();
    while left > 0 && 0 < at && at <= seen.entries.len()
        invariant
            all_seen(on.0, on.1, *seen),
            asked(on.0, on.1, digits@).sees(spot(v as int, *chip, place@)),
        decreases left,
    {
        let x = &seen.entries[at - 1];
        if is_it(&x.0, digits, v, (chip, place)) {
            proof {
                assert(*x == seen.entries@[at - 1]);
                lemma_found(on.0, on.1, *seen, at - 1, spot(v as int, *chip, place@));
            }
            return Some(x.1);
        }
        at = x.0.before;
        left -= 1;
    }
    None
}

/// The form of the number that this element is, if it is known already.
#[verifier::loop_isolation(false)]
pub(crate) fn told(
    Ghost(on): Ghost<(ProgramText, EntryTable)>,
    seen: &Seen,
    digits: &[u64],
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
) -> (r: Option<IndexForm>)
    requires
        all_seen(on.0, on.1, *seen),
        asked(on.0, on.1, digits@).sees(spot(v as int, *chip, place@)),
    ensures
        r matches Some(p) ==> tells(asked(on.0, on.1, digits@), spot(v as int, *chip, place@), p),
{
    let mut at = last_of(&seen.last_told, v);
    let mut left = seen.told.len();
    while left > 0 && 0 < at && at <= seen.told.len()
        invariant
            all_seen(on.0, on.1, *seen),
            asked(on.0, on.1, digits@).sees(spot(v as int, *chip, place@)),
        decreases left,
    {
        let x = &seen.told[at - 1];
        if is_it(&x.0, digits, v, (chip, place)) {
            reveal(place_alike);
            let p = copied(&x.1);
            proof {
                let own = spot(v as int, *chip, place@);
                assert(*x == seen.told@[at - 1]);
                lemma_found_told(on, *seen, at - 1, (own, p));
            }
            return Some(p);
        }
        at = x.0.before;
        left -= 1;
    }
    None
}

/// The last one in the row of this value, counted from 1, or 0.
fn last_of(last: &[usize], v: usize) -> usize {
    let k = v % ROWS;
    if k < last.len() {
        last[k]
    } else {
        0
    }
}

/// Number `n` is now the last one in the row of this value.
fn now_last(last: &mut Vec<usize>, v: usize, n: usize) {
    let k = v % ROWS;
    if k < last.len() {
        last.set(k, n);
    }
}

/// A copy of the element, to remember it by.
fn to_remember(
    digits: &[u64],
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    before: usize,
) -> (r: SeenElement)
    ensures
        r.digits@ == digits@ && is_alike(spot_of(r), spot(v as int, *chip, place@)),
{
    reveal(place_alike);
    reveal(spot);
    SeenElement {
        v,
        chip: copied(chip),
        place: copied_all(place),
        digits: copied_sizes(digits),
        before,
    }
}

/// Remembers an element with its entry.
pub(crate) fn note_written(
    Ghost(on): Ghost<(ProgramText, EntryTable)>,
    seen: &mut Seen,
    digits: &[u64],
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    n: usize,
)
    requires
        all_seen(on.0, on.1, *old(seen)),
        asked(on.0, on.1, digits@).stands_for(n as int, spot(v as int, *chip, place@)),
    ensures
        all_seen(on.0, on.1, *final(seen)),
{
    let ghost (was, own) = (*seen, spot(v as int, *chip, place@));
    let x = to_remember(digits, v, (chip, place), last_of(&seen.last_entry, v));
    let ghost of = (x, n);
    seen.entries.push((x, n));
    now_last(&mut seen.last_entry, v, seen.entries.len());
    proof {
        lemma_one_more_written(on, (was, *seen), own, of);
    }
}

/// Remembers a number with its form.
pub(crate) fn note_told(
    Ghost(on): Ghost<(ProgramText, EntryTable)>,
    seen: &mut Seen,
    digits: &[u64],
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    p: &IndexForm,
)
    requires
        all_seen(on.0, on.1, *old(seen)),
        tells(asked(on.0, on.1, digits@), spot(v as int, *chip, place@), *p),
    ensures
        all_seen(on.0, on.1, *final(seen)),
{
    reveal(place_alike);
    let ghost (was, own) = (*seen, spot(v as int, *chip, place@));
    let x = to_remember(digits, v, (chip, place), last_of(&seen.last_told, v));
    let q = copied(p);
    let ghost of = (x, q);
    seen.told.push((x, q));
    now_last(&mut seen.last_told, v, seen.told.len());
    proof {
        lemma_one_more_told(on, (was, *seen), (own, *p), of);
    }
}

} // verus!
#[cfg(test)]
mod tests;
