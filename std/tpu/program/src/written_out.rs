//! **The walk over a program**: [`write_out`] writes one element of a value out, line by line, as
//! an entry of a table that has the same value.
//!
//! That holds in every run in which each word that the walk read, a number that the program takes
//! from an array, is a whole number, in the range that the caller gave for it if there is one
//! (`words_fit`). The walk does not check those ranges.
//!
//! It goes back from the element. It ends at the program's arguments and at the values that
//! [`WalkEnds`] names. A line that moves elements changes the place (`walk::step_back`), a line
//! that works on single elements is one entry over its operands (`is_line`). A take reads its place
//! from another value (`place_words`).
//!
//! It goes back from each element once, however many lines read it: what is written already is
//! remembered (`met`).
//!
//! It refuses a sort, a put, a call of an external kernel, and a choice by a value that is not
//! surely a truth value. A product, a reduction and a sum over the chips have no entry: the walk
//! refuses them too, and names the value (`DigitNeed::Sum`).
#[cfg(verus_keep_ghost)]
use crate::kept::*;
use crate::known_numbers::*;
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::number_laws::*;
use crate::met::*;
use crate::place_words::*;
use crate::places::{copied, DigitNeed, IndexForm, KnownRanges};
#[cfg(verus_keep_ghost)]
use crate::places::WordValues;
#[cfg(verus_keep_ghost)]
use crate::places::{in_digits, values, within};
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::truths::{is_truth, lemma_truth};
use crate::truths::is_sure;
#[cfg(verus_keep_ghost)]
use crate::value::*;
use crate::walk::*;
use crate::written::*;
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What holds between the steps
/// A walk may begin or go on: the program is in order and so is the table, and the known ranges are
/// those of the table's words.
#[verifier::opaque]
pub open spec fn ready(
    t: ProgramText,
    ends: WalkEnds,
    table: EntryTable,
    ranges: KnownRanges,
) -> bool {
    &&& ordered(t) && ends.stops@.len() == t.values@.len()
    &&& in_order(table.entries@, table.named@) && knows(ranges, table.named@)
}

/// What a step leaves: the table has grown, the digits are the same, and the ranges are known.
#[verifier::opaque]
pub open spec fn went(a: EntryTable, r: KnownRanges, b: EntryTable, q: KnownRanges) -> bool {
    grown(a, b) && q.digits@ == r.digits@ && knows(q, b.named@)
}

/// What the short names of a walk stand for, each in place of its own definition.
pub proof fn lemma_walk_names()
    ensures
        forall|t: ProgramText, b: EntryTable, digits: Seq<u64>| #[trigger]
            asked(t, b, digits) == (WalkContext { t, b, digits }),
        forall|v: int, chip: IndexForm, place: Seq<IndexForm>| #[trigger]
            spot(v, chip, place) == (ElementPlace { v, chip, place }),
        forall|t: ProgramText, ends: WalkEnds, table: EntryTable, ranges: KnownRanges| #[trigger]
            ready(t, ends, table, ranges) == (ordered(t) && ends.stops@.len() == t.values@.len()
                && in_order(table.entries@, table.named@) && knows(ranges, table.named@)),
        forall|a: EntryTable, r: KnownRanges, b: EntryTable, q: KnownRanges| #[trigger]
            went(a, r, b, q) == (grown(a, b) && q.digits@ == r.digits@ && knows(q, b.named@)),
        forall|
            t: ProgramText,
            table: EntryTable,
            digits: Seq<u64>,
            n: int,
            v: int,
            chip: IndexForm,
            place: Seq<IndexForm>,
        | #[trigger]
            stands_for(t, table, digits, n, v, chip, place) == asked(t, table, digits).stands_for(
                n,
                spot(v, chip, place),
            ),
{
    reveal(asked);
    reveal(ready);
    reveal(spot);
    reveal(stands_for);
    reveal(went);
}

/// A walk can begin with an empty table, and ranges without a word.
pub proof fn lemma_ready(t: ProgramText, ends: WalkEnds, table: EntryTable, ranges: KnownRanges)
    requires
        ordered(t) && ends.stops@.len() == t.values@.len(),
        table.entries@.len() == 0 && table.named@.len() == 0 && ranges.words@.len() == 0,
    ensures
        ready(t, ends, table, ranges),
{
    reveal(in_order);
    reveal(ready);
    reveal(knows);
}

/// What a step leaves is a place to go on from.
pub proof fn lemma_went(
    t: ProgramText,
    ends: WalkEnds,
    (a, r): (EntryTable, KnownRanges),
    (b, q): (EntryTable, KnownRanges),
)
    requires
        ready(t, ends, a, r) && went(a, r, b, q),
    ensures
        ready(t, ends, b, q) && grown(a, b) && q.digits@ == r.digits@,
{
    reveal(ready);
    reveal(went);
    lemma_in_order(a, b);
}

// ---------------------------------------------------------------- An entry of each line
/// An entry of value `v` at this place, with this operation.
spec fn is_entry_of(
    e: TableEntry,
    t: ProgramText,
    v: usize,
    (what, works): (EntryOp, bool),
    chip: IndexForm,
    place: Seq<IndexForm>,
) -> bool {
    &&& e.value == v && e.element == t.values@[v as int].element
    &&& e.what == what && e.works == works && e.chip == chip && e.place@ == place
}

/// Entry `a` stands for the element of value `x` at the place of `e`.
spec fn part_of_entry(w: WalkContext, e: TableEntry, a: usize, x: usize) -> bool {
    w.stands_for(a as int, spot(x as int, e.chip, e.place@))
}

/// The type has the number of this form in every run of the context (`runs`). A float type has
/// each.
#[verifier::opaque]
spec fn has_number(w: WalkContext, p: IndexForm, e: Element) -> bool {
    is_float(e) || !(e is Bool) && forall|s: RunInputs, at: Seq<int>| #[trigger]
        w.runs(s, at) ==> in_range(e, p.value(w.words(s), at))
}

/// The entry's operation is that of its line, and its parts stand for the elements that the line
/// reads, at the entry's own place.
#[verifier::opaque]
spec fn is_line(w: WalkContext, e: TableEntry) -> bool {
    let (t, v) = (w.t, e.value as int);
    &&& v < t.values@.len() && e.element == t.values@[v].element
    &&& match (t.values@[v].line, e.what) {
        (Line::Constant(n), EntryOp::Constant(m)) => n == m && e.works && !(constant(
            n,
            e.element,
        ) is Unknown),
        (Line::Iota { dim }, EntryOp::Count(p)) => dim < e.place@.len() && place_alike(
            p,
            e.place@[dim as int],
        ) && e.works && has_number(w, p, e.element),
        (Line::ChipIndex, EntryOp::Chip) => !e.works,
        (Line::Convert(x), EntryOp::Convert(a)) => part_of_entry(w, e, a, x) && e.works == !widens(
            t.values@[x as int].element,
            e.element,
        ),
        (Line::BitcastConvert(x), EntryOp::Bits(from, a)) => part_of_entry(w, e, a, x) && !e.works
            && from == t.values@[x as int].element,
        (Line::IsFinite(x), EntryOp::IsFinite(a)) => part_of_entry(w, e, a, x) && !e.works,
        (Line::Unary(op, x), EntryOp::Unary(o, a)) => part_of_entry(w, e, a, x) && o == op
            && e.works == !(op is Negate),
        (Line::Binary(op, x, y), EntryOp::Binary(o, a, b)) => part_of_entry(w, e, a, x)
            && part_of_entry(w, e, b, y) && o == op && e.works == !(op is Maximum || op is Minimum),
        (Line::Compare(order, x, y), EntryOp::Compare(o, a, b)) => part_of_entry(w, e, a, x)
            && part_of_entry(w, e, b, y) && o == order && !e.works,
        (Line::Select(x, y, z), EntryOp::Select(a, b, c)) => part_of_entry(w, e, a, x)
            && part_of_entry(w, e, b, y) && part_of_entry(w, e, c, z) && !e.works && is_truth(
            w.b.entries@,
            a as int,
        ),
        _ => false,
    }
}

// ---------------------------------------------------------------- Such an entry has its element's
// value
/// The value of an entry that is no leaf is what the run gives for its operation.
pub proof fn lemma_entry_gives(
    s: RunInputs,
    e: TableEntry,
    parts: PartValues,
    words: WordValues,
    leaves: LeafValues,
    at: Seq<int>,
)
    requires
        !(e.what is Held),
    ensures
        entry_worth(s, e, parts, words, leaves, at) == run_gives(
            s,
            e.value as int,
            values(e.place@, words, at),
            e.element,
            rounds(e, exact_of(s, e, parts, words, at)),
            exact_of(s, e, parts, words, at),
            enters_of(e, parts, at),
        ),
{
    reveal(entry_worth);
    reveal(run_gives);
}

/// Then the number is known as one of the type.
proof fn lemma_number_known(w: WalkContext, p: IndexForm, e: Element, s: RunInputs, at: Seq<int>)
    requires
        has_number(w, p, e) && w.runs(s, at),
    ensures
        !(converted(ElementValue::Int(p.value(w.words(s), at)), e) is Unknown),
{
    reveal(has_number);
    let n = p.value(w.words(s), at);
    if is_float(e) {
        lemma_whole_to_float(n, e);
    } else {
        lemma_whole_to_whole(n, e);
        lemma_whole(e, n);
    }
}

/// **The entry of a line has the value of the line's element.**
proof fn lemma_line_says(w: WalkContext, e: TableEntry)
    requires
        ordered(w.t) && w.ok() && is_line(w, e),
    ensures
        w.says(e),
{
    reveal(IndexForm::value);
    reveal(enters_of);
    reveal(exact_of);
    reveal(of_entry);
    reveal(place_alike);
    reveal(spot);
    reveal(values);
    reveal(is_line);
    reveal(rounds);
    lemma_asked_runs(w);
    let (t, v) = (w.t, e.value as int);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies entry_worth(
        s,
        e,
        w.parts(s),
        w.words(s),
        own_leaves(t, s),
        at,
    ) == w.has(s, of_entry(e), at) by {
        let (parts, words) = (w.parts(s), w.words(s));
        let (c, i) = (e.chip.value(words, at), values(e.place@, words, at));
        lemma_entry_gives(s, e, parts, words, own_leaves(t, s), at);
        lemma_spot(of_entry(e), t, s, words, at);
        assert forall|a: usize, x: usize| #[trigger] part_of_entry(w, e, a, x) implies parts(
            a as int,
            at,
        ) == value(t.values@, t.kernels@, s, x as int, c, i) by {
            let y = spot(x as int, e.chip, e.place@);
            lemma_stands_for(w, a as int, y, s, at);
            lemma_spot(y, t, s, words, at);
        }
        match t.values@[v].line {
            Line::Constant(n) => lemma_constant(t, s, v, n, c, i),
            Line::Iota { dim } => {
                lemma_iota(t, s, v, dim, c, i);
                assert(i[dim as int] == e.place@[dim as int].value(words, at));
                if let EntryOp::Count(p) = e.what {
                    lemma_number_known(w, p, e.element, s, at);
                }
            },
            Line::ChipIndex => lemma_chip_index(t, s, v, c, i),
            Line::Convert(x) => lemma_convert(t, s, v, x, c, i),
            Line::BitcastConvert(x) => lemma_bits(t, s, v, x, c, i),
            Line::IsFinite(x) => lemma_is_finite(t, s, v, x, c, i),
            Line::Unary(op, x) => lemma_unary(t, s, v, op, x, c, i),
            Line::Binary(op, x, y) => lemma_binary(t, s, v, op, x, y, c, i),
            Line::Compare(order, x, y) => lemma_compare(t, s, v, order, x, y, c, i),
            Line::Select(x, y, z) => {
                if let EntryOp::Select(a, _, _) = e.what {
                    lemma_stands_for(w, a as int, spot(x as int, e.chip, e.place@), s, at);
                    lemma_truth(w, a as int, s, at);
                    lemma_choice(t, s, v, x, y, z, c, i);
                    lemma_chosen(t, s, parts(a as int, at)->Int_0, (y as int, z as int), c, i);
                }
            },
            _ => {},
        }
    }
    lemma_says_by(w, e);
}

/// The parts and the words of such an entry are in the table.
proof fn lemma_line_sees(w: WalkContext, e: TableEntry)
    requires
        is_line(w, e) && w.sees(of_entry(e)),
    ensures
        entry_sees(e, w.b.named@, w.b.entries@.len() as int),
{
    reveal(all_see);
    reveal(entry_sees);
    reveal(of_entry);
    reveal(parts_stand);
    reveal(place_alike);
    reveal(sees);
    reveal(spot);
    reveal(is_line);
    lemma_asked_table(w);
    if let (Line::Iota { dim }, EntryOp::Count(p)) = (w.t.values@[e.value as int].line, e.what) {
        assert(sees(e.place@[dim as int], w.b.named@, w.b.entries@.len() as int));
    }
}

// ---------------------------------------------------------------- The walk
/// The entries of two values at one place.
fn both_out(
    (t, ends): (&ProgramText, &WalkEnds),
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    Ghost(v): Ghost<int>,
    (x, y): (usize, usize),
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<(usize, usize), DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && x < v && y < v && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(n) ==> {
            let w = asked(*t, *final(table), old(ranges).digits@);
            w.stands_for(n.0 as int, spot(x as int, *chip, place@)) && w.stands_for(
                n.1 as int,
                spot(y as int, *chip, place@),
            )
        },
    decreases v, 0int,
{
    let ghost (t0, digits) = (*table, ranges.digits@);
    proof {
        lemma_walk_names();
    }
    let a = write_once(t, ends, table, ranges, x, (chip, place), seen)?;
    let ghost t1 = *table;
    proof {
        lemma_in_order(t0, t1);
    }
    let b = write_once(t, ends, table, ranges, y, (chip, place), seen);
    proof {
        lemma_grown(t0, t1, *table);
        let (w, u) = (asked(*t, t1, digits), asked(*t, *table, digits));
        lemma_asked_table(w);
        lemma_then_sees(w, u);
        assert(u.stands_for(a as int, spot(x as int, *chip, place@)));
    }
    Ok((a, b?))
}

/// The type has the number of this form: any float type has, and another one if the ranges say so.
proof fn lemma_has_number(
    w: WalkContext,
    ranges: KnownRanges,
    p: IndexForm,
    (e, float): (Element, bool),
)
    requires
        w.ok() && knows(ranges, w.b.named@) && ranges.digits@ == w.digits,
        if float {
            is_float(e)
        } else {
            is_roomy(p, ranges, e)
        },
    ensures
        has_number(w, p, e),
{
    reveal(has_number);
    reveal(is_roomy);
    lemma_asked_runs(w);
    if !float {
        assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies in_range(
            e,
            p.value(w.words(s), at),
        ) by {
            lemma_within(w.t, w.b, ranges, s, at);
            assert(within(ranges, w.words(s), at));
        }
    }
}

/// The operation of a line that works on single elements, over entries for its operands, and
/// whether it rounds.
fn plain_line(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<(EntryOp, bool), DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(w) ==> forall|e: TableEntry|
            is_entry_of(e, *t, v, w, *chip, place@) ==> #[trigger] is_line(
                asked(*t, *final(table), old(ranges).digits@),
                e,
            ),
    decreases v, 1int,
{
    reveal(place_alike);
    reveal(is_line);
    let ghost (t0, digits) = (*table, ranges.digits@);
    proof {
        lemma_walk_names();
        lemma_before(*t, v as int);
        lemma_grown_self(*table);
    }
    let own = &t.values[v];
    match &own.line {
        Line::Constant(n) => {
            if !is_known_constant(n, own.element) {
                return Err(DigitNeed::Refused);
            }
            Ok((EntryOp::Constant(*n), true))
        },
        Line::Iota { dim } => {
            if *dim >= place.len() as u64 {
                return Err(DigitNeed::Refused);
            }
            let p = copied(&place[*dim as usize]);
            let float =
                matches!(
                own.element,
                Element::F8E4M3Fn | Element::Bf16 | Element::F16 | Element::F32
            );
            if !float && !has_room(&p, ranges, own.element) {
                return Err(DigitNeed::Refused);
            }
            proof {
                let w = asked(*t, *table, ranges.digits@);
                lemma_types();
                lemma_asked_table(w);
                lemma_has_number(w, *ranges, p, (own.element, float));
            }
            Ok((EntryOp::Count(p), true))
        },
        Line::ChipIndex => Ok((EntryOp::Chip, false)),
        Line::Convert(x) => {
            let a = write_once(t, ends, table, ranges, *x, (chip, place), seen)?;
            Ok((EntryOp::Convert(a), !is_wider(t.values[*x].element, own.element)))
        },
        Line::BitcastConvert(x) => {
            let a = write_once(t, ends, table, ranges, *x, (chip, place), seen)?;
            Ok((EntryOp::Bits(t.values[*x].element, a), false))
        },
        Line::IsFinite(x) => {
            let a = write_once(t, ends, table, ranges, *x, (chip, place), seen)?;
            Ok((EntryOp::IsFinite(a), false))
        },
        Line::Unary(op, x) => {
            let a = write_once(t, ends, table, ranges, *x, (chip, place), seen)?;
            Ok((EntryOp::Unary(*op, a), !matches!(op, UnaryOp::Negate)))
        },
        Line::Binary(op, x, y) => {
            let n = both_out(
                (t, ends),
                table,
                ranges,
                Ghost(v as int),
                (*x, *y),
                (chip, place),
                seen,
            )?;
            let works = !matches!(op, BinaryOp::Maximum | BinaryOp::Minimum);
            Ok((EntryOp::Binary(*op, n.0, n.1), works))
        },
        Line::Compare(order, x, y) => {
            let n = both_out(
                (t, ends),
                table,
                ranges,
                Ghost(v as int),
                (*x, *y),
                (chip, place),
                seen,
            )?;
            Ok((EntryOp::Compare(*order, n.0, n.1), false))
        },
        Line::Select(on, yes, no) => {
            let n = both_out(
                (t, ends),
                table,
                ranges,
                Ghost(v as int),
                (*on, *yes),
                (chip, place),
                seen,
            )?;
            let ghost t1 = *table;
            proof {
                lemma_in_order(t0, t1);
            }
            let m = write_once(t, ends, table, ranges, *no, (chip, place), seen);
            proof {
                lemma_grown(t0, t1, *table);
                let (w, u) = (asked(*t, t1, digits), asked(*t, *table, digits));
                lemma_asked_table(w);
                lemma_then_sees(w, u);
                assert(u.stands_for(n.0 as int, spot(*on as int, *chip, place@)));
                assert(u.stands_for(n.1 as int, spot(*yes as int, *chip, place@)));
                lemma_in_order(t0, *table);
                lemma_asked_table(u);
            }
            let m = m?;
            if !is_sure(table, n.0) {
                return Err(DigitNeed::Refused);
            }
            Ok((EntryOp::Select(n.0, n.1, m), false))
        },
        _ => Err(DigitNeed::Refused),
    }
}

/// Whether every number of the one format is one of the other.
fn is_wider(from: Element, to: Element) -> (r: bool)
    ensures
        r == widens(from, to),
{
    reveal(widens);
    from == to || matches!(from, Element::F8E4M3Fn) || matches!(from, Element::Bf16)
        && matches!(
        to,
        Element::F32
    ) || matches!(from, Element::F16)
        && matches!(to, Element::F32)
}

/// An entry for an element at a copied place is one for the place itself.
pub(crate) proof fn lemma_alike_spots(w: WalkContext, x: ElementPlace, y: ElementPlace)
    requires
        x.v == y.v && place_alike(x.chip, y.chip) && places_alike(x.place, y.place),
    ensures
        w.sees(y) ==> w.sees(x),
        forall|n: int| w.stands_for(n, x) && w.sees(y) ==> #[trigger] w.stands_for(n, y),
{
    reveal(IndexForm::value);
    reveal(all_see);
    reveal(place_alike);
    reveal(places_alike);
    reveal(sees);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    if w.sees(y) {
        assert forall|d: int| 0 <= d < x.place.len() implies sees(
            #[trigger] x.place[d],
            w.b.named@,
            w.b.entries@.len() as int,
        ) by {
            assert(place_alike(x.place[d], y.place[d]));
            assert(sees(y.place[d], w.b.named@, w.b.entries@.len() as int));
        }
        assert forall|n: int| w.stands_for(n, x) implies #[trigger] w.stands_for(n, y) by {
            assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies w.parts(s)(
                n,
                at,
            ) == w.has(s, y, at) by {
                lemma_stands_for(w, n, x, s, at);
                lemma_places_alike(x.place, y.place, w.words(s), at);
                lemma_spot(x, w.t, s, w.words(s), at);
                lemma_spot(y, w.t, s, w.words(s), at);
            }
            lemma_stands_for_by(w, n, y);
        }
    }
}

/// An entry that holds the element itself is as `keep` requires it.
proof fn lemma_held(
    (t, table, digits): (ProgramText, EntryTable, Seq<u64>),
    e: TableEntry,
    x: ElementPlace,
)
    requires
        in_order(table.entries@, table.named@) && asked(t, table, digits).sees(x),
        e.what is Held && e.value == x.v && place_alike(e.chip, x.chip) && places_alike(
            e.place@,
            x.place,
        ),
    ensures
        entry_sees(e, table.named@, table.entries@.len() as int),
        asked(t, table, digits).says(e) && asked(t, table, digits).sees(of_entry(e)),
{
    reveal(asked);
    reveal(entry_sees);
    reveal(entry_worth);
    reveal(of_entry);
    reveal(own_leaves);
    reveal(parts_stand);
    reveal(spot);
    let w = asked(t, table, digits);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    lemma_alike_spots(w, of_entry(e), x);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies entry_worth(
        s,
        e,
        w.parts(s),
        w.words(s),
        own_leaves(t, s),
        at,
    ) == w.has(s, of_entry(e), at) by {
        lemma_spot(of_entry(e), t, s, w.words(s), at);
    }
    lemma_says_by(w, e);
}

/// What `keep` gives for an entry at a copied place is an entry for the place itself.
proof fn lemma_kept_stands(
    (t, digits): (ProgramText, Seq<u64>),
    (was, now): (EntryTable, EntryTable),
    e: TableEntry,
    x: ElementPlace,
    n: int,
)
    requires
        in_order(was.entries@, was.named@) && grown(was, now) && asked(t, was, digits).sees(x),
        e.value == x.v && place_alike(e.chip, x.chip) && places_alike(e.place@, x.place),
        asked(t, now, digits).stands_for(n, of_entry(e)),
    ensures
        asked(t, now, digits).stands_for(n, x),
{
    reveal(asked);
    reveal(of_entry);
    reveal(spot);
    let (w, u) = (asked(t, was, digits), asked(t, now, digits));
    lemma_asked_table(w);
    lemma_then_sees(w, u);
    assert(u.sees(x));
    lemma_alike_spots(u, of_entry(e), x);
}

/// A walk ends at this value: an entry that holds the element itself.
fn end_here(
    t: &ProgramText,
    table: &mut EntryTable,
    Ghost(digits): Ghost<Seq<u64>>,
    v: usize,
    chip: &IndexForm,
    place: &[IndexForm],
) -> (n: usize)
    requires
        in_order(old(table).entries@, old(table).named@) && v < t.values@.len(),
        asked(*t, *old(table), digits).sees(spot(v as int, *chip, place@)),
    ensures
        grown(*old(table), *final(table)),
        asked(*t, *final(table), digits).stands_for(n as int, spot(v as int, *chip, place@)),
{
    reveal(place_alike);
    let ghost (was, x) = (*table, spot(v as int, *chip, place@));
    let e = TableEntry {
        value: v,
        element: t.values[v].element,
        works: false,
        chip: copied(chip),
        place: copied_all(place),
        what: EntryOp::Held,
    };
    proof {
        lemma_walk_names();
        lemma_held((*t, was, digits), e, x);
    }
    let n = keep(Ghost(*t), table, Ghost(digits), e);
    proof {
        lemma_kept_stands((*t, digits), (was, *table), e, x, n as int);
    }
    n
}

/// An entry for the operand's element is one for the element of the move.
proof fn lemma_back_stands(
    t: ProgramText,
    (was, now): (EntryTable, EntryTable),
    ranges: KnownRanges,
    (x, y): (ElementPlace, ElementPlace),
    n: int,
)
    requires
        in_order(was.entries@, was.named@) && knows(ranges, was.named@) && grown(was, now),
        asked(t, was, ranges.digits@).sees(x) && is_back(t, ranges, x, y),
        asked(t, now, ranges.digits@).stands_for(n, y),
    ensures
        knows(ranges, now.named@) && asked(t, now, ranges.digits@).stands_for(n, x),
{
    reveal(asked);
    let (w, u) = (asked(t, was, ranges.digits@), asked(t, now, ranges.digits@));
    lemma_asked_table(w);
    lemma_then_sees(w, u);
    lemma_asked_table(u);
    lemma_knows_grown(ranges, was, now);
    assert(u.sees(x));
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] u.runs(s, at) implies u.parts(s)(n, at)
        == u.has(s, x, at) by {
        lemma_stands_for(u, n, y, s, at);
        lemma_back(u, ranges, x, y, s, at);
    }
    lemma_stands_for_by(u, n, x);
}

/// An entry over the parts that its line reads is as `keep` requires it.
proof fn lemma_line_kept(
    (t, digits): (ProgramText, Seq<u64>),
    (was, now): (EntryTable, EntryTable),
    e: TableEntry,
    x: ElementPlace,
)
    requires
        ordered(t) && in_order(was.entries@, was.named@) && grown(was, now),
        asked(t, was, digits).sees(x) && e.value == x.v,
        place_alike(e.chip, x.chip) && places_alike(e.place@, x.place),
        is_line(asked(t, now, digits), e),
    ensures
        entry_sees(e, now.named@, now.entries@.len() as int) && asked(t, now, digits).says(e),
{
    reveal(asked);
    reveal(of_entry);
    reveal(spot);
    let (w, u) = (asked(t, was, digits), asked(t, now, digits));
    lemma_in_order(was, now);
    lemma_asked_table(w);
    lemma_alike_spots(w, of_entry(e), x);
    lemma_then_sees(w, u);
    lemma_asked_table(u);
    assert(u.sees(of_entry(e)));
    lemma_line_says(u, e);
    lemma_line_sees(u, e);
}

/// **Writes out the element at this place of value `v` on this chip.** The answer is the number of
/// its entry. That entry has the value of the element in every run in which each word that the walk
/// read is a whole number, in the range that the caller gave for it if there is one (`stands_for`).
/// The walk does not check those ranges. Or the answer is what the walk needs: finer digits, or a
/// refusal.
///
/// It goes back from each element once, however many lines read it. At a product, a reduction or a
/// sum over the chips the answer is the value of that line (`DigitNeed::Sum`).
pub fn write_out(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    chip: &IndexForm,
    place: &[IndexForm],
) -> (r: Result<usize, DigitNeed>)
    requires
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r matches Ok(n) ==> stands_for(
            *t,
            *final(table),
            old(ranges).digits@,
            n as int,
            v as int,
            *chip,
            place@,
        ),
{
    let mut seen = nothing_seen();
    write_once(t, ends, table, ranges, v, (chip, place), &mut seen)
}

/// The same, where `seen` has what the walk wrote before.
pub(crate) fn write_once(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<usize, DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(n) ==> stands_for(
            *t,
            *final(table),
            old(ranges).digits@,
            n as int,
            v as int,
            *chip,
            place@,
        ),
    decreases v, 3int,
{
    let ghost (t0, r0, x) = (*table, *ranges, spot(v as int, *chip, place@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_asked_table(asked(*t, t0, r0.digits@));
    }
    if place.len() != t.values[v].shape.len() || !is_seen(chip, table) || !are_seen(place, table) {
        return Err(DigitNeed::Refused);
    }
    if let Some(n) = written(Ghost((*t, t0)), seen, &ranges.digits, v, (chip, place)) {
        return Ok(n);
    }
    let n = write_new(t, ends, table, ranges, v, (chip, place), seen)?;
    note_written(Ghost((*t, *table)), seen, &ranges.digits, v, (chip, place), n);
    Ok(n)
}

/// The same of an element that is not written out yet.
fn write_new(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<usize, DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
        place@.len() == t.values@[v as int].shape@.len(),
        asked(*t, *old(table), old(ranges).digits@).sees(spot(v as int, *chip, place@)),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(n) ==> stands_for(
            *t,
            *final(table),
            old(ranges).digits@,
            n as int,
            v as int,
            *chip,
            place@,
        ),
    decreases v, 2int,
{
    reveal(place_alike);
    let ghost (t0, r0, x) = (*table, *ranges, spot(v as int, *chip, place@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_asked_table(asked(*t, t0, r0.digits@));
    }
    let own = &t.values[v];
    if ends.stops[v] || matches!(own.line, Line::Argument(_)) {
        let n = end_here(t, table, Ghost(r0.digits@), v, chip, place);
        proof {
            lemma_knows_grown(r0, t0, *table);
            lemma_seen_on(*t, t0, *table, *seen);
        }
        return Ok(n);
    }
    if let Some(b) = step_back(t, v, chip, place, ranges)? {
        let n = write_once(t, ends, table, ranges, b.x, (&b.chip, &b.place), seen)?;
        proof {
            let y = spot(b.x as int, b.chip, b.place@);
            lemma_back_stands(*t, (t0, *table), r0, (x, y), n as int);
        }
        return Ok(n);
    }
    if let Line::TakeRows { .. } = &own.line {
        return take_out(t, ends, table, ranges, v, (chip, place), seen);
    }
    if let Line::TakeAlong { .. } = &own.line {
        return along_out(t, ends, table, ranges, v, (chip, place), seen);
    }
    if matches!(own.line, Line::Dot { .. } | Line::Reduce { .. } | Line::AllReduce(_)) {
        return Err(DigitNeed::Sum(v));
    }
    let (c, p) = (copied(chip), copied_all(place));
    let made = plain_line(t, ends, table, ranges, v, (&c, &p), seen)?;
    let (what, works) = made;
    let ghost t1 = *table;
    let e = TableEntry { value: v, element: own.element, works, chip: c, place: p, what };
    proof {
        assert(is_entry_of(e, *t, v, made, c, p@));
        let u = asked(*t, t1, r0.digits@);
        assert(is_line(u, e));
        lemma_line_kept((*t, r0.digits@), (t0, t1), e, x);
        lemma_in_order(t0, t1);
    }
    let n = keep(Ghost(*t), table, Ghost(r0.digits@), e);
    proof {
        lemma_grown(t0, t1, *table);
        lemma_knows_grown(*ranges, t1, *table);
        lemma_seen_on(*t, t1, *table, *seen);
        lemma_kept_stands((*t, r0.digits@), (t0, *table), e, x, n as int);
    }
    Ok(n)
}

} // verus!
