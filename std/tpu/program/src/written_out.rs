//! **The walk over a program**: [`write_out`] writes one element of a value out, line by line, as
//! an entry of a table that has the same value.
//!
//! That holds in every run in which each word that the walk read, a number that the program takes
//! from an array, is a whole number, in the range that the caller gave for it if there is one
//! (`words_fit`). The walk does not check those ranges.
//!
//! It goes back from the element. It ends at the program's arguments and at the values that
//! [`WalkEnds`] names. A line that moves elements changes the place (`walk::step_back`), a line
//! that works on single elements is one entry over its operands (`is_line`), and a sum is one over
//! new digits (`is_sum`). A take reads its place from another value (`place_words`).
//!
//! It refuses a sort, a put, a call of an external kernel, and a choice by a value that is not
//! surely a truth value.
#[cfg(verus_keep_ghost)]
use crate::kept::*;
#[cfg(verus_keep_ghost)]
use crate::leaves::lemma_parts_before_it;
use crate::known_numbers::*;
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::number_laws::*;
use crate::place_words::*;
use crate::places::operators::{through_product, through_reduction};
use crate::places::{copied, digit, DigitNeed, IndexForm, KnownRanges};
#[cfg(verus_keep_ghost)]
use crate::places::WordValues;
#[cfg(verus_keep_ghost)]
use crate::places::{in_digits, values, within};
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::value::*;
use crate::walk::*;
use crate::written::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::inside;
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

/// Two steps of a walk are one: the table has grown by both, and the ranges stay known.
proof fn lemma_grown_twice(ranges: KnownRanges, a: EntryTable, b: EntryTable, c: EntryTable)
    requires
        knows(ranges, a.named@) && grown(a, b) && grown(b, c),
    ensures
        knows(ranges, c.named@) && in_order(c.entries@, c.named@) && grown(a, c),
{
    lemma_grown(a, b, c);
    lemma_in_order(a, c);
    lemma_knows_grown(ranges, a, c);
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

/// **Entry `n` is surely a whole number**, and no float's bits, so that a choice by it is known.
/// Every operation gives one but a sum and a cast of bits; a choice does if both of its sides do.
/// Of a leaf nothing is known.
spec fn is_truth(all: Seq<TableEntry>, n: int) -> bool
    decreases n,
{
    &&& 0 <= n < all.len() && all[n].element is Bool
    &&& match all[n].what {
        EntryOp::Select(_, y, z) => y < n && z < n && is_truth(all, y as int) && is_truth(
            all,
            z as int,
        ),
        EntryOp::Binary(op, _, _) => !(op is Add),
        EntryOp::Reduction { by, sizes, .. } => !(by is Add) && sizes@.len() > 0,
        EntryOp::Compare(..)
        | EntryOp::IsFinite(_)
        | EntryOp::Constant(_)
        | EntryOp::Count(_)
        | EntryOp::Chip
        | EntryOp::Convert(_)
        | EntryOp::Unary(..) => true,
        _ => false,
    }
}

/// Then it is one in every run.
proof fn lemma_truth(w: WalkContext, n: int, s: RunInputs, at: Seq<int>)
    requires
        w.ok() && is_truth(w.b.entries@, n),
    ensures
        w.parts(s)(n, at) is Int,
    decreases n,
{
    reveal(entry_worth);
    reveal(exact_of);
    reveal(full);
    lemma_asked_runs(w);
    let (all, named, ls) = (w.b.entries@, w.b.named@, own_leaves(w.t, s));
    let (e, f) = (all[n], parts_before(all, named, s, ls, n));
    lemma_worth(all, named, s, ls, n, at);
    lemma_types();
    reveal(said);
    reveal(crate::number::is_of_type);
    reveal(truth);
    match e.what {
        EntryOp::Select(_, y, z) => {
            lemma_truth(w, y as int, s, at);
            lemma_truth(w, z as int, s, at);
            lemma_part(all, named, s, ls, n, y as int, at);
            lemma_part(all, named, s, ls, n, z as int, at);
            reveal(chosen);
        },
        EntryOp::Binary(..) => {
            reveal(two);
            reveal(two_wholes);
            reveal(two_reals);
            reveal(bits_and_whole);
            reveal(whole);
        },
        EntryOp::Reduction { by, sizes, x } => {
            lemma_fold_truth(by, e.element, sizes@, summed_at(f, x as int, at));
        },
        EntryOp::Unary(..) => {
            reveal(one);
            reveal(whole);
            reveal(logarithm);
        },
        EntryOp::Convert(_) | EntryOp::Count(_) => {
            reveal(converted);
        },
        EntryOp::Constant(_) => {
            reveal(constant);
            reveal(whole);
        },
        _ => {
            reveal(compared);
        },
    }
}

/// The largest and the smallest of some numbers are no float's bits.
proof fn lemma_fold_truth(
    by: Reduction,
    e: Element,
    sizes: Seq<u64>,
    f: spec_fn(Seq<int>) -> ElementValue,
)
    requires
        !(by is Add) && sizes.len() > 0,
    ensures
        !(gathered_over(by, e, sizes, f) is Held) && !(gathered_over(by, e, sizes, f) is HeldLost),
{
    let row = |k: int| gathered_over(by, e, sizes.drop_first(), |rest: Seq<int>| f(seq![k] + rest));
    let n = sizes[0] as nat;
    lemma_over_more(by, e, sizes, f, row);
    if n == 0 {
        lemma_fold_none(e, row);
    } else {
        lemma_fold_more(by, e, (n - 1) as nat, row);
        reveal(two);
        reveal(two_wholes);
        reveal(two_reals);
        reveal(bits_and_whole);
    }
}

/// Whether entry `n` is surely a truth value (`is_truth`), asked of the table.
fn is_sure(table: &EntryTable, n: usize) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
    ensures
        r ==> is_truth(table.entries@, n as int),
    decreases n,
{
    reveal(parts_stand);
    proof {
        lemma_parts_before_it(*table, n as int);
    }
    let e = &table.entries[n];
    if e.element != Element::Bool {
        return false;
    }
    match &e.what {
        EntryOp::Select(_, y, z) => is_sure(table, *y) && is_sure(table, *z),
        EntryOp::Binary(op, _, _) => !matches!(op, BinaryOp::Add),
        EntryOp::Reduction { by, sizes, .. } => !matches!(by, Reduction::Add) && !sizes.is_empty(),
        EntryOp::Compare(..)
        | EntryOp::IsFinite(_)
        | EntryOp::Constant(_)
        | EntryOp::Count(_)
        | EntryOp::Chip
        | EntryOp::Convert(_)
        | EntryOp::Unary(..) => true,
        _ => false,
    }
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

/// Where a product reads its first factor, by the result's place and the place in the summed
/// dimensions.
spec fn goes_x(axes: nat, batch: Seq<u64>, sum: Seq<u64>) -> spec_fn(Seq<int>, Seq<int>) -> Seq<
    int,
> {
    |i: Seq<int>, k: Seq<int>| in_product(axes, (batch, sum), batch.len() as int, i, k)
}

/// The same for its second factor.
spec fn goes_y(axes: nat, batch: Seq<u64>, sum: Seq<u64>, first: int) -> spec_fn(
    Seq<int>,
    Seq<int>,
) -> Seq<int> {
    |i: Seq<int>, k: Seq<int>| in_product(axes, (batch, sum), first, i, k)
}

/// Where a reduction reads its operand.
spec fn goes_through(axes: nat, dims: Seq<u64>) -> spec_fn(Seq<int>, Seq<int>) -> Seq<int> {
    |i: Seq<int>, k: Seq<int>| in_reduction(axes, dims, i, k)
}

/// The entry is the sum of its line: its parts are the elements that the line reads, where the new
/// digits are the place in the summed dimensions, or the chip in a sum over the chips.
#[verifier::opaque]
spec fn is_sum(w: WalkContext, e: TableEntry) -> bool {
    let (t, v) = (w.t, e.value as int);
    &&& v < t.values@.len() && e.element == t.values@[v].element
    &&& match (t.values@[v].line, e.what) {
        (
            Line::Dot { x, y, batch_x, batch_y, sum_x, sum_y },
            EntryOp::Product { sizes, x: a, y: b },
        ) => {
            let (p, q) = (spot(x as int, e.chip, e.place@), spot(y as int, e.chip, e.place@));
            let (from, other) = (t.values@[x as int].shape@, t.values@[y as int].shape@);
            let rest = from.len() - sum_x@.len();
            &&& e.works && sizes@ == lengths_of(from, sum_x@)
            &&& reads_at(w, sizes@, a as int, p, goes_x(from.len(), batch_x@, sum_x@))
            &&& reads_at(w, sizes@, b as int, q, goes_y(other.len(), batch_y@, sum_y@, rest))
        },
        (Line::Reduce { x, by, dims }, EntryOp::Reduction { by: o, sizes, x: a }) => {
            let (p, from) = (spot(x as int, e.chip, e.place@), t.values@[x as int].shape@);
            &&& o == by && e.works == (by is Add) && sizes@ == lengths_of(from, dims@)
            &&& reads_at(w, sizes@, a as int, p, goes_through(from.len(), dims@))
        },
        (Line::AllReduce(x), EntryOp::OverChips(a)) => e.works && reads_chips(
            w,
            a as int,
            spot(x as int, e.chip, e.place@),
        ),
        _ => false,
    }
}

/// Entry `a` has the value of the element of `x` at the place that `goes` gives for the sum's
/// digits `k`.
#[verifier::opaque]
spec fn reads_at(
    w: WalkContext,
    sizes: Seq<u64>,
    a: int,
    x: ElementPlace,
    goes: spec_fn(Seq<int>, Seq<int>) -> Seq<int>,
) -> bool {
    &&& 0 <= a < w.b.entries@.len()
    &&& forall|s: RunInputs, at: Seq<int>, k: Seq<int>|
        #![trigger w.runs(s, at), inside(sizes, k)]
        w.runs(s, at) && inside(sizes, k) ==> w.parts(s)(a, at + k) == value(
            w.t.values@,
            w.t.kernels@,
            s,
            x.v,
            x.chip.value(w.words(s), at),
            goes(values(x.place, w.words(s), at), k),
        )
}

/// The same where the new digit is the chip.
#[verifier::opaque]
spec fn reads_chips(w: WalkContext, a: int, x: ElementPlace) -> bool {
    &&& 0 <= a < w.b.entries@.len()
    &&& forall|s: RunInputs, at: Seq<int>, p: int|
        #![trigger w.runs(s, at), at.push(p)]
        w.runs(s, at) && 0 <= p < s.chips ==> w.parts(s)(a, at.push(p)) == value(
            w.t.values@,
            w.t.kernels@,
            s,
            x.v,
            p,
            values(x.place, w.words(s), at),
        )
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
            enters_of(s.chips, e, parts, at),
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

/// **The entry of a sum has the value of the sum's element.**
proof fn lemma_sum_says(w: WalkContext, e: TableEntry)
    requires
        ordered(w.t) && is_sum(w, e),
    ensures
        w.says(e),
{
    reveal(chips_at);
    reveal(enters_of);
    reveal(exact_of);
    reveal(of_entry);
    reveal(spot);
    reveal(summed_at);
    reveal(is_sum);
    reveal(rounds);
    reveal(reads_at);
    reveal(reads_chips);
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
        match (t.values@[v].line, e.what) {
            (
                Line::Dot { x, y, batch_x, batch_y, sum_x, sum_y },
                EntryOp::Product { sizes, x: a, y: b },
            ) => {
                let f = (summed_at(parts, a as int, at), summed_at(parts, b as int, at));
                lemma_dot(t, s, v, (x, y), (batch_x, batch_y), (sum_x, sum_y), f, c, i);
            },
            (Line::Reduce { x, by, dims }, EntryOp::Reduction { sizes, x: a, .. }) => {
                lemma_reduce(t, s, v, x, by, dims, summed_at(parts, a as int, at), c, i);
            },
            (Line::AllReduce(x), EntryOp::OverChips(a)) => {
                let f = chips_at(parts, a as int, at);
                assert forall|p: int| 0 <= p < s.chips implies #[trigger] f(p) == value(
                    t.values@,
                    t.kernels@,
                    s,
                    x as int,
                    p,
                    i,
                ) by {
                    assert(f(p) == parts(a as int, at.push(p)));
                }
                lemma_all_reduce(t, s, v, x, f, c, i);
            },
            _ => {},
        }
    }
    lemma_says_by(w, e);
}

/// The parts and the words of such an entry are in the table.
proof fn lemma_line_sees(w: WalkContext, e: TableEntry)
    requires
        is_line(w, e) || is_sum(w, e),
        w.sees(of_entry(e)),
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
    reveal(is_sum);
    reveal(reads_at);
    reveal(reads_chips);
    lemma_asked_table(w);
    if let (Line::Iota { dim }, EntryOp::Count(p)) = (w.t.values@[e.value as int].line, e.what) {
        if is_line(w, e) {
            assert(sees(e.place@[dim as int], w.b.named@, w.b.entries@.len() as int));
        }
    }
}

// ---------------------------------------------------------------- The walk
/// The entries of two values at one place.
fn both_out(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    Ghost(v): Ghost<int>,
    (x, y): (usize, usize),
    (chip, place): (&IndexForm, &[IndexForm]),
) -> (r: Result<(usize, usize), DigitNeed>)
    requires
        ready(*t, *ends, *old(table), *old(ranges)) && x < v && y < v && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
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
    let a = write_out(t, ends, table, ranges, x, chip, place)?;
    let ghost t1 = *table;
    proof {
        lemma_in_order(t0, t1);
    }
    let b = write_out(t, ends, table, ranges, y, chip, place);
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
    chip: &IndexForm,
    place: &[IndexForm],
) -> (r: Result<(EntryOp, bool), DigitNeed>)
    requires
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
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
            let a = write_out(t, ends, table, ranges, *x, chip, place)?;
            Ok((EntryOp::Convert(a), !is_wider(t.values[*x].element, own.element)))
        },
        Line::BitcastConvert(x) => {
            let a = write_out(t, ends, table, ranges, *x, chip, place)?;
            Ok((EntryOp::Bits(t.values[*x].element, a), false))
        },
        Line::IsFinite(x) => {
            let a = write_out(t, ends, table, ranges, *x, chip, place)?;
            Ok((EntryOp::IsFinite(a), false))
        },
        Line::Unary(op, x) => {
            let a = write_out(t, ends, table, ranges, *x, chip, place)?;
            Ok((EntryOp::Unary(*op, a), !matches!(op, UnaryOp::Negate)))
        },
        Line::Binary(op, x, y) => {
            let n = both_out(t, ends, table, ranges, Ghost(v as int), (*x, *y), (chip, place))?;
            let works = !matches!(op, BinaryOp::Maximum | BinaryOp::Minimum);
            Ok((EntryOp::Binary(*op, n.0, n.1), works))
        },
        Line::Compare(order, x, y) => {
            let n = both_out(t, ends, table, ranges, Ghost(v as int), (*x, *y), (chip, place))?;
            Ok((EntryOp::Compare(*order, n.0, n.1), false))
        },
        Line::Select(on, yes, no) => {
            let n = both_out(t, ends, table, ranges, Ghost(v as int), (*on, *yes), (chip, place))?;
            let ghost t1 = *table;
            proof {
                lemma_in_order(t0, t1);
            }
            let m = write_out(t, ends, table, ranges, *no, chip, place);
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

/// An operand of a sum, written out at the place that goes with the new digits.
proof fn lemma_reads_at(
    w: WalkContext,
    sizes: Seq<u64>,
    a: int,
    x: ElementPlace,
    inner: Seq<IndexForm>,
    bound: Seq<IndexForm>,
    goes: spec_fn(Seq<int>, Seq<int>) -> Seq<int>,
)
    requires
        w.ok() && all_still(x, w.b.named@, w.digits.len() as int),
        asked(w.t, w.b, w.digits + sizes).stands_for(a, spot(x.v, x.chip, inner)),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            values(inner, words, at) == goes(values(x.place, words, at), values(bound, words, at)),
        forall|words: WordValues, at: Seq<int>, k: Seq<int>|
            at.len() == w.digits.len() && k.len() == sizes.len() ==> #[trigger] values(
                bound,
                words,
                at + k,
            ) == k,
    ensures
        reads_at(w, sizes, a, x, goes),
{
    reveal(asked);
    reveal(spot);
    reveal(reads_at);
    let (u, y) = (asked(w.t, w.b, w.digits + sizes), spot(x.v, x.chip, inner));
    lemma_asked_runs(w);
    lemma_asked_runs(u);
    lemma_asked_table(u);
    assert forall|s: RunInputs, at: Seq<int>, k: Seq<int>|
        #![trigger w.runs(s, at), inside(sizes, k)]
        w.runs(s, at) && inside(sizes, k) implies w.parts(s)(a, at + k) == value(
        w.t.values@,
        w.t.kernels@,
        s,
        x.v,
        x.chip.value(w.words(s), at),
        goes(values(x.place, w.words(s), at), k),
    ) by {
        let words = w.words(s);
        lemma_opened_runs(w, u, sizes, s, at, k);
        lemma_stands_for(u, a, y, s, at + k);
        lemma_spot(y, w.t, s, words, at + k);
        lemma_all_still(w, s, x, at, k);
        assert(values(bound, words, at + k) == k);
        assert(values(inner, words, at + k) == goes(
            values(x.place, words, at + k),
            values(bound, words, at + k),
        ));
    }
}

/// The operand of a sum over the chips, with the chip as the new digit.
proof fn lemma_reads_chips(w: WalkContext, a: int, x: ElementPlace, there: IndexForm)
    requires
        w.ok() && all_still(x, w.b.named@, w.digits.len() as int),
        asked(w.t, w.b, w.digits + seq![w.t.chips]).stands_for(a, spot(x.v, there, x.place)),
        forall|words: WordValues, at: Seq<int>|
            w.digits.len() < at.len() ==> #[trigger] there.value(words, at)
                == at[w.digits.len() as int],
    ensures
        reads_chips(w, a, x),
{
    reveal(asked);
    reveal(in_run);
    reveal(spot);
    reveal(reads_chips);
    let sizes = seq![w.t.chips];
    let (u, y) = (asked(w.t, w.b, w.digits + sizes), spot(x.v, there, x.place));
    lemma_asked_runs(w);
    lemma_asked_runs(u);
    lemma_asked_table(u);
    assert forall|s: RunInputs, at: Seq<int>, p: int|
        #![trigger w.runs(s, at), at.push(p)]
        w.runs(s, at) && 0 <= p < s.chips implies w.parts(s)(a, at.push(p)) == value(
        w.t.values@,
        w.t.kernels@,
        s,
        x.v,
        p,
        values(x.place, w.words(s), at),
    ) by {
        let (words, k) = (w.words(s), seq![p]);
        assert(inside(sizes, k)) by {
            reveal(inside);
        }
        lemma_opened_runs(w, u, sizes, s, at, k);
        assert(at + k =~= at.push(p));
        lemma_stands_for(u, a, y, s, at + k);
        lemma_spot(y, w.t, s, words, at + k);
        lemma_all_still(w, s, x, at, k);
        assert(there.value(words, at + k) == p);
    }
}

/// The same for every value at one place.
proof fn lemma_still_places(
    chip: IndexForm,
    place: Seq<IndexForm>,
    named: Seq<NamedWord>,
    depth: int,
)
    requires
        is_still(chip, named, depth),
        forall|d: int| 0 <= d < place.len() ==> is_still(#[trigger] place[d], named, depth),
    ensures
        forall|v: int| all_still(#[trigger] spot(v, chip, place), named, depth),
{
    reveal(all_still);
    reveal(spot);
}

/// A product or a reduction, as an entry over new digits.
fn sum_line(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    chip: &IndexForm,
    place: &[IndexForm],
) -> (r: Result<(EntryOp, bool), DigitNeed>)
    requires
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r matches Ok(w) ==> forall|e: TableEntry|
            is_entry_of(e, *t, v, w, *chip, place@) ==> #[trigger] is_sum(
                asked(*t, *final(table), old(ranges).digits@),
                e,
            ),
    decreases v, 1int,
{
    reveal(is_sum);
    let ghost (t0, digits) = (*table, ranges.digits@);
    proof {
        lemma_walk_names();
        lemma_before(*t, v as int);
        lemma_grown_self(*table);
    }
    let depth = ranges.digits.len();
    if !stays(chip, table, depth) || !all_stay(place, table, depth) {
        return Err(DigitNeed::Refused);
    }
    proof {
        lemma_still_places(*chip, place@, t0.named@, depth as int);
    }
    match &t.values[v].line {
        Line::Dot { x, y, batch_x, batch_y, sum_x, sum_y } => {
            let (from, other) = (&t.values[*x].shape, &t.values[*y].shape);
            let sizes = refuse(lengths_there(from, sum_x))?;
            if sum_x.len() > from.len() || depth >= usize::MAX - sizes.len() {
                return Err(DigitNeed::Refused);
            }
            let (mut inner, bound) = opened(ranges, &sizes);
            proof {
                lemma_opened_knows(*ranges, inner, sizes@, table.named@);
            }
            let (first, rest) = (batch_x.len(), from.len() - sum_x.len());
            let px = refuse(through_product(from.len(), (batch_x, sum_x), first, place, &bound))?;
            let py = refuse(through_product(other.len(), (batch_y, sum_y), rest, place, &bound))?;
            let a = write_out(t, ends, table, &mut inner, *x, chip, &px);
            let ghost t1 = *table;
            proof {
                lemma_knows_grown(*ranges, t0, t1);
                lemma_in_order(t0, t1);
            }
            let a = a?;
            let b = write_out(t, ends, table, &mut inner, *y, chip, &py);
            let ghost u = asked(*t, *table, digits);
            proof {
                lemma_grown_twice(*ranges, t0, t1, *table);
                let more = digits + sizes@;
                lemma_asked_table(asked(*t, t1, more));
                lemma_then_sees(asked(*t, t1, more), asked(*t, *table, more));
                lemma_asked_table(u);
                assert(asked(*t, *table, more).stands_for(a as int, spot(*x as int, *chip, px@)));
            }
            let b = b?;
            proof {
                let (p, q) = (spot(*x as int, *chip, place@), spot(*y as int, *chip, place@));
                lemma_still_grown(p, t0, *table, depth as int);
                lemma_still_grown(q, t0, *table, depth as int);
                let gx = goes_x(from@.len(), batch_x@, sum_x@);
                let gy = goes_y(other@.len(), batch_y@, sum_y@, rest as int);
                lemma_reads_at(u, sizes@, a as int, p, px@, bound@, gx);
                lemma_reads_at(u, sizes@, b as int, q, py@, bound@, gy);
            }
            Ok((EntryOp::Product { sizes, x: a, y: b }, true))
        },
        Line::Reduce { x, by, dims } => {
            let from = &t.values[*x].shape;
            let sizes = refuse(lengths_there(from, dims))?;
            if depth >= usize::MAX - sizes.len() {
                return Err(DigitNeed::Refused);
            }
            let (mut inner, bound) = opened(ranges, &sizes);
            proof {
                lemma_opened_knows(*ranges, inner, sizes@, table.named@);
            }
            let px = refuse(through_reduction(from.len(), dims, place, &bound))?;
            let a = write_out(t, ends, table, &mut inner, *x, chip, &px);
            let ghost u = asked(*t, *table, digits);
            proof {
                lemma_knows_grown(*ranges, t0, *table);
                lemma_in_order(t0, *table);
                lemma_asked_table(u);
            }
            let a = a?;
            proof {
                let (p, g) = (spot(*x as int, *chip, place@), goes_through(from@.len(), dims@));
                lemma_still_grown(p, t0, *table, depth as int);
                lemma_reads_at(u, sizes@, a as int, p, px@, bound@, g);
            }
            Ok((EntryOp::Reduction { by: *by, sizes, x: a }, matches!(by, Reduction::Add)))
        },
        Line::AllReduce(x) => {
            let sizes = vec![t.chips];
            if depth >= usize::MAX - 1 {
                return Err(DigitNeed::Refused);
            }
            let (mut inner, _) = opened(ranges, &sizes);
            proof {
                lemma_opened_knows(*ranges, inner, sizes@, table.named@);
            }
            let there = digit(depth);
            let a = write_out(t, ends, table, &mut inner, *x, &there, place);
            let ghost u = asked(*t, *table, digits);
            proof {
                lemma_knows_grown(*ranges, t0, *table);
                lemma_in_order(t0, *table);
                lemma_asked_table(u);
            }
            let a = a?;
            proof {
                let p = spot(*x as int, *chip, place@);
                lemma_still_grown(p, t0, *table, depth as int);
                assert(sizes@ =~= seq![t.chips]);
                lemma_reads_chips(u, a as int, p, there);
            }
            Ok((EntryOp::OverChips(a), true))
        },
        _ => Err(DigitNeed::Refused),
    }
}

/// An entry for an element at a copied place is one for the place itself.
proof fn lemma_alike_spots(w: WalkContext, x: ElementPlace, y: ElementPlace)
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
        is_line(asked(t, now, digits), e) || is_sum(asked(t, now, digits), e),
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
    if is_sum(u, e) {
        lemma_sum_says(u, e);
    } else {
        lemma_line_says(u, e);
    }
    lemma_line_sees(u, e);
}

/// **Writes out the element at this place of value `v` on this chip.** The answer is the number of
/// its entry. That entry has the value of the element in every run in which each word that the walk
/// read is a whole number, in the range that the caller gave for it if there is one (`stands_for`).
/// The walk does not check those ranges. Or the answer is what the walk needs: finer digits, or a
/// refusal.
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
    if place.len() != own.shape.len() || !is_seen(chip, table) || !are_seen(place, table) {
        return Err(DigitNeed::Refused);
    }
    if ends.stops[v] || matches!(own.line, Line::Argument(_)) {
        let n = end_here(t, table, Ghost(r0.digits@), v, chip, place);
        proof {
            lemma_knows_grown(r0, t0, *table);
        }
        return Ok(n);
    }
    if let Some(b) = step_back(t, v, chip, place, ranges)? {
        let n = write_out(t, ends, table, ranges, b.x, &b.chip, &b.place)?;
        proof {
            let y = spot(b.x as int, b.chip, b.place@);
            lemma_back_stands(*t, (t0, *table), r0, (x, y), n as int);
        }
        return Ok(n);
    }
    if let Line::TakeRows { .. } = &own.line {
        return take_out(t, ends, table, ranges, v, chip, place);
    }
    if let Line::TakeAlong { .. } = &own.line {
        return along_out(t, ends, table, ranges, v, chip, place);
    }
    let sum = matches!(own.line, Line::Dot { .. } | Line::Reduce { .. } | Line::AllReduce(_));
    let (c, p) = (copied(chip), copied_all(place));
    let made = if sum {
        sum_line(t, ends, table, ranges, v, &c, &p)?
    } else {
        plain_line(t, ends, table, ranges, v, &c, &p)?
    };
    let (what, works) = made;
    let ghost t1 = *table;
    let e = TableEntry { value: v, element: own.element, works, chip: c, place: p, what };
    proof {
        assert(is_entry_of(e, *t, v, made, c, p@));
        let u = asked(*t, t1, r0.digits@);
        assert(is_line(u, e) || is_sum(u, e));
        lemma_line_kept((*t, r0.digits@), (t0, t1), e, x);
        lemma_in_order(t0, t1);
    }
    let n = keep(Ghost(*t), table, Ghost(r0.digits@), e);
    proof {
        lemma_grown(t0, t1, *table);
        lemma_knows_grown(*ranges, t1, *table);
        lemma_kept_stands((*t, r0.digits@), (t0, *table), e, x, n as int);
    }
    Ok(n)
}

} // verus!
