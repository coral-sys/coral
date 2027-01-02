//! **Whole numbers that a program reads, as parts of a place.**
//!
//! A take reads its operand at a place that stands in another value. So the number there is written
//! out first, as a form (`word_once`): a number where the walk ends is a WORD of the table, a line
//! that moves it or casts it between whole-number types keeps it, and a sum, a difference or a
//! product with a constant is a form again, if its type has room for it. Then the take is a step to
//! another place, as a move is (`take_out`, `along_out`).
//!
//! The model clamps a place outside of the operand to its edge. Here such a take is refused, unless
//! the known ranges show that the place is inside.
use crate::kept::same_sizes;
#[cfg(verus_keep_ghost)]
use crate::kept::{place_alike, places_alike};
use crate::known_numbers::*;
use crate::lines::*;
use crate::met::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::number_laws::*;
use crate::places::{constant, copied, is_inside, times_plus, word, DigitNeed, IndexForm, KnownRanges};
#[cfg(verus_keep_ghost)]
use crate::places::WordValues;
#[cfg(verus_keep_ghost)]
use crate::places::{values, within};
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::value::*;
use crate::walk::*;
use crate::written::*;
use crate::written_out::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{width, inside};
use vstd::prelude::*;

verus! {

/// **The element is the whole number that the form `p` is**, in every run of the context (`runs`),
/// which has each word in its range.
pub(crate) open(crate) spec fn tells(w: WalkContext, x: ElementPlace, p: IndexForm) -> bool {
    &&& w.sees(x) && w.sees_one(p)
    &&& forall|s: RunInputs, at: Seq<int>| #[trigger]
        w.runs(s, at) ==> w.has(s, x, at) == ElementValue::Int(p.value(w.words(s), at))
}

/// It is so in a table that has grown too.
pub(crate) proof fn lemma_tells_then(w: WalkContext, u: WalkContext, x: ElementPlace, p: IndexForm)
    requires
        w.then(u) && tells(w, x, p),
    ensures
        tells(u, x, p),
{
    lemma_asked_runs(w);
    lemma_asked_table(w);
    lemma_asked_runs(u);
    lemma_asked_table(u);
    lemma_then_sees(w, u);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] u.runs(s, at) implies u.has(s, x, at)
        == ElementValue::Int(p.value(u.words(s), at)) by {
        lemma_then(w, u, s, at);
    }
}

/// Whether two ranges are the same.
fn same_range(a: Option<(i64, i64)>, b: Option<(i64, i64)>) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (Some(x), Some(y)) => x.0 == y.0 && x.1 == y.1,
        (None, None) => true,
        _ => false,
    }
}

/// The word of the table for this entry, these digits and this range, if there is one.
fn named_before(
    table: &EntryTable,
    ranges: &KnownRanges,
    n: usize,
    range: Option<(i64, i64)>,
) -> (r: Option<usize>)
    requires
        knows(*ranges, table.named@),
    ensures
        r matches Some(w) ==> w < table.named@.len() && table.named@[w as int].entry == n
            && table.named@[w as int].digits@ == ranges.digits@ && table.named@[w as int].range
            == range,
{
    let mut w = 0;
    while w < table.named.len()
        invariant
            w <= table.named.len(),
        decreases table.named.len() - w,
    {
        let one = &table.named[w];
        if one.entry == n && same_sizes(&one.digits, &ranges.digits) && same_range(
            one.range,
            range,
        ) {
            return Some(w);
        }
        w += 1;
    }
    None
}

/// A table with one word more, or none, has grown.
proof fn lemma_named_table(was: EntryTable, now: EntryTable, n: int)
    requires
        in_order(was.entries@, was.named@) && 0 <= n < was.entries@.len(),
        now.entries@ == was.entries@,
        now.named@ == was.named@ || now.named@ == was.named@.push(now.named@.last())
            && now.named@.last().entry == n,
    ensures
        grown(was, now),
{
    reveal(begins);
    reveal(grown);
    reveal(in_order);
    assert forall|k: int| 0 <= k < now.entries@.len() implies entry_sees(
        #[trigger] now.entries@[k],
        now.named@,
        k,
    ) by {
        lemma_entry_sees_more(was.entries@[k], was.named@, now.named@, k);
    }
    assert forall|k: int| 0 <= k < now.named@.len() implies (#[trigger] now.named@[k]).entry
        < now.entries@.len() by {
        if k < was.named@.len() {
            assert(now.named@[k] == was.named@[k]);
        }
    }
}

/// **Entry `n` as a word, read at all digits that there are.**
fn named_at(
    Ghost(t): Ghost<ProgramText>,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    n: usize,
    range: Option<(i64, i64)>,
    Ghost(x): Ghost<ElementPlace>,
) -> (p: IndexForm)
    requires
        in_order(old(table).entries@, old(table).named@),
        knows(*old(ranges), old(table).named@),
        asked(t, *old(table), old(ranges).digits@).stands_for(n as int, x),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        tells(asked(t, *final(table), old(ranges).digits@), x, p),
{
    reveal(knows);
    let ghost (t0, r0) = (*table, *ranges);
    let w = match named_before(table, ranges, n, range) {
        Some(w) => w,
        None => {
            let digits = copied_sizes(&ranges.digits);
            let w = table.named.len();
            table.named.push(NamedWord { entry: n, digits, range });
            assert(table.named@ =~= t0.named@.push(table.named@.last()));
            w
        },
    };
    proof {
        lemma_walk_names();
        lemma_asked_table(asked(t, t0, r0.digits@));
        lemma_named_table(t0, *table, n as int);
        lemma_knows_grown(r0, t0, *table);
    }
    while ranges.words.len() <= w
        invariant
            w < table.named@.len() && ranges.digits@ == r0.digits@,
            knows(*ranges, table.named@),
        decreases w + 1 - ranges.words.len(),
    {
        let ghost first = *ranges;
        ranges.words.push(None);
        proof {
            lemma_knows_one(first, *ranges, table.named@, first.words@.len() as int);
        }
    }
    let ghost first = *ranges;
    ranges.words.set(w, range);
    let p = word(w);
    proof {
        assert(ranges.digits@.take(ranges.digits@.len() as int) =~= ranges.digits@);
        lemma_knows_one(first, *ranges, table.named@, w as int);
        let (a, b) = (asked(t, t0, r0.digits@), asked(t, *table, r0.digits@));
        lemma_asked_table(b);
        lemma_then_sees(a, b);
        lemma_named_tells(b, n as int, w as int, x, p);
    }
    p
}

/// The ranges stay known if one more is unknown, or is the one that the table has for its word.
proof fn lemma_knows_one(a: KnownRanges, b: KnownRanges, named: Seq<NamedWord>, w: int)
    requires
        knows(a, named) && a.digits@ == b.digits@ && 0 <= w < b.words@.len() <= named.len(),
        b.words@.len() == a.words@.len() || b.words@.len() == a.words@.len() + 1 && w
            == a.words@.len(),
        forall|k: int| 0 <= k < a.words@.len() && k != w ==> b.words@[k] == a.words@[k],
        b.words@[w] is Some ==> b.words@[w] == named[w].range && named[w].digits@ == b.digits@
            && b.digits@.take(b.digits@.len() as int) == b.digits@,
    ensures
        knows(b, named),
{
    reveal(knows);
    assert forall|k: int| 0 <= k < b.words@.len() implies match #[trigger] b.words@[k] {
        Some(r) => named[k].range == Some(r) && named[k].digits@.len() <= b.digits@.len()
            && named[k].digits@ == b.digits@.take(named[k].digits@.len() as int),
        None => true,
    } by {
        if k != w {
            assert(b.words@[k] == a.words@[k]);
        }
    }
}

/// An entry has its words in a longer list too.
proof fn lemma_entry_sees_more(e: TableEntry, named: Seq<NamedWord>, more: Seq<NamedWord>, n: int)
    requires
        entry_sees(e, named, n) && begins(named, more),
    ensures
        entry_sees(e, more, n),
{
    reveal(all_see);
    reveal(begins);
    reveal(entry_sees);
    reveal(sees);
    assert forall|p: IndexForm| sees(p, named, n) implies #[trigger] sees(p, more, n) by {
        assert forall|w: int| 0 <= w < p.words@.len() implies (#[trigger] more[w]).entry < n by {
            assert(more[w] == named[w]);
        }
    }
    assert forall|d: int| 0 <= d < e.place@.len() implies sees(#[trigger] e.place@[d], more, n) by {
        assert(sees(e.place@[d], named, n));
    }
}

/// The word of an entry is the number of its element.
proof fn lemma_named_tells(w: WalkContext, n: int, k: int, x: ElementPlace, p: IndexForm)
    requires
        w.ok() && w.stands_for(n, x),
        0 <= k < w.b.named@.len() && w.b.named@[k].entry == n && w.b.named@[k].digits@ == w.digits,
        p.words@.len() == k + 1,
        forall|words: WordValues, at: Seq<int>| #[trigger] p.value(words, at) == words(k, at),
    ensures
        tells(w, x, p),
{
    reveal(full);
    reveal(crate::places::in_digits);
    reveal(in_order);
    reveal(in_run);
    reveal(sees);
    reveal(words_fit);
    reveal(words_of);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    let (all, named) = (w.b.entries@, w.b.named@);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies w.has(s, x, at)
        == ElementValue::Int(p.value(w.words(s), at)) by {
        let leaves = own_leaves(w.t, s);
        lemma_stands_for(w, n, x, s, at);
        assert(at.take(w.digits.len() as int) =~= at);
        assert(near(at, at)) by {
            reveal(near);
        }
        lemma_word(all, named, s, leaves, all.len() as int, k, at);
        assert(is_word(named[k], worth(all, named, s, leaves, named[k].entry as int, at)));
        reveal(is_word);
        reveal(whole_of);
    }
}

/// The same lengths again.
pub(crate) fn copied_sizes(a: &[u64]) -> (r: Vec<u64>)
    ensures
        r@ == a@,
{
    let mut out: Vec<u64> = Vec::new();
    while out.len() < a.len()
        invariant
            out.len() <= a.len(),
            forall|i: int| 0 <= i < out.len() ==> out@[i] == a@[i],
        decreases a.len() - out.len(),
    {
        out.push(a[out.len()]);
    }
    assert(out@ =~= a@);
    out
}

/// A whole-number type of 32 bits.
spec fn is_32(e: Element) -> bool {
    e is I32 || e is U32
}

/// A number from 0 to below `2^31` has the same bits in both types of 32 bits.
proof fn lemma_bits_32(m: Meaning, n: int, from: Element, to: Element)
    requires
        0 <= n <= 0x7FFF_FFFF && is_32(from) && is_32(to),
    ensures
        same_bits(m, ElementValue::Int(n), from, to) == ElementValue::Int(n),
{
    reveal(same_bits);
    reveal(pattern);
    reveal(of_pattern);
    reveal(patterns);
    reveal(range);
    reveal(width);
    reveal(is_float);
    vstd::arithmetic::div_mod::lemma_small_mod(n as nat, 0x1_0000_0000);
}

/// The sum, the difference or the product of two numbers.
spec fn of_two(op: BinaryOp, a: int, b: int) -> int {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Subtract => a - b,
        _ => a * b,
    }
}

/// The number of a form that has no digit and no word.
fn as_number(p: &IndexForm) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            p.value(words, at) == n,
{
    reveal(IndexForm::value);
    reveal(crate::places::dot);
    if !p.steps.is_empty() || !p.words.is_empty() {
        return None;
    }
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            p.value(words, at) == p.constant by {
            crate::places::lemma_longer(p.steps@, crate::places::digits_at(at), 0, at.len());
        }
    }
    Some(p.constant)
}

/// The form of a sum, of a difference, or of a product with a constant.
fn both_as(op: BinaryOp, a: &IndexForm, b: &IndexForm) -> (r: Option<IndexForm>)
    ensures
        r matches Some(p) ==> (op is Add || op is Subtract || op is Multiply) && forall|
            words: WordValues,
            at: Seq<int>,
        | #[trigger]
            p.value(words, at) == of_two(op, a.value(words, at), b.value(words, at)),
{
    match op {
        BinaryOp::Add => times_plus(a, 1, b),
        BinaryOp::Subtract => times_plus(b, -1, a),
        BinaryOp::Multiply => {
            let none = constant(0);
            if let Some(n) = as_number(b) {
                let p = times_plus(a, n, &none)?;
                proof {
                    assert forall|words: WordValues, at: Seq<int>| #[trigger]
                        p.value(words, at) == a.value(words, at) * b.value(words, at) by {
                        assert(b.value(words, at) == n);
                        vstd::arithmetic::mul::lemma_mul_is_commutative(
                            n as int,
                            a.value(words, at),
                        );
                    }
                }
                Some(p)
            } else if let Some(n) = as_number(a) {
                let p = times_plus(b, n, &none)?;
                proof {
                    assert forall|words: WordValues, at: Seq<int>| #[trigger]
                        p.value(words, at) == a.value(words, at) * b.value(words, at) by {
                        assert(a.value(words, at) == n);
                    }
                }
                Some(p)
            } else {
                None
            }
        },
        _ => None,
    }
}

/// What a line needs to give this number: its type has room for it.
spec fn may_tell(w: WalkContext, ranges: KnownRanges, x: ElementPlace, p: IndexForm) -> bool {
    &&& w.ok() && knows(ranges, w.b.named@) && ranges.digits@ == w.digits
    &&& w.sees(x) && w.sees_one(p)
    &&& ordered(w.t) && 0 <= x.v < w.t.values@.len() && is_roomy(
        p,
        ranges,
        w.t.values@[x.v].element,
    )
}

/// **The element of a line on whole numbers is `p`**, by the numbers of its operands at the same
/// place: `two` of them if the line has two.
proof fn lemma_line_tells(
    w: WalkContext,
    ranges: KnownRanges,
    x: ElementPlace,
    p: IndexForm,
    two: Option<(IndexForm, IndexForm)>,
)
    requires
        may_tell(w, ranges, x, p),
        match w.t.values@[x.v].line {
            Line::Constant(n) => n matches Number::Whole { minus, size } && forall|
                words: WordValues,
                at: Seq<int>,
            | #[trigger]
                p.value(words, at) == if minus {
                    -(size as int)
                } else {
                    size as int
                },
            Line::Iota { dim } => dim < x.place.len() && place_alike(p, x.place[dim as int]),
            Line::ChipIndex => place_alike(p, x.chip),
            Line::Convert(y) => tells(w, ElementPlace { v: y as int, ..x }, p),
            Line::BitcastConvert(y) => tells(w, ElementPlace { v: y as int, ..x }, p) && is_32(
                w.t.values@[y as int].element,
            ) && is_32(w.t.values@[x.v].element) && is_roomy(p, ranges, Element::U32) && is_roomy(
                p,
                ranges,
                Element::I32,
            ),
            Line::Binary(op, y, z) => (op is Add || op is Subtract || op is Multiply) && two is Some
                && tells(w, ElementPlace { v: y as int, ..x }, (two->0).0) && tells(
                w,
                ElementPlace { v: z as int, ..x },
                (two->0).1,
            ) && forall|words: WordValues, at: Seq<int>| #[trigger]
                p.value(words, at) == of_two(
                    op,
                    (two->0).0.value(words, at),
                    (two->0).1.value(words, at),
                ),
            _ => false,
        },
    ensures
        tells(w, x, p),
{
    reveal(IndexForm::value);
    reveal(place_alike);
    reveal(values);
    lemma_asked_runs(w);
    reveal(is_roomy);
    reveal(fits);
    reveal(crate::number::is_of_type);
    let (t, v, e) = (w.t, x.v, w.t.values@[x.v].element);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies w.has(s, x, at)
        == ElementValue::Int(p.value(w.words(s), at)) by {
        let words = w.words(s);
        let (c, i, n) = (x.chip.value(words, at), values(x.place, words, at), p.value(words, at));
        lemma_spot(x, t, s, words, at);
        lemma_within(t, w.b, ranges, s, at);
        assert(within(ranges, words, at));
        lemma_whole(e, n);
        lemma_whole_to_whole(n, e);
        assert forall|works: bool, enters: Seq<ElementValue>| #[trigger]
            run_gives(s, v, i, e, works, ElementValue::Int(n), enters) == ElementValue::Int(n) by {
            lemma_run_gives(s, v, i, e, works, ElementValue::Int(n), enters);
        }
        match t.values@[v].line {
            Line::Constant(m) => {
                lemma_constant(t, s, v, m, c, i);
                if let Number::Whole { minus, size } = m {
                    lemma_constant_whole(minus, size, e);
                }
            },
            Line::Iota { dim } => {
                lemma_iota(t, s, v, dim, c, i);
                assert(i[dim as int] == x.place[dim as int].value(words, at));
            },
            Line::ChipIndex => {
                lemma_chip_index(t, s, v, c, i);
            },
            Line::Convert(y) => {
                lemma_spot(ElementPlace { v: y as int, ..x }, t, s, words, at);
                assert(w.has(s, ElementPlace { v: y as int, ..x }, at) == ElementValue::Int(n));
                lemma_convert(t, s, v, y, c, i);
            },
            Line::BitcastConvert(y) => {
                lemma_spot(ElementPlace { v: y as int, ..x }, t, s, words, at);
                assert(w.has(s, ElementPlace { v: y as int, ..x }, at) == ElementValue::Int(n));
                lemma_bits(t, s, v, y, c, i);
                lemma_ranges(n);
                lemma_bits_32(s.meaning, n, t.values@[y as int].element, e);
            },
            Line::Binary(op, y, z) => {
                let (a, b) = two->0;
                let (q, r) = (a.value(words, at), b.value(words, at));
                lemma_spot(ElementPlace { v: y as int, ..x }, t, s, words, at);
                assert(w.has(s, ElementPlace { v: y as int, ..x }, at) == ElementValue::Int(q));
                lemma_spot(ElementPlace { v: z as int, ..x }, t, s, words, at);
                assert(w.has(s, ElementPlace { v: z as int, ..x }, at) == ElementValue::Int(r));
                lemma_binary(t, s, v, op, y, z, c, i);
                lemma_wholes_two(e, q, r);
            },
            _ => {},
        }
    }
}

/// The numbers of two values at one place.
fn two_words(
    (t, ends): (&ProgramText, &WalkEnds),
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    Ghost(v): Ghost<int>,
    (y, z): (usize, usize),
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<(IndexForm, IndexForm), DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && y < v && z < v && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(n) ==> {
            let w = asked(*t, *final(table), old(ranges).digits@);
            tells(w, spot(y as int, *chip, place@), n.0) && tells(
                w,
                spot(z as int, *chip, place@),
                n.1,
            )
        },
    decreases v, 1int,
{
    let ghost (t0, r0) = (*table, *ranges);
    proof {
        lemma_walk_names();
    }
    let a = word_once(t, ends, table, ranges, y, (chip, place), seen)?;
    let ghost t1 = *table;
    proof {
        lemma_in_order(t0, t1);
    }
    let b = word_once(t, ends, table, ranges, z, (chip, place), seen);
    proof {
        lemma_grown(t0, t1, *table);
        let (w, u) = (asked(*t, t1, r0.digits@), asked(*t, *table, r0.digits@));
        lemma_asked_table(w);
        lemma_tells_then(w, u, spot(y as int, *chip, place@), a);
    }
    Ok((a, b?))
}

/// The number that a line on whole numbers gives, as a form. `Ok(None)` if it is another line.
fn worked_word(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<Option<IndexForm>, DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
        asked(*t, *old(table), old(ranges).digits@).sees(spot(v as int, *chip, place@)),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(Some(p)) ==> tells(
            asked(*t, *final(table), old(ranges).digits@),
            spot(v as int, *chip, place@),
            p,
        ),
    decreases v, 2int,
{
    reveal(place_alike);
    let ghost (t0, r0, x0) = (*table, *ranges, spot(v as int, *chip, place@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_before(*t, v as int);
    }
    let own = &t.values[v];
    if room(own.element).is_none() {
        return Ok(None);
    }
    let (p, Ghost(two)): (IndexForm, Ghost<Option<(IndexForm, IndexForm)>>) = match &own.line {
        Line::Constant(Number::Whole { minus, size }) => {
            if *size > i64::MAX as u64 {
                return Ok(None);
            }
            let n = if *minus {
                -(*size as i64)
            } else {
                *size as i64
            };
            (constant(n), Ghost(None))
        },
        Line::Iota { dim } => {
            if *dim >= place.len() as u64 {
                return Ok(None);
            }
            (copied(&place[*dim as usize]), Ghost(None))
        },
        Line::ChipIndex => (copied(chip), Ghost(None)),
        Line::Convert(y) => {
            let p = word_once(t, ends, table, ranges, *y, (chip, place), seen)?;
            (p, Ghost(None))
        },
        Line::BitcastConvert(y) => {
            let from = t.values[*y].element;
            if !is_of_32(from) || !is_of_32(own.element) {
                return Ok(None);
            }
            let p = word_once(t, ends, table, ranges, *y, (chip, place), seen)?;
            if !has_room(&p, ranges, Element::I32) || !has_room(&p, ranges, Element::U32) {
                return Err(DigitNeed::Refused);
            }
            (p, Ghost(None))
        },
        Line::Binary(op, y, z) => {
            if !matches!(op, BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply) {
                return Ok(None);
            }
            let (a, b) = two_words(
                (t, ends),
                table,
                ranges,
                Ghost(v as int),
                (*y, *z),
                (chip, place),
                seen,
            )?;
            let Some(p) = both_as(*op, &a, &b) else {
                return Err(DigitNeed::Refused);
            };
            (p, Ghost(Some((a, b))))
        },
        _ => {
            return Ok(None);
        },
    };
    proof {
        let (w, u) = (asked(*t, t0, r0.digits@), asked(*t, *table, r0.digits@));
        lemma_asked_table(w);
        lemma_asked_table(u);
        lemma_then_sees(w, u);
    }
    if !is_seen(&p, table) || !has_room(&p, ranges, own.element) {
        return Err(DigitNeed::Refused);
    }
    proof {
        lemma_line_tells(asked(*t, *table, r0.digits@), *ranges, x0, p, two);
    }
    Ok(Some(p))
}

/// Whether it is one.
fn is_of_32(e: Element) -> (r: bool)
    ensures
        r == is_32(e),
{
    matches!(e, Element::I32 | Element::U32)
}

/// The element of a move is the number that its operand's element is.
proof fn lemma_told_back(
    w: WalkContext,
    ranges: KnownRanges,
    x: ElementPlace,
    y: ElementPlace,
    p: IndexForm,
)
    requires
        w.ok() && knows(ranges, w.b.named@) && ranges.digits@ == w.digits && w.sees(x),
        is_back(w.t, ranges, x, y) && tells(w, y, p),
    ensures
        tells(w, x, p),
{
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] w.runs(s, at) implies w.has(s, x, at)
        == ElementValue::Int(p.value(w.words(s), at)) by {
        lemma_back(w, ranges, x, y, s, at);
    }
}

/// **The number at this place of value `v`, as a form.** `seen` has those that are known already.
fn word_once(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<IndexForm, DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(p) ==> tells(
            asked(*t, *final(table), old(ranges).digits@),
            spot(v as int, *chip, place@),
            p,
        ),
    decreases v, 5int,
{
    let ghost (t0, r0) = (*table, *ranges);
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_asked_table(asked(*t, t0, r0.digits@));
    }
    if place.len() != t.values[v].shape.len() || !is_seen(chip, table) || !are_seen(place, table) {
        return Err(DigitNeed::Refused);
    }
    if let Some(p) = told(Ghost((*t, t0)), seen, &ranges.digits, v, (chip, place)) {
        return Ok(p);
    }
    let p = word_new(t, ends, table, ranges, v, (chip, place), seen)?;
    note_told(Ghost((*t, *table)), seen, &ranges.digits, v, (chip, place), &p);
    Ok(p)
}

/// The same of a number that is not known yet.
fn word_new(
    t: &ProgramText,
    ends: &WalkEnds,
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    v: usize,
    (chip, place): (&IndexForm, &[IndexForm]),
    seen: &mut Seen,
) -> (r: Result<IndexForm, DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && v < t.values@.len(),
        place@.len() == t.values@[v as int].shape@.len(),
        asked(*t, *old(table), old(ranges).digits@).sees(spot(v as int, *chip, place@)),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(p) ==> tells(
            asked(*t, *final(table), old(ranges).digits@),
            spot(v as int, *chip, place@),
            p,
        ),
    decreases v, 4int,
{
    let ghost (t0, r0, x0) = (*table, *ranges, spot(v as int, *chip, place@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_asked_table(asked(*t, t0, r0.digits@));
    }
    let own = &t.values[v];
    assert(asked(*t, t0, r0.digits@).sees(x0));
    let ends_here = ends.stops[v] || matches!(own.line, Line::Argument(_));
    if !ends_here {
        if let Some(b) = step_back(t, v, chip, place, ranges)? {
            let p = word_once(t, ends, table, ranges, b.x, (&b.chip, &b.place), seen)?;
            proof {
                let (w, u) = (asked(*t, t0, r0.digits@), asked(*t, *table, r0.digits@));
                lemma_asked_table(w);
                lemma_asked_table(u);
                lemma_then_sees(w, u);
                lemma_knows_grown(r0, t0, *table);
                assert(w.sees(x0) && u.sees(x0));
                lemma_told_back(u, r0, x0, spot(b.x as int, b.chip, b.place@), p);
            }
            return Ok(p);
        }
        if let Some(p) = worked_word(t, ends, table, ranges, v, (chip, place), seen)? {
            return Ok(p);
        }
    }
    let ghost t1 = *table;
    proof {
        lemma_in_order(t0, t1);
    }
    let n = write_once(t, ends, table, ranges, v, (chip, place), seen);
    let ghost t2 = *table;
    proof {
        lemma_grown(t0, t1, t2);
        lemma_in_order(t0, t2);
    }
    let n = n?;
    let range = if ends_here {
        known_at(ends, v, place, ranges)
    } else {
        None
    };
    let p = named_at(Ghost(*t), table, ranges, n, range, Ghost(x0));
    proof {
        lemma_grown(t0, t2, *table);
        lemma_seen_on(*t, t2, *table, *seen);
    }
    Ok(p)
}

// ---------------------------------------------------------------- The place that a take reads
/// `p` is number `a` of the place that stands at `x` of a list, and is in `0 .. rows`.
spec fn names(w: WalkContext, x: ElementPlace, a: int, p: IndexForm, rows: u64) -> bool {
    &&& exists|index: Seq<IndexForm>| #[trigger]
        tells(w, ElementPlace { place: index, ..x }, p) && is_entry(index, x.place, a)
    &&& forall|s: RunInputs, at: Seq<int>| #[trigger]
        w.runs(s, at) ==> 0 <= p.value(w.words(s), at) < rows
}

/// The index in the list: `at`, and then the number `a`.
spec fn is_entry(index: Seq<IndexForm>, at: Seq<IndexForm>, a: int) -> bool {
    &&& index.len() == at.len() + 1 && places_alike(index.drop_last(), at)
    &&& forall|words: WordValues, d: Seq<int>| #[trigger] index.last().value(words, d) == a
}

/// It is so in a table that has grown too.
proof fn lemma_names_then(
    w: WalkContext,
    u: WalkContext,
    x: ElementPlace,
    a: int,
    p: IndexForm,
    rows: u64,
)
    requires
        w.then(u) && names(w, x, a, p, rows),
    ensures
        names(u, x, a, p, rows),
{
    let index = choose|index: Seq<IndexForm>| #[trigger]
        tells(w, ElementPlace { place: index, ..x }, p) && is_entry(index, x.place, a);
    lemma_tells_then(w, u, ElementPlace { place: index, ..x }, p);
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] u.runs(s, at) implies 0 <= p.value(
        u.words(s),
        at,
    ) < rows by {
        lemma_then(w, u, s, at);
    }
}

/// A place with the number `a` behind it is the place of number `a` of its list.
proof fn lemma_is_entry(at: Seq<IndexForm>, copy: Seq<IndexForm>, last: IndexForm, a: int)
    requires
        places_alike(copy, at),
        forall|words: WordValues, d: Seq<int>| #[trigger] last.value(words, d) == a,
    ensures
        is_entry(copy.push(last), at, a),
{
    reveal(places_alike);
    assert(copy.push(last).drop_last() =~= copy);
}

/// One number more of the list is named, and those before it stay so.
proof fn lemma_one_more_named(
    (t, digits): (ProgramText, Seq<u64>),
    (was, now): (EntryTable, EntryTable),
    ranges: KnownRanges,
    x: ElementPlace,
    (index, p): (Seq<IndexForm>, IndexForm),
    (out, rows): (Seq<IndexForm>, Seq<u64>),
)
    requires
        in_order(was.entries@, was.named@) && grown(was, now),
        knows(ranges, now.named@) && ranges.digits@ == digits,
        out.len() < rows.len() && are_named(asked(t, was, digits), x, out, rows),
        is_entry(index, x.place, out.len() as int),
        tells(asked(t, now, digits), ElementPlace { place: index, ..x }, p),
        forall|words: WordValues, d: Seq<int>| #[trigger]
            within(ranges, words, d) ==> 0 <= p.value(words, d) < rows[out.len() as int],
    ensures
        are_named(asked(t, now, digits), x, out.push(p), rows),
{
    reveal(asked);
    let (w, u, a) = (asked(t, was, digits), asked(t, now, digits), out.len() as int);
    lemma_asked_table(w);
    lemma_asked_runs(u);
    lemma_in_order(was, now);
    assert forall|s: RunInputs, d: Seq<int>| #[trigger] u.runs(s, d) implies 0 <= p.value(
        u.words(s),
        d,
    ) < rows[a] by {
        lemma_within(t, now, ranges, s, d);
        assert(within(ranges, u.words(s), d));
    }
    assert(names(u, x, a, p, rows[a]));
    assert forall|b: int| 0 <= b < a implies names(u, x, b, #[trigger] out.push(p)[b], rows[b]) by {
        assert(names(w, x, b, out[b], rows[b]));
        lemma_names_then(w, u, x, b, out[b], rows[b]);
    }
}

/// The first `k` numbers of a place that stands in value `list` at `at`, each inside its range.
fn words_out(
    (t, ends): (&ProgramText, &WalkEnds),
    table: &mut EntryTable,
    ranges: &mut KnownRanges,
    Ghost(v): Ghost<int>,
    (list, k): (usize, usize),
    (chip, at, rows): (&IndexForm, &[IndexForm], &[u64]),
    seen: &mut Seen,
) -> (r: Result<Vec<IndexForm>, DigitNeed>)
    requires
        all_seen(*t, *old(table), *old(seen)),
        ready(*t, *ends, *old(table), *old(ranges)) && list < v < t.values@.len(),
        k <= rows@.len(),
    ensures
        went(*old(table), *old(ranges), *final(table), *final(ranges)),
        r is Ok ==> all_seen(*t, *final(table), *final(seen)),
        r matches Ok(ps) ==> ps@.len() == k && are_named(
            asked(*t, *final(table), old(ranges).digits@),
            spot(list as int, *chip, at@),
            ps@,
            rows@,
        ),
    decreases v, 0int,
{
    let ghost (t0, r0, x0) = (*table, *ranges, spot(list as int, *chip, at@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
    }
    let mut out: Vec<IndexForm> = Vec::new();
    let mut a = 0usize;
    while a < k
        invariant
            a <= k <= rows@.len() && out@.len() == a && list < v < t.values@.len(),
            ready(*t, *ends, *table, *ranges) && went(t0, r0, *table, *ranges),
            all_seen(*t, *table, *seen),
            t0 == *old(table) && r0 == *old(ranges) && in_order(t0.entries@, t0.named@),
            x0 == spot(list as int, *chip, at@),
            are_named(asked(*t, *table, r0.digits@), x0, out@, rows@),
        decreases k - a,
    {
        proof {
            lemma_walk_names();
        }
        if a as u64 > i64::MAX as u64 {
            return Err(DigitNeed::Refused);
        }
        let ghost (t1, r1, first) = (*table, *ranges, out@);
        let (mut index, last) = (copied_all(at), constant(a as i64));
        proof {
            lemma_is_entry(at@, index@, last, a as int);
        }
        index.push(last);
        let p = word_once(t, ends, table, ranges, list, (chip, &index), seen);
        proof {
            lemma_went(*t, *ends, (t1, r1), (*table, *ranges));
            lemma_grown(t0, t1, *table);
        }
        let p = p?;
        if !is_inside(&p, rows[a], ranges) {
            return Err(DigitNeed::Refused);
        }
        proof {
            let to = (index@, p);
            let of = (*t, r0.digits@);
            lemma_one_more_named(of, (t1, *table), *ranges, x0, to, (first, rows@));
        }
        out.push(p);
        a += 1;
    }
    Ok(out)
}

/// These forms are the first numbers of the place that stands at `x` of a list.
spec fn are_named(w: WalkContext, x: ElementPlace, ps: Seq<IndexForm>, rows: Seq<u64>) -> bool {
    forall|a: int| 0 <= a < ps.len() ==> names(w, x, a, #[trigger] ps[a], rows[a])
}

/// Number `a` of the list in one run, where `place` begins with the list's place.
proof fn lemma_named_number(
    w: WalkContext,
    x: ElementPlace,
    place: Seq<IndexForm>,
    a: int,
    p: IndexForm,
    rows: u64,
    s: RunInputs,
    d: Seq<int>,
)
    requires
        names(w, x, a, p, rows) && w.runs(s, d),
        x.place.len() <= place.len() && places_alike(x.place, place.take(x.place.len() as int)),
    ensures
        0 <= p.value(w.words(s), d) < rows,
        value(
            w.t.values@,
            w.t.kernels@,
            s,
            x.v,
            x.chip.value(w.words(s), d),
            values(place, w.words(s), d).take(x.place.len() as int).push(a),
        ) == ElementValue::Int(p.value(w.words(s), d)),
{
    reveal(IndexForm::value);
    reveal(place_alike);
    reveal(places_alike);
    reveal(values);
    let index = choose|index: Seq<IndexForm>| #[trigger]
        tells(w, ElementPlace { place: index, ..x }, p) && is_entry(index, x.place, a);
    let (words, r) = (w.words(s), x.place.len() as int);
    lemma_asked_runs(w);
    lemma_spot(ElementPlace { place: index, ..x }, w.t, s, words, d);
    assert(w.has(s, ElementPlace { place: index, ..x }, d) == ElementValue::Int(p.value(words, d)));
    assert(values(index, words, d) =~= values(place, words, d).take(r).push(a)) by {
        assert forall|b: int| 0 <= b <= r implies #[trigger] values(index, words, d)[b] == values(
            place,
            words,
            d,
        ).take(r).push(a)[b] by {
            if b < r {
                assert(place_alike(index.drop_last()[b], x.place[b]));
                assert(place_alike(x.place[b], place.take(r)[b]));
            } else {
                assert(index.last().value(words, d) == a);
            }
        }
    }
}

/// **The element of a take is the operand's element at the place that the numbers name.** `l` is
/// where the list is read, and `y` is the operand's element: at those numbers, and then at the rest
/// of the place.
proof fn lemma_taken(
    w: WalkContext,
    n: int,
    x: ElementPlace,
    l: ElementPlace,
    y: ElementPlace,
    ps: Seq<IndexForm>,
)
    requires
        ordered(w.t) && 0 <= x.v < w.t.values@.len() && w.sees(x),
        w.t.values@[x.v].line matches Line::TakeRows { x: from, at } && from == y.v && at == l.v,
        y.v < x.v && l.v < x.v && w.t.values@[y.v].element == w.t.values@[x.v].element,
        y.chip == x.chip && l.chip == x.chip,
        w.stands_for(n, y),
        w.t.values@[l.v].shape@.len() == l.place.len() + 1 && l.place.len() <= x.place.len(),
        w.t.values@[l.v].shape@.last() == ps.len(),
        places_alike(l.place, x.place.take(l.place.len() as int)),
        is_joined(y.place, ps, x.place, l.place.len() as int),
        are_named(w, l, ps, w.t.values@[y.v].shape@),
    ensures
        w.stands_for(n, x),
{
    reveal(IndexForm::value);
    reveal(place_alike);
    reveal(values);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    let t = w.t;
    let (r, k, shape) = (l.place.len() as int, ps.len() as int, t.values@[y.v].shape@);
    assert forall|s: RunInputs, d: Seq<int>| #[trigger] w.runs(s, d) implies w.parts(s)(n, d)
        == w.has(s, x, d) by {
        lemma_stands_for(w, n, y, s, d);
        lemma_spot(x, w.t, s, w.words(s), d);
        lemma_spot(y, w.t, s, w.words(s), d);
        let words = w.words(s);
        let (c, i) = (x.chip.value(words, d), values(x.place, w.words(s), d));
        let m = Seq::new(ps.len(), |a: int| ps[a].value(words, d));
        assert forall|a: int| 0 <= a < k implies #[trigger] value(
            t.values@,
            t.kernels@,
            s,
            l.v,
            c,
            i.take(r).push(a),
        ) == ElementValue::Int(m[a]) by {
            lemma_named_number(w, l, x.place, a, ps[a], shape[a], s, d);
        }
        assert forall|a: int| 0 <= a < m.len() implies #[trigger] m[a] == clamped(
            m[a],
            shape[a] as int,
        ) by {
            lemma_named_number(w, l, x.place, a, ps[a], shape[a], s, d);
            reveal(clamped);
        }
        assert(t.values@[l.v].shape@.len() - 1 == r);
        lemma_take_rows(t, s, x.v, y.v as usize, l.v as usize, (m, m), c, i);
        assert(values(y.place, w.words(s), d) =~= m + i.skip(r)) by {
            assert forall|a: int| 0 <= a < y.place.len() implies #[trigger] values(
                y.place,
                w.words(s),
                d,
            )[a] == (m + i.skip(r))[a] by {
                if a < k {
                    assert(place_alike(y.place[a], ps[a]));
                } else {
                    assert(place_alike(y.place[a], x.place[a - k + r]));
                    assert(i.skip(r)[a - k] == i[a - k + r]);
                }
            }
        }
    }
    lemma_stands_for_by(w, n, x);
}

/// The numbers `ps`, and then `place` from number `r` on.
spec fn is_joined(then: Seq<IndexForm>, ps: Seq<IndexForm>, place: Seq<IndexForm>, r: int) -> bool {
    &&& then.len() == ps.len() + place.len() - r
    &&& forall|a: int| 0 <= a < ps.len() ==> place_alike(#[trigger] then[a], ps[a])
    &&& forall|a: int|
        ps.len() <= a < then.len() ==> place_alike(#[trigger] then[a], place[a - ps.len() + r])
}

/// The first `r` numbers of a place.
fn first_of(place: &[IndexForm], r: usize) -> (at: Vec<IndexForm>)
    requires
        r <= place@.len(),
    ensures
        at@.len() == r && places_alike(at@, place@.take(r as int)),
{
    reveal(places_alike);
    let mut at: Vec<IndexForm> = Vec::new();
    while at.len() < r
        invariant
            at.len() <= r <= place.len(),
            forall|d: int| 0 <= d < at.len() ==> place_alike(#[trigger] at@[d], place@[d]),
        decreases r - at.len(),
    {
        reveal(place_alike);
        at.push(copied(&place[at.len()]));
    }
    at
}

/// The numbers `ps`, and then those of `place` from number `r` on.
fn joined_places(ps: &[IndexForm], place: &[IndexForm], r: usize) -> (then: Vec<IndexForm>)
    requires
        r <= place@.len(),
    ensures
        is_joined(then@, ps@, place@, r as int),
{
    reveal(places_alike);
    let mut then = copied_all(ps);
    let mut d = r;
    while d < place.len()
        invariant
            r <= d <= place.len() && then.len() == ps.len() + d - r,
            forall|a: int| 0 <= a < ps.len() ==> place_alike(#[trigger] then@[a], ps@[a]),
            forall|a: int|
                ps.len() <= a < then.len() ==> place_alike(
                    #[trigger] then@[a],
                    place@[a - ps.len() + r],
                ),
        decreases place.len() - d,
    {
        reveal(place_alike);
        then.push(copied(&place[d]));
        d += 1;
    }
    then
}

/// The entry for the operand's element is one for the element of the take, once the table has grown
/// to `now`: `mid` is the table with the words.
proof fn lemma_take_stands(
    (t, digits): (ProgramText, Seq<u64>),
    (was, mid, now): (EntryTable, EntryTable, EntryTable),
    n: int,
    (x, l, y): (ElementPlace, ElementPlace, ElementPlace),
    ps: Seq<IndexForm>,
)
    requires
        ordered(t) && in_order(was.entries@, was.named@) && grown(was, mid) && grown(mid, now),
        asked(t, was, digits).sees(x) && 0 <= x.v < t.values@.len(),
        t.values@[x.v].line matches Line::TakeRows { x: from, at } && from == y.v && at == l.v,
        y.v < x.v && l.v < x.v && t.values@[y.v].element == t.values@[x.v].element,
        y.chip == x.chip && l.chip == x.chip && asked(t, now, digits).stands_for(n, y),
        t.values@[l.v].shape@.len() == l.place.len() + 1 && l.place.len() <= x.place.len(),
        t.values@[l.v].shape@.last() == ps.len() && ps.len() <= t.values@[y.v].shape@.len(),
        places_alike(l.place, x.place.take(l.place.len() as int)),
        is_joined(y.place, ps, x.place, l.place.len() as int),
        are_named(asked(t, mid, digits), l, ps, t.values@[y.v].shape@),
    ensures
        asked(t, now, digits).stands_for(n, x),
{
    reveal(asked);
    let (w, m, u) = (asked(t, was, digits), asked(t, mid, digits), asked(t, now, digits));
    lemma_grown(was, mid, now);
    lemma_in_order(was, mid);
    lemma_asked_table(w);
    lemma_asked_table(m);
    lemma_then_sees(w, u);
    assert(u.sees(x));
    let shape = t.values@[y.v].shape@;
    assert forall|a: int| 0 <= a < ps.len() implies names(u, l, a, #[trigger] ps[a], shape[a]) by {
        lemma_names_then(m, u, l, a, ps[a], shape[a]);
    }
    lemma_taken(u, n, x, l, y, ps);
}

/// **The step through a take of whole rows**: the numbers that it reads are written out first, as
/// words, and then the operand's element at the place that they name.
pub(crate) fn take_out(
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
    decreases v, 1int,
{
    let ghost (t0, r0, own) = (*table, *ranges, spot(v as int, *chip, place@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_before(*t, v as int);
        lemma_asked_table(asked(*t, t0, r0.digits@));
    }
    let (x, list) = match &t.values[v].line {
        Line::TakeRows { x, at } => (*x, *at),
        _ => {
            return Err(DigitNeed::Refused);
        },
    };
    let (from, shape) = (&t.values[x], &t.values[list].shape);
    if from.element != t.values[v].element || shape.is_empty() {
        return Err(DigitNeed::Refused);
    }
    if !is_seen(chip, table) || !are_seen(place, table) {
        return Err(DigitNeed::Refused);
    }
    let (r, k) = (shape.len() - 1, shape[shape.len() - 1]);
    if r > place.len() || k > from.shape.len() as u64 {
        return Err(DigitNeed::Refused);
    }
    let at = first_of(place, r);
    let of = (chip, at.as_slice(), from.shape.as_slice());
    let ps = words_out((t, ends), table, ranges, Ghost(v as int), (list, k as usize), of, seen);
    let ghost (t1, r1) = (*table, *ranges);
    let ps = ps?;
    let then = joined_places(&ps, place, r);
    proof {
        lemma_went(*t, *ends, (t0, r0), (t1, r1));
    }
    let n = write_once(t, ends, table, ranges, x, (chip, &then), seen);
    proof {
        lemma_grown(t0, t1, *table);
        if let Ok(n) = n {
            let (l, y) = (spot(list as int, *chip, at@), spot(x as int, *chip, then@));
            let tables = (t0, t1, *table);
            lemma_take_stands((*t, r0.digits@), tables, n as int, (own, l, y), ps@);
        }
    }
    n
}

/// The same for a take along the last dimension: one number for each element, at the element's own
/// place.
proof fn lemma_taken_along(
    w: WalkContext,
    n: int,
    x: ElementPlace,
    l: ElementPlace,
    y: ElementPlace,
    p: IndexForm,
)
    requires
        ordered(w.t) && 0 <= x.v < w.t.values@.len() && x.place.len() > 0,
        w.t.values@[x.v].line matches Line::TakeAlong { x: from, at } && from == y.v && at == l.v,
        y.v < x.v && w.t.values@[y.v].element == w.t.values@[x.v].element,
        y.chip == x.chip && l.chip == x.chip && l.place == x.place,
        w.stands_for(n, y) && tells(w, l, p),
        y.place.len() == x.place.len() && place_alike(y.place.last(), p),
        places_alike(y.place.drop_last(), x.place.drop_last()),
        forall|s: RunInputs, d: Seq<int>| #[trigger]
            w.runs(s, d) ==> 0 <= p.value(w.words(s), d) < w.t.values@[y.v].shape@.last(),
    ensures
        w.stands_for(n, x),
{
    reveal(IndexForm::value);
    reveal(place_alike);
    reveal(places_alike);
    reveal(values);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    let t = w.t;
    assert forall|s: RunInputs, d: Seq<int>| #[trigger] w.runs(s, d) implies w.parts(s)(n, d)
        == w.has(s, x, d) by {
        lemma_stands_for(w, n, y, s, d);
        lemma_spot(x, w.t, s, w.words(s), d);
        lemma_spot(y, w.t, s, w.words(s), d);
        let (c, i) = (x.chip.value(w.words(s), d), values(x.place, w.words(s), d));
        let m = p.value(w.words(s), d);
        lemma_spot(l, t, s, w.words(s), d);
        assert(w.has(s, l, d) == ElementValue::Int(m));
        lemma_take_along(t, s, x.v, y.v as usize, l.v as usize, m, c, i);
        reveal(clamped);
        assert(values(y.place, w.words(s), d) =~= i.drop_last().push(m)) by {
            assert forall|a: int| 0 <= a < y.place.len() implies #[trigger] values(
                y.place,
                w.words(s),
                d,
            )[a] == i.drop_last().push(m)[a] by {
                if a < y.place.len() - 1 {
                    assert(place_alike(y.place.drop_last()[a], x.place.drop_last()[a]));
                } else {
                    assert(y.place[a] == y.place.last());
                }
            }
        }
    }
    lemma_stands_for_by(w, n, x);
}

/// The same for a take along the last dimension, whose number is `p`.
proof fn lemma_along_stands(
    (t, ranges): (ProgramText, KnownRanges),
    (mid, now): (EntryTable, EntryTable),
    n: int,
    (x, l, y): (ElementPlace, ElementPlace, ElementPlace),
    p: IndexForm,
)
    requires
        ordered(t) && in_order(mid.entries@, mid.named@) && grown(mid, now),
        knows(ranges, mid.named@) && 0 <= x.v < t.values@.len() && x.place.len() > 0,
        t.values@[x.v].line matches Line::TakeAlong { x: from, at } && from == y.v && at == l.v,
        y.v < x.v && t.values@[y.v].element == t.values@[x.v].element,
        y.chip == x.chip && l.chip == x.chip && l.place == x.place,
        asked(t, now, ranges.digits@).stands_for(n, y),
        tells(asked(t, mid, ranges.digits@), l, p),
        y.place.len() == x.place.len() && place_alike(y.place.last(), p),
        places_alike(y.place.drop_last(), x.place.drop_last()),
        forall|words: WordValues, d: Seq<int>| #[trigger]
            within(ranges, words, d) ==> 0 <= p.value(words, d) < t.values@[y.v].shape@.last(),
    ensures
        asked(t, now, ranges.digits@).stands_for(n, x),
{
    reveal(asked);
    let (w, u) = (asked(t, mid, ranges.digits@), asked(t, now, ranges.digits@));
    lemma_asked_runs(w);
    lemma_asked_table(w);
    lemma_tells_then(w, u, l, p);
    assert forall|s: RunInputs, d: Seq<int>| #[trigger] u.runs(s, d) implies 0 <= p.value(
        u.words(s),
        d,
    ) < t.values@[y.v].shape@.last() by {
        lemma_then(w, u, s, d);
        lemma_within(t, mid, ranges, s, d);
        assert(within(ranges, w.words(s), d));
    }
    lemma_taken_along(u, n, x, l, y, p);
}

/// The place of an element in the operand of a take along the last dimension.
fn along(place: &[IndexForm], p: &IndexForm) -> (then: Vec<IndexForm>)
    requires
        place@.len() > 0,
    ensures
        then@.len() == place@.len() && place_alike(then@.last(), *p),
        places_alike(then@.drop_last(), place@.drop_last()),
{
    reveal(place_alike);
    let mut then = first_of(place, place.len() - 1);
    let ghost first = then@;
    then.push(copied(p));
    assert(then@.drop_last() =~= first);
    assert(place@.take(place@.len() - 1) =~= place@.drop_last());
    then
}

/// **The step through a take along the last dimension**: one number for each element, at the
/// element's own place.
pub(crate) fn along_out(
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
    decreases v, 1int,
{
    let ghost (t0, r0, own) = (*table, *ranges, spot(v as int, *chip, place@));
    proof {
        lemma_walk_names();
        lemma_grown_self(t0);
        lemma_before(*t, v as int);
    }
    let (x, list) = match &t.values[v].line {
        Line::TakeAlong { x, at } => (*x, *at),
        _ => {
            return Err(DigitNeed::Refused);
        },
    };
    let from = &t.values[x];
    if from.element != t.values[v].element || place.is_empty() || from.shape.is_empty() {
        return Err(DigitNeed::Refused);
    }
    let rows = from.shape[from.shape.len() - 1];
    let p = word_once(t, ends, table, ranges, list, (chip, place), seen)?;
    let ghost (t1, r1) = (*table, *ranges);
    if !is_inside(&p, rows, ranges) {
        return Err(DigitNeed::Refused);
    }
    let then = along(place, &p);
    proof {
        lemma_went(*t, *ends, (t0, r0), (t1, r1));
    }
    let n = write_once(t, ends, table, ranges, x, (chip, &then), seen);
    proof {
        lemma_grown(t0, t1, *table);
        if let Ok(n) = n {
            let (l, y) = (spot(list as int, *chip, place@), spot(x as int, *chip, then@));
            lemma_along_stands((*t, r1), (t1, *table), n as int, (own, l, y), p);
        }
    }
    n
}

} // verus!
