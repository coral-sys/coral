//! **What is known of whole numbers on a walk**: of those that a program reads ([`KnownNumbers`]),
//! and whether a form has room in a type.
#[cfg(verus_keep_ghost)]
use crate::number::{in_range, is_float, truth};
use crate::lines::Number;
#[cfg(verus_keep_ghost)]
use crate::number_laws::*;
use crate::places::{bounds, constant, divided, is_inside, same, times_plus, IndexForm, KnownRanges};
#[cfg(verus_keep_ghost)]
use crate::places::{values, within, WordValues};
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// **What is known of a value's numbers**: at some of its places, in each dimension `count` of them
/// from `from` on and each `step` behind the last, it has whole numbers from `low` to `high`, both
/// with them.
pub struct KnownNumbers {
    /// The number of the value.
    pub value: usize,
    /// The first place in each dimension.
    pub from: Vec<u64>,
    /// How far each place is from the one before.
    pub step: Vec<u64>,
    /// How many places there are.
    pub count: Vec<u64>,
    /// The least number there.
    pub low: i64,
    /// The largest number there.
    pub high: i64,
}

/// Where a walk ends, and what is known of the numbers there. The walk does not check what is
/// known: it writes the range into the table with the word, and what is proved of the table holds
/// only in runs in which each word is in its range (`words_fit`).
pub struct WalkEnds {
    /// For each value whether the walk ends at it. It always ends at an argument.
    pub stops: Vec<bool>,
    /// What is known of some values.
    pub known: Vec<KnownNumbers>,
}

/// Place `i` is one of those that the fact speaks of.
#[verifier::opaque]
pub open spec fn covers(k: KnownNumbers, i: Seq<int>) -> bool {
    &&& i.len() == k.from@.len() && i.len() == k.step@.len() && i.len() == k.count@.len()
    &&& forall|d: int|
        0 <= d < i.len() ==> is_in_row(k.from@[d], k.step@[d], k.count@[d], #[trigger] i[d])
}

/// `n` is one of the `count` numbers from `from` on, each `step` behind the last.
#[verifier::opaque]
pub open spec fn is_in_row(from: u64, step: u64, count: u64, n: int) -> bool {
    step > 0 && (n - from) % (step as int) == 0 && 0 <= (n - from) / (step as int) < count
}

/// Whether the form is always one of these numbers.
fn in_row(p: &IndexForm, from: u64, step: u64, count: u64, ranges: &KnownRanges) -> (r: bool)
    ensures
        r ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> is_in_row(from, step, count, p.value(words, at)),
{
    reveal(is_in_row);
    if from > i64::MAX as u64 {
        return false;
    }
    let Some(left) = times_plus(p, 1, &constant(-(from as i64))) else {
        return false;
    };
    match divided(&left, step, ranges) {
        Ok((many, rest)) => same(&rest, &constant(0), ranges) && is_inside(&many, count, ranges),
        Err(_) => false,
    }
}

/// Whether the place is always one of those that the fact speaks of.
fn is_covered(k: &KnownNumbers, place: &[IndexForm], ranges: &KnownRanges) -> (r: bool)
    ensures
        r ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            within(*ranges, words, at) ==> covers(*k, values(place@, words, at)),
{
    reveal(values);
    let n = place.len();
    if k.from.len() != n || k.step.len() != n || k.count.len() != n {
        return false;
    }
    let mut d = 0;
    while d < n
        invariant
            d <= n && n == place.len() && k.from.len() == n && k.step.len() == n && k.count.len()
                == n,
            forall|words: WordValues, at: Seq<int>, e: int|
                0 <= e < d && #[trigger] within(*ranges, words, at) ==> is_in_row(
                    k.from@[e],
                    k.step@[e],
                    k.count@[e],
                    #[trigger] place@[e].value(words, at),
                ),
        decreases n - d,
    {
        if !in_row(&place[d], k.from[d], k.step[d], k.count[d], ranges) {
            return false;
        }
        d += 1;
    }
    proof {
        reveal(covers);
    }
    true
}

/// The range that is known for the number at this place, if one fact speaks of it.
pub fn known_at(ends: &WalkEnds, v: usize, place: &[IndexForm], ranges: &KnownRanges) -> (r: Option<
    (i64, i64),
>)
    ensures
        r matches Some(b) ==> exists|k: int|
            0 <= k < ends.known@.len() && (#[trigger] ends.known@[k]).value == v && b == (
                ends.known@[k].low,
                ends.known@[k].high,
            ) && forall|words: WordValues, at: Seq<int>| #[trigger]
                within(*ranges, words, at) ==> covers(ends.known@[k], values(place@, words, at)),
{
    let mut k = 0;
    while k < ends.known.len()
        invariant
            k <= ends.known.len(),
        decreases ends.known.len() - k,
    {
        let one = &ends.known[k];
        if one.value == v && is_covered(one, place, ranges) {
            return Some((one.low, one.high));
        }
        k += 1;
    }
    None
}

/// The least and the largest whole number of a type.
spec fn ends_of(e: Element) -> (int, int) {
    match e {
        Element::U8 => (0, 0xFF),
        Element::U16 => (0, 0xFFFF),
        Element::I32 => (-0x8000_0000, 0x7FFF_FFFF),
        Element::U32 => (0, 0xFFFF_FFFF),
        _ => (i64::MIN as int, i64::MAX as int),
    }
}

proof fn lemma_room(e: Element, b: (i64, i64))
    requires
        e is U8 || e is U16 || e is I32 || e is U32 || e is I64,
        b.0 == ends_of(e).0 && b.1 == ends_of(e).1,
    ensures
        !is_float(e) && !(e is Bool),
        forall|n: int| b.0 <= n <= b.1 ==> #[trigger] in_range(e, n),
{
    lemma_types();
    assert forall|n: int| b.0 <= n <= b.1 implies #[trigger] in_range(e, n) by {
        lemma_ranges(n);
    }
}

/// The least and the largest whole number of a type, for the types that words are read in.
pub fn room(e: Element) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(b) ==> !is_float(e) && !(e is Bool) && forall|n: int|
            b.0 <= n <= b.1 ==> #[trigger] in_range(e, n),
{
    let b = match e {
        Element::U8 => (0, 0xff),
        Element::U16 => (0, 0xffff),
        Element::I32 => (-0x8000_0000, 0x7fff_ffff),
        Element::U32 => (0, 0xffff_ffff),
        Element::I64 => (i64::MIN, i64::MAX),
        _ => {
            return None;
        },
    };
    proof {
        lemma_room(e, b);
    }
    Some(b)
}

/// Whether the constant is a number that its type has. The named constant is none here: what it is
/// depends on the run.
pub fn is_known_constant(n: &Number, e: Element) -> (r: bool)
    ensures
        r ==> !(crate::number::constant(*n, e) is Unknown),
{
    match n {
        Number::Whole { minus, size } => {
            proof {
                lemma_constant_whole(*minus, *size, e);
                lemma_types();
            }
            if matches!(e, Element::F8E4M3Fn | Element::Bf16 | Element::F16 | Element::F32) {
                return true;
            }
            if *size > i64::MAX as u64 {
                return false;
            }
            let one = if *minus {
                -(*size as i64)
            } else {
                *size as i64
            };
            proof {
                lemma_whole(e, one as int);
            }
            match room(e) {
                Some(b) => b.0 <= one && one <= b.1,
                None => false,
            }
        },
        // A named number is one by the run's functions alone, which `constant` is not given.
        Number::TwiceRootOfTwoOverPi => false,
        _ => {
            reveal(crate::number::constant);
            reveal(truth);
            true
        },
    }
}

/// Whether the form is always a number of the type, so that a line which gives it does not wrap.
pub fn has_room(p: &IndexForm, ranges: &KnownRanges, e: Element) -> (r: bool)
    ensures
        r ==> is_roomy(*p, *ranges, e),
{
    reveal(is_roomy);
    match (bounds(p, ranges), room(e)) {
        (Some(b), Some(c)) => c.0 <= b.0 && b.1 <= c.1,
        _ => false,
    }
}

/// The form is a number of the type wherever the ranges hold.
#[verifier::opaque]
pub open spec fn is_roomy(p: IndexForm, ranges: KnownRanges, e: Element) -> bool {
    &&& !is_float(e) && !(e is Bool)
    &&& forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) ==> in_range(e, p.value(words, at))
}

} // verus!
