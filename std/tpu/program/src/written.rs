//! **Elements of a program written out, as a table of entries.**
//!
//! An entry is one operation on single elements, at places given by digits ([`IndexForm`]), and its
//! parts are earlier entries. A line of a program that only moves elements needs no entry: it
//! changes the places alone. An entry that two others use stands in the table once.
//!
//! `worth` is the value of an entry in a run. It starts from the LEAVES, which are elements that
//! the table does not work out, and uses the run's own rounding (`RunInputs`). The leaves are a
//! parameter, so they may be the program's own values (`own_leaves`) or any other numbers.
//!
//! This module has the definitions. `table` has the lemmas on them. That an entry has the value of
//! the program's line that it stands for is not stated here.
use crate::lines::*;
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::steps::{all_read, chosen, terms_read, times};
use crate::places::IndexForm;
#[cfg(verus_keep_ghost)]
use crate::places::WordValues;
#[cfg(verus_keep_ghost)]
use crate::places::{in_digits, values};
#[cfg(verus_keep_ghost)]
use crate::value::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::inside;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The data
/// What an entry makes of its parts. A part is the number of an earlier entry.
pub enum EntryOp {
    /// Nothing: the entry is a leaf, the element of a value as it is given.
    Held,
    /// This number.
    Constant(Number),
    /// A number of the place itself.
    Count(IndexForm),
    /// The number of the entry's own chip.
    Chip,
    /// The part as a number of the entry's type.
    Convert(usize),
    /// The bits of a part of this type.
    Bits(Element, usize),
    /// An operation on one part.
    Unary(UnaryOp, usize),
    /// Whether the part is a finite number.
    IsFinite(usize),
    /// An operation on two parts.
    Binary(BinaryOp, usize, usize),
    /// Whether the two parts compare like this.
    Compare(Comparison, usize, usize),
    /// The second part if the first is true, else the third.
    Select(usize, usize, usize),
    /// The sum of `x` times `y` over new digits.
    Product {
        /// The range of each new digit.
        sizes: Vec<u64>,
        /// The first factor.
        x: usize,
        /// The second factor.
        y: usize,
    },
    /// The sum, the largest or the smallest of `x` over new digits.
    Reduction {
        /// Which of the three.
        by: Reduction,
        /// The range of each new digit.
        sizes: Vec<u64>,
        /// The part.
        x: usize,
    },
    /// The sum of the part over the chips; the chip is a new digit.
    OverChips(usize),
}

/// One operation on single elements, for all places that its digits can have.
pub struct TableEntry {
    /// The number of the program's value that it is an element of. A run may round each line in its
    /// own way.
    pub value: usize,
    /// The element type of its result.
    pub element: Element,
    /// Whether it computes with floats, and so may round.
    pub works: bool,
    /// The chip that the element is on.
    pub chip: IndexForm,
    /// The index of the element in the value.
    pub place: Vec<IndexForm>,
    /// The operation and its parts.
    pub what: EntryOp,
}

/// **A word of a form**: the whole number that an entry has. It is read at the first digits alone,
/// so digits that a sum adds later do not change it.
pub struct NamedWord {
    /// The number of the entry.
    pub entry: usize,
    /// The ranges of the digits that it is read at.
    pub digits: Vec<u64>,
    /// The least and the largest number that it can be, if known.
    pub range: Option<(i64, i64)>,
}

/// The value of each leaf, by the number of the program's value, the chip and the index.
pub type LeafValues = spec_fn(int, int, Seq<int>) -> ElementValue;

/// The value of each entry, by its number and the digits.
pub type PartValues = spec_fn(int, Seq<int>) -> ElementValue;

// ---------------------------------------------------------------- One entry
/// The value of part `x` as a function of the new digits of a sum.
#[verifier::opaque]
pub open spec fn summed_at(parts: PartValues, x: int, at: Seq<int>) -> spec_fn(
    Seq<int>,
) -> ElementValue {
    |k: Seq<int>| parts(x, at + k)
}

/// The value of part `x` as a function of the chip.
#[verifier::opaque]
pub open spec fn chips_at(parts: PartValues, x: int, at: Seq<int>) -> spec_fn(int) -> ElementValue {
    |p: int| parts(x, at.push(p))
}

/// **What its operation gives**, before anything is rounded.
#[verifier::opaque]
pub open spec fn exact_of(
    s: RunInputs,
    e: TableEntry,
    parts: PartValues,
    words: WordValues,
    at: Seq<int>,
) -> ElementValue {
    let (m, to) = (s.meaning, e.element);
    match e.what {
        EntryOp::Held => ElementValue::Unknown,
        EntryOp::Constant(n) => constant(n, to),
        EntryOp::Count(p) => converted(ElementValue::Int(p.value(words, at)), to),
        EntryOp::Chip => ElementValue::Int(e.chip.value(words, at)),
        EntryOp::Convert(x) => converted(parts(x as int, at), to),
        EntryOp::Bits(from, x) => same_bits(m, parts(x as int, at), from, to),
        EntryOp::Unary(op, x) => one(m, op, to, parts(x as int, at)),
        EntryOp::IsFinite(x) => truth(parts(x as int, at) is Real),
        EntryOp::Binary(op, x, y) => two(op, to, parts(x as int, at), parts(y as int, at)),
        EntryOp::Compare(order, x, y) => compared(order, parts(x as int, at), parts(y as int, at)),
        EntryOp::Select(on, yes, no) => chosen(
            parts(on as int, at),
            parts(yes as int, at),
            parts(no as int, at),
        ),
        EntryOp::Product { sizes, x, y } => gathered_over(
            Reduction::Add,
            to,
            sizes@,
            times(to, summed_at(parts, x as int, at), summed_at(parts, y as int, at)),
        ),
        EntryOp::Reduction { by, sizes, x } => gathered_over(
            by,
            to,
            sizes@,
            summed_at(parts, x as int, at),
        ),
        EntryOp::OverChips(x) => gathered(
            Reduction::Add,
            to,
            s.chips,
            chips_at(parts, x as int, at),
        ),
    }
}

/// **The numbers that its rounding may depend on**, in the order of `value::entering`.
#[verifier::opaque]
pub open spec fn enters_of(chips: nat, e: TableEntry, parts: PartValues, at: Seq<int>) -> Seq<
    ElementValue,
> {
    match e.what {
        EntryOp::Convert(x) | EntryOp::Bits(_, x) | EntryOp::Unary(_, x) => seq![
            parts(x as int, at),
        ],
        EntryOp::Binary(_, x, y) | EntryOp::Compare(_, x, y) => seq![
            parts(x as int, at),
            parts(y as int, at),
        ],
        EntryOp::Product { sizes, x, y } => terms_read(
            sizes@,
            summed_at(parts, x as int, at),
            summed_at(parts, y as int, at),
        ),
        EntryOp::Reduction { sizes, x, .. } => all_read(sizes@, summed_at(parts, x as int, at)),
        EntryOp::OverChips(x) => Seq::new(chips, chips_at(parts, x as int, at)),
        _ => Seq::empty(),
    }
}

/// Whether the entry rounds `n`: it computes with floats, and is not a constant, a number of the
/// place or a cast whose type holds `n` exactly.
#[verifier::opaque]
pub open spec fn rounds(e: TableEntry, n: ElementValue) -> bool {
    e.works && !((e.what is Constant || e.what is Count || e.what is Convert) && holds(
        e.element,
        n,
    ))
}

/// **The value of an entry**, where its parts and words have these values. It follows
/// `value::of_line`.
#[verifier::opaque]
pub open spec fn entry_worth(
    s: RunInputs,
    e: TableEntry,
    parts: PartValues,
    words: WordValues,
    leaves: LeafValues,
    at: Seq<int>,
) -> ElementValue {
    let i = values(e.place@, words, at);
    if e.what is Held {
        leaves(e.value as int, e.chip.value(words, at), i)
    } else {
        let n = exact_of(s, e, parts, words, at);
        let enter = enters_of(s.chips, e, parts, at);
        said(
            e.element,
            n,
            rounds(e, n),
            (s.meaning.round)(e.value as int, i, enter, n),
            (s.guess)(e.value as int, i, enter),
        )
    }
}

// ---------------------------------------------------------------- The whole table
/// **The value of entry `n` where the digits are `at`.** `named` are the words of the forms.
#[verifier::opaque]
pub open spec fn worth(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    at: Seq<int>,
) -> ElementValue
    decreases n, 2int,
{
    if 0 <= n < all.len() {
        entry_worth(
            s,
            all[n],
            parts_before(all, named, s, leaves, n),
            words_before(all, named, s, leaves, n),
            leaves,
            at,
        )
    } else {
        ElementValue::Unknown
    }
}

/// The values of the entries before number `n`.
#[verifier::opaque]
pub open spec fn parts_before(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
) -> PartValues
    decreases n, 1int,
{
    |x: int, at: Seq<int>| part(all, named, s, leaves, n, x, at)
}

/// One of them; there is no known value from number `n` on.
#[verifier::opaque]
pub open spec fn part(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    x: int,
    at: Seq<int>,
) -> ElementValue
    decreases n, 0int,
{
    if 0 <= x < n {
        worth(all, named, s, leaves, x, at)
    } else {
        ElementValue::Unknown
    }
}

/// The values of the words that are made of entries before number `n`.
#[verifier::opaque]
pub open spec fn words_before(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
) -> WordValues
    decreases n, 1int,
{
    |w: int, at: Seq<int>| word_at(all, named, s, leaves, n, w, at)
}

/// One of them; 0 for a word of a later entry.
#[verifier::opaque]
pub open spec fn word_at(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    w: int,
    at: Seq<int>,
) -> int
    decreases n, 0int,
{
    if 0 <= w < named.len() && named[w].entry < n {
        whole_of(
            worth(
                all,
                named,
                s,
                leaves,
                named[w].entry as int,
                at.take(named[w].digits@.len() as int),
            ),
        )
    } else {
        0
    }
}

/// The values of all words of the table.
#[verifier::opaque]
pub open spec fn words_of(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
) -> WordValues {
    words_before(all, named, s, leaves, all.len() as int)
}

// ---------------------------------------------------------------- A run of a program
/// The program's own values as leaves.
#[verifier::opaque]
pub open spec fn own_leaves(t: ProgramText, s: RunInputs) -> LeafValues {
    |v: int, c: int, i: Seq<int>| value(t.values@, t.kernels@, s, v, c, i)
}

/// The number can be this word's: it is whole, and in the word's range.
#[verifier::opaque]
pub open spec fn is_word(w: NamedWord, n: ElementValue) -> bool {
    &&& n is Int
    &&& match w.range {
        Some(b) => b.0 <= n->Int_0 <= b.1,
        None => true,
    }
}

/// The two lists of digits agree as far as both go.
#[verifier::opaque]
pub open spec fn near(a: Seq<int>, b: Seq<int>) -> bool {
    forall|i: int| 0 <= i < a.len() && i < b.len() ==> #[trigger] a[i] == b[i]
}

/// **Each word is a whole number of its range**, at all its digits that agree with `at`. A program
/// does not promise this: it is a condition on what the run was given. Nothing is asked at other
/// digits.
#[verifier::opaque]
pub open spec fn words_fit(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    at: Seq<int>,
) -> bool {
    forall|w: int, a: Seq<int>|
        0 <= w < named.len() && in_digits(named[w].digits@, a) && near(a, at) ==> is_word(
            named[w],
            #[trigger] worth(all, named, s, leaves, named[w].entry as int, a),
        )
}

/// `s` is a run of this program with its number of chips, the digits are in their ranges, and the
/// words fit.
#[verifier::opaque]
pub open spec fn in_run(
    t: ProgramText,
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    digits: Seq<u64>,
    s: RunInputs,
    at: Seq<int>,
) -> bool {
    s.chips == t.chips && in_digits(digits, at) && words_fit(all, named, s, own_leaves(t, s), at)
}

} // verus!
