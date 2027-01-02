//! **An entry stands in the table once**: [`kept`] finds an equal one, or writes the new one
//! behind.
//!
//! Two entries are equal if each of their fields is, and lists are equal if their elements are.
//! Then they have the same value in every run (`lemma_alike`).
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::places::values;
use crate::places::IndexForm;
#[cfg(verus_keep_ghost)]
use crate::places::WordValues;
#[cfg(verus_keep_ghost)]
use crate::value::*;
use crate::written::*;
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Equal by their fields
/// The same form, field by field.
#[verifier::opaque]
pub open spec fn place_alike(p: IndexForm, q: IndexForm) -> bool {
    p.constant == q.constant && p.steps@ == q.steps@ && p.words@ == q.words@
}

/// The same forms in the same order.
#[verifier::opaque]
pub open spec fn places_alike(p: Seq<IndexForm>, q: Seq<IndexForm>) -> bool {
    p.len() == q.len() && forall|d: int| 0 <= d < p.len() ==> place_alike(#[trigger] p[d], q[d])
}

/// The same operation on the same parts.
#[verifier::opaque]
pub open spec fn what_alike(a: EntryOp, b: EntryOp) -> bool {
    match (a, b) {
        (EntryOp::Held, EntryOp::Held) => true,
        (EntryOp::Constant(n), EntryOp::Constant(m)) => n == m,
        (EntryOp::Count(p), EntryOp::Count(q)) => place_alike(p, q),
        (EntryOp::Chip, EntryOp::Chip) => true,
        (EntryOp::Convert(x), EntryOp::Convert(y)) => x == y,
        (EntryOp::Bits(e, x), EntryOp::Bits(f, y)) => e == f && x == y,
        (EntryOp::Unary(o, x), EntryOp::Unary(p, y)) => o == p && x == y,
        (EntryOp::IsFinite(x), EntryOp::IsFinite(y)) => x == y,
        (EntryOp::Binary(o, x, v), EntryOp::Binary(p, y, w)) => o == p && x == y && v == w,
        (EntryOp::Compare(o, x, v), EntryOp::Compare(p, y, w)) => o == p && x == y && v == w,
        (EntryOp::Select(u, x, v), EntryOp::Select(t, y, w)) => u == t && x == y && v == w,
        (EntryOp::Product { sizes: s, x, y: v }, EntryOp::Product { sizes: t, x: y, y: w }) => s@
            == t@ && x == y && v == w,
        (
            EntryOp::Reduction { by, sizes: s, x },
            EntryOp::Reduction { by: on, sizes: t, x: y },
        ) => by == on && s@ == t@ && x == y,
        (EntryOp::OverChips(x), EntryOp::OverChips(y)) => x == y,
        _ => false,
    }
}

/// **The same entry**, field by field.
#[verifier::opaque]
pub open spec fn entry_alike(a: TableEntry, b: TableEntry) -> bool {
    &&& a.value == b.value && a.element == b.element && a.works == b.works
    &&& place_alike(a.chip, b.chip) && places_alike(a.place@, b.place@) && what_alike(
        a.what,
        b.what,
    )
}

/// Equal forms are equal numbers.
pub proof fn lemma_places_alike(
    p: Seq<IndexForm>,
    q: Seq<IndexForm>,
    words: WordValues,
    at: Seq<int>,
)
    requires
        places_alike(p, q),
    ensures
        values(p, words, at) == values(q, words, at),
{
    reveal(IndexForm::value);
    reveal(place_alike);
    reveal(places_alike);
    reveal(values);
    let (x, y) = (values(p, words, at), values(q, words, at));
    assert forall|d: int| 0 <= d < x.len() implies #[trigger] x[d] == y[d] by {
        assert(place_alike(p[d], q[d]));
    }
    assert(x =~= y);
}

proof fn lemma_exact_alike(
    a: TableEntry,
    b: TableEntry,
    s: RunInputs,
    parts: PartValues,
    words: WordValues,
    at: Seq<int>,
)
    requires
        what_alike(a.what, b.what) && a.element == b.element && place_alike(a.chip, b.chip),
    ensures
        exact_of(s, a, parts, words, at) == exact_of(s, b, parts, words, at),
{
    reveal(IndexForm::value);
    reveal(exact_of);
    reveal(place_alike);
    reveal(what_alike);
}

proof fn lemma_enters_alike(
    a: TableEntry,
    b: TableEntry,
    chips: nat,
    parts: PartValues,
    at: Seq<int>,
)
    requires
        what_alike(a.what, b.what),
    ensures
        enters_of(chips, a, parts, at) == enters_of(chips, b, parts, at),
{
    reveal(enters_of);
    reveal(what_alike);
    assert(enters_of(chips, a, parts, at) =~= enters_of(chips, b, parts, at));
}

/// **Equal entries have equal values**, whatever values their parts have, in any run.
pub proof fn lemma_alike(
    a: TableEntry,
    b: TableEntry,
    s: RunInputs,
    parts: PartValues,
    words: WordValues,
    leaves: LeafValues,
    at: Seq<int>,
)
    requires
        entry_alike(a, b),
    ensures
        entry_worth(s, a, parts, words, leaves, at) == entry_worth(s, b, parts, words, leaves, at),
{
    reveal(IndexForm::value);
    reveal(entry_alike);
    reveal(entry_worth);
    reveal(place_alike);
    reveal(what_alike);
    reveal(rounds);
    lemma_places_alike(a.place@, b.place@, words, at);
    lemma_exact_alike(a, b, s, parts, words, at);
    lemma_enters_alike(a, b, s.chips, parts, at);
    assert(a.chip.value(words, at) == b.chip.value(words, at));
}

// ---------------------------------------------------------------- Running code
fn same_element(a: Element, b: Element) -> (r: bool)
    ensures
        r == (a == b),
{
    match a {
        Element::Bool => matches!(b, Element::Bool),
        Element::I8 => matches!(b, Element::I8),
        Element::I32 => matches!(b, Element::I32),
        Element::I64 => matches!(b, Element::I64),
        Element::U8 => matches!(b, Element::U8),
        Element::U16 => matches!(b, Element::U16),
        Element::U32 => matches!(b, Element::U32),
        Element::F8E4M3Fn => matches!(b, Element::F8E4M3Fn),
        Element::Bf16 => matches!(b, Element::Bf16),
        Element::F16 => matches!(b, Element::F16),
        Element::F32 => matches!(b, Element::F32),
    }
}

/// The same constant, as it is written.
pub fn same_number(a: Number, b: Number) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (Number::Truth(x), Number::Truth(y)) => x == y,
        (Number::Whole { minus: m, size: x }, Number::Whole { minus: n, size: y }) => m == n && x
            == y,
        (
            Number::Decimal { minus: m, whole: w, part: p, places: c, low: l, power: e },
            Number::Decimal { minus: n, whole: v, part: q, places: d, low: k, power: f },
        ) => m == n && w == v && p == q && c == d && l == k && e == f,
        (Number::Infinity { minus: m }, Number::Infinity { minus: n }) => m == n,
        (Number::TwiceRootOfTwoOverPi, Number::TwiceRootOfTwoOverPi) => true,
        _ => false,
    }
}

fn same_unary(a: UnaryOp, b: UnaryOp) -> (r: bool)
    ensures
        r == (a == b),
{
    match a {
        UnaryOp::Negate => matches!(b, UnaryOp::Negate),
        UnaryOp::Exponential => matches!(b, UnaryOp::Exponential),
        UnaryOp::Log => matches!(b, UnaryOp::Log),
        UnaryOp::LogPlusOne => matches!(b, UnaryOp::LogPlusOne),
        UnaryOp::Sqrt => matches!(b, UnaryOp::Sqrt),
        UnaryOp::Rsqrt => matches!(b, UnaryOp::Rsqrt),
        UnaryOp::Cosine => matches!(b, UnaryOp::Cosine),
        UnaryOp::Sine => matches!(b, UnaryOp::Sine),
        UnaryOp::Not => matches!(b, UnaryOp::Not),
    }
}

fn same_binary(a: BinaryOp, b: BinaryOp) -> (r: bool)
    ensures
        r == (a == b),
{
    match a {
        BinaryOp::Add => matches!(b, BinaryOp::Add),
        BinaryOp::Subtract => matches!(b, BinaryOp::Subtract),
        BinaryOp::Multiply => matches!(b, BinaryOp::Multiply),
        BinaryOp::Divide => matches!(b, BinaryOp::Divide),
        BinaryOp::Maximum => matches!(b, BinaryOp::Maximum),
        BinaryOp::Minimum => matches!(b, BinaryOp::Minimum),
        BinaryOp::And => matches!(b, BinaryOp::And),
        BinaryOp::Or => matches!(b, BinaryOp::Or),
        BinaryOp::Xor => matches!(b, BinaryOp::Xor),
        BinaryOp::ShiftRightLogical => matches!(b, BinaryOp::ShiftRightLogical),
    }
}

fn same_order(a: Comparison, b: Comparison) -> (r: bool)
    ensures
        r == (a == b),
{
    match a {
        Comparison::Eq => matches!(b, Comparison::Eq),
        Comparison::Ne => matches!(b, Comparison::Ne),
        Comparison::Lt => matches!(b, Comparison::Lt),
        Comparison::Le => matches!(b, Comparison::Le),
        Comparison::Gt => matches!(b, Comparison::Gt),
        Comparison::Ge => matches!(b, Comparison::Ge),
    }
}

fn same_fold(a: Reduction, b: Reduction) -> (r: bool)
    ensures
        r == (a == b),
{
    match a {
        Reduction::Add => matches!(b, Reduction::Add),
        Reduction::Maximum => matches!(b, Reduction::Maximum),
        Reduction::Minimum => matches!(b, Reduction::Minimum),
    }
}

/// The same numbers in the same order.
pub fn same_list(a: &[i64], b: &[i64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// The same lengths in the same order.
pub fn same_sizes(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Whether two forms are the same, field by field.
pub fn same_place(p: &IndexForm, q: &IndexForm) -> (r: bool)
    ensures
        r == place_alike(*p, *q),
{
    reveal(place_alike);
    p.constant == q.constant && same_list(&p.steps, &q.steps) && same_list(&p.words, &q.words)
}

/// Whether two indices are the same.
pub fn same_places(p: &[IndexForm], q: &[IndexForm]) -> (r: bool)
    ensures
        r == places_alike(p@, q@),
{
    reveal(places_alike);
    if p.len() != q.len() {
        return false;
    }
    let mut d = 0;
    while d < p.len()
        invariant
            d <= p@.len() == q@.len(),
            forall|k: int| 0 <= k < d ==> place_alike(#[trigger] p@[k], q@[k]),
        decreases p@.len() - d,
    {
        reveal(places_alike);
        if !same_place(&p[d], &q[d]) {
            return false;
        }
        d += 1;
    }
    true
}

fn same_what(a: &EntryOp, b: &EntryOp) -> (r: bool)
    ensures
        r == what_alike(*a, *b),
{
    reveal(what_alike);
    match (a, b) {
        (EntryOp::Held, EntryOp::Held) => true,
        (EntryOp::Constant(n), EntryOp::Constant(m)) => same_number(*n, *m),
        (EntryOp::Count(p), EntryOp::Count(q)) => same_place(p, q),
        (EntryOp::Chip, EntryOp::Chip) => true,
        (EntryOp::Convert(x), EntryOp::Convert(y)) => *x == *y,
        (EntryOp::Bits(e, x), EntryOp::Bits(f, y)) => same_element(*e, *f) && *x == *y,
        (EntryOp::Unary(o, x), EntryOp::Unary(p, y)) => same_unary(*o, *p) && *x == *y,
        (EntryOp::IsFinite(x), EntryOp::IsFinite(y)) => *x == *y,
        (EntryOp::Binary(o, x, v), EntryOp::Binary(p, y, w)) => same_binary(*o, *p) && *x == *y
            && *v == *w,
        (EntryOp::Compare(o, x, v), EntryOp::Compare(p, y, w)) => same_order(*o, *p) && *x == *y
            && *v == *w,
        (EntryOp::Select(u, x, v), EntryOp::Select(t, y, w)) => *u == *t && *x == *y && *v == *w,
        (
            EntryOp::Product { sizes: s, x, y: v },
            EntryOp::Product { sizes: t, x: y, y: w },
        ) => same_sizes(s, t) && *x == *y && *v == *w,
        (
            EntryOp::Reduction { by, sizes: s, x },
            EntryOp::Reduction { by: on, sizes: t, x: y },
        ) => same_fold(*by, *on) && same_sizes(s, t) && *x == *y,
        (EntryOp::OverChips(x), EntryOp::OverChips(y)) => *x == *y,
        _ => false,
    }
}

/// Whether two entries are the same, field by field.
pub fn same_entry(a: &TableEntry, b: &TableEntry) -> (r: bool)
    ensures
        r == entry_alike(*a, *b),
{
    reveal(entry_alike);
    a.value == b.value && same_element(a.element, b.element) && a.works == b.works && same_place(
        &a.chip,
        &b.chip,
    ) && same_places(&a.place, &b.place) && same_what(&a.what, &b.what)
}

proof fn lemma_alike_itself(e: TableEntry)
    ensures
        entry_alike(e, e),
{
    reveal(entry_alike);
    reveal(place_alike);
    reveal(places_alike);
    reveal(what_alike);
}

/// **The number of this entry in the table.** If an equal one is there it is that one's, and the
/// table stays as it is. Else the entry is written behind.
pub fn kept(all: &mut Vec<TableEntry>, e: TableEntry) -> (n: usize)
    ensures
        old(all)@.is_prefix_of(final(all)@),
        final(all)@.len() <= old(all)@.len() + 1,
        n < final(all)@.len() && entry_alike(final(all)@[n as int], e),
        final(all)@.len() > old(all)@.len() ==> n == old(all)@.len(),
{
    proof {
        lemma_alike_itself(e);
    }
    let mut n = all.len();
    while n > 0
        invariant
            n <= all@.len() && all@ == old(all)@,
        decreases n,
    {
        n -= 1;
        if same_entry(&all[n], &e) {
            return n;
        }
    }
    let n = all.len();
    all.push(e);
    n
}

// ---------------------------------------------------------------- In every run
/// **Two entries have the same value in every run**, whatever the leaves are and however the run
/// rounds.
#[verifier::opaque]
pub open spec fn same_in_every_run(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    a: int,
    b: int,
) -> bool {
    forall|s: RunInputs, leaves: LeafValues, at: Seq<int>| #[trigger]
        worth(all, named, s, leaves, a, at) == worth(all, named, s, leaves, b, at)
}

/// Whether the two are one entry, which is enough. A no does not say that they differ.
pub fn is_same_in_every_run(
    Ghost(all): Ghost<Seq<TableEntry>>,
    Ghost(named): Ghost<Seq<NamedWord>>,
    a: usize,
    b: usize,
) -> (r: bool)
    ensures
        r ==> same_in_every_run(all, named, a as int, b as int),
{
    reveal(same_in_every_run);
    a == b
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn place(constant: i64, steps: &[i64]) -> IndexForm {
        IndexForm {
            constant,
            steps: steps.to_vec(),
            words: vec![],
        }
    }

    fn held(value: usize, at: IndexForm) -> TableEntry {
        TableEntry {
            value,
            element: Element::Bf16,
            works: false,
            chip: place(0, &[1]),
            place: vec![at],
            what: EntryOp::Held,
        }
    }

    fn sum(sizes: &[u64], x: usize, y: usize) -> TableEntry {
        let what = EntryOp::Product {
            sizes: sizes.to_vec(),
            x,
            y,
        };
        TableEntry {
            works: true,
            what,
            ..held(7, place(0, &[]))
        }
    }

    #[test]
    fn an_entry_stands_once() {
        let mut all = vec![];
        let first = kept(&mut all, held(3, place(0, &[1, 2])));
        let second = kept(&mut all, held(4, place(0, &[1, 2])));
        assert_eq!((first, second), (0, 1));
        assert_eq!(kept(&mut all, held(3, place(0, &[1, 2]))), 0);
        assert_eq!(kept(&mut all, sum(&[4], 0, 1)), 2);
        assert_eq!(kept(&mut all, sum(&[4], 0, 1)), 2);
        assert_eq!(all.len(), 3);
    }

    #[test]
    fn each_field_tells_two_entries_apart() {
        let one = held(3, place(0, &[1, 2]));
        for other in [
            held(4, place(0, &[1, 2])),
            held(3, place(1, &[1, 2])),
            held(3, place(0, &[2, 1])),
            TableEntry {
                element: Element::F32,
                ..held(3, place(0, &[1, 2]))
            },
            TableEntry {
                works: true,
                ..held(3, place(0, &[1, 2]))
            },
            TableEntry {
                chip: place(1, &[]),
                ..held(3, place(0, &[1, 2]))
            },
            TableEntry {
                what: EntryOp::Convert(0),
                ..held(3, place(0, &[1, 2]))
            },
        ] {
            assert!(!same_entry(&one, &other));
        }
        for other in [sum(&[5], 0, 1), sum(&[4, 1], 0, 1), sum(&[4], 1, 0)] {
            assert!(!same_entry(&sum(&[4], 0, 1), &other));
        }
    }
}
