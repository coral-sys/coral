//! **What an element of a program depends on**, read from the table alone (`written`).
//!
//! [`leaves_of`] goes from an entry to its parts, and lists each with the ranges of the digits that
//! it is read at: those outside, and those of the sums around it. The entries of kind `Held` in
//! that list are the leaves. If two runs round alike and have the same value at every leaf near
//! the same digits, they have the same element (`lemma_same_element`), where the digits and the
//! words of the table are in their ranges.
//!
//! The list may have more than the element needs. For example, a leaf that is only multiplied by 0
//! is in it too.
use crate::lines::ProgramText;
#[cfg(verus_keep_ghost)]
use crate::lines::Reduction;
#[cfg(verus_keep_ghost)]
use crate::number::*;
use crate::places::{DigitNeed, IndexForm, KnownRanges};
#[cfg(verus_keep_ghost)]
use crate::places::WordValues;
#[cfg(verus_keep_ghost)]
use crate::places::{in_digits, values};
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::sums::*;
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::value::*;
use crate::walk::*;
use crate::written::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{volume, inside, unflat};
use vstd::prelude::*;

verus! {

/// An entry of a table, and the ranges of the digits that it is read at.
pub struct ListedEntry {
    /// The number of the entry.
    pub entry: usize,
    /// The range of each digit.
    pub digits: Vec<u64>,
}

/// Entry `n` is in the list with these digits.
#[verifier::opaque]
pub open spec fn is_listed(list: Seq<ListedEntry>, n: int, digits: Seq<u64>) -> bool {
    exists|k: int|
        0 <= k < list.len() && (#[trigger] list[k]).entry == n && list[k].digits@ == digits
}

/// Each word that the form has a factor for is read at the first of these digits.
#[verifier::opaque]
pub open spec fn stands_in(p: IndexForm, named: Seq<NamedWord>, digits: Seq<u64>) -> bool {
    &&& p.words@.len() <= named.len()
    &&& forall|w: int|
        0 <= w < p.words@.len() && #[trigger] p.words@[w] != 0 ==> named[w].digits@.len()
            <= digits.len() && named[w].digits@ == digits.take(named[w].digits@.len() as int)
}

/// The same for an index.
#[verifier::opaque]
pub open spec fn all_stand_in(ps: Seq<IndexForm>, named: Seq<NamedWord>, digits: Seq<u64>) -> bool {
    forall|d: int| 0 <= d < ps.len() ==> stands_in(#[trigger] ps[d], named, digits)
}

/// The entry's parts are in the list, each at the digits that the entry reads it at, and its forms
/// have words of these digits alone. The element that is asked about has `depth` digits, and a sum
/// adds its own behind all of those.
#[verifier::opaque]
pub open spec fn has_parts(
    list: Seq<ListedEntry>,
    e: TableEntry,
    named: Seq<NamedWord>,
    chips: u64,
    depth: int,
    digits: Seq<u64>,
) -> bool {
    &&& stands_in(e.chip, named, digits) && all_stand_in(e.place@, named, digits)
    &&& match e.what {
        EntryOp::Held | EntryOp::Constant(_) | EntryOp::Chip => true,
        EntryOp::Count(p) => stands_in(p, named, digits),
        EntryOp::Convert(x)
        | EntryOp::Bits(_, x)
        | EntryOp::Unary(_, x)
        | EntryOp::IsFinite(x) => is_listed(list, x as int, digits),
        EntryOp::Binary(_, x, y) | EntryOp::Compare(_, x, y) => is_listed(list, x as int, digits)
            && is_listed(list, y as int, digits),
        EntryOp::Select(x, y, z) => is_listed(list, x as int, digits) && is_listed(
            list,
            y as int,
            digits,
        ) && is_listed(list, z as int, digits),
        EntryOp::Product { sizes, x, y } => depth <= digits.len() && is_listed(
            list,
            x as int,
            digits + sizes@,
        ) && is_listed(list, y as int, digits + sizes@),
        EntryOp::Reduction { sizes, x, .. } => depth <= digits.len() && is_listed(
            list,
            x as int,
            digits + sizes@,
        ),
        EntryOp::OverChips(x) => depth <= digits.len() && is_listed(
            list,
            x as int,
            digits.push(chips),
        ),
    }
}

/// With each entry of the list its parts are in it.
#[verifier::opaque]
pub open spec fn is_closed(
    list: Seq<ListedEntry>,
    table: EntryTable,
    chips: u64,
    depth: int,
) -> bool {
    forall|k: int|
        0 <= k < list.len() ==> (#[trigger] list[k]).entry < table.entries@.len() && has_parts(
            list,
            table.entries@[list[k].entry as int],
            table.named@,
            chips,
            depth,
            list[k].digits@,
        )
}

/// The first `upto` words of the table are in the list.
#[verifier::opaque]
pub open spec fn has_words(list: Seq<ListedEntry>, named: Seq<NamedWord>, upto: int) -> bool {
    forall|w: int|
        0 <= w < upto ==> is_listed(list, (#[trigger] named[w]).entry as int, named[w].digits@)
}

// ---------------------------------------------------------------- The list grows
proof fn lemma_listed_more(a: Seq<ListedEntry>, b: Seq<ListedEntry>, n: int, digits: Seq<u64>)
    requires
        begins(a, b) && is_listed(a, n, digits),
    ensures
        is_listed(b, n, digits),
{
    reveal(begins);
    reveal(is_listed);
    let k = choose|k: int|
        0 <= k < a.len() && (#[trigger] a[k]).entry == n && a[k].digits@ == digits;
    assert(b[k] == a[k]);
}

proof fn lemma_parts_more(
    a: Seq<ListedEntry>,
    b: Seq<ListedEntry>,
    e: TableEntry,
    named: Seq<NamedWord>,
    chips: u64,
    depth: int,
    digits: Seq<u64>,
)
    requires
        begins(a, b) && has_parts(a, e, named, chips, depth, digits),
    ensures
        has_parts(b, e, named, chips, depth, digits),
{
    reveal(has_parts);
    assert forall|n: int, ds: Seq<u64>| #[trigger] is_listed(a, n, ds) implies is_listed(
        b,
        n,
        ds,
    ) by {
        lemma_listed_more(a, b, n, ds);
    }
}

proof fn lemma_closed_more(
    a: Seq<ListedEntry>,
    b: Seq<ListedEntry>,
    table: EntryTable,
    chips: u64,
    depth: int,
)
    requires
        is_closed(a, table, chips, depth) && begins(a, b) && b.len() == a.len() + 1,
        b.last().entry < table.entries@.len(),
        has_parts(
            a,
            table.entries@[b.last().entry as int],
            table.named@,
            chips,
            depth,
            b.last().digits@,
        ),
    ensures
        is_closed(b, table, chips, depth),
{
    reveal(begins);
    reveal(is_closed);
    assert forall|k: int| 0 <= k < b.len() implies (#[trigger] b[k]).entry < table.entries@.len()
        && has_parts(
        b,
        table.entries@[b[k].entry as int],
        table.named@,
        chips,
        depth,
        b[k].digits@,
    ) by {
        if k < a.len() {
            assert(b[k] == a[k]);
        }
        lemma_parts_more(
            a,
            b,
            table.entries@[b[k].entry as int],
            table.named@,
            chips,
            depth,
            b[k].digits@,
        );
    }
}

// ---------------------------------------------------------------- Running code
fn same_digits(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    crate::kept::same_sizes(a, b)
}

/// Whether the entry is in the list with these digits.
fn find(list: &[ListedEntry], n: usize, digits: &[u64]) -> (r: bool)
    ensures
        r ==> is_listed(list@, n as int, digits@),
{
    let mut k = list.len();
    while k > 0
        invariant
            k <= list.len(),
        decreases k,
    {
        k -= 1;
        if list[k].entry == n && same_digits(&list[k].digits, digits) {
            proof {
                reveal(is_listed);
                assert(list@[k as int].entry == n);
            }
            return true;
        }
    }
    false
}

/// The ranges `a` with `b` behind them.
fn joined(a: &[u64], b: &[u64]) -> (r: Vec<u64>)
    ensures
        r@ == a@ + b@,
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
    let mut k = 0;
    while k < b.len()
        invariant
            k <= b.len() && out.len() == a.len() + k,
            forall|i: int| 0 <= i < a.len() ==> out@[i] == a@[i],
            forall|i: int| 0 <= i < k ==> out@[a.len() + i] == b@[i],
        decreases b.len() - k,
    {
        out.push(b[k]);
        k += 1;
    }
    assert(out@ =~= a@ + b@);
    out
}

/// Whether `b` begins with `a`.
fn is_first(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r ==> a.len() <= b.len() && a@ == b@.take(a.len() as int),
{
    if a.len() > b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len()
        invariant
            i <= a.len() <= b.len(),
            forall|k: int| 0 <= k < i ==> a@[k] == b@[k],
        decreases a.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@.take(a.len() as int));
    true
}

fn one_stands(p: &IndexForm, named: &[NamedWord], digits: &[u64]) -> (r: bool)
    ensures
        r ==> stands_in(*p, named@, digits@),
{
    reveal(stands_in);
    if p.words.len() > named.len() {
        return false;
    }
    let mut w = 0;
    while w < p.words.len()
        invariant
            w <= p.words.len() <= named.len(),
            forall|k: int|
                0 <= k < w && #[trigger] p.words@[k] != 0 ==> named@[k].digits@.len()
                    <= digits@.len() && named@[k].digits@ == digits@.take(
                    named@[k].digits@.len() as int,
                ),
        decreases p.words.len() - w,
    {
        if p.words[w] != 0 && !is_first(&named[w].digits, digits) {
            return false;
        }
        w += 1;
    }
    true
}

fn all_stand(ps: &[IndexForm], named: &[NamedWord], digits: &[u64]) -> (r: bool)
    ensures
        r ==> all_stand_in(ps@, named@, digits@),
{
    reveal(all_stand_in);
    let mut d = 0;
    while d < ps.len()
        invariant
            d <= ps.len(),
            forall|k: int| 0 <= k < d ==> stands_in(#[trigger] ps@[k], named@, digits@),
        decreases ps.len() - d,
    {
        if !one_stands(&ps[d], named, digits) {
            return false;
        }
        d += 1;
    }
    true
}

proof fn lemma_begins_self(a: Seq<ListedEntry>)
    ensures
        begins(a, a),
{
    reveal(begins);
}

proof fn lemma_begins_then(a: Seq<ListedEntry>, b: Seq<ListedEntry>, c: Seq<ListedEntry>)
    requires
        begins(a, b) && begins(b, c),
    ensures
        begins(a, c),
{
    reveal(begins);
    assert forall|k: int| 0 <= k < a.len() implies #[trigger] c[k] == a[k] by {
        assert(b[k] == a[k]);
    }
}

/// An entry goes behind a list that has its parts.
proof fn lemma_entry_listed(
    a: Seq<ListedEntry>,
    one: ListedEntry,
    table: EntryTable,
    chips: u64,
    depth: int,
)
    requires
        is_closed(a, table, chips, depth) && one.entry < table.entries@.len(),
        has_parts(a, table.entries@[one.entry as int], table.named@, chips, depth, one.digits@),
    ensures
        begins(a, a.push(one)) && is_closed(a.push(one), table, chips, depth),
        is_listed(a.push(one), one.entry as int, one.digits@),
{
    reveal(begins);
    reveal(is_listed);
    let b = a.push(one);
    lemma_closed_more(a, b, table, chips, depth);
    assert(b[a.len() as int].entry == one.entry);
}

/// The parts of an entry of a table in order stand before it.
pub proof fn lemma_parts_before_it(table: EntryTable, n: int)
    requires
        in_order(table.entries@, table.named@) && 0 <= n < table.entries@.len(),
    ensures
        parts_stand(table.entries@[n].what, n),
{
    reveal(entry_sees);
    reveal(in_order);
    assert(entry_sees(table.entries@[n], table.named@, n));
}

/// Writes entry `n` into the list, and before it all that it depends on.
fn list_entry(
    table: &EntryTable,
    chips: u64,
    depth: usize,
    list: &mut Vec<ListedEntry>,
    n: usize,
    digits: &[u64],
) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
        is_closed(old(list)@, *table, chips, depth as int),
    ensures
        begins(old(list)@, final(list)@) && is_closed(final(list)@, *table, chips, depth as int),
        r ==> is_listed(final(list)@, n as int, digits@),
    decreases n as int, 2int,
{
    proof {
        lemma_begins_self(list@);
    }
    if find(list, n, digits) {
        return true;
    }
    if !list_parts(table, chips, depth, list, n, digits) {
        return false;
    }
    let own = joined(digits, &[]);
    assert(own@ =~= digits@);
    let one = ListedEntry { entry: n, digits: own };
    proof {
        lemma_entry_listed(list@, one, *table, chips, depth as int);
        lemma_begins_then(old(list)@, list@, list@.push(one));
    }
    list.push(one);
    true
}

/// Writes the parts of entry `n` into the list, each at the digits that the entry reads it at.
fn list_parts(
    table: &EntryTable,
    chips: u64,
    depth: usize,
    list: &mut Vec<ListedEntry>,
    n: usize,
    digits: &[u64],
) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
        is_closed(old(list)@, *table, chips, depth as int),
    ensures
        begins(old(list)@, final(list)@) && is_closed(final(list)@, *table, chips, depth as int),
        r ==> has_parts(
            final(list)@,
            table.entries@[n as int],
            table.named@,
            chips,
            depth as int,
            digits@,
        ),
    decreases n as int, 1int,
{
    reveal(has_parts);
    reveal(parts_stand);
    proof {
        lemma_begins_self(list@);
        lemma_parts_before_it(*table, n as int);
    }
    let (e, named) = (&table.entries[n], &table.named);
    if !one_stands(&e.chip, named, digits) || !all_stand(&e.place, named, digits) {
        return false;
    }
    let sums =
        matches!(
        e.what,
        EntryOp::Product { .. } | EntryOp::Reduction { .. } | EntryOp::OverChips(_)
    );
    if sums && digits.len() < depth {
        return false;
    }
    match &e.what {
        EntryOp::Held | EntryOp::Constant(_) | EntryOp::Chip => true,
        EntryOp::Count(p) => one_stands(p, named, digits),
        EntryOp::Convert(x)
        | EntryOp::Bits(_, x)
        | EntryOp::Unary(_, x)
        | EntryOp::IsFinite(x) => list_entry(table, chips, depth, list, *x, digits),
        EntryOp::Binary(_, x, y) | EntryOp::Compare(_, x, y) => list_two(
            (table, chips, depth),
            list,
            Ghost(n as int),
            (*x, *y),
            digits,
        ),
        EntryOp::Select(x, y, z) => {
            let one = list_two((table, chips, depth), list, Ghost(n as int), (*x, *y), digits);
            let ghost before = list@;
            let two = list_entry(table, chips, depth, list, *z, digits);
            proof {
                lemma_begins_then(old(list)@, before, list@);
                if one {
                    lemma_listed_more(before, list@, *x as int, digits@);
                    lemma_listed_more(before, list@, *y as int, digits@);
                }
            }
            one && two
        },
        EntryOp::Product { sizes, x, y } => {
            let more = joined(digits, sizes);
            list_two((table, chips, depth), list, Ghost(n as int), (*x, *y), &more)
        },
        EntryOp::Reduction { sizes, x, .. } => {
            let more = joined(digits, sizes);
            list_entry(table, chips, depth, list, *x, &more)
        },
        EntryOp::OverChips(x) => {
            let more = joined(digits, &[chips]);
            assert(more@ =~= digits@.push(chips));
            list_entry(table, chips, depth, list, *x, &more)
        },
    }
}

/// The same for two parts of entry `n`.
fn list_two(
    (table, chips, depth): (&EntryTable, u64, usize),
    list: &mut Vec<ListedEntry>,
    Ghost(n): Ghost<int>,
    (x, y): (usize, usize),
    digits: &[u64],
) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && x < n && y < n && n < table.entries@.len(),
        is_closed(old(list)@, *table, chips, depth as int),
    ensures
        begins(old(list)@, final(list)@) && is_closed(final(list)@, *table, chips, depth as int),
        r ==> is_listed(final(list)@, x as int, digits@) && is_listed(
            final(list)@,
            y as int,
            digits@,
        ),
    decreases n, 0int,
{
    let one = list_entry(table, chips, depth, list, x, digits);
    let ghost before = list@;
    let two = list_entry(table, chips, depth, list, y, digits);
    proof {
        lemma_begins_then(old(list)@, before, list@);
        if one {
            lemma_listed_more(before, list@, x as int, digits@);
        }
    }
    one && two
}

/// **The list has all that an element depends on**: with entry `n` and with every word of the table
/// each of its parts, down to the leaves.
#[verifier::opaque]
pub open spec fn is_found(
    list: Seq<ListedEntry>,
    t: ProgramText,
    table: EntryTable,
    digits: Seq<u64>,
    n: int,
    chip: IndexForm,
    place: Seq<IndexForm>,
) -> bool {
    &&& is_closed(list, table, t.chips, digits.len() as int)
    &&& has_words(list, table.named@, table.named@.len() as int)
    &&& is_listed(list, n, digits)
    &&& stands_in(chip, table.named@, digits) && all_stand_in(place, table.named@, digits)
}

proof fn lemma_nothing_listed(list: Seq<ListedEntry>, table: EntryTable, chips: u64, depth: int)
    requires
        list.len() == 0,
    ensures
        is_closed(list, table, chips, depth) && has_words(list, table.named@, 0),
{
    reveal(has_words);
    reveal(is_closed);
}

proof fn lemma_word_listed(a: Seq<ListedEntry>, b: Seq<ListedEntry>, named: Seq<NamedWord>, w: int)
    requires
        begins(a, b) && has_words(a, named, w) && 0 <= w < named.len(),
        is_listed(b, named[w].entry as int, named[w].digits@),
    ensures
        has_words(b, named, w + 1),
{
    lemma_words_more(a, b, named, w);
    reveal(has_words);
}

/// **Lists all that an element depends on** (`is_found`): entry `n`, and every word of the table.
/// It refuses where a form has a word that is not read at the first of these digits.
pub fn leaves_of(
    t: &ProgramText,
    table: &EntryTable,
    digits: &[u64],
    n: usize,
    chip: &IndexForm,
    place: &[IndexForm],
) -> (r: Result<Vec<ListedEntry>, DigitNeed>)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
    ensures
        r matches Ok(list) ==> is_found(list@, *t, *table, digits@, n as int, *chip, place@),
{
    let mut list: Vec<ListedEntry> = Vec::new();
    let (chips, depth) = (t.chips, digits.len());
    proof {
        lemma_nothing_listed(list@, *table, chips, depth as int);
    }
    let mut w = 0;
    while w < table.named.len()
        invariant
            w <= table.named.len() && in_order(table.entries@, table.named@),
            chips == t.chips && is_closed(list@, *table, chips, depth as int),
            has_words(list@, table.named@, w as int),
        decreases table.named.len() - w,
    {
        reveal(in_order);
        let ghost before = list@;
        let one = &table.named[w];
        if !list_entry(table, chips, depth, &mut list, one.entry, &one.digits) {
            return Err(DigitNeed::Refused);
        }
        proof {
            lemma_word_listed(before, list@, table.named@, w as int);
        }
        w += 1;
    }
    let ghost before = list@;
    let named = &table.named;
    if !list_entry(table, chips, depth, &mut list, n, digits) || !one_stands(chip, named, digits)
        || !all_stand(place, named, digits) {
        return Err(DigitNeed::Refused);
    }
    proof {
        lemma_words_more(before, list@, table.named@, table.named@.len() as int);
        reveal(is_found);
    }
    Ok(list)
}

proof fn lemma_words_more(
    a: Seq<ListedEntry>,
    b: Seq<ListedEntry>,
    named: Seq<NamedWord>,
    upto: int,
)
    requires
        begins(a, b) && has_words(a, named, upto),
    ensures
        has_words(b, named, upto),
{
    reveal(has_words);
    assert forall|w: int| 0 <= w < upto implies is_listed(
        b,
        (#[trigger] named[w]).entry as int,
        named[w].digits@,
    ) by {
        lemma_listed_more(a, b, named[w].entry as int, named[w].digits@);
    }
}

// ---------------------------------------------------------------- Two runs that agree at leaves
/// The two runs have the same value at every leaf of the list, wherever its digits agree with `at`.
#[verifier::opaque]
pub open spec fn same_ends(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
) -> bool {
    forall|k: int, a: Seq<int>|
        0 <= k < list.len() && #[trigger] in_digits(list[k].digits@, a) && near(a, at) ==> {
            let e = w.b.entries@[list[k].entry as int];
            let x = of_entry(e);
            e.what is Held ==> x.value(w.t, s, w.words(s), a) == x.value(w.t, o, w.words(s), a)
        }
}

/// The parts of an operation have the same values in both.
#[verifier::opaque]
spec fn same_parts(what: EntryOp, f: PartValues, g: PartValues, chips: nat, at: Seq<int>) -> bool {
    match what {
        EntryOp::Held | EntryOp::Constant(_) | EntryOp::Count(_) | EntryOp::Chip => true,
        EntryOp::Convert(x)
        | EntryOp::Bits(_, x)
        | EntryOp::Unary(_, x)
        | EntryOp::IsFinite(x) => f(x as int, at) == g(x as int, at),
        EntryOp::Binary(_, x, y) | EntryOp::Compare(_, x, y) => f(x as int, at) == g(x as int, at)
            && f(y as int, at) == g(y as int, at),
        EntryOp::Select(x, y, z) => f(x as int, at) == g(x as int, at) && f(y as int, at) == g(
            y as int,
            at,
        ) && f(z as int, at) == g(z as int, at),
        EntryOp::Product { sizes, x, y } => forall|k: Seq<int>| #[trigger]
            inside(sizes@, k) ==> f(x as int, at + k) == g(x as int, at + k) && f(y as int, at + k)
                == g(y as int, at + k),
        EntryOp::Reduction { sizes, x, .. } => forall|k: Seq<int>| #[trigger]
            inside(sizes@, k) ==> f(x as int, at + k) == g(x as int, at + k),
        EntryOp::OverChips(x) => forall|p: int|
            0 <= p < chips ==> f(x as int, #[trigger] at.push(p)) == g(x as int, at.push(p)),
    }
}

/// **Two runs that round alike make the same value of the same parts.**
proof fn lemma_entry_hangs(
    s: RunInputs,
    o: RunInputs,
    e: TableEntry,
    f: PartValues,
    g: PartValues,
    v: WordValues,
    w: WordValues,
    ls: LeafValues,
    lo: LeafValues,
    at: Seq<int>,
)
    requires
        rounds_alike(s, o) && !(e.what is Held) && same_parts(e.what, f, g, s.chips, at),
        e.chip.value(v, at) == e.chip.value(w, at) && values(e.place@, v, at) == values(
            e.place@,
            w,
            at,
        ),
        e.what matches EntryOp::Count(p) ==> p.value(v, at) == p.value(w, at),
    ensures
        entry_worth(s, e, f, v, ls, at) == entry_worth(o, e, g, w, lo, at),
{
    reveal(chips_at);
    reveal(enters_of);
    reveal(entry_worth);
    reveal(exact_of);
    reveal(summed_at);
    reveal(rounds_alike);
    reveal(same_parts);
    let to = e.element;
    match e.what {
        EntryOp::Product { sizes, x, y } => {
            let (a, b) = (summed_at(f, x as int, at), summed_at(f, y as int, at));
            let (p, q) = (summed_at(g, x as int, at), summed_at(g, y as int, at));
            reveal(same_term);
            lemma_terms_alike(to, sizes@, (a, b), (p, q));
        },
        EntryOp::Reduction { by, sizes, x } => {
            let (a, p) = (summed_at(f, x as int, at), summed_at(g, x as int, at));
            lemma_gathered_over((by, to), sizes@, a, p);
            lemma_all_read_alike(sizes@, a, p);
        },
        EntryOp::OverChips(x) => {
            let (a, p) = (chips_at(f, x as int, at), chips_at(g, x as int, at));
            assert forall|k: int| 0 <= k < s.chips implies #[trigger] a(k) == p(k) by {
                assert(f(x as int, at.push(k)) == g(x as int, at.push(k)));
            }
            lemma_gathered((Reduction::Add, to), s.chips, a, p);
            assert(Seq::new(s.chips, a) =~= Seq::new(s.chips, p));
        },
        _ => {},
    }
    assert(exact_of(s, e, f, v, at) == exact_of(o, e, g, w, at));
    assert(enters_of(s.chips, e, f, at) == enters_of(o.chips, e, g, at));
}

proof fn lemma_all_read_alike(
    sizes: Seq<u64>,
    a: spec_fn(Seq<int>) -> ElementValue,
    p: spec_fn(Seq<int>) -> ElementValue,
)
    requires
        forall|k: Seq<int>| #[trigger] inside(sizes, k) ==> a(k) == p(k),
    ensures
        all_read(sizes, a) == all_read(sizes, p),
{
    reveal(all_read);
    lemma_volume(sizes);
    assert forall|l: int| 0 <= l < volume(sizes) implies #[trigger] all_read(sizes, a)[l]
        == all_read(sizes, p)[l] by {
        lemma_unflat_inside(sizes, l);
        assert(inside(sizes, unflat(sizes, l)));
    }
    assert(all_read(sizes, a) =~= all_read(sizes, p));
}

/// The list is whole, and the two runs agree in how they round and at the leaves.
spec fn agree(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
) -> bool {
    &&& in_order(w.b.entries@, w.b.named@) && is_closed(list, w.b, w.t.chips, at.len() as int)
    &&& has_words(list, w.b.named@, w.b.named@.len() as int)
    &&& rounds_alike(s, o) && s.chips == w.t.chips && same_ends(w, list, s, o, at)
}

/// The words that stand before entry `n`, and the parts.
spec fn words_to(w: WalkContext, s: RunInputs, n: int) -> WordValues {
    words_before(w.b.entries@, w.b.named@, s, own_leaves(w.t, s), n)
}

spec fn parts_to(w: WalkContext, s: RunInputs, n: int) -> PartValues {
    parts_before(w.b.entries@, w.b.named@, s, own_leaves(w.t, s), n)
}

spec fn worth_of(w: WalkContext, s: RunInputs, n: int, a: Seq<int>) -> ElementValue {
    worth(w.b.entries@, w.b.named@, s, own_leaves(w.t, s), n, a)
}

/// The digits `a` are in their ranges and agree with `at`.
spec fn is_near(digits: Seq<u64>, a: Seq<int>, at: Seq<int>) -> bool {
    in_digits(digits, a) && near(a, at)
}

/// **An entry of the list has one value in both runs**, near the same digits.
proof fn lemma_same_worth(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
    n: int,
    digits: Seq<u64>,
    a: Seq<int>,
)
    requires
        agree(w, list, s, o, at) && is_listed(list, n, digits) && is_near(digits, a, at),
    ensures
        worth_of(w, s, n, a) == worth_of(w, o, n, a),
    decreases n, 2int,
{
    reveal(entry_sees);
    reveal(entry_worth);
    reveal(in_order);
    reveal(of_entry);
    reveal(own_leaves);
    reveal(spot);
    let (all, named) = (w.b.entries@, w.b.named@);
    let (ls, lo) = (own_leaves(w.t, s), own_leaves(w.t, o));
    let k = choose|k: int|
        0 <= k < list.len() && (#[trigger] list[k]).entry == n && list[k].digits@ == digits;
    assert(0 <= k < list.len() && list[k].entry == n && list[k].digits@ == digits) by {
        reveal(is_listed);
    }
    let (e, depth) = (all[n], at.len() as int);
    assert(0 <= n < all.len() && has_parts(list, e, named, w.t.chips, depth, digits)) by {
        reveal(is_closed);
        assert(list[k].entry < all.len());
    }
    assert(entry_sees(e, named, n));
    assert(stands_in(e.chip, named, digits) && all_stand_in(e.place@, named, digits)) by {
        reveal(has_parts);
    }
    lemma_same_place(w, list, s, o, at, n, digits, a, e.chip);
    lemma_same_index(w, list, s, o, at, n, digits, a, e.place@);
    lemma_worth(all, named, s, ls, n, a);
    lemma_worth(all, named, o, lo, n, a);
    if e.what is Held {
        lemma_words_before(w, s, n, a);
        reveal(same_ends);
        assert(in_digits(list[k].digits@, a));
        lemma_spot(of_entry(e), w.t, s, w.words(s), a);
        lemma_spot(of_entry(e), w.t, o, w.words(s), a);
    } else {
        if let EntryOp::Count(p) = e.what {
            assert(stands_in(p, named, digits)) by {
                reveal(has_parts);
            }
            lemma_same_place(w, list, s, o, at, n, digits, a, p);
        }
        lemma_same_parts(w, list, s, o, at, n, digits, a);
        let (f, g) = (parts_to(w, s, n), parts_to(w, o, n));
        lemma_entry_hangs(s, o, e, f, g, words_to(w, s, n), words_to(w, o, n), ls, lo, a);
    }
}

/// The forms of an entry read the same words before it and in the whole table.
proof fn lemma_words_before(w: WalkContext, s: RunInputs, n: int, a: Seq<int>)
    requires
        in_order(w.b.entries@, w.b.named@) && 0 <= n < w.b.entries@.len(),
    ensures
        ({
            let (e, v) = (w.b.entries@[n], words_to(w, s, n));
            &&& e.chip.value(v, a) == e.chip.value(w.words(s), a)
            &&& values(e.place@, v, a) == values(e.place@, w.words(s), a)
        }),
{
    reveal(all_see);
    reveal(entry_sees);
    reveal(in_order);
    reveal(sees);
    reveal(values);
    reveal(words_of);
    lemma_asked_runs(w);
    let (all, named, ls) = (w.b.entries@, w.b.named@, own_leaves(w.t, s));
    let (v, x, e) = (words_to(w, s, n), w.words(s), all[n]);
    assert(entry_sees(e, named, n));
    assert forall|i: int| 0 <= i < named.len() && named[i].entry < n implies #[trigger] v(i, a)
        == x(i, a) by {
        lemma_word(all, named, s, ls, n, i, a);
        lemma_word(all, named, s, ls, all.len() as int, i, a);
    }
    lemma_place_alike(e.chip, v, x, a);
    assert forall|d: int| 0 <= d < e.place@.len() implies values(e.place@, v, a)[d] == values(
        e.place@,
        x,
        a,
    )[d] by {
        assert(sees(e.place@[d], named, n));
        lemma_place_alike(e.place@[d], v, x, a);
    }
    assert(values(e.place@, v, a) =~= values(e.place@, x, a));
}

/// A form has one number in both runs, if its words stand before entry `n`.
proof fn lemma_same_place(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
    n: int,
    digits: Seq<u64>,
    a: Seq<int>,
    p: IndexForm,
)
    requires
        agree(w, list, s, o, at) && is_near(digits, a, at) && 0 <= n,
        stands_in(p, w.b.named@, digits) && sees(p, w.b.named@, n),
    ensures
        p.value(words_to(w, s, n), a) == p.value(words_to(w, o, n), a),
    decreases n, 0int,
{
    reveal(in_digits);
    reveal(sees);
    let (all, named) = (w.b.entries@, w.b.named@);
    let (v, x) = (words_to(w, s, n), words_to(w, o, n));
    assert forall|i: int| 0 <= i < p.words@.len() && p.words@[i] != 0 implies #[trigger] v(i, a)
        == x(i, a) by {
        reveal(stands_in);
        let (own, k) = (named[i].digits@, named[i].entry as int);
        let b = a.take(own.len() as int);
        assert(named[i].entry < n);
        assert(in_digits(own, b)) by {
            assert forall|j: int| 0 <= j < b.len() implies 0 <= #[trigger] b[j] < own[j] by {
                assert(own[j] == digits.take(own.len() as int)[j]);
                assert(b[j] == a[j]);
            }
        }
        assert(near(b, at)) by {
            reveal(near);
            assert forall|j: int| 0 <= j < b.len() && j < at.len() implies #[trigger] b[j]
                == at[j] by {
                assert(a[j] == at[j]);
            }
        }
        assert(is_listed(list, k, own)) by {
            reveal(has_words);
        }
        lemma_same_worth(w, list, s, o, at, k, own, b);
        lemma_word(all, named, s, own_leaves(w.t, s), n, i, a);
        lemma_word(all, named, o, own_leaves(w.t, o), n, i, a);
    }
    lemma_place_alike(p, v, x, a);
}

proof fn lemma_same_index(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
    n: int,
    digits: Seq<u64>,
    a: Seq<int>,
    ps: Seq<IndexForm>,
)
    requires
        agree(w, list, s, o, at) && is_near(digits, a, at) && 0 <= n,
        all_stand_in(ps, w.b.named@, digits) && all_see(ps, w.b.named@, n),
    ensures
        values(ps, words_to(w, s, n), a) == values(ps, words_to(w, o, n), a),
    decreases n, 1int,
{
    reveal(all_see);
    reveal(values);
    let (v, x) = (words_to(w, s, n), words_to(w, o, n));
    assert forall|d: int| 0 <= d < ps.len() implies values(ps, v, a)[d] == values(ps, x, a)[d] by {
        reveal(all_stand_in);
        assert(sees(ps[d], w.b.named@, n));
        lemma_same_place(w, list, s, o, at, n, digits, a, ps[d]);
    }
    assert(values(ps, v, a) =~= values(ps, x, a));
}

/// The digits of a sum, behind these.
proof fn lemma_near_more(digits: Seq<u64>, sizes: Seq<u64>, a: Seq<int>, k: Seq<int>, at: Seq<int>)
    requires
        is_near(digits, a, at) && inside(sizes, k) && at.len() <= a.len(),
    ensures
        is_near(digits + sizes, a + k, at),
{
    reveal(in_digits);
    reveal(inside);
    reveal(near);
    let (all, b) = (digits + sizes, a + k);
    assert forall|i: int| 0 <= i < b.len() implies 0 <= #[trigger] b[i] < all[i] by {
        if i < a.len() {
            assert(b[i] == a[i]);
        } else {
            assert(b[i] == k[i - a.len()]);
        }
    }
    assert forall|i: int| 0 <= i < b.len() && i < at.len() implies #[trigger] b[i] == at[i] by {
        assert(a[i] == at[i]);
    }
}

/// The parts of an entry have one value in both runs.
proof fn lemma_same_parts(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
    n: int,
    digits: Seq<u64>,
    a: Seq<int>,
)
    requires
        agree(w, list, s, o, at) && is_near(digits, a, at),
        0 <= n < w.b.entries@.len() && entry_sees(w.b.entries@[n], w.b.named@, n),
        has_parts(list, w.b.entries@[n], w.b.named@, w.t.chips, at.len() as int, digits),
    ensures
        same_parts(w.b.entries@[n].what, parts_to(w, s, n), parts_to(w, o, n), s.chips, a),
    decreases n, 1int,
{
    reveal(entry_sees);
    reveal(parts_stand);
    reveal(own_leaves);
    reveal(in_digits);
    reveal(parts_before);
    let (all, named) = (w.b.entries@, w.b.named@);
    let (f, g) = (parts_to(w, s, n), parts_to(w, o, n));
    assert forall|x: int, ds: Seq<u64>, b: Seq<int>|
        0 <= x < n && #[trigger] is_listed(list, x, ds) && is_near(ds, b, at) implies #[trigger] f(
        x,
        b,
    ) == g(x, b) by {
        lemma_same_worth(w, list, s, o, at, x, ds, b);
        lemma_part(all, named, s, own_leaves(w.t, s), n, x, b);
        lemma_part(all, named, o, own_leaves(w.t, o), n, x, b);
    }
    reveal(same_parts);
    reveal(has_parts);
    match all[n].what {
        EntryOp::Product { sizes, x, y } => {
            let ds = digits + sizes@;
            assert forall|k: Seq<int>| #[trigger] inside(sizes@, k) implies f(x as int, a + k) == g(
                x as int,
                a + k,
            ) && f(y as int, a + k) == g(y as int, a + k) by {
                lemma_near_more(digits, sizes@, a, k, at);
                assert(is_listed(list, x as int, ds) && is_listed(list, y as int, ds));
            }
        },
        EntryOp::Reduction { sizes, x, .. } => {
            assert forall|k: Seq<int>| #[trigger] inside(sizes@, k) implies f(x as int, a + k) == g(
                x as int,
                a + k,
            ) by {
                lemma_near_more(digits, sizes@, a, k, at);
                assert(is_listed(list, x as int, digits + sizes@));
            }
        },
        EntryOp::OverChips(x) => {
            assert forall|p: int| 0 <= p < s.chips implies f(x as int, #[trigger] a.push(p)) == g(
                x as int,
                a.push(p),
            ) by {
                let one = seq![w.t.chips];
                assert(inside(one, seq![p])) by {
                    reveal(inside);
                }
                lemma_near_more(digits, one, a, seq![p], at);
                assert(a + seq![p] =~= a.push(p));
                assert(digits + one =~= digits.push(w.t.chips));
                assert(is_listed(list, x as int, digits.push(w.t.chips)));
            }
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- What the element depends on
/// If the words fit in one of two runs that agree, they fit in the other.
proof fn lemma_runs_both(
    w: WalkContext,
    list: Seq<ListedEntry>,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
)
    requires
        agree(w, list, s, o, at) && w.runs(s, at),
    ensures
        w.runs(o, at),
{
    reveal(in_run);
    reveal(words_fit);
    lemma_asked_runs(w);
    reveal(rounds_alike);
    let (all, named) = (w.b.entries@, w.b.named@);
    assert forall|k: int, a: Seq<int>|
        0 <= k < named.len() && in_digits(named[k].digits@, a) && near(a, at) implies is_word(
        named[k],
        #[trigger] worth(all, named, o, own_leaves(w.t, o), named[k].entry as int, a),
    ) by {
        let n = named[k].entry as int;
        assert(is_listed(list, n, named[k].digits@)) by {
            reveal(has_words);
        }
        lemma_same_worth(w, list, s, o, at, n, named[k].digits@, a);
        assert(is_word(named[k], worth(all, named, s, own_leaves(w.t, s), n, a)));
    }
}

/// **Two runs that round alike and have the same values at the leaves have the same element**, if
/// the first is a run of the context: the digits and the words are in their ranges.
pub proof fn lemma_same_element(
    w: WalkContext,
    list: Seq<ListedEntry>,
    n: int,
    x: ElementPlace,
    s: RunInputs,
    o: RunInputs,
    at: Seq<int>,
)
    requires
        in_order(w.b.entries@, w.b.named@) && w.stands_for(n, x) && w.runs(s, at),
        is_found(list, w.t, w.b, w.digits, n, x.chip, x.place),
        rounds_alike(s, o) && same_ends(w, list, s, o, at),
    ensures
        x.value(w.t, o, w.words(s), at) == x.value(w.t, s, w.words(s), at),
{
    reveal(full);
    reveal(in_digits);
    reveal(in_run);
    reveal(words_of);
    lemma_asked_runs(w);
    lemma_asked_table(w);
    reveal(is_found);
    let many = w.b.entries@.len() as int;
    assert(near(at, at)) by {
        reveal(near);
    }
    lemma_runs_both(w, list, s, o, at);
    lemma_same_worth(w, list, s, o, at, n, w.digits, at);
    lemma_same_place(w, list, s, o, at, many, w.digits, at, x.chip);
    lemma_same_index(w, list, s, o, at, many, w.digits, at, x.place);
    lemma_stands_for(w, n, x, s, at);
    lemma_stands_for(w, n, x, o, at);
    lemma_spot(x, w.t, s, w.words(s), at);
    lemma_spot(x, w.t, o, w.words(o), at);
    lemma_spot(x, w.t, o, w.words(s), at);
}

// ---------------------------------------------------------------- The ranges at a leaf
/// What is known at the digits of a leaf: the range of each word that is read at the first of them.
pub fn ranges_at(table: &EntryTable, digits: &[u64]) -> (r: KnownRanges)
    ensures
        r.digits@ == digits@ && knows(r, table.named@),
{
    reveal(knows);
    let none: Vec<u64> = Vec::new();
    let own = joined(digits, &none);
    assert(own@ =~= digits@);
    let mut words: Vec<Option<(i64, i64)>> = Vec::new();
    while words.len() < table.named.len()
        invariant
            words.len() <= table.named.len(),
            forall|w: int|
                0 <= w < words.len() ==> match #[trigger] words@[w] {
                    Some(b) => table.named@[w].range == Some(b) && table.named@[w].digits@.len()
                        <= digits@.len() && table.named@[w].digits@ == digits@.take(
                        table.named@[w].digits@.len() as int,
                    ),
                    None => true,
                },
        decreases table.named.len() - words.len(),
    {
        let one = &table.named[words.len()];
        let range = if is_first(&one.digits, digits) {
            one.range
        } else {
            None
        };
        words.push(range);
    }
    KnownRanges { digits: own, words }
}

} // verus!
