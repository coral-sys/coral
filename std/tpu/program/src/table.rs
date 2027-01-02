//! **The table of `written`**: an entry's value by the values of its parts, and that entries
//! written behind it do not change it.
#[cfg(verus_keep_ghost)]
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::places::{dot, in_digits, lemma_alike, nth, values, words_at, IndexForm, WordValues};
#[cfg(verus_keep_ghost)]
use crate::value::*;
#[cfg(verus_keep_ghost)]
use crate::written::*;
use vstd::prelude::*;

verus! {

/// **An entry's value is what its operation makes of its parts.** A proof uses this in place of the
/// recursive definition of `worth`.
pub proof fn lemma_worth(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    at: Seq<int>,
)
    requires
        0 <= n < all.len(),
    ensures
        worth(all, named, s, leaves, n, at) == entry_worth(
            s,
            all[n],
            parts_before(all, named, s, leaves, n),
            words_before(all, named, s, leaves, n),
            leaves,
            at,
        ),
{
    reveal(parts_before);
    reveal(words_before);
    reveal(worth);
}

/// A part's value is that of the earlier entry.
pub proof fn lemma_part(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    x: int,
    at: Seq<int>,
)
    requires
        0 <= x < n,
    ensures
        parts_before(all, named, s, leaves, n)(x, at) == worth(all, named, s, leaves, x, at),
{
    reveal(worth);
    reveal_with_fuel(parts_before, 2);
    reveal_with_fuel(part, 2);
    assert(parts_before(all, named, s, leaves, n)(x, at) == part(all, named, s, leaves, n, x, at));
}

/// A word's value is the whole number of its entry, at the word's own digits.
pub proof fn lemma_word(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    w: int,
    at: Seq<int>,
)
    requires
        0 <= w < named.len() && named[w].entry < n,
    ensures
        words_before(all, named, s, leaves, n)(w, at) == whole_of(
            worth(
                all,
                named,
                s,
                leaves,
                named[w].entry as int,
                at.take(named[w].digits@.len() as int),
            ),
        ),
{
    reveal(worth);
    reveal_with_fuel(words_before, 2);
    reveal_with_fuel(word_at, 2);
    assert(words_before(all, named, s, leaves, n)(w, at) == word_at(
        all,
        named,
        s,
        leaves,
        n,
        w,
        at,
    ));
}

// ---------------------------------------------------------------- Forms and their words
/// Every word of the form is made of an entry before number `n`.
#[verifier::opaque]
pub open spec fn sees(p: IndexForm, named: Seq<NamedWord>, n: int) -> bool {
    &&& p.words@.len() <= named.len()
    &&& forall|w: int| 0 <= w < p.words@.len() ==> (#[trigger] named[w]).entry < n
}

/// The same for each number of an index.
#[verifier::opaque]
pub open spec fn all_see(ps: Seq<IndexForm>, named: Seq<NamedWord>, n: int) -> bool {
    forall|d: int| 0 <= d < ps.len() ==> sees(#[trigger] ps[d], named, n)
}

/// The parts of an operation are entries before number `n`.
#[verifier::opaque]
pub open spec fn parts_stand(what: EntryOp, n: int) -> bool {
    match what {
        EntryOp::Held | EntryOp::Constant(_) | EntryOp::Count(_) | EntryOp::Chip => true,
        EntryOp::Convert(x)
        | EntryOp::Bits(_, x)
        | EntryOp::Unary(_, x)
        | EntryOp::IsFinite(x)
        | EntryOp::OverChips(x) => x < n,
        EntryOp::Binary(_, x, y) | EntryOp::Compare(_, x, y) => x < n && y < n,
        EntryOp::Select(x, y, z) => x < n && y < n && z < n,
        EntryOp::Product { x, y, .. } => x < n && y < n,
        EntryOp::Reduction { x, .. } => x < n,
    }
}

/// The parts of an entry, and the entries of its words, stand before number `n`.
#[verifier::opaque]
pub open spec fn entry_sees(e: TableEntry, named: Seq<NamedWord>, n: int) -> bool {
    &&& sees(e.chip, named, n) && all_see(e.place@, named, n) && parts_stand(e.what, n)
    &&& match e.what {
        EntryOp::Count(p) => sees(p, named, n),
        _ => true,
    }
}

/// **A table in order**: each entry is made of earlier ones, and each word is an entry of it.
#[verifier::opaque]
pub open spec fn in_order(all: Seq<TableEntry>, named: Seq<NamedWord>) -> bool {
    &&& forall|n: int| 0 <= n < all.len() ==> entry_sees(#[trigger] all[n], named, n)
    &&& forall|w: int| 0 <= w < named.len() ==> (#[trigger] named[w]).entry < all.len()
}

/// Only the numbers whose factor is not 0 matter.
pub proof fn lemma_dot_alike(ks: Seq<i64>, f: spec_fn(int) -> int, g: spec_fn(int) -> int, n: nat)
    requires
        forall|i: int| 0 <= i < n && nth(ks, i) != 0 ==> #[trigger] f(i) == g(i),
    ensures
        dot(ks, f, n) == dot(ks, g, n),
{
    assert forall|i: int| #![trigger f(i)] 0 <= i < n implies nth(ks, i) * f(i) == nth(ks, i) * g(
        i,
    ) by {
        if nth(ks, i) == 0 {
            assert(0 * f(i) == 0 && 0 * g(i) == 0);
        }
    }
    lemma_alike((ks, f), (ks, g), n);
}

/// A form has one number for two lists of words that agree where it has a factor.
pub proof fn lemma_place_alike(p: IndexForm, v: WordValues, w: WordValues, at: Seq<int>)
    requires
        forall|i: int|
            0 <= i < p.words@.len() && p.words@[i] != 0 ==> #[trigger] v(i, at) == w(i, at),
    ensures
        p.value(v, at) == p.value(w, at),
{
    reveal(IndexForm::value);
    reveal(nth);
    reveal(words_at);
    let (f, g) = (words_at(v, at), words_at(w, at));
    assert forall|i: int| 0 <= i < p.words@.len() && nth(p.words@, i) != 0 implies #[trigger] f(i)
        == g(i) by {
        assert(p.words@[i] != 0);
        assert(v(i, at) == w(i, at));
    }
    lemma_dot_alike(p.words@, f, g, p.words@.len());
}

/// The same for an index.
pub proof fn lemma_index_alike(ps: Seq<IndexForm>, v: WordValues, w: WordValues, at: Seq<int>)
    requires
        forall|d: int, i: int|
            0 <= d < ps.len() && 0 <= i < (#[trigger] ps[d]).words@.len() ==> #[trigger] v(i, at)
                == w(i, at),
    ensures
        values(ps, v, at) == values(ps, w, at),
{
    reveal(values);
    assert forall|d: int| 0 <= d < ps.len() implies values(ps, v, at)[d] == values(
        ps,
        w,
        at,
    )[d] by {
        let p = ps[d];
        assert forall|i: int| 0 <= i < p.words@.len() implies #[trigger] v(i, at) == w(i, at) by {
            assert(ps[d].words@.len() == p.words@.len());
        }
        lemma_place_alike(p, v, w, at);
    }
    assert(values(ps, v, at) =~= values(ps, w, at));
}

/// An entry has one value for two lists of words that agree before number `n`.
pub proof fn lemma_entry_alike(
    s: RunInputs,
    e: TableEntry,
    parts: PartValues,
    v: WordValues,
    w: WordValues,
    leaves: LeafValues,
    named: Seq<NamedWord>,
    n: int,
    at: Seq<int>,
)
    requires
        entry_sees(e, named, n),
        forall|i: int|
            0 <= i < named.len() && named[i].entry < n ==> #[trigger] v(i, at) == w(i, at),
    ensures
        entry_worth(s, e, parts, v, leaves, at) == entry_worth(s, e, parts, w, leaves, at),
{
    reveal(all_see);
    reveal(entry_sees);
    reveal(entry_worth);
    reveal(exact_of);
    reveal(sees);
    assert forall|i: int| 0 <= i < e.chip.words@.len() implies #[trigger] v(i, at) == w(i, at) by {
        assert(named[i].entry < n);
    }
    lemma_place_alike(e.chip, v, w, at);
    assert forall|d: int, i: int|
        0 <= d < e.place@.len() && 0 <= i < (
        #[trigger] e.place@[d]).words@.len() implies #[trigger] v(i, at) == w(i, at) by {
        assert(sees(e.place@[d], named, n));
        assert(named[i].entry < n);
    }
    lemma_index_alike(e.place@, v, w, at);
    if let EntryOp::Count(p) = e.what {
        assert forall|i: int| 0 <= i < p.words@.len() implies #[trigger] v(i, at) == w(i, at) by {
            assert(named[i].entry < n);
        }
        lemma_place_alike(p, v, w, at);
    }
}

// ---------------------------------------------------------------- A longer table
/// `new` begins with `old`.
#[verifier::opaque]
pub open spec fn begins<A>(old: Seq<A>, new: Seq<A>) -> bool {
    old.len() <= new.len() && forall|k: int| 0 <= k < old.len() ==> #[trigger] new[k] == old[k]
}

/// **An entry keeps its value in a longer table**, whatever is written behind it.
pub proof fn lemma_longer(
    old: Seq<TableEntry>,
    new: Seq<TableEntry>,
    named: Seq<NamedWord>,
    more: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    n: int,
    at: Seq<int>,
)
    requires
        0 <= n < old.len() && begins(old, new) && begins(named, more) && in_order(old, named),
    ensures
        worth(new, more, s, leaves, n, at) == worth(old, named, s, leaves, n, at),
    decreases n,
{
    reveal(begins);
    reveal(in_order);
    reveal(parts_before);
    let (f, g) = (parts_before(old, named, s, leaves, n), parts_before(new, more, s, leaves, n));
    assert forall|x: int, j: Seq<int>| #[trigger] f(x, j) == g(x, j) by {
        if 0 <= x < n {
            lemma_longer(old, new, named, more, s, leaves, x, j);
            lemma_part(old, named, s, leaves, n, x, j);
            lemma_part(new, more, s, leaves, n, x, j);
        }
    }
    assert(f =~= g);
    let (v, w) = (words_before(old, named, s, leaves, n), words_before(new, more, s, leaves, n));
    assert forall|i: int| 0 <= i < named.len() && named[i].entry < n implies #[trigger] v(i, at)
        == w(i, at) by {
        let e = named[i].entry as int;
        assert(more[i] == named[i]);
        lemma_longer(old, new, named, more, s, leaves, e, at.take(named[i].digits@.len() as int));
        lemma_word(old, named, s, leaves, n, i, at);
        lemma_word(new, more, s, leaves, n, i, at);
    }
    assert(entry_sees(old[n], named, n) && new[n] == old[n]);
    lemma_entry_alike(s, old[n], f, v, w, leaves, named, n, at);
    lemma_worth(old, named, s, leaves, n, at);
    lemma_worth(new, more, s, leaves, n, at);
}

/// A word keeps its value in a longer table.
pub proof fn lemma_words_of(
    old: Seq<TableEntry>,
    new: Seq<TableEntry>,
    named: Seq<NamedWord>,
    more: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    w: int,
    at: Seq<int>,
)
    requires
        begins(old, new) && begins(named, more) && in_order(old, named),
        0 <= w < named.len() && named[w].entry < old.len(),
    ensures
        words_of(new, more, s, leaves)(w, at) == words_of(old, named, s, leaves)(w, at),
{
    reveal(begins);
    reveal(words_of);
    assert(more[w] == named[w]);
    let e = named[w].entry as int;
    lemma_longer(old, new, named, more, s, leaves, e, at.take(named[w].digits@.len() as int));
    lemma_word(old, named, s, leaves, old.len() as int, w, at);
    lemma_word(new, more, s, leaves, new.len() as int, w, at);
}

// ---------------------------------------------------------------- Parts, words and forms of it
/// The values of all entries of a table.
#[verifier::opaque]
pub open spec fn full(
    all: Seq<TableEntry>,
    named: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
) -> PartValues {
    |x: int, at: Seq<int>| worth(all, named, s, leaves, x, at)
}

/// An entry has one value for two lists of parts that agree before number `n`.
pub proof fn lemma_parts_alike(
    s: RunInputs,
    e: TableEntry,
    f: PartValues,
    g: PartValues,
    words: WordValues,
    leaves: LeafValues,
    n: int,
    at: Seq<int>,
)
    requires
        parts_stand(e.what, n),
        forall|x: int, j: Seq<int>| 0 <= x < n ==> #[trigger] f(x, j) == g(x, j),
    ensures
        entry_worth(s, e, f, words, leaves, at) == entry_worth(s, e, g, words, leaves, at),
{
    reveal(chips_at);
    reveal(enters_of);
    reveal(entry_worth);
    reveal(exact_of);
    reveal(parts_stand);
    reveal(summed_at);
    let to = e.element;
    match e.what {
        EntryOp::Product { sizes, x, y } => {
            assert(summed_at(f, x as int, at) =~= summed_at(g, x as int, at));
            assert(summed_at(f, y as int, at) =~= summed_at(g, y as int, at));
        },
        EntryOp::Reduction { x, .. } => {
            assert(summed_at(f, x as int, at) =~= summed_at(g, x as int, at));
        },
        EntryOp::OverChips(x) => {
            assert(chips_at(f, x as int, at) =~= chips_at(g, x as int, at));
        },
        _ => {},
    }
    assert(exact_of(s, e, f, words, at) == exact_of(s, e, g, words, at));
    assert(enters_of(s.chips, e, f, at) =~= enters_of(s.chips, e, g, at));
}

/// If the words of a longer table fit, those of the shorter one do.
pub proof fn lemma_fitted(
    old: Seq<TableEntry>,
    new: Seq<TableEntry>,
    named: Seq<NamedWord>,
    more: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    at: Seq<int>,
)
    requires
        begins(old, new) && begins(named, more) && in_order(old, named),
        words_fit(new, more, s, leaves, at),
    ensures
        words_fit(old, named, s, leaves, at),
{
    reveal(begins);
    reveal(in_order);
    reveal(words_fit);
    assert forall|w: int, a: Seq<int>|
        0 <= w < named.len() && in_digits(named[w].digits@, a) && near(a, at) implies is_word(
        named[w],
        #[trigger] worth(old, named, s, leaves, named[w].entry as int, a),
    ) by {
        assert(more[w] == named[w]);
        assert(named[w].entry < old.len());
        lemma_longer(old, new, named, more, s, leaves, named[w].entry as int, a);
        assert(is_word(more[w], worth(new, more, s, leaves, more[w].entry as int, a)));
    }
}

/// A form keeps its number in a longer table.
pub proof fn lemma_place_longer(
    old: Seq<TableEntry>,
    new: Seq<TableEntry>,
    named: Seq<NamedWord>,
    more: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    p: IndexForm,
    at: Seq<int>,
)
    requires
        begins(old, new) && begins(named, more) && in_order(old, named),
        sees(p, named, old.len() as int),
    ensures
        p.value(words_of(new, more, s, leaves), at) == p.value(words_of(old, named, s, leaves), at),
{
    reveal(sees);
    let (v, w) = (words_of(new, more, s, leaves), words_of(old, named, s, leaves));
    assert forall|i: int| 0 <= i < p.words@.len() implies #[trigger] v(i, at) == w(i, at) by {
        assert(named[i].entry < old.len());
        lemma_words_of(old, new, named, more, s, leaves, i, at);
    }
    lemma_place_alike(p, v, w, at);
}

/// The same for an index.
pub proof fn lemma_index_longer(
    old: Seq<TableEntry>,
    new: Seq<TableEntry>,
    named: Seq<NamedWord>,
    more: Seq<NamedWord>,
    s: RunInputs,
    leaves: LeafValues,
    ps: Seq<IndexForm>,
    at: Seq<int>,
)
    requires
        begins(old, new) && begins(named, more) && in_order(old, named),
        all_see(ps, named, old.len() as int),
    ensures
        values(ps, words_of(new, more, s, leaves), at) == values(
            ps,
            words_of(old, named, s, leaves),
            at,
        ),
{
    reveal(all_see);
    reveal(values);
    let (v, w) = (words_of(new, more, s, leaves), words_of(old, named, s, leaves));
    assert forall|d: int| 0 <= d < ps.len() implies values(ps, v, at)[d] == values(
        ps,
        w,
        at,
    )[d] by {
        assert(sees(ps[d], named, old.len() as int));
        lemma_place_longer(old, new, named, more, s, leaves, ps[d], at);
    }
    assert(values(ps, v, at) =~= values(ps, w, at));
}

} // verus!
