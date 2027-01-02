//! **From an element of a program back to what it is made of.** This module has the parts of such a
//! walk, which writes its entries into a table (`written`).
//!
//! What a walk promises is `stands_for`: entry `n` of the table has the value of this element of
//! the program, in every run of the context (`runs`): the program's number of chips, the digits in
//! their ranges, and each word of the table a whole number, in its range if it has one.
//!
//! - [`step_back`] goes through a line that moves elements. It changes the place and needs no
//!   entry.
//! - [`keep`] writes an entry for any other line, or finds an equal one.
//! - [`opened`] gives a sum its new digits, one for each summed dimension. A form of the digits
//!   outside keeps its number there (`lemma_all_still`).
//! - A table that has grown changes nothing of what was written before (`lemma_then`).
//!
//! The walk over a whole program, which puts these together, is not in this module. Where a place
//! needs finer digits the answer is a [`DigitNeed`], and the walk would have to begin again with
//! them.
use crate::kept::*;
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::places::operators::lengths;
use crate::places::operators::{
    copied_index, through_broadcast, through_concatenate, through_exchange, through_gather,
    through_reshape, through_slice, through_transpose,
};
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
use crate::written::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::inside;
use vstd::prelude::*;

verus! {

/// A table of entries, with the words of its forms.
pub struct EntryTable {
    /// The entries. The parts of each one stand before it.
    pub entries: Vec<TableEntry>,
    /// What each word of the forms is.
    pub named: Vec<NamedWord>,
}

// ---------------------------------------------------------------- What is asked about
/// A program, what is written out of it so far, and the ranges of the digits.
pub ghost struct WalkContext {
    /// The program.
    pub t: ProgramText,
    /// The table so far.
    pub b: EntryTable,
    /// The range of each digit.
    pub digits: Seq<u64>,
}

/// An element of a value, on a chip and at an index that are forms of the digits.
pub ghost struct ElementPlace {
    /// The number of the value.
    pub v: int,
    /// The chip.
    pub chip: IndexForm,
    /// The index.
    pub place: Seq<IndexForm>,
}

/// The three as one.
#[verifier::opaque]
pub open spec fn asked(t: ProgramText, b: EntryTable, digits: Seq<u64>) -> WalkContext {
    WalkContext { t, b, digits }
}

/// The three as one.
#[verifier::opaque]
pub open spec fn spot(v: int, chip: IndexForm, place: Seq<IndexForm>) -> ElementPlace {
    ElementPlace { v, chip, place }
}

/// The element that an entry is made for.
#[verifier::opaque]
pub open spec fn of_entry(e: TableEntry) -> ElementPlace {
    spot(e.value as int, e.chip, e.place@)
}

impl ElementPlace {
    /// The value of the element in the program, where the words have these values.
    pub closed spec fn value(
        self,
        t: ProgramText,
        s: RunInputs,
        words: WordValues,
        at: Seq<int>,
    ) -> ElementValue {
        let c = self.chip.value(words, at);
        value(t.values@, t.kernels@, s, self.v, c, values(self.place, words, at))
    }
}

/// Short names for what is said of a context. Their bodies are not visible outside of this module:
/// `lemma_asked_runs` and `lemma_asked_table` say what they are.
impl WalkContext {
    /// The table is in order.
    pub closed spec fn ok(self) -> bool {
        in_order(self.b.entries@, self.b.named@)
    }

    /// `s` is a run of the program, with the digits in their ranges.
    pub closed spec fn runs(self, s: RunInputs, at: Seq<int>) -> bool {
        in_run(self.t, self.b.entries@, self.b.named@, self.digits, s, at)
    }

    /// The values of the table's words.
    pub closed spec fn words(self, s: RunInputs) -> WordValues {
        words_of(self.b.entries@, self.b.named@, s, own_leaves(self.t, s))
    }

    /// The value of the element in the program.
    pub closed spec fn has(self, s: RunInputs, x: ElementPlace, at: Seq<int>) -> ElementValue {
        x.value(self.t, s, self.words(s), at)
    }

    /// The values of the entries.
    pub closed spec fn parts(self, s: RunInputs) -> PartValues {
        full(self.b.entries@, self.b.named@, s, own_leaves(self.t, s))
    }

    /// Every word of the form is a word of the table.
    pub closed spec fn sees_one(self, p: IndexForm) -> bool {
        sees(p, self.b.named@, self.b.entries@.len() as int)
    }

    /// The same for the chip and the index of an element.
    pub closed spec fn sees(self, x: ElementPlace) -> bool {
        self.sees_one(x.chip) && all_see(x.place, self.b.named@, self.b.entries@.len() as int)
    }

    /// `u` is the same context with more in its table.
    pub closed spec fn then(self, u: WalkContext) -> bool {
        self.ok() && u.t == self.t && u.digits == self.digits && grown(self.b, u.b)
    }

    /// **Entry `n` has the value of this element**, in every run of the context (`runs`): the
    /// digits are in their ranges, and each word of the table is a whole number, in its range if it
    /// has one. The forms of the element have words of the table alone.
    pub closed spec fn stands_for(self, n: int, x: ElementPlace) -> bool {
        &&& 0 <= n < self.b.entries@.len() && self.sees(x)
        &&& forall|s: RunInputs, at: Seq<int>| #[trigger]
            self.runs(s, at) ==> self.parts(s)(n, at) == self.has(s, x, at)
    }

    /// The value of the entry, worked out from the table, is that of its element.
    pub closed spec fn says(self, e: TableEntry) -> bool {
        forall|s: RunInputs, at: Seq<int>| #[trigger]
            self.runs(s, at) ==> entry_worth(
                s,
                e,
                self.parts(s),
                self.words(s),
                own_leaves(self.t, s),
                at,
            ) == self.has(s, of_entry(e), at)
    }
}

/// What the names on runs and values stand for.
pub proof fn lemma_asked_runs(w: WalkContext)
    ensures
        w.ok() == in_order(w.b.entries@, w.b.named@),
        forall|s: RunInputs, at: Seq<int>| #[trigger]
            w.runs(s, at) == in_run(w.t, w.b.entries@, w.b.named@, w.digits, s, at),
        forall|s: RunInputs| #[trigger]
            w.words(s) == words_of(w.b.entries@, w.b.named@, s, own_leaves(w.t, s)),
        forall|s: RunInputs| #[trigger]
            w.parts(s) == full(w.b.entries@, w.b.named@, s, own_leaves(w.t, s)),
        forall|s: RunInputs, x: ElementPlace, at: Seq<int>| #[trigger]
            w.has(s, x, at) == x.value(w.t, s, w.words(s), at),
{
}

/// What the names on the table stand for.
pub proof fn lemma_asked_table(w: WalkContext)
    ensures
        w.ok() == in_order(w.b.entries@, w.b.named@),
        forall|p: IndexForm| #[trigger]
            w.sees_one(p) == sees(p, w.b.named@, w.b.entries@.len() as int),
        forall|x: ElementPlace| #[trigger]
            w.sees(x) == (w.sees_one(x.chip) && all_see(
                x.place,
                w.b.named@,
                w.b.entries@.len() as int,
            )),
        forall|u: WalkContext| #[trigger]
            w.then(u) == (w.ok() && u.t == w.t && u.digits == w.digits && grown(w.b, u.b)),
        forall|n: int, x: ElementPlace| #[trigger]
            w.stands_for(n, x) ==> 0 <= n < w.b.entries@.len() && w.sees(x),
{
}

/// The value of an element, for a proof that goes on with the lemma of its line.
pub proof fn lemma_spot(
    x: ElementPlace,
    t: ProgramText,
    s: RunInputs,
    words: WordValues,
    at: Seq<int>,
)
    ensures
        x.value(t, s, words, at) == value(
            t.values@,
            t.kernels@,
            s,
            x.v,
            x.chip.value(words, at),
            values(x.place, words, at),
        ),
{
}

/// What `stands_for` says of one run.
pub proof fn lemma_stands_for(w: WalkContext, n: int, x: ElementPlace, s: RunInputs, at: Seq<int>)
    requires
        w.stands_for(n, x) && w.runs(s, at),
    ensures
        w.parts(s)(n, at) == w.has(s, x, at),
{
}

/// To show `says` it is enough to show it for each run.
pub proof fn lemma_says_by(w: WalkContext, e: TableEntry)
    requires
        forall|s: RunInputs, at: Seq<int>| #[trigger]
            w.runs(s, at) ==> entry_worth(s, e, w.parts(s), w.words(s), own_leaves(w.t, s), at)
                == w.has(s, of_entry(e), at),
    ensures
        w.says(e),
{
}

/// To show `stands_for` it is enough to show it for each run.
pub proof fn lemma_stands_for_by(w: WalkContext, n: int, x: ElementPlace)
    requires
        0 <= n < w.b.entries@.len() && w.sees(x),
        forall|s: RunInputs, at: Seq<int>| #[trigger]
            w.runs(s, at) ==> w.parts(s)(n, at) == w.has(s, x, at),
    ensures
        w.stands_for(n, x),
{
}

/// The same statement on the program and the table themselves.
#[verifier::opaque]
pub open spec fn stands_for(
    t: ProgramText,
    table: EntryTable,
    digits: Seq<u64>,
    n: int,
    v: int,
    chip: IndexForm,
    place: Seq<IndexForm>,
) -> bool {
    asked(t, table, digits).stands_for(n, spot(v, chip, place))
}

// ---------------------------------------------------------------- Tables that grow
/// `b` is `a` with more behind it, and in order.
#[verifier::opaque]
pub open spec fn grown(a: EntryTable, b: EntryTable) -> bool {
    &&& begins(a.entries@, b.entries@) && begins(a.named@, b.named@)
    &&& in_order(b.entries@, b.named@)
}

/// Each range that is taken for known is the one that the table has for the word, and the word is
/// read at the first of these digits.
#[verifier::opaque]
pub open spec fn knows(ranges: KnownRanges, named: Seq<NamedWord>) -> bool {
    &&& ranges.words@.len() <= named.len()
    &&& forall|w: int|
        0 <= w < ranges.words@.len() ==> match #[trigger] ranges.words@[w] {
            Some(b) => named[w].range == Some(b) && named[w].digits@.len() <= ranges.digits@.len()
                && named[w].digits@ == ranges.digits@.take(named[w].digits@.len() as int),
            None => true,
        }
}

/// Growing twice is growing.
pub proof fn lemma_grown(a: EntryTable, b: EntryTable, c: EntryTable)
    requires
        grown(a, b) && grown(b, c),
    ensures
        grown(a, c),
{
    reveal(begins);
    reveal(grown);
    assert forall|k: int| 0 <= k < a.entries@.len() implies #[trigger] c.entries@[k]
        == a.entries@[k] by {
        assert(b.entries@[k] == a.entries@[k]);
    }
    assert forall|k: int| 0 <= k < a.named@.len() implies #[trigger] c.named@[k] == a.named@[k] by {
        assert(b.named@[k] == a.named@[k]);
    }
}

/// A table that has grown is in order.
pub proof fn lemma_in_order(a: EntryTable, b: EntryTable)
    requires
        grown(a, b),
    ensures
        in_order(b.entries@, b.named@),
{
    reveal(grown);
}

/// A table in order is itself with nothing more.
pub proof fn lemma_grown_self(a: EntryTable)
    requires
        in_order(a.entries@, a.named@),
    ensures
        grown(a, a),
{
    reveal(begins);
    reveal(grown);
}

/// **Elements and forms keep their values in a table that has grown**, in every run of the context
/// with the grown table, which is one of the context before it too.
pub proof fn lemma_then(w: WalkContext, u: WalkContext, s: RunInputs, at: Seq<int>)
    requires
        w.then(u) && u.runs(s, at),
    ensures
        w.runs(s, at),
        forall|x: ElementPlace| w.sees(x) ==> #[trigger] u.has(s, x, at) == w.has(s, x, at),
        forall|p: IndexForm|
            w.sees_one(p) ==> #[trigger] p.value(u.words(s), at) == p.value(w.words(s), at),
{
    reveal(in_run);
    reveal(grown);
    let (a, b, ls) = (w.b, u.b, own_leaves(w.t, s));
    lemma_fitted(a.entries@, b.entries@, a.named@, b.named@, s, ls, at);
    assert forall|p: IndexForm| w.sees_one(p) implies #[trigger] p.value(u.words(s), at) == p.value(
        w.words(s),
        at,
    ) by {
        lemma_place_longer(a.entries@, b.entries@, a.named@, b.named@, s, ls, p, at);
    }
    assert forall|x: ElementPlace| w.sees(x) implies #[trigger] u.has(s, x, at) == w.has(
        s,
        x,
        at,
    ) by {
        lemma_place_longer(a.entries@, b.entries@, a.named@, b.named@, s, ls, x.chip, at);
        lemma_index_longer(a.entries@, b.entries@, a.named@, b.named@, s, ls, x.place, at);
    }
}

/// What was written before is written in a table that has grown.
pub proof fn lemma_then_sees(w: WalkContext, u: WalkContext)
    requires
        w.then(u),
    ensures
        u.ok(),
        forall|p: IndexForm| w.sees_one(p) ==> #[trigger] u.sees_one(p),
        forall|x: ElementPlace| w.sees(x) ==> #[trigger] u.sees(x),
        forall|n: int, x: ElementPlace| w.stands_for(n, x) ==> #[trigger] u.stands_for(n, x),
{
    reveal(all_see);
    reveal(begins);
    reveal(full);
    reveal(sees);
    reveal(grown);
    let (a, b) = (w.b, u.b);
    assert forall|p: IndexForm| w.sees_one(p) implies #[trigger] u.sees_one(p) by {
        assert forall|k: int| 0 <= k < p.words@.len() implies (#[trigger] b.named@[k]).entry
            < b.entries@.len() by {
            assert(b.named@[k] == a.named@[k]);
        }
    }
    assert forall|x: ElementPlace| w.sees(x) implies #[trigger] u.sees(x) by {
        assert forall|d: int| 0 <= d < x.place.len() implies sees(
            #[trigger] x.place[d],
            b.named@,
            b.entries@.len() as int,
        ) by {
            assert(w.sees_one(x.place[d]));
            assert(u.sees_one(x.place[d]));
        }
    }
    assert forall|n: int, x: ElementPlace| w.stands_for(n, x) implies #[trigger] u.stands_for(
        n,
        x,
    ) by {
        assert forall|s: RunInputs, at: Seq<int>| #[trigger] u.runs(s, at) implies u.parts(s)(n, at)
            == u.has(s, x, at) by {
            lemma_then(w, u, s, at);
            let ls = own_leaves(w.t, s);
            lemma_longer(a.entries@, b.entries@, a.named@, b.named@, s, ls, n, at);
        }
    }
}

/// The known ranges stay known.
pub proof fn lemma_knows_grown(ranges: KnownRanges, a: EntryTable, b: EntryTable)
    requires
        knows(ranges, a.named@) && grown(a, b),
    ensures
        knows(ranges, b.named@),
{
    reveal(begins);
    reveal(knows);
    reveal(grown);
    assert forall|w: int| 0 <= w < ranges.words@.len() implies match #[trigger] ranges.words@[w] {
        Some(x) => b.named@[w].range == Some(x) && b.named@[w].digits@.len() <= ranges.digits@.len()
            && b.named@[w].digits@ == ranges.digits@.take(b.named@[w].digits@.len() as int),
        None => true,
    } by {
        assert(b.named@[w] == a.named@[w]);
    }
}

// ---------------------------------------------------------------- Words, and the digits of a sum
/// A word at more digits than it has is the word at its own.
proof fn lemma_word_at(w: WalkContext, s: RunInputs, k: int, at: Seq<int>, more: Seq<int>)
    requires
        w.ok() && 0 <= k < w.b.named@.len(),
        w.b.named@[k].digits@.len() <= at.len() <= more.len(),
        more.take(at.len() as int) == at,
    ensures
        w.words(s)(k, more) == w.words(s)(k, at),
{
    reveal(in_order);
    reveal(words_of);
    let (all, named, ls) = (w.b.entries@, w.b.named@, own_leaves(w.t, s));
    let d = named[k].digits@.len() as int;
    lemma_word(all, named, s, ls, all.len() as int, k, at);
    lemma_word(all, named, s, ls, all.len() as int, k, more);
    assert(more.take(d) =~= at.take(d)) by {
        assert forall|i: int| 0 <= i < d implies more[i] == at[i] by {
            assert(more.take(at.len() as int)[i] == more[i]);
        }
    }
}

/// **The known ranges hold in every run of the table** (`in_run`), which has each word in its
/// range, as the functions on places ask it.
pub proof fn lemma_within(
    t: ProgramText,
    table: EntryTable,
    ranges: KnownRanges,
    s: RunInputs,
    at: Seq<int>,
)
    requires
        in_order(table.entries@, table.named@) && knows(ranges, table.named@),
        in_run(t, table.entries@, table.named@, ranges.digits@, s, at),
    ensures
        within(ranges, words_of(table.entries@, table.named@, s, own_leaves(t, s)), at),
{
    reveal(in_digits);
    reveal(in_order);
    reveal(in_run);
    reveal(within);
    reveal(words_fit);
    reveal(words_of);
    reveal(knows);
    let (all, named, leaves) = (table.entries@, table.named@, own_leaves(t, s));
    let words = words_of(all, named, s, leaves);
    assert forall|w: int| 0 <= w < ranges.words@.len() implies match #[trigger] ranges.words@[w] {
        Some(b) => b.0 <= words(w, at) <= b.1,
        None => true,
    } by {
        if let Some(b) = ranges.words@[w] {
            let d = named[w].digits@.len() as int;
            let own = at.take(d);
            assert(near(own, at)) by {
                reveal(near);
            }
            assert(in_digits(named[w].digits@, own)) by {
                assert forall|i: int| 0 <= i < own.len() implies 0 <= #[trigger] own[i]
                    < named[w].digits@[i] by {
                    assert(named[w].digits@[i] == ranges.digits@.take(d)[i]);
                    assert(own[i] == at[i]);
                }
            }
            lemma_word(all, named, s, leaves, all.len() as int, w, at);
            assert(is_word(named[w], worth(all, named, s, leaves, named[w].entry as int, own)));
            reveal(is_word);
            reveal(whole_of);
        }
    }
}

/// The form has no factor behind its first `depth` digits, and its words are read at those alone.
#[verifier::opaque]
pub open spec fn is_still(p: IndexForm, named: Seq<NamedWord>, depth: int) -> bool {
    &&& p.steps@.len() <= depth && p.words@.len() <= named.len()
    &&& forall|w: int|
        0 <= w < p.words@.len() && #[trigger] p.words@[w] != 0 ==> named[w].digits@.len() <= depth
}

/// The same for the chip and the index of an element.
#[verifier::opaque]
pub open spec fn all_still(x: ElementPlace, named: Seq<NamedWord>, depth: int) -> bool {
    &&& is_still(x.chip, named, depth)
    &&& forall|d: int| 0 <= d < x.place.len() ==> is_still(#[trigger] x.place[d], named, depth)
}

proof fn lemma_still(w: WalkContext, s: RunInputs, p: IndexForm, at: Seq<int>, k: Seq<int>)
    requires
        w.ok() && is_still(p, w.b.named@, at.len() as int),
    ensures
        p.value(w.words(s), at + k) == p.value(w.words(s), at),
{
    reveal(IndexForm::value);
    reveal(crate::places::digits_at);
    reveal(crate::places::nth);
    reveal(crate::places::words_at);
    reveal(is_still);
    let (words, more) = (w.words(s), at + k);
    assert(more.take(at.len() as int) =~= at);
    let (f, g) = (crate::places::digits_at(more), crate::places::digits_at(at));
    crate::places::lemma_longer(p.steps@, f, at.len(), more.len());
    assert forall|i: int| 0 <= i < at.len() implies #[trigger] f(i) == g(i) by {
        assert(more[i] == at[i]);
    }
    lemma_dot_alike(p.steps@, f, g, at.len());
    let (x, y) = (crate::places::words_at(words, more), crate::places::words_at(words, at));
    assert forall|i: int|
        0 <= i < p.words@.len() && crate::places::nth(p.words@, i) != 0 implies #[trigger] x(i)
        == y(i) by {
        assert(p.words@[i] != 0);
        lemma_word_at(w, s, i, at, more);
    }
    lemma_dot_alike(p.words@, x, y, p.words@.len());
}

/// **Then its numbers are the same with any digits behind those**, as inside a sum.
pub proof fn lemma_all_still(
    w: WalkContext,
    s: RunInputs,
    x: ElementPlace,
    at: Seq<int>,
    k: Seq<int>,
)
    requires
        w.ok() && all_still(x, w.b.named@, at.len() as int),
    ensures
        x.chip.value(w.words(s), at + k) == x.chip.value(w.words(s), at),
        values(x.place, w.words(s), at + k) == values(x.place, w.words(s), at),
{
    reveal(values);
    reveal(all_still);
    let words = w.words(s);
    lemma_still(w, s, x.chip, at, k);
    assert forall|d: int| 0 <= d < x.place.len() implies values(x.place, words, at + k)[d]
        == values(x.place, words, at)[d] by {
        lemma_still(w, s, x.place[d], at, k);
    }
    assert(values(x.place, words, at + k) =~= values(x.place, words, at));
}

/// It is so in a table that has grown too.
pub proof fn lemma_still_grown(x: ElementPlace, a: EntryTable, b: EntryTable, depth: int)
    requires
        all_still(x, a.named@, depth) && grown(a, b),
    ensures
        all_still(x, b.named@, depth),
{
    reveal(begins);
    reveal(all_still);
    reveal(is_still);
    reveal(grown);
    assert forall|p: IndexForm| is_still(p, a.named@, depth) implies #[trigger] is_still(
        p,
        b.named@,
        depth,
    ) by {
        assert forall|w: int|
            0 <= w < p.words@.len() && #[trigger] p.words@[w] != 0 implies b.named@[w].digits@.len()
            <= depth by {
            assert(b.named@[w] == a.named@[w]);
        }
    }
}

// ---------------------------------------------------------------- Keeping an entry
/// If one of two equal entries has its parts and words before number `n`, the other has.
proof fn lemma_sees_alike(a: TableEntry, b: TableEntry, named: Seq<NamedWord>, n: int)
    requires
        entry_alike(a, b) || entry_alike(b, a),
        entry_sees(a, named, n),
    ensures
        entry_sees(b, named, n),
{
    reveal(all_see);
    reveal(entry_alike);
    reveal(entry_sees);
    reveal(parts_stand);
    reveal(place_alike);
    reveal(places_alike);
    reveal(sees);
    reveal(what_alike);
    assert forall|d: int| 0 <= d < b.place@.len() implies sees(
        #[trigger] b.place@[d],
        named,
        n,
    ) by {
        assert(place_alike(a.place@[d], b.place@[d]) || place_alike(b.place@[d], a.place@[d]));
        assert(sees(a.place@[d], named, n));
    }
}

/// The value of a kept entry in the new table is the one it has over the old table.
proof fn lemma_kept_worth(
    w: WalkContext,
    u: WalkContext,
    e: TableEntry,
    n: int,
    s: RunInputs,
    at: Seq<int>,
)
    requires
        w.then(u) && u.b.named@ == w.b.named@ && w.says(e) && u.runs(s, at),
        0 <= n < u.b.entries@.len() && n <= w.b.entries@.len() && entry_alike(u.b.entries@[n], e),
        entry_sees(e, w.b.named@, w.b.entries@.len() as int),
    ensures
        u.parts(s)(n, at) == u.has(s, of_entry(e), at),
{
    reveal(entry_sees);
    reveal(full);
    reveal(in_order);
    reveal(of_entry);
    reveal(spot);
    reveal(words_of);
    reveal(grown);
    lemma_then(w, u, s, at);
    let (all, was, named, ls) = (u.b.entries@, w.b.entries@, u.b.named@, own_leaves(u.t, s));
    lemma_worth(all, named, s, ls, n, at);
    let (f, g) = (parts_before(all, named, s, ls, n), w.parts(s));
    let (v, x) = (words_before(all, named, s, ls, n), w.words(s));
    lemma_alike(all[n], e, s, f, v, ls, at);
    lemma_sees_alike(all[n], e, named, n);
    assert forall|k: int, j: Seq<int>| 0 <= k < n implies #[trigger] f(k, j) == g(k, j) by {
        lemma_part(all, named, s, ls, n, k, j);
        lemma_longer(was, all, named, named, s, ls, k, j);
    }
    lemma_parts_alike(s, e, f, g, v, ls, n, at);
    assert forall|i: int| 0 <= i < named.len() && named[i].entry < n implies #[trigger] v(i, at)
        == x(i, at) by {
        let j = at.take(named[i].digits@.len() as int);
        lemma_word(all, named, s, ls, n, i, at);
        lemma_word(was, named, s, ls, was.len() as int, i, at);
        lemma_longer(was, all, named, named, s, ls, named[i].entry as int, j);
    }
    lemma_entry_alike(s, e, g, v, x, ls, named, n, at);
    assert(w.sees(of_entry(e)));
}

/// The steps of `keep`: `now` is the table `was` after `kept` put `e` into it, as its entry `n`.
proof fn lemma_keep(
    t: ProgramText,
    (was, now): (EntryTable, EntryTable),
    digits: Seq<u64>,
    e: TableEntry,
    n: int,
)
    requires
        in_order(was.entries@, was.named@) && now.named@ == was.named@,
        entry_sees(e, was.named@, was.entries@.len() as int) && asked(t, was, digits).says(e),
        was.entries@.is_prefix_of(now.entries@) && now.entries@.len() <= was.entries@.len() + 1,
        0 <= n < now.entries@.len() && entry_alike(now.entries@[n], e),
        now.entries@.len() > was.entries@.len() ==> n == was.entries@.len(),
    ensures
        grown(was, now) && asked(t, now, digits).stands_for(n, of_entry(e)),
{
    reveal(asked);
    reveal(begins);
    reveal(entry_sees);
    reveal(in_order);
    reveal(of_entry);
    reveal(spot);
    let (a, b) = (was.entries@, now.entries@);
    assert forall|k: int| 0 <= k < a.len() implies #[trigger] b[k] == a[k] by {
        assert(b.subrange(0, a.len() as int)[k] == b[k]);
    }
    assert(grown(was, now)) by {
        reveal(grown);
        assert forall|k: int| 0 <= k < b.len() implies entry_sees(
            #[trigger] b[k],
            now.named@,
            k,
        ) by {
            if k < a.len() {
                assert(entry_sees(a[k], was.named@, k));
            } else {
                lemma_sees_alike(e, b[k], now.named@, k);
            }
        }
        assert forall|w: int| 0 <= w < now.named@.len() implies (#[trigger] now.named@[w]).entry
            < b.len() by {
            assert(was.named@[w].entry < a.len());
        }
    }
    let (w, u) = (asked(t, was, digits), asked(t, now, digits));
    lemma_then_sees(w, u);
    assert(w.sees(of_entry(e)));
    assert forall|s: RunInputs, at: Seq<int>| #[trigger] u.runs(s, at) implies u.parts(s)(n, at)
        == u.has(s, of_entry(e), at) by {
        lemma_kept_worth(w, u, e, n, s, at);
    }
}

/// **Writes an entry into the table, or finds an equal one.** The entry that it gives has the value
/// of the element that the new one was made for, in every run of the context (`stands_for`).
pub fn keep(
    Ghost(t): Ghost<ProgramText>,
    table: &mut EntryTable,
    Ghost(digits): Ghost<Seq<u64>>,
    e: TableEntry,
) -> (n: usize)
    requires
        in_order(old(table).entries@, old(table).named@),
        entry_sees(e, old(table).named@, old(table).entries@.len() as int),
        asked(t, *old(table), digits).says(e),
    ensures
        grown(*old(table), *final(table)),
        asked(t, *final(table), digits).stands_for(n as int, of_entry(e)),
{
    let ghost was = *table;
    let n = kept(&mut table.entries, e);
    proof {
        lemma_keep(t, (was, *table), digits, e, n as int);
    }
    n
}

// ---------------------------------------------------------------- Checks that run
/// The same index again.
pub fn copied_all(ps: &[IndexForm]) -> (r: Vec<IndexForm>)
    ensures
        places_alike(r@, ps@),
{
    reveal(places_alike);
    let mut out: Vec<IndexForm> = Vec::new();
    while out.len() < ps.len()
        invariant
            out.len() <= ps.len(),
            forall|d: int| 0 <= d < out.len() ==> place_alike(#[trigger] out@[d], ps@[d]),
        decreases ps.len() - out.len(),
    {
        reveal(place_alike);
        out.push(copied(&ps[out.len()]));
    }
    out
}

/// Whether every word of the form is a word of the table.
pub fn is_seen(p: &IndexForm, table: &EntryTable) -> (r: bool)
    requires
        in_order(table.entries@, table.named@),
    ensures
        r ==> sees(*p, table.named@, table.entries@.len() as int),
{
    reveal(in_order);
    reveal(sees);
    p.words.len() <= table.named.len()
}

/// The same for an index.
pub fn are_seen(ps: &[IndexForm], table: &EntryTable) -> (r: bool)
    requires
        in_order(table.entries@, table.named@),
    ensures
        r ==> all_see(ps@, table.named@, table.entries@.len() as int),
{
    reveal(all_see);
    let mut d = 0;
    while d < ps.len()
        invariant
            d <= ps.len() && in_order(table.entries@, table.named@),
            forall|k: int|
                0 <= k < d ==> sees(#[trigger] ps@[k], table.named@, table.entries@.len() as int),
        decreases ps.len() - d,
    {
        if !is_seen(&ps[d], table) {
            return false;
        }
        d += 1;
    }
    true
}

/// Whether the form stays what it is behind the first `depth` digits (`is_still`).
pub fn stays(p: &IndexForm, table: &EntryTable, depth: usize) -> (r: bool)
    ensures
        r ==> is_still(*p, table.named@, depth as int),
{
    reveal(is_still);
    if p.steps.len() > depth || p.words.len() > table.named.len() {
        return false;
    }
    let mut w = 0;
    while w < p.words.len()
        invariant
            w <= p.words.len() <= table.named.len(),
            forall|k: int|
                0 <= k < w && #[trigger] p.words@[k] != 0 ==> table.named@[k].digits@.len()
                    <= depth,
        decreases p.words.len() - w,
    {
        if p.words[w] != 0 && table.named[w].digits.len() > depth {
            return false;
        }
        w += 1;
    }
    true
}

/// The same for an index.
pub fn all_stay(ps: &[IndexForm], table: &EntryTable, depth: usize) -> (r: bool)
    ensures
        r ==> forall|d: int|
            0 <= d < ps.len() ==> is_still(#[trigger] ps@[d], table.named@, depth as int),
{
    let mut d = 0;
    while d < ps.len()
        invariant
            d <= ps.len(),
            forall|k: int| 0 <= k < d ==> is_still(#[trigger] ps@[k], table.named@, depth as int),
        decreases ps.len() - d,
    {
        if !stays(&ps[d], table, depth) {
            return false;
        }
        d += 1;
    }
    true
}

/// The lengths of these dimensions of a shape; none if one of them is not there.
pub fn lengths_there(shape: &[u64], dims: &[u64]) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(out) ==> out@ == lengths_of(shape@, dims@),
{
    reveal(lengths_of);
    let mut out: Vec<u64> = Vec::new();
    while out.len() < dims.len()
        invariant
            out.len() <= dims.len(),
            forall|p: int| 0 <= p < out.len() ==> #[trigger] out@[p] == shape@[dims@[p] as int],
        decreases dims.len() - out.len(),
    {
        let d = dims[out.len()];
        if d >= shape.len() as u64 {
            return None;
        }
        out.push(shape[d as usize]);
    }
    assert(out@ =~= lengths_of(shape@, dims@));
    Some(out)
}

/// **Adds the digits of a sum**: the ranges with the new digits behind the others, and the place in
/// the summed dimensions as forms of them.
pub fn opened(ranges: &KnownRanges, sizes: &[u64]) -> (r: (KnownRanges, Vec<IndexForm>))
    requires
        ranges.digits.len() + sizes.len() < usize::MAX,
    ensures
        r.0.digits@ == ranges.digits@ + sizes@ && r.0.words@ == ranges.words@,
        r.1.len() == sizes.len(),
        forall|words: WordValues, at: Seq<int>, k: Seq<int>|
            at.len() == ranges.digits.len() && k.len() == sizes.len() ==> #[trigger] values(
                r.1@,
                words,
                at + k,
            ) == k,
{
    reveal(values);
    let mut digits: Vec<u64> = Vec::new();
    let mut words: Vec<Option<(i64, i64)>> = Vec::new();
    let mut bound: Vec<IndexForm> = Vec::new();
    while digits.len() < ranges.digits.len()
        invariant
            digits.len() <= ranges.digits.len(),
            forall|i: int| 0 <= i < digits.len() ==> digits@[i] == ranges.digits@[i],
        decreases ranges.digits.len() - digits.len(),
    {
        digits.push(ranges.digits[digits.len()]);
    }
    while bound.len() < sizes.len()
        invariant
            ranges.digits.len() + sizes.len() < usize::MAX,
            bound.len() <= sizes.len() && digits.len() == ranges.digits.len() + bound.len(),
            forall|i: int| 0 <= i < ranges.digits.len() ==> digits@[i] == ranges.digits@[i],
            forall|i: int| 0 <= i < bound.len() ==> digits@[ranges.digits.len() + i] == sizes@[i],
            forall|i: int, w: WordValues, at: Seq<int>|
                0 <= i < bound.len() && ranges.digits.len() + i < at.len()
                    ==> #[trigger] bound@[i].value(w, at) == at[ranges.digits.len() + i],
        decreases sizes.len() - bound.len(),
    {
        let j = bound.len();
        bound.push(digit(digits.len()));
        digits.push(sizes[j]);
    }
    while words.len() < ranges.words.len()
        invariant
            words.len() <= ranges.words.len(),
            forall|i: int| 0 <= i < words.len() ==> words@[i] == ranges.words@[i],
        decreases ranges.words.len() - words.len(),
    {
        words.push(ranges.words[words.len()]);
    }
    assert(digits@ =~= ranges.digits@ + sizes@);
    assert(words@ =~= ranges.words@);
    proof {
        assert forall|w: WordValues, at: Seq<int>, k: Seq<int>|
            at.len() == ranges.digits.len() && k.len() == sizes.len() implies #[trigger] values(
            bound@,
            w,
            at + k,
        ) == k by {
            assert(values(bound@, w, at + k) =~= k);
        }
    }
    (KnownRanges { digits, words }, bound)
}

/// The known ranges stay known with the new digits.
pub proof fn lemma_opened_knows(
    ranges: KnownRanges,
    inner: KnownRanges,
    sizes: Seq<u64>,
    named: Seq<NamedWord>,
)
    requires
        knows(ranges, named),
        inner.digits@ == ranges.digits@ + sizes && inner.words@ == ranges.words@,
    ensures
        knows(inner, named),
{
    reveal(knows);
    assert forall|w: int| 0 <= w < inner.words@.len() implies match #[trigger] inner.words@[w] {
        Some(b) => named[w].range == Some(b) && named[w].digits@.len() <= inner.digits@.len()
            && named[w].digits@ == inner.digits@.take(named[w].digits@.len() as int),
        None => true,
    } by {
        if let Some(b) = ranges.words@[w] {
            let d = named[w].digits@.len() as int;
            assert(inner.digits@.take(d) =~= ranges.digits@.take(d));
        }
    }
}

/// A run at the digits outside is one at each place inside the sum.
pub proof fn lemma_opened_runs(
    w: WalkContext,
    u: WalkContext,
    sizes: Seq<u64>,
    s: RunInputs,
    at: Seq<int>,
    k: Seq<int>,
)
    requires
        u.t == w.t && u.b == w.b && u.digits == w.digits + sizes,
        w.runs(s, at) && inside(sizes, k),
    ensures
        u.runs(s, at + k) && at.len() == w.digits.len() && k.len() == sizes.len(),
{
    reveal(in_digits);
    reveal(in_run);
    reveal(inside);
    let (all, more) = (u.digits, at + k);
    assert forall|i: int| 0 <= i < more.len() implies 0 <= #[trigger] more[i] < all[i] by {
        if i < at.len() {
            assert(more[i] == at[i]);
        } else {
            assert(more[i] == k[i - at.len()]);
        }
    }
    assert(near(more, at)) by {
        reveal(near);
    }
    lemma_run_further(w.t, w.b, w.digits, all, s, at, more);
}

/// **A run at some digits is a run at any digits in their ranges that agree with those.**
pub proof fn lemma_run_further(
    t: ProgramText,
    table: EntryTable,
    digits: Seq<u64>,
    more: Seq<u64>,
    s: RunInputs,
    at: Seq<int>,
    a: Seq<int>,
)
    requires
        in_run(t, table.entries@, table.named@, digits, s, at),
        in_digits(more, a) && near(a, at) && at.len() <= a.len(),
    ensures
        in_run(t, table.entries@, table.named@, more, s, a),
{
    reveal(in_run);
    reveal(words_fit);
    let (all, named, ls) = (table.entries@, table.named@, own_leaves(t, s));
    assert forall|w: int, b: Seq<int>|
        0 <= w < named.len() && in_digits(named[w].digits@, b) && near(b, a) implies is_word(
        named[w],
        #[trigger] worth(all, named, s, ls, named[w].entry as int, b),
    ) by {
        assert(near(b, at)) by {
            reveal(near);
            assert forall|i: int| 0 <= i < b.len() && i < at.len() implies #[trigger] b[i]
                == at[i] by {
                assert(a[i] == at[i]);
            }
        }
    }
}

// ---------------------------------------------------------------- One line back
/// The two elements have one value in every run on the program's number of chips, for any values of
/// the digits and the words in the known ranges.
#[verifier::opaque]
pub open spec fn is_back(
    t: ProgramText,
    ranges: KnownRanges,
    x: ElementPlace,
    y: ElementPlace,
) -> bool {
    forall|s: RunInputs, words: WordValues, at: Seq<int>|
        #![trigger within(ranges, words, at), x.value(t, s, words, at)]
        s.chips == t.chips && within(ranges, words, at) ==> x.value(t, s, words, at) == y.value(
            t,
            s,
            words,
            at,
        )
}

/// Where an element of a move comes from.
pub struct MovedFrom {
    /// The number of the operand.
    pub x: usize,
    /// The chip that the element is on.
    pub chip: IndexForm,
    /// Its index in the operand.
    pub place: Vec<IndexForm>,
}

/// The line moves the elements of value `x`.
#[verifier::opaque]
spec fn moves_from(line: Line, x: usize) -> bool {
    match line {
        Line::Reshape(y) | Line::Barrier(y) => x == y,
        Line::Transpose { x: y, .. } | Line::Broadcast { x: y, .. } => x == y,
        Line::Slice { x: y, .. } => x == y,
        Line::AllGather { x: y, .. } | Line::AllToAll { x: y, .. } => x == y,
        _ => false,
    }
}

/// The chip and the index `to` are those that the definition of the line `v` names for the element
/// at `from`, wherever the ranges hold.
#[verifier::opaque]
spec fn is_moved(
    t: ProgramText,
    (v, x): (int, int),
    ranges: KnownRanges,
    from: (IndexForm, Seq<IndexForm>),
    to: (IndexForm, Seq<IndexForm>),
) -> bool {
    let (own, of) = (t.values@[v].shape@, t.values@[x].shape@);
    forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) ==> {
            let (c, i) = (from.0.value(words, at), values(from.1, words, at));
            let (d, j) = (to.0.value(words, at), values(to.1, words, at));
            match t.values@[v].line {
                Line::Reshape(_) => d == c && j == reshaped(of, own, i),
                Line::Barrier(_) => d == c && j == i,
                Line::Transpose { from, .. } => d == c && j == transposed(from@, i),
                Line::Broadcast { to, .. } => d == c && j == stretched(of, to@, i),
                Line::Slice { starts, .. } => d == c && j == moved(starts@, i),
                Line::AllGather { dim, .. } => {
                    let (k, n) = (dim as int, of[dim as int] as int);
                    d == i[k] / n && j == i.update(k, i[k] % n)
                },
                Line::AllToAll { concat, split, .. } => {
                    let (a, b) = (concat as int, split as int);
                    let (part, piece) = (
                        own[a] as int / t.chips as int,
                        of[b] as int / t.chips as int,
                    );
                    let k = i.update(a, i[a] % part);
                    d == i[a] / part && j == k.update(b, k[b] + c * piece)
                },
                _ => false,
            }
        }
}

/// **Then the one element is the other**, by the lemma of the line.
proof fn lemma_moved(
    t: ProgramText,
    (v, x): (int, usize),
    ranges: KnownRanges,
    from: (IndexForm, Seq<IndexForm>),
    to: (IndexForm, Seq<IndexForm>),
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && moves_from(t.values@[v].line, x),
        t.values@[x as int].element == t.values@[v].element,
        is_moved(t, (v, x as int), ranges, from, to),
    ensures
        is_back(t, ranges, spot(v, from.0, from.1), spot(x as int, to.0, to.1)),
{
    reveal(is_back);
    reveal(is_moved);
    reveal(moves_from);
    reveal(spot);
    let (a, b) = (spot(v, from.0, from.1), spot(x as int, to.0, to.1));
    let (own, of) = (t.values@[v], t.values@[x as int]);
    assert forall|s: RunInputs, words: WordValues, at: Seq<int>|
        #![trigger within(ranges, words, at), a.value(t, s, words, at)]
        s.chips == t.chips && within(ranges, words, at) implies a.value(t, s, words, at) == b.value(
        t,
        s,
        words,
        at,
    ) by {
        let (c, i) = (from.0.value(words, at), values(from.1, words, at));
        match own.line {
            Line::Reshape(_) => lemma_reshape(t, s, v, x, c, i),
            Line::Barrier(_) => lemma_barrier(t, s, v, x, c, i),
            Line::Transpose { from: perm, .. } => lemma_transpose(t, s, v, x, perm, c, i),
            Line::Broadcast { to, .. } => lemma_broadcast(t, s, v, x, to, c, i),
            Line::Slice { starts, .. } => lemma_slice(t, s, v, x, starts, c, i),
            Line::AllGather { dim, .. } => lemma_all_gather(t, s, v, x, dim, c, i),
            Line::AllToAll { concat, split, .. } => {
                let part = own.shape@[concat as int] as int / (s.chips as int);
                let piece = of.shape@[split as int] as int / (s.chips as int);
                lemma_all_to_all(t, s, v, x, concat, split, (part, piece), c, i);
            },
            _ => {},
        }
    }
}

/// No answer is a refusal.
pub fn refuse<A>(a: Option<A>) -> (r: Result<A, DigitNeed>)
    ensures
        r matches Ok(x) ==> a == Some(x),
{
    match a {
        Some(x) => Ok(x),
        None => Err(DigitNeed::Refused),
    }
}

/// **One step back through a line that moves elements**: the operand's element that it is, in every
/// run. `Ok(None)` if the line is none of these.
pub fn step_back(
    t: &ProgramText,
    v: usize,
    chip: &IndexForm,
    place: &[IndexForm],
    ranges: &KnownRanges,
) -> (r: Result<Option<MovedFrom>, DigitNeed>)
    requires
        ordered(*t) && v < t.values@.len() && place@.len() == t.values@[v as int].shape@.len(),
    ensures
        r matches Ok(Some(b)) ==> b.x < v && is_back(
            *t,
            *ranges,
            spot(v as int, *chip, place@),
            spot(b.x as int, b.chip, b.place@),
        ),
{
    reveal(moves_from);
    proof {
        lemma_before(*t, v as int);
    }
    let own = &t.values[v];
    let x = match &own.line {
        Line::Reshape(x) | Line::Barrier(x) => *x,
        Line::Transpose { x, .. } | Line::Broadcast { x, .. } | Line::Slice { x, .. } => *x,
        Line::AllGather { x, .. } | Line::AllToAll { x, .. } => *x,
        Line::Concatenate { .. } => {
            return joined_back(t, v, chip, place, ranges);
        },
        _ => {
            return Ok(None);
        },
    };
    if t.values[x].element != own.element {
        return Err(DigitNeed::Refused);
    }
    let (there, out) = if let Line::AllGather { .. }
    | Line::AllToAll { .. } = &own.line {
        sent_from(t, v, x, chip, place, ranges)?
    } else {
        moved_from(t, v, x, chip, place, ranges)?
    };
    proof {
        lemma_moved(*t, (v as int, x), *ranges, (*chip, place@), (there, out@));
    }
    Ok(Some(MovedFrom { x, chip: there, place: out }))
}

/// The chip and the index in the operand, for a line that moves elements on their own chip.
fn moved_from(
    t: &ProgramText,
    v: usize,
    x: usize,
    chip: &IndexForm,
    place: &[IndexForm],
    ranges: &KnownRanges,
) -> (r: Result<(IndexForm, Vec<IndexForm>), DigitNeed>)
    requires
        x < v < t.values@.len() && place@.len() == t.values@[v as int].shape@.len(),
    ensures
        r matches Ok(b) ==> is_moved(
            *t,
            (v as int, x as int),
            *ranges,
            (*chip, place@),
            (b.0, b.1@),
        ),
{
    reveal(is_moved);
    let (own, from) = (&t.values[v], &t.values[x]);
    let out = match &own.line {
        Line::Reshape(_) => through_reshape(&from.shape, &own.shape, place, ranges)?,
        Line::Barrier(_) => copied_index(place),
        Line::Transpose { from: perm, .. } => refuse(through_transpose(perm, place))?,
        Line::Broadcast { to, .. } => {
            if from.shape.len() != to.len() {
                return Err(DigitNeed::Refused);
            }
            refuse(through_broadcast(&from.shape, to, place))?
        },
        Line::Slice { starts, .. } => {
            if place.len() != starts.len() {
                return Err(DigitNeed::Refused);
            }
            refuse(through_slice(starts, place))?
        },
        _ => {
            return Err(DigitNeed::Refused);
        },
    };
    Ok((copied(chip), out))
}

/// Its operand is the one that the place along `dim` falls into.
proof fn lemma_joined(
    t: ProgramText,
    v: int,
    ranges: KnownRanges,
    sizes: Seq<u64>,
    from: (IndexForm, Seq<IndexForm>),
    (k, to): (int, (IndexForm, Seq<IndexForm>)),
)
    requires
        ordered(t) && 0 <= v < t.values@.len(),
        t.values@[v].line matches Line::Concatenate { xs, dim } && {
            &&& 0 <= k < xs@.len() == sizes.len() && dim < from.1.len()
            &&& t.values@[xs@[k] as int].element == t.values@[v].element
            &&& forall|j: int|
                0 <= j < xs@.len() ==> #[trigger] sizes[j]
                    == t.values@[xs@[j] as int].shape@[dim as int]
            &&& forall|words: WordValues, at: Seq<int>| #[trigger]
                within(ranges, words, at) ==> {
                    let i = values(from.1, words, at);
                    let there = part_of(lengths(sizes), i[dim as int]);
                    &&& there.0 == k && to.0.value(words, at) == from.0.value(words, at)
                    &&& values(to.1, words, at) == i.update(dim as int, there.1)
                }
        },
    ensures
        t.values@[v].line matches Line::Concatenate { xs, .. } && xs@[k] < v && is_back(
            t,
            ranges,
            spot(v, from.0, from.1),
            spot(xs@[k] as int, to.0, to.1),
        ),
{
    reveal(is_back);
    reveal(lengths);
    reveal(spot);
    lemma_before(t, v);
    if let Line::Concatenate { xs, dim } = t.values@[v].line {
        let all = lengths(sizes);
        let (a, b) = (spot(v, from.0, from.1), spot(xs@[k] as int, to.0, to.1));
        assert forall|s: RunInputs, words: WordValues, at: Seq<int>|
            #![trigger within(ranges, words, at), a.value(t, s, words, at)]
            s.chips == t.chips && within(ranges, words, at) implies a.value(t, s, words, at)
            == b.value(t, s, words, at) by {
            let (c, i) = (from.0.value(words, at), values(from.1, words, at));
            lemma_concatenate(t, s, v, xs, dim, all, c, i);
        }
    }
}

/// The step back through a concatenation.
fn joined_back(
    t: &ProgramText,
    v: usize,
    chip: &IndexForm,
    place: &[IndexForm],
    ranges: &KnownRanges,
) -> (r: Result<Option<MovedFrom>, DigitNeed>)
    requires
        ordered(*t) && v < t.values@.len() && t.values@[v as int].line is Concatenate,
    ensures
        r matches Ok(Some(b)) ==> b.x < v && is_back(
            *t,
            *ranges,
            spot(v as int, *chip, place@),
            spot(b.x as int, b.chip, b.place@),
        ),
{
    proof {
        lemma_before(*t, v as int);
    }
    let own = &t.values[v];
    let (xs, dim) = match &own.line {
        Line::Concatenate { xs, dim } => (xs, *dim),
        _ => {
            return Err(DigitNeed::Refused);
        },
    };
    let mut sizes: Vec<u64> = Vec::new();
    while sizes.len() < xs.len()
        invariant
            sizes.len() <= xs.len() && v < t.values@.len(),
            forall|k: int| 0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
            forall|k: int|
                0 <= k < sizes.len() ==> #[trigger] sizes@[k]
                    == t.values@[xs@[k] as int].shape@[dim as int],
        decreases xs.len() - sizes.len(),
    {
        let shape = &t.values[xs[sizes.len()]].shape;
        if dim >= shape.len() as u64 {
            return Err(DigitNeed::Refused);
        }
        sizes.push(shape[dim as usize]);
    }
    if dim >= place.len() as u64 {
        return Err(DigitNeed::Refused);
    }
    let (k, out) = through_concatenate(&sizes, dim as usize, place, ranges)?;
    let x = xs[k];
    if t.values[x].element != own.element {
        return Err(DigitNeed::Refused);
    }
    let there = copied(chip);
    proof {
        let to = (there, out@);
        lemma_joined(*t, v as int, *ranges, sizes@, (*chip, place@), (k as int, to));
    }
    Ok(Some(MovedFrom { x, chip: there, place: out }))
}

/// The chip, and the index there, that an element comes from in a line that moves elements between
/// the chips.
fn sent_from(
    t: &ProgramText,
    v: usize,
    x: usize,
    chip: &IndexForm,
    place: &[IndexForm],
    ranges: &KnownRanges,
) -> (r: Result<(IndexForm, Vec<IndexForm>), DigitNeed>)
    requires
        x < v < t.values@.len() && place@.len() == t.values@[v as int].shape@.len(),
    ensures
        r matches Ok(b) ==> is_moved(
            *t,
            (v as int, x as int),
            *ranges,
            (*chip, place@),
            (b.0, b.1@),
        ),
{
    reveal(is_moved);
    let (own, from) = (&t.values[v], &t.values[x]);
    match &own.line {
        Line::AllGather { dim, .. } => {
            if *dim >= place.len() as u64 || *dim >= from.shape.len() as u64 {
                return Err(DigitNeed::Refused);
            }
            through_gather(from.shape[*dim as usize], *dim as usize, place, ranges)
        },
        Line::AllToAll { concat, split, .. } => {
            let (n, m) = (place.len() as u64, from.shape.len() as u64);
            if *concat >= n || *split >= n || *split >= m || t.chips == 0 {
                return Err(DigitNeed::Refused);
            }
            let (a, b) = (*concat as usize, *split as usize);
            through_exchange(
                (a, own.shape[a] / t.chips),
                (b, from.shape[b] / t.chips),
                (chip, place),
                ranges,
            )
        },
        _ => Err(DigitNeed::Refused),
    }
}

/// The same for a run of the context.
pub proof fn lemma_back(
    w: WalkContext,
    ranges: KnownRanges,
    x: ElementPlace,
    y: ElementPlace,
    s: RunInputs,
    at: Seq<int>,
)
    requires
        w.ok() && knows(ranges, w.b.named@) && ranges.digits@ == w.digits,
        is_back(w.t, ranges, x, y) && w.runs(s, at),
    ensures
        w.has(s, x, at) == w.has(s, y, at),
{
    reveal(in_run);
    reveal(is_back);
    lemma_within(w.t, w.b, ranges, s, at);
    assert(within(ranges, w.words(s), at));
}

} // verus!
