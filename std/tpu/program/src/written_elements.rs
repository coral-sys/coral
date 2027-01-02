//! **What a walk gives**: the value of a written entry, in a run, is that of the program's element.
#[cfg(verus_keep_ghost)]
use crate::lines::ProgramText;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::places::{in_digits, values, IndexForm, WordValues};
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::value::*;
#[cfg(verus_keep_ghost)]
use crate::walk::*;
#[cfg(verus_keep_ghost)]
use crate::written::*;
#[cfg(verus_keep_ghost)]
use crate::written_out::lemma_entry_gives;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// **If no word was met, the entry has the value of the program's element**, in every run and at
/// every place of the digits. `words` may be any function then, since no form reads it.
pub proof fn lemma_element(
    t: ProgramText,
    table: EntryTable,
    digits: Seq<u64>,
    n: int,
    v: int,
    chip: IndexForm,
    place: Seq<IndexForm>,
    s: RunInputs,
    at: Seq<int>,
    words: WordValues,
)
    requires
        stands_for(t, table, digits, n, v, chip, place) && table.named@.len() == 0,
        s.chips == t.chips && in_digits(digits, at),
    ensures
        worth(table.entries@, table.named@, s, own_leaves(t, s), n, at) == value(
            t.values@,
            t.kernels@,
            s,
            v,
            chip.value(words, at),
            values(place, words, at),
        ),
{
    reveal(all_see);
    reveal(asked);
    reveal(full);
    reveal(in_run);
    reveal(sees);
    reveal(spot);
    reveal(values);
    reveal(words_fit);
    reveal(stands_for);
    let (w, x) = (asked(t, table, digits), spot(v, chip, place));
    lemma_asked_runs(w);
    lemma_asked_table(w);
    let own = w.words(s);
    assert(w.runs(s, at));
    lemma_stands_for(w, n, x, s, at);
    lemma_spot(x, t, s, own, at);
    lemma_place_alike(chip, own, words, at);
    assert forall|d: int| 0 <= d < place.len() implies values(place, own, at)[d] == values(
        place,
        words,
        at,
    )[d] by {
        assert(sees(place[d], table.named@, table.entries@.len() as int));
        lemma_place_alike(place[d], own, words, at);
    }
    assert(values(place, own, at) =~= values(place, words, at));
}

/// **The same with words**, in a run that has each word in its range (`words_fit`, a part of
/// `in_run`).
pub proof fn lemma_element_by_words(
    t: ProgramText,
    table: EntryTable,
    digits: Seq<u64>,
    n: int,
    v: int,
    chip: IndexForm,
    place: Seq<IndexForm>,
    s: RunInputs,
    at: Seq<int>,
)
    requires
        stands_for(t, table, digits, n, v, chip, place),
        in_run(t, table.entries@, table.named@, digits, s, at),
    ensures
        ({
            let (all, named, leaves) = (table.entries@, table.named@, own_leaves(t, s));
            let words = words_of(all, named, s, leaves);
            worth(all, named, s, leaves, n, at) == value(
                t.values@,
                t.kernels@,
                s,
                v,
                chip.value(words, at),
                values(place, words, at),
            )
        }),
{
    reveal(asked);
    reveal(full);
    reveal(spot);
    reveal(stands_for);
    let (w, x) = (asked(t, table, digits), spot(v, chip, place));
    lemma_asked_runs(w);
    lemma_stands_for(w, n, x, s, at);
    lemma_spot(x, t, s, w.words(s), at);
}

/// The value of a leaf, if no word was met: the program's own element at the leaf's place.
pub proof fn lemma_leaf(
    t: ProgramText,
    table: EntryTable,
    n: int,
    s: RunInputs,
    at: Seq<int>,
    words: WordValues,
)
    requires
        in_order(table.entries@, table.named@) && table.named@.len() == 0,
        0 <= n < table.entries@.len() && table.entries@[n].what is Held,
    ensures
        ({
            let e = table.entries@[n];
            worth(table.entries@, table.named@, s, own_leaves(t, s), n, at) == value(
                t.values@,
                t.kernels@,
                s,
                e.value as int,
                e.chip.value(words, at),
                values(e.place@, words, at),
            )
        }),
{
    reveal(all_see);
    reveal(entry_sees);
    reveal(entry_worth);
    reveal(in_order);
    reveal(own_leaves);
    reveal(sees);
    reveal(values);
    let (all, named, leaves, e) = (
        table.entries@,
        table.named@,
        own_leaves(t, s),
        table.entries@[n],
    );
    assert(entry_sees(all[n], named, n));
    let own = words_before(all, named, s, leaves, n);
    lemma_worth(all, named, s, leaves, n, at);
    lemma_place_alike(e.chip, own, words, at);
    assert forall|d: int| 0 <= d < e.place@.len() implies values(e.place@, own, at)[d] == values(
        e.place@,
        words,
        at,
    )[d] by {
        assert(sees(e.place@[d], named, n));
        lemma_place_alike(e.place@[d], own, words, at);
    }
    assert(values(e.place@, own, at) =~= values(e.place@, words, at));
}

/// The value of an entry for the bits of another: those bits, if they are a number of the type.
pub proof fn lemma_bits_worth(t: ProgramText, table: EntryTable, n: int, s: RunInputs, at: Seq<int>)
    requires
        in_order(table.entries@, table.named@) && 0 <= n < table.entries@.len(),
        table.entries@[n].what is Bits && !table.entries@[n].works,
    ensures
        table.entries@[n].what matches EntryOp::Bits(from, k) ==> {
            let (all, named, leaves) = (table.entries@, table.named@, own_leaves(t, s));
            let bits = same_bits(
                s.meaning,
                worth(all, named, s, leaves, k as int, at),
                from,
                all[n].element,
            );
            k < n && (fits(all[n].element, bits) ==> worth(all, named, s, leaves, n, at) == bits)
        },
{
    reveal(entry_sees);
    reveal(exact_of);
    reveal(in_order);
    reveal(parts_stand);
    let (all, named, leaves, e) = (
        table.entries@,
        table.named@,
        own_leaves(t, s),
        table.entries@[n],
    );
    assert(entry_sees(all[n], named, n));
    lemma_worth(all, named, s, leaves, n, at);
    if let EntryOp::Bits(from, k) = e.what {
        let (parts, words) = (
            parts_before(all, named, s, leaves, n),
            words_before(all, named, s, leaves, n),
        );
        lemma_part(all, named, s, leaves, n, k as int, at);
        lemma_entry_gives(s, e, parts, words, leaves, at);
        let bits = same_bits(s.meaning, parts(k as int, at), from, e.element);
        reveal(rounds);
        if fits(e.element, bits) {
            let i = values(e.place@, words, at);
            let enters = enters_of(s.chips, e, parts, at);
            lemma_run_gives(s, e.value as int, i, e.element, false, bits, enters);
        }
    }
}

/// What a number has to be to fit a type.
pub proof fn lemma_fitting(e: Element, n: ElementValue)
    ensures
        is_float(e) ==> fits(e, n) == (n is Real || n is Low || n is High || n is Nan),
        !is_float(e) && fits(e, n) ==> n is Int || n is Held || n is HeldLost,
        !is_float(e) ==> (n matches ElementValue::Int(q) ==> fits(e, n) == in_range(e, q)),
{
    reveal(fits);
    reveal(crate::number::is_of_type);
}

} // verus!
