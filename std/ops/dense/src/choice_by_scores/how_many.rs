//! **A choice has no more truths than it may take** (`lemma_truths_of_a_row`): as many as `chosen`
//! says, or all entries that there are where these are fewer. So a reader that lays out `chosen`
//! places misses none. And a truth is the bit that the word has at its place (`lemma_bit_of_word`).
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::choice_in_parts::{counted::lemma_how_many, dealt::Dealt, taken_cells};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*, power2::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_map_size, set_int_range};

verus! {

// ---------------------------------------------------------------- How many
/// The entries of a text that lists of these words have places for.
// verus-lint: allow(no-new-open-spec): the words of a count, which a reader has to see
pub open spec fn all_entries(w: Seq<nat>) -> int {
    (w[0] * w[3]) as int
}

/// The entries that are taken.
// verus-lint: allow(no-new-open-spec): the words of a count, which a reader has to see
pub open spec fn entries_taken(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Set<int> {
    set_int_range(0, all_entries(w)).filter(|e: int| takes_entry(w, ins, e))
}

/// The entries that there are.
// verus-lint: allow(no-new-open-spec): the words of a count, which a reader has to see
pub open spec fn entries_there(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Set<int> {
    set_int_range(0, all_entries(w)).filter(
        |e: int| has_entry(ins, w[3])(cell_of(w[2], w[0], w[3], e)),
    )
}

/// The entries that satisfy `p` by their cells are as many as the cells that do.
proof fn lemma_by_cells(w: Seq<nat>, p: spec_fn(int) -> bool, entries: Set<int>, cells: Set<int>)
    requires
        w[0] >= 1 && w[2] >= 1 && w[3] as int % w[2] as int == 0,
        forall|e: int| #[trigger]
            entries.contains(e) <==> 0 <= e < all_entries(w) && p(cell_of(w[2], w[0], w[3], e)),
        forall|c: int| #[trigger] cells.contains(c) <==> 0 <= c < all_entries(w) && p(c),
    ensures
        entries.len() == cells.len(),
{
    broadcast use Set::lemma_map_contains;

    let (run, parts, places) = (w[2], w[0], w[3]);
    let lay = Dealt { each: run, parts, runs: (places as int / run as int) as nat };
    let to = |e: int| cell_of(run, parts, places, e);
    lemma_fundamental_div_mod(places as int, run as int);
    lemma_div_pos_is_pos(places as int, run as int);
    lemma_mul_is_commutative(run as int, lay.runs as int);
    assert(lay.wide() == places && lay.long() == parts * places);
    assert((lay.runs * parts) * run == parts * places) by {
        lemma_mul_is_commutative(lay.runs as int, parts as int);
        lemma_mul_is_associative(parts as int, lay.runs as int, run as int);
    }
    assert forall|e: int| 0 <= e < parts * places implies #[trigger] to(e) == lay.flat(e) && 0
        <= to(e) < parts * places && lay.entry(to(e)) == e by {
        lay.lemma_flat(e);
    }
    assert(entries.injective_on(to)) by {
        assert forall|a: int, b: int|
            entries.contains(a) && entries.contains(b) && #[trigger] to(a) == #[trigger] to(
                b,
            ) implies a == b by {
            assert(lay.entry(to(a)) == a && lay.entry(to(b)) == b);
        }
    }
    let images = entries.map(to);
    lemma_map_size(entries, images, to);
    assert(images =~= cells) by {
        assert forall|c: int| images.contains(c) implies cells.contains(c) by {
            let e = choose|e: int| entries.contains(e) && c == to(e);
            assert(entries.contains(e));
        }
        assert forall|c: int| cells.contains(c) implies images.contains(c) by {
            lay.lemma_entry(c);
            let e = lay.entry(c);
            assert(to(e) == c);
            assert(entries.contains(e));
        }
    }
}

/// **The truths of a row are `chosen`, or as many as there are entries where these are fewer.** So
/// they are never more than `chosen`.
pub proof fn lemma_truths_of_a_row(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() == 4 && w[0] >= 1 && w[2] >= 1 && w[3] as int % w[2] as int == 0,
        lists_fit(w, ins),
    ensures
        entries_taken(w, ins).len() == if entries_there(w, ins).len() < w[1] {
            entries_there(w, ins).len()
        } else {
            w[1]
        },
        entries_taken(w, ins).len() <= w[1],
{
    let (t, stands) = (scores_of(ins, w[3]), has_entry(ins, w[3]));
    let n = all_entries(w);
    assert(t.len() == n) by {
        reveal(lists_fit);
        reveal(single);
    }
    lemma_mul_nonnegative(w[0] as int, w[3] as int);
    lemma_int_range(0, n);
    lemma_how_many(t, stands, w[1]);
    let ids = taken_cells(t, stands, w[1]);
    ids.unique_seq_to_set();
    assert forall|c: int| #[trigger]
        ids.to_set().contains(c) <==> 0 <= c < n && is_taken(t, stands, w[1], c) by {
        assert(ids.to_set().contains(c) <==> ids.contains(c));
    }
    lemma_by_cells(w, |c: int| is_taken(t, stands, w[1], c), entries_taken(w, ins), ids.to_set());
    lemma_by_cells(w, stands, entries_there(w, ins), set_int_range(0, n).filter(stands));
}

// ---------------------------------------------------------------- A truth is a bit
/// The first `n` truths as a whole number.
spec fn first_bits(on: spec_fn(int) -> bool, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        first_bits(on, n - 1) + if on(n - 1) {
            pow2((n - 1) as nat) as int
        } else {
            0
        }
    }
}

/// It has these bits.
proof fn lemma_first_bits(on: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
    ensures
        0 <= first_bits(on, n) < pow2(n as nat),
        forall|i: int|
            0 <= i < n ==> (first_bits(on, n) / (#[trigger] pow2(i as nat) as int) % 2 == 1) == on(
                i,
            ),
    decreases n,
{
    lemma2_to64();
    if n > 0 {
        let (was, top) = (first_bits(on, n - 1), pow2((n - 1) as nat) as int);
        lemma_first_bits(on, n - 1);
        lemma_pow2_unfold(n as nat);
        lemma_pow2_pos((n - 1) as nat);
        assert forall|i: int| 0 <= i < n implies (first_bits(on, n) / (#[trigger] pow2(
            i as nat,
        ) as int) % 2 == 1) == on(i) by {
            let bit = pow2(i as nat) as int;
            lemma_pow2_pos(i as nat);
            if i == n - 1 {
                lemma_fundamental_div_mod_converse(
                    first_bits(on, n),
                    top,
                    if on(i) {
                        1
                    } else {
                        0
                    },
                    was,
                );
            } else {
                // What is added is an even number of times this bit.
                let half = pow2((n - 2 - i) as nat) as int;
                lemma_pow2_adds(i as nat, (n - 1 - i) as nat);
                lemma_pow2_unfold((n - 1 - i) as nat);
                assert(top == bit * (2 * half));
                assert((was / bit % 2 == 1) == on(i));
                if on(n - 1) {
                    lemma_mul_is_commutative(bit, 2 * half);
                    lemma_quotient_with_more(was, 2 * half, bit);
                    lemma_mod_multiples_vanish(half, was / bit, 2);
                }
            }
        }
    }
}

/// A multiple of the divisor adds its factor to the quotient.
proof fn lemma_quotient_with_more(x: int, a: int, d: int)
    requires
        d > 0,
    ensures
        (x + a * d) / d == x / d + a,
{
    lemma_fundamental_div_mod(x, d);
    lemma_mod_bound(x, d);
    lemma_mul_is_commutative(d, x / d);
    lemma_mul_is_distributive_add_other_way(d, x / d, a);
    lemma_fundamental_div_mod_converse(x + a * d, d, x / d + a, x % d);
}

/// A word over the reals is that whole number.
proof fn lemma_word_is(on: spec_fn(int) -> bool, f: spec_fn(int) -> real, n: int)
    requires
        0 <= n,
        forall|i: int|
            0 <= i < n ==> #[trigger] f(i) == if on(i) {
                pow2(i as nat) as real
            } else {
                0real
            },
    ensures
        sum_range(f, 0, n) == first_bits(on, n) as real,
    decreases n,
{
    if n > 0 {
        lemma_word_is(on, f, n - 1);
        lemma_sum_range_last(f, 0, n);
        assert(f(n - 1) == if on(n - 1) {
            pow2((n - 1) as nat) as real
        } else {
            0real
        });
    } else {
        reveal_with_fuel(sum_range, 1);
    }
}

/// **Bit `i` of a word is truth `i`**: the whole number has it, and by it a reader knows whether
/// the entry is taken.
pub proof fn lemma_bit_of_word(on: spec_fn(int) -> bool, i: int)
    requires
        0 <= i < 32,
    ensures
        (word_of(on).floor() / (pow2(i as nat) as int) % 2 == 1) == on(i),
{
    let f = |i: int|
        if on(i) {
            pow2(i as nat) as real
        } else {
            0real
        };
    lemma_word_is(on, f, 32);
    lemma_first_bits(on, 32);
    assert(word_of(on) == first_bits(on, 32) as real);
    assert((first_bits(on, 32) as real).floor() == first_bits(on, 32));
}

/// So many truths are less than the next bit. What bits they are is not said here: it would be
/// asked of each power of two that a proof names.
proof fn lemma_truths_below(on: spec_fn(int) -> bool)
    ensures
        0 <= first_bits(on, 32) < 0x1_0000_0000,
{
    lemma_first_bits(on, 32);
    lemma_two_to_32();
}

/// 2^32.
proof fn lemma_two_to_32()
    ensures
        pow2(32) == 0x1_0000_0000,
{
    lemma2_to64();
}

/// The word is that whole number of its truths.
proof fn lemma_word_of_truths(on: spec_fn(int) -> bool)
    ensures
        word_of(on) == first_bits(on, 32) as real,
{
    let f = |i: int|
        if on(i) {
            pow2(i as nat) as real
        } else {
            0real
        };
    lemma_word_is(on, f, 32);
}

/// A real that is a whole number is its own floor.
proof fn lemma_whole_floor(x: real, n: int)
    requires
        x == n as real,
    ensures
        x.floor() == n,
{
}

/// **A word is a whole number of 32 bits.**
pub proof fn lemma_word_fits(on: spec_fn(int) -> bool)
    ensures
        word_of(on) == word_of(on).floor() as real,
        0 <= word_of(on).floor() < 0x1_0000_0000,
{
    hide(word_of);
    hide(first_bits);
    lemma_word_of_truths(on);
    lemma_truths_below(on);
    lemma_whole_floor(word_of(on), first_bits(on, 32));
}

} // verus!
