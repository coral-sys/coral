//! **What the three operations of a draw say, and what not** (`meaning::drawn`). Two draws may
//! differ. A key made of another number's bits, a key of 16 bits for f32 logits, two measures for
//! one key and a sum past its type each leave the row not known, so no program with such a fault
//! has a proof. And what is said of a drawn token is about something: there is a row that draws
//! (`a_row_draws`), and a program that keeps one token too many does not have the promise
//! (`one_token_too_many_is_refused`).
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    cases::{as_they_are, lemma_as_they_are},
    drawn::*,
    floats::number_of_bits,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{are_words, lemma_one_too_many_refused, settings_of};
use vstd::prelude::*;

verus! {

/// A run whose draws gave the number of the draw.
spec fn some_run() -> RunStart {
    RunStart {
        chips: 1,
        inputs: Seq::empty(),
        exact: true,
        decode: |e: Element, n: int| HloNum::Unknown,
        kernels: arbitrary(),
        own: RunsOwn { numbers: |at: int, c: int, i: HloIndex| at as real, ..as_they_are() },
    }
}

/// **Two draws are not one**, also of one stream at one position: no operand is asked for.
proof fn two_draws_may_differ()
    ensures
        ({
            let to = Ty { element: Element::F32, shape: seq![1, 1] };
            exists|w: RunStart| #[trigger]
                is_own(w.own) && means::luck(0, to)(w) != means::luck(1, to)(w)
        }),
{
    let to = Ty { element: Element::F32, shape: seq![1, 1] };
    let w = some_run();
    lemma_as_they_are();
    let i = seq![0int, 0];
    assert((means::luck(0, to)(w).at)(0, i) == HloNum::Real(0real));
    assert((means::luck(1, to)(w).at)(0, i) == HloNum::Real(1real));
    assert(is_own(w.own) && means::luck(0, to)(w) != means::luck(1, to)(w));
}

/// **A key is made of the logit's own bits**: of another number's nothing is known.
proof fn another_numbers_bits_are_no_key()
    ensures
        ranked_by_bits(
            HloNum::Real(1real),
            Element::Bf16,
            HloNum::Held(Element::F32, 2real),
        ) is Unknown,
        ranked_by_bits(HloNum::Real(1real), Element::Bf16, HloNum::Held(Element::F32, 1real))
            == HloNum::Ranked(Element::Bf16, 1real),
{
    reveal(ranked_by_bits);
}

/// **The keys of f32 logits are not cut as if they had 16 bits**: 1 and 1 + 2^-20 would be one.
proof fn wide_logits_have_no_narrow_key(among: Seq<HloNum>, measure: Seq<HloNum>, limit: HloNum)
    ensures
        in_front_at(
            16,
            Element::I32,
            (seq![HloNum::Ranked(Element::F32, 1real)], among, measure),
            limit,
            0,
        ) is Unknown,
{
    let keys = seq![HloNum::Ranked(Element::F32, 1real)];
    reveal(in_front_at);
    reveal(has_front);
    assert(!is_key(16, keys[0]));
}

/// **Where nothing is said of floats nothing is said of a front**, whatever its operands are, also
/// integer keys: its lines count in f32. Were it known there, a module would say more than its
/// text gives.
proof fn a_front_without_floats_says_nothing(
    bits: int,
    of: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
    w: RunStart,
    (c, i): (int, HloIndex),
)
    requires
        !w.exact,
    ensures
        (means::front(bits, of, to)(w).at)(c, i) is Unknown,
{
    reveal(front_of);
}

/// Two tokens that are both among them, with these keys and measures, in i32.
spec fn two_tokens(k: (int, int), m: (int, int)) -> (Seq<HloNum>, Seq<HloNum>, Seq<HloNum>) {
    (
        seq![HloNum::Int(k.0), HloNum::Int(k.1)],
        seq![HloNum::Int(1), HloNum::Int(1)],
        seq![HloNum::Int(m.0), HloNum::Int(m.1)],
    )
}

/// **One key with two measures is refused**: keys 7 and 7, measures 1 and 5, a limit of 3. One
/// stands before the second token, so it would be kept; the lines count 5 before it and drop it.
proof fn one_key_has_one_measure()
    ensures
        in_front_at(32, Element::I32, two_tokens((7, 7), (1, 5)), HloNum::Int(3), 1) is Unknown,
{
    let (keys, among, measure) = two_tokens((7, 7), (1, 5));
    reveal(in_front_at);
    reveal(has_front);
    if has_front(32, Element::I32, keys, among, measure) {
        reveal(one_measure_a_key);
        reveal(compared_keys);
        reveal(compared);
        assert(compared_keys(Order::Eq, keys[0], keys[1]) == HloNum::Int(1));
        assert(measure[0] == measure[1]);
        assert(false);
    }
}

/// **Measures whose sum their type cannot hold are refused**: two of 2^30 in i32.
proof fn a_sum_fits_its_type()
    ensures
        in_front_at(
            32,
            Element::I32,
            two_tokens((7, 8), (0x4000_0000, 0x4000_0000)),
            HloNum::Int(3),
            1,
        ) is Unknown,
{
    let (keys, among, measure) = two_tokens((7, 8), (0x4000_0000, 0x4000_0000));
    reveal(in_front_at);
    reveal(has_front);
    assert(among[0] == HloNum::Int(1) && measure[0]->Int_0 * keys.len() == 0x8000_0000);
}

/// **So are measures that are too large to be counted.** Three places at the edge have measure 1, a
/// lower one 2^30, in i32. All four together fit; but the lines multiply each place's own measure
/// by the count of the three, and 3 * 2^30 does not.
proof fn a_count_times_a_measure_fits()
    ensures
        in_front_at(
            32,
            Element::I32,
            (
                seq![HloNum::Int(7), HloNum::Int(7), HloNum::Int(7), HloNum::Int(5)],
                seq![HloNum::Int(1), HloNum::Int(1), HloNum::Int(1), HloNum::Int(1)],
                seq![HloNum::Int(1), HloNum::Int(1), HloNum::Int(1), HloNum::Int(0x4000_0000)],
            ),
            HloNum::Int(3),
            3,
        ) is Unknown,
{
    let keys = seq![HloNum::Int(7), HloNum::Int(7), HloNum::Int(7), HloNum::Int(5)];
    let among = seq![HloNum::Int(1), HloNum::Int(1), HloNum::Int(1), HloNum::Int(1)];
    let measure = seq![HloNum::Int(1), HloNum::Int(1), HloNum::Int(1), HloNum::Int(0x4000_0000)];
    reveal(in_front_at);
    reveal(has_front);
    assert(among[3] == HloNum::Int(1) && measure[3]->Int_0 * keys.len() == 0x1_0000_0000);
}

/// And a row with none of these faults is known: of keys 7 and 7 with measures 1 and 1 and a limit
/// of 1 the first stays and the second goes.
proof fn the_first_of_two_equal_ones_stays()
    ensures
        in_front_at(32, Element::I32, two_tokens((7, 7), (1, 1)), HloNum::Int(1), 0) == truth(true),
        in_front_at(32, Element::I32, two_tokens((7, 7), (1, 1)), HloNum::Int(1), 1) == truth(
            false,
        ),
{
    let (keys, among, measure) = two_tokens((7, 7), (1, 1));
    reveal(in_front_at);
    reveal(compared_keys);
    reveal(compared);
    reveal_with_fuel(sum_ahead, 3);
    assert(has_front(32, Element::I32, keys, among, measure)) by {
        reveal(has_front);
        reveal(comparable);
        reveal(one_measure_a_key);
    }
}

/// The settings of a row that draws: temperature 1, a top-k of 2, a top-p of 1, no min-p.
spec fn two_first() -> Seq<int> {
    seq![0x3F80_0000, 2, 0x3F80_0000, 0, 0, 0, 0]
}

/// Three equal logits, these settings, and position 0.
spec fn three_equal() -> (HloValue, HloValue, HloValue) {
    (
        HloValue {
            ty: Ty { element: Element::F32, shape: seq![1, 3] },
            at: |c: int, i: HloIndex| HloNum::Real(0real),
        },
        HloValue {
            ty: Ty { element: Element::U32, shape: seq![1, 7] },
            at: |c: int, i: HloIndex| HloNum::Int(two_first()[i[1]]),
        },
        HloValue {
            ty: Ty { element: Element::I32, shape: seq![1, 1] },
            at: |c: int, i: HloIndex| HloNum::Int(0),
        },
    )
}

/// A run that reads the bits of an f32 as the format says.
spec fn reading_run() -> RunStart {
    RunStart {
        decode: |e: Element, n: int|
            if e is F32 {
                number_of_bits(Element::F32, n as nat)
            } else {
                HloNum::Unknown
            },
        ..some_run()
    }
}

/// **There is a row that draws**, in a run that there can be. So `draws` is a promise about
/// something, and its conditions do not contradict each other.
proof fn a_row_draws()
    ensures
        draws_here(three_equal(), reading_run(), 0, 0) && is_own(reading_run().own),
{
    let (w, given) = (reading_run(), three_equal());
    lemma_as_they_are();
    lemma_reads_f32(w.decode);
    let (b, want) = (words_of(given.1, 0, 0), two_first());
    assert(b =~= want);
    assert forall|j: int| 0 <= j < 7 implies 0 <= #[trigger] b[j] < 0x1_0000_0000 by {
        assert(b[j] == want[j]);
    }
    reveal(is_row);
    reveal(is_a_draw);
    reveal(draws_here);
}

/// **A program that gives the third token is refused**: with a top-k of 2 only the first two of
/// three equal ones may stay.
proof fn one_token_too_many_is_refused()
    ensures
        ({
            let (l, s, p) = three_equal();
            !draws(
                (1, 3),
                (|w: RunStart| l, |w: RunStart| s, |w: RunStart| p),
                means::constant(Number::Int(2), Ty { element: Element::I64, shape: seq![1, 1] }),
            )
        }),
{
    let given = three_equal();
    let (l, s, p) = given;
    let xs = (|w: RunStart| l, |w: RunStart| s, |w: RunStart| p);
    let to = Ty { element: Element::I64, shape: seq![1u64, 1] };
    let out = means::constant(Number::Int(2), to);
    let w = reading_run();
    a_row_draws();
    let (row, words, place) = (row_of(l, 0, 0), row_of(s, 0, 0), row_of(p, 0, 0));
    assert(row.len() == 3 && row[0] == 0real && row[1] == 0real && row[2] == 0real) by {
        reveal(row_of);
    }
    assert(are_words(words, two_first())) by {
        reveal(row_of);
        assert(words =~= settings_of(two_first()));
        assert forall|j: int| 0 <= j < 7 implies #[trigger] words[j] == two_first()[j] as real by {
            assert(cell(s, 0, 0, j) == HloNum::Int(two_first()[j]));
        }
    }
    lemma_one_too_many_refused(row, words, place);
    assert(cell(out(w), 0, 0, 0) == HloNum::Int(2)) by {
        reveal(number);
    }
    if draws((1, 3), xs, out) {
        reveal(draws);
        assert(((xs.0)(w), (xs.1)(w), (xs.2)(w)) == given);
        assert(is_drawn((1, 3), given, out(w), 0, 0));
        reveal(is_drawn);
        assert(2int as real == 2real);
        assert(false);
    }
}

} // verus!
