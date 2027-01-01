//! `coral/sample`: a token drawn from a row of logits under the settings of its request.
//!
//! A token's weight is `exp((logit - largest) / temperature)`. The tokens are ranked by their
//! logits, the lower index first among equal ones, and three cuts each keep the front of that
//! ranking: min-p by the weight, top-k by the number of tokens ranked before, top-p by their
//! weight. What is left takes part in a race: with a random number `V` of its own between 0 and 1,
//! the token with the largest `ln(weight) - ln(-ln(1 - V))` wins, which is each token with the
//! probability of its share of the weight. The random numbers are those that the GPU kernels draw
//! (`sample.cuh`): Philox4x32-10 under the request's stream number, at the counter made of the
//! token, the position and the seeded flag. So a draw does not depend on the step or the row in
//! which it is made.
//!
//! The cuts are found by counting and not by a sort: a program cannot leave them out for greedy
//! rows, so each step pays for them.
use super::super::OperatorInput;
use super::{refuse, row_value};
use crate::builder::numbers::{each, is, put, with, MOST_TOKENS};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::builder::lengths_left;
#[cfg(verus_keep_ghost)]
use crate::builder::pressed::{all_between, lemma_convert_between, lemma_reshape_between};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    drawn::*,
    elements::{lemma_converted, lemma_same},
    greedy::*,
    norm::lemma_one_line_left,
    rows::{lowers, typed_as, OperandMeaning},
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::Sample;
use vstd::prelude::*;

pub(crate) mod greedy;
mod shared;

pub(crate) use shared::{by_shared_rows, own_rows};

verus! {

/// The bits of f32 infinity: a setting with these or larger ones is infinite, no number or below 0.
const INFINITE: i64 = 0x7F80_0000;

/// The bits of the f32 1.
const ONE: i64 = 0x3F80_0000;

/// The bits of the least f32 that is no denormal.
const LEAST: i64 = 0x0080_0000;

/// One over the unit in which weights are added up, 2^40. At most 2^22 weights of at most 1 make at
/// most 2^62, so an i64 holds each sum, and no order of adding changes it.
const UNITS: i64 = 0x100_0000_0000;

/// `v` is number `j` of each row's settings, as one array of `[rows]`.
pub(crate) open spec fn has_setting(
    b: ModuleBuilder,
    v: Val,
    settings: HloMeaning,
    rows: u64,
    j: int,
) -> bool {
    &&& b.has(v) && b.type_of(v) == (Ty { element: Element::U32, shape: seq![rows] })
    &&& is_setting(b.m(v), settings, j)
}

/// The seven words of each row's settings, each `[rows]`, u32.
fn settings_words(b: &mut ModuleBuilder, settings: Val, rows: u64) -> (r: Result<
    Vec<Val>,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        r matches Ok(word) ==> word@.len() == 7,
        old(b).wf() && old(b).has(settings) && old(b).type_of(settings) == (Ty {
            element: Element::U32,
            shape: seq![rows, 7],
        }) ==> (r matches Ok(word) ==> forall|j: int|
            0 <= j < 7 ==> has_setting(
                *final(b),
                #[trigger] word@[j],
                old(b).m(settings),
                rows,
                j,
            )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let mut word: Vec<Val> = Vec::new();
    let mut i: u64 = 0;
    while i < 7
        invariant
            i <= 7,
            word@.len() == i,
            old(b).wf() ==> b.grows(*old(b)),
            old(b).wf() && old(b).has(settings) && old(b).type_of(settings) == (Ty {
                element: Element::U32,
                shape: seq![rows, 7],
            }) ==> forall|j: int|
                0 <= j < i ==> has_setting(*b, #[trigger] word@[j], old(b).m(settings), rows, j),
        decreases 7 - i,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let one = b.slice(settings, 1, i, i + 1)?;
        let one = b.reshape(one, &[rows])?;
        proof {
            if old(b).wf() && old(b).has(settings) && old(b).type_of(settings) == (Ty {
                element: Element::U32,
                shape: seq![rows, 7],
            }) {
                old(b).lemma_typed_as(settings);
                lemma_is_setting(old(b).m(settings), rows, i);
                assert(seq![rows, 7u64].update(1, 1u64) =~= seq![rows, 1u64]);
                assert([rows]@ =~= seq![rows]);
                assert(seq![rows, 1u64].len() != seq![rows].len());
                assert(has_setting(*b, one, old(b).m(settings), rows, i as int));
            }
        }
        word.push(one);
        i += 1;
    }
    Ok(word)
}

/// What the cuts take: the logits as they came, in f32 and by their bits, each row's largest, and
/// the first four words of the settings.
#[derive(Clone, Copy)]
struct CutInputs {
    given: Val,
    logits: Val,
    bits: Val,
    largest: Val,
    temperature: Val,
    top_k: Val,
    top_p: Val,
    min_p: Val,
}

/// What these are in the module.
spec fn cut_values(b: ModuleBuilder, x: CutInputs) -> CutValues {
    CutValues {
        given: b.m(x.given),
        logits: b.m(x.logits),
        bits: b.m(x.bits),
        largest: b.m(x.largest),
        temperature: b.m(x.temperature),
        top_k: b.m(x.top_k),
        top_p: b.m(x.top_p),
        min_p: b.m(x.min_p),
    }
}

/// They are values of the module, of the types that the cuts ask for.
spec fn has_cut_inputs(b: ModuleBuilder, x: CutInputs, size: (u64, u64)) -> bool {
    &&& b.has(x.given) && b.has(x.logits) && b.has(x.bits) && b.has(x.largest)
    &&& b.has(x.temperature) && b.has(x.top_k) && b.has(x.top_p) && b.has(x.min_p)
    &&& b.type_of(x.given).shape == seq![size.0, size.1]
    &&& b.type_of(x.logits) == grid_of(Element::F32, size)
    &&& b.type_of(x.bits) == grid_of(Element::U32, size)
    &&& b.type_of(x.largest) == line_of(Element::F32, size)
    &&& b.type_of(x.temperature) == line_of(Element::U32, size)
    &&& b.type_of(x.top_k) == line_of(Element::U32, size)
    &&& b.type_of(x.top_p) == line_of(Element::U32, size)
    &&& b.type_of(x.min_p) == line_of(Element::U32, size)
}

/// Each token's weight behind its logarithm. `largest` is each row's largest logit at each token.
fn weights(b: &mut ModuleBuilder, x: CutInputs, largest: Val, size: (u64, u64)) -> (r: Result<
    (Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let v = cut_values(*old(b), x);
            old(b).wf() && has_cut_inputs(*old(b), x, size) && old(b).has(largest) && old(b).m(
                largest,
            ) == each_by(v.largest, Element::F32, size) ==> (r matches Ok(made) ==> {
                let of = grid_of(Element::F32, size);
                &&& final(b).has_as(made.0, of, log_weight_by(v, size))
                &&& final(b).has_as(made.1, of, weight_by(v, size))
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };
    // A temperature that is a denormal counts as the least number that is none, since a chip would
    // divide by 0.

    let temperature_or_least = with(b, BinaryOperation::Maximum, x.temperature, LEAST)?;
    let divisor = b.bits_as(temperature_or_least, Element::F32)?;
    let divisor = each(b, divisor, size.1)?;
    let below = b.binary(BinaryOperation::Subtract, x.logits, largest)?;
    let log_weight = b.binary(BinaryOperation::Divide, below, divisor)?;
    let weight = b.unary(UnaryOperation::Exponential, log_weight)?;
    Ok((log_weight, weight))
}

/// Min-p: the tokens of at least that weight. The largest logits stay whatever their computed
/// weight is.
fn heavy_tokens(
    b: &mut ModuleBuilder,
    x: CutInputs,
    largest: Val,
    weight: Val,
    size: (u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let v = cut_values(*old(b), x);
            old(b).wf() && has_cut_inputs(*old(b), x, size) && old(b).has(largest) && old(b).m(
                largest,
            ) == each_by(v.largest, Element::F32, size) && old(b).has_as(
                weight,
                grid_of(Element::F32, size),
                weight_by(v, size),
            ) ==> (r matches Ok(made) ==> final(b).has_as(
                made,
                grid_of(Element::Bool, size),
                heavy_by(v, size),
            ))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let min_p_is_off = is(b, x.min_p, Order::Ge, INFINITE)?;
    let least_weight = put(b, min_p_is_off, 0, x.min_p)?;
    let least_weight = b.bits_as(least_weight, Element::F32)?;
    let least_weight = each(b, least_weight, size.1)?;
    let heavy = b.compare(Order::Ge, weight, least_weight)?;
    let is_largest = b.compare(Order::Eq, x.logits, largest)?;
    b.binary(BinaryOperation::Or, heavy, is_largest)
}

/// Top-k: the tokens of `kept` with fewer than so many of these before them, and that number as an
/// i32. One below 1 cuts nothing.
fn first_tokens(
    b: &mut ModuleBuilder,
    x: CutInputs,
    key: Val,
    kept: Val,
    size: (u64, u64, u32),
) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let (v, n) = (cut_values(*old(b), x), (size.0, size.1));
            old(b).wf() && has_cut_inputs(*old(b), x, n) && old(b).has_as(
                key,
                grid_of(Element::U32, n),
                key_by(v, n),
            ) && old(b).has_as(kept, grid_of(Element::Bool, n), heavy_by(v, n)) ==> (r matches Ok(
                made,
            ) ==> {
                let signed = line_of(Element::I32, n);
                &&& final(b).has_as(
                    made.0,
                    grid_of(Element::Bool, n),
                    counted_by(v, n, size.2 as int),
                )
                &&& final(b).has_as(made.1, signed, means::bits_as(v.top_k, signed))
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab, bits) = size;
    let top_k = b.bits_as(x.top_k, Element::I32)?;
    let top_k_is_off = is(b, top_k, Order::Lt, 1)?;
    let most = put(b, top_k_is_off, i32::MAX as i64, top_k)?;
    let one_each = b.constant(Number::Int(1), Element::I32, &[rows, vocab])?;
    proof {
        assert([rows, vocab]@ =~= seq![rows, vocab]);
    }
    let kept = b.front(key, bits, kept, one_each, most)?;
    Ok((kept, top_k))
}

/// The units that stand before a token that top-p keeps are fewer than these, for each row.
fn units_allowed(
    b: &mut ModuleBuilder,
    x: CutInputs,
    kept: Val,
    units: Val,
    size: (u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && has_cut_inputs(*old(b), x, size) && old(b).has(kept) && old(b).has(units)
            && old(b).type_of(units) == grid_of(Element::I64, size) ==> (r matches Ok(made)
            ==> final(b).has_as(
            made,
            line_of(Element::I64, size),
            share_by(total_by(old(b).m(kept), old(b).m(units), size), old(b).m(x.top_p), size),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab) = size;
    let none = b.constant(Number::Int(0), Element::I64, &[rows, vocab])?;
    let kept_units = b.select(kept, units, none)?;
    let total = b.reduce(Fold::Add, kept_units, &[1])?;
    proof {
        assert([rows, vocab]@ =~= seq![rows, vocab]);
        assert([1usize]@ =~= seq![1usize]);
        lemma_one_line_left(rows, vocab);
    }
    let total = b.convert(total, Element::F32)?;
    let share = b.bits_as(x.top_p, Element::F32)?;
    let most = b.binary(BinaryOperation::Multiply, share, total)?;
    let most = b.convert(most, Element::I64)?;
    let most = with(b, BinaryOperation::Maximum, most, 1)?;
    let top_p_is_off = is(b, x.top_p, Order::Ge, ONE)?;
    put(b, top_p_is_off, i64::MAX, most)
}

/// The tokens that stay behind the three cuts, `[rows, vocab]`, the logarithm of each token's
/// weight, and top-k as an i32.
fn kept_by_cuts(b: &mut ModuleBuilder, x: CutInputs, size: (u64, u64, u32)) -> (r: Result<
    (Val, Val, Val),
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let (v, n) = (cut_values(*old(b), x), (size.0, size.1));
            old(b).wf() && has_cut_inputs(*old(b), x, n) ==> (r matches Ok(made) ==> {
                &&& final(b).has_as(made.0, grid_of(Element::Bool, n), kept_by(v, n, size.2 as int))
                &&& final(b).has_as(made.1, grid_of(Element::F32, n), log_weight_by(v, n))
                &&& final(b).has_as(
                    made.2,
                    line_of(Element::I32, n),
                    means::bits_as(v.top_k, line_of(Element::I32, n)),
                )
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab, bits) = size;
    let ghost v = cut_values(*b, x);
    let largest = each(b, x.largest, vocab)?;
    assert(old(b).wf() && has_cut_inputs(*old(b), x, (rows, vocab)) ==> has_cut_inputs(
        *b,
        x,
        (rows, vocab),
    ) && cut_values(*b, x) == v);
    let (log_weight, weight) = weights(b, x, largest, (rows, vocab))?;
    assert(old(b).wf() && has_cut_inputs(*old(b), x, (rows, vocab)) ==> has_cut_inputs(
        *b,
        x,
        (rows, vocab),
    ) && cut_values(*b, x) == v);
    let kept = heavy_tokens(b, x, largest, weight, (rows, vocab))?;
    let key = b.rank_key(x.given, x.bits, false)?;
    assert(old(b).wf() && has_cut_inputs(*old(b), x, (rows, vocab)) ==> has_cut_inputs(
        *b,
        x,
        (rows, vocab),
    ) && cut_values(*b, x) == v);
    let (kept, top_k) = first_tokens(b, x, key, kept, size)?;

    // Top-p: less than so large a share of the kept weight before it. 1 or more cuts nothing.
    let units = with(b, BinaryOperation::Multiply, weight, UNITS)?;
    let units = b.convert(units, Element::I64)?;
    assert(old(b).wf() && has_cut_inputs(*old(b), x, (rows, vocab)) ==> has_cut_inputs(
        *b,
        x,
        (rows, vocab),
    ) && b.m(units) == units_by(v, (rows, vocab)));
    let most = units_allowed(b, x, kept, units, (rows, vocab))?;
    let kept = b.front(key, bits, kept, units, most)?;
    Ok((kept, log_weight, top_k))
}

/// The race's number of each token, `[rows, vocab]` in f32: the logarithm of its weight and its
/// luck, or minus infinity where it does not stay. `stream` are the last three of the settings'
/// words. With it the number of the draw.
fn scores(
    b: &mut ModuleBuilder,
    stream: [Val; 3],
    position: Val,
    (kept, log_weight): (Val, Val),
    size: (u64, u64),
) -> (r: Result<(Val, Ghost<int>), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(position) && old(b).type_of(position).shape == seq![size.0, 1]
            && old(b).has(kept) && old(b).has(log_weight) && old(b).type_of(log_weight) == grid_of(
            Element::F32,
            size,
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v.0,
            grid_of(Element::F32, size),
            score_by(
                old(b).m(kept),
                old(b).m(log_weight),
                means::luck(v.1@, grid_of(Element::F32, size)),
                size,
            ),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab) = size;
    let luck = b.luck(stream, position, vocab)?;
    let score = b.binary(BinaryOperation::Add, log_weight, luck)?;
    let lowest = b.constant(Number::MinusInfinity, Element::F32, &[rows, vocab])?;
    let score = b.select(kept, score, lowest)?;
    proof {
        assert([rows, vocab]@ =~= seq![rows, vocab]);
    }
    Ok((score, Ghost(luck.0 as int)))
}

/// Whether the settings leave a row no token: top-p is not above 0, or min-p is above 1. `[rows]`.
fn none_left(b: &mut ModuleBuilder, top_p: Val, min_p: Val, size: Ghost<(u64, u64)>) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(top_p) && old(b).has(min_p) && old(b).type_of(top_p) == line_of(
            Element::U32,
            size@,
        ) && old(b).type_of(min_p) == line_of(Element::U32, size@) ==> (r matches Ok(v)
            ==> final(b).has_as(
            v,
            line_of(Element::Bool, size@),
            nothing_by(old(b).m(top_p), old(b).m(min_p), size@),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let no_share = at_most_zero(b, top_p)?;
    let above_one = is(b, min_p, Order::Gt, ONE)?;
    let finite = is(b, min_p, Order::Lt, INFINITE)?;
    let too_heavy = b.binary(BinaryOperation::And, above_one, finite)?;
    b.binary(BinaryOperation::Or, no_share, too_heavy)
}

/// The token of each row that wins the race among those that stay, or -1 where the settings leave
/// none, `[rows]`. With it the number of the draw.
fn drawn_token(
    b: &mut ModuleBuilder,
    word: &[Val],
    position: Val,
    kept: Val,
    log_weight: Val,
    size: (u64, u64),
) -> (r: Result<(Val, Ghost<int>), EmitError>)
    requires
        word@.len() == 7,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(word@[2]) && old(b).has(word@[3]) && old(b).type_of(word@[2])
            == line_of(Element::U32, size) && old(b).type_of(word@[3]) == line_of(
            Element::U32,
            size,
        ) && old(b).has(position) && old(b).type_of(position).shape == seq![size.0, 1] && old(
            b,
        ).has(kept) && old(b).has(log_weight) && old(b).type_of(log_weight) == grid_of(
            Element::F32,
            size,
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v.0,
            line_of(Element::I32, size),
            drawn_by(
                (old(b).m(word@[2]), old(b).m(word@[3])),
                old(b).m(kept),
                old(b).m(log_weight),
                v.1@,
                size,
            ),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (top_p, min_p) = (word[2], word[3]);
    let stream = [word[4], word[5], word[6]];
    let (score, at) = scores(b, stream, position, (kept, log_weight), size)?;
    let ghost m_score = b.m(score);
    let (drawn, _) = first_of_largest(b, score)?;
    let nothing = none_left(b, top_p, min_p, Ghost(size))?;
    let r = put(b, nothing, -1, drawn)?;
    proof {
        if old(b).wf() && old(b).has(word@[2]) && old(b).has(word@[3]) && old(b).type_of(word@[2])
            == line_of(Element::U32, size) && old(b).type_of(word@[3]) == line_of(
            Element::U32,
            size,
        ) && old(b).has(position) && old(b).type_of(position).shape == seq![size.0, 1] && old(
            b,
        ).has(kept) && old(b).has(log_weight) && old(b).type_of(log_weight) == grid_of(
            Element::F32,
            size,
        ) {
            let at = at@;
            assert(m_score == score_by(
                old(b).m(kept),
                old(b).m(log_weight),
                means::luck(at, grid_of(Element::F32, size)),
                size,
            ));
            assert(b.has_as(
                r,
                line_of(Element::I32, size),
                drawn_by(
                    (old(b).m(top_p), old(b).m(min_p)),
                    old(b).m(kept),
                    old(b).m(log_weight),
                    at,
                    size,
                ),
            ));
        }
    }
    Ok((r, at))
}

/// The inputs are rows of the module: logits in a float format, settings in u32, a position in
/// integers.
pub(crate) open spec fn takes_its_inputs(
    b: ModuleBuilder,
    inputs: Seq<OperatorInput>,
    rows: u64,
    vocab: u64,
) -> bool {
    let (l, s, p) = (inputs[0].val(), inputs[1].val(), inputs[2].val());
    &&& b.has(l) && b.has(s) && b.has(p)
    &&& float_format(b.type_of(l).element) && b.type_of(l).shape == seq![rows, vocab]
    &&& b.type_of(s) == (Ty { element: Element::U32, shape: seq![rows, 7] })
    &&& !float_format(b.type_of(p).element) && b.type_of(p).shape == seq![rows, 1]
}

/// **What the last line has is the operator's token**, by what the lines before it are: greedy
/// where the settings ask for it (`lowers`), and one that their cuts allow elsewhere (`draws`).
proof fn lemma_sampled(
    size: (u64, u64),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    v: CutValues,
    last: LastValues,
    draw: int,
)
    requires
        1 <= size.1 <= 0x10_0000 && (of.0 is Bf16 || of.0 is F32),
        typed_as(given.0, grid_of(of.0, size)),
        typed_as(given.1, Ty { element: Element::U32, shape: seq![size.0, 7] }),
        typed_as(given.2, Ty { element: of.1, shape: seq![size.0, 1] }),
        v.given == given.0 && typed_as(v.logits, grid_of(Element::F32, size)),
        v.logits == given.0 && of.0 is F32 || v.logits == means::convert(
            given.0,
            grid_of(Element::F32, size),
        ),
        v.bits == means::bits_as(v.logits, grid_of(Element::U32, size)),
        has_largest(v.largest, v.logits),
        ({
            let words = means::bits_as(
                given.1,
                Ty { element: Element::U32, shape: seq![size.0, 7] },
            );
            &&& is_setting(v.temperature, words, 0) && is_setting(v.top_k, words, 1)
            &&& is_setting(v.top_p, words, 2) && is_setting(v.min_p, words, 3)
        }),
        typed_as(v.top_k, line_of(Element::U32, size)),
        typed_as(v.top_p, line_of(Element::U32, size)),
        last.greedy == greedy_by(v.temperature, v.top_k, line_of(Element::U32, size)),
        last.broken == none_by(v.logits, size.0, size.1) && finds_first(last.first, v.logits),
        last.drawn == drawn_by(
            (v.top_p, v.min_p),
            kept_by(v, size, width_of(of.0)),
            log_weight_by(v, size),
            draw,
            size,
        ),
    ensures
        lowers::<Sample>(
            seq![size.1 as nat],
            size.0 as int,
            seq![
                OperandMeaning::Rows(given.0),
                OperandMeaning::Rows(given.1),
                OperandMeaning::Rows(given.2),
            ],
            token_by(last, size.0, size.1),
        ),
        draws(size, given, token_by(last, size.0, size.1)),
{
    let word = line_of(Element::U32, size);
    if v.logits == given.0 && of.0 is F32 {
        lemma_same(given.0, grid_of(Element::F32, size));
    } else {
        lemma_converted(given.0, grid_of(Element::F32, size));
    }
    lemma_setting_of_bits(v.temperature, given.1, size.0, 0);
    lemma_setting_of_bits(v.top_k, given.1, size.0, 1);
    lemma_setting_of_bits(v.top_p, given.1, size.0, 2);
    lemma_setting_of_bits(v.min_p, given.1, size.0, 3);
    lemma_tells_none(v.logits, size.0, size.1);
    lemma_tells_greedy(v.temperature, v.top_k, word);
    lemma_greedy_lowers(given, of.0, v.logits, (v.temperature, v.top_k), last, size);
    assert(is_sampler(size, given, of, v)) by {
        reveal(is_sampler);
    }
    theorem_draws(size, given, of, v, last, draw);
}

/// The operator's inputs, the logits, the settings and the position, and the bits of a key for the
/// logits' format.
///
/// # Errors
/// Inputs that do not fit the words, settings that are no u32, and logits that have no key.
fn inputs_of(b: &ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r: Result<
    ((Val, Val, Val), u32),
    EmitError,
>)
    ensures
        r matches Ok((of, bits)) ==> {
            &&& words@.len() == 1 && 1 <= words@[0] <= MOST_TOKENS && inputs@.len() == 3
            &&& inputs@[0].val() == of.0 && inputs@[1].val() == of.1 && inputs@[2].val() == of.2
            &&& takes_its_inputs(*b, inputs@, rows, words@[0])
            &&& b.type_of(of.0).element is Bf16 && bits == 16 || b.type_of(of.0).element is F32
                && bits == 32
        },
{
    if words.len() != 1 || inputs.len() != 3 {
        return refuse("sample", "not one word and three inputs");
    }
    let vocab = words[0];
    if vocab == 0 || vocab > MOST_TOKENS {
        return refuse("sample", "no vocabulary, or one of more than 2^20 tokens");
    }
    let logits = row_value(b, "sample", inputs[0], rows, vocab)?;
    let settings = row_value(b, "sample", inputs[1], rows, 7)?;
    let position = row_value(b, "sample", inputs[2], rows, 1)?;
    match b.element(settings) {
        Element::U32 => {},
        Element::I32 => return refuse("sample", "settings in i32, where a number below 0 is none"),
        _ => return refuse("sample", "settings that are no 32-bit words"),
    }
    match b.element(position) {
        Element::I32 | Element::I64 | Element::U32 => {},
        _ => return refuse("sample", "a position of another form"),
    }
    let bits: u32 = match b.element(logits) {
        Element::Bf16 => 16,
        Element::F32 => 32,
        _ => return refuse("sample", "logits that are no bf16 or f32"),
    };
    Ok(((logits, settings, position), bits))
}

/// Whether a row's settings ask for greedy decoding: its temperature is not above 0 or no number,
/// or its top-k is 1. `top_k` are its bits, and the same as an i32.
fn is_greedy(
    b: &mut ModuleBuilder,
    temperature: Val,
    top_k: (Val, Val),
    size: Ghost<(u64, u64)>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(temperature) && old(b).type_of(temperature) == line_of(
            Element::U32,
            size@,
        ) && old(b).has_as(
            top_k.1,
            line_of(Element::I32, size@),
            means::bits_as(old(b).m(top_k.0), line_of(Element::I32, size@)),
        ) ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            line_of(Element::Bool, size@),
            greedy_by(old(b).m(temperature), old(b).m(top_k.0), line_of(Element::U32, size@)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let cold = at_most_zero(b, temperature)?;
    let only_one = is(b, top_k.1, Order::Eq, 1)?;
    b.binary(BinaryOperation::Or, cold, only_one)
}

/// **What the cuts are made of**, `x`, and beside it for each row the first of its largest logits
/// and whether one of them is no number, all made of the logits and the settings `given`, of which
/// the logits came in format `of`.
#[verifier::opaque]
spec fn are_read(
    b: ModuleBuilder,
    (x, first, broken): (CutInputs, Val, Val),
    given: (HloMeaning, HloMeaning),
    of: Element,
    size: (u64, u64),
) -> bool {
    let (v, grid) = (cut_values(b, x), grid_of(Element::F32, size));
    let words = means::bits_as(given.1, Ty { element: Element::U32, shape: seq![size.0, 7] });
    &&& has_cut_inputs(b, x, size) && v.given == given.0
    &&& v.logits == given.0 && of is F32 || v.logits == means::convert(given.0, grid)
    &&& v.bits == means::bits_as(v.logits, grid_of(Element::U32, size))
    &&& has_largest(v.largest, v.logits) && finds_first(b.m(first), v.logits)
    &&& is_setting(v.temperature, words, 0) && is_setting(v.top_k, words, 1)
    &&& is_setting(v.top_p, words, 2) && is_setting(v.min_p, words, 3)
    &&& b.m(broken) == none_by(v.logits, size.0, size.1)
}

/// What the cuts take; the settings' seven words; the first place of each row's largest, and
/// whether a number of the row is none.
type InputsRead = (CutInputs, Vec<Val>, (Val, Val));

/// The logits in f32 and as bits, each row's largest and the first that has it, whether one is no
/// number, and the seven words of the settings.
fn read_inputs(b: &mut ModuleBuilder, given: (Val, Val), size: (u64, u64)) -> (r: Result<
    InputsRead,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        r matches Ok((x, word, more)) ==> word@.len() == 7 && x.top_p == word@[2] && x.min_p
            == word@[3],
        old(b).wf() && old(b).has(given.0) && old(b).has(given.1) && old(b).type_of(given.0).shape
            == seq![size.0, size.1] && float_format(old(b).type_of(given.0).element) && old(
            b,
        ).type_of(given.1) == (Ty { element: Element::U32, shape: seq![size.0, 7] }) ==> (
        r matches Ok((x, word, more)) ==> {
            &&& has_cut_inputs(*final(b), x, size)
            &&& final(b).has(more.0) && final(b).has(more.1)
            &&& final(b).type_of(more.0) == line_of(Element::I32, size)
            &&& are_read(
                *final(b),
                (x, more.0, more.1),
                (old(b).m(given.0), old(b).m(given.1)),
                old(b).type_of(given.0).element,
                size,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (came, settings) = given;
    let settings = b.bits_as(settings, Element::U32)?;
    let word = settings_words(b, settings, size.0)?;
    let logits = b.convert(came, Element::F32)?;
    let bits = b.bits_as(logits, Element::U32)?;
    let broken = not_finite(b, bits)?;
    let (first, largest) = first_of_largest(b, logits)?;
    let x = CutInputs {
        given: came,
        logits,
        bits,
        largest,
        temperature: word[0],
        top_k: word[1],
        top_p: word[2],
        min_p: word[3],
    };
    proof {
        assert([1usize]@ =~= seq![1usize]);
        lemma_one_line_left(size.0, size.1);
        reveal(are_read);
    }
    Ok((x, word, (first, broken)))
}

/// What the last lines take, for the draw and the clamp of these numbers.
spec fn last_of(
    v: CutValues,
    (first, broken): (HloMeaning, HloMeaning),
    (at, draw): (int, int),
    (size, bits): ((u64, u64), int),
) -> LastValues {
    LastValues {
        greedy: greedy_by(v.temperature, v.top_k, line_of(Element::U32, size)),
        first,
        drawn: drawn_by(
            (v.top_p, v.min_p),
            kept_by(v, size, bits),
            log_weight_by(v, size),
            draw,
            size,
        ),
        broken,
        at,
    }
}

/// The token of each row: the first of the largest logits where the settings are greedy, else the
/// one that wins the race among those that the cuts leave. `more` are that first and whether a
/// logit is no number. With it the numbers of the clamp and of the draw.
fn chosen_token(
    b: &mut ModuleBuilder,
    x: CutInputs,
    (word, position): (&[Val], Val),
    more: (Val, Val),
    size: (u64, u64, u32),
) -> (r: Result<(Val, Ghost<(int, int)>), EmitError>)
    requires
        word@.len() == 7 && x.top_p == word@[2] && x.min_p == word@[3],
        1 <= size.1 <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        ({
            let n = (size.0, size.1);
            old(b).wf() && has_cut_inputs(*old(b), x, n) && old(b).has(position) && old(b).type_of(
                position,
            ).shape == seq![size.0, 1] && old(b).has(more.0) && old(b).has(more.1) && old(
                b,
            ).type_of(more.0) == line_of(Element::I32, n) ==> (r matches Ok(v) ==> {
                let last = last_of(
                    cut_values(*old(b), x),
                    (old(b).m(more.0), old(b).m(more.1)),
                    v.1@,
                    (n, size.2 as int),
                );
                &&& final(b).has(v.0) && final(b).type_of(v.0) == (Ty {
                    element: Element::I64,
                    shape: seq![size.0, 1],
                })
                &&& all_between(final(b).m(v.0), -2, size.1 - 1)
                &&& final(b).m(v.0) == token_by(last, size.0, size.1)
            })
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let n = (size.0, size.1);
    let ghost v = cut_values(*b, x);
    let (kept, log_weight, signed_top_k) = kept_by_cuts(b, x, size)?;
    let (token, draw) = drawn_token(b, word, position, kept, log_weight, n)?;
    // Greedy goes before that.
    let greedy = is_greedy(b, x.temperature, (x.top_k, signed_top_k), Ghost(n))?;
    let ghost ms = (b.m(greedy), b.m(token));
    let r = last_lines(b, (greedy, more.0, token, more.1), n)?;
    let ghost mut at: int = 0;
    proof {
        if old(b).wf() && old(b).has(more.0) && old(b).has(more.1) && old(b).type_of(more.0)
            == line_of(Element::I32, n) {
            at =
            lemma_which_token(
                b.m(r),
                ms.0,
                old(b).m(more.0),
                ms.1,
                old(b).m(more.1),
                size.0,
                size.1,
            ).at;
        }
    }
    Ok((r, Ghost((at, draw@))))
}

/// **The two halves together**: a token that is made so of these inputs is the operator's.
proof fn lemma_read_and_chosen(
    b: ModuleBuilder,
    (x, first, broken): (CutInputs, Val, Val),
    given: (HloMeaning, HloMeaning, HloMeaning),
    of: (Element, Element),
    numbers: (int, int),
    (size, bits): ((u64, u64), int),
)
    requires
        b.wf() && are_read(b, (x, first, broken), (given.0, given.1), of.0, size),
        1 <= size.1 <= 0x10_0000 && (of.0 is Bf16 || of.0 is F32) && bits == width_of(of.0),
        typed_as(given.0, grid_of(of.0, size)),
        typed_as(given.1, Ty { element: Element::U32, shape: seq![size.0, 7] }),
        typed_as(given.2, Ty { element: of.1, shape: seq![size.0, 1] }),
    ensures
        ({
            let last = last_of(cut_values(b, x), (b.m(first), b.m(broken)), numbers, (size, bits));
            &&& lowers::<Sample>(
                seq![size.1 as nat],
                size.0 as int,
                seq![
                    OperandMeaning::Rows(given.0),
                    OperandMeaning::Rows(given.1),
                    OperandMeaning::Rows(given.2),
                ],
                token_by(last, size.0, size.1),
            )
            &&& draws(size, given, token_by(last, size.0, size.1))
        }),
{
    reveal(are_read);
    let v = cut_values(b, x);
    let last = last_of(v, (b.m(first), b.m(broken)), numbers, (size, bits));
    b.lemma_typed_as(x.logits);
    b.lemma_typed_as(x.top_k);
    b.lemma_typed_as(x.top_p);
    lemma_sampled(size, given, of, v, last, numbers.1);
}

/// `coral/sample`, words vocab; inputs logits, seven settings words, position. -1: the settings
/// leave no token. -2: a logit is not finite, which is outside the operator.
///
/// **Whatever the inputs hold, the number is from -2 to below the vocabulary**, on every chip. And
/// where the settings ask for greedy decoding it is the first of the largest logits, over the exact
/// reals (`lowers`). **Elsewhere it is a token that the settings' cuts allow** (`draws`), whatever
/// the random numbers are; which one, and how often, is not said.
///
/// # Errors
/// Inputs that do not fit the words, and settings that are no u32: as an i32 a temperature below 0
/// is a number below 0, which the operator does not take for 0 and this text would.
pub(crate) fn sample(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![rows, 1],
            })
            &&& words@[0] <= i32::MAX && all_between(final(b).m(v), -2, words@[0] - 1)
            &&& words@.len() == 1 && takes_its_inputs(*old(b), inputs@, rows, words@[0])
            &&& lowers::<Sample>(
                seq![words@[0] as nat],
                rows as int,
                seq![
                    OperandMeaning::Rows(old(b).m(inputs@[0].val())),
                    OperandMeaning::Rows(old(b).m(inputs@[1].val())),
                    OperandMeaning::Rows(old(b).m(inputs@[2].val())),
                ],
                final(b).m(v),
            )
            &&& draws(
                (rows, words@[0]),
                (
                    old(b).m(inputs@[0].val()),
                    old(b).m(inputs@[1].val()),
                    old(b).m(inputs@[2].val()),
                ),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ((logits, settings, position), bits) = inputs_of(b, words, rows, inputs)?;
    let vocab = words[0];
    let size = (rows, vocab);
    let (x, word, more) = read_inputs(b, (logits, settings), size)?;
    let ghost read = *b;
    let (r, numbers) = chosen_token(b, x, (&word, position), more, (rows, vocab, bits))?;
    proof {
        if old(b).wf() {
            let was = *old(b);
            was.lemma_typed_as(logits);
            was.lemma_typed_as(settings);
            was.lemma_typed_as(position);
            let ms = (was.m(logits), was.m(settings), was.m(position));
            let of = (was.type_of(logits).element, was.type_of(position).element);
            lemma_read_and_chosen(read, (x, more.0, more.1), ms, of, numbers@, (size, bits as int));
        }
    }
    Ok(r)
}

/// The token of each row out of `from`: whether it is greedy, the first of its largest logits, the
/// token drawn or -1, and whether a logit is no number. `[rows, 1]` in i64.
fn last_lines(b: &mut ModuleBuilder, from: (Val, Val, Val, Val), size: (u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        1 <= size.1 <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(from.1) && old(b).has(from.3) && old(b).type_of(from.1) == (Ty {
            element: Element::I32,
            shape: seq![size.0],
        }) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![size.0, 1],
            })
            &&& all_between(final(b).m(v), -2, size.1 - 1)
            &&& exists|at: int|
                final(b).m(v) == #[trigger] token_by(
                    LastValues {
                        greedy: old(b).m(from.0),
                        first: old(b).m(from.1),
                        drawn: old(b).m(from.2),
                        broken: old(b).m(from.3),
                        at,
                    },
                    size.0,
                    size.1,
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (greedy, first, drawn, broken) = from;
    let token = b.select(greedy, first, drawn)?;
    let ghost m_token = b.m(token);
    let r = given(b, token, broken, size)?;
    proof {
        if old(b).wf() && old(b).has(from.1) && old(b).has(from.3) && old(b).type_of(from.1) == (
        Ty { element: Element::I32, shape: seq![size.0] }) {
            let at = lemma_which_lines(b.m(r), m_token, old(b).m(broken), size.0, size.1);
            let v = LastValues {
                greedy: old(b).m(greedy),
                first: old(b).m(first),
                drawn: old(b).m(drawn),
                broken: old(b).m(broken),
                at,
            };
            assert(b.m(r) == token_by(v, size.0, size.1));
        }
    }
    Ok(r)
}

/// `token`, `[rows]` in i32, as the operator gives it: -2 for a `broken` row, `[rows, 1]` in i64.
fn given(b: &mut ModuleBuilder, token: Val, broken: Val, size: (u64, u64)) -> (r: Result<
    Val,
    EmitError,
>)
    requires
        1 <= size.1 <= MOST_TOKENS,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(token) && old(b).type_of(token) == (Ty {
            element: Element::I32,
            shape: seq![size.0],
        }) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I64,
                shape: seq![size.0, 1],
            })
            &&& all_between(final(b).m(v), -2, size.1 - 1)
            &&& exists|at: int|
                final(b).m(v) == #[trigger] given_lines(
                    old(b).m(token),
                    old(b).m(broken),
                    at,
                    size.0,
                    size.1,
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let (rows, vocab) = size;
    let one = put(b, broken, -2, token)?;
    // It is within them already, by what the floats are. Now it is so by the integers alone.
    let one = b.clamp(one, -2, vocab as i64 - 1)?;
    let ghost before = b.m(one);
    let wide = b.convert(one, Element::I64)?;
    let ghost (middle, there) = (b.m(wide), b.type_of(wide));
    let r = b.reshape(wide, &[rows, 1])?;
    proof {
        if old(b).wf() && old(b).has(token) && old(b).type_of(token) == (Ty {
            element: Element::I32,
            shape: seq![rows],
        }) {
            assert([rows, 1]@ =~= seq![rows, 1]);
            assert(seq![rows].len() != seq![rows, 1u64].len());
            lemma_convert_between(before, -2, vocab - 1, there);
            lemma_reshape_between(middle, -2, vocab - 1, b.type_of(r));
            assert(b.m(r) == given_lines(
                old(b).m(token),
                old(b).m(broken),
                one.0 as int,
                rows,
                vocab,
            ));
        }
    }
    Ok(r)
}

/// Whether one of a row's f32 bits, `[rows, n]`, is of an infinity or of no number: `[rows]`.
fn not_finite(b: &mut ModuleBuilder, bits: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(bits);
            let each = Ty { element: Element::Bool, shape: of.shape };
            let to = Ty { element: Element::Bool, shape: lengths_left(of.shape, seq![1usize]) };
            old(b).has(bits) && final(b).has_as(
                v,
                to,
                means::reduce(
                    Fold::Maximum,
                    seq![1usize],
                    means::is_none(old(b).m(bits), each),
                    to,
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let endless = b.is_none(bits)?;
    let r = b.reduce(Fold::Maximum, endless, &[1])?;
    proof {
        assert([1usize]@ =~= seq![1usize]);
    }
    Ok(r)
}

/// Whether a setting of these f32 bits counts as 0: it is 0, below 0, infinite or no number.
fn at_most_zero(b: &mut ModuleBuilder, bits: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(bits);
            old(b).has(bits) && final(b).has_as(
                v,
                Ty { element: Element::Bool, shape: of.shape },
                zero_by(old(b).m(bits), of),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let zero = is(b, bits, Order::Eq, 0)?;
    let other = is(b, bits, Order::Ge, INFINITE)?;
    b.binary(BinaryOperation::Or, zero, other)
}

/// For each row of `x`, `[rows, n]` with no NaN: the first index of its largest element, i32, and
/// that element. Both `[rows]`.
fn first_of_largest(b: &mut ModuleBuilder, x: Val) -> (r: Result<(Val, Val), EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x).element is F32 ==> (r matches Ok(found)
            ==> {
            let rows = old(b).type_of(x).shape[0];
            &&& final(b).has(found.0) && final(b).type_of(found.0) == (Ty {
                element: Element::I32,
                shape: seq![rows],
            })
            &&& finds_first(final(b).m(found.0), old(b).m(x))
            &&& final(b).m(found.0) == first_by(old(b).m(x), rows, old(b).type_of(x).shape[1])
            &&& final(b).has(found.1) && final(b).type_of(found.1) == (Ty {
                element: Element::F32,
                shape: seq![rows],
            })
            &&& has_largest(final(b).m(found.1), old(b).m(x))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = b.shape(x);
    if shape.len() != 2 {
        return refuse("sample", "no rows");
    }
    let (rows, n) = (shape[0], shape[1]);
    if n == 0 || n > i32::MAX as u64 {
        return refuse("sample", "rows of no elements, or of more than an i32 counts");
    }
    let largest = b.reduce(Fold::Maximum, x, &[1])?;
    let each = b.broadcast(largest, &[rows, n], &[0])?;
    let is_largest = b.compare(Order::Eq, x, each)?;
    let index = b.iota(Element::I32, &[rows, n], 1)?;
    let behind = b.constant(Number::Int(n as i64), Element::I32, &[rows, n])?;
    let index = b.select(is_largest, index, behind)?;
    let first = b.reduce(Fold::Minimum, index, &[1])?;
    proof {
        if old(b).wf() && old(b).has(x) && old(b).type_of(x).element is F32 {
            assert(old(b).type_of(x).shape =~= seq![rows, n]);
            assert([rows, n]@ =~= seq![rows, n]);
            assert([1usize]@ =~= seq![1usize] && [0usize]@ =~= seq![0usize]);
            lemma_one_line_left(rows, n);
            old(b).lemma_typed_as(x);
            assert(b.m(first) == first_by(old(b).m(x), rows, n));
            lemma_finds_first(old(b).m(x), rows, n);
            lemma_has_largest(old(b).m(x), rows, n);
        }
    }
    Ok((first, largest))
}

} // verus!
