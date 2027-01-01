//! Which experts a row takes, and with which weights.
use super::{fused::shared_gate, names, refuse};
use crate::builder::ModuleBuilder;
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::checked::{
    given_on::{lemma_first_too, lemma_of_given, lowers_on_first},
    note::is_rows,
    routed::is_gate_for_all,
};
use crate::emit::dense::{exact_enough, format, in_format, row_value};
#[cfg(verus_keep_ghost)]
use crate::emit::{all_had, is_given, meanings};
use crate::emit::{bits_of_the_first_chip, have_all, rows_of_the_first_chip, OperatorInput};
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
use crate::meaning::HloMeaning;
use crate::proofs::{experts::weights::WeightSizes, operators::ProvedOperator};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    experts::{choice::*, gated_nodes::lemma_gates_as_first, weights::*},
    given_bits::{counts_given, lemma_integers_given, numbers_given},
    norm::lemma_one_line_left,
    rows::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::weights::ExpertWeights;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// `coral/expert-choice`, ranked by a softmax and without groups: the numbers of the `chosen`
/// experts with the largest logits, `[rows, chosen]` in i32, the best first. Of two with equal
/// logits the one with the lower number goes first. The softmax keeps the order of the logits.
/// Numbers below 2^-126 in size may count as 0 on a chip, and then as equal: that is within the
/// operator's slack, and all else is the exact choice.
///
/// **The numbers are sorted by integers** that stand in the logits' order
/// ([`crate::ir::Operation::RankKey`]). Of integers every two can be compared, whatever bits a row
/// has. So the sort is an order of the experts' numbers also in a row that is not finite: each is
/// below `experts`, and no two are alike. A sort by the logits themselves would have no order where
/// one is no number.
///
/// **A logit that is no number goes first**, whatever its sign. Then the row takes that expert, its
/// share is no number and so is the row, and no token comes of it. Left out, the row would go on
/// with the others as if it were well: the shares are those of the chosen ones alone.
///
/// **A logit that is no number goes first**, whatever its sign. Then the row takes that expert, its
/// share is no number and so is the row, and no token comes of it. Left out, the row would go on
/// with the others as if it were well: the shares are those of the chosen ones alone.
///
/// # Errors
/// Another score or groups, or inputs that do not fit.
pub(crate) fn choice(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (experts, chosen) = (words@[0], words@[1]);
            &&& words@ == seq![experts, chosen, 0, 1, 1] && 1 <= chosen <= experts <= i32::MAX
            &&& inputs@.len() == 1 && inputs@[0] is Rows && old(b).has(inputs@[0].val())
            &&& is_logits(old(b).type_of(inputs@[0].val()), rows, experts)
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I32,
                shape: seq![rows, chosen],
            })
            &&& takes_experts(final(b).m(v), experts as nat, chosen as nat)
            &&& takes_largest(final(b).m(v), old(b).m(inputs@[0].val()), chosen as nat)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "expert-choice";
    let softmax = words.len() == 5 && words[2] == 0 && words[3] == 1 && words[4] == 1;
    if !softmax || inputs.len() != 1 {
        return refuse(AT, "the words are not of a softmax without groups");
    }
    let (experts, chosen) = (words[0], words[1]);
    if chosen == 0 || chosen > experts || experts > i32::MAX as u64 {
        return refuse(AT, "it takes no expert, or more than there are");
    }
    let logits = row_value(b, AT, inputs[0], rows, experts)?;
    if !is_float(b.element(logits)) {
        return refuse(AT, "logits that are no floats");
    }
    let made = largest(b, (rows, experts, chosen), logits)?;
    proof {
        assert(words@ =~= seq![experts, chosen, 0u64, 1, 1]);
    }
    Ok(made)
}

/// The numbers of the `chosen` largest of each row of `x`, `[rows, experts]`, as [`choice`] says it
/// of the logits.
pub(super) fn largest(
    b: &mut ModuleBuilder,
    (rows, experts, chosen): (u64, u64, u64),
    x: Val,
) -> (r: Result<Val, EmitError>)
    requires
        1 <= chosen <= experts <= i32::MAX,
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && is_logits(old(b).type_of(x), rows, experts) ==> (
        r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == (Ty {
                element: Element::I32,
                shape: seq![rows, chosen],
            })
            &&& takes_experts(final(b).m(v), experts as nat, chosen as nat)
            &&& takes_largest(final(b).m(v), old(b).m(x), chosen as nat)
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape: [u64; 2] = [rows, experts];
    let ghost was = *b;
    let numbers = b.iota(Element::I32, &shape, 1)?;
    let ghost m_numbers = b.m(numbers);
    // The bits of the f32 of the same number, as the sampler orders a row's logits. A bf16 number
    // has 0 in the lower half of them.
    let same = exact_enough(b, x)?;
    let ghost m_same = b.m(same);
    let own = b.bits_as(same, Element::U32)?;
    let ghost m_own = b.m(own);
    let key = b.rank_key(x, own, true)?;
    let ghost (m_key, laid) = (b.m(key), *b);
    let ranked = b.sort_descending(key, &[numbers])?;
    let (first, all) = (ranked[0], ranked[1]);
    let ghost m_all = b.m(all);
    let made = b.slice(all, 1, 0, chosen)?;
    proof {
        if was.wf() && was.has(x) && is_logits(was.type_of(x), rows, experts) {
            let s = ChoiceSizes { rows, experts, chosen };
            let given = was.type_of(x);
            assert(shape@ =~= seq![rows, experts]);
            was.lemma_typed_as(x);
            b.lemma_typed_as(same);
            b.lemma_typed_as(key);
            assert(m_key == s.key(was.m(x), m_same));
            let xs = seq![key] + [numbers]@;
            assert(xs[1] == numbers && laid.type_of(xs[1]) == s.each(Element::I32));
            assert(m_all == means::sorted(first.0 as int, m_key, m_numbers, s.each(Element::I32)));
            assert(seq![rows, experts].update(1, (chosen - 0) as u64) =~= seq![rows, chosen]);
            assert(b.m(made) == s.chosen_by(first.0 as int, m_key));
            s.lemma_takes_experts(first.0 as int, m_key);
            s.lemma_takes_largest(first.0 as int, was.m(x), m_same, given);
        }
    }
    Ok(made)
}

/// The exponentials of `x`, `[rows, n]`, less each row's `most`, `[rows]`.
fn powers_less(b: &mut ModuleBuilder, x: Val, most: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).has(most) && old(b).type_of(most).element == old(
            b,
        ).type_of(x).element ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            old(b).type_of(x),
            less_most(old(b).m(x), old(b).m(most), old(b).type_of(x)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = slice_to_vec(b.shape(x));
    let rows: [usize; 1] = [0];
    proof {
        assert(rows@ =~= seq![0usize]);
    }
    let most = b.broadcast(most, &shape, &rows)?;
    let less = b.binary(BinaryOperation::Subtract, x, most)?;
    b.unary(UnaryOperation::Exponential, less)
}

/// The calls of [`weights`]: the shares of the taken experts in f32, times the factor.
fn shares_of(
    b: &mut ModuleBuilder,
    (logits, ids): (Val, Val),
    normalized: bool,
    factor: (i64, u64),
    s: Ghost<WeightSizes>,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(logits) && old(b).has(ids) && old(b).type_of(logits) == s@.each(
            s@.experts,
        ) && old(b).type_of(ids).shape == seq![s@.rows, s@.chosen] && s@.normalized == normalized
            && s@.factor == factor ==> (r matches Ok(v) ==> final(b).has_as(
            v,
            s@.each(s@.chosen),
            s@.shares(old(b).m(logits), old(b).m(ids)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let some = slice_to_vec(b.shape(ids));
    let (along, each): ([usize; 1], [usize; 1]) = ([1], [0]);
    proof {
        lemma_one_line_left(s@.rows, s@.chosen);
        lemma_one_line_left(s@.rows, s@.experts);
        assert(along@ =~= seq![1usize] && each@ =~= seq![0usize]);
    }
    let taken = b.take_along(logits, ids)?;
    let among = if normalized {
        taken
    } else {
        logits
    };
    let most = b.reduce(Fold::Maximum, among, &along)?;
    // With `normalized` both are of the chosen ones, worked out twice. It stays so: the plans pin
    // this text by its digest.
    let parts = powers_less(b, taken, most)?;
    let all = powers_less(b, among, most)?;
    let whole = b.reduce(Fold::Add, all, &along)?;
    let whole = b.broadcast(whole, &some, &each)?;
    let shares = b.binary(BinaryOperation::Divide, parts, whole)?;
    let factor = b.constant(Number::Ratio(factor.0, factor.1), Element::F32, &some)?;
    let shares = b.binary(BinaryOperation::Multiply, shares, factor)?;
    Ok(shares)
}

/// `coral/expert-weights` of a softmax: the share of each chosen expert, `[rows, chosen]`, times
/// the factor. The shares of all experts add up to 1, or with `normalized` those of the chosen
/// ones. `exp(l) / sum(exp)` is the same whatever is taken off every logit, so the largest is, and
/// no exponential overflows.
///
/// # Errors
/// Another score, or inputs that do not fit.
pub(crate) fn weights(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[1]]
            &&& lowers::<ExpertWeights>(
                attr_words(words@),
                rows as int,
                meanings(*old(b), inputs@),
                final(b).m(v),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "expert-weights";
    if words.len() != 7 || inputs.len() != 2 || words[2] != 0 || words[3] > 1 {
        return refuse(AT, "the words are not of a softmax");
    }
    let (experts, chosen, normalized) = (words[0], words[1], words[3] == 1);
    if chosen == 0 || chosen > experts {
        return refuse(AT, "it weighs no expert, or more than there are");
    }
    if words[4] > i64::MAX as u64 || words[5] == 0 {
        return refuse(AT, "the factor is too large, or no fraction");
    }
    let (up, under) = (words[4] as i64, words[5]);
    let stored = format(AT, words[6])?;
    let ghost was = *b;
    let given = row_value(b, AT, inputs[0], rows, experts)?;
    let ids = row_value(b, AT, inputs[1], rows, chosen)?;
    names(b, AT, ids)?;
    let logits = exact_enough(b, given)?;
    let ghost m_logits = b.m(logits);
    let ghost sizes = WeightSizes { rows, experts, chosen, normalized, factor: (up, under) };
    let shares = shares_of(b, (logits, ids), normalized, (up, under), Ghost(sizes))?;
    let ghost m_shares = b.m(shares);
    let made = in_format(b, shares, stored)?;
    proof {
        if was.wf() {
            let s = sizes;
            let ws = attr_words(words@);
            assert(m_shares == s.shares(m_logits, was.m(ids)));
            was.lemma_typed_as(given);
            was.lemma_typed_as(ids);
            b.lemma_typed_as(logits);
            b.lemma_typed_as(made);
            assert(ws =~= words_of(s, ws.last()));
            lemma_weights(
                ws,
                s,
                (was.m(given), was.m(ids)),
                (m_logits, b.m(made)),
                (was.type_of(given).element, stored),
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(was.m(given)),
                OperandMeaning::Rows(was.m(ids)),
            ]);
        }
    }
    Ok(made)
}

/// **The first chip's choice, on every chip**, with the note of it.
///
/// # Errors
/// Those of [`choice`].
pub(crate) fn choice_for_all(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    if b.chips() == 0 {
        return refuse("expert-choice", "a mesh of no chips");
    }
    let ghost was = *b;
    let own = choice(b, words, rows, inputs)?;
    let logits = match inputs[0] {
        OperatorInput::Rows(v) | OperatorInput::Flat(v) => v,
    };
    let ghost laid = *b;
    let value = b.given_by_the_first_chip(own)?;
    proof {
        laid.lemma_typed_as(own);
        lemma_integers_given(b.m(value), laid.m(own), laid.type_of(own), was.on() as int);
    }
    note_choice(b, words, rows, (logits, Ghost(laid.m(own))), value);
    Ok(value)
}

/// The note of a choice that went to all, which every chip has as the first one made it.
fn note_choice(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    (logits, own): (Val, Ghost<HloMeaning>),
    value: Val,
)
    requires
        old(b).wf() && old(b).on() > 0,
        old(b).has(logits) && old(b).has(value),
        words@ == seq![words@[0], words@[1], 0, 1, 1],
        1 <= words@[1] <= words@[0] <= i32::MAX,
        is_logits(old(b).type_of(logits), rows, words@[0]),
        old(b).type_of(value) == (Ty { element: Element::I32, shape: seq![rows, words@[1]] }),
        typed_as(own@, old(b).type_of(value)),
        takes_experts(own@, words@[0] as nat, words@[1] as nat),
        takes_largest(own@, old(b).m(logits), words@[1] as nat),
        counts_given(old(b).m(value), own@, old(b).on() as int),
    ensures
        final(b).grows(*old(b)),
        final(b).wf() && final(b).has(value),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    proof {
        reveal(LoweringNote::holds);
        b.lemma_typed_as(logits);
        lemma_chooses_for_all(
            (b.m(value), own@, b.m(logits)),
            (b.on() as int, rows),
            (words@[0], words@[1]),
            b.type_of(logits),
        );
    }
    b.note(
        LoweringNote::Experts {
            words: slice_to_vec(words),
            rows,
            logits,
            bias: None,
            by_owner: false,
            value,
        },
    );
}

/// The note of weights that the first chip made of its own choice, which is the one that all have
/// now: `own` is what each chip made, and `value` the first one's, on all.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn note_weights(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    (logits, ids): (Val, Val),
    (own, value): (Val, Val),
)
    requires
        old(b).wf() && old(b).has(logits) && old(b).has(ids),
        old(b).has(own) && old(b).has(value) && old(b).type_of(own) == old(b).type_of(value),
        is_rows(old(b).type_of(value), rows) && float_format(old(b).type_of(value).element),
        lowers_on_first::<ExpertWeights>(
            attr_words(words@),
            (old(b).on() as int, rows as int),
            seq![OperandMeaning::Rows(old(b).m(logits)), OperandMeaning::Rows(old(b).m(ids))],
            old(b).m(own),
        ),
        numbers_given(old(b).m(value), old(b).m(own), old(b).on() as int),
    ensures
        final(b).grows(*old(b)),
{
    let mut operands: Vec<OperatorInput> = Vec::new();
    operands.push(OperatorInput::Rows(logits));
    operands.push(OperatorInput::Rows(ids));
    proof {
        reveal(LoweringNote::holds);
        let now = b.values();
        assert(operands@.map_values(|x: OperatorInput| now.operand(x)) =~= seq![
            OperandMeaning::Rows(b.m(logits)),
            OperandMeaning::Rows(b.m(ids)),
        ]);
    }
    b.note(
        LoweringNote::GivenOn {
            of: ProvedOperator::ExpertWeights,
            words: slice_to_vec(words),
            rows,
            operands,
            own,
            value,
        },
    );
}

/// The note of a gate that went to all.
fn note_gate(b: &mut ModuleBuilder, (x, share): (Val, Val), value: Val)
    requires
        old(b).wf() && is_gate_for_all(old(b).values(), x, share, value),
    ensures
        final(b).grows(*old(b)),
{
    proof {
        reveal(LoweringNote::holds);
    }
    b.note(LoweringNote::GateForAll { x, share, value });
}

/// What the first chip gives to all of a row's experts.
pub(crate) struct ChosenForAll {
    /// Their numbers.
    pub ids: Val,
    /// Their weights.
    pub weights: Val,
    /// How far the row opens the shared expert, where one goes with them.
    pub gate: Option<Val>,
}

/// **The first chip's choice and its weights, on every chip, in one sum over them**, with their
/// notes: that chip weighs its own choice, which is the one that all have then. With `gate`, the
/// rows and the line of weights of a shared expert's gate, that goes with them.
///
/// # Errors
/// Those of [`choice`], [`weights`] and [`shared_gate`].
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
pub(crate) fn chosen_for_all(
    b: &mut ModuleBuilder,
    (words, weigh): (&[u64], &[u64]),
    rows: u64,
    scores: OperatorInput,
    gate: Option<(Val, Val)>,
) -> (r: Result<ChosenForAll, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(all) ==> final(b).has(all.ids) && final(b).has(all.weights),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    const AT: &str = "expert-choice";
    b.has_right_books();
    if b.chips() == 0 {
        return refuse(AT, "a mesh of no chips");
    }
    if let Some((x, share)) = gate {
        if !b.knows(x) || !b.knows(share) {
            return refuse(AT, "the module has no such value");
        }
    }
    if weigh.len() < 2 || words.len() < 2 || weigh[1] != words[1] {
        return refuse(AT, "weights of another number of experts");
    }
    let ghost was = *b;
    let ghost chips = was.on() as int;
    let logits = match scores {
        OperatorInput::Rows(v) | OperatorInput::Flat(v) => v,
    };
    let ids = choice(b, words, rows, &[scores])?;
    let ghost chosen = *b;
    let taken = weights(b, weigh, rows, &[scores, OperatorInput::Rows(ids)])?;
    let ghost weighed = *b;
    if !matches!(b.element(taken), Element::F32) {
        return refuse(AT, "weights that are no f32");
    }
    let mut own: Vec<Val> = Vec::new();
    own.push(ids);
    own.push(taken);
    if let Some((x, share)) = gate {
        let open = shared_gate(b, x, share)?;
        own.push(open);
    }
    let ghost made = *b;
    assert(forall|j: int| 0 <= j < own@.len() ==> made.has(#[trigger] own@[j]));
    let given = rows_of_the_first_chip(b, own.as_slice())?;
    if given.len() != own.len() {
        return refuse(AT, "another number of parts than were given");
    }
    let ghost sent = *b;
    proof {
        assert(own@[0] == ids && own@[1] == taken);
        assert(sent.has(given@[0]) && sent.has(given@[1]));
        assert(is_given(sent.m(given@[0]), made.m(ids), made.type_of(ids), chips));
        assert(is_given(sent.m(given@[1]), made.m(taken), made.type_of(taken), chips));
        chosen.lemma_typed_as(ids);
        sent.lemma_typed_as(given@[0]);
    }
    note_choice(b, words, rows, (logits, Ghost(chosen.m(ids))), given[0]);
    proof {
        assert(meanings(chosen, [scores, OperatorInput::Rows(ids)]@) =~= seq![
            OperandMeaning::Rows(was.m(logits)),
            OperandMeaning::Rows(chosen.m(ids)),
        ]);
        lemma_of_given::<ExpertWeights>(
            attr_words(weigh@),
            (chips, rows),
            (words@[0], words@[1]),
            was.m(logits),
            (sent.m(given@[0]), chosen.m(ids)),
            weighed.m(taken),
        );
    }
    note_weights(b, weigh, rows, (logits, given[0]), (taken, given[1]));
    let mut open: Option<Val> = None;
    if let Some((x, share)) = gate {
        proof {
            assert(is_given(sent.m(given@[2]), made.m(own@[2]), made.type_of(own@[2]), chips));
            made.lemma_typed_as(own@[2]);
            lemma_gates_as_first(
                (sent.m(given@[2]), made.m(own@[2])),
                (was.m(x), was.m(share)),
                (chips, was.type_of(x).shape[0]),
            );
        }
        note_gate(b, (x, share), given[2]);
        open = Some(given[2]);
    }
    Ok(ChosenForAll { ids: given[0], weights: given[1], gate: open })
}

/// **The first chip's weights, on every chip**, with the note of it: each chip weighs its part of
/// the experts by them, before the parts are added up, so all have to have the same bits.
///
/// # Errors
/// Those of [`weights`].
pub(crate) fn weights_for_all(
    b: &mut ModuleBuilder,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> final(b).has(v),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    if !have_all(b, inputs) || b.chips() == 0 {
        return refuse("expert-weights", "the module has no such value, or its mesh no chip");
    }
    let ghost was = *b;
    let own = weights(b, words, rows, inputs)?;
    if !is_float(b.element(own)) {
        return refuse("expert-weights", "weights that are no floats");
    }
    proof {
        lemma_first_too::<ExpertWeights>(
            attr_words(words@),
            (was.on() as int, rows as int),
            meanings(was, inputs@),
            b.m(own),
        );
    }
    let value = bits_of_the_first_chip(b, own)?;
    let note = LoweringNote::GivenOn {
        of: ProvedOperator::ExpertWeights,
        words: slice_to_vec(words),
        rows,
        operands: slice_to_vec(inputs),
        own,
        value,
    };
    proof {
        reveal(LoweringNote::holds);
        reveal(all_had);
        let now = b.values();
        assert forall|a: int| 0 <= a < inputs@.len() implies now.has((#[trigger] inputs@[a]).val())
            && now.operand(inputs@[a]) == inputs@[a].meaning(was) by {
            b.lemma_keeps(was, inputs@[a].val());
        }
        assert(inputs@.map_values(|x: OperatorInput| now.operand(x)) =~= meanings(was, inputs@));
    }
    b.note(note);
    Ok(value)
}

} // verus!
