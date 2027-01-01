//! Products, norms, sums and gated activations.
use super::super::{have_all, NormInput, OperatorInput};
#[cfg(verus_keep_ghost)]
use super::super::{all_had, meanings};
use super::{
    exact_enough, flat_value, format, in_format, norm_input, refuse, row_value, sigmoid, times,
    turned,
};
use crate::builder::{same_element, ModuleBuilder};
use crate::checked::note::LoweringNote;
use crate::ir::{is_float, BinaryOperation, Element, Fold, Number, UnaryOperation, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{ops::lengths, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    add::*,
    elements::{lemma_added_no_integer, no_integer, same_numbers},
    gated::*,
    norm::*,
    product::*,
    rows::*,
};
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    linear::{Add, Matmul},
    norm::RmsNorm,
};
use vstd::prelude::*;

verus! {

/// `coral/matmul`, words places, out, in, format: the products of each row with the weight's `out`
/// rows of `in`.
pub fn matmul(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * words@[1]) as u64,
            ]
            &&& lowers::<Matmul>(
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

    if words.len() != 4 || inputs.len() != 2 {
        return refuse("matmul", "not four words and two inputs");
    }
    let (places, out, inner, stored) = (words[0], words[1], words[2], words[3]);
    let ghost was = *b;
    let taken = times("matmul", &[places, inner])?;
    let x = row_value(b, "matmul", inputs[0], rows, taken)?;
    let weight = flat_value(b, "matmul", inputs[1], &[out, inner])?;
    if !is_float(b.element(x)) {
        return refuse("matmul", "rows that are no floats");
    }
    let all = times("matmul", &[rows, places])?;
    let lines = b.reshape(x, &[all, inner])?;
    let ghost m_lines = b.m(lines);
    let (none, along): ([usize; 0], [usize; 1]) = ([], [1]);
    proof {
        lemma_sizes(places, inner);
        lemma_sizes(rows, places);
        lemma_sizes(places, out);
        lemma_one_line_left(all, inner);
        lemma_one_line_left(out, inner);
        assert(none@ =~= Seq::empty() && along@ =~= seq![1usize]);
        assert(none@ + along@ =~= seq![1usize]);
        assert([all, inner]@ =~= seq![all, inner] && [out, inner]@ =~= seq![out, inner]);
        assert(lengths(seq![all, inner], none@) + seq![all] + seq![out] =~= seq![all, out]);
    }
    let sums = b.dot(lines, weight, (&none, &none), (&along, &along), Element::F32)?;
    let ghost m_sums = b.m(sums);
    let element = format("matmul", stored)?;
    let sums = in_format(b, sums, element)?;
    let ghost m_out_lines = b.m(sums);
    let length = times("matmul", &[places, out])?;
    let made = b.reshape(sums, &[rows, length])?;
    proof {
        if was.wf() {
            let takes = was.type_of(x).element;
            let v = ProductValues {
                x: was.m(x),
                weight: was.m(weight),
                lines: m_lines,
                out_lines: m_out_lines,
                out: b.m(made),
            };
            assert([rows, length]@ =~= seq![rows, length]);
            assert(m_sums == products(all, out, m_lines, was.m(weight)));
            was.lemma_typed_as(x);
            was.lemma_typed_as(weight);
            b.lemma_typed_as(lines);
            b.lemma_typed_as(sums);
            b.lemma_typed_as(made);
            lemma_matmul(
                attr_words(words@),
                v,
                ProductSizes { rows, places, out, inner },
                takes,
                element,
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(v.x),
                OperandMeaning::Flat(v.weight),
            ]);
        }
    }
    Ok(made)
}

/// One over the root of the mean square of each of the lines `x`, `lines` of `width` numbers, and
/// the epsilon `over / under`.
pub(super) fn root_factor(
    b: &mut ModuleBuilder,
    x: Val,
    lines: u64,
    width: u64,
    over: i64,
    under: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == lines_of(lines, width) ==> (
        r matches Ok(v) ==> final(b).has_as(
            v,
            one_each(lines),
            one_over_root(lines, width, over, under, old(b).m(x)),
        )),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let squares = b.binary(BinaryOperation::Multiply, x, x)?;
    let sum = b.reduce(Fold::Add, squares, &[1])?;
    let width_of_each = b.constant(Number::Int(width as i64), Element::F32, &[lines])?;
    let mean = b.binary(BinaryOperation::Divide, sum, width_of_each)?;
    let epsilon = b.constant(Number::Ratio(over, under), Element::F32, &[lines])?;
    let under_root = b.binary(BinaryOperation::Add, mean, epsilon)?;
    proof {
        lemma_one_line_left(lines, width);
        assert([lines]@ =~= seq![lines] && [1usize]@ =~= seq![1usize]);
    }
    b.unary(UnaryOperation::Rsqrt, under_root)
}

/// The lines `x`, `lines` of `width` numbers, each over the root of its mean square and the epsilon
/// `over / under`.
fn lines_over_root(
    b: &mut ModuleBuilder,
    x: Val,
    lines: u64,
    width: u64,
    over: i64,
    under: u64,
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) && old(b).type_of(x) == lines_of(lines, width) ==> (
        r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == lines_of(lines, width)
            &&& final(b).m(v) == over_root(lines, width, over, under, old(b).m(x))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let factor = root_factor(b, x, lines, width, over, under)?;
    let factor = b.broadcast(factor, &[lines, width], &[0])?;
    proof {
        assert([lines, width]@ =~= seq![lines, width] && [0usize]@ =~= seq![0usize]);
    }
    b.binary(BinaryOperation::Multiply, x, factor)
}

/// `coral/rms-norm`, words places, width, epsilon as numerator and denominator, format:
/// `x * weight / sqrt(mean(x^2) + epsilon)`.
pub fn rms_norm(
    b: &mut ModuleBuilder,
    norms: NormInput,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![
                rows,
                (words@[0] * words@[1]) as u64,
            ]
            &&& lowers::<RmsNorm>(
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

    if words.len() != 5 || inputs.len() != 2 {
        return refuse("rms-norm", "not five words and two inputs");
    }
    if !have_all(b, inputs) {
        return refuse("rms-norm", "the module has no such value");
    }
    let (places, width, over, under, stored) = (words[0], words[1], words[2], words[3], words[4]);
    if over > i64::MAX as u64 {
        return refuse("rms-norm", "an epsilon of more digits than are kept");
    }
    let over = over as i64;
    if width == 0 || width > i64::MAX as u64 || under == 0 {
        return refuse("rms-norm", "no width that a mean is taken over, or no epsilon");
    }
    let ghost was = *b;
    let length = times("rms-norm", &[places, width])?;
    let given = row_value(b, "rms-norm", inputs[0], rows, length)?;
    let gains = flat_value(b, "rms-norm", inputs[1], &[width])?;
    let all = times("rms-norm", &[rows, places])?;
    proof {
        lemma_sizes(places, width);
        lemma_sizes(rows, places);
    }
    let same = norm_input(b, norms, given)?;
    let ghost m_same = b.m(same);
    let x = b.reshape(same, &[all, width])?;
    let ghost m_x = b.m(x);
    let normed_x = lines_over_root(b, x, all, width, over, under)?;
    let gains_f32 = exact_enough(b, gains)?;
    let ghost m_gains = b.m(gains_f32);
    let weight = b.broadcast(gains_f32, &[all, width], &[1])?;
    let result = b.binary(BinaryOperation::Multiply, normed_x, weight)?;
    let ghost m_result = b.m(result);
    let element = format("rms-norm", stored)?;
    let result = in_format(b, result, element)?;
    let ghost m_lines = b.m(result);
    let made = b.reshape(result, &[rows, length])?;
    proof {
        if was.wf() {
            let (in_x, in_w) = (inputs@[0].val(), inputs@[1].val());
            assert([all, width]@ =~= seq![all, width] && [1usize]@ =~= seq![1usize]);
            assert([rows, length]@ =~= seq![rows, length] && [width]@ =~= seq![width]);
            assert(m_result == normed(all, width, over, under, m_x, m_gains));
            was.lemma_typed_as(in_x);
            was.lemma_typed_as(in_w);
            assert(was.type_of(in_x).shape == rows_of(rows, places, width));
            assert(typed_as(was.m(in_x), was.type_of(in_x)));
            assert(typed_as(was.m(in_w), was.type_of(in_w)));
            b.lemma_typed_as(same);
            b.lemma_typed_as(x);
            b.lemma_typed_as(gains_f32);
            b.lemma_typed_as(result);
            b.lemma_typed_as(made);
            lemma_norm_of_calls(
                attr_words(words@),
                LinedRows { rows, places, width },
                over,
                under,
                NormValues {
                    x: was.m(in_x),
                    weight: was.m(in_w),
                    same: m_same,
                    lines: m_x,
                    gains: m_gains,
                    out_lines: m_lines,
                    out: b.m(made),
                },
                (was.type_of(in_x), was.type_of(in_w)),
                element,
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(was.m(in_x)),
                OperandMeaning::Flat(was.m(in_w)),
            ]);
        }
    }
    Ok(made)
}

/// `coral/add`, words length, count, format: the sum of `count` rows. Where the target's norms read
/// a sum before its rounding, a note says which value that is.
pub fn add(
    b: &mut ModuleBuilder,
    norms: NormInput,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& lowers::<Add>(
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

    if words.len() != 3 {
        return refuse("add", "not three words");
    }
    let (length, terms, stored) = (words[0], words[1], words[2]);
    if inputs.is_empty() {
        return refuse("add", "nothing to add");
    }
    if terms != inputs.len() as u64 {
        return refuse("add", "another number of inputs than the words say");
    }
    if !have_all(b, inputs) {
        return refuse("add", "the module has no such value");
    }
    proof {
        reveal(all_had);
    }
    b.has_right_books();
    let ghost was = *b;
    let ghost xs = inputs@.map_values(|x: OperatorInput| was.m(x.val()));
    let ghost to = Ty { element: Element::F32, shape: seq![rows, length] };
    let first = row_value(b, "add", inputs[0], rows, length)?;
    let mut sum = exact_enough(b, first)?;
    proof {
        if was.wf() {
            lemma_first(b.m(sum), xs);
        }
    }
    let mut k: usize = 1;
    // A sum of two or more, of which the last was no f32 itself.
    let mut summed = false;
    while k < inputs.len()
        invariant
            1 <= k <= inputs@.len() == xs.len(),
            was.wf() && summed ==> no_integer(b.m(sum)),
            was.wf() ==> b.grows(was) && b.has(sum) && b.type_of(sum) == to,
            to == (Ty { element: Element::F32, shape: seq![rows, length] }),
            was == *old(b),
            all_had(was, inputs@),
            xs == inputs@.map_values(|x: OperatorInput| was.m(x.val())),
            was.wf() ==> adds_up(b.m(sum), xs, k as int),
            was.wf() ==> forall|j: int|
                0 <= j < k ==> (#[trigger] inputs@[j]) is Rows && was.type_of(
                    inputs@[j].val(),
                ).shape == to.shape,
        decreases inputs@.len() - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        proof {
            reveal(all_had);
            assert(was.has(inputs@[k as int].val()));
        }
        let x = row_value(b, "add", inputs[k], rows, length)?;
        let narrow = !same_element(b.element(x), Element::F32);
        let x = turned(b, x, Element::F32)?;
        let ghost (m, y) = (b.m(sum), b.m(x));
        sum = b.binary(BinaryOperation::Add, sum, x)?;
        proof {
            if was.wf() {
                lemma_next(m, y, to, xs, k as int);
                if narrow {
                    lemma_added_no_integer(m, y, to);
                }
            }
        }
        summed = narrow;
        k += 1;
    }
    let ghost total = b.m(sum);
    let ghost before = *b;
    let element = format("add", stored)?;
    let made = turned(b, sum, element)?;
    proof {
        if was.wf() {
            let out = b.m(made);
            reveal(has_rows);
            assert(in_floats(total) && in_floats(out)) by {
                reveal(in_floats);
                before.lemma_typed_as(sum);
                b.lemma_typed_as(made);
                reveal(typed_as);
            }
            assert(has_rows(out, rows, length)) by {
                assert forall|w: RunStart| (#[trigger] out(w)).ty.shape == seq![rows, length] by {
                    b.lemma_typed(made, w);
                }
            }
            assert forall|k: int| 0 <= k < xs.len() implies has_rows(
                #[trigger] xs[k],
                rows,
                length,
            ) by {
                let v = inputs@[k].val();
                assert forall|w: RunStart| (#[trigger] xs[k](w)).ty.shape == seq![rows, length] by {
                    was.lemma_typed(v, w);
                }
            }
            lemma_add(attr_words(words@), rows, length, xs, total, out);
            assert(meanings(was, inputs@) =~= xs.map_values(
                |x: HloMeaning| OperandMeaning::Rows(x),
            ));
        }
    }
    if let NormInput::BeforeRounding = norms {
        if summed && !same_element(element, Element::F32) {
            proof {
                reveal(LoweringNote::holds);
                assert(before.has(sum) && b.m(sum) == before.m(sum));
                assert(same_numbers(b.m(sum), b.m(made)));
            }
            b.note(LoweringNote::RoundedSum { sum, value: made });
        }
    }
    Ok(made)
}

/// `coral/gated-silu`, words length, format: `gate * sigmoid(gate) * up`.
pub fn gated_silu(b: &mut ModuleBuilder, words: &[u64], rows: u64, inputs: &[OperatorInput]) -> (r:
    Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v).shape == seq![rows, words@[0]]
            &&& lowers::<GatedSilu>(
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

    if words.len() != 2 || inputs.len() != 2 {
        return refuse("gated-silu", "not two words and two inputs");
    }
    let (length, stored) = (words[0], words[1]);
    let ghost was = *b;
    let given_gate = row_value(b, "gated-silu", inputs[0], rows, length)?;
    let given_up = row_value(b, "gated-silu", inputs[1], rows, length)?;
    let gate = exact_enough(b, given_gate)?;
    let up = exact_enough(b, given_up)?;
    let ghost (m_gate, m_up) = (b.m(gate), b.m(up));
    let open = sigmoid(b, gate)?;
    let ghost m_open = b.m(open);
    let active = b.binary(BinaryOperation::Multiply, gate, open)?;
    let result = b.binary(BinaryOperation::Multiply, active, up)?;
    let element = format("gated-silu", stored)?;
    let made = in_format(b, result, element)?;
    proof {
        if was.wf() {
            let (g, u) = (given_gate, given_up);
            was.lemma_typed_as(g);
            was.lemma_typed_as(u);
            b.lemma_typed_as(made);
            let v = GatedValues {
                given: (was.m(g), was.m(u)),
                gate: m_gate,
                up: m_up,
                open: m_open,
                out: b.m(made),
            };
            lemma_gated_silu(
                attr_words(words@),
                v,
                Ty { element: Element::F32, shape: seq![rows, length] },
                (was.type_of(g), was.type_of(u), b.type_of(made)),
            );
            assert(meanings(was, inputs@) =~= seq![
                OperandMeaning::Rows(was.m(g)),
                OperandMeaning::Rows(was.m(u)),
            ]);
        }
    }
    Ok(made)
}

} // verus!
