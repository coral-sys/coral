//! Why the rows that admission registers mean what the client's rows do: either they are the
//! client's bytes, or both have one integer word per row and the words are equal.
#[cfg(verus_keep_ghost)]
use super::rows_of_view;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_tokens_of, input_tokens_mean_same, StepInputForm, StepSchema,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorDataV, numel};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqInput, input_tokens, input_tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, word_width};
use vstd::prelude::*;

verus! {

/// `v` is integers, one per input token, and so is the step input form.
// verus-lint: allow(no-new-open-spec): the case of row_of's postcondition where it converts
pub open spec fn one_word_input_tokens(input_form: StepInputForm, v: TensorDataV) -> bool {
    &&& v.codec is Int && v.wf() && v.shape.len() == 1
    &&& input_form.codec is Int && input_form.shape@.len() == 0 && input_form.width == word_width(
        input_form.codec->Int_0.den(),
    )
}

/// A tensor of one integer means that integer.
proof fn lemma_one_word(v: TensorDataV, cx: CodecEnv)
    requires
        v.codec is Int,
        v.shape.len() == 0,
        v.bytes.len() == word_width(v.codec->Int_0.den()),
    ensures
        v.meaning(cx) == Some(seq![decode_word(v.codec->Int_0.den(), v.bytes) as real]),
{
    reveal_with_fuel(numel, 1);
    assert(v.count() == 1);
    assert(v.cell(0) =~= v.bytes);
    assert(v.meaning(cx)->Some_0 =~= seq![decode_word(v.codec->Int_0.den(), v.bytes) as real]);
}

/// **The rows of the bytes that `row_of` made from the client's tensor mean what the client's rows
/// do.**
pub(super) proof fn lemma_same_meaning(g: StepSchema, q: ReqInput, b: Seq<u8>)
    requires
        g.input_form.width > 0,
        ({
            let v = input_tensor(q);
            &&& v.shape.len() >= 1 && v.shape[0] > 0
            &&& rows_of_view(
                g.input_form,
                TensorDataV { codec: g.input_form.codec, shape: v.shape, bytes: b },
            )
            &&& (TensorDataV { codec: g.input_form.codec, shape: v.shape, bytes: b }) == v
                || one_word_input_tokens(g.input_form, v) && (TensorDataV {
                codec: g.input_form.codec,
                shape: v.shape,
                bytes: b,
            }).words() == v.words()
        }),
    ensures
        input_tokens_mean_same(input_tokens(q), input_tokens_of(g, b)),
{
    reveal(input_tokens_mean_same);
    let v = input_tensor(q);
    let a = TensorDataV { codec: g.input_form.codec, shape: v.shape, bytes: b };
    let n = v.shape[0] as int;
    let w = g.input_form.width as int;
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(n, w);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(w, n);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n, w);
    let x = input_tokens(q);
    let y = input_tokens_of(g, b);
    assert(x.len() == n && y.len() == n);
    assert forall|i: int, cx: CodecEnv| 0 <= i < x.len() implies #[trigger] x[i].meaning(cx)
        == #[trigger] y[i].meaning(cx) by {
        if a == v {
            assert(x[i] == y[i]);
        } else {
            lemma_word_as_input_token(g, v, b, i, cx);
        }
    }
}

/// A tensor of one dimension has as many elements as the length of that dimension.
proof fn lemma_line_count(v: TensorDataV)
    requires
        v.shape.len() == 1,
    ensures
        v.count() == v.shape[0],
{
    let rest = v.shape.drop_last();
    assert(numel(rest) == 1) by {
        reveal_with_fuel(numel, 1);
    }
    assert(numel(v.shape) == numel(rest) * v.shape.last()) by {
        reveal_with_fuel(numel, 1);
    }
    vstd::arithmetic::mul::lemma_mul_basics(v.shape.last() as int);
}

/// Every element's cell lies inside the tensor's bytes, so it has the full width of a cell.
proof fn lemma_cell_len(v: TensorDataV, i: int)
    requires
        v.wf(),
        0 <= i < v.count(),
    ensures
        v.cell(i).len() == v.cell_width(),
{
    let (n, w) = (v.count() as int, v.cell_width() as int);
    vstd::arithmetic::mul::lemma_mul_inequality(i + 1, n, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, i, 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(i, w);
}

/// In a tensor of one dimension, input token `i` is the cell of element `i`.
proof fn lemma_input_token_is_cell(v: TensorDataV, i: int)
    requires
        v.wf(),
        v.count() == v.rows(),
        0 <= i < v.rows(),
    ensures
        v.row(i).bytes == v.cell(i),
{
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(v.cell_width() as int, v.rows() as int);
}

/// Word `i` is the decoded cell of element `i`.
proof fn lemma_word_at(v: TensorDataV, i: int)
    requires
        0 <= i < v.count(),
    ensures
        v.words()[i] == decode_word(v.codec->Int_0.den(), v.cell(i)),
{
}

/// `lemma_same_meaning` for one input token, if both sides have one integer word per input token.
proof fn lemma_word_as_input_token(g: StepSchema, v: TensorDataV, b: Seq<u8>, i: int, cx: CodecEnv)
    requires
        rows_of_view(
            g.input_form,
            TensorDataV { codec: g.input_form.codec, shape: v.shape, bytes: b },
        ),
        one_word_input_tokens(g.input_form, v),
        (TensorDataV { codec: g.input_form.codec, shape: v.shape, bytes: b }).words() == v.words(),
        0 <= i < v.shape[0],
        input_tokens_of(g, b).len() == v.shape[0],
    ensures
        v.row(i).meaning(cx) == input_tokens_of(g, b)[i].meaning(cx),
{
    let a = TensorDataV { codec: g.input_form.codec, shape: v.shape, bytes: b };
    let (x, y) = (v.row(i), input_tokens_of(g, b)[i]);
    lemma_line_count(v);
    lemma_line_count(a);
    assert(x.bytes == v.cell(i)) by {
        lemma_input_token_is_cell(v, i);
    }
    assert(y.bytes == a.cell(i));
    lemma_cell_len(v, i);
    lemma_cell_len(a, i);
    lemma_one_word(x, cx);
    lemma_one_word(y, cx);
    lemma_word_at(v, i);
    lemma_word_at(a, i);
}

} // verus!
