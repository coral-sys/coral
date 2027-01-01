//! **A row of the plan's table of codecs that is named `coral/bf16` or `coral/f32` reads a cell as
//! the number that its bits are** (`lemma_floats_read`), which is what the emitter's statement asks
//! of such a row (`decodes_float`). What a row means is the plan's own word for it (`codecs_of`):
//! the first entry of the linked list that has the row's id. The list holds the format at a place
//! (`FormatAt`), and that place is the first one with the format's id (`is_first`).
//!
//! The plan's verifier keeps of its yes that no two operators have one id, and does not keep it of
//! the codecs. So it is asked here by name, and shown of the list that the servers of dense models
//! link (`lemma_dense_floats`).
#[cfg(verus_keep_ghost)]
use coral_format_tensor::{
    lists::DenseCodecs,
    numeric::{bf16_layout, bits_of, f32_layout, Bf16, F32},
};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::place::FormatAt;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{
    data::RegisteredSpec,
    plugin::{
        list::{IdList, Named},
        op::attr_words,
    },
};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    ir::Element,
    meaning::{border::little_endian, num::width},
    proofs::floats::{decodes_float, layout_of_float},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, CodecId, Scalar};
use vstd::prelude::*;

verus! {

/// Codec `c` is the format `A` with these words: it reads every cell as `A` does.
#[verifier::opaque]
pub open spec fn is_format<A: CodecSpec>(cx: CodecEnv, c: CodecId, words: Seq<nat>) -> bool {
    forall|lane: int, cells: Seq<Seq<u8>>| #[trigger]
        (cx.decode)(c, lane, cells) == A::decode(words, lane, cells)
}

/// **No earlier entry of the list `C` has the id of the format `A`**, which it holds at the place
/// `I`. With distinct ids it is so of every format.
// verus-lint: allow(no-new-open-spec): a condition by name, which a server's list has to show
pub open spec fn is_first<C: FormatAt<A, I>, A: CodecSpec, I>() -> bool {
    C::index_of(A::id()) == <C as FormatAt<A, I>>::format_pos()
}

/// **A row is the format that its id names**, in what a table means over a list that holds it.
pub proof fn lemma_row_is_format<C: FormatAt<A, I>, A: CodecSpec, I>(
    codecs: Seq<RegisteredSpec>,
    n: int,
)
    requires
        is_first::<C, A, I>(),
        0 <= n < codecs.len() && codecs[n].id@ == A::id(),
    ensures
        is_format::<A>(
            codecs_of::<C>(codecs),
            CodecId(n as nat),
            attr_words(codecs[n].attributes@),
        ),
{
    let (cx, c, w) = (codecs_of::<C>(codecs), CodecId(n as nat), attr_words(codecs[n].attributes@));
    let k = <C as FormatAt<A, I>>::format_pos() as int;
    <C as FormatAt<A, I>>::lemma_format_at();
    reveal(is_format);
    reveal(codecs_of);
    assert forall|lane: int, cells: Seq<Seq<u8>>| #[trigger]
        (cx.decode)(c, lane, cells) == A::decode(w, lane, cells) by {
        assert((cx.decode)(c, lane, cells) == C::decode_at(k, w, lane, cells));
    }
}

/// The two crates read bytes as the same number.
pub(crate) proof fn lemma_one_number(b: Seq<u8>)
    ensures
        bits_of(b) == little_endian(b),
    decreases b.len(),
{
    if b.len() > 0 {
        lemma_one_number(b.drop_first());
    }
}

/// The id of a float format.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn float_id(e: Element) -> Seq<char> {
    if e is Bf16 {
        Bf16::id()
    } else {
        F32::id()
    }
}

/// **A row named `coral/bf16` or `coral/f32` reads a cell as the number that its bits are**, in
/// what a table means over any list that holds the two.
pub proof fn lemma_floats_read<C: FormatAt<Bf16, I> + FormatAt<F32, J>, I, J>(
    codecs: Seq<RegisteredSpec>,
    n: int,
    e: Element,
)
    requires
        is_first::<C, Bf16, I>() && is_first::<C, F32, J>(),
        e is Bf16 || e is F32,
        0 <= n < codecs.len() && codecs[n].id@ == float_id(e),
    ensures
        decodes_float(codecs_of::<C>(codecs), CodecId(n as nat), layout_of_float(e), width(e)),
{
    let (cx, c, w) = (codecs_of::<C>(codecs), CodecId(n as nat), attr_words(codecs[n].attributes@));
    if e is Bf16 {
        lemma_row_is_format::<C, Bf16, I>(codecs, n);
        assert(layout_of_float(e) == bf16_layout());
    } else {
        lemma_row_is_format::<C, F32, J>(codecs, n);
        assert(layout_of_float(e) == f32_layout());
    }
    reveal(is_format);
    reveal(decodes_float);
    assert forall|b: Seq<u8>| b.len() == width(e) implies #[trigger] (cx.decode)(c, 0, seq![b])
        == coral_math::field::field_val(layout_of_float(e), little_endian(b) as nat) by {
        lemma_one_number(b);
        assert(seq![b][0] == b);
        if e is Bf16 {
            assert((cx.decode)(c, 0, seq![b]) == Bf16::decode(w, 0, seq![b]));
        } else {
            assert((cx.decode)(c, 0, seq![b]) == F32::decode(w, 0, seq![b]));
        }
    }
}

/// **The same with no condition left, for the list that the servers of dense models link**: in it
/// bf16 is the first entry and f32 the second.
pub proof fn lemma_dense_floats(codecs: Seq<RegisteredSpec>, n: int, e: Element)
    requires
        e is Bf16 || e is F32,
        0 <= n < codecs.len() && codecs[n].id@ == float_id(e),
    ensures
        decodes_float(
            codecs_of::<DenseCodecs>(codecs),
            CodecId(n as nat),
            layout_of_float(e),
            width(e),
        ),
{
    assert(Bf16::id() != F32::id()) by {
        reveal_strlit("coral/bf16");
        reveal_strlit("coral/f32");
        assert(Bf16::id().len() == 10 && F32::id().len() == 9);
    }
    assert(is_first::<DenseCodecs, Bf16, _>());
    assert(is_first::<DenseCodecs, F32, _>());
    lemma_floats_read::<DenseCodecs, _, _>(codecs, n, e);
}

} // verus!
