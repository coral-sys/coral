//! **What a number's bytes mean in the builder's formats**: 0 is `f32` (the table, the logits), 1
//! is `i32` (a word), 2 is `i64` (a position, the sampled token), 3 is `u32` (the settings).
#[cfg(verus_keep_ghost)]
use {
    super::linked::Formats,
    super::policy::formats_right,
    coral_format_tensor::numeric::{F32, I32, I64, U32},
    coral_graph_ir::plugin::list::*,
    coral_plan_ir::plugin::{codec::*, library::*},
    coral_spec::execution::memory::{decode_word, WordKind},
};
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use vstd::prelude::*;

verus! {

/// What a number's bytes mean.
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub open spec fn one_decode(codec: nat, lane: int, cells: Seq<Seq<u8>>) -> Scalar {
    if codec == 0 {
        F32::decode(Seq::empty(), lane, cells)
    } else if codec == 1 {
        I32::decode(Seq::empty(), lane, cells)
    } else if codec == 2 {
        I64::decode(Seq::empty(), lane, cells)
    } else if codec == 3 {
        U32::decode(Seq::empty(), lane, cells)
    } else {
        Scalar::NonFinite
    }
}

/// The number formats: the first alone is a float.
pub open spec fn one_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>| one_decode(c.0, lane, cells),
        float: ISet::new(|c: CodecId| c.0 == 0),
    }
}

/// Formats 1, 2 and 3 read words: an `i32`, an `i64` and a `u32`; and format 0 reads a cell of 4
/// bytes as `f32` does.
pub open spec fn formats_are(cx: CodecEnv) -> bool {
    &&& decodes_word(cx, CodecId(1), WordKind::I32) && decodes_word(cx, CodecId(2), WordKind::I64)
        && decodes_word(cx, CodecId(3), WordKind::U32)
    &&& forall|b: Seq<u8>|
        b.len() == 4 ==> #[trigger] (cx.decode)(CodecId(0), 0, seq![b]) == F32::decode(
            Seq::empty(),
            0,
            seq![b],
        )
}

/// The deployment's formats do.
pub proof fn lemma_formats_are()
    ensures
        formats_are(one_codecs()),
{
    reveal(decodes_word);
    assert forall|b: Seq<u8>| #[trigger] seq![b][0] == b by {}
}

/// Format `codec` reads `w` bytes as a word.
pub open spec fn is_word_format(codec: nat, w: int) -> bool {
    (codec == 1 || codec == 3) && w == 4 || codec == 2 && w == 8
}

/// A word whose first byte is `v` and whose others are 0 is the number `v`.
// verus-lint: allow(bytes): a number format says what stored bytes mean
pub proof fn lemma_small_word(cx: CodecEnv, codec: nat, w: int, c: Seq<u8>, v: u8)
    requires
        formats_are(cx) && is_word_format(codec, w),
        c.len() == w && c[0] == v && forall|j: int| 1 <= j < w ==> #[trigger] c[j] == 0,
    ensures
        (cx.decode)(CodecId(codec), 0, seq![c]) == Scalar::Finite(v as real),
{
    reveal(decodes_word);
    if w == 4 {
        assert(decode_word(WordKind::U32, c) == v && decode_word(WordKind::I32, c) == v);
    } else {
        let (lo, hi) = (c.subrange(0, 4), c.subrange(4, 8));
        assert(lo[0] == v && lo[1] == 0 && lo[2] == 0 && lo[3] == 0);
        assert(hi[0] == 0 && hi[1] == 0 && hi[2] == 0 && hi[3] == 0);
        assert(decode_word(WordKind::I64, c) == v);
    }
}

/// The four formats have four ids.
proof fn lemma_format_ids()
    ensures
        Formats::index_of("coral/f32"@) == 0,
        Formats::index_of("coral/i32"@) == 1,
        Formats::index_of("coral/i64"@) == 2,
        Formats::index_of("coral/u32"@) == 3,
{
    reveal_strlit("coral/f32");
    reveal_strlit("coral/i32");
    reveal_strlit("coral/i64");
    reveal_strlit("coral/u32");
    assert("coral/f32"@[6] == 'f' && "coral/i32"@[6] == 'i' && "coral/i64"@[6] == 'i'
        && "coral/u32"@[6] == 'u');
    assert("coral/i32"@[7] == '3' && "coral/i64"@[7] == '6');
}

/// The formats that these rows give are `one_codecs`.
pub(crate) proof fn lemma_codecs(specs: Seq<RegisteredSpec>)
    requires
        formats_right(specs),
    ensures
        codecs_of::<Formats>(specs) == one_codecs(),
{
    reveal(codecs_of);
    lemma_format_ids();
    let (a, b) = (codecs_of::<Formats>(specs), one_codecs());
    assert forall|c: CodecId, lane: int, cells: Seq<Seq<u8>>| #[trigger]
        (a.decode)(c, lane, cells) == (b.decode)(c, lane, cells) by {
        assert(c.0 >= 4 || c.0 == 0 || c.0 == 1 || c.0 == 2 || c.0 == 3);
    }
    assert(a.decode =~= b.decode);
    assert forall|c: CodecId| #[trigger] a.float.contains(c) == b.float.contains(c) by {
        assert(c.0 >= 4 || c.0 == 0 || c.0 == 1 || c.0 == 2 || c.0 == 3);
    }
    assert(a.float =~= b.float);
}

} // verus!
