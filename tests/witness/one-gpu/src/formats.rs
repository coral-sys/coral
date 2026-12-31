//! **What a number's bytes mean**: format 0 reads 4 bytes as a `u32`, format 1 reads 8 bytes as an
//! `i64`. One text for the examples whose plans are written by hand.
#[cfg(verus_keep_ghost)]
use {
    super::linked::Formats,
    coral_format_tensor::numeric::{I64, U32},
    coral_graph_ir::plugin::{list::*, op::attr_words},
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
        U32::decode(Seq::empty(), lane, cells)
    } else if codec == 1 {
        I64::decode(Seq::empty(), lane, cells)
    } else {
        Scalar::NonFinite
    }
}

/// The number formats: none is a float.
pub open spec fn one_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>| one_decode(c.0, lane, cells),
        float: ISet::empty(),
    }
}

/// Formats that read words: 0 a `u32`, 1 an `i64`.
pub open spec fn formats_are(cx: CodecEnv) -> bool {
    decodes_word(cx, CodecId(0), WordKind::U32) && decodes_word(cx, CodecId(1), WordKind::I64)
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
    codec == 0 && w == 4 || codec == 1 && w == 8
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
        assert(decode_word(WordKind::U32, c) == v);
    } else {
        let (lo, hi) = (c.subrange(0, 4), c.subrange(4, 8));
        assert(lo[0] == v && lo[1] == 0 && lo[2] == 0 && lo[3] == 0);
        assert(hi[0] == 0 && hi[1] == 0 && hi[2] == 0 && hi[3] == 0);
        assert(decode_word(WordKind::I64, c) == v);
    }
}

/// The two formats have two ids.
proof fn lemma_format_ids()
    ensures
        Formats::index_of("coral/u32"@) == 0,
        Formats::index_of("coral/i64"@) == 1,
{
    reveal_strlit("coral/u32");
    reveal_strlit("coral/i64");
    assert("coral/u32"@[6] == 'u' && "coral/i64"@[6] == 'i');
}

/// The formats that these rows give are `one_codecs`.
pub(crate) proof fn lemma_codecs(specs: Seq<RegisteredSpec>)
    requires
        specs.len() == 2,
        specs[0].id@ == "coral/u32"@ && specs[1].id@ == "coral/i64"@,
        attr_words(specs[0].attributes@) == Seq::<nat>::empty() && attr_words(specs[1].attributes@)
            == Seq::<nat>::empty(),
    ensures
        codecs_of::<Formats>(specs) == one_codecs(),
{
    reveal(codecs_of);
    lemma_format_ids();
    let (a, b) = (codecs_of::<Formats>(specs), one_codecs());
    assert forall|c: CodecId, lane: int, cells: Seq<Seq<u8>>| #[trigger]
        (a.decode)(c, lane, cells) == (b.decode)(c, lane, cells) by {
        assert(c.0 >= 2 || c.0 == 0 || c.0 == 1);
    }
    assert(a.decode =~= b.decode);
    assert forall|c: CodecId| !#[trigger] a.float.contains(c) by {
        assert(c.0 >= 2 || c.0 == 0 || c.0 == 1);
    }
    assert(a.float =~= b.float);
}

} // verus!
