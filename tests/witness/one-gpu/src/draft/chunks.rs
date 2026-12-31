//! **What a client reads from its stream, chunk by chunk**: a chunk may have more tokens than one,
//! where a draft token was accepted.
use crate::reached::same_bytes;
use coral_runtime_execution::session::control::Stream;
use coral_runtime_plugin::plugin::serving::stream::TokenReader;
use coral_runtime_plugin::plugin::{End, StreamItem};
use coral_spec::model::value::{TensorCodec, WordKindData};
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::checkpoint::nats,
    coral_runtime_plugin::plugin::tensor::{ints, lemma_u32s_words, u32_bytes, u32s_bytes},
    coral_spec::serving::session::ItemV,
    coral_spec::model::value::TensorDataV,
};
use vstd::prelude::*;

verus! {

/// Item `x` is a chunk of the words `c`.
pub open spec fn is_chunk(x: ItemV, c: Seq<int>) -> bool {
    x matches ItemV::Chunk(d) && TensorDataV::words(d.data) == c
}

/// The client read the chunks `cs` so far, and nothing else.
pub open spec fn read_so_far(items: Seq<ItemV>, cs: Seq<Seq<int>>) -> bool {
    items.len() == cs.len() && forall|i: int|
        0 <= i < cs.len() ==> is_chunk(#[trigger] items[i], cs[i])
}

/// **The client read the chunks `cs` and that its answer is finished**, and nothing else.
pub open spec fn read_chunks(items: Seq<ItemV>, cs: Seq<Seq<int>>) -> bool {
    items.len() > 0 && read_so_far(items.drop_last(), cs) && items.last() == ItemV::End {
        done: true,
    }
}

/// The words `ws` as numbers.
// verus-lint: allow(bytes): words below 256, each written as one byte in the example's own text
pub open spec fn numbers(ws: Seq<u8>) -> Seq<int> {
    Seq::new(ws.len(), |i: int| ws[i] as int)
}

/// The bytes of words below 256: each is one byte and three zeros.
fn bytes_of(ws: &[u8]) -> (r: Vec<u8>)
    requires
        ws@.len() <= 2,
    ensures
        r@ == u32s_bytes(ws@.map_values(|w: u8| w as u32)),
{
    let mut r: Vec<u8> = Vec::with_capacity(8);
    let ghost all = ws@.map_values(|w: u8| w as u32);
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            i <= ws@.len() <= 2 && all == ws@.map_values(|w: u8| w as u32),
            r@ == u32s_bytes(all.take(i as int)),
        decreases ws@.len() - i,
    {
        let ghost was = r@;
        r.extend_from_slice(&[ws[i], 0, 0, 0]);
        proof {
            let w = ws@[i as int] as u32;
            assert(u32_bytes(w) =~= seq![ws@[i as int], 0u8, 0u8, 0u8]);
            assert(all.take(i + 1) =~= all.take(i as int).push(w));
            assert(r@ =~= u32s_bytes(all.take(i + 1)));
        }
        i += 1;
    }
    proof {
        assert(all.take(ws@.len() as int) =~= all);
    }
    r
}

/// Whether the next item is a chunk of these words.
pub(crate) fn reads_chunk<W>(s: &mut Stream<W>, ws: &[u8], Ghost(cs): Ghost<Seq<Seq<int>>>) -> (b:
    bool)
    requires
        ws@.len() <= 2 && read_so_far(TokenReader::read(old(s)), cs),
    ensures
        final(s).gate() == old(s).gate() && final(s).asks() == old(s).asks() && final(s).req_of()
            == old(s).req_of(),
        b ==> read_so_far(TokenReader::read(final(s)), cs.push(numbers(ws@))),
{
    let Some(w) = TokenReader::try_next(s) else {
        return false;
    };
    let (_, item) = w.open();
    let StreamItem::Chunk(c) = item else {
        return false;
    };
    let bytes = bytes_of(ws);
    let t = c.data.as_ref();
    let b = matches!(t.codec, TensorCodec::Int(WordKindData::U32)) && t.shape.len() == 1
        && t.shape[0] == ws.len() as u64 && same_bytes(t.bytes, bytes.as_slice());
    proof {
        if b {
            let all = ws@.map_values(|w: u8| w as u32);
            assert(nats(t.shape@) =~= seq![all.len()]);
            lemma_u32s_words(c.data@, all);
            assert(ints(all) =~= numbers(ws@));
            assert(is_chunk(TokenReader::read(s).last(), numbers(ws@)));
        }
    }
    b
}

/// Whether the next item says that the answer is finished.
pub(crate) fn reads_end<W>(s: &mut Stream<W>, Ghost(cs): Ghost<Seq<Seq<int>>>) -> (b: bool)
    requires
        read_so_far(TokenReader::read(old(s)), cs),
    ensures
        final(s).gate() == old(s).gate() && final(s).asks() == old(s).asks() && final(s).req_of()
            == old(s).req_of(),
        b ==> read_chunks(TokenReader::read(final(s)), cs),
{
    let Some(w) = TokenReader::try_next(s) else {
        return false;
    };
    let (_, item) = w.open();
    proof {
        assert(TokenReader::read(s).drop_last() =~= TokenReader::read(old(s)));
    }
    matches!(item, StreamItem::End(End::Done))
}

} // verus!
