//! Token ids as tensors, as a client sends and gets them.
#[cfg(verus_keep_ghost)]
use crate::block::ops::id_real;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::decode_word;
use vstd::prelude::*;

verus! {

/// The value of one token id.
// verus-lint: allow(no-new-open-spec): one token id's value, read as stated by the toy run
pub open spec fn token_id_value(w: u32) -> Tensor {
    seq![id_real(w as nat)]
}

/// `u32` token ids as a tensor of one axis.
#[verifier::opaque]
pub open spec fn token_ids_tensor(w: Seq<u32>) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![w.len()],
        bytes: u32s_bytes(w),
    }
}

/// What a tensor of `u32` token ids means.
pub proof fn lemma_token_ids_tensor(w: Seq<u32>, cx: CodecEnv)
    ensures
        token_ids_tensor(w).wf() && token_ids_tensor(w).codec is Int,
        token_ids_tensor(w).shape == seq![w.len()],
        token_ids_tensor(w).count() == w.len(),
        token_ids_tensor(w).words() == ints(w),
        token_ids_tensor(w).meaning(cx) == Some(Seq::new(w.len(), |j: int| id_real(w[j] as nat))),
{
    reveal(token_ids_tensor);
    let t = token_ids_tensor(w);
    lemma_u32s_words(t, w);
    assert(t.words().len() == w.len());
    assert(t.meaning(cx)->0 =~= Seq::new(w.len(), |j: int| id_real(w[j] as nat))) by {
        assert forall|j: int| 0 <= j < w.len() implies #[trigger] t.words()[j] as real == id_real(
            w[j] as nat,
        ) by {
            assert(ints(w)[j] == w[j] as int);
        }
    }
}

/// Each row of `token_ids_tensor` is one token id.
pub proof fn lemma_token_id_row(w: Seq<u32>, j: int, cx: CodecEnv)
    requires
        0 <= j < w.len(),
    ensures
        token_ids_tensor(w).rows() == w.len(),
        token_ids_tensor(w).row(j).meaning(cx) == Some(token_id_value(w[j])),
{
    reveal(token_ids_tensor);
    let t = token_ids_tensor(w);
    let one = t.row(j);
    let n = w.len() as int;
    assert(t.bytes.len() == 4 * n);
    assert(t.bytes.len() / t.rows() == 4) by {
        vstd::arithmetic::div_mod::lemma_div_multiples_vanish(4, n);
    }
    lemma_u32_bytes(w[j]);
    assert(one.shape =~= Seq::empty());
    assert(one.count() == 1);
    assert(one.bytes =~= u32_bytes(w[j])) by {
        assert forall|k: int| 0 <= k < 4 implies #[trigger] one.bytes[k] == u32_bytes(w[j])[k] by {
            assert((j * 4 + k) / 4 == j && (j * 4 + k) % 4 == k);
        }
    }
    assert(one.cell(0) =~= one.bytes);
    assert(one.words()[0] == w[j]) by {
        reveal(decode_word);
    }
    assert(one.meaning(cx)->0 =~= token_id_value(w[j]));
}

} // verus!
