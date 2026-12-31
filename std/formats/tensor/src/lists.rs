//! **Lists of number formats**, for a deployment to link. Each format is defined in the module that
//! its import names.
use crate::bounded::U8Within;
use crate::bounded_words::I64Within;
use crate::numeric::{Bf16, F32, I32, I64, U32, U8};
use crate::powers::Ue8m0;
use crate::quant::{Fp8E4m3, Fp8E4m3Blk};
use coral_graph_ir::{list, operators};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::IdList;
use vstd::prelude::*;

/// The plain formats of a dense language model's tensors.
pub type DenseCodecs = list![Bf16, F32, I32, I64, U32, U8];

/// The formats of a model with FP8 weights, then the formats `C`: FP8 codes with a scale for each
/// block, as the weights have them, and FP8 codes alone, as in a kernel's buffer of rows that it
/// rounded to FP8.
pub type WithFp8Codecs<C> = list![Fp8E4m3Blk, Fp8E4m3, ..C];

/// The formats of a model with FP8 weights and FP4 experts, then the formats `C`:
///
/// - FP8 codes with a scale for each block, as the weights have them;
/// - FP8 codes alone and E8M0 scales alone, as stored rows have them in two buffers;
/// - the scales of the experts, and the numbers by which a table names the experts. Both accept
///   only the values between two bounds.
pub type WithFp4ExpertCodecs<C> = list![Fp8E4m3Blk, Fp8E4m3, Ue8m0, U8Within, I64Within, ..C];

operators! {
    /// The first formats of [`WithFp4ExpertCodecs`], in the same order. The host kernel that makes
    /// the bytes of the FP4 experts finds its formats through them.
    pub type Fp4ExpertCodecs = [Fp8E4m3Blk, Fp8E4m3, Ue8m0, U8Within];
    /// The position of each of them in [`WithFp4ExpertCodecs`]. If the two orders differ, the host
    /// kernel does not compile.
    pub struct Fp4ExpertCodecPositions;
}

verus! {

/// Every format of `C` is in [`WithFp8Codecs`], two positions further, with the same id.
proof fn lemma_with_fp8_codecs_keeps_ids<C: IdList>()
    ensures
        WithFp8Codecs::<C>::len() == C::len() + 2,
        forall|i: int| i > 1 ==> #[trigger] WithFp8Codecs::<C>::id_at(i) == C::id_at(i - 2),
{
}

} // verus!
