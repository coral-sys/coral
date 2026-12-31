//! The miniature's policy environment is checked (`policy_env_ok(b1_pe(eps))`, a premise of the
//! core theorems): the exact result is accepted (`exact_in_rel`), the law and partition
//! environments are exact (laws.rs), and the one float codec, BF16, is a float format (`codecs_ok`:
//! a cell of one shape decodes finite or not).
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use crate::model::*;
use crate::deployment::*;
use crate::laws::*;
use vstd::prelude::*;

verus! {

/// The exact result is acceptable (`exact_in_rel`).
pub proof fn lemma_b1_exact_in_rel(eps: real)
    requires
        eps >= 0real,
    ensures
        exact_in_rel(b1_policy_eps(eps)),
{
    reveal(exact_in_rel);
    lemma_b1_policy_fields(eps);
    let p = b1_policy_eps(eps);
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
        #![trigger (p.rel)(op, ins, t)]
        (p.exact)(op, ins) == Some(t) implies (p.rel)(op, ins, t) by {
        assert(b1_exact(op, ins) == Some(t));
    }
}

/// BF16 is a float format: `[0, 0]` decodes to 0 and `[128, 127]` (exponent 255) to a non-finite
/// value.
pub proof fn lemma_b1_codecs_ok()
    ensures
        codecs_ok(b1_codecs()),
{
    reveal(b1_bf16);
    reveal(codecs_ok);
    reveal(float_format);
    reveal(same_shape);
    let (a, b): (Seq<Seq<u8>>, Seq<Seq<u8>>) = (seq![seq![0u8, 0u8]], seq![seq![128u8, 127u8]]);
    lemma_b1_codecs_decode(b1_codec_bf16(), 0, a);
    lemma_b1_codecs_decode(b1_codec_bf16(), 0, b);
    assert(a[0].len() == 2 && b[0].len() == 2);
    assert(a[0][0] == 0u8 && a[0][1] == 0u8 && b[0][0] == 128u8 && b[0][1] == 127u8);
    assert(b1_bf16(0u8, 0u8) is Finite);
    assert(b1_bf16(128u8, 127u8) is NonFinite);
    assert(same_shape(a, b));
    reveal(b1_codecs);
    assert forall|c: CodecId| #[trigger] b1_codecs().float.contains(c) implies float_format(
        b1_codecs(),
        c,
    ) by {
        assert(c == b1_codec_bf16());
        lemma_b1_codecs_decode(c, 0, a);
        lemma_b1_codecs_decode(c, 0, b);
        assert((b1_codecs().decode)(c, 0, a) is Finite && (b1_codecs().decode)(
            c,
            0,
            b,
        ) is NonFinite);
    }
}

/// **The miniature's policy environment is checked** at any `eps >= 0`
/// (`policy_env_ok(b1_pe(eps))`).
pub proof fn lemma_b1_policy_env_ok(eps: real)
    requires
        eps >= 0real,
    ensures
        policy_env_ok(b1_pe(eps)),
{
    lemma_b1_reference_graph_lens();
    lemma_b1_exact_in_rel(eps);
    lemma_b1_law_env_ok(eps);
    lemma_b1_partition_law_ok(eps);
    lemma_b1_codecs_ok();
}

} // verus!
