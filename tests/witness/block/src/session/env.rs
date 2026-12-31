//! What the deployment is sealed against, and what its ops and formats mean, by the names of the
//! token example; and that it is what the plan verifier reads the plan data's rows with
//! (`lemma_env`).
use super::data::*;
#[cfg(verus_keep_ghost)]
use super::deploy::one_d;
use super::linked::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use {
    crate::plans::*,
    crate::rule_from_list::lemma_policy,
    crate::toy_op::BlockOps,
    coral_graph_ir::data::{laws_den, GraphData},
    coral_graph_ir::plugin::{list::*, op::*},
    coral_plan_ir::plugin::{codec::*, library::*},
    vstd::view::View as _,
};
use coral_format_tensor::numeric::{F32, U32};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::SemanticsEnv;
use vstd::prelude::*;

verus! {

/// The environment of the seal.
pub open spec fn one_env() -> SemanticsEnv {
    block_env()
}

/// The meaning of the ops and the formats.
pub open spec fn one_semantics() -> Sem {
    block_semantics()
}

/// The two formats have two ids.
proof fn lemma_format_ids()
    ensures
        Formats::index_of("coral/u32"@) == 0,
        Formats::index_of("coral/f32"@) == 1,
{
    reveal_strlit("coral/u32");
    reveal_strlit("coral/f32");
    assert("coral/u32"@[6] == 'u' && "coral/f32"@[6] == 'f');
}

/// The formats that the format rows give are the model's.
proof fn lemma_codecs(specs: Seq<RegisteredSpec>)
    requires
        codec_specs(specs),
    ensures
        codecs_of::<Formats>(specs) == block_codecs(),
{
    reveal(codecs_of);
    reveal(block_codecs);
    lemma_format_ids();
    let (a, b) = (codecs_of::<Formats>(specs), block_codecs());
    assert forall|c: CodecId, lane: int, cells: Seq<Seq<u8>>| #[trigger]
        (a.decode)(c, lane, cells) == (b.decode)(c, lane, cells) by {
        assert(c == CodecId(c.0));
        assert(c.0 >= 2 || c.0 == 0 || c.0 == 1);
    }
    assert(a.decode =~= b.decode);
    assert forall|c: CodecId| #[trigger] a.float.contains(c) <==> b.float.contains(c) by {
        assert(c == CodecId(c.0));
        assert(c.0 >= 2 || c.0 == 0 || c.0 == 1);
    }
    assert(a.float =~= b.float);
}

/// **The environment that the plan verifier gives plan data with these rows and this graph is
/// `one_env()`.**
pub proof fn lemma_env(d: DeploymentData)
    requires
        rows_right(d.policy),
        d.den() == one_d(),
    ensures
        OneLinked::env(d) == one_env(),
{
    lemma_block_deployment();
    lemma_policy(d.policy.ops@);
    lemma_codecs(d.policy.codecs@);
    assert(d.reference_graph.den() == block_reference_graph());
    assert(d.reference_graph.den().laws == laws_den(
        d.reference_graph.laws@,
        d.reference_graph.parts@,
        d.reference_graph.nodes@,
    )) by {
        reveal(GraphData::den);
    }
}

} // verus!
