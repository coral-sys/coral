//! **The served reference is the model under one named rewrite** (`lemma_reference_rewritten`):
//! what the plan's own tables say (operators, kinds, laws) is the model's data and then the names
//! that the plan adds, with the meanings that the linked operators give them. So the claim by the
//! model (`coral_spec::serving::by_model`) speaks of what a deployment runs, and names no
//! deployment.
use coral_graph_ir::data::RegisteredSpec;
use crate::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{GraphData, cert_den};
use crate::model::ModelData;
#[cfg(verus_keep_ghost)]
use crate::model::{operator_graph_matches, meanings_match, model_matches, same_spec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::specs::{op_spec_ok, op_specs_ok};
#[cfg(verus_keep_ghost)]
use crate::plugin::library::ops_ok;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpList;
use coral_spec::model::explanation::Reference;
use coral_spec::model::eval::{CodecEnv, OperatorSemantics, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::{semantics_by_name, operators_named, rewritten};
use coral_spec::serving::by_model::{OpName, OperatorLibrary, ReferenceModel, Rewriting};
use vstd::prelude::*;

verus! {

/// The names in a table of operators.
// verus-lint: allow(no-new-open-spec): a table's rows as the core's names, read by who says the claim by the model
pub open spec fn names_in(specs: Seq<RegisteredSpec>) -> Seq<OpName> {
    specs.map_values(|r: RegisteredSpec| OpName { id: r.id@, words: attr_words(r.attributes@) })
}

/// What the linked operators `O` mean, by name.
// verus-lint: allow(no-new-open-spec): the linked list as the core's library, read by who says the claim by the model
pub open spec fn library_of<O: OpList>() -> OperatorLibrary {
    OperatorLibrary {
        kind: |n: OpName| O::kind_at(O::index_of(n.id) as int, n.words),
        exact: |n: OpName, ins: Seq<Seq<Tensor>>|
            O::exact_at(O::index_of(n.id) as int, n.words, ins),
        rel: |n: OpName, ins: Seq<Seq<Tensor>>, out: Tensor|
            O::rel_at(O::index_of(n.id) as int, n.words, ins, out),
        moves: |n: OpName| O::class_at(O::index_of(n.id) as int, n.words) is Exact,
    }
}

/// The model `m` with its weights, as the claim has it. `codecs` says what a number format means
/// that a request names by number.
// verus-lint: allow(no-new-open-spec): the model's data as the core's model, read by who says the claim by the model
pub open spec fn model_of(
    m: ModelData,
    weights: IMap<GraphNodeId, Tensor>,
    codecs: CodecEnv,
) -> ReferenceModel {
    ReferenceModel { graph: m.graph.den(), names: names_in(m.ops@), weights, codecs }
}

/// How the deployment `d` rewrote the model `m`: the operators that its table has behind the
/// model's, its laws and its certificate.
// verus-lint: allow(no-new-open-spec): three fields of the plan data, read by who says the claim by the model
pub open spec fn rewriting_of(m: ModelData, d: DeploymentData) -> Rewriting {
    Rewriting {
        added: names_in(d.policy.ops@.skip(m.ops@.len() as int)),
        laws: d.reference_graph.den().laws,
        cert: cert_den(d.cert@),
    }
}

/// **Each number in the plan's table means a linked operator**: its row names one of `O`, of the
/// kind that the graph has for it, and `p` is what the rows say.
#[verifier::opaque]
pub open spec fn operators_linked<O: OpList>(d: DeploymentData, p: OperatorSemantics) -> bool {
    ops_ok::<O>(d) && p == operator_semantics_of::<O>(d.policy.ops@)
}

/// The names of the plan's table are the model's, and then those that the plan adds.
pub(crate) proof fn lemma_names_joined(m: ModelData, d: DeploymentData)
    requires
        model_matches(m, d),
    ensures
        names_in(m.ops@) + names_in(d.policy.ops@.skip(m.ops@.len() as int)) == names_in(
            d.policy.ops@,
        ),
{
    reveal(meanings_match);
    let (own, all) = (m.ops@, d.policy.ops@);
    let joined = names_in(own) + names_in(all.skip(own.len() as int));
    assert forall|i: int| 0 <= i < all.len() implies #[trigger] joined[i] == names_in(all)[i] by {
        if i < own.len() {
            assert(same_spec(all[i], own[i]));
        } else {
            assert(all.skip(own.len() as int)[i - own.len()] == all[i]);
        }
    }
    assert(joined =~= names_in(all));
}

/// **The served reference is the model under the served rewrite.** `d` was checked against `m`, and
/// `p` is what its table of operators means.
pub proof fn lemma_reference_rewritten<O: OpList>(
    m: ModelData,
    d: DeploymentData,
    p: OperatorSemantics,
    weights: IMap<GraphNodeId, Tensor>,
    codecs: CodecEnv,
)
    requires
        model_matches(m, d),
        operators_linked::<O>(d, p),
    ensures
        operators_named(model_of(m, weights, codecs)),
        rewritten(model_of(m, weights, codecs), library_of::<O>(), rewriting_of(m, d)) == (
        Reference {
            graph: d.reference_graph.den(),
            weights,
            sem: Sem { policy: p, codecs },
            cert: cert_den(d.cert@),
        }),
{
    reveal(operators_linked);
    let (own, lib, x) = (model_of(m, weights, codecs), library_of::<O>(), rewriting_of(m, d));
    let (g, k, specs) = (d.reference_graph.den(), m.graph.den(), d.policy.ops@);
    let names = own.names + x.added;
    lemma_names_joined(m, d);
    assert(names == names_in(specs));
    reveal(rewritten);
    let r = rewritten(own, lib, x);
    assert(r.graph.kinds =~= g.kinds) by {
        reveal(GraphData::den);
        reveal(op_specs_ok);
        assert forall|o: OpId| #[trigger] g.kinds.contains_key(o) implies r.graph.kinds[o]
            == g.kinds[o] by {
            assert(op_spec_ok::<O>(d.policy.ops@, d.reference_graph, o.0 as int));
        }
    }
    assert(r.graph == g) by {
        reveal(operator_graph_matches);
    }
    assert(semantics_by_name(lib, names) == operator_semantics_of::<O>(specs)) by {
        reveal(operator_semantics_of);
        assert(semantics_by_name(lib, names).rel =~= operator_semantics_of::<O>(specs).rel);
        assert(semantics_by_name(lib, names).exact =~= operator_semantics_of::<O>(specs).exact);
    }
    assert(operators_named(own)) by {
        reveal(operators_named);
        reveal(operator_graph_matches);
        reveal(meanings_match);
        reveal(GraphData::den);
    }
}

} // verus!
