//! **An optional corollary: which answers a server may give, said by the model**
//! (`answers_by_model`). It is for deployments whose rewrite is of a form that a reader accepts,
//! and no part of what verified serving rests on: that is `crate::claim::release_claim`, with
//! `crate::serving::response_semantics::answer_allowed` over the served rewrite. It says: there is
//! one admissible rewrite of the reference model, the same for all clients of the session, and each
//! answer is one that it allows. So a reader need not know how the server splits the model's graph
//! over its GPUs.
//!
//! What a reader fixes first, before looking at any server: the model (`ReferenceModel`), what each
//! operator means, by its name (`OperatorLibrary`), and the decode rules. A rewrite (`Rewriting`)
//! brings the names of the operators that it adds, its laws and its certificate, and no meaning.
//! `admissible` asks of it what verified startup and the release claim have of the served one.
//!
//! **Over all rewrites the sentence is nearly empty where a kernel rounds.** The laws are exact,
//! but each operator that a rewrite adds may round once more, and a law may add many, or two whose
//! roundings are blown up. So a reader says with `within` which rewrites count. `plain_splits`, the
//! rewrites that only split an operator into parts, copy it and join the parts, is such a set, and
//! it names no deployment.
//!
//! What a client does not learn from it: which rewrite it is and on how many GPUs the model runs.
//! `crate::serving::response_semantics::answer_allowed` over `reference_of` speaks of the served
//! rewrite itself. Which outputs are untainted is judged by the served rewrite's operators, by any
//! measure.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "specs: plain cargo erases what reads them")
)]
use crate::model::explanation::Reference;
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::{
    admissible_data, policy_ok, reference_names_full, rewrites_keep_reference,
};
use crate::model::eval::{CodecEnv, OperatorSemantics, Sem, Tensor};
use crate::model::graph::{OperatorGraph, GraphNodeId, LawEnv, OpId, OpKind, PartitionOps};
use crate::optimization::rewrite::{PartitionAxis, RewriteCert};
#[cfg(verus_keep_ghost)]
use crate::optimization::rewrite::Rewrite;
#[cfg(verus_keep_ghost)]
use crate::serving::response::{client_output_from_segments, outputs_untainted};
use crate::execution::session::{ClaimRule, SessionTrace};
#[cfg(verus_keep_ghost)]
use crate::serving::session::{ItemV, Segment, client_may_have_read, rule_run, runs_after};
#[cfg(verus_keep_ghost)]
use crate::execution::session::{execution_assumptions, kernel_assumption, run_of};
use crate::serving::request::{ChunkV, ReqId, ReqInput, Served};
use crate::serving::response_semantics::AnswerRead;
#[cfg(verus_keep_ghost)]
use crate::serving::response_semantics::session_allowed;
#[cfg(verus_keep_ghost)]
use crate::serving::coral_semantics::{coral_semantics, events_of};
#[cfg(verus_keep_ghost)]
use crate::model::explanation::was_answered;
#[cfg(verus_keep_ghost)]
use crate::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// An operator by its name: the library's word for it, and its attributes.
pub ghost struct OpName {
    /// The registered id.
    pub id: Seq<char>,
    /// The attribute words, such as sizes.
    pub words: Seq<nat>,
}

/// What each operator means, by name. It is fixed before any rewrite is looked at, so an operator
/// that a rewrite adds means what the library says and not what the server says.
pub ghost struct OperatorLibrary {
    /// Whether it computes, chooses, or is a leaf.
    pub kind: spec_fn(OpName) -> OpKind,
    /// Its exact result.
    pub exact: spec_fn(OpName, Seq<Seq<Tensor>>) -> Option<Tensor>,
    /// Its acceptable results: the reader's measure. By the served library's own, any numbers of
    /// the right length are acceptable where a kernel rounds.
    pub rel: spec_fn(OpName, Seq<Seq<Tensor>>, Tensor) -> bool,
    /// It accepts the exact result alone, as an operator that only moves numbers does: a cut, or a
    /// join of parts. A measure of a reader's own keeps this.
    pub moves: spec_fn(OpName) -> bool,
}

/// The model as its authors define it, with nothing of a server in it.
pub ghost struct ReferenceModel {
    /// Its graph. Its laws and kinds are not read: `rewritten` puts others in their place.
    pub graph: OperatorGraph,
    /// The names of its operators: operator `i` of the graph is `names[i]`.
    pub names: Seq<OpName>,
    /// The value of each weight.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// What the bytes of each number format mean, by the number that a request names it with.
    pub codecs: CodecEnv,
}

/// One way to rewrite a model for the machines.
pub ghost struct Rewriting {
    /// The names of the operators that it adds, numbered on from the model's own.
    pub added: Seq<OpName>,
    /// The laws by which it replaces and divides nodes.
    pub laws: LawEnv,
    /// What becomes of each node.
    pub cert: RewriteCert,
}

/// The meanings of the operators `names`, by their numbers. An operator without a name has no
/// result.
pub open spec fn semantics_by_name(lib: OperatorLibrary, names: Seq<OpName>) -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor|
            op.0 < names.len() && (lib.rel)(names[op.0 as int], ins, out),
        exact: |op: OpId, ins: Seq<Seq<Tensor>>|
            if op.0 < names.len() {
                (lib.exact)(names[op.0 as int], ins)
            } else {
                None
            },
    }
}

/// The model `m` under the rewrite `x`. Nodes, stages, outputs, lengths, padding, weights and
/// number formats are the model's; the meanings are the library's.
#[verifier::opaque]
pub open spec fn rewritten(m: ReferenceModel, lib: OperatorLibrary, x: Rewriting) -> Reference {
    let names = m.names + x.added;
    Reference {
        graph: OperatorGraph {
            kinds: IMap::new(|o: OpId| o.0 < names.len(), |o: OpId| (lib.kind)(names[o.0 as int])),
            laws: x.laws,
            ..m.graph
        },
        weights: m.weights,
        sem: Sem { policy: semantics_by_name(lib, names), codecs: m.codecs },
        cert: x.cert,
    }
}

/// Each node of the model computes an operator that the model itself names. Else a rewrite could
/// name it, and give the model's own node a meaning.
#[verifier::opaque]
pub open spec fn operators_named(m: ReferenceModel) -> bool {
    forall|n: GraphNodeId| #[trigger]
        m.graph.nodes.contains_key(n) ==> m.graph.nodes[n].op.0 < m.names.len()
}

/// **`x` is an admissible rewrite of the model `m`**: its certificate passes the data check, its
/// laws are exact by the library's meanings, and in exact arithmetic it keeps the values of the
/// reference, however the model's open choices fall. Of rounded numbers it says nothing: by them an
/// answer is judged on the rewritten graph.
#[verifier::opaque]
pub open spec fn admissible(m: ReferenceModel, lib: OperatorLibrary, x: Rewriting) -> bool {
    let r = rewritten(m, lib, x);
    &&& operators_named(m)
    &&& admissible_data(r.graph, x.cert) && policy_ok(r.sem.policy, x.laws)
    &&& rewrites_keep_reference(r.sem.policy, r.graph, x.cert) && reference_names_full(
        r.sem.policy,
        r.graph,
        x.cert,
    )
}

// ---------------------------------------------------------------- Which rewrites a reader accepts
/// **The form of a split that a reader accepts**: into so many parts at the most, whose results are
/// joined, or added by one of the operators `sums`. That an operator of that name adds its inputs,
/// each once, the reader reads in the library: it is not said here.
pub ghost struct SplitForm {
    /// The most parts.
    pub most: nat,
    /// The ids of the operators that add.
    pub sums: ISet<Seq<char>>,
    /// Where a part is another operator than the one that is split: the model's id, and then the
    /// part's. A result is judged by the name of the operator that computed it, so a reader who
    /// names a pair here has to say how he judges the second one too, at every size and number
    /// format.
    pub stands_for: ISet<(Seq<char>, Seq<char>)>,
}

/// Operator number `op` accepts the exact result alone.
pub open spec fn accepts_exact_only_at(lib: OperatorLibrary, names: Seq<OpName>, op: OpId) -> bool {
    op.0 < names.len() && (lib.moves)(names[op.0 as int])
}

/// Operator `part` is `op` itself by its id, or one that the reader lets stand for it. Its words
/// may be others, as a part has other sizes; one of them may be a number format. So a reader's
/// measure must not be looser for one size or format of an operator than for another that he takes
/// for the same.
pub open spec fn may_compute(names: Seq<OpName>, form: SplitForm, op: OpId, part: OpId) -> bool {
    op.0 < names.len() && part.0 < names.len() && (names[part.0 as int].id == names[op.0 as int].id
        || form.stands_for.contains((names[op.0 as int].id, names[part.0 as int].id)))
}

/// Each part is computed by the operator that is split, or by one that may stand for it. Else a
/// rewrite could have a node computed by another operator with the same exact result, for which the
/// reader's measure is a loose one.
#[verifier::opaque]
pub open spec fn parts_its_own(
    names: Seq<OpName>,
    form: SplitForm,
    op: OpId,
    po: PartitionOps,
) -> bool {
    forall|k: int| 0 <= k < po.parts.len() ==> may_compute(names, form, op, #[trigger] po.parts[k])
}

/// Each slice of an input that a part reads accepts the exact result alone.
#[verifier::opaque]
pub open spec fn slices_accept_exact_only(
    lib: OperatorLibrary,
    names: Seq<OpName>,
    po: PartitionOps,
) -> bool {
    forall|i: int, k: int|
        0 <= i < po.in_slices.len() && po.in_slices[i] is Some && 0 <= k < po.in_slices[i]->0.len()
            ==> accepts_exact_only_at(lib, names, #[trigger] po.in_slices[i]->0[k])
}

/// The parts lie along the axis that the operator sums over, or its experts, and one operator of
/// `sums` adds them. There is one such operator, however many parts there are. Its words are not
/// asked, and one may be a number format, as with a part (`may_compute`).
#[verifier::opaque]
pub open spec fn parts_added(
    names: Seq<OpName>,
    sums: ISet<Seq<char>>,
    axis: PartitionAxis,
    po: PartitionOps,
) -> bool {
    !(axis is Output) && po.parts.len() >= 2 && po.combine.0 < names.len() && sums.contains(
        names[po.combine.0 as int].id,
    )
}

/// **The split `po` of operator `op` is plain.** Its parts are computed by that operator, or by one
/// that may stand for it, from cut numbers of its own inputs; and their results are joined by an
/// operator that accepts the exact result alone, or added once. So a number of the model is rounded
/// once, by an operator that the reader has named, as when it is not split; or once in each part
/// and once in their sum.
pub open spec fn plain_split(
    lib: OperatorLibrary,
    names: Seq<OpName>,
    form: SplitForm,
    op: OpId,
    axis: PartitionAxis,
    po: PartitionOps,
) -> bool {
    po.parts.len() <= form.most && slices_accept_exact_only(lib, names, po) && parts_its_own(
        names,
        form,
        op,
        po,
    ) && (accepts_exact_only_at(lib, names, po.combine) || parts_added(names, form.sums, axis, po))
}

/// What rewrite `x` does to node `n` is plain: nothing, copies, or a plain split. A law that puts
/// nodes of its own in the place of one is not: it is exact, but it may bring any number of steps
/// that round, or two whose roundings are blown up (`control_wrong_token_by_added_roundings`,
/// `tests/external/serving`).
#[verifier::opaque]
pub open spec fn plain_at(
    m: ReferenceModel,
    lib: OperatorLibrary,
    form: SplitForm,
    x: Rewriting,
    n: GraphNodeId,
) -> bool {
    let op = m.graph.nodes[n].op;
    match x.cert.rewrites[n] {
        Rewrite::Identity => true,
        Rewrite::Replicate { .. } => true,
        Rewrite::ProvedLaw { .. } => false,
        // A split that the laws do not have changes nothing, and `admissible` refuses it.
        Rewrite::Partition { axis, extent, parts } => (x.laws.partition)(
            op,
            axis,
            extent,
            parts,
        ) matches Some(po) ==> plain_split(lib, m.names + x.added, form, op, axis, po),
    }
}

/// **The rewrites that only split, copy and join.** It names no deployment. A sentence over all
/// rewrites would say next to nothing of rounded numbers; over these, a tolerance for each operator
/// means on several GPUs what it means on one, but for the sums.
#[verifier::opaque]
pub open spec fn plain_splits(m: ReferenceModel, lib: OperatorLibrary, form: SplitForm) -> ISet<
    Rewriting,
> {
    ISet::new(
        |x: Rewriting|
            forall|n: GraphNodeId| #[trigger]
                x.cert.rewrites.contains_key(n) ==> plain_at(m, lib, form, x, n),
    )
}

// ---------------------------------------------------------------- The sentence
/// **The answers of a session, by the model.** One admissible rewrite of `m`, out of those that the
/// reader accepts (`within`), allows every one of them: each is explained by the rewritten graph,
/// by acceptable results, and that graph has the values of `m`'s own in exact arithmetic.
#[verifier::opaque]
pub open spec fn answers_by_model(
    m: ReferenceModel,
    lib: OperatorLibrary,
    rules: IMap<int, ClaimRule>,
    within: ISet<Rewriting>,
    answers: IMap<ReqId, AnswerRead<ReqInput, ChunkV>>,
) -> bool {
    session_allowed(
        ISet::new(|x: Rewriting| within.contains(x) && admissible(m, lib, x)),
        |x: Rewriting, k: int| coral_semantics(rewritten(m, lib, x), rules[k]),
        answers,
    )
}

// ---------------------------------------------------------------- The answers of a server's
// session
/// `a` is what the client of `q` asked and may have read, and in run `w` no value that an output of
/// its answer was computed from is of an item that faulted or missed (`outputs_untainted`), **in
/// whatever way the client's output is put together from segments and outputs of the run**. A
/// client that was not answered (`was_answered`) has such an answer always.
#[verifier::opaque]
pub open spec fn answer_untainted(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    a: AnswerRead<ReqInput, ChunkV>,
) -> bool {
    let k = t.asked[q].rule.0 as int;
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    &&& a.rule == k && a.request == t.asked[q]
    &&& exists|items: Seq<ItemV>| #[trigger]
        events_of(items) == a.events && client_may_have_read(t, q, items) && (was_answered(items)
            ==> forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
                ==> outputs_untainted(c, rule.links, segs, y))
}

/// **What a session's clients have by the model**: in each run that the trace can be, and of which
/// the assumptions about devices, hosts and kernels hold, the untainted answers of any clients,
/// taken together, are allowed by one admissible rewrite of the model (`answers_by_model`). An
/// answer with a tainted output is in none of these sets, and nothing is said of it here.
#[verifier::opaque]
pub open spec fn session_by_model(
    t: SessionTrace,
    m: ReferenceModel,
    lib: OperatorLibrary,
    within: ISet<Rewriting>,
) -> bool {
    forall|w: Served, answers: IMap<ReqId, AnswerRead<ReqInput, ChunkV>>|
        #![trigger run_of(t, w), answers_by_model(m, lib, t.opened.rules, within, answers)]
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) && (forall|
            q: ReqId,
        | #[trigger]
            answers.contains_key(q) ==> answer_untainted(t, w, q, answers[q])) ==> answers_by_model(
            m,
            lib,
            t.opened.rules,
            within,
            answers,
        )
}

} // verus!
