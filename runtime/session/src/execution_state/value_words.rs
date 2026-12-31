//! **What the leaf of a value's record holds** ([`value_env`]): the meaning of the bytes of the
//! request's auxiliary input, at the record's one step. The run that the record is built from says
//! that and nothing else ([`lemma_value_run`]), so another value's bytes give the leaf another
//! value.
use super::*;
#[cfg(verus_keep_ghost)]
use super::{
    clauses::{delivery_right, engine_right},
    steps::value_go::aux_input_record_valid,
    values::ValueGoes,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{lineage::one_named, numbers::AuxiliaryInput};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::AuxInputKindData;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    build::StepInvocationInputs,
    numbers::{lemma_inputs_runs, lemma_inputs_token_ids, step_inputs_valid},
    view::KeptSides,
};
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::record_writer::LeafWriteSpec;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::Batch,
    staged_facts::{
        kept_block::{
            kept::late_of,
            leaf::steps_of,
            listed::{number_right, input_run_at, run_right, input_runs_right},
            step::place_values_match_batch,
        },
        record_keys::InvocationKeys,
    },
};
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env, Outcome};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, TensorDataV};
use vstd::prelude::*;

verus! {

/// The leaf `leaf` of step `n0`, as the run names it.
// verus-lint: allow(no-new-open-spec): one name
pub(in crate::execution_state) open spec fn leaf_of(n0: nat, leaf: NodeIx) -> ValueId {
    ValueId { step: StepId(n0), node: GraphNodeId { base: leaf.0 as nat, sub: 0 } }
}

/// The leaf of step `n0` holds the numbers of `data`, and there is no other leaf.
// verus-lint: allow(no-new-open-spec): a map of one value
pub(in crate::execution_state) open spec fn value_env(
    n0: nat,
    leaf: NodeIx,
    data: TensorDataV,
) -> Env {
    IMap::<ValueId, Outcome>::empty().insert(
        leaf_of(n0, leaf),
        Outcome::Ok(data.words().map_values(|w: int| w as real)),
    )
}

/// **The leaf's numbers are what the bytes mean**, in any codec environment.
pub(in crate::execution_state) proof fn lemma_env_means(
    n0: nat,
    leaf: NodeIx,
    data: TensorDataV,
    cx: CodecEnv,
)
    requires
        data.codec is Int,
    ensures
        value_env(n0, leaf, data).contains_key(leaf_of(n0, leaf)) && value_env(
            n0,
            leaf,
            data,
        )[leaf_of(n0, leaf)] is Ok,
        data.meaning(cx) == Some(value_env(n0, leaf, data)[leaf_of(n0, leaf)]->Ok_0),
{
    assert(data.meaning(cx)->0 =~= data.words().map_values(|w: int| w as real));
}

/// Control of `value_env`: another value of the same length that differs in one number gives
/// another map.
proof fn control_other_value(n0: nat, leaf: NodeIx, a: TensorDataV, b: TensorDataV, j: int)
    requires
        a.count() == b.count() && 0 <= j < a.count() && a.words()[j] != b.words()[j],
    ensures
        value_env(n0, leaf, a) != value_env(n0, leaf, b),
{
    let id = leaf_of(n0, leaf);
    let (x, y) = (value_env(n0, leaf, a)[id]->Ok_0, value_env(n0, leaf, b)[id]->Ok_0);
    assert(x[j] == a.words()[j] as real && y[j] == b.words()[j] as real);
}

/// **The one run of the record is right**: its numbers are those of the value.
pub(in crate::execution_state) proof fn lemma_value_run(
    batch: Batch,
    s: LeafWriteSpec,
    leaf: NodeIx,
    data: TensorDataV,
    bytes: &[u8],
)
    requires
        batch.requests@.len() == 1 && batch.requests@[0].count == 1 && !s.picked_only
            && s.node.den() == leaf_of(0, leaf).node,
        data.wf() && data.codec is Int && bytes@ == data.bytes,
        RequestInputWords::Value(bytes, data.codec->Int_0).covers(1, s.elem_count as int)
            && RequestInputWords::Value(bytes, data.codec->Int_0).numbers_fit_kind(
            s.kind,
            1,
            s.elem_count as int,
        ),
    ensures
        input_runs_right(
            batch,
            seq![s],
            None,
            value_env(batch.requests@[0].first as nat, leaf, data),
            seq![RequestInputWords::Value(bytes, data.codec->Int_0)],
        ),
{
    let k = data.codec->Int_0;
    let (run, env, runs) = (
        RequestInputWords::Value(bytes, k),
        value_env(batch.requests@[0].first as nat, leaf, data),
        seq![RequestInputWords::Value(bytes, k)],
    );
    let (n, w) = (s.elem_count as int, word_width(k.den()) as int);
    assert(data.count() == n) by {
        reveal(RequestInputWords::covers);
        assert(data.cell_width() == w);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, n);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, data.count() as int);
        vstd::arithmetic::mul::lemma_mul_equality_converse(w, data.count() as int, n);
    }
    assert(number_right(batch, s, env, run, 0, 0)) by {
        reveal(number_right);
        assert forall|j: int| 0 <= j < n implies #[trigger] run.at(0, j) as real == env[leaf_of(
            batch.requests@[0].first as nat,
            leaf,
        )]->Ok_0[j] by {
            assert(run.at(0, j) == data.words()[j]);
        }
    }
    assert(run_right(batch, s, env, run, 0)) by {
        reveal(run_right);
    }
    reveal(input_runs_right);
    assert forall|r: int, x: int| 0 <= r < 1 && 0 <= x < 1 implies #[trigger] run_right(
        batch,
        seq![s][x],
        env,
        input_run_at(runs, 1, x, r),
        r,
    ) by {
        assert(input_run_at(runs, 1, x, r) == run);
    }
}

/// Whether a plan with these client inputs takes in the leaf `leaf` alone, and `run` is a run for
/// it: whole, and in the number format of its table.
pub(in crate::execution_state) fn reads_aux_input(
    to: (&[LeafWriteSpec], Option<usize>),
    leaf: NodeIx,
    run: &RequestInputWords<'_>,
) -> (r: bool)
    ensures
        r ==> to.0@.len() == 1 && to.1 is None && !to.0@[0].picked_only && to.0@[0].node.den()
            == leaf_of(0, leaf).node,
        r ==> run.covers(1, to.0@[0].elem_count as int) && run.numbers_fit_kind(
            to.0@[0].kind,
            1,
            to.0@[0].elem_count as int,
        ),
{
    if to.0.len() != 1 || to.1.is_some() {
        return false;
    }
    let s = &to.0[0];
    s.node.base.0 == leaf.0 && s.node.sub == 0 && !s.picked_only && run.check_covers_and_fits(
        s.kind,
        1,
        s.elem_count,
    )
}

/// **The step has its numbers** (`step_inputs_valid`), by the inputs `of.2` that the path named for
/// its plan and the run `of.3` that goes in there. That the plan's facts about places hold is a
/// premise, which the session shows (`ExecutionState::lemma_value_places_match`).
pub(in crate::execution_state) proof fn lemma_value_numbered(
    p: KeptSides,
    q: int,
    step: StepInvocationInputs,
    of: (ValueGoes, Batch, (Seq<LeafWriteSpec>, Option<usize>), RequestInputWords<'_>),
    n0: nat,
)
    requires
        0 <= q < p.0.len() && q < p.1.len() && (p.1[q] matches Some(w) && of.2.0 == w.leaves_plan@)
            && (p.0[q] matches Some(s) && of.2.1 == late_of(s.columns.late)),
        of.2.0.len() == 1 && of.2.1 is None && !of.2.0[0].picked_only && of.2.0[0].node.den()
            == leaf_of(0, of.0.leaf).node,
        of.3.covers(1, of.2.0[0].elem_count as int) && of.3.numbers_fit_kind(
            of.2.0[0].kind,
            1,
            of.2.0[0].elem_count as int,
        ),
        of.0.request.first == n0 && of.0.request.count == 1 && of.1.requests@ == seq![of.0.request],
        of.0.data@.wf() && (of.3 matches RequestInputWords::Value(b, k) && b@ == of.0.data@.bytes
            && of.0.data@.codec == TensorCodec::Int(k)),
        *step.keys == InvocationKeys::Tokens(&of.1) && step.runs@ == seq![of.3] && step.env@
            == value_env(n0, of.0.leaf, of.0.data@),
        place_values_match_batch(p.0[q]->0.plan.asks, p.1[q]->0, of.2.1, of.1, step.env@),
    ensures
        step_inputs_valid(p, q, step),
{
    let (x, batch, inputs, run) = of;
    let bytes = run->Value_0;
    lemma_value_run(batch, inputs.0[0], x.leaf, x.data@, bytes);
    assert(inputs.0 =~= seq![inputs.0[0]]);
    lemma_inputs_runs(p, q, batch, step.env@, step.runs@, inputs);
    lemma_inputs_token_ids(p, q, batch, step.env@, step.late@, inputs);
}

/// **What `value_asked` looked at is right** (`aux_input_record_valid`): `v` is the auxiliary input
/// of the request that `s` serves, and `x` what is made of it.
pub(in crate::execution_state) proof fn lemma_value_found<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    v: AuxiliaryInput,
    b: AuxInputKindData,
    x: ValueGoes,
    n0: usize,
)
    requires
        s.holds() && x.kind < s.delivery.links().aux_input_kinds.len()
            && s.delivery.links().aux_input_kinds[x.kind as int] == b@,
        one_named(v, s.handle.steps().names()) && x.number as nat == v.value.value_number()
            && x.data@ == v.value.spec_data() && x.words.spec_data() == v.value.spec_data()
            && x.leaf == b.leaf,
        v.value.spec_data().codec == b@.codec && v.value.spec_data().shape == b@.shape
            && v.value.spec_data().wf() && v.value.spec_data().codec is Int,
        x.request.first == n0 && x.request.count == 1 && x.request.old == 0 && x.request.chain@
            == seq![StepId(n0 as nat)] && x.request.gives.first == 0 && x.request.gives.count == 0
            && x.request.way is None,
    ensures
        aux_input_record_valid(s, x, n0 as nat),
{
    let w = s.lemma_a_run();
    assert(s.delivery.links() == s.links()) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        reveal(engine_right);
        s.delivery.lemma_own_links(
            &s.handle.outputs(),
            &s.handle.rule(),
            s.handle.steps().schema(),
            s.stitched(w),
        );
    }
    x.request.lemma_gives();
    reveal(aux_input_record_valid);
}

} // verus!
