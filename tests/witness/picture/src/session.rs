//! **The trace**: what a server would have noted of this run, in the claim's own words
//! (`SessionTrace`), the request with its picture, the rule that serves it, and that the run is one
//! that the trace can be.
use crate::{data::*, events::*, order::*, run::*, views::*};
use coral_spec::serving::aux_inputs::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::serving::links::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::*;
use coral_spec::serving::request::*;
use coral_spec::execution::run::*;
use coral_spec::execution::run::written::*;
use coral_spec::model::value::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::bodies::lemma_written_bodies;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::{
    lemma_ops_once, lemma_written_replays, lemma_written_shape,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The request and its rule
/// The name of the prompt.
pub open spec fn prompt_name() -> Seq<char> {
    seq!['w']
}

/// The name of a picture.
pub open spec fn picture_name() -> Seq<char> {
    seq!['p']
}

/// The format of a word and of a picture's number: one byte.
pub open spec fn byte_format() -> TensorCodec {
    TensorCodec::Int(WordKindData::U8)
}

/// The prompt: two words that stand for the picture's rows, and a word of text.
pub open spec fn prompt() -> TensorDataV {
    TensorDataV { codec: byte_format(), shape: seq![3nat], bytes: seq![2u8, 3u8, 1u8] }
}

/// The picture that the client sent.
pub open spec fn picture() -> TensorDataV {
    TensorDataV { codec: byte_format(), shape: seq![2nat], bytes: seq![5u8, 6u8] }
}

/// The request.
pub open spec fn request() -> ReqInput {
    ReqInput {
        inputs: seq![
            GhostNamedTensor { name: prompt_name(), data: prompt() },
            GhostNamedTensor { name: picture_name(), data: picture() },
        ],
        params: Seq::empty(),
        rule: RuleIx(0),
    }
}

/// **The kind "picture"**: two rows, words 2 and 3, computed together.
pub open spec fn kind() -> GhostAuxiliaryInputKind {
    GhostAuxiliaryInputKind {
        name: picture_name(),
        codec: byte_format(),
        shape: seq![2nat],
        edge: to_picture(),
        stage: StageId(3),
        leaf: node(1),
        places: Some(PlaceholderTokens { first: 2, tokens: 2, together: true }),
    }
}

/// Where the rule stands in the graph.
pub open spec fn links() -> LinksV {
    LinksV {
        across: next(),
        within: next(),
        kept: seq![load(), to_picture()],
        input_edge: next(),
        input_node: node(0),
        input_first: true,
        input_stage: StageId(1),
        first_stage: StageId(0),
        stage: StageId(0),
        fed: true,
        feed: None,
        output: node(6),
        leaves: Seq::empty(),
        load_edge: load(),
        load_stage: StageId(2),
        aux_input_kinds: seq![kind()],
    }
}

/// Token `n`.
pub open spec fn token(n: u8) -> TensorDataV {
    TensorDataV { codec: byte_format(), shape: Seq::empty(), bytes: seq![n] }
}

/// The rule: one token, 0 or 1, and then the request is done. It serves a request whose pictures
/// fit its prompt.
pub open spec fn rule() -> ClaimRule {
    ClaimRule {
        links: links(),
        valid: ISet::new(|t: TensorDataV| t == token(0) || t == token(1)),
        place: |at: Depth, n: GraphNodeId| token(0),
        request: |q: ReqInput, seed: u64, at: Depth, n: GraphNodeId| token(0),
        admits: |q: ReqInput| aux_inputs_fit(links(), q),
        seed: |q: ReqInput| None,
        cut: |q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>|
            x.done && x.chunks.len() == 1 && outs.len() == 1,
    }
}

/// The request's row: its steps are the three of the prompt, and the last of them gives the token.
pub open spec fn row() -> ReqSpec {
    ReqSpec {
        input: request(),
        resolved_seed: 0,
        base: 0,
        first_out: 4,
        own: ISet::new(|s: StepId| 2 <= s.0 < 5),
    }
}

/// The table: this request alone.
pub open spec fn table() -> RequestMap {
    Map::empty().insert(ReqId(0), row())
}

/// What its client was told: token 1, and that it is done.
pub open spec fn told() -> ClientOutput {
    ClientOutput { chunks: seq![ChunkV { at: 0, data: token(1), settled: true }], done: true }
}

// ---------------------------------------------------------------- The trace
/// **What the server did**, as far as anyone outside it can check. The contracts declared are the
/// seven that the plans run.
pub open spec fn session() -> SessionTrace {
    SessionTrace {
        opened: PinnedStartup {
            d: deployment(),
            sem: sem(),
            declared: ISet::new(
                |x: (nat, ContractId)| x.0 < n_plans() && x.0 <= x.1.0 < x.0 + n_units(x.0),
            ),
            placing: |x: (nat, ContractId)| ISet::empty(),
            weights: run().weights,
            rules: IMap::empty().insert(0int, rule()),
            pins: PinnedFiles { checkpoint: Seq::empty(), model: Seq::empty() },
        },
        world: SubmissionRecords {
            sid: 0,
            logs: logs(),
            captured: IMap::empty(),
            given: run().given,
            ran: host_ran(),
            device_handles: seq![0u64],
            joins: seq![IMap::empty()],
        },
        submitted_invocations: submitted_all(),
        inner: |q: nat, u: int| None,
        step_graph: step_graph(),
        ingress: ingress(),
        engine_fed: ISet::empty(),
        emitted: seq![emission()],
        table: table(),
        asked: Map::empty().insert(ReqId(0), request()),
        again: Map::empty(),
        client_outputs: IMap::empty().insert(ReqId(0), told()),
        upto: 2,
    }
}

/// The run with its requests.
pub open spec fn served() -> Served {
    Served { sem: sem(), d: deployment(), r: run(), m: table() }
}

/// **Every unit runs a declared contract**, but for the host's own.
pub proof fn lemma_declared()
    ensures
        contracts_declared(session().opened.d, session().opened.declared),
{
    reveal(contracts_declared);
    assert forall|p: int, u: int|
        0 <= p < deployment().plans.len() && 0 <= u
            < deployment().plans[p].units.len() implies session().opened.declared.contains(
        (p as nat, #[trigger] deployment().plans[p].units[u].contract),
    ) by {
        lemma_unit(p as nat, u);
    }
}

// ---------------------------------------------------------------- The records are the trace's
/// What the units' inner nodes gave.
pub open spec fn bodies() -> BodyValues {
    |k: nat, u: int| body_of(k, u)
}

/// The records that the trace gives, for what was submitted.
pub open spec fn from_device_trace() -> Seq<PlanInvocation> {
    written(deployment(), submitted_all(), device_trace(), bodies())
}

/// Each submitted record runs a plan with units, each of one event.
proof fn lemma_plans_run()
    ensures
        plans_run(deployment(), submitted_all()),
        forall|k: nat, u: int|
            k < n_plans() && 0 <= u < n_units(k) ==> (#[trigger] contract_of(
                deployment(),
                k,
                u,
            )).events.len() == 1,
{
    reveal(plans_run);
    assert forall|k: nat, u: int| k < n_plans() && 0 <= u < n_units(k) implies (
    #[trigger] contract_of(deployment(), k, u)).events.len() == 1 by {
        lemma_unit(k, u);
    }
    assert forall|k: nat| k < n_plans() implies #[trigger] deployment().plans[k as int].units.len()
        == n_units(k) by {
        lemma_unit(k, 0);
    }
}

/// There is one record for each that was submitted, back to back from the first memory.
proof fn lemma_joined()
    ensures
        from_device_trace().len() == n_plans() && invocation_entry(from_device_trace()[0]) == mem(
            0,
        ),
        forall|k: int|
            0 <= k < n_plans() - 1 ==> invocation_exit(#[trigger] from_device_trace()[k])
                == invocation_entry(from_device_trace()[k + 1]),
{
    lemma_plans_run();
    lemma_written_shape(deployment(), submitted_all(), device_trace(), bodies());
}

/// Record `k` of any run's written records, and its unit `u`, as the core's lemmas say it.
proof fn lemma_any_record(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    b: BodyValues,
    k: int,
    u: int,
)
    requires
        plans_run(d, l) && 0 <= k < l.len() && 0 <= u < d.plans[l[k].plan as int].units.len(),
    ensures
        ({
            let (s, x) = (written(d, l, t, b)[k], l[k]);
            &&& s.steps == x.steps && s.plan == x.plan && s.args == x.args && s.names == x.names
            &&& s.units.len() == d.plans[x.plan as int].units.len() && invocation_shape_ok(d, s)
            &&& s.units[u].events.len() == contract_of(d, x.plan, u).events.len() && s.units[u].args
                == x.args && s.units[u].body_values == b(k as nat, u)
        }),
{
    lemma_written_shape(d, l, t, b);
    lemma_written_bodies(d, l, t, b);
}

/// Record `k` is what was submitted, with a unit for each unit of its plan. Each has one event, the
/// record's arguments and the inner values chosen for it.
proof fn lemma_head(k: nat, u: int)
    requires
        k < n_plans() && 0 <= u < n_units(k),
    ensures
        ({
            let s = from_device_trace()[k as int];
            &&& s.steps == steps_of(k) && s.plan == k && s.args == args() && s.names == names(k)
            &&& s.units.len() == n_units(k) && invocation_shape_ok(deployment(), s)
            &&& s.units[u].events.len() == 1 && s.units[u].args == args() && s.units[u].body_values
                == body_of(k, u)
        }),
{
    lemma_plans_run();
    lemma_unit(k, u);
    assert(submitted_all()[k as int] == submitted(k));
    lemma_any_record(deployment(), submitted_all(), device_trace(), bodies(), k as int, u);
}

/// The event of operation `i` in them has the operation's loads and stores, and ends where they
/// lead.
proof fn lemma_replayed(i: nat)
    requires
        i < n_calls(),
    ensures
        ({
            let e = from_device_trace()[record_of(i) as int].units[unit_of(i) as int].events[0];
            e.loads == event(i).loads && e.stores == event(i).stores && e.m1 == apply(
                e.m0,
                event(i),
            )
        }),
{
    let r = Run { invocations: from_device_trace(), ..run() };
    lemma_plans_run();
    lemma_names();
    lemma_ops_once(run());
    lemma_written_replays(deployment(), submitted_all(), bodies(), r);
    lemma_op(i);
    lemma_joined();
    lemma_head(record_of(i), unit_of(i) as int);
    reveal(invocations_replay);
    assert(r.trace.ops[i as int] == op(i));
    assert(op_replayed(r, i as int));
}

/// The event of an operation begins where the one before it ends.
proof fn lemma_next_event(j: nat)
    requires
        j + 1 < n_calls(),
    ensures
        from_device_trace()[record_of((j + 1) as nat) as int].units[unit_of(
            (j + 1) as nat,
        ) as int].events[0].m0 == from_device_trace()[record_of(j) as int].units[unit_of(
            j,
        ) as int].events[0].m1,
{
    let (k, u) = (record_of(j), unit_of(j) as int);
    let s = from_device_trace()[k as int];
    lemma_head(k, u);
    if record_of((j + 1) as nat) == k {
        assert(exit(s.units[u]) == entry(s.units[u + 1]));
    } else {
        lemma_joined();
        assert(invocation_exit(s) == invocation_entry(from_device_trace()[k as int + 1]));
    }
}

/// So it is the run's event.
proof fn lemma_event_written(i: nat)
    requires
        i < n_calls(),
    ensures
        from_device_trace()[record_of(i) as int].units[unit_of(i) as int].events[0] == event(i),
    decreases i,
{
    lemma_replayed(i);
    lemma_event(i);
    if i > 0 {
        lemma_next_event((i - 1) as nat);
        lemma_event_written((i - 1) as nat);
    } else {
        lemma_joined();
    }
}

/// A record of theirs is the run's.
proof fn lemma_record_written(k: nat)
    requires
        k < n_plans(),
    ensures
        from_device_trace()[k as int] == invocation_at(k),
{
    let s = from_device_trace()[k as int];
    lemma_head(k, 0);
    assert forall|u: int| 0 <= u < n_units(k) implies #[trigger] s.units[u] == unit_at(k, u) by {
        let i = call_no(k, u as nat);
        lemma_unit(k, u);
        lemma_head(k, u);
        assert(record_of(i) == k && unit_of(i) == u);
        lemma_event_written(i);
        assert(s.units[u].events =~= seq![event(i)]);
    }
    assert(s.units =~= invocation_at(k).units);
}

/// **The run is one that the trace can be.**
pub proof fn lemma_run_of()
    ensures
        run_of(session(), served()),
{
    let (t, r) = (session(), run());
    reveal(run_of);
    assert(executions_match_trace(t, r)) by {
        reveal(executions_match_trace);
        lemma_plans_run();
        lemma_joined();
        assert forall|k: int| 0 <= k < n_plans() implies #[trigger] r.invocations[k]
            == from_device_trace()[k] by {
            lemma_record_written(k as nat);
        }
        assert(r.invocations =~= from_device_trace());
        assert(r.invocations == written(t.opened.d, t.submitted_invocations, r.trace, bodies()));
    }
    assert(host_unit_values_match(t.inner, r)) by {
        reveal(host_unit_values_match);
    }
}

} // verus!
