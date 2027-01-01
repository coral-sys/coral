//! **The proof of `ExecutionState::values_go`, in four lemmas**, one at each place where that call
//! needs one: before the path builds the block, where the record is refused, after the block, and
//! after the record. The call has one line for each, so that a change of these proofs does not move
//! its code.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::submit::send::noted;
use super::super::values::ValueGoes;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::quiet::engine_and_pages_same;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::still::{lemma_still_holds, still};
use super::value::*;
#[cfg(verus_keep_ghost)]
use super::{
    value_row::lemma_one_row,
    value_went_proof::{lemma_value_env, lemma_value_ran},
};
#[cfg(verus_keep_ghost)]
use super::super::propose::{lemma_owes_none, pass_flight};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::build::{rows_of, step_owned};
use coral_runtime_execution::session::path::build::StepInvocationInputs;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStepInvocations;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{
    build_asks, build_gives, submit_asks, submit_gives,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    leaves_given::leaf_value_rules, request_table::table_next, steps_took::took_next,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{calls::lemma_later_same, groups::lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_table_checks::batch::{Batch, BatchEntry};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::kept_block::step::block_belongs_to_side;
#[cfg(verus_keep_ghost)]
use super::super::value_words::{leaf_of, lemma_env_means, value_env};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::numbers::{lemma_step_numbered, step_inputs_valid};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_asked, lemma_build_home, lemma_build_judged, lemma_build_sends, lemma_may_build,
    lemma_owned_step, lemma_rows_built, lemma_judged_rows,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    owned_rows::batch_owned,
    record_group::{all_vouched, fed_given, judged_for},
};
use coral_runtime_table_checks::staged_facts::{record_group::CheckedStep, rows_most::BatchNumbers};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{records_longer, skipped};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{names_one, record_below};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::requests::HeldValue;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Outcome};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::outs::steps_in_flight;
use vstd::prelude::*;

verus! {

/// **What `value_asked` found is right for a record of the session `s`, whose run has `n0` steps.**
/// It is one entry of the batch with the one new step, which gives no output; a value of one of the
/// rule's kinds, in the kind's own form, which the ledger has under its number; the kind's leaf;
/// and the value's elements where the request has them. What they mean at that leaf is `value_env`
/// (`lemma_env_means`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn aux_input_record_valid<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, x: ValueGoes, n0: nat) -> bool {
    let (l, v) = (s.links(), x.data@);
    &&& x.request.first == n0 && x.request.count == 1 && x.request.old == 0 && x.request.chain@
        == seq![StepId(n0)] && x.request.emit_first() == 0 && x.request.emit_count() == 0
        && x.request.way is None
    &&& x.kind < l.aux_input_kinds.len() && v.codec == l.aux_input_kinds[x.kind as int].codec
        && v.shape == l.aux_input_kinds[x.kind as int].shape
    &&& names_one(s.handle.steps().names(), x.number as nat, v)
    &&& leaf_of(n0, x.leaf) == (ValueId {
        step: StepId(n0),
        node: l.aux_input_kinds[x.kind as int].leaf,
    }) && x.words.spec_data() == v && v.codec is Int && v.wf()
}

/// What the call itself reads of it, by name.
pub(in crate::execution_state) proof fn lemma_aux_input_record_valid<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, x: ValueGoes, n0: nat)
    requires
        aux_input_record_valid(s, x, n0),
    ensures
        x.request.first == n0 && x.request.count == 1 && x.kind < s.links().aux_input_kinds.len(),
        x.words.spec_data() == x.data@ && x.data@.wf() && x.data@.codec is Int && names_one(
            s.handle.steps().names(),
            x.number as nat,
            x.data@,
        ),
        leaf_of(0, x.leaf).node == s.links().aux_input_kinds[x.kind as int].leaf,
{
    reveal(aux_input_record_valid);
}

/// The record as the call gives it to the path. `of`: what goes, its unit and its batch. The batch
/// has one entry, with no page and no word of a store, and the record says what the leaf holds.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn step_of_value(
    step: StepInvocationInputs,
    of: (ValueGoes, u32, Batch),
    n0: nat,
) -> bool {
    let (x, unit, bt) = of;
    &&& *step.keys == InvocationKeys::Tokens(&bt) && step.buffer_part == unit && step.feed is None
        && step.env@ == value_env(n0, x.leaf, x.data@)
    &&& step.pages@.len() == 0 && step.fed@.len() == 0 && step.links@.len() == 0
        && step.aux_inputs@.len() == 0 && step.words.den().len() == 0 && step.owned.pages@.len()
        == 0 && step.owned.units == 0
    &&& step.batch_limits == (BatchNumbers {
        requests: 1,
        steps: 1,
        outputs: 0,
        count: 1,
        least: 1,
        end: 1,
    })
    &&& bt.requests@ == seq![x.request] && bt.load@ == StepId(0) && bt.held@ == Map::<
        (nat, nat),
        StepId,
    >::empty().insert((x.kind as nat, unit as nat), StepId(n0))
}

/// The block was judged for one leaf value: at the new step's leaf of the kind, what the bytes
/// mean.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn env_of_value(
    s: ValuesSent,
    l: LinksV,
    cx: CodecEnv,
    n0: nat,
) -> bool {
    let id = ValueId { step: StepId(n0), node: l.aux_input_kinds[s.value.kind as int].leaf };
    s.value.data.meaning(cx) matches Some(v) && s.g.leaves.env@ == IMap::<
        ValueId,
        Outcome,
    >::empty().insert(id, Outcome::Ok(v))
}

/// **The path may build it**, and the tables that the devices have agree with a record that reads
/// none.
pub(in crate::execution_state) proof fn lemma_value_asks<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    q: usize,
    step: StepInvocationInputs,
    of: (ValueGoes, u32, Batch),
)
    requires
        old.holds() && old.fault is None && q < old.path.view().opened.0.spec_plans().len()
            && old.path.view().opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is TakesValue,
        aux_input_record_valid(old, of.0, old.handle.steps().step_graph().steps.len())
            && step_of_value(step, of, old.handle.steps().step_graph().steps.len()),
        old.handle.steps().step_graph().steps.len() < usize::MAX && step_inputs_valid(
            old.path.view().kept_sides(),
            q as int,
            step,
        ),
    ensures
        old.path.inv() && step_owned(step) && (old.path.table() matches Some(t) ==> t.agrees(
            step.pages@,
        )),
        forall|g: CheckedStep| #[trigger]
            rows_of(step, old.path.view().opened, q as int, g) ==> build_asks(
                old.path.view(),
                g,
                q as int,
            ),
{
    let (p, n0) = (old.path.view(), old.handle.steps().step_graph().steps.len());
    let (x, unit, bt) = of;
    reveal(aux_input_record_valid);
    reveal(step_of_value);
    assert(old.path.inv() && tables_vouched(old.path.table(), old.handle.issuer())) by {
        old.lemma_path_inv();
        old.lemma_tables_vouched();
    }
    if let Some(t) = old.path.table() {
        reveal(tables_vouched);
        assert(all_vouched(step.pages@, old.handle.issuer())) by {
            reveal(all_vouched);
        }
        t.lemma_agrees(step.pages@, old.handle.issuer());
    }
    x.request.lemma_gives();
    assert(bt.requests@[0] == x.request);
    lemma_one_row(
        bt,
        HeldValue { kind: x.kind as nat, number: x.number as nat, data: x.data@ },
        unit as nat,
        n0,
        step.batch_limits,
    );
    assert(batch_owned(bt, step.pages@, step.words.den(), step.owned)) by {
        reveal(batch_owned);
    }
    lemma_owned_step(step);
    assert forall|g: CheckedStep| #[trigger]
        rows_of(step, p.opened, q as int, g) implies build_asks(p, g, q as int) by {
        lemma_judged_rows(step, p.opened, q as int, g);
        lemma_step_numbered(p, q as int, step, g);
        assert(fed_given(g)) by {
            reveal(fed_given);
        }
        lemma_may_build(p, g, q as int);
    }
}

/// **A record that was refused left the session as it was.** The path's block is lent out or back
/// again, and nothing else is different.
pub(in crate::execution_state) proof fn lemma_value_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
)
    requires
        old.holds() && old.is_run(w),
        new == (ExecutionState { path: new.path, ..old }),
        new.path.view() == old.path.view() && new.path.table() == old.path.table()
            && new.path.startup() == old.path.startup() && new.path.inv(),
    ensures
        new.holds() && new.grew(&old) && new.same_clients(&old),
{
    let t = SessionTransition { old, new, w, w2: w };
    assert(old.run_holds(w));
    assert(still(t)) by {
        old.lemma_path_state();
        reveal(ExecutionState::run_holds);
        reveal(delivery_right);
        reveal(still);
        lemma_state(old.path.view(), old.path.startup().served().d());
        lemma_later_same(old.path.view());
        Emitter::lemma_extends_refl(&old.delivery.emitter());
    }
    lemma_still_holds::<P, L, R, F, B, K, W>(t);
}

/// **What the path built is what was asked for** (`values_judged`), and it may go out. `s`: the
/// record, except for the table after it and the answer, which are not known at this point.
pub(in crate::execution_state) proof fn lemma_value_built<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    q: usize,
    step: StepInvocationInputs,
    of: (ValueGoes, u32, Batch),
    ran: u64,
    c: CheckedStepInvocations,
) -> (s: ValuesSent)
    requires
        old.holds() && old.fault is None && q < old.path.view().opened.0.spec_plans().len()
            && old.path.view().opened.0.spec_plans()[q as int].spec_plan_invocation_kind() is TakesValue,
        old.path.view().opened.0.spec_plans()[q as int].spec_computed_value_kind() == Some(
            of.0.kind as u64,
        ),
        steps_in_flight(old.path.view().in_flight) < old.path.view().depth,
        aux_input_record_valid(old, of.0, old.handle.steps().step_graph().steps.len())
            && step_of_value(step, of, old.handle.steps().step_graph().steps.len()),
        new == (ExecutionState { path: new.path, ..old }) && new.path.view() == old.path.view()
            && new.path.table() == old.path.table() && new.path.startup() == old.path.startup(),
        exists|g: CheckedStep| #[trigger]
            rows_of(step, old.path.view().opened, q as int, g) && build_asks(
                old.path.view(),
                g,
                q as int,
            ) && build_gives(
                (old.path.view(), new.path.view()),
                (old.path.table(), new.path.table()),
                g,
                Ok(c),
            ),
    ensures
        values_judged(old, s) && s.plan == q && s.batch == of.2 && s.value.kind == of.0.kind
            && s.value.number == of.0.number && s.value.data == of.0.data@ && s.unit == of.1 && s.c
            == c && s.ran == ran && s.tables.0 == old.path.table(),
        s.at().steps@.steps == step.keys.steps() && s.at().steps@.names == step.keys.names(),
        env_of_value(
            s,
            old.links(),
            old.path.startup().served().pe().codecs,
            old.handle.steps().step_graph().steps.len(),
        ),
        block_belongs_to_side(c.record(), new.path.view().fixed) && submit_asks(
            new.path.view(),
            new.path.table(),
            c,
        ),
        new.own.right() && readouts_holds(new.reads) && new.reads.next_record()
            == new.path.view().next,
{
    let (p, n0, cx) = (
        old.path.view(),
        old.handle.steps().step_graph().steps.len(),
        old.path.startup().served().pe().codecs,
    );
    let (x, unit, bt) = of;
    let tables = (old.path.table(), old.path.table());
    let g = lemma_rows_built(
        step,
        (p, new.path.view()),
        (old.path.table(), new.path.table()),
        q as int,
        c,
    );
    lemma_judged_rows(step, p.opened, q as int, g);
    let v = HeldValue { kind: x.kind as nat, number: x.number as nat, data: x.data@ };
    let s = ValuesSent {
        plan: q,
        batch: bt,
        value: v,
        unit: unit as nat,
        g,
        c,
        ran,
        tables,
        r: Ok(()),
    };
    reveal(aux_input_record_valid);
    reveal(step_of_value);
    x.request.lemma_gives();
    assert(bt.requests@[0] == x.request);
    lemma_build_asked(p, g, q as int);
    assert(n0 < usize::MAX) by {
        assert(bt.wf());
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        assert(bt.requests@[0].wf());
    }
    lemma_one_row(
        bt,
        v,
        unit as nat,
        n0,
        BatchNumbers { requests: 1, steps: 1, outputs: 0, count: 1, least: 1, end: 1 },
    );
    lemma_build_judged((p, p), tables, g, c);
    lemma_env_means(n0, x.leaf, x.data@, cx);
    assert(values_judged(old, s)) by {
        assert(c.record().made().batch == Some(bt)) by {
            reveal(judged_for);
        }
        reveal(values_judged);
    }
    assert(env_of_value(s, old.links(), cx, n0)) by {
        let id = leaf_of(n0, x.leaf);
        assert(value_env(n0, x.leaf, x.data@) =~= IMap::<ValueId, Outcome>::empty().insert(
            id,
            Outcome::Ok(x.data@.meaning(cx)->0),
        ));
        reveal(env_of_value);
    }
    lemma_build_home((p, p), tables, g, c);
    lemma_build_sends(p, old.path.table(), g, c);
    assert(new.own.right() && readouts_holds(new.reads) && new.reads.next_record() == p.next) by {
        old.lemma_own_right();
        old.lemma_readouts_holds();
        old.lemma_numbers_right();
        reveal(numbers_right);
    }
    s
}

/// **The call's answer**, after an Ok and after a failure. `s0`: the record as it was built, and
/// `s` with the answer. `linked`: the engine after the link. The record leaves the engine as it is,
/// and so does a stop, except that the engine is then marked as broken.
pub(in crate::execution_state) proof fn lemma_value_went<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: ValuesSent,
    s0: ValuesSent,
    linked: EngineHandle<L::Ops, R>,
)
    requires
        t.before() && t.w2 == t.w && t.old.fault is None && values_judged(t.old, s0) && s == (
        ValuesSent { tables: s.tables, r: s.r, ..s0 }) && s.tables.0 == s0.tables.0,
        // The path.
        submit_asks(t.old.path.view(), s.tables.0, s.c) && submit_gives(
            (t.old.path.view(), t.new.path.view()),
            s.tables,
            s.c,
            s.at(),
            s.r,
        ),
        s.tables == (t.old.path.table(), t.new.path.table()) && t.new.path.inv()
            && t.new.path.startup() == t.old.path.startup(),
        t.new == (ExecutionState {
            path: t.new.path,
            reads: t.new.reads,
            handle: t.new.handle,
            own: t.new.own,
            kinds: t.new.kinds,
            table: t.new.table,
            took: t.new.took,
            fault: t.new.fault,
            ..t.old
        }),
        // The link.
        linked.inv() && linked.name() == t.old.handle.name() && linked.states_name()
            == t.old.handle.states_name() && linked.rule() == t.old.handle.rule()
            && linked.outputs() == t.old.handle.outputs(),
        linked.pages() == t.old.handle.pages() && linked.broken() == t.old.handle.broken()
            && linked.chain_stores() == t.old.handle.chain_stores() && linked.issuer()
            == t.old.handle.issuer(),
        linked.taken() == t.old.handle.taken() && linked.steps().value_linked(
            t.old.handle.steps(),
            s.value,
            s.unit,
        ),
        // The library's own stores.
        t.new.own.right() && t.new.own.drivers() == t.old.own.drivers() && t.new.own.plans()
            == t.old.own.plans(),
        t.new.own.recorded_actions() == t.old.own.recorded_actions() + skipped::<DriverListOf<L>>(1)
            && records_longer(t.old.own.records(), t.new.own.records()),
        forall|x: CellContents| #[trigger] t.old.own.follows(x) ==> t.new.own.follows(x),
        // The ghosts.
        t.new.kinds@ == if values_listed(t) {
            t.old.kinds@.push(s.kind())
        } else {
            t.old.kinds@
        },
        ({
            let (steps, n) = (linked.steps(), t.new.ran());
            &&& t.new.table@ == table_next(
                t.w.m,
                record_below(steps.requests(), n),
                StepGraph { steps: steps.step_graph().steps.take(n as int), ..steps.step_graph() },
                t.links(),
            )
            &&& t.new.took@ == took_next(
                steps,
                t.w,
                t.links(),
                leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
                n,
            )
        }),
        // What the block says of the leaf is what the value's bytes mean.
        env_of_value(
            s0,
            t.links(),
            t.old.path.startup().served().pe().codecs,
            t.old.handle.steps().step_graph().steps.len(),
        ),
        // The answer.
        match s.r {
            Ok(_) => t.new.fault is None && t.new.handle == linked && noted(
                t.old.reads,
                t.new.reads,
                Some(s.plan),
                s.ran,
                Seq::empty(),
            ) && readouts_holds(t.new.reads) && s.ran
                == t.old.handle.steps().step_graph().steps.len() + 1,
            Err(_) => t.new.fault is Some && engine_and_pages_same(linked, t.new.handle)
                && t.new.handle.broken() && t.new.handle.inv() && t.new.reads == t.old.reads,
        },
    ensures
        values_out(t, s),
        t.new.holds() && t.new.grew(&t.old) && t.new.same_clients(&t.old),
        s.r is Ok ==> t.old.next_record() == t.old.path.view().next && t.new.next_record()
            == t.old.next_record() + 1 && t.new.in_flight() == t.old.in_flight() + 1,
{
    let (a, b) = (t.old.reads, t.new.reads);
    assert(values_judged(t.old, s)) by {
        reveal(values_judged);
    }
    assert(env_of_value(
        s,
        t.links(),
        t.old.path.startup().served().pe().codecs,
        t.old.handle.steps().step_graph().steps.len(),
    )) by {
        reveal(env_of_value);
    }
    lemma_value_ran(t, s);
    t.old.lemma_engine_inv();
    t.new.path.lemma_inv_state();
    assert(s.value.kind < t.links().aux_input_kinds.len()) by {
        reveal(values_judged);
    }
    if values_listed(t) {
        lemma_value_env(t, s, linked.steps(), t.new.ran());
    }
    assert(t.new.own.recorded_actions() =~= t.old.own.recorded_actions().push(None));
    assert(readouts_holds(a) && a.next_record() == t.old.path.view().next) by {
        t.old.lemma_readouts_holds();
        t.old.lemma_numbers_right();
        reveal(numbers_right);
    }
    if s.r is Ok {
        lemma_owes_none(a, b, s.plan, s.ran);
        reveal(pass_flight);
    }
    assert(values_out(t, s)) by {
        reveal(values_out);
    }
    lemma_values_hold(t, s);
}

} // verus!
