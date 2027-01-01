//! **Where each auxiliary input that a record reads lies**: in the unit that its batch token's word
//! names, where the record that computed it left it (`values_join::values_sourced`).
//!
//! The join is the engine's (`values_source::lemma_values_sourced`). This file has what the session
//! shows it of each finished record (`values_shown`): whose values the record's plan makes, and in
//! which unit, from the list of records and what each was checked for (`record_makes`); and what
//! the block told the batch tokens about their auxiliary inputs (`rows_say`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    serving_names::{block_stands, lemma_block_stands, lemma_kind_known, serving_at},
    serving_pages::{lemma_ground, lemma_loaded, lemma_plan_kind, loaded},
    value_kind::lemma_record_makes,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    cache_slots::block_everywhere,
    names::{
        in_session::{kept_for, lemma_recorded_lines},
        lemma_named_lines, batched_requests_of_kind, value_at, is_value_record,
    },
    opened_ok::lemma_value_unit,
    opened_plans::value_unit::unit_named,
    path::groups::{lemma_path, lemma_state},
    session_run::lemma_records_are,
    values_join::values_sourced,
    values_source::{
        lemma_values_sourced, made_step, record_makes, rows_said, rows_say, unit_key, values_shown,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    batch::Batch,
    frame_names::{lemma_position_names_step, first_token_index},
    staged_facts::{
        cell_facts::lemma_parts_inside,
        record_aux_inputs::{
            aux_inputs_opened, aux_say, value_tables_of, AuxiliaryInputTables, TokenAuxiliaryInput,
        },
        record_check::{
            block_aux_say, block_checked, block_in, parts_cover, parts_inside, InboxPart,
            InvocationCheckInputs,
        },
        written::placed_words::{aux_in, lemma_placed_table},
        record_open::places_opened,
        record_params::rows_counted,
    },
    stores::{entry_fact, entry_there},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, lemma_old_key, value_group};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    entry_kinds::{entry_kinds_known, kind_known, updates_only},
    page_copies::{by_param, int_at},
    kept_values::{about_value, values_followed},
    kept_values_cells::made_key,
    kept_values_kind::{reads_value_tables, value_of_kind, ValueUnitTables},
    kept_whole::lasting,
    proposals::{proposes, states_no_value},
    std_stores::StdStores,
    stores::StoreList,
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, invocation_entry};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{ItemKey, Names, ParamId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::entry_sourced;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a record makes
/// A record that computes a value has one batch token, with token index 0, and its key names the
/// step.
proof fn lemma_made_named(b: Batch)
    requires
        is_value_record(b) && b.wf(),
    ensures
        ({
            let n = batched_requests_of_kind(SubmittedAs::Values(b)).names(StepId(0));
            n.contains_key(made_key()) && n[made_key()] == made_step(b)
        }),
{
    reveal(is_value_record);
    b.lemma_batch();
    let request = b.den()[0];
    assert(request.wf() && b.den().len() == 1);
    lemma_position_names_step(b.den(), StepId(0), 0, 0);
    reveal_with_fuel(first_token_index, 1);
    assert(request.chain[0] == made_step(b));
}

/// **Record `m` makes the value that it is noted for, in the unit that it is noted for, and every
/// other record makes none.**
proof fn lemma_makes<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int)
    requires
        serving_at(s, w, k, ck) && 0 <= m <= k,
    ensures
        record_makes(s.session().opened.1.raw, w.r, s.kinds@, m),
{
    let (p, o, x, r) = (s.path.view(), s.session(), s.written(), w.r);
    let (dx, kind) = (p.opened.1.raw, s.kinds@[m]);
    lemma_ground(s, w, k, ck);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    assert(coral_runtime_execution::session::weights_sourced::loads_first(r, o.opened.1.load_plan)
        && r.invocations[0].plan == o.opened.1.load_plan) by {
        lemma_loaded(s, w, k, ck);
        reveal(coral_runtime_execution::session::weights_sourced::weights_ready);
        reveal(coral_runtime_execution::session::weights_sourced::loads_first);
    }
    lemma_plan_kind(o, r, k, m);
    let q = r.invocations[m].plan as int;
    lemma_record_makes::<B, K>(p.opened.0, p.opened.1, p.host.0, x, m);
    if let SubmittedAs::Values(b) = kind {
        lemma_recorded_lines(o, r, k);
        lemma_named_lines(o.lists.2[m], m, kind, kept_for(o, m));
        assert(is_value_record(b) && b.wf());
        lemma_made_named(b);
        lemma_value_unit::<B, K>(p.opened.0, p.opened.1, p.host.0, q);
        let ns = x.opened[q].spec_params()->Some_0.names;
        assert(record_written(x, m)) by {
            reveal(written_right);
        }
        assert(rows_counted(
            ns,
            r.invocations[m].args.ints,
            batched_requests_of_kind(kind),
            0,
            value_at(b).1 as u32,
        ) && value_at(b).1 <= u32::MAX) by {
            reveal(record_written);
            let (made, block) = choose|made: InvocationCheckInputs, block: Seq<u8>| #[trigger]
                record_made(x, m, made, block);
        }
        let args = r.invocations[m].args;
        assert(args_ok(w.d, r.invocations[m].plan, args)) by {
            lemma_kind_known_args(s, w, k, ck, m);
        }
        assert(args.ints.contains_key(ParamId(ns.buffer_part as nat))) by {
            reveal(unit_named);
            reveal(DeploymentData::den);
            reveal(PlanData::den);
            lemma_frame_params(w.d, r.invocations[m].plan, args, dx.plans@[q].frame);
            coral_plan_analysis::ranges::lemma_params_ints(args, dx.plans@[q].frame.params@);
        }
        assert(int_at(args, ns.buffer_part) == value_at(b).1) by {
            reveal(rows_counted);
        }
        assert(unit_named(dx, q, ns.buffer_part));
    }
    reveal(record_makes);
}

/// The arguments of a finished record are the plan's.
proof fn lemma_kind_known_args<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int)
    requires
        serving_at(s, w, k, ck) && 0 <= m <= k,
    ensures
        args_ok(w.d, w.r.invocations[m].plan, w.r.invocations[m].args),
{
    lemma_ground(s, w, k, ck);
    lemma_finished_invocations(w.d, w.r, k);
    assert(invocation_physical(w.d, w.r.invocations[m]));
    reveal(invocation_physical);
}

// ---------------------------------------------------------------- What a record's rows were told
/// A plan that runs no step and is of no request has no entry fact about an auxiliary input of a
/// request: the plan verifier knows no such fact there.
proof fn lemma_updates_read_none<S: StoreList>(dx: DeploymentData, q: int, x: int, kind: u64)
    requires
        entry_kinds_known::<S>(dx) && 0 <= q < dx.plans@.len() && updates_only(dx.plans@[q]),
    ensures
        !value_of_kind(dx, q, x, kind),
{
    if value_of_kind(dx, q, x, kind) {
        let a = dx.plans@[q].entry@[x];
        assert(kind_known::<S>(dx, q, a)) by {
            reveal(entry_kinds_known);
        }
        let t = a->Stores_target;
        assert(is_const(t.group.den(), value_group(kind)) && value_group(kind) <= -5);
        lemma_old_key(t.group.den(), t.index.den());
        assert(!by_param(a));
        reveal(lasting);
        reveal(AssertData::den);
    }
}

/// Each unit that a token record reads is one that its names `n` say.
#[verifier::opaque]
spec fn units_named_there(kind: SubmittedAs, n: Names) -> bool {
    kind matches SubmittedAs::Tokens(b) ==> forall|at: (nat, nat)| #[trigger]
        b.held@.contains_key(at) ==> n.contains_key(unit_key(at)) && n[unit_key(at)] == b.held@[at]
}

/// `rows_say`, from what the block says at the record's start, with nothing of the session around
/// it.
proof fn lemma_block_rows(
    dx: DeploymentData,
    r: Run,
    kinds: Seq<SubmittedAs>,
    m: int,
    f: Option<AuxiliaryInputTables>,
    tokens: Seq<TokenAuxiliaryInput>,
    bp: (Seq<u8>, Seq<InboxPart>),
)
    requires
        reads_value_tables(dx, r.invocations[m].plan as int, value_tables_of(f)),
        block_aux_say(bp.0, bp.1, f, tokens),
        block_in(invocation_entry(r.invocations[m]), r.invocations[m].args, bp.1, bp.0)
            && parts_inside(bp.1, bp.0.len() as int),
        units_read(kinds[m], tokens),
        units_named_there(kinds[m], r.invocations[m].names),
    ensures
        rows_say(dx, r, kinds, m, value_tables_of(f), tokens),
{
    let (st, (block, parts)) = (r.invocations[m], bp);
    let e = invocation_entry(st);
    reveal(block_aux_say);
    if let Some(x) = f {
        reveal(aux_in);
        reveal(aux_say);
        if let Some(v) = x.values {
            let n = x.tokens as nat;
            lemma_placed_table(e, st.args, parts, block, v.has, WordKindData::I32, n);
            lemma_placed_table(e, st.args, parts, block, v.unit, WordKindData::I32, n);
        }
    }
    // A batch token that names a unit is of a token record, for no other kind of record finds one.
    // Its unit is among those that the names say.

    assert forall|i: int| 0 <= i < tokens.len() implies ((#[trigger] tokens[i]).unit matches Some(u)
        ==> kinds[m] is Tokens && kinds[m]->Tokens_0.held@.contains_key(
        (u.0 as nat, u.1 as nat),
    )) by {
        if let Some(u) = tokens[i].unit {
            assert(record_effects(kinds[m]).finds.contains_key((u.0 as nat, u.1 as nat)));
        }
    }
    reveal(units_named_there);
    reveal(rows_say);
}

/// **What the block of record `m` told its batch tokens about their auxiliary inputs**, for a
/// record that was sent a block: a batch's, one request's or a value's.
proof fn lemma_block_says<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int) -> (g: (
    Option<ValueUnitTables>,
    Seq<TokenAuxiliaryInput>,
))
    requires
        serving_at(s, w, k, ck) && 0 < m <= k,
        s.kinds@[m] is Tokens || s.kinds@[m] is OneRequest || s.kinds@[m] is Values,
    ensures
        rows_say(s.session().opened.1.raw, w.r, s.kinds@, m, g.0, g.1),
{
    let (o, x, r) = (s.session(), s.written(), w.r);
    let (dx, st) = (o.opened.1.raw, r.invocations[m]);
    lemma_kind_known(s, w, k, ck, m);
    let (made, block) = lemma_block_stands(s, w, k, ck, m);
    reveal(block_stands);
    let q = st.plan as int;
    let at = x.opened[q].spec_table_places();
    let tables = value_tables_of(at.aux_inputs);
    assert(reads_value_tables(dx, q, tables)) by {
        reveal(places_opened);
        reveal(aux_inputs_opened);
    }
    assert(block_in(invocation_entry(st), st.args, made.parts, block)) by {
        lemma_entry_block(s, w, k, ck, m, made.parts, block);
    }
    // The block's words of the tables of auxiliary inputs, which the check judged, are where the
    // record starts.
    assert(block_aux_say(block, made.parts, at.aux_inputs, made.token_aux_inputs) && parts_cover(
        made.parts,
        block.len() as int,
    )) by {
        reveal(block_checked);
    }
    lemma_parts_inside(made.parts, block.len() as int);
    assert(units_named_there(s.kinds@[m], st.names)) by {
        reveal(units_named_there);
        if let SubmittedAs::Tokens(b) = s.kinds@[m] {
            lemma_named_lines(o.lists.2[m], m, s.kinds@[m], kept_for(o, m));
            let n = batched_requests_of_kind(s.kinds@[m]).names(StepId(0));
            coral_runtime_execution::session::names::step_across::lemma_over_keys(
                st.names,
                b,
                n,
                kept_for(o, m),
            );
            assert forall|u: (nat, nat)| #[trigger]
                b.held@.contains_key(u) implies st.names.contains_key(unit_key(u))
                && st.names[unit_key(u)] == b.held@[u] by {
                lemma_held_kind(s, w, k, ck, m, u);
                let kind = u.0 as u64;
                assert(b.held@.contains_key((kind as nat, u.1)));
                assert(unit_key(u) == (ItemKey { group: value_group(kind), index: u.1 as int }));
            }
        }
    }
    lemma_block_rows(dx, r, s.kinds@, m, at.aux_inputs, made.token_aux_inputs, (block, made.parts));
    (tables, made.token_aux_inputs)
}

/// The record's block is in memory where the record starts: at the start of its first event.
proof fn lemma_entry_block<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    m: int,
    parts: Seq<coral_runtime_table_checks::staged_facts::record_check::InboxPart>,
    block: Seq<u8>,
)
    requires
        serving_at(s, w, k, ck) && 0 < m <= k,
        block_everywhere(w.r, m, parts, block),
    ensures
        block_in(invocation_entry(w.r.invocations[m]), w.r.invocations[m].args, parts, block),
{
    lemma_ground(s, w, k, ck);
    lemma_finished_invocations(w.d, w.r, k);
    assert(invocation_physical(w.d, w.r.invocations[m]));
    assert(w.r.invocations[m].units.len() > 0 && w.r.invocations[m].units[0].events.len() > 0) by {
        reveal(invocation_physical);
        reveal(coral_spec::execution::run::written::plans_run);
    }
    reveal(block_everywhere);
    assert(invocation_entry(w.r.invocations[m]) == w.r.invocations[m].units[0].events[0].m0);
}

/// The kinds of the units that a token record is named with fit a `u64`, as a key needs: each unit
/// was filled by a record that was checked for its kind.
proof fn lemma_held_kind<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    m: int,
    u: (nat, nat),
)
    requires
        serving_at(s, w, k, ck) && 0 < m <= k,
        s.kinds@[m] matches SubmittedAs::Tokens(b) && b.held@.contains_key(u),
    ensures
        u.0 <= u64::MAX,
{
    lemma_ground(s, w, k, ck);
    lemma_named_values(s, w, k, ck);
    reveal(coral_runtime_execution::session::names::values_before::values_named);
    assert forall|i: int| 0 <= i < m implies ((#[trigger] s.kinds@[i]) matches SubmittedAs::Values(
        b,
    ) ==> is_value_record(b)) by {
        lemma_makes(s, w, k, ck, i);
        reveal(record_makes);
    }
    let j = coral_runtime_execution::session::values_source::lemma_last_filled(s.kinds@, m, u);
    lemma_makes(s, w, k, ck, j);
    reveal(record_makes);
}

/// Each token record was named with what the units held when it started. This is the session's own
/// clause.
proof fn lemma_named_values<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        serving_at(s, w, k, ck),
    ensures
        coral_runtime_execution::session::names::values_before::values_named(s.kinds@),
{
    assert(s.state_holds());
    s.lemma_engine_right();
    s.lemma_values_right();
    reveal(engine_right);
    reveal(values_right);
}

/// **What every record told its batch tokens.** A record that was sent no block runs a plan with no
/// fact about a value.
proof fn lemma_rows_say<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, m: int) -> (g: (
    Option<ValueUnitTables>,
    Seq<TokenAuxiliaryInput>,
))
    requires
        serving_at(s, w, k, ck) && 0 < m <= k,
    ensures
        rows_say(s.session().opened.1.raw, w.r, s.kinds@, m, g.0, g.1),
{
    let kind = s.kinds@[m];
    if kind is Tokens || kind is OneRequest || kind is Values {
        lemma_block_says(s, w, k, ck, m)
    } else {
        let (dx, q) = (s.session().opened.1.raw, w.r.invocations[m].plan as int);
        lemma_ground(s, w, k, ck);
        lemma_kind_known(s, w, k, ck, m);
        assert(entry_kinds_known::<L::Stores>(dx)) by {
            reveal(startup_facts);
        }
        assert forall|x: int, c: u64| !#[trigger] value_of_kind(dx, q, x, c) by {
            if proposes(dx, q) {
                reveal(states_no_value);
            } else {
                assert(updates_only(dx.plans@[q]));
                lemma_updates_read_none::<L::Stores>(dx, q, x, c);
            }
        }
        assert(reads_value_tables(dx, q, None)) by {
            reveal(reads_value_tables);
        }
        assert(rows_say(dx, w.r, s.kinds@, m, None, Seq::empty())) by {
            reveal(rows_say);
        }
        (None, Seq::empty())
    }
}

/// **What the session shows of all its records up to `k`**: whose values each makes, and what each
/// told its batch tokens.
proof fn lemma_all_shown<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        serving_at(s, w, k, ck),
    ensures
        values_shown(s.session().opened.1.raw, w.r, s.kinds@, k),
{
    let (dx, r, kinds) = (s.session().opened.1.raw, w.r, s.kinds@);
    lemma_ground(s, w, k, ck);
    lemma_named_values(s, w, k, ck);
    assert forall|i: int| 0 <= i <= k implies #[trigger] record_makes(dx, r, kinds, i) by {
        lemma_makes(s, w, k, ck, i);
    }
    assert forall|i: int| 0 < i <= k implies #[trigger] rows_said(dx, r, kinds, i) by {
        let g = lemma_rows_say(s, w, k, ck, i);
        assert(rows_say(dx, r, kinds, i, g.0, g.1));
        reveal(rows_said);
    }
    reveal(values_shown);
}

/// **The library lists the kind of an entry fact about a value**: else the plan verifier would not
/// know the fact.
proof fn lemma_value_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>, at: (int, int))
    requires
        serving_at(s, w, k, ck) && entry_there(s.session().opened.1.raw, w.r, k, at),
        about_value(entry_fact(s.session().opened.1.raw, w.r, at)) && !by_param(
            entry_fact(s.session().opened.1.raw, w.r, at),
        ),
    ensures
        <L::Stores as StoreList>::knows(entry_fact(s.session().opened.1.raw, w.r, at)),
{
    let (dx, q) = (s.session().opened.1.raw, w.r.invocations[at.0].plan as int);
    let a = entry_fact(dx, w.r, at);
    lemma_ground(s, w, k, ck);
    lemma_kind_known(s, w, k, ck, at.0);
    assert(kind_known::<L::Stores>(dx, q, a)) by {
        reveal(startup_facts);
        reveal(entry_kinds_known);
    }
    let kind = choose|kind: u64|
        is_const(a->Stores_target.group.den(), #[trigger] value_group(kind));
    assert(value_group(kind) <= -5);
    reveal(lasting);
    reveal(AssertData::den);
}

// ---------------------------------------------------------------- All
/// **Each auxiliary input of a request that a record up to `k` reads has its source**, while record
/// `k` has finished.
///
/// The names of the reading record say which step's value the unit holds (`values_before` of the
/// session's kinds, by `values_right`); that step's record wrote the unit whole and named the step
/// (`values_followed`), and no record between them stores there: only one that computes a value
/// does, in the unit that the session noted for it (`written_right`), which `values_before` would
/// have.
pub(super) proof fn lemma_values_there<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        serving_at(s, w, k, ck),
    ensures
        values_sourced::<L::Kinds>(s.session().opened.1.raw, w.r, k),
{
    let (p, dx, r, kinds) = (s.path.view(), s.session().opened.1.raw, w.r, s.kinds@);
    let n = p.opened.1.keys.parts;
    let read = |m: int, x: int|
        {
            let a = entry_fact(dx, r, (m, x));
            entry_there(dx, r, k, (m, x)) && about_value(a) && !by_param(a) && !StdStores::knows(a)
                && !L::Kinds::knows(a)
        };
    if exists|m: int, x: int| #[trigger] read(m, x) {
        let (m, x) = choose|m: int, x: int| #[trigger] read(m, x);
        let a = entry_fact(dx, r, (m, x));
        lemma_value_listed(s, w, k, ck, (m, x));
        L::lemma_kinds(dx, n, a);
        assert(values_followed(dx, n)) by {
            lemma_ground(s, w, k, ck);
            reveal(startup_facts);
        }
        lemma_loaded(s, w, k, ck);
        lemma_all_shown(s, w, k, ck);
        lemma_values_sourced::<L::Kinds>(dx, loaded(p, r, k), n, kinds);
    } else {
        reveal(values_sourced);
        assert forall|m: int, x: int|
            entry_there(dx, r, k, (m, x)) && about_value(entry_fact(dx, r, (m, x))) && !by_param(
                entry_fact(dx, r, (m, x)),
            ) && !StdStores::knows(entry_fact(dx, r, (m, x))) && !L::Kinds::knows(
                entry_fact(dx, r, (m, x)),
            ) implies #[trigger] entry_sourced(dx.den(), r, m, x) by {
            assert(read(m, x));
        }
    }
}

} // verus!
