//! What the plan says of a readout: its block, its pick, its form and counts, and the buffer that
//! is its home.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::args_given::{range_from_open, ranges_from_open};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::backed::{target_of, view_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::block_stays::lemma_block_at_ends;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::runs_subs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::{
    AllocationRange, allocation_bytes, allocation_fits_range, allocation_ranges_ok, buffer_placed,
    lemma_in_home, lemma_placed_named, one_memory_apart, placed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_sources::{
    all_sources_in, lemma_op_stores_miss, writes_miss,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_writes::records_placed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::inbox_names::allocation_ranges_below;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    batched_requests_of_kind, lemma_named_lines, step_across::names_over,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kept_for, lemma_ends_lines, lemma_kinds_lines, lemma_recorded_lines, names_recorded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_there::lemma_kept_agree;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::ends_staged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::params_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_args_fit, lemma_inbox_ran};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state, path_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_written_subs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::output_place;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    batch_steps, first_token_index, frame_names, lemma_batch_len, lemma_batch_token_names,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::lemma_last_step_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::{lemma_table_word, table_word};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    cell_facts::lemma_parts_inside,
    record_check::parts_cover,
    written::placed_words::{block_words, lemma_placed_table},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    InvocationCheckInputs, block_checked, block_in, lemma_steps_all_give, params_counted,
    part_in_memory, steps_all_give, tokens_are_outputs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_exits::{
    exit_counted, exit_picked, exits_counted, exits_picked, index_for, placed_plain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::places_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::rows_counted;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{
    PicksAt, gives, lemma_emitting, lemma_output_runs, output_count_before, output_step,
    output_token, pick_entry, picks_match, picks_of_request,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_param::param_term;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{emits_output, links_ok, stages_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::{holds_view, host_read_unit, plain_block, view_word_free};
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::output_stage;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::{OutputFact, dense_rows, names_batch_token, output_fact_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::dense_rows::{holds_bytes, lemma_holds_from_slot, row_pt};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::sources_named_ok;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lemma_entry_facts_hold_at;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{holds_at, names_honest, source_byte};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    Addr, Args, BufferId, DeviceId, ItemKey, Mem, ParamId, Point, addr_plus, agree_on, eval_affine,
    eval_linear, view_footprint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    Deployment, args_ok, buffer_bytes, contract_of, invocation_exit, is_host, optimized_graph,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Run, op_event_ok, ops_in_events, submission_prefix_rules};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, OperatorGraph, StageId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use super::{
    OutputProofInputs, block_made, block_there, row_shown, session_says, slot_inside, world_did,
};
#[cfg(verus_keep_ghost)]
use super::boxed::{lemma_bound_at, lemma_index_at, lemma_output_whole, lemma_read_home};
#[cfg(verus_keep_ghost)]
use super::super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::clauses::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Record `n` of the run is the listed one, its arguments fit its plan, and its plan is one of the
/// opened ones.
pub(super) proof fn lemma_listed_as<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
    ensures
        ({
            let (st, x, l) = (z.run.r.invocations[n], z.path.lists.2[n], z.path.lists.2);
            &&& n < z.run.r.invocations.len() && n < l.len() && n < z.written.kinds.len()
                && z.written.kinds == z.session.kinds && z.session.lists == z.path.lists
            &&& st.plan == x.plan && st.args == x.args && args_ok(z.run.d, st.plan, st.args)
                && path_state(z.path, z.run.d)
        }),
{
    let (p, d, r) = (z.path, z.run.d, z.run.r);
    reveal(session_says);
    lemma_path(p, d, r);
    assert(n < p.lists.2.len()) by {
        reveal(runs_subs);
    }
    lemma_args_fit(p, d, n);
    assert(r.invocations[n].plan == p.lists.2[n].plan && r.invocations[n].args == p.lists.2[n].args)
        by {
        reveal(runs_subs);
    }
    assert(z.written.kinds.len() == p.lists.2.len()) by {
        reveal(written_right);
    }
}

/// No op stored into a host unit's source, in the whole trace.
pub(super) proof fn lemma_sources_stay<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>)
    requires
        session_says(z) && world_did(z),
    ensures
        sources_named_ok(z.run.r, z.path.sides.ran()),
{
    let (d, r, ran) = (z.run.d, z.run.r, z.path.sides.ran());
    reveal(session_says);
    reveal(world_did);
    reveal(sources_unwritten);
    let src = choose|src: ISet<Addr>| #[trigger]
        all_sources_in(d, ran, src) && writes_miss(d, r, src);
    lemma_unfinished(d, r, z.last_collected);
    reveal(sources_named_ok);
    reveal(names_honest);
    assert forall|k: (DeviceId, int), a: Addr, i: int|
        ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some && 0 <= i
            < r.trace.ops.len() implies !(#[trigger] r.trace.ops[i].event.stores.contains(a)) by {
        assert(src.contains(a)) by {
            reveal(all_sources_in);
        }
        reveal(ops_in_events);
        reveal(submission_prefix_rules);
        lemma_entry_facts_hold_at(d, r, r.trace.ops.len() as int, i);
        assert(op_event_ok(d, r, i));
        lemma_op_stores_miss(d, r, src, i, a);
    }
}

/// What a record of steps was given, as it was checked before the call. This says nothing about a
/// device or the host.
pub(super) proof fn lemma_block_made<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
) -> (g: (InvocationCheckInputs, Seq<u8>))
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens || z.session.kinds[n] is OneRequest,
    ensures
        block_made(z, n, g.0) && block_sent(z.path.lists.0[n], g.0, g.1),
{
    let x = z.written;
    lemma_listed_as(z, n);
    reveal(session_says);
    assert(record_written(x, n)) by {
        reveal(written_right);
        assert(x.kinds[n] is Tokens || x.kinds[n] is OneRequest);
    }
    reveal(record_written);
    choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
        block_sent(x.lists.0[n], m, block) && block_made(z, n, m)
}

/// What a record of steps was given, at its end.
pub(super) proof fn lemma_block_there<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
) -> (g: (InvocationCheckInputs, Seq<u8>))
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens || z.session.kinds[n] is OneRequest,
    ensures
        block_there(z, n, g.0, g.1),
{
    let (p, d, r, ran) = (z.path, z.run.d, z.run.r, z.path.sides.ran());
    lemma_sources_stay(z);
    let (m, block) = lemma_block_made(z, n);
    reveal(session_says);
    reveal(world_did);
    lemma_path(p, d, r);
    lemma_listed_as(z, n);
    lemma_inbox_ran(p, d, r, n, m.parts, block);
    let bodies = lemma_written_subs(d, r, p.lists.2);
    assert(block_in(invocation_exit(r.invocations[n]), r.invocations[n].args, m.parts, block)) by {
        reveal(block_in);
        assert forall|y: int| 0 <= y < m.parts.len() implies part_in_memory(
            invocation_exit(r.invocations[n]),
            r.invocations[n].args,
            #[trigger] m.parts[y],
            block,
        ) by {
            let one = seq![m.parts[y]];
            lemma_block_at_ends(d, p.lists.2, bodies, r, ran, (z.last_collected, n), (one, block));
            assert(one[0] == m.parts[y]);
        }
    }
    reveal(block_there);
    (m, block)
}

// ---------------------------------------------------------------- The row that the index names
/// What verified startup says of the plan of record `n`: its places are the plan's own, and its
/// parameters count the record's batch tokens and outputs.
pub(super) proof fn lemma_plan_known<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens || z.session.kinds[n] is OneRequest,
    ensures
        ({
            let (st, kind, o, c) = (
                z.run.r.invocations[n],
                z.session.kinds[n],
                z.path.opened.0,
                z.path.opened.1,
            );
            let po = o.spec_plans()[st.plan as int];
            &&& st.plan < o.spec_plans().len() && c.raw.den() == z.run.d
            &&& places_opened(c.raw, st.plan as int, po.spec_table_places())
                && po.spec_table_places().gives
            &&& params_opened(
                c.raw.plans@[st.plan as int],
                c.keys.parts,
                po.spec_table_places(),
                po.spec_plan_invocation_kind(),
                po.spec_params(),
            )
            &&& po.spec_params() matches Some(ps) && rows_counted(
                ps.names,
                st.args.ints,
                batched_requests_of_kind(kind),
                counted_as(kind).0,
                counted_as(kind).1,
            )
        }),
{
    let (p, d, st) = (z.path, z.run.d, z.run.r.invocations[n]);
    let (o, c, q) = (p.opened.0, p.opened.1, st.plan as int);
    lemma_listed_as(z, n);
    reveal(session_says);
    lemma_state(p, d);
    assert(record_written(z.written, n)) by {
        reveal(written_right);
        assert(z.written.kinds[n] is Tokens || z.written.kinds[n] is OneRequest);
    }
    reveal(record_written);
    assert(o.spec_plans().len() == c.raw.plans@.len() && plan_ok::<B, K>(
        o.spec_plans()[q],
        c,
        p.host.0,
        o.spec_hosts(),
        q,
    )) by {
        reveal(opened_ok);
    }
    reveal(plan_ok);
}

/// What verified startup and the readouts say of plan `q` of a record that gave an output: its
/// places, its parameters, and its output's exit fact.
pub(super) proof fn lemma_plan_says<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    f: OutputFact,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens || (z.session.kinds[n] matches SubmittedAs::OneRequest {
            last_step,
            ..
        } && last_step.last is Some),
        output_fact_ok(z.run.d, z.run.r.invocations[n].plan, z.session.links.output, f),
    ensures
        ({
            let (q, d) = (z.run.r.invocations[n].plan as int, z.run.d);
            let po = z.path.opened.0.spec_plans()[q];
            let (args, b) = (
                z.run.r.invocations[n].args,
                d.plans[q].exit[f.exit as int]->Stores_view.bounds[0],
            );
            &&& args_ok(d, q as nat, args)
            &&& d.plans[q].exit[f.exit as int] is Stores && names_batch_token(
                d.plans[q].exit[f.exit as int]->Stores_target,
            )
            &&& placed_plain(d.plans[q].exit[f.exit as int]->Stores_view)
            &&& exit_picked(
                d.plans[q].exit[f.exit as int],
                po.spec_table_places().picks,
                po.spec_table_places().every_step,
            )
            &&& exit_counted(
                d.plans[q].exit[f.exit as int],
                po.spec_table_places().picks,
                po.spec_table_places().picks_param,
            )
            &&& forall|id: ValueId|
                id.node == z.session.links.output ==> f.n == #[trigger] (optimized_graph(d).lens)(
                    id,
                )
            // Without a pick table: as many rows as the record has batch tokens.
            &&& po.spec_table_places().picks is None ==> forall|pt: Point|
                (#[trigger] eval_linear(args, pt, b)) == Some(
                    if z.session.kinds[n] is Tokens {
                        batched_requests_of_kind(z.session.kinds[n]).steps().len() as int
                    } else {
                        1
                    },
                )
        }),
{
    let (p, h, d, r) = (z.path, z.session, z.run.d, z.run.r);
    let (o, c, st) = (p.opened.0, p.opened.1, r.invocations[n]);
    let q = st.plan as int;
    lemma_plan_known(z, n);
    lemma_listed_as(z, n);
    reveal(session_says);
    lemma_state(p, d);
    let (po, ps) = (o.spec_plans()[q], o.spec_plans()[q].spec_params()->Some_0);
    assert(f.exit < d.plans[q].exit.len() && d.plans[q].exit[f.exit as int] is Stores
        && names_batch_token(d.plans[q].exit[f.exit as int]->Stores_target)) by {
        reveal(output_fact_ok);
    }
    // An output's rows are packed: no word names their place.
    assert(placed_plain(d.plans[q].exit[f.exit as int]->Stores_view)) by {
        reveal(output_fact_ok);
        reveal(dense_rows);
        reveal(placed_plain);
    }
    assert(exit_picked(
        d.plans[q].exit[f.exit as int],
        po.spec_table_places().picks,
        po.spec_table_places().every_step,
    ) && exit_counted(
        d.plans[q].exit[f.exit as int],
        po.spec_table_places().picks,
        po.spec_table_places().picks_param,
    )) by {
        reveal(places_opened);
        reveal(exits_picked);
        reveal(exits_counted);
    }
    assert(record_kind(h.kinds[n]) == po.spec_plan_invocation_kind()) by {
        lemma_listed_as(z, z.last_collected as int);
        reveal(names_right);
        assert(names_recorded(h, r, z.last_collected));
        lemma_kinds_lines(h, z.last_collected);
        assert(h.lists.2[n].plan == st.plan);
    }
    lemma_output_whole::<B, K>(o, c, p.host.0, q, f);
    if po.spec_table_places().picks is None {
        let b = d.plans[q].exit[f.exit as int]->Stores_view.bounds[0];
        let rows = c.keys.parts.token_count_param;
        let count = if h.kinds[n] is Tokens {
            batched_requests_of_kind(h.kinds[n]).steps().len() as int
        } else {
            1
        };
        assert(st.args.ints.contains_key(ParamId(rows as nat)) && st.args.ints[ParamId(rows as nat)]
            == count) by {
            reveal(params_opened);
            reveal(rows_counted);
        }
        assert forall|pt: Point| (#[trigger] eval_linear(st.args, pt, b)) == Some(count) by {
            lemma_bound_at(st.args, pt, rows as nat, 1);
        }
    }
}

/// In a memory that holds the record's block, the pick table's entry of output `o.1` of batched
/// request `o.0` is that output's token index.
pub(super) proof fn lemma_pick_there(
    m: Mem,
    args: Args,
    made: InvocationCheckInputs,
    block: Seq<u8>,
    b: Batch,
    k: PicksAt,
    o: (int, int),
)
    requires
        block_checked(block, made),
        block_in(m, args, made.parts, block),
        made.picks == Some(k) && made.batch == Some(b),
        b.wf(),
        gives(b, o.0, o.1),
    ensures
        table_word(m, args, k.at, k.kind, output_count_before(b, o.0) + o.1) == Some(
            output_token(b, o.0, o.1),
        ),
{
    let ws = block_words(made.parts, block, k.at, k.kind, k.entries as nat)->Some_0;
    assert(block_words(made.parts, block, k.at, k.kind, k.entries as nat) == Some(ws)
        && picks_match(ws, b) && parts_cover(made.parts, block.len() as int)) by {
        reveal(block_checked);
    }
    lemma_parts_inside(made.parts, block.len() as int);
    lemma_placed_table(m, args, made.parts, block, k.at, k.kind, k.entries as nat);
    assert(picks_of_request(ws, b, o.0) && output_count_before(b, b.requests@.len() as int)
        <= ws.len()) by {
        reveal(picks_match);
    }
    reveal(picks_of_request);
    assert(pick_entry(ws, b, o.0, o.1));
    lemma_emitting(b, o.0, b.requests@.len() as int);
    lemma_table_word(
        m,
        args,
        k.at,
        k.kind,
        k.entries as nat,
        ws,
        output_count_before(b, o.0) + o.1,
    );
}

/// **What the record's index form says of output `o.1` of batched request `o.0`**, at the record's
/// end and at any point of that output: its token index, by the pick table's entry, or, where each
/// batch token gives an output, by the output's own number.
pub(super) proof fn lemma_form_says<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    b: Batch,
    o: (int, int),
)
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] == SubmittedAs::Tokens(b) && b.wf(),
        gives(b, o.0, o.1),
        ({
            let at =
                z.path.opened.0.spec_plans()[z.run.r.invocations[n].plan as int].spec_table_places();
            at.picks is None ==> at.every_step
        }),
    ensures
        ({
            let st = z.run.r.invocations[n];
            let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
            forall|pt: Point|
                pt.len() > 0 && pt[0] == output_count_before(b, o.0) + o.1
                    ==> #[trigger] eval_affine(
                    invocation_exit(st),
                    st.args,
                    pt,
                    index_for(at.picks),
                ) == Some(output_token(b, o.0, o.1))
        }),
{
    let st = z.run.r.invocations[n];
    let (m1, at) = (
        invocation_exit(st),
        z.path.opened.0.spec_plans()[st.plan as int].spec_table_places(),
    );
    let (made, block) = lemma_block_there(z, n);
    assert(block_checked(block, made) && block_in(m1, st.args, made.parts, block) && made.picks
        == at.picks && made.every_step == at.every_step && made.batch == Some(b)) by {
        reveal(block_there);
    }
    match at.picks {
        Some(k) => {
            lemma_pick_there(m1, st.args, made, block, b, k, o);
        },
        None => {
            assert(steps_all_give(b)) by {
                reveal(block_checked);
                reveal(tokens_are_outputs);
            }
            lemma_every_row(b, o.0);
            lemma_output_runs(b, o.0, o.1);
        },
    }
    assert forall|pt: Point|
        pt.len() > 0 && pt[0] == output_count_before(b, o.0) + o.1 implies #[trigger] eval_affine(
        m1,
        st.args,
        pt,
        index_for(at.picks),
    ) == Some(output_token(b, o.0, o.1)) by {
        lemma_index_at(m1, st.args, at.picks, pt);
    }
}

/// **Output `o.1` of batched request `o.0` is one of the rows that the exit fact counts**: by the
/// number of outputs, or, where each batch token gives one, by the number of batch tokens.
pub(super) proof fn lemma_counts_past<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    f: OutputFact,
    b: Batch,
    o: (int, int),
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] == SubmittedAs::Tokens(b) && b.wf(),
        gives(b, o.0, o.1),
        output_fact_ok(z.run.d, z.run.r.invocations[n].plan, z.session.links.output, f),
    ensures
        forall|pt: Point|
            (#[trigger] eval_linear(
                z.run.r.invocations[n].args,
                pt,
                view_of(z.run.d, z.run.r, n, f).bounds[0],
            )) matches Some(c) && output_count_before(b, o.0) + o.1 < c,
{
    let (d, r, i) = (z.run.d, z.run.r, output_count_before(b, o.0) + o.1);
    let st = r.invocations[n];
    let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
    let (made, block) = lemma_block_made(z, n);
    lemma_plan_says(z, n, f);
    assert(block_checked(block, made) && made.batch == Some(b));
    let (v, top) = (view_of(d, r, n, f), output_count_before(b, b.requests@.len() as int));
    lemma_emitting(b, o.0, b.requests@.len() as int);
    match at.picks {
        Some(k) => {
            assert(at.picks_param is Some && v.bounds[0] == param_term(
                at.picks_param->Some_0 as nat,
            )) by {
                reveal(exit_counted);
            }
            let pp = at.picks_param->Some_0 as nat;
            assert(st.args.ints.contains_key(ParamId(pp)) && st.args.ints[ParamId(pp)] == top) by {
                assert(params_counted(made)) by {
                    reveal(block_checked);
                }
            }
            assert forall|pt: Point|
                (#[trigger] eval_linear(st.args, pt, v.bounds[0])) matches Some(c) && i < c by {
                lemma_bound_at(st.args, pt, pp, 0);
            }
        },
        None => {
            assert(steps_all_give(b)) by {
                reveal(block_checked);
                reveal(tokens_are_outputs);
            }
            lemma_every_row(b, o.0);
            let rows = batched_requests_of_kind(z.session.kinds[n]).steps();
            assert(rows == batch_steps(b.den(), b.den().len() as int));
            assert(i < rows.len());
        },
    }
}

/// **What the exit fact says of output `o.1` of batched request `o.0`**, at the record's end. Its
/// index is the output's token index, by the pick table's entry, or, where each batch token gives
/// an output, by the output's own number. And the output is one of the rows that the fact counts.
pub(super) proof fn lemma_index_says<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    f: OutputFact,
    b: Batch,
    o: (int, int),
)
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] == SubmittedAs::Tokens(b) && b.wf(),
        gives(b, o.0, o.1),
        output_fact_ok(z.run.d, z.run.r.invocations[n].plan, z.session.links.output, f),
    ensures
        ({
            let (st, i) = (z.run.r.invocations[n], output_count_before(b, o.0) + o.1);
            &&& forall|e: int|
                eval_affine(
                    invocation_exit(st),
                    st.args,
                    #[trigger] row_pt(i, e),
                    target_of(z.run.d, z.run.r, n, f).index,
                ) == Some(output_token(b, o.0, o.1))
            &&& forall|pt: Point|
                (#[trigger] eval_linear(
                    st.args,
                    pt,
                    view_of(z.run.d, z.run.r, n, f).bounds[0],
                )) matches Some(c) && i < c
        }),
{
    let (st, i) = (z.run.r.invocations[n], output_count_before(b, o.0) + o.1);
    let (m1, at) = (
        invocation_exit(st),
        z.path.opened.0.spec_plans()[st.plan as int].spec_table_places(),
    );
    let t = target_of(z.run.d, z.run.r, n, f);
    lemma_plan_says(z, n, f);
    lemma_counts_past(z, n, f, b, o);
    lemma_form_says(z, n, b, o);
    assert forall|e: int|
        eval_affine(m1, st.args, #[trigger] row_pt(i, e), t.index) == Some(
            output_token(b, o.0, o.1),
        ) by {
        let pt = row_pt(i, e);
        assert(pt.len() > 0 && pt[0] == i);
        assert(eval_affine(m1, st.args, pt, index_for(at.picks)) == Some(
            output_token(b, o.0, o.1),
        ));
    }
}

/// Where every step of every batched request gives an output, the outputs of batched request `x`
/// are its batch tokens, and there are as many batch tokens as outputs.
pub(super) proof fn lemma_every_row(b: Batch, x: int)
    requires
        b.wf() && steps_all_give(b),
        0 <= x < b.requests@.len(),
    ensures
        output_count_before(b, x) == first_token_index(b.den(), x) && b.requests@[x].count
            == b.requests@[x].emit_count() && b.requests@[x].emit_first() == 0,
        batch_steps(b.den(), b.den().len() as int).len() == output_count_before(
            b,
            b.requests@.len() as int,
        ),
{
    b.lemma_batch();
    lemma_each_one(b, x);
    lemma_each_one(b, b.requests@.len() as int);
    lemma_batch_len(b.den(), b.den().len() as int);
    lemma_steps_all_give(b, x);
}

/// **The token index of an output of a batch record**: that of its step.
pub(super) proof fn lemma_token_row<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    f: OutputFact,
    i: int,
    s: StepId,
) -> (row: int)
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens,
        output_place(z.session.kinds[n], i, s),
        output_fact_ok(z.run.d, z.run.r.invocations[n].plan, z.session.links.output, f),
    ensures
        row_shown(z.run.d, z.run.r, n, f, i, s, row),
{
    let b = z.session.kinds[n]->Tokens_0;
    lemma_record_named(z, n);
    let (x, j) = choose|x: int, j: int| #[trigger]
        gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(b, x, j);
    lemma_output_runs(b, x, j);
    lemma_batch_token_names(b.den(), StepId(0), x, b.requests@[x].emit_first() + j);
    lemma_index_says(z, n, f, b, (x, j));
    let row = output_token(b, x, j);
    let key = ItemKey { group: -2, index: row };
    assert(batched_requests_of_kind(z.session.kinds[n]).names(StepId(0)) == frame_names(
        b.den(),
        StepId(0),
    ));
    lemma_kept_agree(
        z.run.r.invocations[n].names,
        z.session.kinds[n],
        frame_names(b.den(), StepId(0)),
        kept_for(z.session, n),
        key,
    );
    assert(z.run.r.invocations[n].names.contains_key(key) && z.run.r.invocations[n].names[key]
        == s);
    reveal(row_shown);
    row
}

/// Where every step of every batched request gives an output, as many outputs come before batched
/// request `x` as batch tokens.
pub(super) proof fn lemma_each_one(b: Batch, x: int)
    requires
        steps_all_give(b),
        0 <= x <= b.requests@.len(),
    ensures
        output_count_before(b, x) == first_token_index(b.den(), x),
    decreases x,
{
    if x > 0 {
        lemma_each_one(b, x - 1);
        b.lemma_batch();
        reveal(steps_all_give);
        assert(b.requests@[x - 1].emit_count() == b.requests@[x - 1].count && b.den()[x - 1].count
            == b.requests@[x - 1].count);
    }
}

/// The record's names and steps are those of its batched requests.
pub(super) proof fn lemma_record_named<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens || z.session.kinds[n] is OneRequest,
    ensures
        ({
            let (st, kind) = (z.run.r.invocations[n], z.session.kinds[n]);
            &&& names_over(
                st.names,
                kind,
                batched_requests_of_kind(kind).names(StepId(0)),
                kept_for(z.session, n),
            ) && st.steps == batched_requests_of_kind(kind).steps()
            &&& kind matches SubmittedAs::Tokens(b) ==> b.wf()
            &&& ends_staged(z.run.r.step_graph, z.session.links, kind)
        }),
{
    let (h, r) = (z.session, z.run.r);
    reveal(session_says);
    lemma_path(z.path, z.run.d, r);
    lemma_listed_as(z, n);
    coral_runtime_execution::session::session_run::lemma_records_are(z.path.lists.2, r);
    reveal(names_right);
    assert(names_recorded(h, r, z.last_collected));
    lemma_recorded_lines(h, r, z.last_collected);
    lemma_ends_lines(h, r, z.last_collected);
    assert(coral_runtime_execution::session::names::named_as(
        h.lists.2[n],
        n,
        h.kinds[n],
        kept_for(h, n),
    ));
    lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
}

/// **The token index of the output of a one-request record**: there is one output, its step's, and
/// no pick table.
pub(super) proof fn lemma_round_backed_lines<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    f: OutputFact,
    i: int,
    s: StepId,
) -> (row: int)
    requires
        session_says(z) && world_did(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is OneRequest,
        output_place(z.session.kinds[n], i, s),
        output_fact_ok(z.run.d, z.run.r.invocations[n].plan, z.session.links.output, f),
    ensures
        row_shown(z.run.d, z.run.r, n, f, i, s, row),
{
    let (d, r) = (z.run.d, z.run.r);
    let st = r.invocations[n];
    let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
    let rows = z.session.kinds[n]->OneRequest_last_step;
    let (m, block) = lemma_block_there(z, n);
    lemma_plan_says(z, n, f);
    lemma_record_named(z, n);
    let key = ItemKey { group: -2, index: 0 };
    assert(st.names.contains_key(key) && st.names[key] == s) by {
        lemma_last_step_names(rows, StepId(0));
    }
    assert(st.steps[0] == s);
    assert(at.picks is None) by {
        reveal(block_there);
        reveal(block_checked);
    }
    let t = target_of(d, r, n, f);
    assert(names_batch_token(t)) by {
        reveal(output_fact_ok);
    }
    assert forall|e: int|
        eval_affine(invocation_exit(st), st.args, #[trigger] row_pt(i, e), t.index) == Some(
            0int,
        ) by {
        lemma_index_at(invocation_exit(st), st.args, at.picks, row_pt(i, e));
    }
    reveal(row_shown);
    0
}

/// The step of an output is of a stage that gives the rule's output, and no other.
pub(super) proof fn lemma_output_stage<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    i: int,
    s: StepId,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        output_place(z.session.kinds[n], i, s),
    ensures
        s.0 < z.run.r.step_graph.steps.len(),
        optimized_graph(z.run.d).outputs.contains_key(z.run.r.step_graph.steps[s.0 as int].stage),
        optimized_graph(z.run.d).outputs[z.run.r.step_graph.steps[s.0 as int].stage] == seq![
            z.session.links.output,
        ],
{
    let (step_graph, l, g) = (z.run.r.step_graph, z.session.links, optimized_graph(z.run.d));
    lemma_record_named(z, n);
    assert(s.0 < step_graph.steps.len() && output_stage(l, step_graph.steps[s.0 as int].stage)) by {
        match z.session.kinds[n] {
            SubmittedAs::Tokens(b) => {
                let (x, j) = choose|x: int, j: int| #[trigger]
                    gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(
                        b,
                        x,
                        j,
                    );
                reveal(ends_staged);
                assert(gives(b, x, j));
            },
            SubmittedAs::OneRequest { last_step, .. } => {
                assert(last_step.last == Some(s));
                reveal(ends_staged);
            },
            _ => {},
        }
    }
    assert(links_ok(g, l)) by {
        reveal(session_says);
    }
    lemma_stage_gives(g, l, step_graph.steps[s.0 as int].stage);
}

/// A stage of the rule's output steps gives its output, and nothing else.
pub(super) proof fn lemma_stage_gives(g: OperatorGraph, l: LinksV, st: StageId)
    requires
        links_ok(g, l),
        output_stage(l, st),
    ensures
        g.outputs.contains_key(st),
        g.outputs[st] == seq![l.output],
{
    reveal(links_ok);
    reveal(stages_ok);
    assert(emits_output(g, l, st));
}

// ---------------------------------------------------------------- The bytes that came back
/// The record's home of buffer `b`, which has the byte `y` of it: made in the place of one of the
/// homes at open, with the buffer's first byte in it, and the buffer's bytes after that one.
pub(super) proof fn lemma_buffer_home<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    b: BufferId,
    y: Addr,
) -> (g: (int, AllocationRange))
    requires
        path_holds(p, d, r),
        0 <= k < r.invocations.len(),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            b,
        ).contains(y),
    ensures
        0 <= g.0 < p.homes.at_open().len(),
        range_from_open(
            p.opened.1.raw,
            p.homes.at_open(),
            p.homes.at_open()[g.0],
            g.1,
            p.placed.start,
        ),
        allocation_bytes(g.1).contains(y),
        g.1.first + g.1.size <= u64::MAX,
        r.invocations[k].args.base.contains_key(b),
        r.invocations[k].args.base[b].device == DeviceId(g.1.device as nat),
        g.1.first <= r.invocations[k].args.base[b].offset <= y.offset,
{
    let (st, made) = (r.invocations[k], p.homes.at_open());
    let q = st.plan as int;
    lemma_path(p, d, r);
    let (fd, hs, ats) = (
        p.placed.frames[q],
        (p.placed.invocation_homes)(k),
        (p.placed.allocation_homes)(q),
    );
    assert(fd.den() == d.plans[q].frame && placed(fd, hs, ats, st.args) && allocation_ranges_ok(
        fd,
        hs,
        ats,
    )) by {
        reveal(records_placed);
    }
    lemma_placed_named(fd, hs, ats, st.args, b);
    let c = b.0 as int;
    assert(BufferId(c as nat) == b);
    lemma_in_home(fd, hs, ats, st.args, c);
    assert(buffer_placed(fd, hs, ats, st.args, c)) by {
        reveal(placed);
    }
    reveal(buffer_placed);
    let a = fd.buffers@[c].alloc as int;
    assert(allocation_fits_range(fd, hs, ats, a)) by {
        reveal(allocation_ranges_ok);
        reveal(coral_plan_ir::place::buffer_wf);
    }
    let i = ats[a] as int;
    assert(hs.len() == made.len() && range_from_open(
        p.opened.1.raw,
        made,
        made[i],
        hs[i],
        p.placed.start,
    )) by {
        reveal(ranges_from_open);
    }
    (i, hs[i])
}

/// A record's home that shares a byte with a home made at open is that one: an inbox name lies
/// above them all.
pub(super) proof fn lemma_same_home(
    raw: DeploymentData,
    made: Seq<AllocationRange>,
    start: int,
    i: int,
    h: AllocationRange,
    l: int,
    y: Addr,
)
    requires
        one_memory_apart(made) && allocation_ranges_below(made, start),
        0 <= i < made.len() && 0 <= l < made.len(),
        range_from_open(raw, made, made[i], h, start),
        allocation_bytes(h).contains(y) && allocation_bytes(made[l]).contains(y),
    ensures
        h == made[l],
{
    assert(made[l].first + made[l].size <= start) by {
        reveal(allocation_ranges_below);
    }
    assert(exists|c: int| 0 <= c < made.len() && h == #[trigger] made[c]) by {
        reveal(range_from_open);
        assert(made[i] == made[i]);
    }
    let c = choose|c: int| 0 <= c < made.len() && h == #[trigger] made[c];
    assert(c == l) by {
        reveal(one_memory_apart);
        if c < l {
            assert(made[c].first + made[c].size <= made[l].first || made[l].first + made[l].size
                <= made[c].first);
        } else if l < c {
            assert(made[l].first + made[l].size <= made[c].first || made[c].first + made[c].size
                <= made[l].first);
        }
    }
}

/// A range that has the bytes of a home is the home's range.
pub(super) proof fn lemma_range_of_home(src: DevRange, h: AllocationRange)
    requires
        src.len() > 0,
        src.addrs() == allocation_bytes(h),
    ensures
        src.device() == DeviceId(h.device as nat) && src.base() == h.first && src.len() == h.size,
{
    let at = Addr { device: DeviceId(h.device as nat), offset: h.first as int };
    let first = src.addr();
    let last = addr_plus(first, src.len() - 1);
    assert(src.addrs().contains(first) && src.addrs().contains(last));
    assert(allocation_bytes(h).contains(first) && allocation_bytes(h).contains(last));
    let end = addr_plus(at, h.size - 1);
    assert(allocation_bytes(h).contains(at) && allocation_bytes(h).contains(end));
    assert(src.addrs().contains(at) && src.addrs().contains(end));
}

/// **An outbox stands for the plan's buffer from its first byte on**: it is a whole home made at
/// open, and the buffer's bytes lie in one home of the record, so in that one.
pub(super) proof fn lemma_outbox_at_base<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    q: int,
    b: BufferId,
)
    requires
        path_holds(p, d, r),
        0 <= k < r.invocations.len(),
        r.invocations[k].plan < p.opened.1.raw.plans@.len(),
        0 <= q < p.lists.1.len(),
        slot_inside(d, r, k, b, p.lists.1[q].src),
    ensures
        r.invocations[k].args.base.contains_key(b),
        r.invocations[k].args.base[b] == p.lists.1[q].src.addr(),
        p.lists.1[q].src.base() + p.lists.1[q].src.len() <= u64::MAX,
{
    reveal(slot_inside);
    let (src, made) = (p.lists.1[q].src, p.homes.at_open());
    assert(path_state(p, d)) by {
        lemma_path(p, d, r);
    }
    let l = lemma_read_home(p, d, q);
    assert(one_memory_apart(made) && allocation_ranges_below(made, p.placed.start)) by {
        lemma_state(p, d);
        p.homes.lemma_fits(p.opened.1.raw, r.invocations[k].plan as int);
    }
    lemma_range_of_home(src, made[l]);
    let y = src.addr();
    assert(src.addrs().contains(y));
    let (i, h) = lemma_buffer_home(p, d, r, k, b, y);
    lemma_same_home(p.opened.1.raw, made, p.placed.start, i, h, l, y);
}

/// The read unit of the exit fact reads a plain block of the fact's buffer that holds the fact's
/// view, and the block is itself a view that the unit reads.
pub(super) proof fn lemma_block_view(
    d: Deployment,
    q: nat,
    node: GraphNodeId,
    f: OutputFact,
    args: Args,
)
    requires
        output_fact_ok(d, q, node, f),
        args_ok(d, q, args),
    ensures
        ({
            let (v, h) = (
                d.plans[q as int].exit[f.exit as int]->Stores_view,
                DeviceId(f.host as nat),
            );
            let b = contract_of(d, q, f.unit as int).events[0].reads[0];
            &&& host_read_unit(d, q, f.unit as int, h, v) && view_word_free(v) && is_host(
                d.devices,
                h,
            )
            &&& host_read_unit(d, q, f.unit as int, h, b) && view_word_free(b) && b.cells[0].buffer
                == BufferId(f.buffer as nat)
            &&& forall|m: Mem|
                view_footprint(m, args, v).subset_of(#[trigger] view_footprint(m, args, b))
        }),
{
    let v = d.plans[q as int].exit[f.exit as int]->Stores_view;
    let b = contract_of(d, q, f.unit as int).events[0].reads[0];
    assert(dense_rows(v, BufferId(f.buffer as nat), f.at as nat, f.n as nat, f.width as nat)
        && view_word_free(v) && host_read_unit(d, q, f.unit as int, DeviceId(f.host as nat), v))
        by {
        reveal(output_fact_ok);
    }
    assert(v.cells.len() == 1 && v.cells[0].buffer == BufferId(f.buffer as nat)) by {
        reveal(dense_rows);
    }
    reveal(host_read_unit);
    assert(plain_block(b) && holds_view(d, q, b, v));
    assert(holds_view(d, q, b, b) && v.cells[0].buffer == b.cells[0].buffer && forall|m: Mem|
        view_footprint(m, args, v).subset_of(#[trigger] view_footprint(m, args, b))) by {
        reveal(holds_view);
        reveal(plain_block);
    }
    assert(view_word_free(b)) by {
        reveal(plain_block);
        reveal(view_word_free);
    }
}

/// `holds_at`, byte by byte.
pub(super) proof fn lemma_held_by_bytes(m: Mem, part: DevRange, bytes: Seq<u8>)
    requires
        bytes.len() == part.len(),
        forall|x: Addr| #[trigger]
            part.addrs().contains(x) ==> m.bytes.contains_key(x) && m.bytes[x] == bytes[x.offset
                - part.base()],
    ensures
        holds_at(m, part@, bytes),
{
    reveal(holds_at);
    assert(part.device() == part@.device() && part.base() == part@.base());
    assert forall|i: int| 0 <= i < bytes.len() implies #[trigger] m.bytes.contains_key(
        Addr { device: part.device(), offset: part.base() + i },
    ) by {
        assert(part.addrs().contains(Addr { device: part.device(), offset: part.base() + i }));
    }
    assert forall|i: int| 0 <= i < bytes.len() implies m.bytes[Addr {
        device: part.device(),
        offset: part.base() + i,
    }] == #[trigger] bytes[i] by {
        assert(part.addrs().contains(Addr { device: part.device(), offset: part.base() + i }));
    }
}

/// `holds_at` of one byte.
pub(super) proof fn lemma_held_byte(m: Mem, src: DevRange, all: Seq<u8>, x: Addr)
    requires
        holds_at(m, src@, all),
        src.addrs().contains(x),
    ensures
        all.len() == src.len(),
        m.bytes.contains_key(x) && m.bytes[x] == all[x.offset - src.base()],
{
    reveal(holds_at);
    assert(src.device() == src@.device() && src.base() == src@.base());
    let i = x.offset - src.base();
    assert(x == Addr { device: src.device(), offset: src.base() + i });
    assert(m.bytes[Addr { device: src.device(), offset: src.base() + i }] == all[i]);
}

/// Bytes cut out at `at` of what a slot held are held in the buffer that begins at the slot's first
/// byte, in a memory that agrees with the first one on the slot.
pub(super) proof fn lemma_cut_held(
    m: (Mem, Mem),
    args: Args,
    b: BufferId,
    held: (DevRange, Seq<u8>),
    at: int,
    bytes: Seq<u8>,
    dev: u64,
)
    requires
        holds_at(m.0, held.0@, held.1),
        agree_on(m.0, m.1, held.0.addrs()),
        args.base.contains_key(b) && args.base[b] == held.0.addr(),
        held.0.device() == DeviceId(dev as nat),
        held.0.base() + held.0.len() <= u64::MAX,
        0 <= at && at + bytes.len() <= held.1.len(),
        bytes == held.1.subrange(at, at + bytes.len()),
    ensures
        holds_bytes(m.1, args, b, at as nat, bytes),
{
    let ((m0, m1), (src, all)) = (m, held);
    assert(all.len() == src.len()) by {
        reveal(holds_at);
    }
    let part = DevRange::lemma_dev_range(dev, (src.base() + at) as u64, bytes.len() as u64);
    assert forall|x: Addr| #[trigger] part.addrs().contains(x) implies src.addrs().contains(x)
        && m0.bytes.contains_key(x) && m0.bytes[x] == bytes[x.offset - part.base()] by {
        assert(src.addrs().contains(x));
        lemma_held_byte(m0, src, all, x);
    }
    lemma_held_by_bytes(m0, part, bytes);
    lemma_holds_from_slot(m0, m1, args, b, at as nat, part, bytes);
}

} // verus!
