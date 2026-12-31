//! **Each output written down is its step's value at its record's exit** (`lemma_backed_lines`; the
//! statement is in `steps`).
//!
//! The readouts say which host read brought an output, and at which exit fact (`emitted_from`). The
//! rest is put together here:
//!
//! - the index word of the output, read at the record's end, names the output's step: the record's
//!   block is still in its inbox there (`block_stays`), and it passed the record check for the
//!   batched requests that the record is noted with (`lemma_token_row`,
//!   `lemma_round_backed_lines`);
//! - the bytes that the read returned are those of the plan's buffer at the record's end
//!   (`lemma_read_there`): its outbox is that buffer from its first byte on
//!   (`lemma_outbox_at_base`), and no unit after the read stores there (`lemma_emission_read`);
//! - an exit fact whose index names a key of the record states the value of that key's step
//!   (`lemma_backed_by_key`), in a batch record and in a record of one request alike.
//!
//! Only the rows of the output tensor up to the output's own are known to lie in the exit fact's
//! box, so the proof reads the bytes up to there (`rows_through`).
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
use coral_runtime_execution::session::backed::Returned;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::backed::{fact_of_plan, target_of, view_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::runs_subs;
#[cfg(verus_keep_ghost)]
use super::{lines::lemma_session_lines, ops_met::lemma_ops_met};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::{
    lemma_emission_read, lemma_read_listed, listed_read, read_ran, reads_ran,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_outputs_run::index_says;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::names_recorded;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::params_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{
    emissions_backed, lemma_emissions_backed_intro, ran_physical,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::{
    emitted_from, emitted_right, output_place, read_bytes,
};
use coral_runtime_execution::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::session_runs;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_runtime_table_checks::batch::{Batch, BatchEntry};
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::lemma_batch_len;
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_checked, block_in, steps_all_give, tokens_are_outputs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_exits::{
    batch_token_group, exit_picked, exits_picked, index_for, picked_index, placed_plain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::places_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::{param_is, rows_counted};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{
    gives, lemma_emitting, output_count_before, output_step, output_token,
};
use coral_runtime_runner::runner::record::kept::LoggedHostRead;
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{is_const, is_var};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::{host_read_unit, view_word_free};
use coral_plan_verifier::output_fact::OutputFact;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::{lemma_offset_value, output_fact_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    holds_at, host_entries_own, host_work_did, names_honest, sources_apart,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::dense_rows::{holds_bytes, row_pt};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_bytes, contract_of, optimized_graph, is_host, events_touch_own_devices,
    invocation_exit,
};
use coral_spec::model::eval::CodecEnv;
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::execution::memory::{
    Addr, Args, BufferId, DeviceId, DimId, ItemKey, Mem, MemAssert, Point, Var, View,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, agree_on, eval_affine, eval_linear, in_box, sum_words, view_footprint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
use coral_spec::execution::run::{Emission, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    device_ok, emission_backed, emission_read, exit_of, finished, logged, op_ref,
    entry_facts_hold_below,
};
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

mod came_back;
mod count_read;
pub(crate) mod boxed;
mod plan;
mod own_rows;
#[cfg(verus_keep_ghost)]
pub(in crate::execution_state) use came_back::lemma_records_sent_and_emissions_read_back;
#[cfg(verus_keep_ghost)]
pub(in crate::execution_state) use count_read::{all_alike, found_alike, lemma_alike_lines, made_zero};
#[cfg(verus_keep_ghost)]
pub(super) use own_rows::lemma_own_rows;

#[cfg(verus_keep_ghost)]
use boxed::{
    lemma_backed_by_key, lemma_read_source, lemma_rows_boxed, lemma_rows_through,
    lemma_session_says, lemma_tensor_cut,
};

#[cfg(verus_keep_ghost)]
use plan::{
    lemma_block_made, lemma_block_there, lemma_block_view, lemma_counts_past, lemma_cut_held,
    lemma_each_one, lemma_form_says, lemma_held_by_bytes, lemma_held_byte, lemma_listed_as,
    lemma_outbox_at_base, lemma_output_stage, lemma_plan_known, lemma_plan_says,
    lemma_record_named, lemma_round_backed_lines, lemma_token_row,
};

verus! {

// ---------------------------------------------------------------- What the proof reads
/// The session, as the lemmas here read it: its path, its parts, what each record was given, the
/// run, and the last collected record.
ghost struct OutputProofInputs<B: Backend, K: HostKernel<B>> {
    path: PathView<B, K>,
    session: SessionParts<'static, B, K>,
    written: Written<K::Unit>,
    run: Served,
    last_collected: nat,
}

/// What the invariant and verified startup say of it.
#[verifier::opaque]
spec fn session_says<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>) -> bool {
    let (p, h, x, w, raw) = (z.path, z.session, z.written, z.run, z.path.opened.1.raw);
    &&& h.lists == p.lists && h.opened == p.opened && x.lists == p.lists && x.kinds == h.kinds
        && x.opened == p.opened.0.spec_plans()
    &&& path_holds(p, w.d, w.r) && runs_subs(w.r, p.lists.2) && w.r.emitted == h.emitted && h.sides
        == p.sides
    &&& emitted_right(h, w, (z.last_collected + 1) as nat) && written_right(x) && names_right(
        h,
        w,
        p.lists.2.len(),
    )
    &&& z.last_collected < p.next && z.last_collected < w.r.invocations.len()
    &&& raw.den() == w.d && readout_facts(raw) && copies_ok(raw) && events_touch_own_devices(w.d)
    &&& names_honest(p.sides.ran()) && sources_apart(p.sides.ran()) && sources_unwritten(
        w.d,
        w.r,
        p.sides.ran(),
    ) && works_fit(w.d, w.r, p.sides.ran())
    &&& links_ok(optimized_graph(w.d), h.links) && p.opened.1.leaves.0 == h.links
}

/// What the world did, as physical safety and the trust assumptions state it.
#[verifier::opaque]
spec fn world_did<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>) -> bool {
    let (d, r) = (z.run.d, z.run.r);
    &&& unfinished_physical(d, r, z.last_collected) && entry_facts_hold_below(
        d,
        r,
        r.trace.ops.len() as int,
    )
    &&& host_entries_own(d, r) && host_works_did(d, r, z.path.sides.ran())
}

// ---------------------------------------------------------------- The rows up to one
/// The first `i + 1` rows of `t`.
#[verifier::opaque]
spec fn rows_through(t: TensorDataV, i: int) -> TensorDataV {
    TensorDataV {
        codec: t.codec,
        shape: seq![(i + 1) as nat, t.shape[1]],
        bytes: t.bytes.subrange(0, (i + 1) * (t.shape[1] * t.cell_width())),
    }
}

// ---------------------------------------------------------------- An exit fact whose index names a
// key
/// Token index `row` is a name of the record, for step `s`, which the record runs. At the record's
/// end the exit fact `f` names that token at output `i`, and output `i` is below the bound of the
/// fact's rows.
#[verifier::opaque]
spec fn row_shown(
    d: Deployment,
    r: Run,
    k: int,
    f: OutputFact,
    i: int,
    s: StepId,
    row: int,
) -> bool {
    let st = r.invocations[k];
    let key = ItemKey { group: -2, index: row };
    &&& st.names.contains_key(key) && st.names[key] == s && st.steps.contains(s)
    &&& forall|e: int|
        eval_affine(
            invocation_exit(st),
            st.args,
            #[trigger] row_pt(i, e),
            target_of(d, r, k, f).index,
        ) == Some(row)
    &&& row_below(d, r, k, f, i)
}

/// Output `i` is one of those that the exit fact `f` counts at the record's arguments.
spec fn row_below(d: Deployment, r: Run, k: int, f: OutputFact, i: int) -> bool {
    forall|pt: Point|
        (#[trigger] eval_linear(
            r.invocations[k].args,
            pt,
            view_of(d, r, k, f).bounds[0],
        )) matches Some(c) && i < c
}

/// **What came back of an output as a tensor**: `o.t` has the rows up to the output's own, in the
/// format and at the place that the plan's exit fact has, and its last row decodes to what was
/// written down.
#[verifier::opaque]
spec fn tensor_read(cx: CodecEnv, d: Deployment, r: Run, e: Emission, o: Returned) -> bool {
    &&& fact_of_plan(cx, d, r, e.invocation as int, e.value.node, o) && e.via == o.output_fact.exit
    &&& 0 <= o.output_index && o.tensor.shape[0] == o.output_index + 1 && o.tensor.row(
        o.output_index,
    ).meaning(cx) == Some(e.out)
}

// ---------------------------------------------------------------- What the record was given
/// Block `m` of record `n` has its plan's places, its arguments and its batch.
spec fn block_made<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    m: InvocationCheckInputs,
) -> bool {
    let (st, kind) = (z.run.r.invocations[n], z.session.kinds[n]);
    let at = z.path.opened.0.spec_plans()[st.plan as int].spec_table_places();
    &&& m.parts == at.parts@ && m.picks == at.picks && m.every_step == at.every_step
        && m.picks_param == at.picks_param
    &&& ints_den(m.params) == st.args.ints
    &&& m.batch == match kind {
        SubmittedAs::Tokens(b) | SubmittedAs::Values(b) => Some(b),
        _ => None,
    }
}

/// Record `n` was given `block`, checked for `m` at its plan's places, and the block is in its
/// inbox when the record ends.
// verus-lint: allow(bytes): the block that the record was given, compared whole
#[verifier::opaque]
spec fn block_there<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
) -> bool {
    let st = z.run.r.invocations[n];
    block_checked(block, m) && block_in(invocation_exit(st), st.args, m.parts, block) && block_made(
        z,
        n,
        m,
    )
}

/// What the lemmas below assume of a host read of an output: which read it is, and where it ran.
#[verifier::opaque]
spec fn read_for<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
) -> bool {
    let x = z.path.lists.1[q];
    &&& 0 <= q < z.path.lists.1.len() && e.invocation <= z.last_collected && output_fact_ok(
        z.run.d,
        z.run.r.invocations[e.invocation as int].plan,
        z.session.links.output,
        f,
    )
    &&& listed_read(z.path.sides, x) && x.at == e.read && e.read.step == e.invocation
        && e.read.local == 0 && e.read.unit == f.unit
    &&& z.path.sides.hosts()[x.j as int].host() == DeviceId(f.host as nat)
}

/// The read's slot, as the plan has it: the block that the unit reads, inside the fact's buffer.
proof fn lemma_slot_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
    ensures
        ({
            let (d, st, src) = (
                z.run.d,
                z.run.r.invocations[e.invocation as int],
                z.path.lists.1[q].src,
            );
            let b = contract_of(d, st.plan, f.unit as int).events[0].reads[0];
            &&& src.len() > 0 && forall|m: Mem|
                src.addrs() == #[trigger] view_footprint(m, st.args, b)
            &&& src.addrs().subset_of(
                buffer_bytes(st.args, d.plans[st.plan as int].frame, b.cells[0].buffer),
            )
        }),
{
    reveal(read_for);
    reveal(session_says);
    lemma_read_source(z.path, z.run.d, z.run.r, q);
}

/// **The host read the block after it was stored, and the block stays until the record ends**: for
/// the fact's view, and for the whole slot.
proof fn lemma_read_seen<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
) -> (i: int)
    requires
        session_says(z) && world_did(z),
        read_for(z, q, e, f),
    ensures
        emission_read_opaque(
            z.run.d,
            z.run.r,
            e,
            view_of(z.run.d, z.run.r, e.invocation as int, f),
        ),
        0 <= i < z.run.r.trace.ops.len(),
        op_ref(z.run.r.trace.ops[i]) == e.read && finished(z.run.r.trace.ops[i]),
        agree_on(
            z.run.r.trace.ops[i].event.m0,
            invocation_exit(z.run.r.invocations[e.invocation as int]),
            z.path.lists.1[q].src.addrs(),
        ),
{
    let (d, r, k) = (z.run.d, z.run.r, e.invocation as int);
    let (st, src, host) = (r.invocations[k], z.path.lists.1[q].src, DeviceId(f.host as nat));
    let b = contract_of(d, st.plan, f.unit as int).events[0].reads[0];
    lemma_two_views(z, q, e, f);
    lemma_read_did(z, q, e, f);
    lemma_read_view(z, e, (host, view_of(d, r, k, f)), src);
    lemma_read_view(z, e, (host, b), src);
    lemma_seen_op(d, r, e, b, src.addrs())
}

/// The read's unit reads view `read.1` on host `read.0`, and at the record's end the view lies in
/// the slot `src`.
#[verifier::opaque]
spec fn view_ready<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    read: (DeviceId, View),
    src: DevRange,
) -> bool {
    let st = z.run.r.invocations[e.invocation as int];
    &&& e.invocation <= z.last_collected && e.read.step == e.invocation && e.read.local == 0
    &&& host_read_unit(z.run.d, st.plan, e.read.unit as int, read.0, read.1) && view_word_free(
        read.1,
    )
    &&& view_footprint(invocation_exit(st), st.args, read.1).subset_of(src.addrs())
}

/// The exit fact's view is ready in this sense, and so is the whole block, whose bytes are the
/// slot's.
proof fn lemma_two_views<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
    ensures
        ({
            let (d, st, src, host) = (
                z.run.d,
                z.run.r.invocations[e.invocation as int],
                z.path.lists.1[q].src,
                DeviceId(f.host as nat),
            );
            let b = contract_of(d, st.plan, f.unit as int).events[0].reads[0];
            &&& is_host(d.devices, host) && view_ready(
                z,
                e,
                (host, view_of(d, z.run.r, e.invocation as int, f)),
                src,
            )
            &&& view_ready(z, e, (host, b), src) && view_footprint(invocation_exit(st), st.args, b)
                == src.addrs()
        }),
{
    reveal(read_for);
    let (d, st) = (z.run.d, z.run.r.invocations[e.invocation as int]);
    let b = contract_of(d, st.plan, f.unit as int).events[0].reads[0];
    let m = invocation_exit(st);
    lemma_listed_as(z, e.invocation as int);
    lemma_block_view(d, st.plan, z.session.links.output, f, st.args);
    lemma_slot_of(z, q, e, f);
    assert(z.path.lists.1[q].src.addrs() == view_footprint(m, st.args, b));
    assert(view_footprint(m, st.args, view_of(d, z.run.r, e.invocation as int, f)).subset_of(
        view_footprint(m, st.args, b),
    ));
    reveal(view_ready);
}

/// `emission_read`, for the lemmas that only pass it on.
#[verifier::opaque]
spec fn emission_read_opaque(d: Deployment, r: Run, e: Emission, v: View) -> bool {
    emission_read(d, r, e, v)
}

/// `lemma_emission_read`, for this session's run.
proof fn lemma_read_view<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    read: (DeviceId, View),
    src: DevRange,
)
    requires
        world_did(z),
        contracts_safe(z.run.d),
        view_ready(z, e, read, src),
        read_ran(z.run.d, z.run.r, z.path.sides.ran(), e.read, src),
    ensures
        emission_read_opaque(z.run.d, z.run.r, e, read.1),
{
    reveal(emission_read_opaque);
    reveal(world_did);
    reveal(view_ready);
    lemma_emission_read(z.run.d, z.run.r, z.last_collected, z.path.sides.ran(), e, read, src);
}

/// The read is on its host's log, and what ran there read its slot.
proof fn lemma_read_did<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
        is_host(z.run.d.devices, DeviceId(f.host as nat)),
    ensures
        read_ran(z.run.d, z.run.r, z.path.sides.ran(), e.read, z.path.lists.1[q].src),
        contracts_safe(z.run.d),
{
    reveal(read_for);
    let (p, d, r, x, s) = (z.path, z.run.d, z.run.r, z.path.lists.1[q], z.path.sides);
    assert(contracts_safe(d)) by {
        reveal(session_says);
    }
    assert(s.inv() && s.logs_are(r.logs)) by {
        reveal(session_says);
        lemma_path(p, d, r);
        lemma_state(p, d);
    }
    assert(x.src.device() == DeviceId(f.host as nat)) by {
        reveal(listed_read);
    }
    let one = seq![x];
    assert(one[0] == x);
    assert(reads_ran(s, one)) by {
        reveal(reads_ran);
    }
    lemma_read_listed(d, r, s, one, 0);
}

/// The op by which the host read the view's bytes `bytes`: it finished, and the bytes stay from its
/// start to the record's end.
proof fn lemma_seen_op(d: Deployment, r: Run, e: Emission, v: View, bytes: ISet<Addr>) -> (i: int)
    requires
        emission_read_opaque(d, r, e, v),
        view_footprint(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            v,
        ) == bytes,
    ensures
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == e.read && finished(r.trace.ops[i]),
        agree_on(
            r.trace.ops[i].event.m0,
            invocation_exit(r.invocations[e.invocation as int]),
            bytes,
        ),
{
    reveal(emission_read_opaque);
    choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i]) == e.read && finished(
            r.trace.ops[i],
        ) && agree_on(
            r.trace.ops[i].event.m0,
            invocation_exit(r.invocations[e.invocation as int]),
            bytes,
        )
}

/// **What the host read of an output returned is in the plan's buffer at the record's end**, and
/// the read came after it was stored.
proof fn lemma_read_there<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
    bytes: Seq<u8>,
)
    requires
        session_says(z) && world_did(z),
        read_for(z, q, e, f),
        f.at + bytes.len() <= read_bytes(z.path.sides, z.path.lists.1[q]).len(),
        bytes == read_bytes(z.path.sides, z.path.lists.1[q]).subrange(
            f.at as int,
            f.at + bytes.len(),
        ),
    ensures
        holds_bytes(
            invocation_exit(z.run.r.invocations[e.invocation as int]),
            z.run.r.invocations[e.invocation as int].args,
            BufferId(f.buffer as nat),
            f.at as nat,
            bytes,
        ),
        emission_read_opaque(
            z.run.d,
            z.run.r,
            e,
            view_of(z.run.d, z.run.r, e.invocation as int, f),
        ),
{
    reveal(read_for);
    let (st, x) = (z.run.r.invocations[e.invocation as int], z.path.lists.1[q]);
    let i = lemma_read_seen(z, q, e, f);
    lemma_held_at_start(z, q, e, f, i);
    lemma_slot_placed(z, q, e, f);
    lemma_cut_held(
        (z.run.r.trace.ops[i].event.m0, invocation_exit(st)),
        st.args,
        BufferId(f.buffer as nat),
        (x.src, read_bytes(z.path.sides, x)),
        f.at as int,
        bytes,
        f.host,
    );
}

/// The read's op started from the bytes that it returned.
proof fn lemma_held_at_start<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
    i: int,
)
    requires
        session_says(z) && world_did(z),
        read_for(z, q, e, f),
        0 <= i < z.run.r.trace.ops.len(),
        op_ref(z.run.r.trace.ops[i]) == e.read && finished(z.run.r.trace.ops[i]),
    ensures
        holds_at(
            z.run.r.trace.ops[i].event.m0,
            z.path.lists.1[q].src@,
            read_bytes(z.path.sides, z.path.lists.1[q]),
        ),
{
    reveal(read_for);
    let (p, d, r, x) = (z.path, z.run.d, z.run.r, z.path.lists.1[q]);
    assert(is_host(d.devices, DeviceId(f.host as nat))) by {
        reveal(output_fact_ok);
        reveal(host_read_unit);
    }
    assert(x.src.device() == DeviceId(f.host as nat)) by {
        reveal(listed_read);
    }
    assert(p.sides.inv() && p.sides.logs_are(r.logs)) by {
        reveal(session_says);
        lemma_path(p, d, r);
        lemma_state(p, d);
    }
    reveal(world_did);
    lemma_read_held(d, r, z.last_collected, p.sides, x, i);
}

/// Range `src` is not empty and lies in buffer `b` of the record.
#[verifier::opaque]
spec fn slot_inside(d: Deployment, r: Run, k: int, b: BufferId, src: DevRange) -> bool {
    src.len() > 0 && src.addrs().subset_of(
        buffer_bytes(r.invocations[k].args, d.plans[r.invocations[k].plan as int].frame, b),
    )
}

/// The read's slot is not empty and lies in the plan's buffer.
proof fn lemma_slot_in_buffer<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
    ensures
        slot_inside(
            z.run.d,
            z.run.r,
            e.invocation as int,
            BufferId(f.buffer as nat),
            z.path.lists.1[q].src,
        ),
{
    reveal(read_for);
    let st = z.run.r.invocations[e.invocation as int];
    lemma_listed_as(z, e.invocation as int);
    lemma_block_view(z.run.d, st.plan, z.session.links.output, f, st.args);
    lemma_slot_of(z, q, e, f);
    reveal(slot_inside);
}

/// The read's slot is the plan's buffer from its first byte on.
proof fn lemma_slot_placed<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    q: int,
    e: Emission,
    f: OutputFact,
)
    requires
        session_says(z),
        read_for(z, q, e, f),
    ensures
        ({
            let (args, src, b) = (
                z.run.r.invocations[e.invocation as int].args,
                z.path.lists.1[q].src,
                BufferId(f.buffer as nat),
            );
            &&& args.base.contains_key(b) && args.base[b] == src.addr() && src.base() + src.len()
                <= u64::MAX
            &&& src.device() == DeviceId(f.host as nat)
        }),
{
    reveal(read_for);
    let (p, d, r, k) = (z.path, z.run.d, z.run.r, e.invocation as int);
    lemma_slot_in_buffer(z, q, e, f);
    assert(p.lists.1[q].src.device() == DeviceId(f.host as nat)) by {
        reveal(listed_read);
    }
    assert(path_holds(p, d, r) && k < r.invocations.len() && r.invocations[k].plan
        < p.opened.1.raw.plans@.len()) by {
        lemma_listed_as(z, k);
        reveal(session_says);
        reveal(DeploymentData::den);
    }
    lemma_outbox_at_base(p, d, r, k, q, BufferId(f.buffer as nat));
}

/// The op of a listed read that finished started from the bytes that the read returned, at its
/// slot.
proof fn lemma_read_held<B: Backend>(
    d: Deployment,
    r: Run,
    k: nat,
    s: Sides<B>,
    x: LoggedHostRead,
    i: int,
)
    requires
        unfinished_physical(d, r, k),
        host_entries_own(d, r),
        host_works_did(d, r, s.ran()),
        s.inv() && s.logs_are(r.logs),
        listed_read(s, x),
        is_host(d.devices, x.src.device()),
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == x.at,
        finished(r.trace.ops[i]),
    ensures
        holds_at(r.trace.ops[i].event.m0, x.src@, read_bytes(s, x)),
{
    reveal(listed_read);
    let (h, n) = (x.src.device(), x.n as int);
    s.lemma_ran_at(x.j as int, n);
    assert(logged(r.logs, h, n, op_ref(r.trace.ops[i]))) by {
        reveal(Sides::logs_are);
        reveal(coral_spec::execution::run::entry_has);
    }
    assert(host_work_did(s.ran()[(h, n)], r.trace.ops[i], true)) by {
        reveal(host_works_did);
    }
    reveal(host_work_did);
}

// ---------------------------------------------------------------- One output, and all
/// Output `i` of those written down came out of host read `q.0`, as `q.1` says.
proof fn lemma_found<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, i: int) -> (q: (
    int,
    Returned,
))
    requires
        session_says(z),
        0 <= i < z.run.r.emitted.len(),
    ensures
        emitted_from(z.session, z.run, z.run.r.emitted[i], q.0, q.1),
{
    lemma_says_emitted(z);
    let e = z.session.emitted[i];
    assert(e.invocation < z.last_collected + 1 && exists|q: int, o: Returned|
        emitted_from(z.session, z.run, z.session.emitted[i], q, o)) by {
        reveal(emitted_right);
        assert(z.session.emitted[i].invocation < z.last_collected + 1);
    }
    let (q, o) = choose|q: int, o: Returned|
        emitted_from(z.session, z.run, z.session.emitted[i], q, o);
    (q, o)
}

/// The run's outputs are the session's.
proof fn lemma_says_emitted<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>)
    requires
        session_says(z),
    ensures
        z.run.r.emitted == z.session.emitted && emitted_right(
            z.session,
            z.run,
            (z.last_collected + 1) as nat,
        ),
{
    reveal(session_says);
}

/// Which output of its record an output is, and of which exit fact.
proof fn lemma_placed_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        emitted_from(z.session, z.run, e, q, o),
    ensures
        output_place(z.session.kinds[e.invocation as int], o.output_index, e.value.step),
        output_fact_ok(
            z.run.d,
            z.run.r.invocations[e.invocation as int].plan,
            z.session.links.output,
            o.output_fact,
        ),
        e.value.node == z.session.links.output,
{
    reveal(emitted_from);
}

/// The token index in its record that the output's index word names.
proof fn lemma_row_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
) -> (row: int)
    requires
        session_says(z) && world_did(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        row_shown(
            z.run.d,
            z.run.r,
            e.invocation as int,
            o.output_fact,
            o.output_index,
            e.value.step,
            row,
        ),
{
    lemma_placed_of(z, e, q, o);
    let n = e.invocation as int;
    if z.session.kinds[n] is Tokens {
        lemma_token_row(z, n, o.output_fact, o.output_index, e.value.step)
    } else {
        lemma_round_backed_lines(z, n, o.output_fact, o.output_index, e.value.step)
    }
}

/// The value is the rule's output at a step that gives it, and the output has all its elements.
proof fn lemma_value_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        session_says(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        o.output_fact.n == (optimized_graph(z.run.d).lens)(e.value),
        e.value.step.0 < z.run.r.step_graph.steps.len(),
        optimized_graph(z.run.d).outputs.contains_key(
            z.run.r.step_graph.steps[e.value.step.0 as int].stage,
        ),
        optimized_graph(z.run.d).outputs[z.run.r.step_graph.steps[e.value.step.0 as int].stage]
            == seq![e.value.node],
{
    lemma_placed_of(z, e, q, o);
    lemma_length_of(z, e.invocation as int, o.output_fact, e.value);
    lemma_output_stage(z, e.invocation as int, o.output_index, e.value.step);
}

/// The exit fact's rows are as long as the output.
proof fn lemma_length_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    n: int,
    f: OutputFact,
    v: ValueId,
)
    requires
        session_says(z),
        0 <= n <= z.last_collected,
        z.session.kinds[n] is Tokens || (z.session.kinds[n] matches SubmittedAs::OneRequest {
            last_step,
            ..
        } && last_step.last is Some),
        output_fact_ok(z.run.d, z.run.r.invocations[n].plan, z.session.links.output, f),
        v.node == z.session.links.output,
    ensures
        f.n == (optimized_graph(z.run.d).lens)(v),
{
    lemma_plan_says(z, n, f);
}

/// The read that brought the output, and where the output tensor lies in the bytes that came back.
proof fn lemma_read_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        session_says(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        read_for(z, q, e, o.output_fact),
        o.output_fact.at + o.tensor.bytes.len() <= read_bytes(
            z.path.sides,
            z.path.lists.1[q],
        ).len(),
        o.tensor.bytes == read_bytes(z.path.sides, z.path.lists.1[q]).subrange(
            o.output_fact.at as int,
            o.output_fact.at + o.tensor.bytes.len(),
        ),
{
    reveal(read_for);
    assert(z.session.lists == z.path.lists && z.session.sides == z.path.sides) by {
        reveal(session_says);
    }
    reveal(emitted_from);
    assert(output_fact_ok(
        z.run.d,
        z.run.r.invocations[e.invocation as int].plan,
        z.session.links.output,
        o.output_fact,
    )) by {
        reveal(fact_of_plan);
    }
}

/// The front of a part, as a part of the whole.
proof fn lemma_front_of_part(all: Seq<u8>, a: int, t: Seq<u8>, b: Seq<u8>)
    requires
        0 <= a && a + t.len() <= all.len() && b.len() <= t.len(),
        t == all.subrange(a, a + t.len()),
        b == t.subrange(0, b.len() as int),
    ensures
        a + b.len() <= all.len(),
        b == all.subrange(a, a + b.len()),
{
    assert(b =~= all.subrange(a, a + b.len()));
}

/// Where the rows up to the output's own lie in the bytes that came back.
proof fn lemma_front_read<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        session_says(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        read_for(z, q, e, o.output_fact),
        ({
            let (bytes, all) = (
                rows_through(o.tensor, o.output_index).bytes,
                read_bytes(z.path.sides, z.path.lists.1[q]),
            );
            o.output_fact.at + bytes.len() <= all.len() && bytes == all.subrange(
                o.output_fact.at as int,
                o.output_fact.at + bytes.len(),
            )
        }),
{
    lemma_read_of(z, e, q, o);
    assert(o.tensor.codec is Int && o.tensor.shape.len() == 2 && o.tensor.wf() && 0
        <= o.output_index < o.tensor.shape[0]) by {
        reveal(emitted_from);
    }
    let bytes = rows_through(o.tensor, o.output_index).bytes;
    assert(bytes.len() <= o.tensor.bytes.len() && bytes == o.tensor.bytes.subrange(
        0,
        bytes.len() as int,
    )) by {
        lemma_rows_through(o.tensor, o.output_index);
    }
    lemma_front_of_part(
        read_bytes(z.path.sides, z.path.lists.1[q]),
        o.output_fact.at as int,
        o.tensor.bytes,
        bytes,
    );
}

/// The bytes up to the output's row are in the plan's buffer at the record's end, and the host read
/// them after they were stored.
proof fn lemma_bytes_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        session_says(z) && world_did(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        ({
            let st = z.run.r.invocations[e.invocation as int];
            holds_bytes(
                invocation_exit(st),
                st.args,
                BufferId(o.output_fact.buffer as nat),
                o.output_fact.at as nat,
                rows_through(o.tensor, o.output_index).bytes,
            )
        }),
        emission_read_opaque(
            z.run.d,
            z.run.r,
            e,
            view_of(z.run.d, z.run.r, e.invocation as int, o.output_fact),
        ),
{
    lemma_front_read(z, e, q, o);
    lemma_read_there(z, q, e, o.output_fact, rows_through(o.tensor, o.output_index).bytes);
}

/// `tensor_read` holds of what came back, cut after the output's own row.
proof fn lemma_tensor_of<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        session_says(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        e.invocation < z.run.r.invocations.len(),
        args_ok(
            z.run.d,
            z.run.r.invocations[e.invocation as int].plan,
            z.run.r.invocations[e.invocation as int].args,
        ),
        tensor_read(
            z.run.sem.codecs,
            z.run.d,
            z.run.r,
            e,
            Returned { tensor: rows_through(o.tensor, o.output_index), ..o },
        ),
{
    lemma_listed_as(z, e.invocation as int);
    reveal(emitted_from);
    lemma_tensor_cut(z.run.sem.codecs, z.run.d, z.run.r, e, o);
}

/// An output that came out of a host read is backed.
proof fn lemma_read_backed<B: Backend, K: HostKernel<B>>(
    z: OutputProofInputs<B, K>,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        session_says(z) && world_did(z),
        e.invocation <= z.last_collected,
        emitted_from(z.session, z.run, e, q, o),
    ensures
        emission_backed(z.run.sem.codecs, z.run.d, z.run.r, e),
{
    lemma_tensor_of(z, e, q, o);
    let row = lemma_row_of(z, e, q, o);
    lemma_value_of(z, e, q, o);
    lemma_bytes_of(z, e, q, o);
    lemma_backed_by_key(
        z.run.sem.codecs,
        z.run.d,
        z.run.r,
        e,
        Returned { tensor: rows_through(o.tensor, o.output_index), ..o },
        row,
    );
}

/// Output `i` of those written down is backed.
proof fn lemma_one_backed<B: Backend, K: HostKernel<B>>(z: OutputProofInputs<B, K>, i: int)
    requires
        session_says(z) && world_did(z),
        0 <= i < z.run.r.emitted.len(),
        z.run.r.emitted[i].invocation <= z.last_collected,
    ensures
        emission_backed(z.run.sem.codecs, z.run.d, z.run.r, z.run.r.emitted[i]),
{
    let (q, o) = lemma_found(z, i);
    lemma_read_backed(z, z.run.r.emitted[i], q, o);
}

/// **Each output written down is its step's value at its record's exit** (`lemma_backed_by_key`,
/// from `emitted_right`). It is read at the record that ran its step, and no step has two outputs
/// (`notes_right`).
pub(in crate::execution_state) proof fn lemma_backed_lines<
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
        read_at(s, w, k),
        startup_facts(s, ck),
        session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        device_ok(w.sem, w.d, w.r),
    ensures
        emissions_backed(w.sem.codecs, w.d, w.r, k),
{
    let z = OutputProofInputs {
        path: s.path.view(),
        session: s.session(),
        written: s.written(),
        run: w,
        last_collected: k,
    };
    lemma_session_says(s, w, k, ck);
    lemma_ops_met(s, w, k, ck);
    assert(world_did(z)) by {
        reveal(world_did);
    }
    assert forall|i: int|
        0 <= i < w.r.emitted.len() && w.r.emitted[i].invocation <= k implies emission_backed(
        w.sem.codecs,
        w.d,
        w.r,
        #[trigger] w.r.emitted[i],
    ) by {
        lemma_one_backed(z, i);
    }
    lemma_emissions_backed_intro(w.sem.codecs, w.d, w.r, k);
}

} // verus!
