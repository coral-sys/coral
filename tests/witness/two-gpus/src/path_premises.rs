//! **The premises of the session's path, asked of this run**: where each of them stands, and the
//! proofs of those that read only the deployment and the run. What reads the session's own parts is
//! not asked here, but for what the host did.
//!
//! The run is asked at record 2 (`asked`), its last: all three records were seen finished, and both
//! tokens were written down.
//!
//! "run": reads the deployment and the run. "state": reads the session's parts too. "met" is at
//! record 2, where a premise has a record.
//!
//! | Premise | List | Reads | |
//! |---|---|---|---|
//! | `device_trace_wf_ok`, `device_ran_logged_calls`, `device_respects_waits`, `completion_reports_truthful`, `device_safe`, `device_trace_logged` | `ran_physical`, producer.rs | run | met |
//! | `host_thread_logged`, `host_memory_truthful` | `ran_physical`, producer.rs | state (`sides.ran`) | met, of what the host did (`wit_ran`), and so is the second's condition `host_works_in_views` |
//! | `device_ok` | `lemma_runs_reachable_prefix`, producer.rs | run | met |
//! | `slots_kept`, `host_parts_ordered` | staging_order_facts.rs | run | met |
//! | `slot_cover`, `staged_reads`, `one_entry` | staging_order_facts.rs | state (`uses`) | not asked here |
//! | `submitted_launches_ok`, `records_args_ok`, `entries_checked` | session_record_facts.rs, physical | run | met |
//! | `records_placed` | session_record_facts.rs, physical | state | not asked here |
//! | `names_recorded`, `kinds_opened_to`, `batched_requests_end_right`, `batched_requests_all_give`, `words_in_place` | session_record_facts.rs, serving | state (the whole `SessionParts`) | not shown |
//! | `pages_ready`, `others_sourced` | session_record_facts.rs, serving | state (`opened.1.raw`) | not asked here |
//! | `arrivals_hold` | session_record_facts.rs, serving | run | met |
//! | `host_works_fit`, `names_honest`, `sources_apart`, `sources_kept` | host_work_facts.rs, physical | state (`sides.ran`) | met, of what the host did (`wit_ran`, `path_premises_host`) |
//! | `uploads_filled` | host_work_facts.rs, physical | state (`sides.ran`) | not asked here |
//! | `starts_with` | host_work_facts.rs, serving | state (`links`, `load`) | not shown |
//! | `facts_given` | host_work_facts.rs, serving | state (`sides.ran`, `load`) | not asked here |
//! | `engine_units_meet` | host_work_facts.rs, serving | run | met |
//! | `replays_match` | rules/replays_match.rs | run | met, for nothing: the run replays no graph |
//! | `plan_edges_joined` | rules/replays_match.rs, log_order_facts.rs | run | met |
//! | `seen_upto` | `open_physical`, producer.rs | run | met at record 2 |
//! | `homes.fits`, `memory_of`, `ranges_from_open`, `made_given` | `open_physical`, producer.rs | state | not asked here |
//! | `names_logged`, `placed.start == homes.first_name()` | `open_physical`, producer.rs | state | not asked here |
//! | `other_leaves_fit` | `open_serving`, producer.rs | state (`links`) | not asked here |
//! | `emissions_backed` | `open_serving`, producer.rs | run | met |
//! | `path_state`, `path_run` | path/groups.rs | state | not asked here |
//! | `path_holds` | path/groups.rs | state | not asked here |
//!
//! The logs hold what the runner's calls hold (`run_log`), so `slots_kept`, `host_parts_ordered`
//! and `plan_edges_joined` rest on a few waits each (`log_order`). No upload is on its way at the
//! end, and there is no KV cache.
use crate::deploy::*;
use crate::full::*;
#[cfg(verus_keep_ghost)]
use crate::head_model::*;
#[cfg(verus_keep_ghost)]
use crate::ingress_copy::{b_rank, feed, feed_facts, lemma_fact_copy, long_fact, stage_copy, Client};
#[cfg(verus_keep_ghost)]
use crate::instance::*;
use crate::log_entries::*;
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
#[cfg(verus_keep_ghost)]
use crate::packed_rows::lemma_long_fact_holds;
#[cfg(verus_keep_ghost)]
use crate::serve_entry::{
    holds_every, ingress_every, lemma_view_values_load_ingress, lemma_we_ingress_serve,
};
#[cfg(verus_keep_ghost)]
use crate::serve_meets_ingress::{
    int_byte, lemma_int_cell_word, lemma_run_int_bytes, lemma_way_placed, run_codecs,
};
#[cfg(verus_keep_ghost)]
use crate::model::{load_stage, split_stage};
#[cfg(verus_keep_ghost)]
use crate::sampler::{op_pos, op_words};
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::serve_witness::*;
use crate::submissions::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::{engine_units_meet, lemma_engine_units_meet_intro};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{
    emissions_backed, lemma_emissions_backed_intro, lemma_records_args_intro, records_args_ok,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::records_seen::{entry_seen, seen_upto};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{parts_joined, plan_edges_joined};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::fed_ingress::arrivals_hold;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::{
    copy_entry, entries_checked, entry_checked, upload_checked,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::log_left;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{staged_mem, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::plan_edges::{fully_logged, plan_edge};
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The frame numbers its parameters, allocations and buffers from 0 without a gap, as plan data
/// does.
pub open spec fn numbered(f: ArgFrame, params: nat, allocs: nat, buffers: nat) -> bool {
    &&& forall|p: ParamId| #[trigger] f.params.contains_key(p) <==> p.0 < params
    &&& forall|a: AllocId| #[trigger] f.allocs.contains_key(a) <==> a.0 < allocs
    &&& forall|b: BufferId| #[trigger] f.buffers.contains_key(b) <==> b.0 < buffers
}

/// Both frames are numbered as plan data can say.
pub proof fn lemma_frames_numbered(z: RunShape)
    ensures
        numbered(load_frame(z), 100, 87, 87),
        numbered(serve_frame(z), 100, 87, 87),
{
    lemma_load_frame(z);
    lemma_serve_frame(z);
}

/// The deployment numbers its contracts, the reference graph its nodes, op kinds and stages, and
/// the certificate its entries from 0 without a gap, as plan data does.
pub open spec fn ids_numbered(
    d: Deployment,
    contracts: nat,
    nodes: nat,
    kinds: nat,
    stages: nat,
) -> bool {
    &&& forall|c: ContractId| #[trigger] d.contracts.contains_key(c) <==> c.0 < contracts
    &&& forall|n: GraphNodeId| #[trigger]
        d.reference_graph.nodes.contains_key(n) <==> n.sub == 0 && n.base < nodes
    &&& forall|n: GraphNodeId| #[trigger]
        d.cert.rewrites.contains_key(n) <==> n.sub == 0 && n.base < nodes
    &&& forall|o: OpId| #[trigger] d.reference_graph.kinds.contains_key(o) <==> o.0 < kinds
    &&& forall|s: StageId| #[trigger] d.reference_graph.stages.contains_key(s) <==> s.0 < stages
}

/// The deployment's own numbers are as plan data can say. That some plan data denotes it whole is
/// not shown.
proof fn lemma_ids_numbered()
    ensures
        ids_numbered(wit_d(run_reference_graph(), run_split()), 35, 10, 22, 2),
{
    lemma_full_cert(run_split());
    let d = wit_d(run_reference_graph(), run_split());
    assert forall|n: GraphNodeId| #[trigger]
        is_reference_graph_full(n) <==> n.sub == 0 && n.base < 10 by {
        assert(n == nid(n.base, n.sub));
    }
    assert forall|n: GraphNodeId| #[trigger]
        d.reference_graph.nodes.contains_key(n) <==> n.sub == 0 && n.base < 10 by {
        assert(d.reference_graph.nodes.contains_key(n) == is_reference_graph_full(n));
    }
    assert forall|n: GraphNodeId| #[trigger]
        d.cert.rewrites.contains_key(n) <==> n.sub == 0 && n.base < 10 by {
        assert(d.cert.rewrites.contains_key(n) == is_reference_graph_full(n));
    }
    assert forall|o: OpId| #[trigger] d.reference_graph.kinds.contains_key(o) <==> o.0 < 22 by {
        assert(o == OpId(o.0));
        assert(op_words() == OpId(19) && op_pos() == OpId(20) && op_fnorm() == OpId(21));
    }
    assert forall|t: StageId| #[trigger] d.reference_graph.stages.contains_key(t) <==> t.0 < 2 by {
        assert(t == StageId(t.0));
        assert(d.reference_graph.stages.contains_key(t) == (t == split_stage() || t
            == load_stage()));
    }
    reveal(split_contracts);
    assert forall|c: ContractId| #[trigger] d.contracts.contains_key(c) <==> c.0 < 35 by {}
}

/// The trace runs what the logs hold, each occurrence once.
proof fn lemma_logged_device_trace(g1: OperatorGraph, p: WeightCuts)
    ensures
        device_trace_logged(wit_d(g1, p), wit_run()),
{
    let r = wit_run();
    lemma_wit_run();
    reveal(device_trace_logged);
    reveal(op_logged);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_logged(r, i) by {
        lemma_sub_op(i as nat);
        lemma_op_pos(i as nat);
        lemma_witness_has_part(g1, p, i as nat);
        let x = op_launches(i as nat)[0].device;
        assert(run_part(op_ref(wit_op(i as nat)), x));
        lemma_sub_part(op_ref(wit_op(i as nat)), x);
        assert(logged(r.logs, x, ref_index(op_ref(r.trace.ops[i])) as int, op_ref(r.trace.ops[i])));
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step
            < r.invocations.len() implies r.trace.ops[i].plan
        == r.invocations[r.trace.ops[i].step as int].plan by {
        lemma_witness_op_matches(i);
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_witness_ops_distinct(i as nat, i2 as nat);
    }
}

proof fn lemma_edges_joined(g1: OperatorGraph, p: WeightCuts)
    ensures
        plan_edges_joined(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    reveal(plan_edges_joined);
    assert forall|e1: EventRef, e2: EventRef| #[trigger]
        plan_edge(d, r, e1, e2) && fully_logged(d, r, e2) implies parts_joined(r, e1, e2) by {
        lemma_sub_plan_edge(g1, p, e1, e2);
        let (i, i2) = (ref_index(e1), ref_index(e2));
        let at = lemma_edge_linked(g1, p, i, i2);
        lemma_linked_path(g1, p, i, at.0, i2, at.1);
        assert(part_path(r.logs, (e1, at.0), (e2, at.1)));
        reveal(parts_joined);
    }
}

proof fn lemma_host_parts(g1: OperatorGraph, p: WeightCuts)
    ensures
        host_parts_ordered(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(host_parts_ordered);
    reveal(part_logged);
    assert forall|a: Part, b: Part| #[trigger]
        part_logged(r.logs, a) && #[trigger] part_logged(r.logs, b) && a.0.step != b.0.step && meet(
            d,
            r,
            a,
            b,
        ) && !host_bytes(d, r, a.0).disjoint(host_bytes(d, r, b.0)) implies part_path(r.logs, a, b)
        || part_path(r.logs, b, a) by {
        let n = choose|n: int| #[trigger] logged(r.logs, a.1, n, a.0);
        let m = choose|m: int| #[trigger] logged(r.logs, b.1, m, b.0);
        lemma_logged_at(a.1, n, a.0);
        lemma_logged_at(b.1, m, b.0);
        assert(n != m);
        if n < m {
            lemma_meet_linked(g1, p, n as nat, a.1, m as nat, b.1);
            lemma_linked_path(g1, p, n as nat, a.1, m as nat, b.1);
        } else {
            assert(meet(d, r, b, a)) by {
                reveal(meet);
            }
            lemma_meet_linked(g1, p, m as nat, b.1, n as nat, a.1);
            lemma_linked_path(g1, p, m as nat, b.1, n as nat, a.1);
        }
    }
}

/// A row's last event is seen: the note after it holds its completion.
proof fn lemma_last_seen(g1: OperatorGraph, p: WeightCuts, j: nat, dev: DeviceId)
    requires
        j < 64,
        on_dev(j, dev),
    ensures
        j <= last_on(dev),
        entry_seen(wit_run(), dev, last_on(dev) as int),
{
    let (r, n) = (wit_run(), last_on(dev));
    lemma_wit_run();
    lemma_last_on(g1, p, j, dev);
    lemma_op_pos(n);
    assert(run_part(op_ref(wit_op(n)), dev));
    lemma_sub_part(op_ref(wit_op(n)), dev);
    lemma_sub_held(n, dev, 64, dev);
    reveal(entry_seen);
    assert forall|e2: EventRef| #[trigger] logged(r.logs, dev, n as int, e2) implies exists|
        dev2: DeviceId,
        m: int,
    | #[trigger]
        knew_done(r, dev2, m, e2, dev) by {
        lemma_logged_at(dev, n as int, e2);
        assert(knew_done(r, dev, 64, e2, dev));
    }
}

/// **The session saw all three records finish.**
proof fn lemma_seen(g1: OperatorGraph, p: WeightCuts)
    ensures
        seen_upto(wit_d(g1, p), wit_run(), 2),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(seen_upto);
    assert forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= 2 && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|m: int, m2: int|
        #![trigger logged(r.logs, dev, m, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }), entry_seen(r, dev, m2)]
        logged(r.logs, dev, m, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }) && m
            <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(r.logs[dev][m]) && entry_seen(
            r,
            dev,
            m2,
        ) by {
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        assert(r.invocations[k2] == wit_invocation(k2 as nat));
        lemma_witness_record(k2 as nat, u as nat, 0);
        lemma_op_index(k2 as nat, u as nat, j as nat);
        let i = op_index(k2 as nat, u as nat, j as nat);
        assert(op_ref(wit_op(i)) == e);
        lemma_sub_event(g1, p, i);
        lemma_op_pos(i);
        lemma_sub_part(e, dev);
        lemma_last_seen(g1, p, i, dev);
        lemma_last_on(g1, p, i, dev);
        lemma_dev_log(dev, i);
        lemma_dev_log(dev, last_on(dev));
        assert(logged(r.logs, dev, i as int, e) && entry_seen(r, dev, last_on(dev) as int));
        assert(entry_stream(r.logs[dev][last_on(dev) as int]) == entry_stream(
            r.logs[dev][i as int],
        ));
    }
}

/// Each record's own arguments fit its plan.
proof fn lemma_own_args(g1: OperatorGraph, p: WeightCuts)
    ensures
        records_args_ok(wit_d(g1, p), wit_run()),
{
    lemma_witness_all_meet(g1, p);
    lemma_witness_steps_args(g1, p);
    lemma_records_args_intro(wit_d(g1, p), wit_run());
}

/// Every token of the run is what the host read.
proof fn lemma_backed(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
    ensures
        emissions_backed(wit_codecs(), wit_d(g1, p), wit_run(), k),
{
    lemma_witness_emissions(g1, p);
    lemma_emissions_backed_intro(wit_codecs(), wit_d(g1, p), wit_run(), k);
}

/// **The bytes staged for a position are a position.** After the copy the rank's buffer holds what
/// the host staged, whose word is not negative.
proof fn lemma_position_checked(j: nat, slot: DevRange, dst: DevRange, bytes: Seq<u8>, m: Mem)
    requires
        j < 64,
        is_staged(j),
        op_unit(j) >= 10,
        staged_of(j) == Some(staged_mem(dst, bytes)),
        holds_at(m, dst@, bytes),
    ensures
        ints_hold(seq![long_fact(b_rank(Client::Pos, op_unit(j) % 2))], m, run_args(op_record(j))),
{
    lemma_op_pos(j);
    let (rec, q) = (op_record(j), op_unit(j) % 2);
    let b = b_rank(Client::Pos, q);
    let k = landing(2, q);
    let (v, a) = (wit_val(j + 1, k, 0), run_addr(k));
    lemma_way_placed(rec, 2, b);
    lemma_witness_val_range(j + 1, k, 0);
    lemma_run_int_bytes(j + 1, k, 0);
    lemma_int_cell_word(v);
    assert(addr_plus(a, 8 * 0int) == a);
    reveal(holds_at);
    assert(dst.device() == dst@.device() && dst.base() == dst@.base());
    let staged = staged_of(j)->Some_0;
    let bs = Seq::new(8, |c: int| int_byte(v, c));
    let was = Seq::new(8, |c: int| wit_mem(j + 1).bytes[addr_plus(a, c)]);
    assert(was =~= bs);
    assert forall|c: int| 0 <= c < 8 implies #[trigger] m.bytes.contains_key(addr_plus(a, c))
        && m.bytes[addr_plus(a, c)] == bs[c] by {
        let x = addr_plus(a, c);
        assert(in_buf(x, k));
        assert(staged.bytes.contains_key(x) && staged_mem(dst, bytes).bytes.contains_key(x));
        assert(staged.bytes[x] == wit_byte(j + 1, x));
        lemma_witness_mem(j + 1, x);
        assert(was[c] == bs[c]);
        assert(dst.addrs().contains(x));
        let i = x.offset - dst.base();
        assert(0 <= i < bytes.len());
        assert(x == (Addr { device: dst.device(), offset: dst.base() + i }));
        assert(m.bytes[Addr { device: dst.device(), offset: dst.base() + i }] == bytes[i]);
    }
    assert(read_bytes(m, a, 8) == Some(Seq::new(8, |c: int| m.bytes[addr_plus(a, c)])));
    let now = Seq::new(8, |c: int| m.bytes[addr_plus(a, c)]);
    assert forall|c: int| 0 <= c < 8 implies #[trigger] now[c] == bs[c] by {
        assert(m.bytes.contains_key(addr_plus(a, c)));
    }
    assert(now =~= bs);
    lemma_long_fact_holds(m, run_args(rec), b, bs);
}

/// The record check's result: what an upload staged satisfies the facts after its copy.
proof fn lemma_uploads_checked(g1: OperatorGraph, p: WeightCuts)
    ensures
        entries_checked(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(entries_checked);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (
        #[trigger] r.logs[dev][n]) is Op implies entry_checked(d, r, dev, n) by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
        let j = n as nat;
        lemma_op_pos(j);
        lemma_witness_op_event(j);
        let (s, at) = (r.logs[dev][n], op_ref(wit_op(j)));
        let e = event_of(d, r, at);
        let args = r.invocations[at.step as int].args;
        reveal(entry_checked);
        assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
            copy_entry(s, code, slot, dst, bytes) implies upload_checked(
            e,
            args,
            slot,
            dst,
            bytes,
            log_left(d, r, dev, n),
        ) by {
            reveal(copy_entry);
            reveal(upload_checked);
            assert(is_staged(j));
            if j < 8 {
                lemma_load_moves(g1, p, j);
                lemma_op_event(g1, p, j);
            } else {
                lemma_log_stage_event(g1, p, j);
                let (v, q) = (op_unit(j) / 4, op_unit(j) % 2);
                let c = stage_copy(feed(client_of(v), 0, run_codecs()), q);
                let f = feed_facts(client_of(v), b_rank(client_of(v), q));
                lemma_fact_copy(c, f);
                assert(e.int_post == f);
                if v == 2 {
                    assert forall|m0: Mem, m1: Mem|
                        #![trigger ints_hold(e.int_pre, m0, args), ints_hold(e.int_post, m1, args)]
                        ints_hold(e.int_pre, m0, args) && holds_at(m0, slot@, bytes) && holds_at(
                            m1,
                            dst@,
                            bytes,
                        ) implies ints_hold(e.int_post, m1, args) by {
                        lemma_position_checked(j, slot, dst, bytes, m1);
                    }
                } else {
                    assert(e.int_post.len() == 0);
                }
            }
        }
    }
}

/// Every value that a client sent is where the plan says when its record starts.
proof fn lemma_arrivals(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        split_source_ok(g1, p),
    ensures
        arrivals_hold(wit_codecs(), wit_d(g1, p), wit_run(), k),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_view_values_load_ingress(g1, p);
    lemma_we_ingress_serve(g1, p, 1);
    lemma_we_ingress_serve(g1, p, 2);
    reveal(arrivals_hold);
    assert forall|k2: int, x: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= x < entry_of(d, r, k2).len()
            && is_ingress_assert(d, #[trigger] entry_of(d, r, k2)[x]) && input_node(
            d,
            assert_node(entry_of(d, r, k2)[x]),
        ) && arrives(d, r, k2, entry_of(d, r, k2)[x]) implies holds_for(
        wit_codecs(),
        invocation_entry(r.invocations[k2]),
        r.invocations[k2].args,
        r.invocations[k2].names,
        entry_of(d, r, k2)[x],
        leaf_env(d, r),
        |id: ValueId| true,
    ) by {
        assert(k2 == 0 || k2 == 1 || k2 == 2);
        reveal(ingress_every);
        reveal(holds_every);
        assert(ingress_every(d, k2));
    }
}

/// The host's own units, and every other one, meet their contracts.
proof fn lemma_units_met(g1: OperatorGraph, p: WeightCuts, k: nat)
    ensures
        engine_units_meet(wit_sem(), wit_d(g1, p), wit_run(), k),
{
    lemma_witness_all_meet(g1, p);
    let (d, r) = (wit_d(g1, p), wit_run());
    assert forall|k2: int, u: int|
        0 <= k2 < r.invocations.len() && 0 <= u
            < r.invocations[k2].units.len() implies numbers_stay(
        wit_sem(),
        contract_of(d, r.invocations[k2].plan, u),
        #[trigger] r.invocations[k2].units[u],
    ) by {
        lemma_witness_numbers(g1, p, k2, u);
    }
    lemma_engine_units_meet_intro(wit_sem(), d, r, k);
}

// ---------------------------------------------------------------- The premises, by kind
/// The record that every premise is asked at.
pub open spec fn asked() -> nat {
    2
}

/// What the devices and the host did, as far as it reads the run alone: six lines of
/// `ran_physical`, and `device_ok`.
#[verifier::opaque]
pub open spec fn run_did(sem: Sem, d: Deployment, r: Run) -> bool {
    &&& device_trace_wf_ok(d, r)
    &&& device_ran_logged_calls(d, r)
    &&& device_respects_waits(d, r)
    &&& completion_reports_truthful(d, r)
    &&& device_safe(d, r)
    &&& device_trace_logged(d, r)
    &&& device_ok(sem, d, r)
}

/// The lines of `open_physical` that read the run alone.
#[verifier::opaque]
pub open spec fn run_physical(d: Deployment, r: Run, k: nat) -> bool {
    let more = true;
    &&& slots_kept(d, r)
    &&& host_parts_ordered(d, r)
    &&& submitted_launches_ok(d, r)
    &&& records_args_ok(d, r)
    &&& entries_checked(d, r)
    &&& replays_match(d, r)
    &&& plan_edges_joined(d, r)
    &&& seen_upto(d, r, k)
    &&& more
}

/// The lines of `open_serving` that read the run alone.
#[verifier::opaque]
pub open spec fn run_serving(sem: Sem, d: Deployment, r: Run, k: nat) -> bool {
    &&& arrivals_hold(sem.codecs, d, r, k)
    &&& engine_units_meet(sem, d, r, k)
    &&& emissions_backed(sem.codecs, d, r, k)
}

proof fn lemma_did(g1: OperatorGraph, p: WeightCuts)
    requires
        device_safe(wit_d(g1, p), wit_run()),
    ensures
        run_did(wit_sem(), wit_d(g1, p), wit_run()),
{
    lemma_witness_all_meet(g1, p);
    lemma_witness_submissions(g1, p);
    lemma_witness_device_trace(g1, p);
    lemma_witness_device(g1, p);
    lemma_logged_device_trace(g1, p);
    reveal(run_did);
}

proof fn lemma_physical_lines(g1: OperatorGraph, p: WeightCuts)
    ensures
        run_physical(wit_d(g1, p), wit_run(), asked()),
{
    lemma_sub_slots(g1, p);
    lemma_host_parts(g1, p);
    lemma_log_submitted(g1, p);
    lemma_own_args(g1, p);
    lemma_uploads_checked(g1, p);
    lemma_sub_replays(g1, p);
    lemma_edges_joined(g1, p);
    lemma_seen(g1, p);
    reveal(run_physical);
}

/// **The run meets every premise of the path that reads the deployment and the run alone, all at
/// record 2.** It has no parameter and no premise, so those do not contradict each other. It does
/// not say that the session's parts can be so too.
pub proof fn lemma_run_premises()
    ensures
        ({
            let (d, r, sem) = (wit_d(run_reference_graph(), run_split()), wit_run(), wit_sem());
            &&& run_did(
                sem,
                d,
                r,
            )
            // No item faulted or missed, so the claim speaks of its words: `device_ok` alone does
            // not say that.
            &&& run_taint(sem, d, r) == ISet::<ValueId>::empty()
            &&& run_physical(d, r, asked())
            &&& run_serving(sem, d, r, asked())
            &&& ids_numbered(d, 35, 10, 22, 2)
            &&& numbered(d.plans[0].frame, 100, 87, 87) && numbered(d.plans[1].frame, 100, 87, 87)
        }),
{
    let (g1, p) = (run_reference_graph(), run_split());
    lemma_run_model();
    lemma_run_lens();
    lemma_run_device_safe();
    lemma_did(g1, p);
    lemma_run_serves();
    assert(seal_physical(wit_d(run_reference_graph(), run_split())));
    crate::no_fault_run::lemma_witness_no_miss(run_reference_graph(), run_split());
    lemma_physical_lines(g1, p);
    lemma_arrivals(g1, p, asked());
    lemma_backed(g1, p, asked());
    lemma_units_met(g1, p, asked());
    reveal(run_serving);
    lemma_split_frames(g1, p, run_shape(), wit_codec());
    lemma_frames_numbered(run_shape());
    lemma_ids_numbered();
}

} // verus!
