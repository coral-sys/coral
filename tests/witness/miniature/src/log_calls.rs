//! The miniature's submission record, the calls: every `Op` names an event of the run on its unit's
//! stream and records what its launches on that device receive (`submitted_launches_ok`), what each
//! op received is what its entry recorded (`device_ran_logged_calls`), no upload exists
//! (`uploads_staged`), the ops name the records' events one to one (`ops_name_events`,
//! `invocations_complete`), and the trace is well formed (`device_trace_wf_ok`). Then
//! `device_trace_ok`.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use crate::chains::*;
#[cfg(verus_keep_ghost)]
use crate::terms::aff;
use crate::contracts::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::layout::*;
use crate::log::*;
use crate::log_rows::*;
use crate::log_rules::*;
use crate::plans::*;
use crate::run::*;
use crate::run_with::*;
use crate::run_with_wf::*;
use vstd::prelude::*;

verus! {

// --------------------------------------------------------- What a launch of the miniature receives
/// Every slot is a pointer to the first byte of one of the miniature's buffers.
#[verifier::opaque]
pub open spec fn b1_slots_ok(ss: Seq<ArgSlot>) -> bool {
    forall|s: int|
        0 <= s < ss.len() ==> ((#[trigger] ss[s]) matches ArgSlot::Ptr { buffer, offset }
            && buffer.0 < b1_nbuf() && offset == aff(b1_konst(0), Seq::empty()))
}

/// A launch of the miniature: one block of one thread group; pointer slots only; its peer a GPU, or
/// the host for the readback.
pub open spec fn b1_call_ok(l: Launch) -> bool {
    &&& l.grid == seq![b1_one()] && l.block == seq![b1_one()]
    &&& b1_slots_ok(l.slots)
    &&& l.peer matches Some(p) ==> (p.0 < 2 || l == b1_readback_launch())
}

/// Every event of contract `n` has one launch, or two on distinct devices; every launch is a call
/// of the miniature.
#[verifier::opaque]
pub open spec fn b1_contract_calls(n: nat) -> bool {
    forall|j: int|
        0 <= j < b1_contract_of(n).events.len() ==> {
            let ls = (#[trigger] b1_contract_of(n).events[j]).launches;
            &&& 1 <= ls.len() <= 2
            &&& ls.len() == 2 ==> ls[0].device != ls[1].device
            &&& forall|l: int| 0 <= l < ls.len() ==> b1_call_ok(#[trigger] ls[l])
        }
}

/// A launch's pointers name buffers of the miniature.
pub proof fn lemma_b1_ptrs_ok(n: nat, r: nat)
    requires
        r < 2,
    ensures
        b1_slots_ok(b1_ptrs(n, r)),
{
    reveal(b1_slots_ok);
    reveal(b1_handed);
    let hs = b1_handed(n, r);
    assert forall|s: int| 0 <= s < hs.len() implies (#[trigger] hs[s]).0 < b1_nbuf() by {}
}

proof fn lemma_b1_calls_contracts_0_to_5(n: nat)
    requires
        n <= 5,
    ensures
        b1_contract_calls(n),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_contract_calls);
    lemma_b1_ptrs_ok(0, 1);
    lemma_b1_ptrs_ok(1, 0);
    lemma_b1_ptrs_ok(2, 1);
    lemma_b1_ptrs_ok(3, 0);
    lemma_b1_ptrs_ok(4, 1);
    lemma_b1_ptrs_ok(5, 0);
    reveal(b1_k_table);
    reveal(b1_k_norm);
    reveal(b1_k_kv);
    reveal(b1_k_q);
    reveal(b1_k_copy_q);
}

proof fn lemma_b1_calls_contracts_6_to_10(n: nat)
    requires
        6 <= n <= 10,
    ensures
        b1_contract_calls(n),
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_contract_calls);
    lemma_b1_ptrs_ok(6, 0);
    lemma_b1_ptrs_ok(b1_kernel_attn_combine(), 0);
    lemma_b1_ptrs_ok(7, 0);
    lemma_b1_ptrs_ok(8, 1);
    lemma_b1_ptrs_ok(9, 0);
    lemma_b1_ptrs_ok(10, 1);
    reveal(b1_k_attn);
    reveal(b1_k_fused);
    reveal(b1_k_copy_act);
    reveal(b1_k_mlp_part);
}

proof fn lemma_b1_calls_contracts_11_to_16(n: nat)
    requires
        11 <= n < b1_n_contracts(),
    ensures
        b1_contract_calls(n),
{
    reveal(b1_contract_of);
    reveal(b1_host_read_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    reveal(b1_contract_calls);
    assert(b1_slots_ok(Seq::<ArgSlot>::empty())) by {
        reveal(b1_slots_ok);
    }
    lemma_b1_ptrs_ok(11, 0);
    lemma_b1_ptrs_ok(11, 1);
    lemma_b1_ptrs_ok(12, 0);
    lemma_b1_ptrs_ok(13, 0);
    lemma_b1_ptrs_ok(14, 0);
    lemma_b1_ptrs_ok(15, 0);
    reveal(b1_k_allreduce);
    reveal(b1_k_logits);
    reveal(b1_k_next);
    reveal(b1_k_pt);
    reveal(b1_k_readback);
    reveal(b1_k_host_read);
}

/// Every contract's launches are calls of the miniature.
pub proof fn lemma_b1_contract_calls(n: nat)
    requires
        n < b1_n_contracts(),
    ensures
        b1_contract_calls(n),
{
    if n <= 5 {
        lemma_b1_calls_contracts_0_to_5(n);
    } else if n <= 10 {
        lemma_b1_calls_contracts_6_to_10(n);
    } else {
        lemma_b1_calls_contracts_11_to_16(n);
    }
}

/// Trace op `n`'s launches are calls of the miniature: one, or two on distinct devices.
pub proof fn lemma_b1_op_calls(n: nat)
    requires
        n < b1_n_device_trace(),
    ensures
        1 <= b1_ev_of(n).launches.len() <= 2,
        b1_ev_of(n).launches.len() == 2 ==> b1_ev_of(n).launches[0].device != b1_ev_of(
            n,
        ).launches[1].device,
        forall|l: int|
            0 <= l < b1_ev_of(n).launches.len() ==> b1_call_ok(#[trigger] b1_ev_of(n).launches[l]),
{
    reveal(b1_contract_calls);
    lemma_b1_sidx_inv(n);
    let e = b1_ref(n);
    lemma_b1_ev_at_index(e.step, b1_st(n));
    lemma_b1_events_len(e.step, e.unit);
    lemma_b1_unit_contract(e.step, e.unit);
    let c = if e.step == 0 {
        0
    } else if e.step == 1 {
        b1_prefill_contract(e.unit).0
    } else {
        b1_decode_contract(e.unit).0
    };
    lemma_b1_contract_calls(c);
}

/// The launches of one or two launches (on distinct devices) that run on `dev`: indices in range,
/// on `dev`, at most one.
pub proof fn lemma_b1_launches_on(ls: Seq<Launch>, dev: DeviceId)
    requires
        1 <= ls.len() <= 2,
        ls.len() == 2 ==> ls[0].device != ls[1].device,
    ensures
        launches_on(ls, dev).len() <= 1,
        forall|t: int|
            0 <= t < launches_on(ls, dev).len() ==> 0 <= #[trigger] launches_on(ls, dev)[t]
                < ls.len() && ls[launches_on(ls, dev)[t]].device == dev,
        launched_on(
            AtomicEvent {
                launches: ls,
                preds: Seq::empty(),
                reads: Seq::empty(),
                writes: Seq::empty(),
                int_pre: Seq::empty(),
                int_post: Seq::empty(),
            },
            dev,
        ) ==> launches_on(ls, dev).len() == 1,
{
    reveal_with_fuel(Seq::filter, 3);
    if ls.len() == 1 {
        let ids = seq![0int];
        assert(Seq::new(ls.len(), |i: int| i) =~= ids);
        assert(ids.drop_last() =~= Seq::<int>::empty());
        if ls[0].device == dev {
            assert(launches_on(ls, dev) =~= seq![0int]);
        } else {
            assert(launches_on(ls, dev) =~= Seq::<int>::empty());
        }
    } else {
        let ids = seq![0int, 1int];
        assert(Seq::new(ls.len(), |i: int| i) =~= ids);
        assert(ids.drop_last() =~= seq![0int]);
        assert(seq![0int].drop_last() =~= Seq::<int>::empty());
        if ls[0].device == dev {
            assert(launches_on(ls, dev) =~= seq![0int]);
        } else if ls[1].device == dev {
            assert(launches_on(ls, dev) =~= seq![1int]);
        } else {
            assert(launches_on(ls, dev) =~= Seq::<int>::empty());
        }
    }
}

/// What a launch of the miniature receives at record `k`'s arguments: a defined pointer per slot,
/// inside the address space.
pub proof fn lemma_b1_words_ok(l: Launch, k: nat, m: Mem)
    requires
        b1_call_ok(l),
        k < 4,
    ensures
        slot_words_valid(received(l, b1_args(k), m)),
{
    reveal(b1_slots_ok);
    reveal(received);
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    lemma_b1_args(k);
    let args = b1_args(k);
    let ws = received(l, args, m);
    assert forall|s: int| 0 <= s < ws.len() implies slot_word_valid(#[trigger] ws[s]) by {
        let buffer = l.slots[s]->Ptr_buffer;
        lemma_b1_const_eval(m, args, Seq::empty(), 0);
        assert(args.base.contains_key(buffer) && args.base[buffer] == b1_base(buffer, k));
        assert(0 <= b1_base(buffer, k).offset < 0x1_0000_0000_0000_0000);
    }
}

/// The call recorded for launch `l` of trace op `i` is the one its record expects.
pub proof fn lemma_b1_sent_matches(clean: bool, i: nat, l: int)
    requires
        i < b1_n_device_trace(),
        0 <= l < b1_ev_of(i).launches.len(),
    ensures
        sent_matches(
            b1_deployment(),
            b1_run_with(clean),
            b1_ref(i),
            l,
            b1_sent(b1_ev_of(i).launches, l, b1_srec(i), b1_mem_at(clean, i)),
        ),
{
    reveal(sent_matches);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_op_event(clean, i);
    lemma_b1_op_calls(i);
    let launch = b1_ev_of(i).launches[l];
    let (k, m) = (b1_srec(i), b1_mem_at(clean, i));
    lemma_b1_words_ok(launch, k, m);
    lemma_b1_const_eval(m, b1_args(k), Seq::empty(), 1);
    assert(b1_one() == aff(b1_konst(1), Seq::empty()));
}

// ---------------------------------------------------------------- Entries are right
/// An `Op` entry's calls are what its part's launches expect.
pub proof fn lemma_b1_sents_are(clean: bool, i: nat, dev: DeviceId)
    requires
        i < b1_n_device_trace(),
    ensures
        calls_match_launches(
            b1_deployment(),
            b1_run_with(clean),
            b1_ref(i),
            dev,
            b1_part_sent(clean, i, dev),
        ),
{
    reveal(calls_match_launches);
    lemma_b1_op_event(clean, i);
    lemma_b1_op_calls(i);
    let ls = b1_ev_of(i).launches;
    lemma_b1_launches_on(ls, dev);
    let idx = launches_on(ls, dev);
    let ss = b1_part_sent(clean, i, dev);
    assert forall|t: int| 0 <= t < ss.len() implies sent_matches(
        b1_deployment(),
        b1_run_with(clean),
        b1_ref(i),
        idx[t],
        #[trigger] ss[t],
    ) by {
        lemma_b1_sent_matches(clean, i, idx[t]);
    }
}

/// Every entry is right: an `Op` names an event of the run its device takes part in, on its unit's
/// stream, with the calls its launches expect and nothing staged; a `Saw` names one record's
/// events.
pub proof fn lemma_b1_submitted_launches_ok(clean: bool)
    ensures
        submitted_launches_ok(b1_deployment(), b1_run_with(clean)),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(b1_saw_refs);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_plans_have_contracts();
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n
            < r.logs[dev].len() implies match #[trigger] r.logs[dev][n] {
        Submission::Op { at, stream, sent, staged, .. } => {
            &&& is_event(d, r, at)
            &&& d.contracts.contains_key(
                plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
            )
            &&& parts(d, r, at).contains(dev)
            &&& stream == plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).stream
            &&& calls_match_launches(d, r, at, dev, sent)
            &&& staged is Some ==> is_upload(d, r, at)
        },
        Submission::Replay { launches: at, edges, .. } => false,
        Submission::Saw { refs, .. } => forall|e: EventRef, e2: EventRef| #[trigger]
            refs.contains(e) && #[trigger] refs.contains(e2) ==> e.step == e2.step,
    } by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_log_at(clean, dev, n);
        let i = (n / 5) as nat;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, 5);
        assert(i < b1_n_device_trace());
        if n % 5 == 4 && b1_on(i, dev) {
            lemma_b1_op_event(clean, i);
            lemma_b1_sents_are(clean, i, dev);
            let e = b1_ref(i);
            lemma_b1_unit_contract(e.step, e.unit);
            assert(plan_unit(d, r.invocations[e.step as int].plan, e.unit as int)
                == d.plans[b1_plan_idx(e.step) as int].units[e.unit as int]);
        }
    }
}

/// A launch with a host peer is the readback, whose one write is the host buffer: so no event of
/// the miniature is an upload.
pub proof fn lemma_b1_not_upload(clean: bool, i: nat)
    requires
        i < b1_n_device_trace(),
    ensures
        !is_upload(b1_deployment(), b1_run_with(clean), b1_ref(i)),
{
    reveal(is_upload);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_op_event(clean, i);
    lemma_b1_op_calls(i);
    lemma_b1_deployment();
    let e = b1_ref(i);
    let ev = b1_ev_of(i);
    if ev.launches.len() == 1 && peer_is_host(d, ev.launches[0]) {
        let l = ev.launches[0];
        assert(b1_call_ok(l));
        assert(l == b1_readback_launch());
        lemma_b1_readback_event(i);
        lemma_b1_frame_of(b1_plan_idx(e.step));
        lemma_b1_v_vec(b1_b_next_host(), 1);
        assert forall|w: int, b: BufferId|
            0 <= w < ev.writes.len() && #[trigger] cells_in(
                ev.writes[w].write_units,
                b,
            ) implies is_host(
            d.devices,
            buffer_device(d.plans[r.invocations[e.step as int].plan as int].frame, b),
        ) by {
            assert(w == 0);
            let k = choose|k: int|
                0 <= k < ev.writes[w].write_units.len() && (
                #[trigger] ev.writes[w].write_units[k]).buffer == b;
            assert(b == b1_b_next_host());
        }
    }
}

/// The event whose one launch is the readback's is the readback, writing the host buffer only.
proof fn lemma_b1_readback_event(i: nat)
    requires
        i < b1_n_device_trace(),
        b1_ev_of(i).launches.len() == 1,
        b1_ev_of(i).launches[0] == b1_readback_launch(),
    ensures
        b1_ev_of(i).writes == seq![b1_v_next_host()],
{
    lemma_b1_sidx_inv(i);
    let e = b1_ref(i);
    lemma_b1_ev_at_index(e.step, b1_st(i));
    lemma_b1_events_len(e.step, e.unit);
    lemma_b1_unit_contract(e.step, e.unit);
    let c = if e.step == 0 {
        0
    } else if e.step == 1 {
        b1_prefill_contract(e.unit).0
    } else {
        b1_decode_contract(e.unit).0
    };
    lemma_b1_readback_only(c, e.local as int);
}

/// Only the readback contract launches the readback's kernel.
pub proof fn lemma_b1_readback_only(n: nat, j: int)
    requires
        n < b1_n_contracts(),
        0 <= j < b1_contract_of(n).events.len(),
        b1_contract_of(n).events[j].launches.len() == 1,
        b1_contract_of(n).events[j].launches[0] == b1_readback_launch(),
    ensures
        b1_contract_of(n).events[j].writes == seq![b1_v_next_host()],
{
    reveal(b1_contract_of);
    reveal(b1_copy);
    reveal(b1_copy_launch);
    reveal(b1_host_read_launch);
    reveal(b1_launch);
    reveal(b1_readback_launch);
    if n <= 5 {
        reveal(b1_k_table);
        reveal(b1_k_norm);
        reveal(b1_k_kv);
        reveal(b1_k_q);
        reveal(b1_k_copy_q);
    } else if n <= 10 {
        reveal(b1_k_attn);
        reveal(b1_k_fused);
        reveal(b1_k_copy_act);
        reveal(b1_k_mlp_part);
    } else {
        reveal(b1_k_allreduce);
        reveal(b1_k_logits);
        reveal(b1_k_next);
        reveal(b1_k_pt);
        reveal(b1_k_readback);
        reveal(b1_k_host_read);
    }
}

/// No upload, nothing staged.
pub proof fn lemma_b1_uploads_staged(clean: bool)
    ensures
        uploads_staged(b1_deployment(), b1_run_with(clean)),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(uploads_staged);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n
            < r.logs[dev].len() implies match #[trigger] r.logs[dev][n] {
        Submission::Op { at, staged, .. } => is_event(d, r, at) && (staged is Some || is_upload(
            d,
            r,
            at,
        )) ==> match staged {
            Some(b) => b.bytes.dom() == event_write_bytes(d, r, at),
            None => false,
        },
        Submission::Replay { launches: at, .. } => forall|j: int|
            0 <= j < at.len() ==> !is_upload(d, r, (#[trigger] at[j]).0),
        Submission::Saw { .. } => true,
    } by {
        lemma_b1_logs_dom(clean, dev);
        lemma_b1_log_at(clean, dev, n);
        let i = (n / 5) as nat;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, 5);
        if n % 5 == 4 && b1_on(i, dev) {
            lemma_b1_not_upload(clean, i);
        }
    }
}

// ---------------------------------------------------------------- Ops and records
/// Every op names an event of the records, with its record's plan, and no two name the same one.
pub proof fn lemma_b1_ops_name_events(clean: bool)
    ensures
        ops_name_events(b1_run_with(clean)),
{
    reveal(ops_name_events);
    let r = b1_run_with(clean);
    lemma_b1_run_with(clean);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() implies r.trace.ops[i].step < r.invocations.len()
        && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan
        && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
        && r.trace.ops[i].local
        < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() by {
        lemma_b1_op_event(clean, i as nat);
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).step != (#[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit
        != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local by {
        lemma_b1_op_event(clean, i as nat);
        lemma_b1_op_event(clean, i2 as nat);
        lemma_b1_ref_inj(i as nat, i2 as nat);
    }
}

/// Every participant's part of every event is logged (in `invocations_complete`'s own words).
proof fn lemma_b1_rc_logged(clean: bool)
    ensures
        forall|k2: int, u: int, j: int, dev: DeviceId|
            0 <= k2 <= b1_run_with(clean).invocations.len() - 1 && k2 < b1_run_with(
                clean,
            ).invocations.len() && 0 <= u < b1_run_with(clean).invocations[k2].units.len() && 0 <= j
                < b1_run_with(clean).invocations[k2].units[u].events.len() && #[trigger] parts(
                b1_deployment(),
                b1_run_with(clean),
                EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
            ).contains(dev) ==> exists|n: int| #[trigger]
                logged(
                    b1_run_with(clean).logs,
                    dev,
                    n,
                    EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
                ),
{
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    assert forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= b1_run_with(clean).invocations.len() - 1 && k2 < b1_run_with(
            clean,
        ).invocations.len() && 0 <= u < b1_run_with(clean).invocations[k2].units.len() && 0 <= j
            < b1_run_with(clean).invocations[k2].units[u].events.len() && #[trigger] parts(
            b1_deployment(),
            b1_run_with(clean),
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|n: int| #[trigger]
        logged(
            b1_run_with(clean).logs,
            dev,
            n,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ) by {
        let i = lemma_b1_event_at(clean, k2, u, j);
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        assert(b1_ref(i as nat) == e);
        lemma_b1_parts_on(clean, i as nat, dev);
        lemma_b1_part_entry(clean, i as nat, dev);
        assert(logged(b1_run_with(clean).logs, dev, (5 * i + 4) as int, e));
    }
}

/// Every record ran to the end: each participant's part of each event is logged, each event has a
/// trace op, and every op finished.
pub proof fn lemma_b1_records_complete(clean: bool)
    ensures
        invocations_complete(
            b1_deployment(),
            b1_run_with(clean),
            b1_run_with(clean).invocations.len() - 1,
        ),
{
    reveal(invocations_complete);
    lemma_b1_run_with(clean);
    lemma_b1_rc_logged(clean);
    let (d, r, k) = (b1_deployment(), b1_run_with(clean), b1_run_with(clean).invocations.len() - 1);
    assert forall|k2: int, u: int, j: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() implies #[trigger] has_op(r, k2, u, j) by {
        reveal(has_op);
        let i = lemma_b1_event_at(clean, k2, u, j);
        assert(r.trace.ops[i].step == k2);
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= k implies finished(
        r.trace.ops[i],
    ) by {
        lemma_b1_op_event(clean, i as nat);
    }
}

/// Event `j` of unit `u` of record `k` is run by trace op `b1_six(k, u, j)`, whose occurrence is
/// that event.
pub proof fn lemma_b1_event_at(clean: bool, k: int, u: int, j: int) -> (i: int)
    requires
        0 <= k < 4,
        0 <= u < b1_run_with(clean).invocations[k].units.len(),
        0 <= j < b1_run_with(clean).invocations[k].units[u].events.len(),
    ensures
        i == b1_six(k, u, j),
        0 <= i < b1_n_device_trace(),
        b1_run_with(clean).trace.ops[i].step == k,
        b1_run_with(clean).trace.ops[i].unit == u,
        b1_run_with(clean).trace.ops[i].local == j,
        b1_ref(i as nat) == (EventRef { step: k as nat, unit: u as nat, local: j as nat }),
{
    lemma_b1_run_with(clean);
    assert(b1_run_with(clean).invocations[k] == b1_run_record(clean, k as nat));
    assert(b1_run_with(clean).invocations[k].units[u] == b1_run_unit_event(
        clean,
        k as nat,
        u as nat,
    ));
    lemma_b1_rw_cover_one(clean, k as nat, u as nat, j as nat);
    let i = b1_six(k, u, j);
    lemma_b1_op_event(clean, i as nat);
    i
}

// ---------------------------------------------------------------- The device rows
/// Every op ran its entry's calls; nothing was staged.
pub proof fn lemma_b1_ops_launches_ok(clean: bool)
    ensures
        device_ran_logged_calls(b1_deployment(), b1_run_with(clean)),
        staged_ops_ok(b1_deployment(), b1_run_with(clean)),
{
    reveal(staged_partial_ok);
    reveal(staged_ops_ok);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_run_with(clean);
    assert forall|i: int| #![trigger r.trace.ops[i]] 0 <= i < r.trace.ops.len() implies (
    !op_on_host(d, r.trace.ops[i]) ==> staged_op_ok(r.trace.ops[i])) && forall|dev: DeviceId|
     #[trigger]
        parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && !is_host(d.devices, dev) ==> exists|
            n: int,
        | #[trigger]
            logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && entry_ran(
                d,
                r,
                dev,
                n,
                r.trace.ops[i],
            ) by {
        lemma_b1_op_event(clean, i as nat);
        reveal(staged_ok);
        assert forall|dev: DeviceId| #[trigger]
            parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && !is_host(
                d.devices,
                dev,
            ) implies exists|n: int| #[trigger]
            logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && entry_ran(
                d,
                r,
                dev,
                n,
                r.trace.ops[i],
            ) by {
            lemma_b1_parts_on(clean, i as nat, dev);
            lemma_b1_part_entry(clean, i as nat, dev);
            lemma_b1_entry_ran(clean, i as nat, dev);
        }
    }
}

/// Part `dev` of trace op `i` ran entry `5 i + 4` of `dev`'s log.
proof fn lemma_b1_entry_ran(clean: bool, i: nat, dev: DeviceId)
    requires
        i < b1_n_device_trace(),
        b1_on(i, dev),
    ensures
        entry_ran(
            b1_deployment(),
            b1_run_with(clean),
            dev,
            (5 * i + 4) as int,
            b1_run_with(clean).trace.ops[i as int],
        ),
{
    reveal(b1_entry);
    reveal(b1_srec);
    reveal(b1_st);
    reveal(entry_ran);
    reveal(calls_received);
    reveal(b1_op_sent);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_op_event(clean, i);
    lemma_b1_op_calls(i);
    lemma_b1_part_dev(i, dev);
    let n = 5 * i + 4;
    assert(n / 5 == i && n % 5 == 4) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(n as int, 5, i as int, 4);
    }
    lemma_b1_log_at(clean, dev, n as int);
    let ls = b1_ev_of(i).launches;
    lemma_b1_launches_on(ls, dev);
}

/// The trace's device half is well formed.
pub proof fn lemma_b1_device_trace_wf_ok(clean: bool)
    ensures
        device_trace_wf_ok(b1_deployment(), b1_run_with(clean)),
        back_to_back(b1_deployment(), b1_run_with(clean)),
{
    reveal(back_to_back);
    reveal(unfinished_in_parts);
    lemma_b1_rw_device_trace_wf(clean);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_with(clean);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[i]))) by {
        assert(r.trace.ops.len() == 38);
        lemma_b1_rw_op(clean, i as nat);
        reveal(b1_run_trace_op);
        assert(r.trace.ops[i].unfinished == ISet::<DeviceId>::empty());
    }
}

/// Every logged part's op is in the trace, so no part is early.
pub proof fn lemma_b1_early_parts_apart(clean: bool)
    ensures
        early_parts_apart(b1_deployment(), b1_run_with(clean)),
{
    reveal(early_parts_apart);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    assert forall|e: EventRef, x: DeviceId| #[trigger]
        part_logged(r.logs, (e, x)) implies op_present(r, e) by {
        reveal(part_logged);
        reveal(op_present);
        let p: Part = (e, x);
        let n = choose|n: int| #[trigger] logged(r.logs, p.1, n, p.0);
        lemma_b1_op_entry(clean, x, n, e);
        let i = (n / 5) as nat;
        lemma_b1_op_event(clean, i);
        assert(op_ref(r.trace.ops[i as int]) == e);
    }
}

/// No entry is staged, so none sends back what a card left on the host (`kept_uploads_ok`).
pub proof fn lemma_b1_kept(clean: bool)
    ensures
        kept_uploads_ok(b1_deployment(), b1_run_with(clean)),
        forall|x: DeviceId, n: int, e: EventRef|
            !#[trigger] kept_upload(b1_deployment(), b1_run_with(clean), x, n, e),
{
    reveal(kept_uploads_ok);
    reveal(kept_upload);
    reveal(uploads_staged);
    reveal(b1_logs);
    reveal(b1_entry);
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_run_submission_fields(clean);
    lemma_b1_uploads_staged(clean);
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        if kept_upload(d, r, x, n, e) {
            assert(r.logs[x][n] == b1_entry(clean, x, n as nat));
            assert(r.logs[x][n]->Op_at == e) by {
                reveal(entry_has);
            }
        }
    }
}

/// The miniature's submission record meets the submission rules (`submission_prefix_rules`).
pub proof fn lemma_b1_submission_prefix_rules(clean: bool)
    ensures
        submission_prefix_rules(b1_deployment(), b1_run_with(clean)),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_submitted_launches_ok(clean);
    lemma_b1_submissions_once(clean);
    lemma_b1_logs_ordered(clean);
    lemma_b1_waits_named(clean);
    lemma_b1_replays_match(clean);
    lemma_b1_comm_ordered(clean);
    lemma_b1_uploads_staged(clean);
    lemma_b1_kept(clean);
    lemma_b1_tokens_ok(clean);
    lemma_b1_slots_kept(clean);
    lemma_b1_host_order_ok(clean);
    lemma_b1_ops_name_events(clean);
    lemma_b1_records_complete(clean);
    lemma_host_facts_complete(d, r);
    lemma_b1_waits_cover_hb(clean);
    lemma_b1_waits_known(clean);
    lemma_b1_run_fences(clean);
    assert(submitted_launches_ok(d, r));
    assert(submissions_at_most_once(r));
    assert(logs_ordered(r));
    assert(waits_named(d, r));
    assert(replays_match(d, r));
    assert(comm_ordered(d, r));
    assert(uploads_staged(d, r));
    assert(tokens_ok(r));
    assert(slots_kept(d, r));
    assert(host_order_ok(d, r));
    assert(host_waits_ran(d, r) && host_parts_logged(d, r));
    assert(waits_cover_hb(d, r));
    assert(waits_backed_by_tokens(d, r));
    assert(fences_forward(r));
    assert(ops_name_events(r));
    lemma_b1_early_parts_apart(clean);
    assert(submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
}

/// **The submission record of the miniature meets every rule and every device row**
/// (`device_trace_ok`), with no premise.
pub proof fn lemma_b1_device_trace_ok(clean: bool)
    ensures
        device_trace_ok(b1_deployment(), b1_run_with(clean)),
{
    let (d, r) = (b1_deployment(), b1_run_with(clean));
    lemma_b1_submission_prefix_rules(clean);
    lemma_b1_records_complete(clean);
    lemma_b1_device_trace_wf_ok(clean);
    lemma_b1_host_back_to_back(clean);
    lemma_b1_ops_launches_ok(clean);
    lemma_b1_device_orders_ok(clean);
    lemma_b1_known_truthful(clean);
    crate::ownership::lemma_b1_run_apart(clean);
}

} // verus!
