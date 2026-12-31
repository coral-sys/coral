//! The submission rules that read one log entry at a time, on the run's logs (`run_logs`: one log a
//! device, entry `j` the device's part of event `j` or an empty note): every device part ran what
//! its entry recorded (`device_ran_logged_calls`), and every entry hands over the calls its part
//! expects (`submitted_launches_ok`). The rules that read order are in `submissions`. Every upload
//! is a staged copy, whose staged bytes are exactly what it writes (`uploads_staged`).
use crate::block::*;
use crate::buffers::*;
use crate::copy::*;
use crate::deploy::*;
use crate::full::WeightCuts;
use crate::head_units::*;
use crate::ingress_copy::*;
#[cfg(verus_keep_ghost)]
use crate::launches::{lemma_home_frame, lemma_unit_home};
use crate::joint::*;
use crate::launches::*;
use crate::log_order::*;
use crate::local::*;
use crate::ranks::*;
use crate::sampler::*;
#[cfg(verus_keep_ghost)]
use crate::serve_meets_ingress::{lemma_way_block, on_way, run_codecs};
#[cfg(verus_keep_ghost)]
use crate::serve_meets_run::lemma_run_block;
#[cfg(verus_keep_ghost)]
use crate::serve_args::lemma_run_place;
use crate::serve_run::*;
use crate::serve_trace::*;
#[cfg(verus_keep_ghost)]
use crate::serve_witness::{
    lemma_witness_all_meet, lemma_witness_contract_body, lemma_witness_contract_copy,
    lemma_witness_contract_events, lemma_witness_shape,
};
#[cfg(verus_keep_ghost)]
use crate::startup_conflicts::{lemma_unit_writes, writes_buf};
#[cfg(verus_keep_ghost)]
use crate::startup_frames::plan_buffer;
#[cfg(verus_keep_ghost)]
use crate::submissions::lemma_sub_event;
use crate::terms::*;
use crate::tile::*;
#[cfg(verus_keep_ghost)]
use crate::unit::{lemma_aff_without_words, lemma_lin_const, lemma_lin_var};
use crate::units::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Launch indices
/// Launch index `t` of `launches_on(ls, dev)` is a launch of `ls` on `dev`.
pub proof fn lemma_launches_on(ls: Seq<Launch>, dev: DeviceId, t: int)
    requires
        0 <= t < launches_on(ls, dev).len(),
    ensures
        0 <= launches_on(ls, dev)[t] < ls.len(),
        ls[launches_on(ls, dev)[t]].device == dev,
{
    let s = Seq::new(ls.len(), |i: int| i);
    let pred = |i: int| ls[i].device == dev;
    s.lemma_filter_pred(pred, t);
    let x = s.filter(pred)[t];
    assert(s.filter(pred).contains(x));
    s.lemma_filter_contains_rev(pred, x);
    let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
    assert(s[k] == k);
}

// ---------------------------------------------------------------- The devices ran what the entries
// recorded
/// A staged op (a copy to a GPU) loads nothing and stores exactly its staged bytes.
pub proof fn lemma_log_staged_ok(j: nat)
    requires
        j < 64,
    ensures
        staged_ok(wit_op(j)),
{
    reveal(staged_ok);
    if is_staged(j) {
        let k = copy_lands(j);
        let b = staged_of(j).unwrap();
        assert(wit_loads(j) =~= ISet::<Addr>::empty());
        assert forall|x: Addr| #[trigger]
            wit_stores(j).contains(x) <==> b.bytes.contains_key(x) by {
            if in_buf(x, k) {
                assert(writes_at(j, k));
            }
        }
        assert(wit_stores(j) =~= b.bytes.dom());
        assert forall|x: Addr| #[trigger] b.bytes.contains_key(x) implies wit_mem(
            j + 1,
        ).bytes.contains_key(x) && wit_mem(j + 1).bytes[x] == b.bytes[x] by {
            lemma_witness_mem(j + 1, x);
        }
    }
}

/// An `Op` entry at `o`'s occurrence with `o`'s staged bytes whose calls are `o`'s calls on `dev`
/// ran `o`'s part. (The key half is stated on its own trigger: the core's quantifier splits, and
/// that half mentions no call.)
pub proof fn lemma_entry_ran_op(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    o: DeviceOp,
    ss: Seq<Sent>,
)
    requires
        r.logs[dev][n] matches Submission::Op { at, sent, staged, .. } && at == op_ref(o) && staged
            == o.staged && sent == ss,
        ss.len() == launches_on(event_of(d, r, op_ref(o)).launches, dev).len(),
        forall|t: int|
            0 <= t < ss.len() ==> #[trigger] o.sent.contains_key(
                launches_on(event_of(d, r, op_ref(o)).launches, dev)[t] as nat,
            ),
        forall|t: int|
            0 <= t < ss.len() ==> #[trigger] ss[t] == o.sent[launches_on(
                event_of(d, r, op_ref(o)).launches,
                dev,
            )[t] as nat],
    ensures
        entry_ran(d, r, dev, n, o),
{
    let idx = launches_on(event_of(d, r, op_ref(o)).launches, dev);
    reveal(calls_received);
    assert(calls_received(o, ss, idx)) by {
        assert forall|t: int| 0 <= t < ss.len() implies #[trigger] ss[t] == o.sent[idx[t] as nat]
            && o.sent.contains_key(idx[t] as nat) by {
            assert(o.sent.contains_key(
                launches_on(event_of(d, r, op_ref(o)).launches, dev)[t] as nat,
            ));
        }
    }
    reveal(entry_ran);
    reveal(calls_received);
}

/// Part `dev` of event `j` ran entry `j` of `dev`'s log.
pub proof fn lemma_log_ran(g1: OperatorGraph, p: WeightCuts, j: nat, dev: DeviceId)
    requires
        j < 64,
        on_dev(j, dev),
    ensures
        logged(wit_run().logs, dev, j as int, op_ref(wit_op(j))),
        entry_ran(wit_d(g1, p), wit_run(), dev, j as int, wit_op(j)),
{
    let (d, r, o) = (wit_d(g1, p), wit_run(), wit_op(j));
    lemma_wit_run();
    lemma_sub_event(g1, p, j);
    lemma_dev_log(dev, j);
    reveal(entry_has);
    assert(r.logs[dev] == dev_log(dev));
    assert(logged(r.logs, dev, j as int, op_ref(o)));
    assert(launches_on(event_of(d, r, op_ref(o)).launches, dev) == launches_on(
        op_launches(j),
        dev,
    ));
    assert(part_sent(j, dev).len() == launches_on(event_of(d, r, op_ref(o)).launches, dev).len());
    let idx = launches_on(event_of(d, r, op_ref(o)).launches, dev);
    assert(idx == launches_on(op_launches(j), dev));
    assert forall|t: int| 0 <= t < part_sent(j, dev).len() implies #[trigger] o.sent.contains_key(
        idx[t] as nat,
    ) by {
        lemma_launches_on(op_launches(j), dev, t);
    }
    assert forall|t: int| 0 <= t < part_sent(j, dev).len() implies #[trigger] part_sent(j, dev)[t]
        == o.sent[idx[t] as nat] by {
        lemma_launches_on(op_launches(j), dev, t);
    }
    assert(r.logs[dev][j as int] == dev_log(dev)[j as int]);
    lemma_entry_ran_op(d, r, dev, j as int, o, part_sent(j, dev));
}

/// **Every device part of every op ran what its log entry recorded, and every staged op stored
/// exactly its bytes** (`device_ran_logged_calls`).
pub proof fn lemma_log_ops_ran(g1: OperatorGraph, p: WeightCuts)
    ensures
        device_ran_logged_calls(wit_d(g1, p), wit_run()),
        staged_ops_ok(wit_d(g1, p), wit_run()),
{
    reveal(staged_partial_ok);
    reveal(staged_ops_ok);
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies (!op_on_host(
        d,
        #[trigger] r.trace.ops[i],
    ) ==> staged_op_ok(r.trace.ops[i])) && forall|dev: DeviceId| #[trigger]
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
        let j = i as nat;
        lemma_log_staged_ok(j);
        lemma_staged_partial(r.trace.ops[i]);
        lemma_sub_event(g1, p, j);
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
            lemma_log_ran(g1, p, j, dev);
        }
    }
}

// ---------------------------------------------------------------- Each entry hands over the
// expected calls
/// The word of a copy's byte count is the parameter's value, a small number.
proof fn lemma_count_word(k: nat, s: ArgSlot, m: Mem)
    requires
        is_count(s),
    ensures
        s matches ArgSlot::Scalar { value, width } && width == 8 && (eval_affine(
            m,
            run_args(k),
            Seq::empty(),
            value,
        ) matches Some(v) && 0 <= v <= 32),
{
    let (args, value) = (run_args(k), s->Scalar_value);
    lemma_run_ints(k);
    lemma_aff_without_words(m, args, Seq::empty(), value.linear);
    if s == byte_count(lin(8, seq![])) {
        lemma_lin_const(args, Seq::empty(), 8);
    } else {
        let p = value.linear.terms[0].1->Param_0;
        lemma_lin_var(args, Seq::empty(), Var::Param(p), args.ints[p]);
    }
}

/// A launch whose slots point at the first byte of a plan's buffers, or count a copy's bytes,
/// receives defined words that fit.
pub proof fn lemma_log_words(q: nat, k: nat, e: AtomicEvent, l: Launch, m: Mem)
    requires
        q == (if k == 0 {
            0nat
        } else {
            1nat
        }),
        k < 3,
        launch_fits(q, e, l),
    ensures
        slot_words_valid(received(l, run_args(k), m)),
{
    let args = run_args(k);
    reveal(slot_words_valid);
    reveal(slot_word_valid);
    reveal(received);
    assert forall|s: int| 0 <= s < received(l, args, m).len() implies slot_word_valid(
        #[trigger] received(l, args, m)[s],
    ) by {
        assert(slot_fits(q, e, l, l.slots[s]));
        if let ArgSlot::Ptr { buffer, offset } = l.slots[s] {
            lemma_aff_without_words(m, args, Seq::empty(), lin(0, seq![]));
            lemma_lin_const(args, Seq::empty(), 0);
            assert(plan_buffer(q, buffer.0));
            assert(BufferId(buffer.0) == buffer);
            lemma_run_args(k, buffer);
            assert(args.base.contains_key(buffer));
        } else if let ArgSlot::Scalar { value, .. } = l.slots[s] {
            lemma_count_word(k, l.slots[s], m);
        }
    }
}

/// Launch `l` of event `j` fits its plan: pointers at its plan's buffers and byte counts, no grid
/// and no block.
pub proof fn lemma_log_fits(g1: OperatorGraph, p: WeightCuts, j: nat, l: int)
    requires
        j < 64,
        0 <= l < op_launches(j).len(),
    ensures
        launch_fits(
            if j < 8 {
                0nat
            } else {
                1nat
            },
            wit_contract(
                if j < 8 {
                    0
                } else {
                    1
                },
                op_unit(j),
            ).events[op_local(j) as int],
            op_launches(j)[l],
        ),
{
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    let d = wit_d(g1, p);
    lemma_op_pos(j);
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    lemma_witness_shape(g1, p, op_record(j));
    lemma_wit_run();
    lemma_witness_contract_events(g1, p, j);
    lemma_witness_record(op_record(j), op_unit(j), op_local(j));
    assert(wit_run().invocations[op_record(j) as int] == wit_invocation(op_record(j)));
    lemma_unit_home(g1, p, run_shape(), wit_codec(), q as int, op_unit(j) as int);
    reveal(contract_home);
    let ev = wit_contract(q, op_unit(j)).events[op_local(j) as int];
    assert(launches_fit(q, ev));
    reveal(launches_fit);
    assert(launch_fits(q, ev, ev.launches[l]));
}

/// The call launch `l` of event `j` received is the one expected.
pub proof fn lemma_log_sent(g1: OperatorGraph, p: WeightCuts, j: nat, l: int)
    requires
        j < 64,
        0 <= l < op_launches(j).len(),
    ensures
        sent_matches(wit_d(g1, p), wit_run(), op_ref(wit_op(j)), l, launch_sent(j, l)),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    let k = op_record(j);
    lemma_sub_event(g1, p, j);
    lemma_witness_op_event(j);
    lemma_op_pos(j);
    lemma_wit_run();
    lemma_witness_record(k, op_unit(j), op_local(j));
    assert(r.invocations[k as int] == wit_invocation(k));
    lemma_log_fits(g1, p, j, l);
    let launch = op_launches(j)[l];
    lemma_log_words(
        q,
        k,
        wit_contract(q, op_unit(j)).events[op_local(j) as int],
        launch,
        wit_mem(j),
    );
    reveal(sent_matches);
    assert(run_dims(wit_mem(j), run_args(k), launch.grid) =~= Seq::<int>::empty());
    assert(run_dims(wit_mem(j), run_args(k), launch.block) =~= Seq::<int>::empty());
}

/// Entry `j` of `dev`'s log: its calls are the ones its part expects.
pub proof fn lemma_log_sents(g1: OperatorGraph, p: WeightCuts, j: nat, dev: DeviceId)
    requires
        j < 64,
    ensures
        calls_match_launches(wit_d(g1, p), wit_run(), op_ref(wit_op(j)), dev, part_sent(j, dev)),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_sub_event(g1, p, j);
    reveal(calls_match_launches);
    let idx = launches_on(op_launches(j), dev);
    assert(launches_on(event_of(d, r, op_ref(wit_op(j))).launches, dev) == idx);
    assert forall|t: int| 0 <= t < part_sent(j, dev).len() implies sent_matches(
        d,
        r,
        op_ref(wit_op(j)),
        idx[t],
        #[trigger] part_sent(j, dev)[t],
    ) by {
        lemma_launches_on(op_launches(j), dev, t);
        lemma_log_sent(g1, p, j, idx[t]);
    }
}

/// Entry `j`'s unit is a unit of the plan with a contract.
pub proof fn lemma_log_unit(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        wit_d(g1, p).contracts.contains_key(
            plan_unit(
                wit_d(g1, p),
                wit_run().invocations[op_record(j) as int].plan,
                op_unit(j) as int,
            ).contract,
        ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    lemma_witness_op_event(j);
    lemma_sub_event(g1, p, j);
    lemma_witness_contract_of(g1, p, q, op_unit(j));
    lemma_split_have_contracts(g1, p, run_shape(), wit_codec());
    assert(r.invocations[op_record(j) as int].plan == q);
    assert(d.contracts.contains_key(d.plans[q as int].units[op_unit(j) as int].contract));
}

/// A staged entry of a serving record runs a rank copy: its contract event is that copy's one
/// event.
pub proof fn lemma_log_stage_event(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        is_staged(j),
    ensures
        event_of(wit_d(g1, p), wit_run(), op_ref(wit_op(j))) == fact_copy(
            stage_copy(feed(client_of(op_unit(j) / 4), 0, run_codecs()), op_unit(j) % 2),
            feed_facts(
                client_of(op_unit(j) / 4),
                b_rank(client_of(op_unit(j) / 4), op_unit(j) % 2),
            ),
        ).events[0],
        wit_run().invocations[op_record(j) as int].plan == 1,
{
    let u = op_unit(j);
    lemma_op_pos(j);
    lemma_witness_op_event(j);
    lemma_witness_contract_copy(g1, p, u);
}

/// A staged entry is an upload from the host: one launch on a GPU, whose peer is the host, that
/// writes a buffer of the GPU.
pub proof fn lemma_log_staged_upload(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
        is_staged(j),
    ensures
        is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    let (d, b) = (wit_d(g1, p), BufferId(copy_lands(j)));
    lemma_op_tab(g1, p, j);
    lemma_op_event(g1, p, j);
    lemma_op_pos(j);
    lemma_witness_op_event(j);
    if j < 8 {
        lemma_load_moves(g1, p, j);
    } else {
        lemma_client_moves(g1, p, j);
    }
    lemma_home_frame(g1, p, run_shape(), wit_codec(), plan_at(j) as int, b);
    assert(cells_in(op_event(j).writes[0].write_units, b)) by {
        reveal(view_on);
        assert(op_event(j).writes[0].write_units[0].buffer == b);
    }
    reveal(is_upload);
}

/// Entry `j` of `dev`'s log, an `Op`, is right.
pub proof fn lemma_log_entry_right(g1: OperatorGraph, p: WeightCuts, j: nat, dev: DeviceId)
    requires
        j < 64,
        on_dev(j, dev),
    ensures
        is_event(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
        wit_d(g1, p).contracts.contains_key(
            plan_unit(
                wit_d(g1, p),
                wit_run().invocations[op_ref(wit_op(j)).step as int].plan,
                op_ref(wit_op(j)).unit as int,
            ).contract,
        ),
        parts(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(dev),
        calls_match_launches(wit_d(g1, p), wit_run(), op_ref(wit_op(j)), dev, part_sent(j, dev)),
        staged_of(j) is Some ==> is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    lemma_sub_event(g1, p, j);
    lemma_log_unit(g1, p, j);
    lemma_log_sents(g1, p, j, dev);
    if is_staged(j) {
        lemma_log_staged_upload(g1, p, j);
    }
}

/// **Every entry is right** (`submitted_launches_ok`): an `Op` names an event its device takes part
/// in, with the calls its part expects; only an upload is staged; there is no replay.
pub proof fn lemma_log_submitted(g1: OperatorGraph, p: WeightCuts)
    ensures
        submitted_launches_ok(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    assert forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && 0 <= n
            < r.logs[dev].len() implies match #[trigger] r.logs[dev][n] {
        Submission::Op { at, sent, staged, .. } => {
            &&& is_event(d, r, at)
            &&& d.contracts.contains_key(
                plan_unit(d, r.invocations[at.step as int].plan, at.unit as int).contract,
            )
            &&& parts(d, r, at).contains(dev)
            &&& calls_match_launches(d, r, at, dev, sent)
            &&& staged is Some ==> is_upload(d, r, at)
        },
        Submission::Replay { .. } => false,
        Submission::Saw { refs, .. } => forall|e: EventRef, e2: EventRef| #[trigger]
            refs.contains(e) && #[trigger] refs.contains(e2) ==> e.step == e2.step,
    } by {
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
        if n < 64 && on_dev(n as nat, dev) {
            lemma_log_entry_right(g1, p, n as nat, dev);
        }
    }
}

// ---------------------------------------------------------------- Uploads are staged
/// Event `j`'s contract event: its unit's contract, in its record's plan.
pub proof fn lemma_log_contract(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
    ensures
        event_of(wit_d(g1, p), wit_run(), op_ref(wit_op(j))) == wit_contract(
            if j < 8 {
                0
            } else {
                1
            },
            op_unit(j),
        ).events[op_local(j) as int],
{
    let q: nat = if j < 8 {
        0
    } else {
        1
    };
    lemma_witness_op_event(j);
    lemma_witness_contract_of(g1, p, q, op_unit(j));
}

/// Event `j` starts at state `j`, at its record's arguments.
pub proof fn lemma_log_start(j: nat)
    requires
        j < 64,
    ensures
        wit_run().invocations[op_record(j) as int].args == run_args(op_record(j)),
        wit_run().invocations[op_record(j) as int].units[op_unit(j) as int].events[op_local(
            j,
        ) as int].m0 == wit_mem(j),
{
    lemma_witness_op_event(j);
    lemma_op_pos(j);
    lemma_wit_run();
    lemma_witness_record(op_record(j), op_unit(j), op_local(j));
    assert(wit_run().invocations[op_record(j) as int] == wit_invocation(op_record(j)));
}

/// An event with several launches, or one that names no peer or runs on a host, is not an upload.
pub proof fn lemma_not_upload(d: Deployment, r: Run, e: EventRef)
    requires
        event_of(d, r, e).launches.len() != 1 || event_of(d, r, e).launches[0].peer is None
            || is_host(d.devices, event_of(d, r, e).launches[0].device),
    ensures
        !is_upload(d, r, e),
{
    reveal(is_upload);
}

/// A contract no event of which is an upload candidate: each has several launches, or its first
/// names no peer.
pub open spec fn never_uploads(k: KernelContract) -> bool {
    forall|l: int|
        0 <= l < k.events.len() ==> (#[trigger] k.events[l]).launches.len() != 1
            || k.events[l].launches[0].peer is None
}

/// A local kernel's one event runs its one launch.
pub proof fn lemma_local_never_uploads(l: Local)
    requires
        l.launch.peer is None,
    ensures
        never_uploads(local_contract(l)),
{
    reveal(local_contract);
    reveal(joint_contract);
}

/// The norms (units 12, 13) run one launch with no peer.
pub proof fn lemma_norm_never_uploads(r: nat)
    ensures
        never_uploads(local_contract(norm_local(r, wit_codec()))),
{
    lemma_local_never_uploads(norm_local(r, wit_codec()));
}

/// The parts (units 14, 15).
pub proof fn lemma_part_never_uploads(r: nat)
    ensures
        never_uploads(local_contract(part_local(r, wit_codec()))),
{
    reveal(part_local);
    lemma_local_never_uploads(part_local(r, wit_codec()));
}

/// The final norms (units 17, 18).
pub proof fn lemma_fnorm_never_uploads(r: nat)
    ensures
        never_uploads(local_contract(fnorm_local(r, wit_codec()))),
{
    lemma_fnorm_local(r, wit_codec());
    lemma_local_never_uploads(fnorm_local(r, wit_codec()));
}

/// The shares (units 19, 20).
pub proof fn lemma_share_never_uploads(r: nat)
    ensures
        never_uploads(local_contract(share_local(r, wit_codec()))),
{
    lemma_share_local(r, wit_codec());
    lemma_local_never_uploads(share_local(r, wit_codec()));
}

/// The all-reduce and the gather run two launches; the permutes and the sampler one launch with no
/// peer.
pub proof fn lemma_joints_never_uploads(q: nat)
    ensures
        never_uploads(reduce_contract(wit_codec())),
        never_uploads(gather_contract(wit_codec())),
        never_uploads(permute_contract(q, wit_codec())),
        never_uploads(sampler_contract(sample_codecs(wit_codec()))),
{
    let c = wit_codec();
    lemma_reduce_contract(c);
    lemma_gather_contract(c);
    lemma_permute_contract(q, c);
    lemma_sampler_contract(sample_codecs(c));
}

/// The serving plan's units 24 to 26 run the sampler, the token readback and the host's read of the
/// tokens.
pub proof fn lemma_witness_tail_contracts()
    ensures
        wit_contract(1, 24) == sampler_contract(sample_codecs(wit_codec())),
        wit_contract(1, 25) == copy_contract(readback_copy(wit_codec())),
        wit_contract(1, 26) == read_contract(wit_codec()),
{
    lemma_serve_units(wit_codec());
    lemma_split_contracts(wit_codec());
}

/// An event of a never_uploads contract is not an upload.
pub proof fn lemma_never_uploading_event(d: Deployment, r: Run, e: EventRef, k: KernelContract)
    requires
        never_uploads(k),
        0 <= e.local < k.events.len(),
        event_of(d, r, e) == k.events[e.local as int],
    ensures
        !is_upload(d, r, e),
{
    assert(k.events[e.local as int].launches.len() != 1
        || k.events[e.local as int].launches[0].peer is None);
    lemma_not_upload(d, r, e);
}

/// Units 12 to 23 of the serving plan are never_uploads.
pub proof fn lemma_body_unit_never_uploads(g1: OperatorGraph, p: WeightCuts, u: nat)
    requires
        12 <= u < 24,
    ensures
        never_uploads(contract_of(wit_d(g1, p), 1, u as int)),
{
    lemma_witness_contract_body(g1, p, u);
    if u < 14 {
        lemma_norm_never_uploads((u - 12) as nat);
    } else if u < 16 {
        lemma_part_never_uploads((u - 14) as nat);
    } else if u == 16 {
        lemma_joints_never_uploads(0);
    } else if u < 19 {
        lemma_fnorm_never_uploads((u - 17) as nat);
    } else if u < 21 {
        lemma_share_never_uploads((u - 19) as nat);
    } else {
        lemma_joints_never_uploads(((u - 22) as nat) % 2);
    }
}

/// The body and head units, and the sampler, are not uploads: their launches name no peer, or there
/// are two.
pub proof fn lemma_log_body_not_upload(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        12 <= op_unit(j) <= 24,
    ensures
        !is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let u = op_unit(j);
    lemma_op_pos(j);
    lemma_log_contract(g1, p, j);
    lemma_witness_contract_events(g1, p, j);
    lemma_witness_contract_of(g1, p, 1, u);
    if u < 24 {
        lemma_body_unit_never_uploads(g1, p, u);
    } else {
        lemma_witness_tail_contracts();
        lemma_joints_never_uploads(0);
    }
    lemma_never_uploading_event(d, r, op_ref(wit_op(j)), wit_contract(1, u));
}

/// A copy launched on a host is not an upload.
pub proof fn lemma_host_copy_not_upload(d: Deployment, r: Run, e: EventRef, c: crate::copy::Copy)
    requires
        event_of(d, r, e) == copy_contract(c).events[0],
        is_host(d.devices, c.launch.device),
    ensures
        !is_upload(d, r, e),
{
    reveal(copy_contract);
    lemma_not_upload(d, r, e);
}

/// The host's inbox copies are not uploads: they run on the host.
pub proof fn lemma_log_inbox_not_upload(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        op_unit(j) < 12,
        host_place(op_unit(j) as int),
    ensures
        !is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let u = op_unit(j);
    let (v, rr) = (u / 4, u % 2);
    lemma_op_pos(j);
    lemma_log_contract(g1, p, j);
    lemma_witness_contract_copy(g1, p, u);
    lemma_witness_contract_of(g1, p, 1, u);
    let c = inbox_copy(feed(client_of(v), 0, run_codecs()), rr);
    assert(is_host(d.devices, DeviceId(2)));
    lemma_host_copy_not_upload(d, r, op_ref(wit_op(j)), c);
}

/// The readback's one write view is the host's token table.
pub proof fn lemma_readback_writes(w: int, b: BufferId)
    requires
        0 <= w < copy_contract(readback_copy(wit_codec())).events[0].writes.len(),
        cells_in(copy_contract(readback_copy(wit_codec())).events[0].writes[w].write_units, b),
    ensures
        b == b_readback(),
{
    reveal(copy_contract);
    lemma_block_view(word_of(b_readback()));
}

/// The token readback is not an upload: it writes only the host's token buffer.
pub proof fn lemma_log_readback_not_upload(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        op_unit(j) == 25,
    ensures
        !is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    let (d, r, c) = (wit_d(g1, p), wit_run(), wit_codec());
    let k = copy_contract(readback_copy(c));
    lemma_op_pos(j);
    lemma_witness_op_event(j);
    lemma_log_contract(g1, p, j);
    lemma_witness_tail_contracts();
    lemma_home_frame(g1, p, run_shape(), c, 1, b_readback());
    assert(is_host(d.devices, crate::deploy::buffer_device(b_readback().0)));
    let ev = event_of(d, r, op_ref(wit_op(j)));
    assert(ev == k.events[0]);
    assert(r.invocations[op_record(j) as int].plan == 1);
    reveal(is_upload);
    assert forall|w: int, b: BufferId|
        0 <= w < ev.writes.len() && #[trigger] cells_in(
            ev.writes[w].write_units,
            b,
        ) implies is_host(
        d.devices,
        coral_spec::execution::plan_verifier::buffer_device(
            d.plans[r.invocations[op_record(j) as int].plan as int].frame,
            b,
        ),
    ) by {
        lemma_readback_writes(w, b);
    }
}

/// The reading host thread's read of the tokens (unit 26) is not an upload: it runs on a host.
pub proof fn lemma_log_read_not_upload(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        op_unit(j) == 26,
    ensures
        !is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    let (d, r, c) = (wit_d(g1, p), wit_run(), wit_codec());
    lemma_op_pos(j);
    lemma_log_contract(g1, p, j);
    lemma_witness_tail_contracts();
    assert(is_host(d.devices, DeviceId(3)));
    lemma_not_upload(d, r, op_ref(wit_op(j)));
}

/// A serving record's event that is not a staged rank copy is not an upload.
pub proof fn lemma_log_not_upload(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        8 <= j < 64,
        !is_staged(j),
    ensures
        !is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
{
    lemma_op_pos(j);
    let u = op_unit(j);
    if u < 12 {
        lemma_log_inbox_not_upload(g1, p, j);
    } else if u < 25 {
        lemma_log_body_not_upload(g1, p, j);
    } else if u == 25 {
        lemma_log_readback_not_upload(g1, p, j);
    } else {
        lemma_log_read_not_upload(g1, p, j);
    }
}

/// Only a staged copy is an upload.
pub proof fn lemma_log_upload_staged(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
        is_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j))),
    ensures
        is_staged(j),
{
    if j >= 8 && !is_staged(j) {
        lemma_log_not_upload(g1, p, j);
    } else if !is_staged(j) {
        lemma_op_tab(g1, p, j);
        lemma_op_event(g1, p, j);
        lemma_op_pos(j);
        lemma_not_upload(wit_d(g1, p), wit_run(), op_ref(wit_op(j)));
    }
}

/// A load copy writes exactly the slice that it lands in: the run's stores are inside what the
/// contract writes, and that is inside the slice.
proof fn lemma_log_load_bytes(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 8,
        is_staged(j),
    ensures
        event_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))) == buf_bytes(copy_lands(j)),
{
    let (d, r, e, k) = (wit_d(g1, p), wit_run(), op_ref(wit_op(j)), copy_lands(j));
    lemma_wit_run();
    lemma_op_pos(j);
    lemma_op_event(g1, p, j);
    lemma_witness_op_event(j);
    lemma_load_moves(g1, p, j);
    lemma_witness_all_meet(g1, p);
    lemma_home_frame(g1, p, run_shape(), wit_codec(), 0, BufferId(k));
    lemma_run_place(g1, p, 0, BufferId(k));
    lemma_witness_record(0, op_unit(j), 0);
    assert(r.invocations[0] == wit_invocation(0));
    let ev = r.invocations[0].units[op_unit(j) as int];
    assert(meets(contract_of(d, 0, op_unit(j) as int), wit_sem(), ev));
    lemma_witness_contract_events(g1, p, j);
    lemma_witness_contract_of(g1, p, 0, op_unit(j));
    assert(event_ok(contract_of(d, 0, op_unit(j) as int).events[0], ev.args, ev.events[0]));
    assert(ints_hold(op_event(j).int_pre, ev.events[0].m0, ev.args));
    reveal(event_write_bytes);
    assert forall|x: Addr| #[trigger]
        event_write_bytes(d, r, e).contains(x) <==> buf_bytes(k).contains(x) by {
        if in_buf(x, k) {
            assert(writes_at(j, k));
            assert(wit_stores(j).contains(x));
        }
        if event_write_bytes(d, r, e).contains(x) {
            lemma_log_load_inside(g1, p, j, x);
        }
    }
    assert(event_write_bytes(d, r, e) =~= buf_bytes(k));
}

/// What a load copy's contract writes lies in the slice.
proof fn lemma_log_load_inside(g1: OperatorGraph, p: WeightCuts, j: nat, x: Addr)
    requires
        j < 8,
        is_staged(j),
        event_write_bytes(wit_d(g1, p), wit_run(), op_ref(wit_op(j))).contains(x),
    ensures
        in_buf(x, copy_lands(j)),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    lemma_op_pos(j);
    lemma_op_event(g1, p, j);
    lemma_op_placed(g1, p, j);
    lemma_witness_op_event(j);
    assert(r.invocations[0] == wit_invocation(0));
    reveal(event_write_bytes);
    let u = op_unit(j) as int;
    lemma_unit_writes(d, 0, u, 0, run_args(0), r.invocations[0].units[u].events[0].m0, x);
    let b = choose|b: nat|
        writes_buf(0, u, 0, b) && #[trigger] buffer_bytes(
            run_args(0),
            d.plans[0].frame,
            BufferId(b),
        ).contains(x);
    assert(b == copy_lands(j));
    lemma_home_frame(g1, p, run_shape(), wit_codec(), 0, BufferId(b));
    lemma_run_place(g1, p, 0, BufferId(b));
    lemma_written_slot(0, b);
}

/// The bytes of buffer `k`'s run region are a byte range at its address.
pub proof fn lemma_buf_range(k: nat, x: Addr)
    requires
        is_witness_buffer(k),
    ensures
        byte_range(run_addr(k), run_size(k) as nat).contains(x) <==> in_buf(x, k),
{
}

/// An event with one write view, whose bytes at the event's start memory and arguments are buffer
/// `kk`'s, writes buffer `kk`'s bytes.
pub proof fn lemma_write_bytes_of(d: Deployment, r: Run, e: EventRef, w0: View, kk: nat)
    requires
        event_of(d, r, e).writes == seq![w0],
        forall|x: Addr| #[trigger]
            view_write_bytes(
                r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
                r.invocations[e.step as int].args,
                w0,
            ).contains(x) <==> in_buf(x, kk),
    ensures
        event_write_bytes(d, r, e) == buf_bytes(kk),
{
    reveal(event_write_bytes);
    assert forall|x: Addr| #[trigger]
        event_write_bytes(d, r, e).contains(x) <==> buf_bytes(kk).contains(x) by {
        let (m, args) = (
            r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
            r.invocations[e.step as int].args,
        );
        if in_buf(x, kk) {
            assert(view_write_bytes(m, args, event_of(d, r, e).writes[0]).contains(x));
        }
    }
    assert(event_write_bytes(d, r, e) =~= buf_bytes(kk));
}

/// A fact copy's one event writes its destination view.
pub proof fn lemma_fact_copy_writes(c: crate::copy::Copy, fc: Seq<MemAssert>)
    ensures
        fact_copy(c, fc).events[0].writes == seq![c.write],
{
    lemma_fact_copy(c, fc);
}

/// A staged rank copy's staged bytes are exactly the bytes its write view covers.
pub proof fn lemma_log_staged_bytes(g1: OperatorGraph, p: WeightCuts, j: nat)
    requires
        j < 64,
        is_staged(j),
    ensures
        staged_of(j) is Some,
        staged_of(j).unwrap().bytes.dom() == event_write_bytes(
            wit_d(g1, p),
            wit_run(),
            op_ref(wit_op(j)),
        ),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    if j < 8 {
        lemma_log_load_bytes(g1, p, j);
        assert(staged_of(j).unwrap().bytes.dom() =~= buf_bytes(copy_lands(j)));
    } else {
        let k = op_record(j);
        let u = op_unit(j);
        let (v, rr) = (u / 4, u % 2);
        let c = stage_copy(feed(client_of(v), 0, run_codecs()), rr);
        let fc = feed_facts(client_of(v), b_rank(client_of(v), rr));
        lemma_op_pos(j);
        lemma_log_stage_event(g1, p, j);
        lemma_log_start(j);
        lemma_fact_copy_writes(c, fc);
        assert(op_place(j) == u);
        let b = b_rank(client_of(v), rr);
        assert(b.0 == landing(v, rr) && on_way(v, b));
        lemma_way_block(k, v, b);
        lemma_run_block(k, wit_mem(j), whole_of(b, feed_bytes(client_of(v))), landing(v, rr));
        lemma_write_bytes_of(d, r, op_ref(wit_op(j)), c.write, landing(v, rr));
        assert(staged_of(j).unwrap().bytes.dom() =~= buf_bytes(landing(v, rr)));
    }
}

/// **Every upload is staged, and every staged entry stages exactly the copy's write range**
/// (`uploads_staged`).
pub proof fn lemma_log_uploads(g1: OperatorGraph, p: WeightCuts)
    ensures
        uploads_staged(wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_wit_run();
    reveal(uploads_staged);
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
        lemma_dev_log(dev, 0);
        lemma_dev_log(dev, n as nat);
        let j = n as nat;
        if j < 64 && on_dev(j, dev) {
            lemma_op_pos(j);
            if is_staged(j) {
                lemma_log_staged_bytes(g1, p, j);
            } else if is_upload(d, r, op_ref(wit_op(j))) {
                lemma_log_upload_staged(g1, p, j);
            }
        }
    }
}

} // verus!
