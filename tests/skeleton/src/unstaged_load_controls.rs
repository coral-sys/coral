//! **A weight load that is not staged, with a false integer fact after it, is refused, and must
//! be.** Record 0 is one upload: GPU 1 copies four bytes from the host's slot, and its contract
//! says that the word they make is 0. The slot holds another word. The vendor copied it rightly, so
//! the fact is false.
//!
//! The run is given twice. Staged (`staged == true`), it keeps every duty of the device rows, and
//! the false fact is the engine's to refuse (`op_engine_built`). Not staged, it keeps every duty
//! but `uploads_staged`, and what `device_safe` says under them is false of it. So without that
//! rule for record 0 the trusted row would be false.
//!
//! The copy, the slot and the target are those of `race_controls`.
#[cfg(verus_keep_ghost)]
use crate::no_kept_uploads::lemma_first_written_kept;
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::race_controls::*;
#[cfg(verus_keep_ghost)]
use crate::run_prefix_controls::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
#[cfg(verus_keep_ghost)]
use crate::vendor_assumption_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::lone_controls::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The plan and the run
/// The target's one word.
spec fn load_word() -> Word {
    Word { buffer: BufferId(0), index: ex_linear(0), kind: WordKind::U32 }
}

/// The fact after the copy: minus that word is not negative, so the word is 0.
spec fn load_fact() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: Affine { linear: ex_linear(0), words: seq![(-1int, load_word())] },
    }
}

/// The copy's event: the upload of `race_controls`, with that fact after it.
spec fn load_event() -> AtomicEvent {
    AtomicEvent { int_post: seq![load_fact()], ..race_contract(1).events[0] }
}

/// The contract of that one event.
spec fn load_contract() -> KernelContract {
    KernelContract { events: seq![load_event()], ..race_contract(1) }
}

/// One plan of that one unit, on a host, a GPU and a second host row. Opaque: read through
/// `lemma_load_plan`.
#[verifier::opaque]
spec fn load_deployment() -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 == 0, |c: ContractId| load_contract()),
        plans: seq![race_plan(0)],
        devices: seq![
            ex_device(DeviceKind::Host, 0),
            ex_device(DeviceKind::Device { backend: seq!['g'] }, 0),
            ex_device(DeviceKind::Host, 1),
        ],
        ..cut_deployment()
    }
}

/// Memory before the copy: every byte is 1.
spec fn load_mem() -> Mem {
    Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| 1u8) }
}

/// What the copy did: it read the slot and stored its bytes in the target.
spec fn load_did() -> EventExecution {
    EventExecution {
        m0: load_mem(),
        m1: load_mem(),
        loads: byte_range(cut_base(1), 4),
        stores: byte_range(cut_base(0), 4),
    }
}

/// The bytes the entry says were staged: the slot's, or none.
spec fn load_bytes(staged: bool) -> Option<Mem> {
    if staged {
        Some(race_staged())
    } else {
        None
    }
}

/// The run: record 0 alone, whose one call is that copy, finished. Opaque: read through
/// `lemma_load_run`.
#[verifier::opaque]
spec fn load_run(staged: bool) -> Run {
    Run {
        invocations: seq![race_invocation(0, load_did())],
        trace: DeviceTrace {
            mem0: load_mem(),
            ops: seq![
                DeviceOp {
                    sent: IMap::empty().insert(0, race_call(1)),
                    staged: load_bytes(staged),
                    ..ran(0, load_did())
                },
            ],
        },
        given: cut_given(),
        ..run_of(
            IMap::empty().insert(
                dev(1),
                seq![
                    Submission::Op {
                        at: at(0, 0),
                        num: 3,
                        stream: 0,
                        sent: seq![race_call(1)],
                        staged: load_bytes(staged),
                        waits: ISet::empty(),
                        known: ISet::empty(),
                    },
                ],
            ),
        )
    }
}

/// What the plan is.
proof fn lemma_load_plan()
    ensures
        ({
            let d = load_deployment();
            &&& d.plans == seq![race_plan(0)] && d.devices.len() == 3
            &&& contract_of(d, 0, 0) == load_contract()
            &&& forall|c: ContractId| #[trigger] d.contracts.contains_key(c) <==> c == ContractId(0)
            &&& d.contracts[ContractId(0)] == load_contract()
            &&& is_host(d.devices, dev(0)) && !is_host(d.devices, dev(1)) && is_host(
                d.devices,
                dev(2),
            )
        }),
{
    reveal(load_deployment);
    assert(load_deployment().contracts.contains_key(ContractId(0)));
}

/// What the record, the trace and the one log hold; the log's one entry waits for nothing and held
/// no token.
proof fn lemma_load_run(staged: bool)
    ensures
        ({
            let r = load_run(staged);
            &&& r.invocations == seq![race_invocation(0, load_did())]
            &&& r.trace.ops.len() == 1 && op_ref(r.trace.ops[0]) == at(0, 0) && finished(
                r.trace.ops[0],
            )
            &&& r.trace.ops[0].event == load_did() && r.trace.ops[0].staged == load_bytes(staged)
                && r.trace.ops[0].plan == 0
            &&& r.given == cut_given()
            &&& forall|x: DeviceId| #[trigger] r.logs.contains_key(x) <==> x == dev(1)
            &&& r.logs[dev(1)].len() == 1 && (r.logs[dev(1)][0] matches Submission::Op {
                at: e,
                stream,
                sent,
                staged: b,
                waits,
                known,
                ..
            } && e == at(0, 0) && stream == 0 && sent == seq![race_call(1)] && b == load_bytes(
                staged,
            ) && waits == ISet::<Wait>::empty() && known == ISet::<Know>::empty())
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> x == dev(1) && n == 0 && e == at(0, 0)
            &&& forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k)
        }),
{
    reveal(load_run);
    reveal(entry_has);
}

/// The run's one occurrence is the copy, on GPU 1, and its entry holds the expected call.
proof fn lemma_load_event(staged: bool)
    ensures
        ({
            let (d, r) = (load_deployment(), load_run(staged));
            &&& forall|e: EventRef| #[trigger] is_event(d, r, e) <==> e == at(0, 0)
            &&& event_of(d, r, at(0, 0)) == load_event()
            &&& parts(d, r, at(0, 0)) == only(dev(1))
            &&& calls_match_launches(d, r, at(0, 0), dev(1), seq![race_call(1)])
        }),
{
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_load_plan();
    lemma_load_run(staged);
    lemma_race_alone(1);
    let (d, r) = (load_deployment(), load_run(staged));
    lemma_race_words(1, r.invocations[0].units[0].events[0].m0);
    let ls = event_of(d, r, at(0, 0)).launches;
    assert(ls == seq![race_launch(1)] && ls[0] == race_launch(1));
    assert(sent_matches(d, r, at(0, 0), 0, race_call(1)));
    assert(launched_on(event_of(d, r, at(0, 0)), dev(1)));
    assert(parts(d, r, at(0, 0)) =~= only(dev(1)));
}

// ---------------------------------------------------------------- The rules
/// The copy is an upload that writes the target's four bytes.
proof fn lemma_load_upload(staged: bool)
    ensures
        is_upload(load_deployment(), load_run(staged), at(0, 0)),
        event_write_bytes(load_deployment(), load_run(staged), at(0, 0)) == byte_range(
            cut_base(0),
            4,
        ),
{
    let (d, r) = (load_deployment(), load_run(staged));
    lemma_load_plan();
    lemma_load_run(staged);
    lemma_load_event(staged);
    lemma_race_write_view(1);
    let e = load_event();
    assert(e.launches[0] == race_launch(1) && e.writes == race_contract(1).events[0].writes);
    assert(is_upload(d, r, at(0, 0))) by {
        reveal(is_upload);
        assert(cells_in(event_of(d, r, at(0, 0)).writes[0].write_units, BufferId(0)));
    }
    let m = r.invocations[0].units[0].events[0].m0;
    lemma_race_target(1, m);
    reveal(event_write_bytes);
    assert(event_write_bytes(d, r, at(0, 0)) =~= views_write_bytes(m, cut_args(), e.writes));
}

/// One plan of one unit, and one entry that waits for nothing.
proof fn lemma_load_quiet(staged: bool)
    ensures
        lone_plans(load_deployment()) && quiet_logs(load_run(staged)),
        op_in_plan(load_deployment(), load_run(staged).trace.ops[0]),
{
    reveal(lone_plans);
    reveal(quiet_logs);
    lemma_load_plan();
    lemma_load_run(staged);
    assert(load_deployment().plans[0] == race_plan(0));
    assert(op_ref(load_run(staged).trace.ops[0]) == at(0, 0));
}

/// One event, one part, one entry: its call is the contract's, no collective's, and the one op of
/// the trace.
proof fn lemma_load_entries(staged: bool)
    ensures
        ({
            let (d, r) = (load_deployment(), load_run(staged));
            submitted_launches_ok(d, r) && comm_ordered(d, r) && ops_name_events(r)
        }),
{
    let (d, r) = (load_deployment(), load_run(staged));
    lemma_load_plan();
    lemma_load_run(staged);
    lemma_load_event(staged);
    lemma_load_upload(staged);
    assert(submitted_launches_ok(d, r));
    assert(comm_ordered(d, r)) by {
        reveal(comm_ordered);
        assert(event_of(d, r, at(0, 0)).launches == seq![race_launch(1)]);
    }
    reveal(ops_name_events);
}

/// The rules about slots and the host's work, and no part is early.
proof fn lemma_load_order(staged: bool)
    ensures
        ({
            let (d, r) = (load_deployment(), load_run(staged));
            &&& slots_kept(d, r) && host_order_ok(d, r) && host_waits_ran(d, r)
                && host_parts_logged(d, r)
            &&& early_parts_apart(d, r)
        }),
{
    let (d, r) = (load_deployment(), load_run(staged));
    lemma_load_plan();
    lemma_load_run(staged);
    lemma_load_event(staged);
    assert(slots_kept(d, r)) by {
        reveal(slots_kept);
    }
    reveal(host_order_ok);
    reveal(knew_done);
    reveal(host_waits_ran);
    reveal(host_parts_logged);
    assert(early_parts_apart(d, r)) by {
        reveal(early_parts_apart);
        reveal(part_logged);
        reveal(op_present);
        assert(op_present(r, at(0, 0)));
    }
}

// ---------------------------------------------------------------- The plan is sound
/// Which buffers the copy uses: the target and the slot. Its fact reads the target.
proof fn lemma_load_touches(x: BufferId)
    ensures
        event_touches(load_event(), x) <==> x == BufferId(0) || x == BufferId(1),
        event_states(load_event(), x) ==> x == BufferId(0),
        unit_touches(load_contract(), x) <==> x == BufferId(0) || x == BufferId(1),
{
    lemma_race_touches(1, x);
    let (e, e0) = (load_event(), race_contract(1).events[0]);
    assert(e.reads == e0.reads && e.writes == e0.writes);
    assert(event_touches(e, x) == event_touches(e0, x));
    assert(event_states(e, x) ==> x == BufferId(0)) by {
        reveal(event_states);
        reveal(fact_loads);
        if event_states(e, x) {
            assert(e.int_post[0] == load_fact());
        }
    }
    reveal(unit_touches);
    assert(load_contract().events[0] == e);
}

/// The launch is handed both buffers, each on its GPU or its peer.
proof fn lemma_load_launch_fits()
    ensures
        event_launches_ok(load_deployment().devices, cut_frame(), load_event()),
        event_on_devices(cut_frame(), load_event()),
{
    lemma_load_plan();
    let (f, e) = (cut_frame(), load_event());
    let l = e.launches[0];
    assert(l == race_launch(1) && l.device == dev(1));
    assert(buffer_device(f, BufferId(0)) == dev(1) && buffer_device(f, BufferId(1)) == dev(2));
    lemma_load_touches(BufferId(0));
    lemma_load_touches(BufferId(1));
    assert(launched_on(e, dev(1)));
    assert forall|x: BufferId| #[trigger] event_touches(e, x) implies slot_names(e, f, x)
        && may_touch(e, buffer_device(f, x)) by {
        reveal(slot_names);
        lemma_load_touches(x);
        let s = if x == BufferId(0) {
            1int
        } else {
            0int
        };
        assert(l.slots[s] is Ptr && reaches(l, buffer_device(f, x)));
    }
    lemma_touch_accesses(e, BufferId(0));
    lemma_touch_accesses(e, BufferId(1));
    assert forall|x: BufferId| #[trigger] event_states(e, x) implies f.buffers.contains_key(x)
        && may_touch(e, buffer_device(f, x)) by {
        lemma_load_touches(x);
        assert(event_touches(e, BufferId(0)));
    }
    reveal(event_launches_ok);
    reveal(launches_span_devices);
    reveal(launch_terms_static);
}

/// The copy's accesses are in the frame: they are those of plan 1 of `race_controls`.
proof fn lemma_load_in_frame(args: Args, m: Mem)
    requires
        args_ok(load_deployment(), 0, args),
    ensures
        event_within_buffers(load_deployment(), 0, 0, 0, args, m),
{
    let (d, rd) = (load_deployment(), race_deployment());
    lemma_load_plan();
    lemma_race_plans();
    assert(d.plans[0].frame == cut_frame() && rd.plans[1] == race_plan(1));
    assert(args_ok(rd, 1, args));
    lemma_race_in_frame(1, args, m);
    assert(frame_bytes(d, 0, args) == frame_bytes(rd, 1, args));
    assert(contract_of(d, 0, 0).events[0] == load_event());
}

/// So the plan is sound.
proof fn lemma_load_seal()
    ensures
        seal_physical(load_deployment()),
{
    let d = load_deployment();
    lemma_load_plan();
    lemma_load_quiet(true);
    lemma_load_launch_fits();
    assert(d.plans[0] == race_plan(0));
    assert(devices_ok(d)) by {
        reveal(load_deployment);
        reveal(devices_ok);
        assert(d.devices[0].kind is Host);
        assert(load_event().launches[0] == race_launch(1));
    }
    assert(joints_plain(d)) by {
        reveal(joints_plain);
        assert(load_event().launches.len() == 1);
    }
    assert(collectives_call_every_device(d)) by {
        assert(load_event().launches.len() == 1 && load_event().launches[0] == race_launch(1));
        lemma_lone_launch(load_event());
        lemma_comms_whole(d, ISet::empty());
    }
    assert(events_touch_own_devices(d)) by {
        assert forall|q: int, u: int, j: int|
            0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
                d,
                q as nat,
                u,
            ).events.len() implies event_on_devices(
            d.plans[q].frame,
            #[trigger] contract_of(d, q as nat, u).events[j],
        ) && event_launches_ok(
            d.devices,
            d.plans[q].frame,
            contract_of(d, q as nat, u).events[j],
        ) by {
            assert(q == 0 && u == 0 && j == 0);
        }
    }
    assert forall|q: nat, args: Args, m: Mem|
        q < d.plans.len() && args_ok(d, q, args) implies #[trigger] event_within_buffers(
        d,
        q,
        0,
        0,
        args,
        m,
    ) by {
        lemma_load_in_frame(args, m);
    }
    lemma_lone_sealed(d);
}

/// The record's arguments fit, over memory that the run was given.
proof fn lemma_load_args(staged: bool)
    ensures
        invocations_args_ok(load_deployment(), load_run(staged)),
{
    let (d, r) = (load_deployment(), load_run(staged));
    lemma_load_plan();
    lemma_load_run(staged);
    lemma_race_args_fit();
    lemma_cut_buffer(cut_args(), 0);
    lemma_cut_buffer(cut_args(), 1);
    assert(d.plans[0] == race_plan(0));
    assert(writes_apart(d, 0, cut_args())) by {
        assert forall|b: BufferId| #[trigger] unit_touches(load_contract(), b) implies b.0 < 2 by {
            lemma_load_touches(b);
        }
        assert forall|b: BufferId| #[trigger] events_write(load_contract(), b) implies b
            == BufferId(0) by {
            assert(load_contract().events[0].writes[0] == ex_view(0, true));
        }
        reveal(writes_apart);
    }
    assert(args_ok(cut_deployment(), 0, cut_args()) ==> args_ok(d, 0, cut_args()));
    assert(invocation_args_ok(d, r.invocations[0]));
    assert(over_cut_frame(d, r));
    lemma_frame_addresses(d, r);
    lemma_frame_given(d, r);
}

/// The rules of what was handed over before a call, but for `uploads_staged`.
proof fn lemma_load_prefix(staged: bool)
    ensures
        uploads_staged(load_deployment(), load_run(staged)) ==> submission_prefix_rules(
            load_deployment(),
            load_run(staged),
        ),
{
    let (d, r) = (load_deployment(), load_run(staged));
    lemma_load_run(staged);
    lemma_load_plan();
    lemma_load_entries(staged);
    lemma_load_order(staged);
    lemma_load_quiet(staged);
    lemma_quiet_rules(d, r);
    lemma_first_written_kept(d, r);
    assert(uploads_staged(d, r) ==> submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
}

/// One call has no other to be apart from.
proof fn lemma_load_apart(staged: bool)
    ensures
        contracts_apart(load_deployment(), past_run(load_deployment(), load_run(staged))),
{
    lemma_load_run(staged);
    lemma_load_plan();
    reveal(contracts_apart);
}

/// **Every duty of the device rows but `uploads_staged` holds of both runs.** That the list is
/// whole shows in `example_load_staged`, where it gives `engine_duties`.
proof fn lemma_load_duties(staged: bool)
    ensures
        ({
            let (d, r) = (load_deployment(), load_run(staged));
            &&& uploads_staged(d, r) ==> submission_prefix_rules(d, r)
            &&& invocations_args_ok(d, r) && seal_physical(d) && contracts_apart(d, past_run(d, r))
                && collective_facts_hold(d, r)
        }),
{
    lemma_load_seal();
    lemma_load_args(staged);
    lemma_param_facts(load_deployment(), load_run(staged));
    lemma_load_prefix(staged);
    lemma_load_apart(staged);
}

// ---------------------------------------------------------------- The fact, and the two runs
/// Whatever was in memory before, the target holds the slot's four bytes after the copy, so the
/// fact is false.
proof fn lemma_load_fact_false(m: Mem)
    ensures
        !ints_hold(load_event().int_post, apply(m, load_did()), cut_args()),
{
    let (m1, args, pt, base) = (apply(m, load_did()), cut_args(), Seq::<int>::empty(), cut_base(0));
    let w = load_word();
    let bs = Seq::new(4, |k: int| m1.bytes[addr_plus(base, k)]);
    assert(eval_linear(args, pt, ex_linear(0)) == Some(0int));
    assert(word_addr(args, pt, w) == Some(addr_plus(base, 0)));
    assert(addr_plus(base, 0) == base);
    assert forall|k: int| 0 <= k < 4 implies m1.bytes.contains_key(#[trigger] addr_plus(base, k))
        && m1.bytes[addr_plus(base, k)] == 1u8 by {
        assert(byte_range(base, 4).contains(addr_plus(base, k)));
    }
    assert(read_bytes(m1, base, 4) == Some(bs));
    assert(bs[0] == 1u8 && bs[1] == 1u8 && bs[2] == 1u8 && bs[3] == 1u8);
    assert(word_value(m1, args, pt, w) == Some(le_u32(bs)) && le_u32(bs) > 0);
    let c = Affine { linear: ex_linear(0), words: seq![(-1int, w)] };
    reveal_with_fuel(sum_words, 2);
    assert(c.words[0] == (-1int, w));
    assert(eval_affine(m1, args, pt, c) == Some(-le_u32(bs)));
    let f = load_fact();
    assert(f->AllHold_conclusion == c);
    assert(in_box(args, pt, f->AllHold_rank, f->AllHold_bounds));
    assert(guards_hold(m1, args, pt, f->AllHold_guards));
    assert(!holds(no_codecs(), m1, args, IMap::empty(), f, IMap::empty())) by {
        if holds(no_codecs(), m1, args, IMap::empty(), f, IMap::empty()) {
            assert(eval_affine(m1, args, pt, f->AllHold_conclusion)->Some_0 >= 0);
        }
    }
    assert(load_event().int_post.len() == 1 && load_event().int_post[0] == load_fact());
}

/// The staged run keeps every duty: the rules are not at fault, and the false fact is the engine's
/// to refuse.
proof fn example_load_staged()
    ensures
        engine_duties(load_deployment(), load_run(true)),
        op_engine_built(load_deployment(), load_run(true).trace.ops[0]),
{
    let (d, r) = (load_deployment(), load_run(true));
    lemma_load_duties(true);
    lemma_load_run(true);
    lemma_one_stream(d, r, 0);
    lemma_load_event(true);
    lemma_load_upload(true);
    assert(uploads_staged(d, r)) by {
        reveal(uploads_staged);
        assert(race_staged().bytes.dom() =~= byte_range(cut_base(0), 4));
    }
}

/// **The unstaged load of record 0 is refused, and `device_safe` needs it to be.** `uploads_staged`
/// is false. Every other duty holds (`lemma_load_duties`), no call before the end had a false fact,
/// the copy ended, and it is not in its contract: what `device_safe` would say of this run is
/// false.
proof fn control_load_not_staged()
    ensures
        ({
            let (d, r) = (load_deployment(), load_run(false));
            &&& !uploads_staged(d, r) && !submission_prefix_rules(d, r)
            &&& invocations_args_ok(d, r) && seal_physical(d) && contracts_apart(d, past_run(d, r))
                && collective_facts_hold(d, r)
            &&& part_before(d, r, 0, dev(1), 1) && !op_engine_built(d, r.trace.ops[0])
                && entry_facts_hold_below(d, past_run(d, r), 1)
            &&& !op_event_ok(d, part_run(d, past_run(d, r), 0, dev(1)), 0)
        }),
{
    let (d, r) = (load_deployment(), load_run(false));
    lemma_load_duties(false);
    lemma_load_run(false);
    lemma_load_plan();
    lemma_load_event(false);
    lemma_load_upload(false);
    assert(!uploads_staged(d, r)) by {
        reveal(uploads_staged);
        assert(r.logs[dev(1)][0] is Op);
    }
    assert(!submission_prefix_rules(d, r)) by {
        reveal(submission_prefix_rules);
    }
    assert(d.plans[0] == race_plan(0) && load_event().launches[0] == race_launch(1));
    assert(entry_facts_hold_below(d, past_run(d, r), 1)) by {
        reveal(entry_facts_hold_below);
    }
    lemma_load_fact_false(past_mem(d, r, 0));
}

} // verus!
