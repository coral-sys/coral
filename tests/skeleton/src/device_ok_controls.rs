//! Controls for `device_ok` per unit and for the order of named padding steps: a unit whose own op
//! loaded other bytes than its record holds, or whose record shows other stores, gets no promise
//! while the other unit keeps its promise; a record may name a padding step below the next record's
//! steps, never above them.
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- device_ok per unit
/// Memory holding byte value `v` at address 0 of device 1.
spec fn dk_mem(v: u8) -> Mem {
    Mem { bytes: IMap::empty().insert(dk_addr(), v) }
}

/// The one address used.
spec fn dk_addr() -> Addr {
    Addr { device: DeviceId(1), offset: 0 }
}

/// An event that loads the one address, starting at `m0`, and stores `stores`.
spec fn dk_event(m0: Mem, stores: ISet<Addr>) -> EventExecution {
    EventExecution { m0, m1: m0, loads: ISet::empty().insert(dk_addr()), stores }
}

/// The op of unit `u` of record 0, finished, with this event.
spec fn dk_op(u: nat, event: EventExecution) -> DeviceOp {
    DeviceOp {
        step: 0,
        plan: 0,
        unit: u,
        local: 0,
        sent: IMap::empty(),
        staged: None,
        event,
        unfinished: ISet::empty(),
    }
}

/// One record of two units whose events start at byte 5 and store nothing. Unit 0's trace op saw
/// byte `seen0` and stored `stores0`; unit 1's trace op is what its record says.
spec fn dk_run(seen0: u8, stores0: ISet<Addr>) -> Run {
    let ev = dk_event(dk_mem(5), ISet::empty());
    let unit = UnitEvent { args: arbitrary(), events: seq![ev], body_values: IMap::empty() };
    let rec = PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: arbitrary(),
        names: IMap::empty(),
        units: seq![unit, unit],
    };
    Run {
        invocations: seq![rec],
        trace: DeviceTrace {
            mem0: dk_mem(5),
            ops: seq![dk_op(0, dk_event(dk_mem(seen0), stores0)), dk_op(1, ev)],
        },
        ..arbitrary()
    }
}

/// A unit whose op loaded byte 6 where its record holds 5 gets no promise from `device_ok`; the
/// other unit, whose op agrees, keeps its promise. With equal bytes both are promised.
proof fn control_unit_load_differs()
    ensures
        !unit_ops_agree(dk_run(6, ISet::empty()), 0, 0),
        unit_ops_agree(dk_run(6, ISet::empty()), 0, 1),
        unit_ops_agree(dk_run(5, ISet::empty()), 0, 0),
{
    reveal(unit_ops_agree);
    let r = dk_run(6, ISet::empty());
    assert(r.trace.ops[0].step == 0 && r.trace.ops[0].unit == 0);
    assert(r.invocations[0].units[0].events[0].m0 == dk_mem(5) && r.trace.ops[0].event.m0 == dk_mem(
        6,
    ));
    assert(r.trace.ops[0].event.loads.contains(dk_addr()));
    assert(dk_mem(5).bytes.contains_key(dk_addr()) && dk_mem(5).bytes[dk_addr()] == 5u8);
    assert(dk_mem(6).bytes.contains_key(dk_addr()) && dk_mem(6).bytes[dk_addr()] == 6u8);
    assert(!op_loads_agree(r, 0));
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step == 0 && r.trace.ops[i].unit
            == 1 implies op_loads_agree(r, i) && op_replayed(r, i) by {
        assert(i == 1);
        assert(apply(dk_mem(5), dk_event(dk_mem(5), ISet::empty())).bytes =~= dk_mem(5).bytes);
    }
    let r2 = dk_run(5, ISet::empty());
    assert forall|i: int|
        0 <= i < r2.trace.ops.len() && r2.trace.ops[i].step == 0 && r2.trace.ops[i].unit
            == 0 implies op_loads_agree(r2, i) && op_replayed(r2, i) by {
        assert(i == 0);
        assert(apply(dk_mem(5), dk_event(dk_mem(5), ISet::empty())).bytes =~= dk_mem(5).bytes);
    }
}

/// A unit whose record shows other stores than its trace op made gets no promise, its loads
/// agreeing.
proof fn control_unit_store_differs()
    ensures
        !unit_ops_agree(dk_run(5, ISet::empty().insert(dk_addr())), 0, 0),
{
    reveal(unit_ops_agree);
    let r = dk_run(5, ISet::empty().insert(dk_addr()));
    assert(r.trace.ops[0].step == 0 && r.trace.ops[0].unit == 0);
    assert(r.invocations[0].units[0].events[0].stores != r.trace.ops[0].event.stores) by {
        assert(r.trace.ops[0].event.stores.contains(dk_addr()));
    }
    assert(!op_replayed(r, 0));
}

/// A unit whose record says other arguments than the record's own gets no promise: the record has
/// the wrong shape.
proof fn control_unit_args_differ(d: Deployment, a: Args, b: Args)
    requires
        a != b,
    ensures
        ({
            let unit = UnitEvent { args: b, events: Seq::empty(), body_values: IMap::empty() };
            !invocation_shape_ok(
                d,
                PlanInvocation {
                    steps: Seq::empty(),
                    plan: 0,
                    args: a,
                    names: IMap::empty(),
                    units: seq![unit],
                },
            )
        }),
{
    let unit = UnitEvent { args: b, events: Seq::empty(), body_values: IMap::empty() };
    let st = PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: a,
        names: IMap::empty(),
        units: seq![unit],
    };
    assert(st.units[0].args != st.args);
}

// ---------------------------------------------------------------- Named padding steps
/// Record 0 runs steps 5 and 6 and names step `pad` (padding for an empty row); record 1 runs step
/// `next`.
spec fn pad_run(pad: nat, next: nat) -> Run {
    let rec = |steps: Seq<StepId>, names: IMap<ItemKey, StepId>|
        PlanInvocation { steps, plan: 0, args: arbitrary(), names, units: Seq::empty() };
    Run {
        invocations: seq![
            rec(
                seq![StepId(5), StepId(6)],
                IMap::empty().insert(ItemKey { group: 0, index: 0 }, StepId(pad)),
            ),
            rec(seq![StepId(next)], IMap::empty()),
        ],
        ..arbitrary()
    }
}

/// Padding step 7 named by record 0 lies below record 1's step 8: accepted. Padding 8 named by
/// record 0 with record 1 at step 7: refused.
proof fn example_padding_below_next_record()
    ensures
        names_below_later(pad_run(7, 8)),
        !names_below_later(pad_run(8, 7)),
{
    reveal(names_below_later);
    let r = pad_run(7, 8);
    assert forall|k: int, k2: int, key: ItemKey, s2: StepId|
        0 <= k < k2 && #[trigger] r.invocations[k].names.contains_key(key)
            && #[trigger] in_invocation(r, k2, s2) implies r.invocations[k].names[key].0 < s2.0 by {
        assert(k == 0 && k2 == 1);
        assert(r.invocations[1].steps =~= seq![StepId(8)]);
        assert(s2 == StepId(8));
    }
    let bad = pad_run(8, 7);
    let key = ItemKey { group: 0, index: 0 };
    assert(bad.invocations[0].names.contains_key(key));
    assert(bad.invocations[1].steps[0] == StepId(7));
    assert(in_invocation(bad, 1, StepId(7)));
}

} // verus!
