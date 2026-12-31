//! Refused examples of the host's read of an emission (`emission_read`): a read by the GPU, in
//! another record, too early, in no order with the copy, or of a slot that a later record has
//! reused.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::deployment_controls::ex_frame;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A step's sampled tokens as the host holds them: two rows of four bytes, one after the other from
/// the start of buffer 0.
spec fn ex_tokens() -> View {
    let offset = Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(4int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    };
    View {
        rank: 1,
        bounds: seq![ex_linear(2)],
        guards: Seq::empty(),
        cells: seq![Cell { buffer: BufferId(0), offset, dtype: DType { width: 4 } }],
        write_units: Seq::empty(),
        codec: CodecId(0),
        lane: ex_linear(0),
    }
}

/// Buffer 0 lies at the start of host memory.
spec fn ex_host_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 == 0,
            |b: BufferId| Addr { device: DeviceId(0), offset: 0 },
        ),
    }
}

/// The eight bytes of the two tokens on the host.
spec fn ex_token_bytes() -> ISet<Addr> {
    byte_range(Addr { device: DeviceId(0), offset: 0 }, 8)
}

/// A decode step's last two units: unit 0 copies the tokens from GPU 1 to the host, and unit 1,
/// launched on device `reader`, reads them there. When `synced`, the plan orders the copy before
/// the read.
spec fn ex_copy_then_read(reader: nat, synced: bool) -> Deployment {
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(
            |c: ContractId| c.0 < 2,
            |c: ContractId|
                if c.0 == 0 {
                    ex_contract(
                        seq![ex_launch(1, Some(DeviceId(0)))],
                        Seq::empty(),
                        seq![ex_tokens()],
                    )
                } else {
                    ex_contract(seq![ex_launch(reader, None)], seq![ex_tokens()], Seq::empty())
                },
        ),
        plans: seq![
            ExecutionPlan {
                units: seq![
                    Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 },
                    Unit { contract: ContractId(1), binding: arbitrary(), stream: 1 },
                ],
                streams: 2,
                sync: ISet::new(|p: (nat, nat)| synced && p == (0nat, 1nat)),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: ex_frame(),
            },
        ],
        devices: ex_table(),
    }
}

/// Host memory before the copy, and after it, when its first eight bytes hold 7.
spec fn ex_mem(copied: bool) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| copied && ex_token_bytes().contains(x), |x: Addr| 7u8) }
}

/// The copy's event.
spec fn ex_copy_event() -> EventExecution {
    EventExecution {
        m0: ex_mem(false),
        m1: ex_mem(true),
        loads: ISet::empty(),
        stores: ex_token_bytes(),
    }
}

/// The host's read of the tokens from the memory `m` that it finds.
spec fn ex_read_event(m: Mem) -> EventExecution {
    EventExecution { m0: m, m1: m, loads: ex_token_bytes(), stores: ISet::empty() }
}

/// A trace op of record 0: unit `unit`'s one event.
spec fn ex_unit_op(unit: nat, event: EventExecution) -> DeviceOp {
    DeviceOp {
        step: 0,
        plan: 0,
        unit,
        local: 0,
        sent: IMap::empty(),
        staged: None,
        event,
        unfinished: ISet::empty(),
    }
}

/// A record of those two units, which ends with the tokens on the host.
spec fn ex_invocation() -> PlanInvocation {
    PlanInvocation {
        steps: Seq::empty(),
        plan: 0,
        args: ex_host_args(),
        names: IMap::empty(),
        units: seq![
            UnitEvent {
                args: ex_host_args(),
                events: seq![ex_copy_event()],
                body_values: IMap::empty(),
            },
            UnitEvent {
                args: ex_host_args(),
                events: seq![ex_read_event(ex_mem(true))],
                body_values: IMap::empty(),
            },
        ],
    }
}

/// A run of one record: the copy, then the host's read, which finds the memory `found`. The host
/// handed no waits to any device.
spec fn ex_host_read(found: Mem) -> Run {
    Run {
        invocations: seq![ex_invocation()],
        trace: DeviceTrace {
            mem0: ex_mem(false),
            ops: seq![ex_unit_op(0, ex_copy_event()), ex_unit_op(1, ex_read_event(found))],
        },
        logs: IMap::empty(),
        ..arbitrary()
    }
}

/// The emission of record 0's tokens, read by unit 1 of record `step`.
spec fn ex_emission(step: nat) -> Emission {
    Emission { invocation: 0, read: EventRef { step, unit: 1, local: 0 }, ..arbitrary() }
}

/// The token view reads exactly the eight bytes.
proof fn lemma_ex_tokens(m: Mem)
    ensures
        view_footprint(m, ex_host_args(), ex_tokens()) == ex_token_bytes(),
{
    let (args, v, bytes) = (ex_host_args(), ex_tokens(), ex_token_bytes());
    reveal_with_fuel(sum_terms, 3);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies 0 <= pt[0] < 2
        && cell_bytes(m, args, pt, v.cells[0]) == byte_range(
        Addr { device: DeviceId(0), offset: 4 * pt[0] },
        4,
    ) by {
        assert(eval_linear(args, pt, v.bounds[0]) == Some(2int));
        assert(eval_affine(m, args, pt, v.cells[0].offset) == Some(4 * pt[0]));
    }
    assert forall|x: Addr| bytes.contains(x) implies #[trigger] view_footprint(m, args, v).contains(
        x,
    ) by {
        let pt: Point = seq![x.offset / 4];
        assert(eval_linear(args, pt, v.bounds[0]) == Some(2int));
        assert(in_box(args, pt, v.rank, v.bounds));
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        assert(cells_bytes(m, args, pt, v.cells).contains(x));
    }
    assert(view_footprint(m, args, v) =~= bytes);
}

/// What the refused runs share: the record ends with the tokens on the host, and unit 1 runs on
/// device `reader`.
proof fn lemma_ex_host_read(reader: nat, synced: bool, r: Run)
    requires
        r.invocations.len() > 0 && r.invocations[0] == ex_invocation(),
    ensures
        invocation_exit(r.invocations[0]) == ex_mem(true),
        view_footprint(invocation_exit(r.invocations[0]), r.invocations[0].args, ex_tokens())
            == ex_token_bytes(),
        event_of(ex_copy_then_read(reader, synced), r, ex_emission(0).read).launches == seq![
            ex_launch(reader, None),
        ],
{
    let d = ex_copy_then_read(reader, synced);
    assert(r.invocations[0].units.last() == r.invocations[0].units[1]);
    lemma_ex_tokens(ex_mem(true));
    assert(d.contracts.contains_key(ContractId(1)));
    assert(plan_unit(d, 0, 1).contract == ContractId(1));
}

/// A read by a kernel on the GPU is no read by the host.
proof fn example_emission_read_on_gpu()
    ensures
        !emission_read(
            ex_copy_then_read(1, true),
            ex_host_read(ex_mem(true)),
            ex_emission(0),
            ex_tokens(),
        ),
{
    lemma_ex_host_read(1, true, ex_host_read(ex_mem(true)));
    assert(!is_host(ex_copy_then_read(1, true).devices, DeviceId(1)));
}

/// A read in another record is refused, whatever it read.
proof fn example_emission_read_later()
    ensures
        !emission_read(
            ex_copy_then_read(0, true),
            ex_host_read(ex_mem(true)),
            ex_emission(1),
            ex_tokens(),
        ),
{
}

/// A read that started before the copy arrived is refused: its memory does not hold the bytes the
/// record left.
proof fn example_emission_read_early()
    ensures
        !emission_read(
            ex_copy_then_read(0, true),
            ex_host_read(ex_mem(false)),
            ex_emission(0),
            ex_tokens(),
        ),
{
    hide(view_footprint);
    hide(invocation_exit);
    hide(event_of);
    hide(hb);
    let r = ex_host_read(ex_mem(false));
    lemma_ex_host_read(0, true, r);
    let x = Addr { device: DeviceId(0), offset: 0 };
    assert(ex_token_bytes().contains(x));
    assert(op_ref(r.trace.ops[0]) != ex_emission(0).read);
    assert(!agree_on(r.trace.ops[1].event.m0, ex_mem(true), ex_token_bytes()));
}

/// An op with no edge to any op happens before none.
proof fn lemma_no_edge_out(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        forall|j: int| 0 <= j < t.ops.len() ==> !hb_edge(d, f, t.ops[i], #[trigger] t.ops[j]),
    ensures
        !hb(d, f, t, i, i2),
{
    if hb(d, f, t, i, i2) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
        assert(hb_edge(d, f, t.ops[path[0]], t.ops[path[1]]));
    }
}

/// An op with no edge from any op happens after none.
proof fn lemma_no_edge_in(d: Deployment, f: Fences, t: DeviceTrace, i: int, i2: int)
    requires
        forall|j: int| 0 <= j < t.ops.len() ==> !hb_edge(d, f, #[trigger] t.ops[j], t.ops[i2]),
    ensures
        !hb(d, f, t, i, i2),
{
    hide(hb_edge);
    if hb(d, f, t, i, i2) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
        let k = path.len() - 2;
        assert(hb_edge(d, f, t.ops[path[k]], t.ops[path[k + 1]]));
    }
}

/// A run whose host handed over no waits has no fences.
proof fn lemma_no_fences(r: Run)
    requires
        r.logs == IMap::<DeviceId, SubmitLog>::empty(),
    ensures
        forall|p: (EventRef, EventRef)| !#[trigger] run_fences(r).contains(p),
{
    reveal(run_fences);
    reveal(submitted_waits);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    assert forall|p: (EventRef, EventRef)| !#[trigger] run_fences(r).contains(p) by {
        if run_fences(r).contains(p) {
            let (x, y) = choose|x: DeviceId, y: DeviceId| #[trigger]
                waits_for(r.logs, (p.0, x), (p.1, y));
            assert(wait_kind(r.logs, (p.0, x), (p.1, y)) is None);
        }
    }
}

/// Two ops have no edge between them when no fence, no sync and no order inside one unit joins
/// them.
proof fn lemma_no_edge(synced: bool, r: Run, a: DeviceOp, b: DeviceOp)
    requires
        r.logs == IMap::<DeviceId, SubmitLog>::empty(),
        a.plan == 0 && a.unit < 2 && b.unit < 2 && b.local == 0,
        a.step != b.step || !synced || a.unit == b.unit,
    ensures
        !hb_edge(ex_copy_then_read(0, synced), run_fences(r), a, b),
{
    lemma_no_fences(r);
    let d = ex_copy_then_read(0, synced);
    assert(d.contracts.contains_key(ContractId(0)) && d.contracts.contains_key(ContractId(1)));
    assert(contract_of(d, 0, a.unit as int).events[0].preds.len() == 0);
}

/// A read that nothing orders after the copy is refused, also when it happened to find the right
/// bytes.
proof fn example_emission_read_unordered()
    ensures
        !emission_read(
            ex_copy_then_read(0, false),
            ex_host_read(ex_mem(true)),
            ex_emission(0),
            ex_tokens(),
        ),
{
    let r = ex_host_read(ex_mem(true));
    lemma_ex_host_read(0, false, r);
    let (d, f) = (ex_copy_then_read(0, false), run_fences(r));
    assert forall|j: int| 0 <= j < r.trace.ops.len() implies !hb_edge(
        d,
        f,
        r.trace.ops[0],
        #[trigger] r.trace.ops[j],
    ) by {
        lemma_no_edge(false, r, r.trace.ops[0], r.trace.ops[j]);
    }
    lemma_no_edge_out(d, f, r.trace, 0, 1);
    let x = Addr { device: DeviceId(0), offset: 0 };
    assert(ex_token_bytes().contains(x));
    assert(!r.trace.ops[0].event.stores.disjoint(ex_token_bytes()));
    assert(op_ref(r.trace.ops[0]) != ex_emission(0).read);
}

/// The next record's copy reuses the host's slot before the first record's tokens are read: its
/// bytes hold 9.
spec fn ex_slot_reused() -> Run {
    let after = Mem { bytes: IMap::new(|x: Addr| ex_token_bytes().contains(x), |x: Addr| 9u8) };
    let again = EventExecution {
        m0: ex_mem(true),
        m1: after,
        loads: ISet::empty(),
        stores: ex_token_bytes(),
    };
    Run {
        invocations: seq![ex_invocation(), ex_invocation()],
        trace: DeviceTrace {
            mem0: ex_mem(false),
            ops: seq![
                ex_unit_op(0, ex_copy_event()),
                DeviceOp { step: 1, ..ex_unit_op(0, again) },
                ex_unit_op(1, ex_read_event(after)),
            ],
        },
        logs: IMap::empty(),
        ..arbitrary()
    }
}

/// A slot overwritten between the copy and the host's read is refused twice: the read does not find
/// the bytes the record left, and nothing orders the overwriting copy after the read, which
/// `unordered_invocations_disjoint` refuses whatever bytes it wrote.
proof fn example_slot_reused()
    ensures
        !emission_read(ex_copy_then_read(0, true), ex_slot_reused(), ex_emission(0), ex_tokens()),
        !unordered_invocations_disjoint(ex_copy_then_read(0, true), ex_slot_reused()),
{
    hide(view_footprint);
    hide(invocation_exit);
    hide(event_of);
    hide(hb);
    let (d, r) = (ex_copy_then_read(0, true), ex_slot_reused());
    let (f, t) = (run_fences(r), r.trace);
    lemma_ex_host_read(0, true, r);
    let x = Addr { device: DeviceId(0), offset: 0 };
    assert(ex_token_bytes().contains(x));
    assert(op_ref(t.ops[0]) != ex_emission(0).read && op_ref(t.ops[1]) != ex_emission(0).read);
    assert(t.ops[2].event.m0.bytes[x] == 9u8 && ex_mem(true).bytes[x] == 7u8);
    assert(!agree_on(t.ops[2].event.m0, ex_mem(true), ex_token_bytes()));
    assert forall|j: int| 0 <= j < t.ops.len() implies !hb_edge(
        d,
        f,
        t.ops[1],
        #[trigger] t.ops[j],
    ) by {
        lemma_no_edge(true, r, t.ops[1], t.ops[j]);
    }
    assert forall|j: int| 0 <= j < t.ops.len() implies !hb_edge(
        d,
        f,
        #[trigger] t.ops[j],
        t.ops[1],
    ) by {
        lemma_no_edge(true, r, t.ops[j], t.ops[1]);
    }
    lemma_no_edge_out(d, f, t, 1, 2);
    lemma_no_edge_in(d, f, t, 2, 1);
    assert(unordered(d, r, 1, 2));
    assert(op_writes(d, r, 1).contains(x) && op_consults(d, r, 2).contains(x));
}

} // verus!
