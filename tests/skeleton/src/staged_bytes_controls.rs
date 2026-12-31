//! An upload staged with the wrong byte: it breaks our own row (`host_built_ok`) and no vendor row.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use crate::submit_controls::*;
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

/// One byte is one number, and none is a NaN.
spec fn byte_codec() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>| Scalar::Finite(cells[0][0] as real),
        float: ISet::empty(),
    }
}

/// Item 0's one member, of one element, in one byte of buffer `b`.
spec fn byte_view(b: nat, write: bool) -> View {
    let cells = seq![Cell { buffer: BufferId(b), offset: ex_const(0), dtype: DType { width: 1 } }];
    View {
        rank: 3,
        bounds: seq![ex_linear(1), ex_linear(1), ex_linear(1)],
        guards: Seq::empty(),
        cells,
        write_units: if write {
            cells
        } else {
            Seq::empty()
        },
        codec: CodecId(0),
        lane: ex_linear(0),
    }
}

/// The contract of an upload of that byte from host buffer 0 to GPU buffer 1.
spec fn byte_contract() -> KernelContract {
    KernelContract {
        inputs: seq![port(byte_view(0, false), ex_const(1))],
        outputs: seq![out(byte_view(1, true), Operand::Input(0))],
        ..ex_contract(
            seq![ex_launch(1, Some(dev(0)))],
            seq![byte_view(0, false)],
            seq![byte_view(1, true)],
        )
    }
}

/// One plan of one unit that runs it.
spec fn byte_upload() -> Deployment {
    Deployment {
        contracts: IMap::new(|c: ContractId| c.0 == 0, |c: ContractId| byte_contract()),
        ..copy_deployment(0, seq![1])
    }
}

/// The host's byte holds 5, and the GPU's holds `gpu`.
spec fn byte_mem(gpu: u8) -> Mem {
    Mem {
        bytes: IMap::empty().insert(Addr { device: dev(0), offset: 0 }, 5u8).insert(
            Addr { device: dev(1), offset: 0 },
            gpu,
        ),
    }
}

/// A record whose upload was staged with the byte `staged`, and stored it.
spec fn staged_run(staged: u8) -> Run {
    let x = Addr { device: dev(1), offset: 0 };
    let ev = EventExecution {
        m0: byte_mem(0),
        m1: byte_mem(staged),
        loads: ISet::empty(),
        stores: only(x),
    };
    let o = DeviceOp { staged: Some(Mem { bytes: IMap::empty().insert(x, staged) }), ..ran(0, ev) };
    let unit = UnitEvent { args: copy_args(), events: seq![ev], body_values: IMap::empty() };
    Run {
        invocations: seq![PlanInvocation { units: seq![unit], ..copy_invocation() }],
        trace: DeviceTrace { mem0: byte_mem(0), ops: seq![o] },
        ..run_of(IMap::empty())
    }
}

/// The view of buffer `b` reads the byte at offset 0 of the buffer's device, at its one point.
proof fn lemma_byte_read(m: Mem, b: nat, write: bool, v: u8)
    requires
        b < 2,
        m.bytes.contains_key(copy_args().base[BufferId(b)]),
        m.bytes[copy_args().base[BufferId(b)]] == v,
    ensures
        point_ok(m, copy_args(), byte_view(b, write), seq![0, 0, 0]),
        view_scalar(byte_codec(), m, copy_args(), byte_view(b, write), seq![0, 0, 0]) == Some(
            Scalar::Finite(v as real),
        ),
{
    let (args, w, pt, a) = (
        copy_args(),
        byte_view(b, write),
        seq![0int, 0int, 0int],
        copy_args().base[BufferId(b)],
    );
    assert(eval_linear(args, pt, ex_linear(1)) == Some(1int));
    assert(eval_linear(args, pt, w.lane) == Some(0int));
    assert(eval_affine(m, args, pt, ex_const(0)) == Some(0int));
    assert(cell_addr(m, args, pt, w.cells[0]) == Some(a));
    assert(addr_plus(a, 0) == a);
    assert(read_bytes(m, a, 1) is Some && read_bytes(m, a, 1)->Some_0[0] == v);
}

/// The one element of the byte plan's input is the byte.
proof fn lemma_byte_element()
    ensures
        elem_at(
            byte_codec(),
            byte_mem(0),
            copy_args(),
            port(byte_view(0, false), ex_const(1)),
            0,
            0,
            0,
        ) == Some(Scalar::Finite(5real)),
{
    lemma_byte_read(byte_mem(0), 0, false, 5);
    assert(elem_point(byte_mem(0), copy_args(), byte_view(0, false), 0, 0, 0) == Some(
        seq![0int, 0, 0],
    )) by {
        reveal(elem_point);
    }
}

/// The byte plan's input has one member of one element.
proof fn lemma_byte_counts()
    ensures
        member_count(byte_mem(0), copy_args(), port(byte_view(0, false), ex_const(1)), 0) == 1,
        member_len(copy_args(), byte_view(0, false), 0, 0) == 1,
{
    lemma_no_pin();
    assert(eval_affine(byte_mem(0), copy_args(), seq![0int], ex_const(1)) == Some(1int));
    assert(eval_linear(copy_args(), seq![0int, 0int], ex_linear(1)) == Some(1int));
}

/// A member of one element is that number, whatever view it is read by.
proof fn lemma_one_number(cx: CodecEnv, m: Mem, args: Args, q: Port, r: real)
    requires
        member_len(args, q.view, 0, 0) == 1,
        elem_at(cx, m, args, q, 0, 0, 0) == Some(Scalar::Finite(r)),
    ensures
        member_tensor(cx, m, args, q, 0, 0) == Some(seq![r]),
{
    assert(member_tensor(cx, m, args, q, 0, 0)->Some_0 =~= seq![r]);
}

/// The host's byte decodes to the one member of the contract's input: the number 5.
proof fn lemma_byte_member()
    ensures
        member_count(byte_mem(0), copy_args(), byte_contract().inputs[0], 0) == 1,
        member_tensor(byte_codec(), byte_mem(0), copy_args(), byte_contract().inputs[0], 0, 0)
            == Some(seq![5real]),
{
    let q = port(byte_view(0, false), ex_const(1));
    assert(byte_contract().inputs[0] == q);
    lemma_byte_counts();
    lemma_byte_element();
    lemma_one_number(byte_codec(), byte_mem(0), copy_args(), q, 5real);
}

/// A unit of one item whose first output holds another number than the input it copies does not
/// meet its contract.
proof fn lemma_bad_copy(k: KernelContract, sem: Sem, ev: UnitEvent, t: Tensor, pt: Point)
    requires
        all_int_pre(k, ev),
        item_count(entry(ev), ev.args, k) == 1,
        k.inputs.len() == 1,
        k.outputs.len() == 1,
        copy_source(k, 0) == 0,
        member_count(entry(ev), ev.args, k.inputs[0], 0) == 1,
        member_tensor(sem.codecs, entry(ev), ev.args, k.inputs[0], 0, 0) == Some(t),
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0 && 0 <= pt[2] < t.len(),
        point_ok(exit(ev), ev.args, k.outputs[0].view, pt),
        view_scalar(sem.codecs, exit(ev), ev.args, k.outputs[0].view, pt) != Some(
            Scalar::Finite(t[pt[2]]),
        ),
    ensures
        !meets(k, sem, ev),
{
    assert(!copies_exact(sem.codecs, k, ev, 0));
    let asked = item_ok(sem, k, ev, 0);
}

/// A GPU byte of 9 is no copy of the host's 5.
proof fn lemma_byte_not_met(p: OperatorSemantics, ev: UnitEvent)
    requires
        ev.args == copy_args(),
        ev.events.len() == 1,
        ev.events[0].m0 == byte_mem(0),
        ev.events[0].m1 == byte_mem(9),
    ensures
        !meets(byte_contract(), Sem { policy: p, codecs: byte_codec() }, ev),
{
    let k = byte_contract();
    lemma_byte_member();
    lemma_byte_read(byte_mem(9), 1, true, 9);
    assert(eval_affine(entry(ev), ev.args, Seq::empty(), ex_const(1)) == Some(1int));
    lemma_bad_copy(k, Sem { policy: p, codecs: byte_codec() }, ev, seq![5real], seq![0, 0, 0]);
}

/// The host staged 9 where its buffer holds 5. The device did what it was told (`staged_ok`), so no
/// vendor row fails: `host_built_ok`, which is ours to prove, does.
proof fn control_staged_bytes_wrong(p: OperatorSemantics)
    ensures
        staged_ok(staged_run(9).trace.ops[0]),
        op_engine_built(byte_upload(), staged_run(9).trace.ops[0]),
        !host_built_ok(Sem { policy: p, codecs: byte_codec() }, byte_upload(), staged_run(9)),
{
    reveal(staged_ok);
    reveal(unit_staged);
    let r = staged_run(9);
    assert(r.trace.ops[0].step == 0 && r.trace.ops[0].unit == 0);
    assert(unit_staged(r, 0, 0));
    assert(r.trace.ops[0].staged->Some_0.bytes.dom() =~= only(Addr { device: dev(1), offset: 0 }));
    assert(byte_upload().contracts.contains_key(ContractId(0)));
    assert(contract_of(byte_upload(), 0, 0) == byte_contract());
    lemma_byte_not_met(p, r.invocations[0].units[0]);
    assert(unit_engine_built(byte_upload(), r, 0, 0));
    assert(unit_finished(r, 0, 0)) by {
        reveal(unit_finished);
        reveal(event_finished);
        assert(r.trace.ops[0].local == 0 && finished(r.trace.ops[0]));
        assert(r.invocations[0].units[0].events.len() == 1);
    }
}

} // verus!
