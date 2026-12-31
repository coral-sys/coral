//! Refused examples for the clauses of the core that say what a deployment or a policy must look
//! like: the device table, which units are the host's, the buffers of one unit, exact results and
//! float formats.
#[cfg(verus_keep_ghost)]
use crate::control_fixture::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Devices and host-built units
/// A unit with GPU launches only is not the host's.
proof fn control_gpu_unit_not_host_built()
    ensures
        !host_built(ex_contract(seq![ex_launch(1, None)], Seq::empty(), Seq::empty()), ex_table()),
{
}

/// A deployment with these devices and no plan.
spec fn ex_devices_only(devices: Seq<DeviceInfo>) -> Deployment {
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::empty(),
        plans: Seq::empty(),
        devices,
    }
}

/// A table that lists one GPU twice is refused.
proof fn control_devices_twice()
    ensures
        !devices_ok(ex_devices_only(seq![ex_table()[0], ex_table()[1], ex_table()[1]])),
{
    reveal(devices_ok);
    let ds = ex_devices_only(seq![ex_table()[0], ex_table()[1], ex_table()[1]]).devices;
    assert(ds[1] == ds[2]);
}

/// One device that is not a host is no table, whatever it is.
proof fn lemma_no_host_refused(ds: Seq<DeviceInfo>)
    requires
        ds.len() == 1,
        !(ds[0].kind is Host),
    ensures
        !devices_ok(ex_devices_only(ds)),
{
    reveal(devices_ok);
    let d = ex_devices_only(ds);
    if devices_ok(d) {
        assert(0 <= 0 < d.devices.len() && d.devices[0] == ds[0]);
        let h = choose|h: int|
            0 <= h < ds.len() && (#[trigger] ds[h]).kind is Host && ds[h].node == ds[0].node;
        assert(h == 0);
    }
}

/// A table with no host is refused.
proof fn control_devices_no_host()
    ensures
        !devices_ok(ex_devices_only(seq![ex_table()[1]])),
{
    lemma_no_host_refused(seq![ex_table()[1]]);
}

/// A plan whose one launch runs on a device the table does not list is refused.
proof fn control_devices_unlisted()
    ensures
        !devices_ok(Deployment { devices: seq![ex_table()[0]], ..ex_two_buffers() }),
{
    reveal(devices_ok);
    let d = Deployment { devices: seq![ex_table()[0]], ..ex_two_buffers() };
    let q: int = 0;
    let k = contract_of(d, q as nat, 0);
    assert(d.plans.len() == 1 && d.plans[0].units.len() == 1);
    assert(d.contracts.contains_key(ContractId(0)));
    assert(k == ex_contract(
        seq![ex_launch(1, None)],
        seq![ex_view(0, false)],
        seq![ex_view(1, true)],
    ));
    assert(k.events.len() == 1 && k.events[0].launches.len() == 1);
    assert(d.devices.len() == 1);
    assert(contract_of(d, q as nat, 0).events[0].launches[0].device == DeviceId(1));
}

// ---------------------------------------------------------------- The buffers of one unit
/// Two allocations of four bytes on device 1, one buffer in each.
pub(crate) open spec fn ex_frame() -> ArgFrame {
    ArgFrame {
        params: IMap::empty(),
        allocs: IMap::new(
            |a: AllocId| a.0 < 2,
            |a: AllocId| AllocFrame { device: DeviceId(1), tiles: seq![ex_linear(4)] },
        ),
        buffers: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId| BufferFrame { alloc: AllocId(b.0), first: 0, count: 1 },
        ),
    }
}

/// One plan of one unit that reads buffer 0 and writes buffer 1.
spec fn ex_two_buffers() -> Deployment {
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(
            |c: ContractId| c.0 == 0,
            |c: ContractId|
                ex_contract(
                    seq![ex_launch(1, None)],
                    seq![ex_view(0, false)],
                    seq![ex_view(1, true)],
                ),
        ),
        plans: seq![
            ExecutionPlan {
                units: seq![Unit { contract: ContractId(0), binding: arbitrary(), stream: 0 }],
                streams: 1,
                sync: ISet::empty(),
                entry: Seq::empty(),
                exit: Seq::empty(),
                frame: ex_frame(),
            },
        ],
        devices: ex_table(),
    }
}

/// Buffer 0 at offset 0 of device 1 and buffer 1 at offset `at`.
spec fn ex_args(at: int) -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(
            |b: BufferId| b.0 < 2,
            |b: BufferId|
                Addr {
                    device: DeviceId(1),
                    offset: if b.0 == 0 {
                        0
                    } else {
                        at
                    },
                },
        ),
    }
}

/// Each of the two buffers occupies the four bytes at its base.
proof fn lemma_ex_bytes(at: int, b: BufferId)
    requires
        b.0 < 2,
    ensures
        buffer_bytes(ex_args(at), ex_frame(), b) == byte_range(ex_args(at).base[b], 4),
{
    let (args, tiles) = (ex_args(at), seq![ex_linear(4)]);
    assert(eval_linear(args, Seq::empty(), ex_linear(4)) == Some(4int));
    reveal_with_fuel(tile_offset, 3);
    assert(tile_offset(args, tiles, 0) == Some(0int));
    assert(tile_offset(args, tiles, 1) == Some(4int));
    assert(ex_frame().allocs[AllocId(b.0)].tiles == tiles);
}

/// A plan may not place the written buffer on two bytes of the one it reads.
proof fn control_writes_overlap()
    ensures
        !writes_apart(ex_two_buffers(), 0, ex_args(2)),
{
    reveal(writes_apart);
    reveal(unit_touches);
    let k = contract_of(ex_two_buffers(), 0, 0);
    let (b0, b1) = (BufferId(0), BufferId(1));
    assert(k.events[0].writes[0].write_units[0].buffer == b1);
    assert(events_write(k, b1)) by {
        assert(cells_in(k.events[0].writes[0].write_units, b1));
    }
    assert(k.events[0].reads[0].cells[0].buffer == b0);
    assert(unit_touches(k, b0)) by {
        assert(cells_touch(k.events[0].reads[0].cells, b0));
        assert(view_touches(k.events[0].reads[0], b0));
        assert(event_touches(k.events[0], b0));
    }
    lemma_ex_bytes(2, b0);
    lemma_ex_bytes(2, b1);
    let x = Addr { device: DeviceId(1), offset: 2 };
    assert(buffer_bytes(ex_args(2), ex_frame(), b0).contains(x) && buffer_bytes(
        ex_args(2),
        ex_frame(),
        b1,
    ).contains(x));
}

// ---------------------------------------------------------------- Exact results and float formats
/// A policy that accepts nothing is refused as soon as one operator has a result.
proof fn control_exact_not_in_rel(p: OperatorSemantics, op: OpId, ins: Seq<Seq<Tensor>>)
    requires
        (p.exact)(op, ins) is Some,
    ensures
        !exact_in_rel(
            OperatorSemantics {
                rel: |o: OpId, i: Seq<Seq<Tensor>>, t: Tensor| false,
                exact: p.exact,
            },
        ),
{
    reveal(exact_in_rel);
    let q = OperatorSemantics {
        rel: |o: OpId, i: Seq<Seq<Tensor>>, t: Tensor| false,
        exact: p.exact,
    };
    assert(!(q.rel)(op, ins, (p.exact)(op, ins).unwrap()));
}

/// One format, marked float: one cell of `width` bytes with `lanes` lanes. Its value is
/// `value(lane, n)`, `None` for a NaN, where `n` is the cell read as a little-endian number
/// (`width` is 1 or 4). Anything else does not decode.
spec fn ex_codec(width: nat, lanes: int, value: spec_fn(int, int) -> Option<real>) -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, cells: Seq<Seq<u8>>|
            if cells.len() == 1 && cells[0].len() == width && 0 <= lane < lanes {
                match value(
                    lane,
                    if width == 4 {
                        le_u32(cells[0])
                    } else {
                        cells[0][0] as int
                    },
                ) {
                    Some(x) => Scalar::Finite(x),
                    None => Scalar::NonFinite,
                }
            } else {
                Scalar::NonFinite
            },
        float: ISet::empty().insert(CodecId(0)),
    }
}

/// An integer format, whole or packed, may not be marked float.
proof fn lemma_integer_not_float(width: nat, lanes: int, value: spec_fn(int, int) -> Option<real>)
    requires
        forall|lane: int, n: int| #[trigger] value(lane, n) is Some,
    ensures
        !codecs_ok(ex_codec(width, lanes, value)),
{
    reveal(codecs_ok);
    reveal(float_format);
    reveal(same_shape);
    let cx = ex_codec(width, lanes, value);
    let c = CodecId(0);
    assert(cx.float.contains(c));
    if float_format(cx, c) {
        let (lane, a, b) = choose|lane: int, a: Seq<Seq<u8>>, b: Seq<Seq<u8>>|
            #![trigger (cx.decode)(c, lane, a), (cx.decode)(c, lane, b)]
            same_shape(a, b) && (cx.decode)(c, lane, a) is Finite && (cx.decode)(
                c,
                lane,
                b,
            ) is NonFinite;
        assert(a[0].len() == b[0].len());
        assert(value(
            lane,
            if width == 4 {
                le_u32(b[0])
            } else {
                b[0][0] as int
            },
        ) is Some);
    }
}

/// I32, and two four-bit integers packed in a byte, may not be marked float.
proof fn control_integers_marked_float()
    ensures
        !codecs_ok(ex_codec(4, 1, |lane: int, n: int| Some(n as real))),
        !codecs_ok(
            ex_codec(
                1,
                2,
                |lane: int, n: int|
                    Some(
                        (if lane == 0 {
                            n % 16
                        } else {
                            n / 16
                        }) as real,
                    ),
            ),
        ),
{
    lemma_integer_not_float(4, 1, |lane: int, n: int| Some(n as real));
    lemma_integer_not_float(
        1,
        2,
        |lane: int, n: int|
            Some(
                (if lane == 0 {
                    n % 16
                } else {
                    n / 16
                }) as real,
            ),
    );
}

} // verus!
