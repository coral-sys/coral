//! The fill's unit: a host copy of one block with word pairs and a count bound is a fill; a
//! contract that is no copy, one with a fact of another kind, and one with a port of another rank
//! are refused by name.
use super::*;
use coral_plan_devices::copy::host::words_equal;
use coral_plan_ir::data::{
    AffineData, ArgData, AssertData, CellData, EventData, LaunchData, LinearData, OperandData,
    OutputData, PortData, VarData, ViewData,
};
use coral_plan_ir::data::FrameData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_runtime_plugin::plugin::backend::InvocationFrame;

/// The plan's frame: no parameter (the fill's block is constant).
fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![],
        buffers: vec![],
    }
}

/// A record whose inbox (buffer 4) and slot (buffer 5) lie on the host (device 0) at bytes `inbox`
/// and `slot`.
fn record(inbox: u64, slot: u64) -> InvocationFrame {
    InvocationFrame {
        bases: vec![(4, 0, inbox), (5, 0, slot)],
        params: vec![],
    }
}

fn constant_linear(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn constant_affine(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// The first `bytes` bytes of buffer `b`, 4 a coordinate: one flat block. As a write, its write
/// units are its cells.
fn block(b: u64, bytes: i64, write: bool) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: constant_affine(constant_linear(0, vec![(4, VarData::Dim(0))])),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![constant_linear(bytes / 4, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: constant_linear(0, vec![]),
    }
}

/// Four 4-byte numbers of buffer `b` from byte 0, item, member and element: a leaf of rank 3.
fn leaf(b: u64) -> ViewData {
    let off = constant_affine(constant_linear(0, vec![(4, VarData::Dim(2))]));
    ViewData {
        rank: 3,
        bounds: vec![
            constant_linear(1, vec![]),
            constant_linear(1, vec![]),
            constant_linear(4, vec![]),
        ],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(b),
            offset: off,
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: constant_linear(0, vec![]),
    }
}

/// The host's fill: 2,048 bytes of the inbox (buffer 4) into the slot (buffer 5), on the host
/// (device 0), no peer, with `facts` after it.
fn a_fill(facts: Vec<AssertData>) -> ContractData {
    let launch = LaunchData {
        kernel: 1,
        rank: 0,
        device: 0,
        digest: crate::contract::HOST_COPY_DIGEST.to_vec(),
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![
            ArgData::Ptr {
                buffer: BufferIx(4),
                offset: constant_affine(constant_linear(0, vec![])),
            },
            ArgData::Ptr {
                buffer: BufferIx(5),
                offset: constant_affine(constant_linear(0, vec![])),
            },
            ArgData::Scalar {
                value: constant_affine(constant_linear(2048, vec![])),
                width: 8,
            },
        ],
        comm: None,
    };
    ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads: vec![block(4, 2048, false)],
            writes: vec![block(5, 2048, true)],
            int_pre: vec![],
            int_post: facts,
        }],
        items: constant_affine(constant_linear(1, vec![])),
        inputs: vec![PortData {
            view: leaf(4),
            members: constant_affine(constant_linear(1, vec![])),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![],
        outputs: vec![OutputData {
            view: leaf(5),
            source: OperandData::Input(0),
            live: vec![],
            pin: None,
        }],
    }
}

/// The count's lower bound `count - 1 >= 0`, over the block's 512 words.
fn bound() -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: constant_affine(constant_linear(511, vec![])),
    }
}

#[test]
fn a_host_copy_with_its_pairs_is_a_fill() {
    assert!(fill_unit_of(&a_fill(vec![]), &frame()).is_ok());
    let mut facts = words_equal(BufferIx(5), BufferIx(4), 512);
    facts.push(bound());
    assert!(fill_unit_of(&a_fill(facts), &frame()).is_ok());
}

/// A whole weight's copy is the fill's alone and a slice the slice kernel's alone, so the two
/// kernels may be asked in either order (`HostKernels`).
#[test]
fn a_copy_and_a_slice_have_one_kernel_each() {
    use crate::contract::{host_slice_contract, unit_of, HostSliceUnit, HOST_SLICE_DIGEST};
    let copy = a_fill(vec![]);
    assert!(fill_unit_of(&copy, &frame()).is_ok() && unit_of(&copy).is_none());
    let slice = host_slice_contract(&HostSliceUnit {
        slice: crate::slice::HostSlice {
            rows: 2,
            columns: 2,
            runs: vec![crate::slice::SliceRun {
                section: 2,
                first: 1,
                count: 1,
            }],
            width: 4,
        },
        op: Some(0),
        kernel: 2,
        rank: 0,
        host: 0,
        codec: 0,
        out_codec: 0,
        digest: HOST_SLICE_DIGEST,
        src: (BufferIx(4), 0),
        dst: (BufferIx(5), 0),
        more: vec![],
    })
    .expect("a contract");
    assert!(unit_of(&slice).is_some() && fill_unit_of(&slice, &frame()).is_err());
}

#[test]
fn what_is_no_fill_is_refused_by_name() {
    // Its leaf moved 4 bytes past the block's start in the slot: no copy.
    let mut k = a_fill(vec![]);
    k.outputs[0].view.cells[0].offset.linear.constant += 4;
    assert_eq!(fill_unit_of(&k, &frame()).err(), Some(fill_not_copy()));
    // A launch that names a peer.
    let mut k = a_fill(vec![]);
    k.events[0].launches[0].peer = Some(1);
    assert_eq!(fill_unit_of(&k, &frame()).err(), Some(fill_not_copy()));
    // A fact that is no pair and no count bound: parameter 0 is not negative.
    let p0 = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: constant_affine(constant_linear(0, vec![(1, VarData::Param(ParamIx(0)))])),
    };
    assert_eq!(
        fill_unit_of(&a_fill(vec![p0]), &frame()).err(),
        Some(fill_bad_fact())
    );
}

#[test]
fn a_fill_binds_at_its_record_or_not_at_all() {
    let Ok(u) = fill_unit_of(&a_fill(vec![]), &frame()) else {
        panic!("a fill")
    };
    // The inbox at 0x1000, the slot at 0x2000: 2,048 bytes each, apart.
    let (src, dst) = fill_bind(&u, &record(0x1000, 0x2000)).expect("it binds");
    assert_eq!(
        (src.base_addr(), dst.base_addr(), src.length(), dst.length()),
        (0x1000, 0x2000, 2048, 2048)
    );
    // The slot 1,024 bytes into the inbox's block: the ranges share bytes, so the record does not
    // run it.
    assert!(fill_bind(&u, &record(0x1000, 0x1400)).is_none());
    // A buffer with no base in the record.
    let none = InvocationFrame {
        bases: vec![(4, 0, 0x1000)],
        params: vec![],
    };
    assert!(fill_bind(&u, &none).is_none());
}
