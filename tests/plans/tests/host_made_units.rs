//! **The unit of the load plan that has the host make bytes is the host kernel's own**: its
//! contract is, whole, the one that the kernel is proved for (`host_slice_contract`), and says the
//! matrices of the part and how each is made. The builder writes it without seeing the kernel's
//! crate, by the two operators of the form that DeepSeek-V4's application names.
#![allow(
    clippy::expect_used,
    reason = "integration test target: a mismatch fails the test loudly"
)]
use coral_kernel_host::contract::{
    host_slice_contract, made_unit_of, unit_of, HostSliceUnit, HOST_FP4_DIGEST,
};
use coral_format_fp4_tiles::{SCALES, TILES};
use coral_planner_lm::plan::{host_unit, HostDigests};
use coral_plan_ir::data::ContractData;
use coral_plan_devices::contract_bytes::key::same_contract;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::copy::{CodeOfRank, HOST_BYTES};
use coral_plan_schema::data::{
    AffineWire, ArgWire, CellWire, ContractWire, DeploymentWire, GraphWire, HistoryWire,
    LinearWire, NodeIdWire, PolicyWire, RegisteredSpecWire, TargetWire, VarWire, ViewWire,
};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};

fn number(constant: i64, terms: Vec<(i64, VarWire)>) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// What the load plan has for GPU `rank`, whose serving plans read `n` bytes that `row` makes, in
/// number format 3; `read` is the weight's.
fn unit(spec: &RegisteredSpecWire, n: i64, rank: u64, read: u64) -> ContractWire {
    let cell = || CellWire {
        buffer: BufferIxWire(9),
        offset: number(0, vec![(1, VarWire::Dim(2))]),
        width: 1,
    };
    let view = ViewWire {
        rank: 3,
        bounds: [1, 1, n].map(|n| number(n, vec![]).linear).to_vec(),
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 3,
        lane: number(0, vec![]).linear,
    };
    let zero = || number(0, vec![]);
    let node = NodeIdWire {
        base: NodeIxWire(7),
        sub: 1,
    };
    let element = number(0, vec![(1, VarWire::Dim(2))]);
    let target = TargetWire {
        node,
        group: zero(),
        index: zero(),
        element,
        pin: None,
    };
    let digests = HostDigests {
        copy: &[1; 32],
        slice: &[2; 32],
    };
    let buffers = (BufferIxWire(2), BufferIxWire(5));
    host_unit(
        (std::slice::from_ref(spec), &[TILES, SCALES]),
        (&view, &target, read),
        buffers,
        CodeOfRank { kernel: 3, rank },
        digests,
    )
    .expect("a unit")
}

/// The contract as the engine has it.
fn data(contract: ContractWire) -> ContractData {
    let hist = HistoryWire {
        pad: None,
        padded: vec![],
    };
    let g1 = GraphWire {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        hist,
    };
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let d = DeploymentWire {
        policy,
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![contract],
        plans: vec![],
    };
    deployment_of(d).contracts.remove(0)
}

/// The unit that the kernel reads in `c`, if `c` is the whole contract of that unit.
fn own(c: &ContractData) -> Option<HostSliceUnit> {
    let unit = made_unit_of(c)?;
    same_contract(&host_slice_contract(&unit)?, c).then_some(unit)
}

/// The two rows of GPU `rank` of four, over eight matrices of 64 rows: 128 codes a row, and 4
/// scales less by 117, each with the bytes of one matrix.
fn rows(rank: u64) -> [(RegisteredSpecWire, usize); 2] {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.to_string(),
        attributes: words.to_vec(),
    };
    [
        (row(TILES.id, &[64, 128, 8, 2 * rank, 2]), 64 * 128 / 2),
        (row(SCALES.id, &[64, 4, 8, 2 * rank, 2, 117]), 64 * 4),
    ]
}

/// Each of four GPUs gets its own two matrices, and the kernel knows the unit as its own.
#[test]
fn each_gpu_s_unit_is_the_kernels_own() {
    assert_eq!(HOST_BYTES, HOST_FP4_DIGEST);
    for rank in 0..4 {
        for ((spec, one), made) in rows(rank)
            .into_iter()
            .zip([vec![0, 64, 128], vec![1, 64, 4, 117]])
        {
            // The codes are bytes in both; a file's scales have a format of their own.
            let read = if spec.id == SCALES.id { 4 } else { 3 };
            let c = data(unit(&spec, 2 * one as i64, rank, read));
            let HostSliceUnit {
                slice,
                op,
                rank: of,
                src,
                dst,
                codec,
                out_codec,
                digest,
                more: how,
                ..
            } = own(&c).expect("the kernel's own contract");
            assert!(unit_of(&c).is_none(), "the slice leaves it alone");
            assert_eq!(
                (how, op, of, codec, out_codec, digest),
                (made, Some(0), rank, read, 3, HOST_FP4_DIGEST),
                "{spec:?}"
            );
            assert_eq!((src.0 .0, src.1, dst.0 .0, dst.1), (2, 0, 5, 0));
            assert_eq!(
                (slice.rows, slice.columns, slice.width, slice.runs.len()),
                (1, 8 * one, 1, 1)
            );
            let run = &slice.runs[0];
            assert_eq!(
                (run.section, run.first, run.count),
                (8 * one, 2 * rank as usize * one, 2 * one),
                "{spec:?}"
            );
        }
    }
}

/// Planted in the contract alone, one at a time. The launch says the matrices of another GPU: that
/// is another unit, not the one asked for. Another digest, a buffer that the launch does not name,
/// a view that ends a byte earlier: no unit of the kernel has such a contract.
#[test]
fn a_launch_with_another_word_is_not_this_unit() {
    let (spec, one) = &rows(1)[0];
    let made = |change: &dyn Fn(&mut ContractWire)| {
        let mut c = unit(spec, 2 * *one as i64, 1, 3);
        change(&mut c);
        own(&data(c)).map(|u| u.slice.runs[0].first)
    };
    // After the two first bytes: the rows, the columns, the first, the count, the width.
    let first = |to: i64| {
        move |c: &mut ContractWire| {
            let ArgWire::Scalar { value, .. } = &mut c.events[0].launches[0].args[4] else {
                unreachable!("a word")
            };
            assert_eq!(
                std::mem::replace(&mut value.linear.constant, to),
                2 * *one as i64
            );
        }
    };
    assert_eq!(made(&|_| ()), Some(2 * one));
    assert_eq!(made(&first(4 * *one as i64)), Some(4 * one));
    assert_eq!(
        made(&|c| c.events[0].writes[0].cells[0].buffer = BufferIxWire(6)),
        None
    );
    assert_eq!(made(&|c| c.outputs[0].view.bounds[2].constant -= 1), None);
    // The event writes in another format than the output says.
    assert_eq!(made(&|c| c.events[0].writes[0].codec = 4), None);
    assert_eq!(made(&|c| c.events[0].launches[0].digest[31] = 1), None);
}
