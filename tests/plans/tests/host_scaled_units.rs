//! **The unit of the load plan that cuts an FP8 weight is the host kernel's own**, for a weight as
//! the H100's product reads it: the view of the contract that the plans launch, its codes and
//! scales in one buffer. Its contract is, whole, the one that the kernel is proved for
//! (`scaled_contract`). The builder writes it without seeing the kernel's crate.
#![allow(
    clippy::expect_used,
    reason = "integration test target: a mismatch fails the test loudly"
)]
use coral_kernel_h100::contracts::products::fp8_matmul::fp8_matmul1;
use coral_kernel_host::contract::{made_unit_of, unit_of, HOST_SCALED_DIGEST};
use coral_kernel_host::meets::scaled::data::{scaled_contract, scaled_parts_of, ScaledParts};
use coral_planner_lm::plan::halves::SLICE;
use coral_planner_lm::plan::{host_unit, HostDigests};
use coral_plan_devices::contract_bytes::key::same_contract;
use coral_plan_schema::copy::{CodeOfRank, HOST_SCALED};
use coral_plan_schema::data::{
    AffineWire, ContractWire, LinearWire, NodeIdWire, RegisteredSpecWire, TargetWire, VarWire,
    ViewWire,
};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_test_plans::contracts::contract_of;

/// The parameter that holds the rows of a step; the weight does not depend on it.
const ROWS: ParamIxWire = ParamIxWire(7);
/// The part of one GPU: 2,048 lines of 4,096 numbers, in blocks of 128 by 128.
const LINES: u64 = 2048;
const LINE: u64 = 4096;
const CODES: u64 = LINES * LINE;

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

/// The weight of the first product of [`fp8_matmul1`], as a plan has it at its entry: for one item,
/// and with the scales after the codes in one buffer.
fn weight() -> ViewWire {
    let variant = fp8_matmul1::variant(0, ROWS, 6).expect("a row");
    let mut v = variant.contract().expect("its contract").inputs[1]
        .view
        .clone();
    v.bounds[0] = number(1, vec![]).linear;
    v.cells[1].offset.linear.constant = CODES as i64;
    v.cells.iter_mut().for_each(|c| c.buffer = BufferIxWire(9));
    v
}

/// What the load plan has for GPU `rank` of two, whose part `words` cut.
fn unit(words: [u64; 4], rank: u64) -> ContractWire {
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
    let spec = RegisteredSpecWire {
        id: SLICE.to_string(),
        attributes: words.to_vec(),
    };
    host_unit(
        (&[spec], &[]),
        (&weight(), &target, weight().codec),
        (BufferIxWire(2), BufferIxWire(5)),
        CodeOfRank { kernel: 3, rank },
        digests,
    )
    .expect("a unit")
}

/// The unit that the kernel reads in `c`, if `c` is the whole contract of that unit.
fn own(c: ContractWire) -> Option<ScaledParts> {
    let c = contract_of(c);
    let unit = scaled_parts_of(&c)?;
    same_contract(&scaled_contract(&unit)?, &c).then_some(unit)
}

/// GPU `rank` of two gets half of each line of an output projection, or half of the lines of an
/// input projection.
fn halves(rank: u64) -> [([u64; 4], [u64; 2]); 2] {
    [
        ([LINES, 2 * LINE, rank * LINE, LINE], [LINES, 2 * LINE]),
        ([1, 2 * CODES, rank * CODES, CODES], [2 * LINES, LINE]),
    ]
}

#[test]
fn each_gpu_s_part_is_the_kernels_own() {
    assert_eq!(HOST_SCALED, HOST_SCALED_DIGEST);
    for rank in 0..2 {
        for (words, [rows, line]) in halves(rank) {
            let c = unit(words, rank);
            let data = contract_of(c.clone());
            assert!(
                unit_of(&data).is_none() && made_unit_of(&data).is_none(),
                "the other two leave it alone"
            );
            let p = own(c).expect("the kernel's own contract");
            assert_eq!(
                (p.whole_rows, p.blocks.line as u64),
                (rows, line),
                "{words:?}"
            );
            assert_eq!((p.part_rows, p.part_line), (LINES, LINE), "{words:?}");
            let run = &p.cut.slice.runs[0];
            assert_eq!(
                [p.cut.slice.rows, p.cut.slice.columns, run.first, run.count].map(|n| n as u64),
                words
            );
            assert_eq!(
                (p.cut.rank, p.cut.op, p.cut.src.0 .0, p.cut.dst.0 .0),
                (rank, Some(0), 2, 5)
            );
        }
    }
}

/// Planted in the contract alone, one at a time: the scales 4 bytes later, the cells of the part
/// laid by the whole's line, an event that leaves out the scales, and another kernel's name. No
/// unit of the kernel has such a contract.
#[test]
fn a_contract_that_says_other_scales_is_no_unit() {
    let made = |change: &dyn Fn(&mut ContractWire)| {
        let mut c = unit(halves(1)[0].0, 1);
        change(&mut c);
        own(c).is_some()
    };
    assert!(made(&|_| ()));
    assert!(!made(&|c| c.outputs[0].view.cells[1]
        .offset
        .linear
        .constant += 4));
    assert!(!made(&|c| c.outputs[0].view.cells[1]
        .offset
        .linear
        .terms[0]
        .0 *= 2));
    assert!(!made(
        &|c| c.events[0].writes[0].bounds[0].constant = CODES as i64
    ));
    assert!(!made(&|c| c.events[0].launches[0].digest[31] = 1));
}
