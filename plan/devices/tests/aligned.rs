//! Rule::Devices, alignment: a device buffer starts at a multiple of 256 bytes inside its
//! allocation at every argument the frame admits, or the plan is refused with the buffer's place.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_plan_devices::aligned::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;

/// Parameter 0 counts rows, 1 to 8; parameter 1 has one value, 3.
const ROWS: u64 = 0;
const FIXED: u64 = 1;

fn tile(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn par(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

/// A host (device 0) and a device (1); one plan with one allocation of `tiles` on `device` and a
/// buffer that starts at tile `first`.
fn deployment(device: u64, tiles: Vec<LinearData>, first: u64) -> DeploymentData {
    let row = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let g1 = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: hist,
    };
    let frame = FrameData {
        params: vec![(1, 8), (3, 3)],
        allocs: vec![AllocData { device, tiles }],
        buffers: vec![
            BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            },
            BufferData {
                alloc: 0,
                first,
                count: 1,
            },
        ],
    };
    let plan = PlanData {
        units: vec![],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            row(DeviceKindData::Host),
            row(DeviceKindData::Device {
                backend: "cpu:test".into(),
            }),
        ],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![],
        plans: vec![plan],
    }
}

/// The verdict for a buffer on the device after `tiles`.
fn after(mut tiles: Vec<LinearData>) -> Result<(), Refusal> {
    let first = tiles.len() as u64;
    tiles.push(tile(64, vec![]));
    check_aligned(&deployment(1, tiles, first), &mut 0)
}

fn refused(first: i64) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        buffer: Some(BufferIx(1)),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Devices,
        cause: CAUSE_NOT_ALIGNED,
        site,
        values: vec![first],
    })
}

#[test]
fn a_tile_of_128_bytes_before_a_buffer_is_refused_and_one_of_256_passes() {
    assert_eq!(after(vec![tile(128, vec![])]), refused(1));
    assert_eq!(after(vec![tile(256, vec![])]), Ok(()));
    // Only the sum counts: two of 128 are aligned again.
    assert_eq!(after(vec![tile(128, vec![]), tile(128, vec![])]), Ok(()));
}

#[test]
fn a_size_that_grows_with_a_parameter_must_grow_by_multiples_of_256() {
    assert_eq!(after(vec![tile(0, vec![(256, par(ROWS))])]), Ok(()));
    assert_eq!(after(vec![tile(0, vec![(128, par(ROWS))])]), refused(1));
    assert_eq!(after(vec![tile(-128, vec![(256, par(ROWS))])]), refused(1));
    // A parameter with one value is a constant: 3 * 128 leaves 128, which the constant makes up.
    assert_eq!(after(vec![tile(128, vec![(128, par(FIXED))])]), Ok(()));
    assert_eq!(after(vec![tile(0, vec![(128, par(FIXED))])]), refused(1));
    // A term that is not a parameter's has no value in a tile's size.
    assert_eq!(
        after(vec![tile(256, vec![(1, VarData::Dim(0))])]),
        refused(1)
    );
}

#[test]
fn a_host_buffer_may_start_anywhere() {
    let tiles = || vec![tile(128, vec![]), tile(64, vec![])];
    assert_eq!(check_aligned(&deployment(0, tiles(), 1), &mut 0), Ok(()));
    assert_eq!(
        check_aligned(&deployment(1, tiles(), 1), &mut 0),
        refused(1)
    );
}

/// Linear in the tiles.
#[test]
fn the_cost_is_linear_in_the_tiles() {
    let cost = |n: usize| {
        let mut steps = 0;
        let tiles = (0..n).map(|_| tile(256, vec![])).collect();
        assert_eq!(check_aligned(&deployment(1, tiles, 1), &mut steps), Ok(()));
        steps
    };
    assert!(cost(10_000) <= 11 * cost(1_000));
}
