//! The host memory of the real Llama 3.1 8B plans (`coral_runtime_runner::host_memory`): what the
//! load plan holds at once, on one and on two GPUs, and the refusal of a host that has less.
use crate::plans;
use coral_runtime_runner::host_memory::{
    fits_host, host_memory, piece_name, HostMemory, FrameHostAllocation, HostMemoryError,
};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{DeploymentData, LinearData, VarData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_devices::staging::staging_bytes;

/// The bytes of the weight leaves, two an element: the checkpoint's 8,030,261,248 numbers, and the
/// rotary table's 128 for each of 131,072 positions.
const WEIGHTS: u64 = 2 * (8_030_261_248 + 131_072 * 128);

/// The plans on `gpus` GPUs, the load plan's place and its host memory, each parameter at its
/// largest.
fn load(gpus: u64) -> (&'static DeploymentData, usize, HostMemory) {
    let all = plans(gpus).expect("the plans");
    let q = all
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .expect("a load plan");
    (&all.deployment, q, at_most(&all.deployment, q))
}

/// The host memory of plan `q` with each parameter at the end of its range.
fn at_most(d: &DeploymentData, q: usize) -> HostMemory {
    let ints: Vec<i64> = d.plans[q].frame.params.iter().map(|p| p.1).collect();
    host_memory(d, q, &ints).expect("the frame has sizes")
}

/// The bytes of the weights that both GPUs hold whole: the embedding, the rotary table and the 65
/// norms. Each has one buffer on the host, and a staging slot for each GPU.
const WHOLE_ON_BOTH: u64 = 2 * (128_256 * 4096 + 131_072 * 128 + 65 * 4096);

/// What fills the table block of one GPU: 1 MiB of zeros in the heap and the staging slot they go
/// through.
const TABLES: u64 = 2 << 20;

#[test]
fn the_load_plan_holds_every_weight_once_and_a_slot_for_what_each_gpu_reads() {
    for gpus in [1, 2] {
        let (d, q, m) = load(gpus);
        println!(
            "{gpus} GPUs: the load plan takes {} bytes of host memory in {} pieces",
            m.total,
            m.pieces.len()
        );
        assert_eq!(m.total, m.pieces.iter().map(|p| p.bytes).sum::<u64>());
        let images = m
            .pieces
            .iter()
            .filter(|p| piece_name(d, q, p.alloc).0.starts_with("the image"));
        let images = images.map(|p| p.bytes).sum::<u64>();
        // One buffer a weight, and a slot for each weight or part that a GPU reads; the parts of a
        // weight are the whole weight.
        let slots = WEIGHTS + (gpus - 1) * WHOLE_ON_BOTH;
        assert_eq!(images, WEIGHTS);
        assert_eq!(m.total - images, slots + gpus * TABLES);
        // The plan's own count of its staging memory, a GPU: its half of the slots, and the one of
        // its table block.
        let ints: Vec<i64> = d.plans[q].frame.params.iter().map(|p| p.1).collect();
        for x in 1..=gpus {
            let staged = staging_bytes(d, q, &ints, x).expect("the frame has sizes");
            println!("{gpus} GPUs: the uploads to GPU {x} read {staged} bytes of staging memory");
            assert_eq!(staged, slots / gpus + TABLES / 2);
        }
        assert_eq!(
            staging_bytes(d, q, &ints, 0),
            Some(0),
            "no copy runs on the host's row"
        );
    }
}

#[test]
fn a_host_with_less_is_refused_with_both_numbers_and_the_largest_pieces() {
    let (d, q, m) = load(2);
    assert_eq!(fits_host(&m, m.total), Ok(()));
    let full = fits_host(&m, m.total - 1).expect_err("one byte short");
    assert_eq!(
        (full.needs, full.has, full.largest.len()),
        (m.total, m.total - 1, 5)
    );
    // The embedding and the output head, whole: 128,256 rows of 4,096 elements of two bytes.
    let whole = 128_256 * 4096 * 2;
    assert_eq!(
        (full.largest[0].bytes, full.largest[1].bytes),
        (whole, whole)
    );
    assert!(piece_name(d, q, full.largest[0].alloc)
        .0
        .starts_with("the image of a weight"));
    // The largest first, and the earlier of two with one size.
    let mut all: Vec<FrameHostAllocation> = m.pieces.clone();
    all.sort_by_key(|p| (std::cmp::Reverse(p.bytes), p.alloc));
    assert_eq!(full.largest, all[..5]);
}

#[test]
fn a_serving_plan_takes_little() {
    let d = &plans(2).expect("the plans").deployment;
    let m = at_most(d, 0);
    println!("a serving plan takes {} bytes", m.total);
    assert!(m.total < 1 << 20);
}

#[test]
fn a_frame_without_sizes_is_refused() {
    let (d, q, m) = load(1);
    let mut d = d.clone();
    // A size that reads a parameter the frame does not have.
    let tile = &mut d.plans[q].frame.allocs[m.pieces[0].alloc].tiles[0];
    *tile = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(99)))],
        stride_terms: vec![],
    };
    let ints: Vec<i64> = d.plans[q].frame.params.iter().map(|p| p.1).collect();
    assert_eq!(host_memory(&d, q, &ints), Err(HostMemoryError::Frame));
}
