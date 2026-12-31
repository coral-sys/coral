//! What each host unit of the real Llama 3.1 8B plans runs as (`coral_runtime_runner::host_units`):
//! the two-GPU load plan's slice units are the host slice kernel's, and a serving plan's read of
//! its outbox is the read of the exit fact there. Each refusal is a one-place change of a real
//! plan.
//!
//! `host_units` asks that the plan's indices are in bounds, which `opened` checks first, and that
//! the plan is listed. `CpuBackend` only names a backend; nothing here runs.
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_runner::host_units::{host_units, HostRefusal, HostWork, HostReadContent};
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::*;
use coral_test_plans::{Codecs, Ops};

/// The code digests of the host copy and the host slice in these plans.
const FILL: [u8; 32] = [1; 32];
const SLICE: [u8; 32] = [6; 32];

/// The plans on `gpus` GPUs, one or two.
fn plans(gpus: u64) -> DeploymentData {
    crate::plans(gpus).expect("the plans").deployment.clone()
}

/// The host slice kernel's units of plan `q` on row `h`: for each unit of the plan, what it runs
/// as.
fn opened(d: &DeploymentData, q: usize, h: u64) -> Result<Vec<Option<Runs>>, HostRefusal> {
    check_input_bounds(d, &mut 0).expect("indices in bounds");
    let units = host_units::<Ops, Codecs, CpuBackend, _, _>(&HostSliceKernel, d, q, h)?;
    let runs = |u| match units.work(u)? {
        HostWork::Kernel(n) => {
            let x = &units.own()[n].slice;
            Some(Runs::Slice(
                x.rows * x.runs.iter().map(|r| r.count).sum::<usize>() * x.width,
            ))
        }
        HostWork::Read(HostReadContent::Fact(x)) => Some(Runs::Read(x)),
        HostWork::Read(HostReadContent::Bytes) => panic!("unit {u} reads bytes that no fact names"),
    };
    Ok((0..d.plans[q].units.len()).map(runs).collect())
}

/// A slice unit with the bytes of its part, or the read of an exit fact.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Runs {
    Slice(usize),
    Read(usize),
}

/// The launch of unit `u` of plan `q`.
fn launch(d: &DeploymentData, q: usize, u: usize) -> &LaunchData {
    &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].launches[0]
}

/// The two-GPU plans, the load plan's index and its first slice unit. The plan's few fill units are
/// left out: they are the host fill kernel's, not the slice's
/// (`a_host_unit_that_no_kernel_claims_is_refused`).
fn slices() -> (DeploymentData, usize, usize) {
    let mut d = plans(2);
    let cut = |d: &DeploymentData, q: usize, u: usize| launch(d, q, u).digest == SLICE;
    let load = |q: &usize| (0..d.plans[*q].units.len()).any(|u| cut(&d, *q, u));
    let q = (0..d.plans.len())
        .find(load)
        .expect("a load plan with slices");
    let fills: Vec<bool> = (0..d.plans[q].units.len())
        .map(|u| launch(&d, q, u).digest == FILL)
        .collect();
    let mut at = fills.iter();
    d.plans[q].units.retain(|_| !at.next().expect("a unit"));
    for u in &mut d.plans[q].units {
        u.waits.clear();
    }
    let u = (0..d.plans[q].units.len())
        .find(|&u| cut(&d, q, u))
        .expect("a slice unit");
    (d, q, u)
}

/// The submitting host's row.
const HOST: u64 = 0;

#[test]
fn every_slice_of_the_two_gpu_load_plan_is_the_slice_kernels() {
    let (d, q, _) = slices();
    let runs = opened(&d, q, HOST).expect("host units");
    let part = |u: usize| {
        let write = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].writes[0];
        write.bounds[2].constant as usize * write.cells[0].width as usize
    };
    for (u, r) in runs.iter().enumerate() {
        // A unit on a GPU, an upload among them, is not this row's; a slice moves its part's bytes.
        let want = (launch(&d, q, u).device == HOST).then(|| Runs::Slice(part(u)));
        assert_eq!(*r, want, "unit {u}");
    }
    assert_eq!(runs.iter().flatten().count(), 450);
}

/// **The host cuts weights in the load plan alone**, so no step plan, which is what a replay is of,
/// has a slice's launch in it. Each slice's launch says one run of a row: two first bytes and five
/// words.
#[test]
fn the_slice_stands_in_the_load_plan_alone_with_five_words() {
    for (gpus, cuts) in [(1, 0), (2, 450)] {
        let p = crate::plans(gpus).expect("the plans");
        let launches = |q: usize| {
            (0..p.deployment.plans[q].units.len()).map(move |u| launch(&p.deployment, q, u))
        };
        let mut seen = 0;
        for (q, out) in p.plans.iter().enumerate() {
            let own: Vec<usize> = launches(q)
                .filter(|l| l.digest == SLICE)
                .map(|l| l.args.len())
                .collect();
            assert!(
                own.is_empty() || out.role == PlanRole::Load,
                "{:?}",
                out.role
            );
            assert!(own.iter().all(|n| *n == 7), "{own:?}");
            seen += own.len();
        }
        assert_eq!(seen, cuts, "{gpus} GPUs");
    }
}

/// The plans with argument `word` of slice unit `u`'s launch, in plan `q`, one larger.
fn changed(d: &DeploymentData, (q, u): (usize, usize), word: usize) -> DeploymentData {
    let mut d = d.clone();
    let c = d.plans[q].units[u].contract.0 as usize;
    let ArgData::Scalar { value, .. } = &mut d.contracts[c].events[0].launches[0].args[word] else {
        unreachable!("a word")
    };
    value.linear.constant += 1;
    d
}

#[test]
fn a_slice_whose_launch_is_not_its_contracts_is_refused() {
    let (d, q, u) = slices();
    // The words after the two pointers: rows, columns, first column, columns kept, width.
    for word in [2, 3, 5, 6] {
        let refused = Err(HostRefusal::OtherContract { unit: u });
        assert_eq!(
            opened(&changed(&d, (q, u), word), q, HOST),
            refused,
            "word {word}"
        );
    }
}

/// The first column is in no view of the contract: each says how many bytes move, not which. The
/// plan's op row says which.
#[test]
fn a_slice_of_other_columns_than_the_op_row_names_is_refused() {
    let (d, q, u) = slices();
    let first = 4;
    let refused = Err(HostRefusal::OtherMeaning { unit: u });
    assert_eq!(opened(&changed(&d, (q, u), first), q, HOST), refused);
    // The same from the row's side: another first column, and another op of the same words.
    let op = d.contracts[d.plans[q].units[u].contract.0 as usize].body[0].op as usize;
    let mut other = d.clone();
    other.policy.ops[op].attributes[2] += 1;
    assert_eq!(opened(&other, q, HOST), refused);
    let mut other = d.clone();
    other.policy.ops[op].id = "coral/concat".into();
    assert_eq!(opened(&other, q, HOST), refused);
}

#[test]
fn a_unit_on_two_rows_is_refused() {
    let (mut d, q, u) = slices();
    let c = d.plans[q].units[u].contract.0 as usize;
    let mut on_gpu = launch(&d, q, u).clone();
    on_gpu.device = 1;
    d.contracts[c].events[0].launches.push(on_gpu);
    assert_eq!(
        opened(&d, q, HOST),
        Err(HostRefusal::MixedOwners { unit: u })
    );
}

#[test]
fn a_host_unit_that_no_kernel_claims_is_refused() {
    // Unit 0 of a serving plan fills a staging slot; the slice kernel does not claim it.
    let d = plans(1);
    assert_eq!(launch(&d, 0, 0).digest, FILL);
    assert_eq!(
        opened(&d, 0, HOST),
        Err(HostRefusal::NoHostKernel { unit: 0 })
    );
}

#[test]
fn the_reading_rows_unit_is_the_read_of_its_exit_fact() {
    for gpus in [1, 2] {
        let d = plans(gpus);
        // The rows: the submitting host, the GPUs, the reading host.
        let reader = gpus + 1;
        let runs = opened(&d, 0, reader).expect("host units");
        let mine: Vec<(usize, Runs)> = runs
            .iter()
            .enumerate()
            .filter_map(|(u, r)| Some((u, (*r)?)))
            .collect();
        let [(u, Runs::Read(x))] = mine[..] else {
            panic!("one read: {mine:?}")
        };
        assert_eq!(launch(&d, 0, u).device, reader);
        let AssertData::Stores { view, .. } = &d.plans[0].exit[x] else {
            panic!("a stored value")
        };
        let read = &d.contracts[d.plans[0].units[u].contract.0 as usize].events[0].reads[0];
        assert_eq!(view.cells[0].buffer, read.cells[0].buffer);
    }
}

#[test]
fn a_row_that_is_no_host_is_refused() {
    let d = plans(1);
    assert_eq!(opened(&d, 0, 1), Err(HostRefusal::NotHost));
    assert_eq!(opened(&d, 0, 9), Err(HostRefusal::NotHost));
}
