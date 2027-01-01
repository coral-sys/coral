//! **The programs that a start of `tpu-deepseek4` asks for, by its own plans**: each merged unit of
//! a step that launches one, with the arrays that its text is written for. Each unit stands here
//! under a digest of its question; the target's own three programs are in the table of programs.
use crate::v4_arrays::{arrays, program, tables_beside};
use coral_deepseek4_tpu::{catalog, plans, KIND, MODEL, PAGES, PAGE_ROWS, PARTS, REQUESTS};
use coral_kernel_tpu::programs::question_of;
use coral_lowering_stablehlo::layout::ArrayAt;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{ArgWire, DeploymentWire, DeviceKindWire, LaunchWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenFamily;
use coral_planner_lm::merge::{in_programs, merge, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_tcb::digest::sha256;
use std::collections::{BTreeMap, BTreeSet};

/// A unit that launches a program.
pub struct ProgramUnit {
    /// Its plan.
    pub plan: usize,
    /// Its place there.
    pub unit: usize,
    /// The rows of the plan's step.
    pub rows: u64,
    /// The arrays that the program is given, and the tables beside them.
    pub given: Vec<ArrayAt>,
}

/// The target's plans, each step merged, and its programs.
pub struct OwnPrograms {
    /// The plans.
    pub deployment: DeploymentWire,
    /// The programs of the steps, in the plans' order.
    pub units: Vec<ProgramUnit>,
}

/// The target's plans of a published configuration, a unit for each contract.
fn apart(text: &str) -> Plans {
    let config = coral_test_plans::config(text).expect("JSON");
    let model = MODEL.read(config).unwrap_or_else(|e| panic!("{e:?}"));
    let at = Placement {
        device_kind: KIND.target().to_owned() + ":8",
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    plans(&model, &catalog(), &at).unwrap_or_else(|e| panic!("{e}"))
}

/// The arrays of the units of plan `q` before the merge, by the merged plan's own buffers.
fn arrays_before(
    old: &DeploymentWire,
    q: usize,
    buffers: &[Option<BufferIxWire>],
) -> BTreeMap<(u64, u64), ArrayAt> {
    let mut all = BTreeMap::new();
    for (n, unit) in old.plans[q].units.iter().enumerate() {
        let mut events = old.contracts[unit.contract.0 as usize].events.iter();
        if !events.any(|e| e.launches.iter().any(|l| program(l).is_some())) {
            continue;
        }
        let own = arrays(old, q, n).unwrap_or_else(|e| panic!("{e}"));
        for a in own.arrays {
            if let Some(buffer) = buffers[a.buffer.0 as usize] {
                let a = ArrayAt { buffer, ..a };
                let had = all.entry((buffer.0, a.offset)).or_insert_with(|| a.clone());
                assert_eq!(
                    had.array, a.array,
                    "plan {q} unit {n}: two arrays at one place"
                );
            }
        }
    }
    all
}

/// The programs of the steps of a published configuration.
pub fn own_programs(text: &str) -> OwnPrograms {
    let old = apart(text);
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).expect("a merged unit has a launch")
    };
    let how = merge(apart(text), &|_| Merging::WholeStep, &one);
    let how = how.unwrap_or_else(|e| panic!("{e:?}")).how;
    let digest = |unit: &_, buffers| Some(sha256(question_of(unit, buffers)?.as_bytes()));
    let now = in_programs(apart(text), &|_| Merging::WholeStep, &digest);
    let now = now.unwrap_or_else(|e| panic!("{e:?}"));
    let d = now.deployment;
    let mut units = vec![];
    for (q, out) in now.plans.iter().enumerate() {
        let PlanRole::Serving(size) = out.role else {
            continue;
        };
        let all = arrays_before(&old.deployment, q, &how[q].buffers);
        for (n, unit) in d.plans[q].units.iter().enumerate() {
            let c = &d.contracts[unit.contract.0 as usize];
            let launches = || c.events.iter().flat_map(|e| &e.launches);
            let on_the_mesh = |l: &LaunchWire| {
                let kind = &d.devices[l.device as usize].kind;
                l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
            };
            if !launches().any(on_the_mesh) {
                continue;
            }
            // Those that the unit is given: an array of another unit, which lies over a table that
            // no program is given, would hide it.
            let args = launches().flat_map(|l| &l.args).filter_map(|a| match a {
                ArgWire::Ptr { buffer, offset } => Some((buffer.0, offset.linear.constant as u64)),
                _ => None,
            });
            let args: BTreeSet<(u64, u64)> = args.collect();
            let mut given: Vec<ArrayAt> =
                args.iter().filter_map(|at| all.get(at).cloned()).collect();
            given.extend(tables_beside(c, &given, size));
            units.push(ProgramUnit {
                plan: q,
                unit: n,
                rows: size.tokens,
                given,
            });
        }
    }
    OwnPrograms {
        deployment: d,
        units,
    }
}
