//! What the engine's pinned ingress asks of a load plan (`facts_given`), over the real plans: Llama
//! 3.1 8B on one GPU and on two, the tiny plans and the block-diffusion plans. For each entry fact
//! of the load plan some host unit of the plan has a source that starts at the fact's buffer and is
//! as long as the whole tensor. A cut weight's units are held to the same: each reads the whole
//! weight and keeps its part.
//!
//! This is a test, over a made-up frame, of the half of `facts_given` that a plan decides. The
//! other half is the session's: that the unit is given the tensor's own bytes
//! (`tests/llama/record_works.rs` shows that for one cut and one whole weight), and that a run's
//! log has the unit.
use crate::staged_alone::{deployments, events};
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_runner::host_units::{host_units, HostUnits, HostWork};
use coral_runtime_runner::loader::entry::whole_array;
use coral_runtime_runner::runner::plan_events::{Doing, UploadFrom};
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_model_diffusion::graph::BlockDiffusion;
use coral_planner_block_diffusion::plan::HOST;
use coral_model_llama31::Llama31;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_dataflow::kept_stated::weight_file_x;
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::read;
use coral_plan_devices::staging::staging_bytes;
use coral_runtime_plugin::plugin::backend::{HostKernel, InvocationFrame};
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::loads::{read_other, readers};
use coral_test_plans::{block, config, tiny, Codecs, Ops};

/// A host unit's source: its row, first byte and length.
type Source = (u64, u64, u64);

/// The model of a deployment of [`deployments`].
fn model(name: &str) -> ModelData {
    let r = match name {
        "8B one GPU" | "8B two GPUs" => {
            read::model(&Llama31, config(EIGHT_B).expect("a configuration"))
        }
        "tiny paged" => read::model(&Llama31, tiny::config()),
        "tiny" => return model_of(tiny::embed::model(4).expect("a model").data),
        "block" => read::model(&BlockDiffusion, block::config(6)),
        other => panic!("no model for {other}"),
    };
    r.expect("a model")
}

/// Buffer `b` starts at `(b + 1) << 32` on its row, past every weight before it.
fn frame(d: &DeploymentData, q: usize) -> InvocationFrame {
    let f = &d.plans[q].frame;
    let row = |b: usize| f.allocs[f.buffers[b].alloc as usize].device;
    InvocationFrame {
        bases: (0..f.buffers.len())
            .map(|b| (b as u64, row(b), (b as u64 + 1) << 32))
            .collect(),
        params: f
            .params
            .iter()
            .enumerate()
            .map(|(i, r)| (i as u64, r.1))
            .collect(),
    }
}

/// The source of each host unit of plan `q` that kernel `k` runs.
fn sources<K: HostKernel<CpuBackend>>(
    k: &K,
    hu: &HostUnits<K::Unit>,
    d: &DeploymentData,
    q: usize,
) -> Vec<Source> {
    let at = frame(d, q);
    let units = (0..d.plans[q].units.len()).filter_map(|u| match hu.work(u)? {
        HostWork::Kernel(n) => Some(n),
        HostWork::Read(_) => None,
    });
    let source = |n: usize| {
        let (src, _) = k
            .bind(&hu.own()[n], &at)
            .expect("the unit runs at this frame");
        (src.device_id(), src.base_addr(), src.length())
    };
    units.map(source).collect()
}

/// The sources with the slice kernel asked first, or the fill kernel.
fn both(d: &DeploymentData, q: usize, slice_first: bool) -> Vec<Source> {
    check_input_bounds(d, &mut 0).expect("indices in bounds");
    if slice_first {
        let k = HostKernels {
            first: HostSliceKernel,
            second: FillKernel,
        };
        let hu =
            host_units::<Ops, Codecs, CpuBackend, _, _>(&k, d, q, HOST).expect("the host units");
        sources(&k, &hu, d, q)
    } else {
        let k = HostKernels {
            first: FillKernel,
            second: HostSliceKernel,
        };
        let hu =
            host_units::<Ops, Codecs, CpuBackend, _, _>(&k, d, q, HOST).expect("the host units");
        sources(&k, &hu, d, q)
    }
}

/// The plan whose entry states weights on a host row.
fn load_plan(d: &DeploymentData) -> usize {
    let loads = |q: &usize| {
        let entry = &d.plans[*q].entry;
        !entry.is_empty() && entry.iter().all(|a| weight_file_x(d, *q, a, &mut 0))
    };
    (0..d.plans.len()).find(loads).expect("a load plan")
}

/// The entry facts of load plan `q` that no source of `given` serves: none starts at the fact's
/// buffer with the length of the fact's whole tensor.
fn unmet(d: &DeploymentData, q: usize, m: &ModelData, given: &[Source]) -> Vec<usize> {
    let at = frame(d, q);
    let served = |x: usize| {
        let fact = &d.plans[q].entry[x];
        let l = whole_array(fact).expect("a plain array");
        let AssertData::Stores { target, .. } = fact else {
            panic!("a stored value")
        };
        let source = m
            .weights
            .iter()
            .find(|w| w.node == target.node.base)
            .expect("a weight's row");
        let width = match source.dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            other => panic!("no width for {other}"),
        };
        let (_, on, base) = at.bases[l.buffer as usize];
        given.contains(&(
            on,
            base,
            width
                * source
                    .tensors
                    .iter()
                    .map(|t| t.shape.iter().product::<u64>())
                    .sum::<u64>(),
        ))
    };
    (0..d.plans[q].entry.len())
        .filter(|&x| !served(x))
        .collect()
}

#[test]
fn every_weight_of_every_load_plan_is_read_whole_by_a_host_unit() {
    for (name, d) in deployments() {
        let (q, m) = (load_plan(&d), model(name));
        assert_eq!(
            d.plans[q].entry.len(),
            m.weights.len(),
            "{name}: one entry fact a weight"
        );
        let given = both(&d, q, true);
        assert_eq!(unmet(&d, q, &m, &given), Vec::<usize>::new(), "{name}");
        assert_eq!(
            given,
            both(&d, q, false),
            "{name}: the order of the two host kernels"
        );
        // No upload reads a weight's own buffer: each reads a slot that a host unit filled.
        let direct = |x: &Doing| matches!(x, Doing::Upload { from, .. } if !matches!(from, UploadFrom::Unit { .. }));
        assert!(
            !events(&d, q).events.iter().any(|e| direct(&e.doing)),
            "{name}"
        );
        let ints: Vec<i64> = d.plans[q].frame.params.iter().map(|p| p.1).collect();
        let gpus = (0..d.devices.len() as u64)
            .filter(|x| d.plans[q].frame.allocs.iter().any(|a| a.device == *x));
        let staged: Vec<(u64, u64)> = gpus
            .map(|x| (x, staging_bytes(&d, q, &ints, x).expect("sizes")))
            .filter(|s| s.1 > 0)
            .collect();
        let k: std::collections::BTreeSet<u64> =
            d.plans[q].units.iter().map(|u| u.contract.0).collect();
        println!(
            "{name}: load plan of {} units, {} contracts; {} host units; staging bytes by device {staged:?}, in all {}",
            d.plans[q].units.len(),
            k.len(),
            given.len(),
            staged.iter().map(|s| s.1).sum::<u64>()
        );
    }
}

/// The controls: one weight whose host units are gone, or read the buffer of another weight of its
/// size, is the one that is not met. On two GPUs for a weight that both read whole and for one that
/// is cut.
#[test]
fn a_weight_without_its_host_unit_is_not_met() {
    for (name, d) in deployments()
        .into_iter()
        .filter(|(n, _)| n.starts_with("8B"))
    {
        let (q, m) = (load_plan(&d), model(name));
        let layout = |x: usize| {
            let l = whole_array(&d.plans[q].entry[x]).expect("a plain array");
            (l.buffer, l.count)
        };
        let facts = d.plans[q].entry.len();
        let is_cut = |x: usize| {
            let c = |u: usize| &d.contracts[d.plans[q].units[u].contract.0 as usize];
            readers(&d, q, layout(x).0)
                .iter()
                .any(|&u| !c(u).body.is_empty())
        };
        for cut in if name == "8B one GPU" {
            vec![false]
        } else {
            vec![false, true]
        } {
            // Two weights of one size, of the kind asked for.
            let pair =
                |x: usize| (x + 1..facts).find(|&y| is_cut(y) == cut && layout(x).1 == layout(y).1);
            let (x, y) = (0..facts)
                .filter(|&x| is_cut(x) == cut)
                .find_map(|x| Some((x, pair(x)?)))
                .expect("a pair");
            let units = readers(&d, q, layout(x).0);
            assert_eq!(
                units.len(),
                if name == "8B one GPU" { 1 } else { 2 },
                "one host unit a GPU"
            );

            let mut other = d.clone();
            units
                .iter()
                .for_each(|&u| read_other(&mut other, q, u, layout(y).0));
            assert_eq!(
                unmet(&other, q, &m, &both(&other, q, true)),
                [x],
                "{name}: another weight's bytes"
            );

            let mut gone = d.clone();
            let mut u = 0..;
            gone.plans[q]
                .units
                .retain(|_| !units.contains(&u.next().expect("a number")));
            assert_eq!(
                unmet(&gone, q, &m, &both(&gone, q, true)),
                [x],
                "{name}: no host unit"
            );
        }
    }
}
