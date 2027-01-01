//! **What startup asks of a kernel's build, asked of every H100 target**, on each number of GPUs
//! that it has an entry for, with the plans that a start without `--pages` builds: that a file has
//! the code, that a block's shared memory does, that no launch wants a cluster which the card has
//! not, and that each tensor map lies inside its buffer. DeepSeek-V4's plans are of a model with
//! one layer of each make. No GPU is opened. `h100_plans_asked` of the fake driver plants the
//! refusals one by one.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_gpu::backend::marks::asked_of;
use coral_backend_gpu::table::kernel_digest;
use coral_plan_ir::data::{CellData, DeploymentData, LinearData, VarData};
use coral_server_startup::{Application};
use coral_test_plans::h100_files::{kernels_of, products_of};
use coral_test_plans::read::ReadPlans;

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the models beside the plans, and DeepSeek-V4 whole"
)]
mod as_started;
#[path = "../support/marked_pointers.rs"]
mod marked_pointers;
use marked_pointers::each_is_asked;

/// The shared memory of an H100's block, in bytes.
const MOST_SHARED: u32 = 232_448;
/// The most blocks of a cluster on an H100.
const MOST_TOGETHER: u32 = 8;

/// The most that `x` is under a plan's parameter ranges. `None`: it hangs on something else than
/// parameters.
fn most(x: &LinearData, params: &[(i64, i64)]) -> Option<i64> {
    let term = |(by, v): &(i64, VarData)| match v {
        VarData::Param(p) => params
            .get(usize::try_from(p.0).ok()?)
            .map(|(lo, hi)| (by * lo).max(by * hi)),
        _ => None,
    };
    if !x.stride_terms.is_empty() {
        return None;
    }
    x.terms
        .iter()
        .map(term)
        .sum::<Option<i64>>()
        .map(|t| t + x.constant)
}

/// **The list of a last choice among parts is written for every row that a step can have**, by the
/// range in each built plan's own frame: each launch that writes a list writes at least that many
/// rows. How many such units there are.
fn lists_cover_their_steps(d: &DeploymentData) -> Result<usize, String> {
    let mut found = 0;
    for (n, plan) in d.plans.iter().enumerate() {
        for unit in &plan.units {
            let c = &d.contracts[unit.contract.0 as usize];
            if !c
                .body
                .iter()
                .any(|b| d.policy.ops[b.op as usize].id == "coral/choice-of-parts")
            {
                continue;
            }
            found += 1;
            let rows = most(&c.items.linear, &plan.frame.params)
                .ok_or(format!("plan {n}: its items are no number"))?;
            for o in &c.outputs {
                let live = o
                    .view
                    .bounds
                    .first()
                    .and_then(|b| most(b, &plan.frame.params));
                let buffers = |cells: &[CellData]| {
                    cells
                        .iter()
                        .map(|c| (c.buffer.0, c.width))
                        .collect::<Vec<_>>()
                };
                let writes = c.events.iter().flat_map(|e| &e.writes);
                let writes = writes.filter(|w| buffers(&w.cells) == buffers(&o.view.cells));
                let written = writes
                    .filter_map(|w| w.bounds.first().and_then(|b| most(b, &[])))
                    .max();
                if rows < 1 || live != Some(rows) || written.is_none_or(|w| w < rows) {
                    return Err(format!(
                        "plan {n}: {live:?} live rows of {rows}, {written:?} written"
                    ));
                }
            }
        }
    }
    Ok(found)
}

/// Asks it of `target`; and once more with one of its kernels gone, which has to be refused.
fn ask(target: &Application, config: &str) -> Result<(), String> {
    let gpus = target.config.world.devices;
    let d = ReadPlans::from(as_started::started(target, config)?.plans).deployment;
    let (mut kernels, products) = (kernels_of(&d)?, products_of(&d)?);
    println!(
        "{} on {} GPUs: {} kernels, {} products",
        target.name,
        gpus,
        kernels.len(),
        products.len()
    );
    asked_of(&kernels, &products, &d, MOST_SHARED, MOST_TOGETHER)?;
    let far = each_is_asked(&d, (&kernels, &products), |d| {
        asked_of(&kernels, &products, d, MOST_SHARED, MOST_TOGETHER)
    })?;
    println!(
        "{} on {gpus} GPUs: {} pointers with 32-bit offsets, each refused past its reach: {far:?}",
        target.name,
        far.len()
    );
    let lists = lists_cover_their_steps(&d)?;
    println!(
        "{} on {} GPUs: {lists} last choices among parts",
        target.name, gpus
    );
    if lists > 0 {
        let mut longer = d.clone();
        longer
            .plans
            .iter_mut()
            .flat_map(|p| p.frame.params.get_mut(1))
            .for_each(|r| r.1 += 1);
        if lists_cover_their_steps(&longer).is_ok() {
            return Err("a step of one row more than its class was not seen".to_string());
        }
    }
    // Two names may have one launch: the file goes with each that has its launch.
    let gone = kernels.pop().ok_or("no kernel was found")?;
    kernels.retain(|k| kernel_digest(k) != kernel_digest(&gone));
    match asked_of(&kernels, &products, &d, MOST_SHARED, MOST_TOGETHER) {
        Err(why) if why.contains("no file that was opened has the code of a launch") => Ok(()),
        other => Err(format!("without {}: {other:?}", gone.manifest)),
    }
}

#[test]
fn startup_takes_the_kernels_of_every_target() -> Result<(), String> {
    let targets = as_started::on_card("h100")?;
    let wrong: Vec<String> = std::thread::scope(|s| {
        let asked: Vec<_> = targets
            .iter()
            .map(|(t, c)| {
                s.spawn(move || {
                    let gpus = t.config.world.devices;
                    ask(t, c).map_err(|why| format!("{} on {gpus} GPUs: {why}", t.name))
                })
            })
            .collect();
        assert!(asked.len() >= targets.len(), "a target without an entry");
        asked
            .into_iter()
            .filter_map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err("a panic".to_string()))
                    .err()
            })
            .collect()
    });
    wrong
        .is_empty()
        .then_some(())
        .ok_or_else(|| wrong.join("\n"))
}
