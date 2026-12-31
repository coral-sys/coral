//! Which plans of the real Llama 3.1 8B launch the prefix prefill kernel, on one and on two MI210s:
//! those of one request's prompt alone, and no other. Its launch grid counts the requests, and a
//! class of one request has 1 there: over a grid of 32 requests with 31 of them empty the kernel is
//! five times slower than the unified one.
use crate::plans;
use coral_kernel_mi210::binaries::code::{
    PFX_FWD_BF16_QH16_KVH4_D128_P16, PFX_FWD_BF16_QH32_KVH8_D128_P16,
};
use coral_kernel_mi210::declared::table_digest_of;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::binary::Binary;
use coral_test_plans::read::ReadPlan;

/// The attention units of each plan: as many as the model has layers on each GPU.
const LAYERS: usize = 32;

/// A serving plan that launches the kernel: its requests and its rows, how often it does, and the
/// first word of each grid, `None` when it is no constant.
#[derive(Debug, PartialEq)]
struct Launches {
    requests: u64,
    rows: u64,
    count: usize,
    grids: Vec<Option<i64>>,
}

fn launches(plans: &[ReadPlan], d: &DeploymentData, e: &Binary) -> Vec<Launches> {
    let code = table_digest_of(e.entry).expect("in the table");
    let mut out = vec![];
    for (p, plan) in plans.iter().zip(&d.plans) {
        let PlanRole::Serving(b) = &p.role else {
            continue;
        };
        let units = plan
            .units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
        let grids: Vec<Option<i64>> = units
            .flat_map(|ev| &ev.launches)
            .filter(|l| l.digest == code)
            .map(|l| {
                let g = &l.grid[0];
                (g.words.is_empty()
                    && g.linear.terms.is_empty()
                    && g.linear.stride_terms.is_empty())
                .then_some(g.linear.constant)
            })
            .collect();
        if !grids.is_empty() {
            let count = grids.len();
            let mut grids = grids;
            grids.dedup();
            out.push(Launches {
                requests: b.requests,
                rows: b.tokens,
                count,
                grids,
            });
        }
    }
    out
}

#[test]
fn a_prompt_alone_and_no_other_record_runs_the_prefix_kernel() -> Result<(), String> {
    let of = |rows: &[u64], gpus: usize| -> Vec<Launches> {
        rows.iter()
            .map(|&rows| Launches {
                requests: 1,
                rows,
                count: LAYERS * gpus,
                grids: vec![Some(1)],
            })
            .collect()
    };
    let long = [384, 512, 768, 1024, 1536, 2048];
    // One GPU leaves 256 rows to the unified kernel, which is faster there on a prompt's first
    // record; two GPUs leave it those from 1,024 on, in its build with 128 rows a block.
    let (one, two) = (plans(1)?, plans(2)?);
    assert_eq!(
        launches(
            &one.plans,
            &one.deployment,
            &PFX_FWD_BF16_QH32_KVH8_D128_P16
        ),
        of(&long, 1)
    );
    assert_eq!(
        launches(
            &two.plans,
            &two.deployment,
            &PFX_FWD_BF16_QH16_KVH4_D128_P16
        ),
        of(&[256, 384, 512, 768], 2)
    );
    Ok(())
}

/// Planted: the grid of one launch counts 32 requests. The test above would find it.
#[test]
fn a_grid_of_32_requests_is_seen() -> Result<(), String> {
    let one = plans(1)?;
    let mut d = one.deployment.clone();
    let code = table_digest_of(PFX_FWD_BF16_QH32_KVH8_D128_P16.entry).ok_or("not in the table")?;
    let l = d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.launches)
        .find(|l| l.digest == code);
    l.ok_or("no launch of the kernel")?.grid[0].linear.constant = 32;
    let found = launches(&one.plans, &d, &PFX_FWD_BF16_QH32_KVH8_D128_P16);
    assert!(
        found.iter().any(|l| l.grids.contains(&Some(32))),
        "{found:?}"
    );
    Ok(())
}
