//! Which contracts of a deployment run a kernel.
use coral_test_plans::contracts::runs_kernel;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::ids::PlanIx;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_test_plans::read::ReadPlans;
use std::collections::BTreeMap;

/// The contracts of `p` that run a kernel, by the bytes of their keys: the most rows of a step of
/// the class and the catalog entry. A contract in two classes stands at the first.
pub fn contracts_run(p: &ReadPlans) -> Result<BTreeMap<Vec<u8>, (u64, &str)>, String> {
    let d = &p.deployment;
    let mut found = BTreeMap::new();
    for (q, (built, plan)) in p.plans.iter().zip(&d.plans).enumerate() {
        let kernels = plan
            .units
            .iter()
            .map(|u| &d.contracts[u.contract.0 as usize])
            .filter(|c| runs_kernel(d, c));
        let PlanRole::Serving(class) = built.role else {
            assert_eq!(kernels.count(), 0, "{:?} runs a kernel", built.role);
            continue;
        };
        let mut entries = built.kernels.iter();
        for c in kernels {
            let entry = entries.next().ok_or("more kernel units than entries")?;
            let key = key_bytes(d, PlanIx(q as u64), c).ok_or("no key")?;
            found.entry(key).or_insert((class.tokens, entry.as_str()));
        }
        assert_eq!(entries.next(), None, "an entry without a kernel unit");
    }
    Ok(found)
}
