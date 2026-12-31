//! **`verify_plan` over parts of a deployment's plans, side by side**, for the targets whose plans
//! take a minute all at once ([`by_class`], [`verified_check_by_check`]). The verifier asks most of
//! what it asks of each plan by itself, and that needs each plan once; what it asks across plans is
//! asked of all of them.
use crate::asks::joined;
use crate::copy_plans::refusals_side_by_side;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_units::model_match::check_model;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::verify::verify_plan;

/// The parts of a server's plans, for [`verified_in`]: the classes of records are dealt into six
/// parts, a class with all its plans, and each part also has every plan that is of no class (the
/// load, the updates, the copies, what makes a value). So each plan stands beside each one that
/// copies. A server with draft tokens, whose passes make the most plans, has several classes in a
/// part; the tests of its own folder ask all its plans at once, without those that copy
/// (`the_plan_verifier_accepts_model_and_drafter_together`). The target with pictures is asked by
/// [`verified_check_by_check`].
pub fn by_class(p: &Plans) -> Vec<Vec<usize>> {
    const PARTS: usize = 6;
    let class = |q: usize| match &p.plans[q].role {
        PlanRole::Serving(c) | PlanRole::Using(c) | PlanRole::Proposes { after_class: c, .. } => {
            Some(*c)
        }
        _ => None,
    };
    let mut classes: Vec<_> = vec![];
    (0..p.plans.len()).filter_map(class).for_each(|c| {
        if !classes.contains(&c) {
            classes.push(c);
        }
    });
    let part = |q: usize| {
        class(q)
            .and_then(|c| classes.iter().position(|x| *x == c))
            .map(|n| n % PARTS)
    };
    (0..PARTS)
        .map(|a| {
            (0..p.plans.len())
                .filter(|q| part(*q).is_none_or(|n| n == a))
                .collect()
        })
        .collect()
}

/// In how many groups the plans stand for the check that looks at each by itself.
const GROUPS: usize = 6;

/// **Every check of `verify_plan`, each once and side by side**, for plans that take the verifier a
/// minute: whatever it asks of the plans is asked of all of them at once, by the very checks
/// (`refusals_side_by_side`), but for the one that looks at each plan by itself, for which they
/// stand in [`GROUPS`] groups. What it asks of the graph, the certificate and the library alone,
/// `verify_plan` itself says over one plan. A new check of the verifier fails a test of its crate
/// (`a_new_check_is_asked_check_by_check_too`) until somebody has looked here.
///
/// # Errors
/// What the checks say no to.
pub fn verified_check_by_check<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
) -> Result<(), String> {
    let groups: Vec<_> = (0..GROUPS)
        .map(|g| with_plans(d, (g..d.plans.len()).step_by(GROUPS)))
        .collect();
    assert_eq!(
        groups.iter().map(|g| g.plans.len()).sum::<usize>(),
        d.plans.len(),
        "each plan in one group"
    );
    std::thread::scope(|s| {
        let one = s.spawn(|| verified_in::<L>(model, d, &[vec![0]]));
        let codecs = s.spawn(|| {
            check_model(model, d, &mut 0).map_err(|why| format!("all plans at once: {why:?}"))
        });
        let said = refusals_side_by_side::<L>(d, &groups)?;
        joined(one)?;
        joined(codecs)?;
        said.is_empty()
            .then_some(())
            .ok_or_else(|| format!("all plans at once: {said:?}"))
    })
}

/// `d` with those of its plans alone.
fn with_plans(d: &DeploymentData, plans: impl Iterator<Item = usize>) -> DeploymentData {
    DeploymentData {
        policy: d.policy.clone(),
        devices: d.devices.clone(),
        reference_graph: d.reference_graph.clone(),
        cert: d.cert.clone(),
        contracts: d.contracts.clone(),
        plans: plans.map(|q| d.plans[q].clone()).collect(),
    }
}

/// `verify_plan` over each of `runs`, side by side.
pub fn verified_in<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
    runs: &[Vec<usize>],
) -> Result<(), String> {
    let one = |run: &[usize]| {
        println!("{} of {} plans", run.len(), d.plans.len());
        let some = with_plans(d, run.iter().copied());
        verify_plan::<L>(model, &some)
            .map(|_| ())
            .map_err(|why| format!("plans {run:?}, by their place here: {why:?}"))
    };
    std::thread::scope(|s| {
        let runs: Vec<_> = runs.iter().map(|run| s.spawn(move || one(run))).collect();
        runs.into_iter().try_for_each(joined)
    })
}
