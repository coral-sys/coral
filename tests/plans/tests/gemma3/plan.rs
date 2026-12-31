//! The plan verifier on the paged plans of the tiny Gemma 3: it accepts them as they are, and
//! refuses them with one thing changed.
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::{ContractData, DeploymentData};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_units::key_forms::PORT_KEY;
use coral_plan_units::unit::GRAPH;
use coral_plan_devices::declared::no_origin;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_test_plans::authors::gemma3::model;
use coral_cpu_kernels::catalog;
use coral_test_plans::gemma3::{build_paged, build_model, token_model, CLASSES, PAGES};
use coral_test_plans::made_up;
use coral_test_plans::read::facts_by_word;

/// What the plan verifier says of an operator row that differs from the model's.
const OTHER_OPERATOR: &str = "operation number means something else in the plan than in the model";

fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(model().expect("model").data), d).err()
}

#[test]
fn verify_plan_accepts_the_paged_plans() {
    let plans = build_paged().expect("plans");
    assert_eq!(refusal(&plans.deployment), None);
    assert!(
        plans.deployment.plans.len() > CLASSES.len(),
        "the load plan and the table's updates too"
    );
    let found: Vec<_> = plans.deployment.plans.iter().map(facts_by_word).collect();
    println!("facts that a word finds, and those about a page: {found:?}");
    assert!(
        found[0].0 > 0 && found.iter().all(|(words, pages)| words == pages),
        "{found:?}"
    );
}

/// The row of the operator `id` whose words `is` picks.
fn row(d: &DeploymentData, id: &str, is: impl Fn(&[u64]) -> bool) -> u64 {
    d.policy
        .ops
        .iter()
        .position(|r| r.id == id && is(&r.attributes))
        .expect("a row of the operator") as u64
}

/// Planted: every kernel that should compute one operator row computes another.
#[test]
fn a_kernel_of_another_setting_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let window = row(&d, "coral/attention-scaled", |w| w[4] == 2);
    let whole = row(&d, "coral/attention-scaled", |w| w[4] == 1);
    let (of_q, of_k) = (
        row(&d, "coral/rms-norm-plus-one", |w| w[0] == 6),
        row(&d, "coral/rms-norm-plus-one", |w| w[0] == 2),
    );
    for (from, to) in [(window, whole), (whole, window), (of_q, of_k)] {
        let mut wrong = d.clone();
        let mut changed = 0;
        for b in wrong
            .contracts
            .iter_mut()
            .flat_map(|c| &mut c.body)
            .filter(|b| b.op == from)
        {
            b.op = to;
            changed += 1;
        }
        assert!(changed > 0, "row {from} is computed by no kernel");
        let refused = refusal(&wrong);
        let by = matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::Bindings,
                cause: GRAPH,
                ..
            })
        );
        assert!(by, "row {to} for {from}: {refused:?}");
    }
}

/// Words of an operator row, each by its place.
type Words = &'static [(usize, u64)];

/// Planted: the plans' own table of operators says another number than the model does.
#[test]
fn another_number_in_an_operators_words_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let at = |id: &str, is: fn(&[u64]) -> bool| row(&d, id, is) as usize;
    let changes: [(&str, usize, Words); 4] = [
        (
            "a window of 4",
            at("coral/attention-scaled", |w| w[4] == 2),
            &[(5, 4)],
        ),
        (
            "the head's size for the divisor",
            at("coral/attention-scaled", |w| w[4] == 1),
            &[(8, 8)],
        ),
        (
            "a scale of 1",
            at("coral/scale", |_| true),
            &[(1, 1), (2, 1)],
        ),
        (
            "another epsilon",
            at("coral/rms-norm-plus-one", |w| w[0] == 1),
            &[(3, 100_000)],
        ),
    ];
    for (what, op, words) in changes {
        let mut wrong = d.clone();
        for (word, value) in words {
            assert_ne!(wrong.policy.ops[op].attributes[*word], *value, "{what}");
            wrong.policy.ops[op].attributes[*word] = *value;
        }
        let refused = refusal(&wrong);
        let by = matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::Model,
                cause: OTHER_OPERATOR,
                ..
            })
        );
        assert!(by, "{what}: {refused:?}");
    }
}

/// Planted: no origin for the kernels that compute `coral/scale`. The library has the operator, and
/// `verify_plan` accepts the plans; the check of the whole deployment, which a startup asks for,
/// refuses them for want of a declaration. With each contract declared, it accepts.
#[test]
fn an_operator_without_a_declared_kernel_is_refused() {
    let d = build_paged().expect("plans").deployment;
    let model = model_of(model().expect("model").data);
    let refused = |origins| {
        verify_deployment::<LmLibrary<made_up::Kernels>>(&model, &d, &origins_of(origins)).err()
    };
    let whole = made_up::origins(&d).expect("origins");
    assert_eq!(refused(whole.clone()), None);

    let scales = |c: &ContractData| {
        c.body
            .iter()
            .any(|n| d.policy.ops[n.op as usize].id == "coral/scale")
    };
    let left: Vec<_> = whole
        .iter()
        .zip(&d.contracts)
        .map(|(o, c)| o.clone().filter(|_| !scales(c)))
        .collect();
    let (left_of, all) = (
        left.iter().flatten().count(),
        whole.iter().flatten().count(),
    );
    assert!(0 < left_of && left_of < all, "{left_of} of {all} left");
    let why = refused(left);
    let by = matches!(&why, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause, .. }) if *cause == no_origin());
    assert!(by, "{why:?}");
}

/// Planted: every layer in the store that keeps all pages, and the layers with a window by the
/// kernel for those without one, whose port names every step. The pages are all there, and still it
/// is refused at the port, so no kernel reads a step that the graph does not give it.
#[test]
fn a_kernel_that_asks_for_every_step_is_refused_where_the_graph_reads_the_last() {
    let every_step = catalog()
        .by_id("coral.cpu/paged-attention-scaled-f32")
        .expect("the kernel")
        .build;
    let mut in_one = token_model().expect("a model");
    in_one.stores.truncate(1);
    in_one.regions.iter_mut().for_each(|r| r.store = 0);
    let plans = build_model(&in_one, &[PAGES], |kernels| {
        let after = kernels
            .entries
            .iter_mut()
            .find(|e| e.id == "coral.cpu/slid-attention-scaled-f32");
        after.expect("the kernel behind a window").build = every_step;
    });
    let refused = refusal(&plans.expect("plans").deployment);
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::KeyForms,
                cause: PORT_KEY,
                ..
            })
        ),
        "{refused:?}"
    );
}
