//! The user's session against the tokens of the model's rule, which a plain loop works out with
//! nothing of Coral's; and three things that have to be caught. Test runs, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral::author::session::OpenRefusedWire;
use coral::plan::catalog::StepsWire;
use external_session_run::kernels::{catalog, neighbours_lookup, Kernel};
use external_session_run::model::{by_the_rule, model, next};
use external_session_run::{gaps, opens, run, Ask, Opens};

/// Two requests of other lengths, whose last tokens are not the same.
fn two() -> [Ask; 2] {
    [
        Ask {
            prompt: vec![7, 1, 2],
            most: 5,
        },
        Ask {
            prompt: vec![0, 9],
            most: 6,
        },
    ]
}

fn expected_tokens(asked: &[Ask]) -> Vec<Vec<u32>> {
    asked
        .iter()
        .map(|a| by_the_rule(&a.prompt, a.most as usize))
        .collect()
}

/// The rule by hand, so that the loop that all is compared with is itself held against something.
#[test]
fn the_rule_is_what_is_said_of_it() {
    assert_eq!(by_the_rule(&[7, 1, 2], 5), [13, 4, 7, 6, 1]);
    let mut all: Vec<u32> = (0..16).map(next).collect();
    all.sort_unstable();
    assert_eq!(
        all,
        (0..16).collect::<Vec<_>>(),
        "each token comes behind one other"
    );
}

/// **A kernel covers every step of the model at every size of a record**, before any plan is made.
#[test]
fn the_kernels_cover_the_model() {
    assert_eq!(
        gaps(&model().expect("a model"), &catalog()),
        Vec::<String>::new()
    );
}

/// The same check of kernels that lack one: the sampler is listed for every step, and is wanted for
/// those that give a token. The line names the node and the steps.
#[test]
fn a_kernel_for_other_steps_is_named_as_missing() {
    let mut other = catalog();
    let sampler = other
        .entries
        .iter_mut()
        .find(|e| e.id == Kernel::Sample.name())
        .expect("the sampler");
    sampler.covers.ops[0].steps = StepsWire::All;
    let model = model().expect("a model");
    let missing = gaps(&model, &other);
    println!("{missing:?}");
    let node = format!(
        "Compute({:?}) for the steps that give a token",
        model.graph.emitting[0]
    );
    assert!(
        missing.len() == 1 && missing[0].contains(&node) && missing[0].contains("coral/sample")
    );
}

#[test]
fn two_requests_at_once_are_given_the_tokens_of_the_rule() {
    let got = run(opens(), Kernel::Lookup.work(), &two())
        .unwrap_or_else(|e| panic!("no session: {:?}", e.why));
    println!("{got:?}");
    assert_eq!(got, expected_tokens(&two()));
}

/// **A wrong output is caught.** Coral believes what a kernel is declared to do, so it cannot see
/// this fault; the tokens show it. It also shows that the two requests ran in one record: alone, a
/// row has no neighbour's token to take.
#[test]
fn a_kernel_that_reads_the_neighbours_row_gives_other_tokens() {
    let got = run(opens(), neighbours_lookup, &two())
        .unwrap_or_else(|e| panic!("no session: {:?}", e.why));
    println!("{got:?}, and right is {:?}", expected_tokens(&two()));
    for (wrong, right) in got.iter().zip(expected_tokens(&two())) {
        assert_ne!(*wrong, right);
    }
}

/// The start refuses `opens` by a check of its plan, with the device at rest.
fn refused(opens: Opens) -> (String, String) {
    let Err(refused) = run(opens, Kernel::Lookup.work(), &two()) else {
        panic!("it started")
    };
    println!("{:?}", refused.why);
    assert!(refused.at_rest);
    let OpenRefusedWire::Plan { rule, why, .. } = refused.why else {
        panic!("refused, and not for its plan")
    };
    (rule, why)
}

/// The place of the look-up's contract in the plans.
fn lookup(opens: &Opens) -> usize {
    let is = |o: &Option<_>| {
        o.as_ref()
            .is_some_and(|o: &coral::plan::catalog::DeclarationOriginWire| {
                o.name == Kernel::Lookup.name()
            })
    };
    opens
        .open
        .declaration_origins
        .iter()
        .position(is)
        .expect("the plans look a token up")
}

/// **A wrong plan is refused**: it says of the numbers of each row that they are those of the row
/// behind it.
#[test]
fn a_plan_that_takes_the_next_rows_numbers_is_refused() {
    let mut opens = opens();
    let at = lookup(&opens) as u64;
    let units = opens.open.plan.plans.iter_mut().flat_map(|p| &mut p.units);
    let mut changed = 0;
    for u in units.filter(|u| u.contract.0 == at) {
        u.binding.outputs[0].index.linear.constant += 1;
        changed += 1;
    }
    assert!(changed > 0);
    refused(opens);
}

/// **A plan whose kernel nobody declares is refused**: it names a row of the declaration that is
/// not there.
#[test]
fn a_plan_with_a_kernel_that_is_not_declared_is_refused() {
    let mut opens = opens();
    let at = lookup(&opens);
    opens.open.declaration_origins[at]
        .as_mut()
        .expect("the look-up's")
        .variant = 1;
    refused(opens);
}
