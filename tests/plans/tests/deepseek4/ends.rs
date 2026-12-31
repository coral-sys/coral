//! **What the plan verifier refuses of a plan that keeps a value once in a block and reads the
//! closed blocks alone** (`Ends(k)`): each fault is planted in the plan that it takes.
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_model_deepseek4::config::{DeepSeek4Config, EntrySight};
use coral_model_deepseek4::DeepSeek4Model;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::deepseek4::{Tiny, V4Library};

/// The contract that writes a value at the ends of blocks: it has an output with a pin.
fn writes(d: &DeploymentData) -> usize {
    d.contracts
        .iter()
        .position(|c| c.outputs.iter().any(|o| o.pin.is_some()))
        .expect("a packed write")
}

/// The contract that counts the closed blocks: it computes nothing and leaves facts.
fn counts(d: &DeploymentData) -> usize {
    let is = |c: &coral_plan_ir::data::ContractData| {
        c.body.is_empty() && c.outputs.is_empty() && c.events.iter().any(|e| !e.int_post.is_empty())
    };
    d.contracts
        .iter()
        .position(is)
        .expect("the launch that counts")
}

/// A fault: what it is, and the rule and a part of the cause by which the verifier has to refuse
/// it.
type Planted = (&'static str, Rule, &'static str, fn(&mut DeploymentData));

/// The facts that the count leaves, by their places: it is no number below 0, it counts no block
/// that is open, and it leaves out none that is closed.
const NOT_BELOW_0: usize = 0;
const NO_OPEN_BLOCK: usize = 1;
const NO_CLOSED_ONE_LEFT_OUT: usize = 2;

/// What a fact says of numbers in memory: its rank, its constant, and each word's factor and
/// buffer. No two facts of a contract here have the same.
#[derive(PartialEq)]
struct Says(u64, i64, Vec<(i64, u64)>);

fn says(fact: &AssertData) -> Option<Says> {
    let AssertData::AllHold {
        rank, conclusion, ..
    } = fact
    else {
        return None;
    };
    let words = conclusion
        .words
        .iter()
        .map(|(times, word)| (*times, word.buffer.0))
        .collect();
    Some(Says(*rank, conclusion.linear.constant, words))
}

/// Takes fact `which` from what the count says that it leaves, and with `asked` also from what
/// every read asks for.
fn unsaid(d: &mut DeploymentData, which: usize, asked: bool) {
    let at = counts(d);
    let fact = says(&d.contracts[at].events[0].int_post.remove(which));
    assert!(fact.is_some(), "a fact of numbers");
    if asked {
        let mut taken = 0;
        for e in d.contracts.iter_mut().flat_map(|c| &mut c.events) {
            let before = e.int_pre.len();
            e.int_pre.retain(|f| says(f) != fact);
            assert!(before - e.int_pre.len() <= 1, "one fact of a contract");
            taken += before - e.int_pre.len();
        }
        assert!(taken > 0, "a read asked for the fact");
    }
}

const NOT_SAID: &str = "the fact's post source int_post is not this fact";

/// A read whose count says less. Where the read still asks for the fact, nobody gives it; where the
/// read does not ask either, the read's own form lacks it.
const OF_THE_READ: [Planted; 7] = [
    (
        "the count does not say that it is not below 0",
        Rule::ReachingDefs,
        NOT_SAID,
        |d| unsaid(d, NOT_BELOW_0, false),
    ),
    (
        "it does not say that it counts no open block",
        Rule::ReachingDefs,
        NOT_SAID,
        |d| unsaid(d, NO_OPEN_BLOCK, false),
    ),
    (
        "it does not say that it leaves no closed one out",
        Rule::ReachingDefs,
        NOT_SAID,
        |d| unsaid(d, NO_CLOSED_ONE_LEFT_OUT, false),
    ),
    (
        "nor does the read ask that it is not below 0",
        Rule::Bindings,
        "no fact says that every live token's number of closed blocks is 0 or more",
        |d| unsaid(d, NOT_BELOW_0, true),
    ),
    (
        "nor does the read ask that it counts no open block",
        Rule::Bindings,
        "no fact says that every block a token reads is closed up to the token's own position",
        |d| unsaid(d, NO_OPEN_BLOCK, true),
    ),
    (
        "nor does the read ask that it leaves no closed one out",
        Rule::Bindings,
        "no fact says that a token reads every block that is closed up to its own position",
        |d| unsaid(d, NO_CLOSED_ONE_LEFT_OUT, true),
    ),
    (
        "a read takes member j for the end of a block of 4",
        Rule::Bindings,
        "a paged read's name is not the position that ends the member's block",
        |d| {
            for t in d
                .plans
                .iter_mut()
                .flat_map(|p| &mut p.units)
                .flat_map(|u| &mut u.binding.inputs)
            {
                if t.index.linear.constant == 7 {
                    t.index.linear.constant = 3;
                    t.index.linear.terms[0].0 = 4;
                }
            }
        },
    ),
];

const OF_THE_WRITE: [Planted; 5] = [
    (
        "the write has no pin",
        Rule::Bindings,
        "the terms that say which items store an output are not the first guards of its view, or read more than the item",
        |d| {
            let at = writes(d);
            d.contracts[at]
                .outputs
                .iter_mut()
                .for_each(|o| o.pin = None);
        },
    ),
    (
        // Each row of this write has a slot, as a fact of it says, so its unit stores the same
        // without the term. Who reads the rows asks for the served form.
        "the write does not say that a row without a slot stores nothing",
        Rule::ReachingDefs,
        "a new-row piece's read, source or carried facts are not the served forms",
        |d| {
            let at = writes(d);
            for o in d.contracts[at]
                .outputs
                .iter_mut()
                .filter(|o| o.pin.is_some())
            {
                drop(o.live.remove(0));
                drop(o.view.guards.remove(0));
            }
        },
    ),
    (
        "the write's packed rows are of blocks of 4",
        Rule::Bindings,
        "the pinned coordinate of an output is not its view's",
        |d| {
            let at = writes(d);
            for o in d.contracts[at]
                .outputs
                .iter_mut()
                .filter(|o| o.pin.is_some())
            {
                for a in o
                    .live
                    .iter_mut()
                    .chain(&mut o.view.guards)
                    .filter(|a| !a.words.is_empty())
                {
                    for (times, _) in &mut a.linear.terms {
                        *times /= 2;
                    }
                }
            }
        },
    ),
    (
        "the packed rows stand where the window's rows are",
        Rule::ReachingDefs,
        "a new-row piece's read, source or carried facts are not the served forms",
        |d| {
            let at = writes(d);
            for o in d.contracts[at]
                .outputs
                .iter_mut()
                .filter(|o| o.pin.is_some())
            {
                for c in o.view.cells.iter_mut().chain(&mut o.view.write_units) {
                    c.offset.linear.constant = 0;
                }
            }
        },
    ),
    (
        "no event says that it reads the slot of every row",
        Rule::ReachingDefs,
        "no event declares that it reads the slot of every batch token",
        |d| {
            let at = writes(d);
            // The view of the slots over the live rows alone, whose bound is a parameter. The one
            // over all rows of the class, which the kernel loads, stays.
            let reads = &mut d.contracts[at].events[0].reads;
            let before = reads.len();
            reads.retain(|v| v.cells[0].width != 8 || v.bounds[0].terms.is_empty());
            assert_eq!(reads.len() + 1, before, "one read taken away");
        },
    ),
];

/// What the verifier says of the plan of the model with blocks of 8 tokens, with each of `planted`.
fn judged<const N: usize>(planted: [Planted; N]) -> [(Planted, Option<Refusal>); N] {
    let of = Tiny::of(8);
    let (model, plans) = (
        model_of(of.reference().expect("a model").data),
        of.plans().expect("plans"),
    );
    planted.map(|fault| {
        let mut d = plans.deployment.clone();
        fault.3(&mut d);
        let why = verify_plan::<V4Library>(&model, &d).err();
        println!("{}: {why:?}", fault.0);
        (fault, why)
    })
}

/// Each fault of `planted` is refused by its own rule and cause, and the plans without one are
/// taken.
fn refused<const N: usize>(planted: [Planted; N]) {
    assert_eq!(
        judged([("nothing planted", Rule::Model, "", |_| ())]).map(|(_, why)| why),
        [None]
    );
    let others: Vec<_> = judged(planted)
        .into_iter()
        .filter(|((_, by, reason, _), why)| {
            !matches!(why, Some(Refusal::Failed { rule, cause, .. }) if rule == by && cause.contains(reason))
        })
        .map(|((what, by, reason, _), why)| format!("{what}: {why:?}, and not {by:?}: {reason}"))
        .collect();
    assert!(others.is_empty(), "{}", others.join("\n"));
}

#[test]
fn a_write_at_the_ends_of_blocks_with_a_fault_is_refused() {
    refused(OF_THE_WRITE);
}

#[test]
fn a_read_that_says_less_of_closed_blocks_is_refused() {
    refused(OF_THE_READ);
}

/// **Blocks of 4 tokens**, which no published configuration has without an index: the model with
/// blocks of 8 with its layers changed. The verifier takes its plans, and not beside the model with
/// blocks of 8. That the plan is taken is all that is asked of it: nobody has numbers of this
/// model.
#[test]
fn a_plan_of_blocks_of_4_is_taken_beside_its_own_model_alone() {
    let of = Tiny::of(8);
    let model = |block: u64| {
        let mut config = DeepSeek4Config {
            format: 1,
            ..of.model().config
        };
        config
            .layers
            .iter_mut()
            .filter(|sight| **sight != EntrySight::Window)
            .for_each(|sight| *sight = EntrySight::Every(block));
        DeepSeek4Model::new(config).expect("a graph")
    };
    let [four, eight] = [4, 8].map(|k| model_of(model(k).reference().expect("a model").data));
    let plans = of
        .plans_of(&model(4).token_model().expect("a model"))
        .expect("plans");
    assert_eq!(
        verify_plan::<V4Library>(&four, &plans.deployment).err(),
        None
    );
    let beside = verify_plan::<V4Library>(&eight, &plans.deployment).err();
    assert!(
        matches!(
            beside,
            Some(Refusal::Failed {
                rule: Rule::Model,
                ..
            })
        ),
        "{beside:?}"
    );
}
