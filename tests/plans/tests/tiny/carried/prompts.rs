//! Whether tokens of a request's input may run in a plan: not where a kernel wants a state of each
//! request, and not where the plan does not leave the state after a row's last step. The start
//! refuses a plan that says otherwise.
use super::draft_tokens::{wide, WIDE};
use super::*;
use coral_planner_lm::plan::check_prompts;
use coral_plan_schema::data::{ContractWire, EventWire};
use coral_test_plans::start::{sizes, drafter};
use coral_test_plans::tiny::drafter::{drafted, PASSES};
use coral_test_plans::tiny::paged::build_paged;
use std::num::NonZeroU64;

/// A kernel that starts from no request's zeros, for one row a request and for pieces.
fn with_states(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = kernel::build(need)?;
    let fact = kernel::has_state(&b);
    b.contract.events[0].int_pre.push(fact);
    Ok(b)
}

/// What the serving plans say, in their order. After them stand the load plan and those that write
/// the block tables: none of them says that it takes prompts.
fn says(p: &Plans) -> Vec<bool> {
    let (serving, others): (Vec<_>, Vec<_>) = p
        .plans
        .iter()
        .partition(|o| matches!(o.role, PlanRole::Serving(_)));
    assert!(!others.is_empty() && others.iter().all(|o| !o.takes_prompts));
    serving.iter().map(|o| o.takes_prompts).collect()
}

/// The class is the same, and the kernel's contract makes the difference. A plan that serves no
/// request takes none.
#[test]
fn a_plan_takes_prompts_unless_its_kernels_want_a_state_or_keep_one_a_row() {
    let classes = [CLASSES[0], CLASSES[1], PIECES];
    assert_eq!(says(&wide(&classes, kernel::build)), [true; 3]);
    assert_eq!(says(&wide(&classes, with_states)), [false; 3]);
    assert_eq!(says(&wide(&[WIDE], kernel::each_row)), [false]);
    let paged = build_paged().expect("plans").built;
    assert!(says(&paged).iter().all(|yes| *yes));
}

/// **Planted**: a plan whose kernel wants a state says that it takes prompts, and so does one that
/// keeps a state after each of a row's first steps. A prompt sent there would end unserved.
#[test]
fn a_plan_that_says_that_it_takes_prompts_and_does_not_is_refused_at_the_start() {
    for (class, build) in [
        (CLASSES[1], with_states as Build),
        (PIECES, with_states),
        (WIDE, kernel::each_row),
    ] {
        let mut p = wide(&[class], build);
        assert!(sizes(&p).is_ok(), "{class:?}");
        p.plans[0].takes_prompts = true;
        assert_eq!(
            sizes(&p).err(),
            Some(BuildError::Prompts { plan: 0 }),
            "{class:?}"
        );
    }
    // One that takes them may say that it does not: its records go elsewhere.
    let mut p = wide(&CLASSES, kernel::build);
    p.plans[1].takes_prompts = false;
    assert!(sizes(&p).is_ok());
}

/// `p`, and after its class `class` a plan of several passes: that of the model with a network,
/// built for records of the same size. No small model has both a state and a network, so this is no
/// deployment that opens; of the draft plan, the start's two checks read what stands in its block
/// and its kernels' facts.
fn with_a_drafter(mut p: Plans, class: BatchBucketWire) -> Plans {
    let m = drafted().expect("the model and its network");
    let mut from = m
        .plans_of(&m.proposer(), &[class], &[PASSES], NonZeroU64::MIN)
        .expect("plans");
    let q = from
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Proposes { .. }))
        .expect("a draft plan");
    let mut plan = from.deployment.plans.swap_remove(q);
    let before = p.deployment.contracts.len() as u64;
    plan.units.iter_mut().for_each(|u| u.contract.0 += before);
    p.deployment
        .contracts
        .append(&mut from.deployment.contracts);
    p.deployment.plans.push(plan);
    p.plans.push(from.plans.swap_remove(q));
    p
}

/// **Several passes stand behind a class whose kernels want a state, since the builder itself says
/// that it takes no prompts**, as in Qwen3.6's server with speculative decoding. Planted: the class
/// says that it takes them, as each did before the plans' facts were asked; and a class whose
/// kernels want none. The start refuses both.
#[test]
fn several_passes_start_after_a_class_whose_kernels_want_a_state() {
    let class = CLASSES[1];
    let refused = |p: &Plans| {
        let why = drafter(p).expect_err("several passes behind a class that takes prompts");
        assert!(
            why.contains("by 3 passes behind") && why.ends_with("which takes prompts"),
            "{why}"
        );
    };
    let mut p = with_a_drafter(wide(&[class], with_states), class);
    assert!(sizes(&p).is_ok() && drafter(&p).expect("the start takes it").is_some());
    p.plans[0].takes_prompts = true;
    assert_eq!(sizes(&p).err(), Some(BuildError::Prompts { plan: 0 }));
    assert!(drafter(&p).is_err_and(|why| why.contains("Prompts { plan: 0 }")));
    let p = with_a_drafter(wide(&[class], kernel::build), class);
    assert!(sizes(&p).is_ok());
    refused(&p);
}

/// **Planted** into what a plan for pieces of prompts says at its end: the state after a row's last
/// step is said to be the one after its first; and beside a state that is right, a second one of
/// which only the first step's is left. Either way a longer piece leaves nothing to go on from.
#[test]
fn a_plan_that_does_not_leave_the_last_state_takes_no_prompts() {
    let (_, state) = model(false).expect("a model");
    let of_state = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.node.base == state);
    let first = |a: &mut AssertWire| {
        let AssertWire::Stores { target, .. } = a else {
            panic!("no value")
        };
        assert_eq!(target.index.linear.constant, -1, "the last step");
        target.index.linear.constant = 0;
        target.index.words[0].1.index.constant -= 1;
    };
    let second = |a: &mut AssertWire| {
        let AssertWire::Stores { target, .. } = a else {
            panic!("no value")
        };
        target.node.base.0 += 1_000;
    };
    let said = |plant: &dyn Fn(&mut PlanWire)| {
        let mut p = wide(&[PIECES], kernel::build);
        assert!(p.plans[0].takes_prompts);
        plant(&mut p.deployment.plans[0]);
        check_prompts(&p.deployment.plans, &p.deployment.contracts, &p.plans).err()
    };
    let refused = Some(BuildError::Prompts { plan: 0 });
    assert_eq!(said(&|_| {}), None);
    assert_eq!(
        said(&|p| p.exit.iter_mut().filter(|a| of_state(a)).for_each(first)),
        refused,
        "the first alone"
    );
    let beside = |p: &mut PlanWire, change: &dyn Fn(&mut AssertWire)| {
        for (facts, at_the_end) in [(&mut p.entry, false), (&mut p.exit, true)] {
            let mut more: Vec<_> = facts.iter().filter(|a| of_state(a)).cloned().collect();
            assert_eq!(more.len(), 1, "one state");
            more.iter_mut().for_each(second);
            if at_the_end {
                more.iter_mut().for_each(change);
            }
            facts.extend(more);
        }
    };
    assert_eq!(
        said(&|p| beside(p, &|_| {})),
        None,
        "a second state like the first"
    );
    assert_eq!(
        said(&|p| beside(p, &first)),
        refused,
        "the second keeps its first alone"
    );
}

/// **Planted**: the kernel's port finds a state whatever the words say. A request's first record
/// has none.
#[test]
fn a_kernel_that_reads_a_state_without_a_flag_takes_no_prompts() {
    let mut p = wide(&[CLASSES[1]], kernel::build);
    assert!(p.plans[0].takes_prompts && sizes(&p).is_ok());
    let made = |c: &&mut ContractWire| {
        c.events
            .iter()
            .flat_map(|e| &e.launches)
            .any(|l| l.digest.first() == Some(&kernel::DIGEST))
    };
    let own = p
        .deployment
        .contracts
        .iter_mut()
        .find(made)
        .expect("the kernel's contract");
    let flag = &mut own.inputs[0].members;
    assert_eq!(flag.words.len(), 1, "a flag a request");
    *flag = AffineWire {
        linear: LinearWire {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    assert_eq!(sizes(&p).err(), Some(BuildError::Prompts { plan: 0 }));
}

/// Facts that are near it and let a prompt in: another table's words, a flag that may be 0, one
/// that is asked of some requests alone, another entry of the table.
#[test]
fn a_kernel_that_asks_something_else_takes_prompts() {
    let with = |change: fn(&mut AssertWire)| {
        let mut p = wide(&[CLASSES[1]], with_states);
        // The made-up kernel's own: other kernels ask facts of the same form.
        let made = |e: &&mut EventWire| {
            e.launches
                .iter()
                .any(|l| l.digest.first() == Some(&kernel::DIGEST))
        };
        let wanted = p
            .deployment
            .contracts
            .iter_mut()
            .flat_map(|c| &mut c.events)
            .filter(made);
        let wanted = wanted.flat_map(|e| &mut e.int_pre);
        let one = |a: &&mut AssertWire| matches!(a, AssertWire::AllHold { conclusion, .. } if conclusion.linear.constant == -1);
        let mut found: Vec<_> = wanted.filter(one).collect();
        assert_eq!(found.len(), 1, "the fact stands once");
        change(found.remove(0));
        p.plans[0].takes_prompts = true;
        sizes(&p).err()
    };
    assert_eq!(with(|_| {}), Some(BuildError::Prompts { plan: 0 }));
    assert_eq!(
        with(|a| conclusion(a).words[0].1.buffer.0 += 1),
        None,
        "another buffer"
    );
    assert_eq!(
        with(|a| conclusion(a).words[0].1.index.constant += 4),
        None,
        "another table of the block"
    );
    assert_eq!(
        with(|a| conclusion(a).linear.constant = 0),
        None,
        "a flag that may be 0"
    );
    let some = |a: &mut AssertWire| {
        let of = conclusion(a).clone();
        guards(a).push(of);
    };
    assert_eq!(with(some), None, "of some requests alone");
}

fn conclusion(a: &mut AssertWire) -> &mut AffineWire {
    match a {
        AssertWire::AllHold { conclusion, .. } => conclusion,
        _ => panic!("no such fact"),
    }
}

fn guards(a: &mut AssertWire) -> &mut Vec<AffineWire> {
    match a {
        AssertWire::AllHold { guards, .. } => guards,
        _ => panic!("no such fact"),
    }
}
