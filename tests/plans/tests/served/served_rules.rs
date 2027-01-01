//! **What holds of every plan that `coral serve` lists, beside its kernels' declarations**: that a
//! prompt goes into each class of steps where the batcher puts it, and that the rules by which a
//! kernel's numbers are judged for one card or for one build go to that card and that build alone.
//! The plans are built as a start builds them, from each target's own numbers.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_kernel_h100::binaries::code::FI_GDN_PREFILL_ROWS_BF16;
use coral_kernel_h100::declared::table_digest_of;
use coral_oracle::policy::beside::{beside, SQUARED};
use coral_oracle::views::never_has_a_member;
use coral_qwen36_h100_fp8_session::H100Qwen36Fp8;
use coral_rewrite_deepseek4::lists::V4Operators;
use coral_op_dense::operators::DenseOperators;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::plain_splits::{check_plain_splits, AskedForm, OutsideCorollary};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::ops::{LOOKUP_OR_AUX_INPUT, SAMPLE_ONE};
use coral_plan_schema::token_step::steps_of;
use coral_planner_lm::plan::PlanRole;
use coral_llama31_h100::H100;
use coral_runtime_serving::RootPicks;
use std::collections::BTreeMap;

use crate::served_plans::as_started::TARGETS;
use crate::served_plans::{alone, each_served, ServedOrWhy};

/// The plans of every listed target, on each number of its GPUs. `served_plans` refuses a listed
/// one of which it has none.
fn all() -> Result<impl Iterator<Item = ServedOrWhy>, String> {
    each_served(|_| true)
}

/// **A program that lets the plans go is one that runs a single test**: any other call of a test
/// program, with no name, with two or with one left out, keeps them for the next test.
#[test]
fn one_named_test_is_alone_and_nothing_else_is() {
    let says = |args: &[&str]| alone(args.iter().map(|a| (*a).to_string()));
    assert!(says(&["--exact", "a::b"]) && says(&["a::b", "--exact", "--nocapture"]));
    for more in [
        &[][..],
        &["--exact"],
        &["a::b"],
        &["--exact", "a::b", "a::c"],
        &["--exact", "--skip", "a::b"],
        &["--exact", "--skip=a::c", "a::b"],
        &["--exact", "a::b", "--test-threads", "4"],
    ] {
        assert!(!says(more), "{more:?}");
    }
}

/// The targets with steps that take no prompt, and how many rows a request has in them. They go on
/// from the state that a request has, and its first word has none: FP8's steps with one row a
/// request write over it, and those of the server with draft tokens take a request's last word and
/// three draft tokens. That server's one step with a row a request has the kernels of the wide
/// ones, and takes a prompt's row too.
const WITHOUT_PROMPTS: [(&str, u64); 2] = [("h100-qwen36-fp8", 1), ("h100-qwen36-fp8-mtp", 4)];

/// **Which step plans of a served target take tokens of a prompt**, read off their facts, so that
/// the batcher puts a prompt only into a class that takes it. All of them do, but for those of
/// [`WITHOUT_PROMPTS`]. There a prompt of any length goes into a class with several rows a request,
/// and there is one for as many requests as a step can have.
#[test]
fn every_served_step_plan_takes_prompts() -> Result<(), String> {
    for s in all()? {
        let s = s?;
        let says: Vec<_> = s
            .built
            .plans
            .iter()
            .filter_map(|o| match o.role {
                PlanRole::Serving(class) => Some((class, o.takes_prompts)),
                _ => None,
            })
            .collect();
        println!(
            "{}: {} step plans, {} take prompts",
            s.name(),
            says.len(),
            says.iter().filter(|x| x.1).count()
        );
        let without = WITHOUT_PROMPTS
            .iter()
            .find(|t| t.0 == s.target.name)
            .map(|t| t.1);
        let none = |c: &BatchBucketWire| without.is_some_and(|each| c.tokens == each * c.requests);
        assert!(
            says.iter().all(|(c, takes)| *takes != none(c)),
            "{}: {says:?}",
            s.name()
        );
        let most = says.iter().map(|(c, _)| c.requests).max();
        assert!(
            says.iter()
                .any(|(c, takes)| *takes && Some(c.requests) == most),
            "{}: {says:?}",
            s.name()
        );
    }
    Ok(())
}

/// The page that says how many steps a record may add to a request, by target.
const STATEMENT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/guarantee/40-statement.md"
);

/// What `page` says of the targets whose token rule adds more than one step in a record: the number
/// of each, and how many such targets there are.
fn widths_told(page: &str) -> Option<(BTreeMap<&str, u64>, usize)> {
    let count = page
        .split_once("The decode rules of all targets but ")?
        .1
        .split(' ')
        .next()?;
    let words = [
        "none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve",
    ];
    let count = words.iter().position(|w| *w == count)?;
    let list = page
        .split_once(", 1 where it names none: ")?
        .1
        .split_once(", which take draft tokens.")?
        .0;
    let (mut told, mut width) = (BTreeMap::new(), None);
    for word in list.split_whitespace() {
        if let Ok(n) = word.parse() {
            width = Some(n);
        } else if let Some(name) = word.strip_prefix('`') {
            told.insert(name.trim_end_matches(['`', ',']), width?);
        }
    }
    Some((told, count))
}

/// **The statement's page gives each target the number of steps that its plans' token rule has**,
/// listed or withdrawn, and names no other: by it a reader knows how long a request may be.
#[test]
fn the_statement_names_the_steps_of_each_token_rule() -> Result<(), String> {
    let page = std::fs::read_to_string(STATEMENT).map_err(|e| format!("{STATEMENT}: {e}"))?;
    let mut have = BTreeMap::new();
    for s in all()? {
        let s = s?;
        let rules = &s.built.deployment.policy.decode;
        for rule in rules.iter().filter(|r| r.id == SAMPLE_ONE) {
            let steps = steps_of(&rule.attributes)
                .ok_or_else(|| format!("{}: a token rule with other words", s.name()))?;
            if steps > 1 {
                have.insert(s.target.name, steps);
            }
        }
    }
    println!("more than one step a record: {have:?}");
    assert!(!have.is_empty(), "no target tries a draft token");
    let count = have.len();
    let have = Some((have, count));
    assert_eq!(widths_told(&page), have, "the page on the left");
    // A number that is another target's, a target that is left out, and a wrong count: each is
    // seen.
    for (from, to) in [
        ("12 for `", "6 for `"),
        ("`mi210-drafter`, ", ""),
        ("all targets but eight", "all targets but six"),
    ] {
        let wrong = page.replacen(from, to, 1);
        assert!(wrong != page, "nothing to plant at {from}");
        assert_ne!(widths_told(&wrong), have, "{from} by {to} is not seen");
    }
    Ok(())
}

/// The check of a deployment's splits by the operators of one list.
type PlainBy = fn(&DeploymentData, &AskedForm<'_>) -> Result<(), OutsideCorollary>;

/// The operators that a list of ours links, each list by the check that reads it.
const LISTS: [(&str, PlainBy); 3] = [
    ("dense", check_plain_splits::<DenseOperators>),
    (
        "fp8",
        check_plain_splits::<<H100Qwen36Fp8 as RootPicks>::Operators>,
    ),
    ("deepseek4", check_plain_splits::<V4Operators>),
];

/// The form that `docs/serving-specification.md` names: eight parts at the most, one operator that
/// adds, the attention over rows of queries for the attention, and the look-up in a run of a
/// table's rows for the look-up.
const ASKED: AskedForm<'static> = AskedForm {
    most: 8,
    sums: &["coral/add"],
    stands_for: &[
        ("coral/attention", "coral/attention-rows"),
        ("coral/lookup", "coral/lookup-rows"),
    ],
};

/// **The served targets, each on so many GPUs, that the page names as inside the optional
/// corollary.** No target has to be here to be served: one that is not is printed, with what is
/// outside.
const INSIDE: [(&str, usize); 9] = [
    ("mi210", 1),
    ("mi210", 2),
    ("mi210-gemma3", 2),
    ("mi210-gemma3-pictures", 2),
    ("h100", 1),
    ("h100-qwen36", 1),
    ("h100-deepseek-v2", 1),
    ("h100-qwen36-fp8", 1),
    ("h100-qwen36-fp8-mtp", 1),
];

/// **Those that the page names are inside** ([`INSIDE`]); any other is only printed, inside or
/// outside and why. Where parts are added and no operator may, the answer is no.
#[test]
fn the_named_targets_only_split_copy_and_join() -> Result<(), String> {
    let (mut added, mut seen) = (0, vec![]);
    for s in all()? {
        let s = s?;
        let d = &s.deployment;
        let by = |asked: &AskedForm<'_>| {
            let all: Vec<_> = LISTS
                .iter()
                .map(|(list, plain)| plain(d, asked).map(|()| *list))
                .collect();
            all.iter().find(|r| r.is_ok()).copied().ok_or(all)
        };
        let splits = &d.reference_graph.parts;
        let sums = splits
            .iter()
            .filter(|u| d.policy.ops[u.combine as usize].id == "coral/add")
            .count();
        let said = by(&ASKED);
        println!(
            "{}: {} splits, {sums} added: {said:?}",
            s.name(),
            splits.len()
        );
        if INSIDE.contains(&(s.target.name, s.gpus)) {
            assert!(
                said.is_ok(),
                "{}: named as inside the corollary, and {said:?}",
                s.name()
            );
            assert_eq!(
                by(&AskedForm { sums: &[], ..ASKED }).is_err(),
                sums > 0,
                "{}: {sums} are added, and no operator may",
                s.name()
            );
            added += sums;
            seen.push((s.target.name, s.gpus));
        }
    }
    assert_eq!(
        seen.len(),
        INSIDE.len(),
        "a target that the page names is not served: {seen:?}"
    );
    assert!(
        added > 0,
        "a named target adds parts, so the list of sums is asked"
    );
    Ok(())
}

/// **How an H100 adds FP8 numbers is no other card's rule**: no contract that a target on another
/// card runs has it.
#[test]
fn an_h100s_sums_of_fp8_numbers_are_rules_of_its_own_targets_alone() -> Result<(), String> {
    let mut asked = 0;
    for s in all()? {
        let s = s?;
        if s.target.card.kernels.object_suffix == H100.card.kernels.object_suffix {
            continue;
        }
        let d = &s.deployment;
        asked += d.contracts.len();
        assert!(
            d.contracts.iter().all(|c| !beside(&d.policy, c).fp8_sums),
            "{}",
            s.name()
        );
    }
    println!("{asked} contracts of targets on another card");
    assert!(asked > 0, "a target on another card");
    Ok(())
}

/// **The launch with the room for a square of 64 rows is FlashInfer's delta rule over runs of
/// rows** ([`SQUARED`]), by the H100's own table: a new build of it has another digest there.
#[test]
fn the_room_for_squares_goes_to_the_delta_rule_over_runs() {
    assert_eq!(
        table_digest_of(FI_GDN_PREFILL_ROWS_BF16.entry),
        Some(SQUARED)
    );
}

/// **Every port of a served contract can have a member**, in some item of some step: a tester
/// leaves a port out that never has one, so none is asked less. One is excepted, and no other
/// target may have one: of a target with pictures each look-up of a text's rows has a port for an
/// auxiliary input of a request, and no record of a plan for text has one.
#[test]
fn no_port_of_a_served_contract_is_always_empty() -> Result<(), String> {
    for s in all()? {
        let s = s?;
        let d = &s.deployment;
        let (mut ports, mut empty) = (0, 0);
        for (n, (plan, built)) in d.plans.iter().zip(&s.built.plans).enumerate() {
            let of_text = matches!(built.role, PlanRole::Serving(_));
            for c in plan
                .units
                .iter()
                .map(|u| &d.contracts[u.contract.0 as usize])
            {
                // On a mesh one contract looks up for every chip.
                let looks_up = (c.body.iter())
                    .filter(|b| d.policy.ops[b.op as usize].id == LOOKUP_OR_AUX_INPUT)
                    .count();
                let never = c.inputs.iter().filter(|p| never_has_a_member(p)).count();
                assert_eq!(
                    never,
                    if of_text { looks_up } else { 0 },
                    "{}: plan {n}",
                    s.name()
                );
                ports += c.inputs.len();
                empty += never;
            }
        }
        println!("{}: {ports} ports, {empty} never have a member", s.name());
        assert!(
            ports > 0 && (empty > 0) == s.target.pictures.is_some(),
            "{}: {empty} of {ports}",
            s.name()
        );
    }
    Ok(())
}

/// **No card says that several steps may be under way beside recurrent states.** It would say so of
/// a run on that card which shows the states with two steps under way, and there is none. Asked of
/// each target's card, those that are being built too: three kinds of card.
#[test]
fn no_card_has_two_steps_beside_states() {
    let mut cards = std::collections::BTreeSet::new();
    for (target, _) in TARGETS {
        let kind = target.name.split('-').next().expect("a name");
        assert!(!target.card.several_beside_states, "{}", target.name);
        cards.insert(kind);
    }
    assert_eq!(cards, ["h100", "mi210", "tpu"].into());
}
