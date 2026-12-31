//! The values the record check compares a block with, made by the step rule itself (`push_leaves`):
//! over every serving plan of the tiny model and of Llama 3.1 8B on one MI210 and on two, a block
//! that a session writes from the same values passes the leaves check. Controls: a block that holds
//! the place of the step before, or another request's settings, is refused; and so is a record
//! whose list lacks a leaf.
use crate::plans;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_execution::session::leaves_given::{
    open_leaves, plain_places, push_leaves, StepStage, StepInputs, RuleLeaves,
    BatchedRequestAddedSteps,
};
use coral_runtime_execution::session::leaf_runs::{push_runs, token_id_run};
use coral_runtime_table_checks::staged_facts::elems::Elems;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::leaves::{check_leaves, LeafCause, LeafRead, LeafValue};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_group::{StepInvocationsFault, TableState};
use coral_runtime_table_checks::staged_facts::StagedTable;
use coral_planner_lm::plan::PlanRole;
use coral_runtime_execution::session::control::StepInputForm;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_ir::plugin::links::Links;
use coral_spec::serving::links::LeafDependence;
use coral_runtime_plugin::plugin::kept_leaves::{take_leaf, KeptLeaves};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{NamedTensor, Request, StepRule};
use coral_test_plans::llama::pages;
use coral_test_plans::read::{ReadPlan, ReadPlans};
use crate::records::{key_parts, listed, table, Given, PlanRecords, KNOWN};
use coral_test_plans::libraries::LmRule as Rule;
use coral_test_plans::tiny::paged::{build_paged, Operators, PAGES as TINY_PAGES};
use vstd::prelude::Ghost;

/// The new steps of one request of the record.
struct Row<'a> {
    q: Request,
    seed: u64,
    at: BatchedRequestAddedSteps<'a>,
}

fn named(name: &str, words: &[u32]) -> NamedTensor {
    NamedTensor {
        name: name.into(),
        data: TensorData::of_u32s(words),
    }
}

/// A request for `prompt`, with top-p `top_p` as the bits of a float.
fn request(prompt: &[u32], top_p: u32) -> Request {
    let params = vec![
        named("max_new", &[10]),
        named("sampling", &[0x3f80_0000, 0, top_p, 0]),
    ];
    Request {
        inputs: vec![named("prompt", prompt)],
        params,
        rule: RuleIx(0),
    }
}

/// Tokens, one after the other, as a request's input holds them.
struct Tokens {
    form: StepInputForm,
    bytes: Vec<u8>,
}

impl Tokens {
    fn new(tokens: &[u32]) -> Self {
        let form = StepInputForm {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: vec![],
            width: 4,
        };
        Tokens {
            form,
            bytes: tokens.iter().flat_map(|t| t.to_le_bytes()).collect(),
        }
    }

    /// `count` of them, from the one at `from` on.
    fn from(&self, from: usize, count: usize) -> StepInputs<'_> {
        StepInputs {
            form: &self.form,
            bytes: &self.bytes,
            from,
            count,
        }
    }
}

/// A request's prompt of two tokens, or only its last one after a record that took in the first
/// (`last`), and one step of another request that went on from five.
fn rows(tokens: &Tokens, last: bool) -> [Row<'_>; 2] {
    let at = if last {
        BatchedRequestAddedSteps {
            first: 2,
            count: 1,
            chain_steps_before: 1,
            inner: StepStage::Input,
            last: StepStage::First,
            step_inputs: tokens.from(1, 1),
        }
    } else {
        BatchedRequestAddedSteps {
            first: 1,
            count: 2,
            chain_steps_before: 0,
            inner: StepStage::Input,
            last: StepStage::First,
            step_inputs: tokens.from(0, 2),
        }
    };
    let later = BatchedRequestAddedSteps {
        first: 9,
        count: 1,
        chain_steps_before: 5,
        inner: StepStage::Later,
        last: StepStage::Later,
        step_inputs: tokens.from(2, 1),
    };
    [
        Row {
            q: request(&[21, 22], 0x3f66_6666),
            seed: 7,
            at,
        },
        Row {
            q: request(&[31, 32, 33], 0x3f00_0000),
            seed: 8,
            at: later,
        },
    ]
}

/// The deployment's rule, with its leaves as verified startup finds them.
fn opened(p: &ReadPlans) -> Result<(Rule, Links, RuleLeaves), String> {
    let d = &p.deployment;
    let words = &d.policy.decode.first().ok_or("no decode row")?.attributes;
    let rule = <Rule as DecodeSpec<Operators>>::of_words(words).ok_or("not the rule's words")?;
    let links = <Rule as DecodeSpec<Operators>>::links_exec(words);
    let leaves =
        open_leaves(&d.reference_graph, &links).ok_or("the rule's leaves are not in the graph")?;
    Ok((rule, links, leaves))
}

/// What the check compares the block with: each step's token, then the rule's value at its other
/// leaves.
fn values(rows: &[Row<'_>], rule: &Rule, open: &RuleLeaves) -> Vec<LeafValue> {
    let mut out = vec![];
    for r in rows {
        assert!(push_leaves::<Operators, _>(
            &mut out,
            rule,
            open,
            (&r.q, r.seed),
            &r.at,
            Ghost::assume_new(),
            Ghost::assume_new(),
        ));
    }
    out
}

/// What the emitter keeps of the request's own leaves: those that the plan reads, each from its
/// column.
fn kept_leaves(o: &PlanRecords<'_>, r: &Row<'_>, rule: &Rule, links: &Links) -> KeptLeaves {
    let mut leaves = vec![];
    for l in &o.writer.leaves_plan {
        take_leaf::<Operators, _>(rule, links, (l.node.base, l.kind), &mut leaves)
            .expect("the rule's settings stay");
    }
    assert!(leaves.len() <= 1, "plan {}: the settings, once", o.q);
    KeptLeaves::at_admission::<Operators, _>(rule, &leaves, &r.q, r.seed).expect("words of 32 bits")
}

/// The runs of `r` for the plan's inputs: what the rule gives, and the row's words. `None`: an
/// input asks a number of a step that has none.
fn runs_of<'a>(
    o: &PlanRecords<'_>,
    r: &Row<'a>,
    kept: &'a KeptLeaves,
    rule: &Rule,
    open: &RuleLeaves,
) -> Option<Vec<RequestInputWords<'a>>> {
    let inputs = o.writer.leaves_plan.as_slice();
    let hole = inputs
        .iter()
        .position(|l| l.node.base == open.input_node())?;
    let mut runs = vec![];
    let made = push_runs::<Operators, _>(
        &mut runs,
        rule,
        open,
        (&r.q, r.seed, kept),
        (&r.at, (r.at.count - 1, 1)),
        (inputs, Some(hole)),
        Ghost::assume_new(),
    );
    if !made {
        return None;
    }
    assert_eq!(runs.len(), inputs.len(), "a run an input");
    runs[hole] = token_id_run(
        &r.at,
        &inputs[hole],
        open,
        Ghost::assume_new(),
        Ghost::assume_new(),
    )?;
    Some(runs)
}

/// **A row's runs say the numbers that the list has**, at each step that the input goes by, for
/// each input of the plan. How many numbers were compared.
fn runs_say(
    o: &PlanRecords<'_>,
    rows: &[Row<'_>],
    (rule, links, open): (&Rule, &Links, &RuleLeaves),
    want: &[LeafValue],
) -> usize {
    let mut compared = 0;
    for r in rows {
        let kept = kept_leaves(o, r, rule, links);
        let runs = runs_of(o, r, &kept, rule, open)
            .unwrap_or_else(|| panic!("plan {}: the step has no runs", o.q));
        for (l, run) in o.writer.leaves_plan.iter().zip(runs) {
            let (from, n) = if l.picked_only {
                (r.at.count - 1, 1)
            } else {
                (0, r.at.count)
            };
            for i in 0..n {
                let at = r.at.first + from + i;
                let v = want
                    .iter()
                    .find(|v| v.step == at && v.node.base == l.node.base)
                    .expect("the list has the value");
                let has: Vec<i64> = (0..l.elem_count)
                    .map(|k| run.number(i, k, Ghost::assume_new(), Ghost::assume_new()))
                    .collect();
                assert_eq!(
                    has,
                    v.elems.to_vec(),
                    "plan {}, node {}, step {at}",
                    o.q,
                    l.node.base.0
                );
                compared += has.len();
            }
        }
    }
    compared
}

/// A plan under test.
struct Under<'a> {
    o: PlanRecords<'a>,
    /// The batched requests it has room for.
    rows: usize,
    table_state: &'a TableState,
    pages: u32,
}

/// Who refuses: the step is none of the plan's, or a leaf of its block is not the value.
#[derive(Debug, PartialEq)]
enum Refused {
    Step(StepInvocationsFault),
    Leaf(LeafCause),
}

/// The block that a session writes for `rows` from the values `vs`, its leaves checked against the
/// values `want`.
fn check(
    u: &Under<'_>,
    rows: &[Row<'_>],
    vs: &[LeafValue],
    want: &[LeafValue],
) -> Result<usize, Refused> {
    let o = &u.o;
    let entry = |r: &Row<'_>| BatchEntry {
        first: r.at.first,
        count: r.at.count,
        old: r.at.chain_steps_before as usize,
        gives: OutputSteps::last(r.at.count, true),
        way: None,
        chain: Ghost::assume_new(),
    };
    let batch = Batch {
        requests: rows.iter().map(entry).collect(),
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    // Four pages of its own for each request: more than its steps need.
    let lists = [vec![1, 2, 3, 4], vec![5, 6, 7, 8]];
    let pages = listed(u.rows, &lists);
    let keys = InvocationKeys::Tokens(&batch);
    let g = Given {
        pages: &pages,
        values: vs,
        fed: KNOWN,
        feed: None,
    };
    let block = o.written(&keys, &g, u.table_state).map_err(Refused::Step)?;
    let tables: Vec<StagedTable<'_>> = o
        .inboxes(&block)
        .map(|(buffer, bytes)| StagedTable {
            buffer,
            offset: 0,
            bytes,
        })
        .collect();
    let steps: usize = rows.iter().map(|r| r.at.count).sum();
    let params = [
        i64::from(u.pages),
        steps as i64,
        rows.len() as i64,
        rows.len() as i64,
    ];
    let read = LeafRead {
        params: &params,
        tables: &tables,
        cx: Ghost::assume_new(),
    };
    let checked = check_leaves(o.entry, &o.leaves, &keys, want, &read);
    checked
        .map(|c| o.entry.len() - c.carried().len())
        .map_err(|f| Refused::Leaf(f.cause))
}

/// Each serving plan that has room for two requests with three steps, and its class.
fn serving(p: &ReadPlans) -> Vec<(usize, BatchBucketWire)> {
    let class = |(i, o): (usize, &ReadPlan)| match o.role {
        PlanRole::Serving(b) if b.requests >= 2 && b.tokens >= 3 => Some((i, b)),
        _ => None,
    };
    p.plans.iter().enumerate().filter_map(class).collect()
}

/// The first value of the list at step `step` of a leaf with mark `mark`.
fn marked<'a>(
    vs: &'a mut [LeafValue],
    links: &Links,
    step: usize,
    mark: LeafDependence,
) -> &'a mut LeafValue {
    let n = links
        .leaves
        .iter()
        .find(|l| l.mark == mark)
        .expect("a leaf with the mark")
        .node;
    vs.iter_mut()
        .find(|v| v.step == step && v.node.base == n)
        .expect("its value")
}

fn every_plan(p: &ReadPlans, pages: u32) -> Result<(), String> {
    let (rule, links, open) = opened(p)?;
    let tokens = Tokens::new(&[21, 22, 34]);
    let plans = serving(p);
    let (keys, table_state) = (key_parts(&p.deployment)?, table(pages));
    let mut each = 0;
    for &(plan, class) in &plans {
        let o = PlanRecords::open(&p.deployment, &keys, plan, InvocationKind::Tokens)
            .map_err(|e| format!("plan {plan}: {e}"))?;
        // Where the plan gives an output for every token row, its record has one step a request,
        // and each gives one.
        let every = o.places.every_step;
        let u = Under {
            o,
            rows: class.requests as usize,
            table_state: &table_state,
            pages,
        };
        each += usize::from(every);
        let rows = rows(&tokens, every);
        let want = values(&rows, &rule, &open);
        // Each step has its token and its place; the two that give an output have their request's
        // settings too, and an input step before them has none.
        let nodes = |step: usize| want.iter().filter(|v| v.step == step).count();
        assert_eq!(
            [nodes(1), nodes(2), nodes(9), want.len()],
            if every { [0, 3, 3, 6] } else { [2, 3, 3, 8] }
        );
        assert!(
            want.windows(2).all(|v| v[0].step <= v[1].step),
            "the check looks a step up in step order"
        );
        // An input goes by all steps or by the outputs, one a request. Some plans take the places
        // twice, once so and once so.
        let steps: usize = rows.iter().map(|r| r.at.count).sum();
        let goes_by = |picked: bool| if picked { rows.len() } else { steps };
        let all: usize =
            u.o.writer
                .leaves_plan
                .iter()
                .map(|l| l.elem_count * goes_by(l.picked_only))
                .sum();
        assert_eq!(
            runs_say(&u.o, &rows, (&rule, &links, &open), &want),
            all,
            "plan {plan}"
        );
        let run = |vs: &[LeafValue], want: &[LeafValue]| check(&u, &rows, vs, want);
        assert!(
            run(&want, &want).map_err(|c| format!("plan {plan}: {c:?}"))? > 0,
            "plan {plan} reads no leaf"
        );
        if every {
            // A step without an output is none of this plan's: the plan asks its settings, and the
            // step has none.
            let long = self::rows(&tokens, false);
            let kept = kept_leaves(&u.o, &long[0], &rule, &links);
            assert!(
                runs_of(&u.o, &long[0], &kept, &rule, &open).is_none(),
                "plan {plan}, a step without an output has runs"
            );
        }
        // The place of the step before, at a step with five before it.
        let mut bad = values(&rows, &rule, &open);
        let place = marked(&mut bad, &links, 9, LeafDependence::ByPlace);
        assert!(
            matches!(place.elems, Elems::One([5])),
            "one number stands in place, with no list of its own"
        );
        place.elems = Elems::one(4);
        assert_eq!(
            run(&bad, &want),
            Err(Refused::Leaf(LeafCause::Wrong)),
            "plan {plan}: a wrong place"
        );
        // The first request's settings at the second one's step.
        let mut bad = values(&rows, &rule, &open);
        let other = marked(&mut bad, &links, 2, LeafDependence::ByRequestLocal)
            .elems
            .to_vec();
        let own = marked(&mut bad, &links, 9, LeafDependence::ByRequestLocal);
        assert_ne!(own.elems.to_vec(), other);
        own.elems = Elems::List(other);
        assert_eq!(
            run(&bad, &want),
            Err(Refused::Leaf(LeafCause::Wrong)),
            "plan {plan}: another request's settings"
        );
        // A list that lacks a leaf the plan reads.
        let mut short = values(&rows, &rule, &open);
        let step = marked(&mut short, &links, 9, LeafDependence::ByPlace)
            .node
            .base;
        short.retain(|v| v.step != 9 || v.node.base != step);
        assert_eq!(
            run(&want, &short),
            Err(Refused::Leaf(LeafCause::NoExpected)),
            "plan {plan}: a leaf without a value"
        );
    }
    assert!(
        0 < each && each < plans.len(),
        "both kinds of plan: {each} of {}",
        plans.len()
    );
    Ok(())
}

#[test]
fn the_tiny_plans_take_the_rules_values() -> Result<(), String> {
    let p = build_paged()?;
    every_plan(&p, TINY_PAGES as u32)
}

#[test]
fn every_served_plan_takes_the_rules_values() -> Result<(), String> {
    for gpus in [1, 2] {
        every_plan(plans(gpus)?, pages(gpus)).map_err(|e| format!("{gpus} GPUs: {e}"))?;
    }
    Ok(())
}

/// The leaves that a startup keeps as the steps' places (`plain_places`), of rule `R` with these
/// words, beside those that the links mark by place; and what it would keep if the links marked
/// each leaf by request.
fn kept<R: StepRule<Operators>>(words: &[u64]) -> Option<[Vec<u64>; 3]> {
    let (rule, mut links) = (R::of_words(words)?, R::links_exec(words));
    let of = |links: &Links| -> Vec<u64> {
        plain_places::<Operators, R>(&rule, links)
            .iter()
            .map(|n| n.0)
            .collect()
    };
    let marked = links
        .leaves
        .iter()
        .filter(|l| l.mark == LeafDependence::ByPlace)
        .map(|l| l.node.0)
        .collect();
    let places = of(&links);
    links
        .leaves
        .iter_mut()
        .for_each(|l| l.mark = LeafDependence::ByRequestLocal);
    Some([marked, places, of(&links)])
}

#[test]
fn the_token_rules_say_that_their_position_is_the_steps_place() -> Result<(), String> {
    let p = build_paged()?;
    let words = &p
        .deployment
        .policy
        .decode
        .first()
        .ok_or("no decode row")?
        .attributes;
    let with_drafts = [&words[..], &[6]].concat();
    for (name, [marked, places, by_request]) in [
        (
            "one step a record",
            kept::<Rule>(words).ok_or("not the token rule's words")?,
        ),
        ("six", kept::<Rule>(&with_drafts).ok_or("nor these")?),
    ] {
        assert_eq!((marked.len(), &places), (1, &marked), "{name}");
        assert!(
            by_request.is_empty(),
            "{name}: a leaf that is marked by request is no place: {by_request:?}"
        );
    }
    Ok(())
}
