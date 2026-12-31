//! Point-by-point sourcing (`rule`) on the block-diffusion plans. A request keeps its prompt and
//! its block in a unit of its own: the facts about kept values are those over buffers with a stride
//! from unit to unit. A round's names: `(-1, 0)` the load step, `(0, j)` the request's prompt place
//! j, `(-2, 0)` the round's own step, and in a later round `(-3, 0)` the request's last round's
//! step (the block the next round starts from).
use coral_planner_lm::plan::visit::affine_text;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, ROUND_PLAN};
use coral_test_plans::block::{plans as block_plans, config};
use coral_plan_ir::data::{AffineData, AssertData, LinearData};
use coral_test_plans::block::SCHEDULE;
use coral_test_plans::read::ReadBlockPlan;
use coral_test_plans::plain::Plain;

use crate::rule::{self, Names, Seen, Step};
use crate::run::{built, Served, CONTEXT, PROMPTS};
use crate::support::Ran;

fn linear_text(l: &LinearData) -> String {
    affine_text(
        &AffineData {
            linear: l.clone(),
            words: vec![],
        }
        .plain(),
    )
}

/// Prints the stored-value facts of the input plan and the round plan, at entry and exit. It
/// asserts nothing.
#[test]
fn dump_round_facts() {
    let built = block_plans(config(6)).expect("the block plan");
    for p in [INPUT_PLAN, ROUND_PLAN] {
        let data = &built.data.plans[p];
        for (side, facts) in [("entry", &data.entry), ("exit", &data.exit)] {
            for (i, a) in facts.iter().enumerate() {
                let AssertData::Stores { view, target } = a else {
                    continue;
                };
                println!(
                    "plan {p} {side} {i}: rank {} codec {} bounds {:?}",
                    view.rank,
                    view.codec,
                    view.bounds.iter().map(linear_text).collect::<Vec<_>>()
                );
                println!(
                    "  guards {:?}",
                    view.guards
                        .iter()
                        .map(|a| affine_text(&a.plain()))
                        .collect::<Vec<_>>()
                );
                for c in &view.cells {
                    println!(
                        "  cell buffer {} width {} offset {}",
                        c.buffer.0,
                        c.width,
                        affine_text(&c.offset.plain())
                    );
                }
                println!(
                    "  target node {:?} group {} index {} element {}",
                    (target.node.base.0, target.node.sub),
                    affine_text(&target.group.plain()),
                    affine_text(&target.index.plain()),
                    affine_text(&target.element.plain())
                );
            }
        }
    }
    println!("strides {:?}", built.strides);
}

/// The plans' facts over kept buffers (a stride from unit to unit), by number.
fn kept_facts(b: &ReadBlockPlan, plan: usize, exit: bool) -> Vec<usize> {
    let kept: Vec<u64> = b
        .strides
        .iter()
        .zip(&b.buffers)
        .filter(|(s, _)| **s > 0)
        .map(|(_, buf)| buf.0)
        .collect();
    let p = &b.data.plans[plan];
    let facts = if exit { &p.exit } else { &p.entry };
    (0..facts.len())
        .filter(|i| matches!(&facts[*i], AssertData::Stores { view, .. } if view.cells.iter().any(|c| kept.contains(&c.buffer.0))))
        .collect()
}

/// `rule::unsourced` over the kept buffers' facts.
fn unsourced(b: &ReadBlockPlan, ran: &[Ran], names: &[Names], max: usize) -> Vec<String> {
    assert_eq!(ran.len(), names.len(), "a name map for every run");
    let facts = |p: usize, exit: bool| kept_facts(b, p, exit);
    let seen: Vec<Seen> = ran
        .iter()
        .zip(names)
        .map(|(r, n)| rule::seen(&b.data, &facts, r, n))
        .collect();
    rule::unsourced(&seen.iter().collect::<Vec<_>>(), max)
}

/// Rounds of block requests, in the order given: (request, its unit, round). Each request's prompt
/// is `PROMPTS[request]`; its prompt places are named once, in its input record, which comes before
/// its first round. Returns the kept runs and their names.
fn rounds(
    b: &ReadBlockPlan,
    n: &coral_model_diffusion::graph::Nodes,
    order: &[(usize, usize, usize)],
) -> (Vec<Ran>, Vec<Names>) {
    // The load is the first run kept; it names the load step only.
    let mut s = Served::kept(b, n, CONTEXT);
    let (mut next, mut prompt_steps, mut names) = (
        1 as Step,
        vec![vec![]; PROMPTS.len()],
        vec![Names::from([((-1, 0), 0)])],
    );
    let mut last: Vec<Step> = vec![0; PROMPTS.len()];
    for (r, unit, round) in order {
        if *round == 0 {
            prompt_steps[*r] = (0..PROMPTS[*r].len() as Step).map(|j| next + j).collect();
            next += PROMPTS[*r].len() as Step;
            // The input record, which runs those steps.
            let places = prompt_steps[*r]
                .iter()
                .enumerate()
                .map(|(j, step)| ((0, j as i64), *step));
            names.push(places.chain([((-1, 0), 0)]).collect());
        }
        let mut m = Names::from([((-1, 0), 0), ((-2, 0), next)]);
        if *round > 0 {
            m.insert((-3, 0), last[*r]);
        }
        last[*r] = next;
        next += 1;
        for (j, step) in prompt_steps[*r].iter().enumerate() {
            m.insert((0, j as i64), *step);
        }
        s.round(*unit, PROMPTS[*r], *round);
        names.push(m);
    }
    (std::mem::take(&mut s.device.ran), names)
}

/// Two block requests in turn, each in its unit, every round of each: every kept value has its
/// source.
#[test]
fn block_requests_in_turn_have_their_sources() {
    let (b, n) = built(CONTEXT);
    let order: Vec<(usize, usize, usize)> = (0..SCHEDULE.len())
        .flat_map(|round| [(1, 0, round), (3, 1, round)])
        .collect();
    let (ran, names) = rounds(&b, &n, &order);
    assert_eq!(unsourced(&b, &ran, &names, 20), Vec::<String>::new());
}

/// The same two requests in one unit: the second one's first round rewrites the first one's
/// prompt, and the first one's next round has no source. Refused.
#[test]
fn block_requests_in_one_unit_are_refused() {
    let (b, n) = built(CONTEXT);
    let order: Vec<(usize, usize, usize)> = (0..SCHEDULE.len())
        .flat_map(|round| [(1, 0, round), (3, 0, round)])
        .collect();
    let (ran, names) = rounds(&b, &n, &order);
    assert!(!unsourced(&b, &ran, &names, 5).is_empty());
}

/// Premises computed on the block rounds (the load kept too): device buffers 256-aligned; integer
/// entry facts hold at each record's entry; each is carried from an earlier exit (`int_carry_ok`);
/// device buffers lie in given memory; buffers on different devices share no address.
#[test]
fn block_premises_alignment_and_entry_ints() {
    let (b, n) = built(CONTEXT);
    let order: Vec<(usize, usize, usize)> = (0..SCHEDULE.len())
        .flat_map(|round| [(1, 0, round), (3, 1, round)])
        .collect();
    let (ran, _) = rounds(&b, &n, &order);
    assert_eq!(rule::unaligned(&b.data, &ran), Vec::<String>::new());
    assert_eq!(
        rule::entry_ints_failing(&b.data, &ran),
        Vec::<String>::new()
    );
    assert_eq!(rule::int_uncarried(&b.data, &ran, 20), Vec::<String>::new());
    assert_eq!(rule::outside_given(&b.data, &ran), Vec::<String>::new());
    assert_eq!(
        rule::addresses_shared(&b.data, &ran, 10),
        Vec::<String>::new()
    );
}
