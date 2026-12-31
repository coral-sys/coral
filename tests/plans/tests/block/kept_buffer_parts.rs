//! What a request keeps in its own part of a buffer, on the block plans
//! (`check_kept_buffer_parts`): its prompt, which every record of it states, and the block of its
//! round before, which each round states as its own. The plans are accepted; one changed place, box
//! or name in them is refused, at the fact that reads the value and the plan that loses it.
use crate::run::{built, CONTEXT};
use coral_planner_block_diffusion::plan::{
    BEFORE, INPUT_PLAN, LOAD_PLAN, ROUND_PLAN, UNIT, PROMPT_TOKENS,
};
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, LinearData, TargetData, VarData, ViewData,
};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_dataflow::entry_kinds::{check_entry_kinds, CAUSE_NO_KIND};
use coral_plan_dataflow::std_stores::StdStores;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_dataflow::kept_buffer_parts::{
    check_kept_buffer_parts, CAUSE_BUFFER_PART_FORM, CAUSE_BUFFER_PART_LOST, CAUSE_BUFFER_PART_NAME,
};
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::request_plans::runs_last_step;
use coral_test_plans::read::param;

/// The round's entry facts about the prompt and about the block of the round before.
const PROMPT: usize = 0;
const BLOCK: usize = 1;

fn plans() -> DeploymentData {
    built(CONTEXT).0.data
}

/// The check, with the parameters that the plan verifier finds in the plans as they were built.
fn check(d: &DeploymentData) -> Result<(), (&'static str, Vec<i64>)> {
    let whole = plans();
    let (ns, t) = derive_expansions(&whole.reference_graph, &whole.cert, &mut 0)
        .expect("the plan's own graph");
    let parts = check_key_forms(&whole, &ns, &t, &mut 0)
        .expect("every key is of a known form")
        .parts;
    assert_eq!(
        (parts.past.count, parts.back.count),
        (PROMPT_TOKENS.0, BEFORE.0)
    );
    check_kept_buffer_parts(d, &parts, &mut 0).map_err(|e| match e {
        Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            values,
            site,
        } if site.plan == Some(ROUND_PLAN as u64) => (cause, values),
        e => panic!("{e:?}"),
    })
}

fn view_and_target(a: &mut AssertData) -> (&mut ViewData, &mut TargetData) {
    match a {
        AssertData::Stores { view, target } => (view, target),
        _ => panic!("a stored value"),
    }
}

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The buffer of a round's entry fact.
fn buffer(d: &DeploymentData, x: usize) -> BufferIx {
    match &d.plans[ROUND_PLAN].entry[x] {
        AssertData::Stores { view, .. } => view.cells[0].buffer,
        _ => panic!("a stored value"),
    }
}

/// The exit fact of plan `p` in that buffer.
fn exit(d: &DeploymentData, p: usize, x: usize) -> usize {
    let there = |a: &AssertData| matches!(a, AssertData::Stores { view, .. } if view.cells[0].buffer == buffer(d, x));
    d.plans[p]
        .exit
        .iter()
        .position(there)
        .expect("the plan states the value")
}

fn lost(x: usize, p: usize) -> Result<(), (&'static str, Vec<i64>)> {
    Err((CAUSE_BUFFER_PART_LOST, vec![x as i64, p as i64]))
}

#[test]
fn the_block_plans_pass_on_what_a_request_keeps() {
    let d = plans();
    assert_eq!(check(&d), Ok(()));
    // The two facts are the ones judged: each is refused when its value is lost, below.
    let buffer_part = |x: usize| match &d.plans[ROUND_PLAN].entry[x] {
        AssertData::Stores { view, .. } => view.cells[0]
            .offset
            .linear
            .terms
            .iter()
            .any(|(_, v)| matches!(v, VarData::Param(p) if *p == param(UNIT))),
        _ => false,
    };
    assert_eq!(
        (0..d.plans[ROUND_PLAN].entry.len())
            .filter(|x| buffer_part(*x))
            .collect::<Vec<_>>(),
        [PROMPT, BLOCK]
    );
}

/// A plan that gives the value and does not say so: the input's record its prompt, a round its
/// block. A round need not state the prompt, which it does not write.
#[test]
fn a_value_that_its_own_plan_does_not_state_is_refused() {
    for (p, x, want) in [
        (INPUT_PLAN, PROMPT, lost(PROMPT, INPUT_PLAN)),
        (ROUND_PLAN, BLOCK, lost(BLOCK, ROUND_PLAN)),
        (ROUND_PLAN, PROMPT, Ok(())),
    ] {
        let mut d = plans();
        let y = exit(&d, p, x);
        d.plans[p].exit.remove(y);
        assert_eq!(check(&d), want);
    }
}

/// Exit facts with a smaller box: of a fixed number of prompt rows, of none of the block's rows, of
/// fewer elements.
#[test]
fn an_exit_fact_of_a_smaller_box_is_refused() {
    let mut d = plans();
    let y = exit(&d, INPUT_PLAN, PROMPT);
    view_and_target(&mut d.plans[INPUT_PLAN].exit[y]).0.bounds[1] = number(1);
    assert_eq!(check(&d), lost(PROMPT, INPUT_PLAN));
    for (c, n) in [(1, 0), (2, 1)] {
        let mut d = plans();
        let y = exit(&d, ROUND_PLAN, BLOCK);
        view_and_target(&mut d.plans[ROUND_PLAN].exit[y]).0.bounds[c] = number(n);
        assert_eq!(check(&d), lost(BLOCK, ROUND_PLAN));
    }
}

/// The least value of the exit's bound counts, not its greatest: a count from 0 to 1 does not cover
/// one from 0 to 1.
#[test]
fn an_exit_fact_whose_box_may_be_smaller_is_refused() {
    let mut d = plans();
    let y = exit(&d, ROUND_PLAN, BLOCK);
    let mut count = number(0);
    count.terms = vec![(1, VarData::Param(param(BEFORE)))];
    view_and_target(&mut d.plans[ROUND_PLAN].exit[y]).0.bounds[1] = count;
    assert_eq!(check(&d), lost(BLOCK, ROUND_PLAN));
}

/// An exit fact under another key: a round that says its block is the one before, and an input
/// record that says its rows are the step before's. Both plans stay plans of one-request records
/// (`runs_last_step`), so it is the name that refuses them.
#[test]
fn an_exit_fact_of_another_name_is_refused() {
    for (p, x, group) in [(ROUND_PLAN, BLOCK, -3), (INPUT_PLAN, PROMPT, -3)] {
        let mut d = plans();
        let y = exit(&d, p, x);
        view_and_target(&mut d.plans[p].exit[y])
            .1
            .group
            .linear
            .constant = group;
        assert_eq!(runs_last_step(&d.plans[p]), Some(true));
        assert_eq!(check(&d), lost(x, p));
    }
}

/// A plan that writes the value's buffer and says nothing of it: the input's record writes over the
/// block, and the load, whose records have no request slot, writes the prompt, though it states it.
#[test]
fn a_plan_that_writes_over_the_value_is_refused() {
    let mut d = plans();
    let to = buffer(&d, BLOCK);
    let k = d.plans[INPUT_PLAN].units.last().expect("a unit").contract.0 as usize;
    for w in d.contracts[k].events.iter_mut().flat_map(|e| &mut e.writes) {
        w.write_units[0].buffer = to;
    }
    assert_eq!(check(&d), lost(BLOCK, INPUT_PLAN));

    let mut d = plans();
    let to = buffer(&d, PROMPT);
    let y = exit(&d, INPUT_PLAN, PROMPT);
    let stated = d.plans[INPUT_PLAN].exit[y].clone();
    let k = d.plans[LOAD_PLAN].units[0].contract.0 as usize;
    for w in d.contracts[k].events.iter_mut().flat_map(|e| &mut e.writes) {
        w.write_units[0].buffer = to;
    }
    d.plans[LOAD_PLAN].exit.push(stated);
    assert_eq!(check(&d), lost(PROMPT, LOAD_PLAN));
}

/// A plan that leaves alone what is its own to give: a round that writes its block to the host only
/// and states nothing of the part. The block that lies there is then an older round's.
#[test]
fn a_plan_that_leaves_its_own_value_alone_is_refused() {
    let mut d = plans();
    let part = buffer(&d, BLOCK);
    let y = exit(&d, ROUND_PLAN, BLOCK);
    d.plans[ROUND_PLAN].exit.remove(y);
    let elsewhere = BufferIx(d.plans[ROUND_PLAN].frame.buffers.len() as u64 - 1);
    let mut moved = 0;
    for u in 0..d.plans[ROUND_PLAN].units.len() {
        let k = d.plans[ROUND_PLAN].units[u].contract.0 as usize;
        let writes = d.contracts[k]
            .events
            .iter_mut()
            .flat_map(|e| &mut e.writes)
            .flat_map(|w| &mut w.write_units);
        for c in writes.filter(|c| c.buffer == part) {
            c.buffer = elsewhere;
            moved += 1;
        }
    }
    assert!(moved > 0, "the round writes its block in the part");
    assert_eq!(check(&d), lost(BLOCK, ROUND_PLAN));
}

/// Entry facts of a form that the check does not know: a place that another parameter moves, a
/// guard, a place past the buffer.
#[test]
fn an_entry_fact_of_another_form_is_refused() {
    let form = Err((CAUSE_BUFFER_PART_FORM, vec![PROMPT as i64]));
    let mut d = plans();
    view_and_target(&mut d.plans[ROUND_PLAN].entry[PROMPT])
        .0
        .cells[0]
        .offset
        .linear
        .terms
        .push((8, VarData::Param(ParamIx(BEFORE.0))));
    assert_eq!(check(&d), form);
    let mut d = plans();
    view_and_target(&mut d.plans[ROUND_PLAN].entry[PROMPT])
        .0
        .guards
        .push(AffineData {
            linear: number(0),
            words: vec![],
        });
    assert_eq!(check(&d), form);
    let mut d = plans();
    view_and_target(&mut d.plans[ROUND_PLAN].entry[PROMPT])
        .0
        .cells[0]
        .offset
        .linear
        .constant = 1 << 20;
    assert_eq!(check(&d), form);
}

/// Entry facts whose name says no value of the request, or whose box is not counted by the name's
/// own parameter.
#[test]
fn an_entry_fact_of_another_name_is_refused() {
    let mut d = plans();
    view_and_target(&mut d.plans[ROUND_PLAN].entry[BLOCK])
        .1
        .group
        .linear
        .constant = -2;
    assert_eq!(check(&d), Err((CAUSE_BUFFER_PART_NAME, vec![BLOCK as i64])));
    let mut d = plans();
    view_and_target(&mut d.plans[ROUND_PLAN].entry[BLOCK])
        .0
        .bounds[1] = number(1);
    assert_eq!(check(&d), Err((CAUSE_BUFFER_PART_NAME, vec![BLOCK as i64])));
}

/// The prompt and the block of the round before are of a kind that a session has a source for
/// because a request slot names their place: without the request slot's term each is of none,
/// though `check_kept_buffer_parts` asks nothing of it.
#[test]
fn a_value_that_lies_in_no_buffer_part_is_of_no_kind() {
    assert_eq!(check_entry_kinds::<StdStores>(&plans(), &mut 0), Ok(()));
    for x in [PROMPT, BLOCK] {
        let mut d = plans();
        let cells = &mut view_and_target(&mut d.plans[ROUND_PLAN].entry[x]).0.cells;
        cells.iter_mut().for_each(|c| {
            c.offset
                .linear
                .terms
                .retain(|(_, v)| !matches!(v, VarData::Param(_)))
        });
        match check_entry_kinds::<StdStores>(&d, &mut 0) {
            Err(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause,
                values,
                site,
            }) => {
                assert_eq!(
                    (cause, site.plan, values),
                    (CAUSE_NO_KIND, Some(ROUND_PLAN as u64), vec![x as i64])
                );
            }
            r => panic!("{r:?}"),
        }
    }
}
