//! The plans of the tiny Qwen3.6 on the CPU's kernels, under the served library: `verify_plan`
//! accepts them. The checks that a state's write passes are asked one by one as well, each with a
//! planted fault beside it.
use coral_plan_ir::each_part::Sequential;
use coral_runtime_table_checks::staged_facts::apart_kv::read_kv_ids;
use coral_test_plans::listed::lists_of;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::{Refusal, Site};
use coral_plan_analysis::inside::check_view_fits_given_facts;
use coral_plan_analysis::reach_sound::check_reaching_src;
use coral_plan_dataflow::entry_kinds::{check_entry_kinds, CAUSE_NO_KIND};
use coral_plan_dataflow::std_stores::StdStores;
use coral_plan_dataflow::values_facts::{check_fact_between, fact_fits_x};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::qwen36::{build_plans, classes, model, TinyPart};

const PARTS: [TinyPart; 2] = [TinyPart::TwoLayersNoExperts, TinyPart::Whole];

fn deployment(part: TinyPart, most: u64) -> DeploymentData {
    build_plans(&model(part).expect("a model"), &classes(most))
        .unwrap_or_else(|e| panic!("the builder: {e}"))
        .deployment
}

/// The states' layers and the pages' layers in one graph.
#[test]
fn the_graph_keeps_states_and_pages() {
    for (part, layers) in PARTS.into_iter().zip([1, 2]) {
        let g = model(part).expect("a model").graph;
        assert_eq!(
            (g.carried().len(), g.nodes_read_over_steps().len()),
            (2 * layers, 2 * layers),
            "{part:?}"
        );
        assert_eq!(
            g.ops.iter().any(|r| r.id.contains("expert")),
            part == TinyPart::Whole
        );
    }
}

/// **The builder has plans for both parts and every class, and `verify_plan` accepts them.**
/// Coral's own kinds of stored values alone (`StdStores`) do not take them: a state is of none of
/// them, so a session needs the kind of the recurrent states as well.
#[test]
fn the_plans_are_accepted() {
    for part in PARTS {
        let m = model(part).expect("a model");
        let data = model_of(m.reference.data.clone());
        for most in [2, 8] {
            let p = build_plans(&m, &classes(most)).unwrap_or_else(|e| panic!("the builder: {e}"));
            assert_eq!(
                verify_plan::<LmLibrary>(&data, &p.deployment).err(),
                None,
                "{part:?}, to {most} rows"
            );
            let startup = check_entry_kinds::<StdStores>(&p.deployment, &mut 0);
            assert!(
                matches!(
                    startup,
                    Err(Refusal::Failed {
                        cause: CAUSE_NO_KIND,
                        ..
                    })
                ),
                "{part:?}: {startup:?}"
            );
        }
    }
}

fn events<'a>(d: &'a DeploymentData, u: &UnitData) -> &'a [EventData] {
    &d.contracts[u.contract.0 as usize].events
}

/// The unit of plan 0 that uploads the words of the rows: its event states that no two requests
/// have one unit.
fn upload(d: &DeploymentData) -> usize {
    let recurrent_states = |u: &UnitData| {
        events(d, u)
            .iter()
            .flat_map(|e| &e.int_post)
            .any(|a| matches!(a, AssertData::Distinct { .. }))
    };
    d.plans[0]
        .units
        .iter()
        .position(recurrent_states)
        .expect("an upload that states it")
}

/// The units of plan 0 that write a state: where a word says.
fn state_writers(d: &DeploymentData) -> Vec<usize> {
    let by_word = |u: &UnitData| {
        let mut cells = events(d, u)
            .iter()
            .flat_map(|e| &e.writes)
            .flat_map(|w| &w.write_units);
        cells.any(|c| !c.offset.words.is_empty())
    };
    d.plans[0]
        .units
        .iter()
        .enumerate()
        .filter(|(_, u)| by_word(u))
        .map(|(u, _)| u)
        .collect()
}

/// **What the upload says of a record's words outlives every unit that writes a state**, though
/// such a unit writes where one of those words says: its own start facts keep it in the states'
/// buffer. So the later units may read by the words.
#[test]
fn the_uploads_facts_outlive_the_states_writes() {
    for part in PARTS {
        let d = deployment(part, 2);
        let (from, writers) = (upload(&d), state_writers(&d));
        assert_eq!(writers.len(), if part == TinyPart::Whole { 4 } else { 2 });
        let posts = &events(&d, &d.plans[0].units[from])[0].int_post;
        let whole: Vec<&AssertData> = posts
            .iter()
            .filter(|x| matches!(x, AssertData::AllHold { .. }))
            .collect();
        let outlive = |d: &DeploymentData| {
            let one = |x: &&&AssertData| {
                assert!(fact_fits_x(&d.plans[0].frame, x, &mut 0));
                writers
                    .iter()
                    .all(|w| check_fact_between(d, 0, (*w, w + 1), x, &mut 0).is_ok())
            };
            whole.iter().filter(one).count()
        };
        assert!(!whole.is_empty());
        assert_eq!(outlive(&d), whole.len(), "{part:?}");
        // Planted: the first of them promises nothing about its words, so it may write anywhere.
        let mut wild = d.clone();
        let k = wild.plans[0].units[writers[0]].contract.0 as usize;
        wild.contracts[k].events[0].int_pre.clear();
        assert_eq!(outlive(&wild), 0, "{part:?}");
    }
}

/// **Each plan's exit fact of a state has a hint, and the facts that the hint carries keep the
/// state's cell in its buffer.** The upload says that a unit is at least 1 and that it is at least
/// 0, and the check of a buffer's bounds takes the second alone, so which one the hint carries
/// matters.
#[test]
fn the_hint_of_a_states_exit_fact_keeps_the_cell_in_its_buffer() {
    for (part, recurrent_states) in PARTS.into_iter().zip([2, 4]) {
        let d = deployment(part, 4);
        for (q, p) in d.plans[..2].iter().enumerate() {
            let by_word = |x: &(usize, &AssertData)| {
                let AssertData::Stores { view, target } = x.1 else {
                    return false;
                };
                target.group.linear.constant == -2
                    && view.guards.is_empty()
                    && !view.cells[0].offset.words.is_empty()
            };
            let exits: Vec<_> = p.exit.iter().enumerate().filter(by_word).collect();
            assert_eq!(exits.len(), recurrent_states, "{part:?}, plan {q}");
            for (at, fact) in exits {
                let of = |h: &&ProofHint| {
                    let ProofHint::Pieces { unit, port, .. } = h;
                    unit.is_none() && *port == at as u64
                };
                let Some(ProofHint::Pieces { pieces, .. }) = p.hints.iter().find(of) else {
                    panic!("exit {at}: no hint")
                };
                let says = |s: &SrcData| {
                    let SrcData::Post { unit, event, index } = s else {
                        panic!("exit {at}: a fact of no unit")
                    };
                    events(&d, &p.units[*unit as usize])[*event as usize].int_post[*index as usize]
                        .clone()
                };
                let facts: Vec<AssertData> = pieces[0].facts.iter().map(says).collect();
                let AssertData::Stores { view, .. } = fact else {
                    panic!("exit {at}: no stored value")
                };
                let fits = |facts: &Vec<AssertData>| {
                    check_view_fits_given_facts(&p.frame, view, facts, &mut 0)
                };
                assert!(fits(&facts), "{part:?}, plan {q}, exit {at}");
                // Planted: any one of them left out.
                for i in 0..facts.len() {
                    let mut fewer = facts.clone();
                    fewer.remove(i);
                    assert!(
                        !fits(&fewer),
                        "{part:?}, plan {q}, exit {at}, without fact {i}"
                    );
                }
            }
        }
    }
}

/// Gives every unit of `p` that something names by a number of `from` or more the next number.
fn make_room(p: &mut PlanData, from: u64) {
    let up = |n: &mut u64| *n += u64::from(*n >= from);
    let post = |s: &mut SrcData| {
        if let SrcData::Post { unit, .. } = s {
            up(unit);
        }
    };
    for u in &mut p.units {
        u.waits.iter_mut().for_each(|w| up(&mut w.0));
        u.int_srcs
            .iter_mut()
            .flat_map(|e| &mut e.srcs)
            .for_each(post);
    }
    p.exit_srcs.iter_mut().for_each(post);
}

/// **A unit that writes the words of the rows again, between the unit that states what they are and
/// the one that writes a state by them, is refused**: the state's writer starts where its facts
/// hold, or it does not start. If the later unit states them again and the writer takes them from
/// it, the check passes.
#[test]
fn words_written_again_are_refused_unless_they_are_stated_again() {
    let mut d = deployment(TinyPart::TwoLayersNoExperts, 2);
    assert_eq!(
        check_reaching_src(&d, &lists_of(&d), &Sequential, &mut 0),
        Ok(())
    );
    let (from, to) = (upload(&d), state_writers(&d)[0]);
    let p = &mut d.plans[0];
    let again = p.units[from].clone();
    make_room(p, to as u64);
    p.units.insert(to, again);
    let refused = check_reaching_src(&d, &lists_of(&d), &Sequential, &mut 0).err();
    let Some(Refusal::Failed {
        site: Site { unit: Some(at), .. },
        ..
    }) = &refused
    else {
        panic!("{refused:?}")
    };
    assert_eq!(at.0, to as u64 + 1, "{refused:?}");
    for u in &mut d.plans[0].units[to + 1..] {
        for s in u.int_srcs.iter_mut().flat_map(|e| &mut e.srcs) {
            match s {
                SrcData::Post { unit, .. } if *unit == from as u64 => *unit = to as u64,
                _ => {}
            }
        }
    }
    assert_eq!(
        check_reaching_src(&d, &lists_of(&d), &Sequential, &mut 0),
        Ok(())
    );
}

/// **The pool rows of a step's new tokens begin the upload block**, though the first kernel of the
/// plan reads the words of a state: verified startup knows the fact of a store into the pages by
/// that place. Planted: the same fact over a table that begins one word later is told by its place,
/// as a second store's would be, and one whose guard alone reads one word later is no such fact.
/// Nor is the fact of a state's kernel, that no request writes a unit which another reads: it asks
/// for no live row, and a store into the pages does.
#[test]
fn startup_knows_the_stores_into_the_pages_behind_a_state() {
    for part in PARTS {
        let d = deployment(part, 2);
        let mut facts = d
            .contracts
            .iter()
            .flat_map(|c| &c.events)
            .flat_map(|e| &e.int_pre);
        let set_apart: Vec<_> = facts
            .by_ref()
            .filter(|a| matches!(a, AssertData::Apart { .. }))
            .collect();
        let place = |f: &AssertData| read_kv_ids(f).map(|ids| ids.slots.at);
        let of_states =
            |a: &&AssertData| matches!(a, AssertData::Apart { left, .. } if left.guards.is_empty());
        let (recurrent_states, pages): (Vec<_>, Vec<_>) =
            set_apart.into_iter().partition(of_states);
        assert!(
            !pages.is_empty() && !recurrent_states.is_empty(),
            "{part:?}"
        );
        assert!(
            recurrent_states.into_iter().all(|f| place(f).is_none()),
            "{part:?}: a state's units are no pages"
        );
        for fact in pages {
            assert_eq!(place(fact), Some(0), "{part:?}");
            let mut later = fact.clone();
            let AssertData::Apart { left, .. } = &mut later else {
                panic!("an Apart fact")
            };
            for guard in &mut left.guards {
                guard.words[0].1.index.constant += 1;
            }
            assert_eq!(
                place(&later),
                None,
                "{part:?}: another row's word says whether a row is live"
            );
            let AssertData::Apart { left, .. } = &mut later else {
                panic!("an Apart fact")
            };
            left.value.words[0].1.index.constant += 1;
            assert_eq!(place(&later), Some(1), "{part:?}");
        }
    }
}
