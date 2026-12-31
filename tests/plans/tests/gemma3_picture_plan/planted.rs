//! **Planted faults of the encoder's plan, and of the first plan that reads its value**, each asked
//! of every check by itself: some check refuses it, by the name that stands here. The plan as it is
//! built is refused by none.
use crate::sweep;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::{PlanRole, PARAMS};
use coral_plan_ir::data::{AffineData, ArgData, AssertData, DeploymentData, VarData};
use coral_plan_ir::ids::ParamIx;
use coral_plan_ir::refusal::Refusal;
use coral_model_gemma3::vision::Vision;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside, ONE};

/// A picture's rows in bf16.
const UNIT: i64 = 256 * 5376 * 2;

/// The bytes of one row of a picture, in all its channels.
const ROW: i64 = 3 * 896;

/// The group of the names of the first kind of auxiliary input.
const AUXILIARY: i64 = -5;

/// The parameter that says the unit.
const NEAR: u64 = PARAMS.len() as u64 + 1;

/// The checks that refuse the encoder's plan with `change` made to it in `places` places; it gets
/// the plan's place and the picture's part of the model. A check stops at the first plan that it
/// refuses, and says which: a refusal of another plan is no answer here.
fn refused_by(
    places: usize,
    change: impl FnOnce(&mut DeploymentData, usize, &Vision) -> usize,
) -> Result<Vec<&'static str>, String> {
    refused_at(|role| *role == PlanRole::Value(ONE), places, change)
}

/// The same of the first plan whose role is `of`.
fn refused_at(
    of: impl Fn(&PlanRole) -> bool,
    places: usize,
    change: impl FnOnce(&mut DeploymentData, usize, &Vision) -> usize,
) -> Result<Vec<&'static str>, String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let mut p = plans(&m, PAGES)?;
    let at = p.plans.iter().position(|o| of(&o.role)).ok_or("no plan")?;
    let changed = change(&mut p.deployment, at, &m.vision);
    assert_eq!(changed, places, "so many places are changed");
    let (refused, asked) = sweep::refusals::<LmLibrary>(&m.data(), &p.deployment);
    refused
        .iter()
        .for_each(|(check, why)| println!("REFUSED by {check}: {why:?}"));
    println!("{} of {asked} checks refuse", refused.len());
    let own =
        |why: &Refusal| matches!(why, Refusal::Failed { site, .. } if site.plan == Some(at as u64));
    Ok(refused
        .into_iter()
        .filter(|(_, why)| own(why))
        .map(|(check, _)| check)
        .collect())
}

fn in_a_unit(a: &AffineData) -> bool {
    a.linear
        .terms
        .iter()
        .any(|(_, v)| matches!(v, VarData::Param(ParamIx(NEAR))))
}

/// The pictures' store lies on a page pool of its card, in every plan: the encoder's plan writes
/// there, and says nothing of the pages.
#[test]
fn the_pictures_store_on_a_page_pool() -> Result<(), String> {
    use coral_plan_ir::each_part::Sequential;
    use coral_plan_dataflow::kept_covers::paged_x;
    use coral_plan_dataflow::kept_stated::{check_kept_stated, CAUSE_NOT_STATED};
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let mut p = plans(&m, PAGES)?;
    let at = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Value(ONE))
        .ok_or("no plan")?;
    let d = &mut p.deployment;
    assert_eq!(check_kept_stated(d, &Sequential, &mut 0), Ok(()));
    let buffer = |a: &AssertData| match a {
        AssertData::Stores { view, .. } => Some(view.cells[0].buffer.0 as usize),
        _ => None,
    };
    let of_a_picture = |a: &AssertData| matches!(a, AssertData::Stores { view, target } if target.group.linear.constant == AUXILIARY && !view.cells[0].offset.words.is_empty());
    let card = |d: &DeploymentData, b: usize| {
        let f = &d.plans[0].frame;
        f.allocs[f.buffers[b].alloc as usize].device
    };
    let entries = || d.plans.iter().flat_map(|p| &p.entry);
    let pictures = entries()
        .find(|a| of_a_picture(a))
        .and_then(buffer)
        .ok_or("no picture")?;
    let mut pools = entries().filter(|a| paged_x(a)).filter_map(buffer);
    let pages = pools
        .find(|b| card(d, *b) == card(d, pictures))
        .ok_or("no page pool")?;
    for q in &mut d.plans {
        q.frame.buffers[pictures] = q.frame.buffers[pages].clone();
    }
    let why = check_kept_stated(d, &Sequential, &mut 0);
    assert!(
        matches!(&why, Err(Refusal::Failed { cause: CAUSE_NOT_STATED, values, .. }) if values.last() == Some(&(at as i64))),
        "plan {at}: {why:?}"
    );
    Ok(())
}

/// The plan says that it left the value in the unit after the one where it stores it.
#[test]
fn a_value_said_to_be_in_the_next_unit() -> Result<(), String> {
    let refused = refused_by(2, |d, at, _| {
        let left = d.plans[at].exit.iter_mut().filter_map(|a| match a {
            AssertData::Stores { view, .. } if view.cells.iter().any(|c| in_a_unit(&c.offset)) => {
                Some(view)
            }
            _ => None,
        });
        left.map(|v| v.cells[0].offset.linear.constant += UNIT)
            .count()
    })?;
    assert!(refused.contains(&"values"), "{refused:?}");
    Ok(())
}

/// The last product stores in the unit after the one that the plan says.
#[test]
fn a_value_stored_in_the_next_unit() -> Result<(), String> {
    let refused = refused_by(2, |d, at, _| {
        let of: Vec<usize> = d.plans[at]
            .units
            .iter()
            .map(|u| u.contract.0 as usize)
            .collect();
        let mut changed = 0;
        for k in of {
            for l in d.contracts[k]
                .events
                .iter_mut()
                .flat_map(|e| &mut e.launches)
            {
                for a in &mut l.args {
                    if let ArgData::Ptr { offset, .. } = a {
                        if in_a_unit(offset) {
                            offset.linear.constant += UNIT;
                            changed += 1;
                        }
                    }
                }
            }
            // The launch is what a card runs; what the contract says that it stores follows it, and
            // the plan's own word does not.
            let k = &mut d.contracts[k];
            let views = k
                .outputs
                .iter_mut()
                .map(|o| &mut o.view)
                .chain(k.events.iter_mut().flat_map(|e| &mut e.writes));
            for c in views
                .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
                .filter(|c| in_a_unit(&c.offset))
            {
                c.offset.linear.constant += UNIT;
            }
        }
        changed
    })?;
    assert!(refused.contains(&"values"), "{refused:?}");
    Ok(())
}

/// The prompt's fact about a value finds its cell by this record's word, in the inbox, and names
/// the unit by the word of the device's copy, which has the last record's until the upload: it
/// names one unit and reads another.
#[test]
fn a_value_named_by_the_last_records_word() -> Result<(), String> {
    let refused = refused_at(
        |role| matches!(role, PlanRole::Using(_)),
        2,
        |d, at, _| {
            let plan = &mut d.plans[at];
            let ports: Vec<_> = plan
                .units
                .iter()
                .flat_map(|u| &u.binding.inputs)
                .cloned()
                .collect();
            let mut changed = 0;
            for a in &mut plan.entry {
                let AssertData::Stores { target, .. } = a else {
                    continue;
                };
                let [(_, word)] = &mut target.index.words[..] else {
                    continue;
                };
                if target.group.linear.constant > AUXILIARY || !target.group.words.is_empty() {
                    continue;
                }
                let same = |t: &&coral_plan_ir::data::TargetData| {
                    (t.node.base.0, t.node.sub) == (target.node.base.0, target.node.sub)
                        && t.index.words.len() == 1
                };
                let kernels = &ports
                    .iter()
                    .find(same)
                    .expect("the port that reads the value")
                    .index
                    .words[0]
                    .1;
                assert_ne!(
                    word.buffer.0, kernels.buffer.0,
                    "the fact reads the inbox, the kernel the copy"
                );
                *word = kernels.clone();
                changed += 1;
            }
            changed
        },
    )?;
    assert!(refused.contains(&"stores"), "{refused:?}");
    Ok(())
}

/// The first kernel, which one card runs for both, gets the picture without its last row.
#[test]
fn a_picture_cut_by_a_row() -> Result<(), String> {
    let refused = refused_by(1, |d, at, vision| {
        let of: Vec<(usize, Vec<usize>)> = d.plans[at]
            .units
            .iter()
            .map(|u| {
                let takes = |(i, t): (usize, &coral_plan_ir::data::TargetData)| {
                    (t.node.base.0 == vision.picture.0).then_some(i)
                };
                (
                    u.contract.0 as usize,
                    u.binding
                        .inputs
                        .iter()
                        .enumerate()
                        .filter_map(takes)
                        .collect(),
                )
            })
            .collect();
        let mut changed = 0;
        for (k, ports) in of {
            let device = d.contracts[k]
                .events
                .iter()
                .flat_map(|e| &e.launches)
                .all(|l| l.peer.is_none() && l.device >= 1);
            for i in ports.into_iter().filter(|_| device) {
                let bounds = &mut d.contracts[k].inputs[i].view.bounds;
                bounds.last_mut().expect("the elements").constant -= ROW;
                changed += 1;
            }
        }
        changed
    })?;
    assert!(refused.contains(&"static bindings"), "{refused:?}");
    Ok(())
}

/// The plan is said to be captured, though one launch a card reads the unit: a replay would store
/// every picture in the unit of the first one.
#[test]
fn a_captured_plan_that_names_a_unit() -> Result<(), String> {
    let refused = refused_by(2, |d, at, _| {
        d.plans[at].captured = Some(vec![ParamIx(0)]);
        2
    })?;
    assert_eq!(refused, ["capture"]);
    Ok(())
}

/// What puts the two cards' patches together takes the first card's half for both.
#[test]
fn a_half_joined_with_itself() -> Result<(), String> {
    let refused = refused_by(1, |d, at, vision| {
        let norm = vision.layers[0].norm_attn.0;
        let joins = |u: &&mut coral_plan_ir::data::UnitData| {
            let of = |sub| {
                u.binding
                    .inputs
                    .iter()
                    .any(|t| (t.node.base.0, t.node.sub) == (norm, sub))
            };
            of(1) && of(2)
        };
        let Some(u) = d.plans[at].units.iter_mut().find(joins) else {
            return 0;
        };
        let second = u
            .binding
            .inputs
            .iter_mut()
            .filter(|t| (t.node.base.0, t.node.sub) == (norm, 2));
        second.map(|t| t.node.sub = 1).count()
    })?;
    assert_eq!(refused, ["static bindings", "values"]);
    Ok(())
}

/// The second card's product says that it reads the first card's half of the patches.
#[test]
fn a_half_of_the_patches_read_under_the_others_name() -> Result<(), String> {
    let refused = refused_by(1, |d, at, vision| {
        let patches = vision.patches.0;
        let units = d.plans[at]
            .units
            .iter_mut()
            .flat_map(|u| &mut u.binding.body_nodes);
        // The two halves are computed under the names of two slices, the first card's first.
        let mut halves: Vec<_> = units.filter(|n| n.base.0 == patches && n.sub > 0).collect();
        let [first, second] = &mut halves[..] else {
            return 0;
        };
        assert_ne!(first.sub, second.sub);
        second.sub = first.sub;
        1
    })?;
    assert_eq!(refused, ["static bindings", "key forms"]);
    Ok(())
}
