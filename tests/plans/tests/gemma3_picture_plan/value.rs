//! **What the encoder's plan leaves is what the prompt plans read**, field by field, as
//! `coral_plan_dataflow::kept_values` states it (`leaves_value`), and the unit is a number of the
//! record. Here the form is held on the plans themselves, apart from that crate's own check.
use coral_planner_lm::plan::{PlanRole, Plans, PARAMS};
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, LaunchWire, LinearWire, PlanWire, TargetWire, VarWire,
    ViewWire,
};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::steps::lines;
use coral_test_plans::start::step_sizes;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{
    model, plans, with_layers, LeafNamed, TextBeside, ONE, WITH_PICTURES,
};

/// The group of the keys of the first kind of auxiliary input.
const AUXILIARY: i64 = -5;

/// A picture's rows in bf16.
const UNIT: i64 = 256 * 5376 * 2;

fn is_number(a: &AffineWire, n: i64) -> bool {
    a.linear.constant == n
        && a.linear.terms.is_empty()
        && a.linear.stride_terms.is_empty()
        && a.words.is_empty()
}

/// The facts of `all` about a value, with those whose key is an auxiliary input's where `kept`, and
/// else those about the node `node`.
fn about(all: &[AssertWire], is: impl Fn(&TargetWire) -> bool) -> Vec<(&ViewWire, &TargetWire)> {
    all.iter()
        .filter_map(|a| {
            if let AssertWire::Stores { view, target } = a {
                Some((view, target))
            } else {
                None
            }
        })
        .filter(|(_, t)| is(t))
        .collect()
}

/// The launches of `p`, each with the parameters that its arguments, its grid and its blocks read.
fn launches<'a>(built: &'a Plans, p: &PlanWire) -> Vec<(&'a LaunchWire, Vec<ParamIxWire>)> {
    let of = p
        .units
        .iter()
        .map(|u| &built.deployment.contracts[u.contract.0 as usize]);
    let all = of.flat_map(|c| &c.events).flat_map(|e| &e.launches);
    all.map(|l| {
        let args = l.args.iter().filter_map(|a| match a {
            ArgWire::Ptr { offset: x, .. } | ArgWire::Scalar { value: x, .. } => Some(x),
            ArgWire::Null => None,
        });
        let terms = args
            .chain(&l.grid)
            .chain(&l.block)
            .flat_map(|x| &x.linear.terms);
        let read = terms.filter_map(|(_, v)| {
            if let VarWire::Param(p) = v {
                Some(ParamIxWire(p.0))
            } else {
                None
            }
        });
        (l, read.collect())
    })
    .collect()
}

#[test]
fn the_encoder_leaves_what_the_prompt_reads() -> Result<(), String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let built = plans(&m, PAGES)?.built;
    let of = |role: &PlanRole| {
        built
            .plans
            .iter()
            .position(|o| o.role == *role)
            .ok_or(format!("no plan {role:?}"))
    };
    let encoder = of(&PlanRole::Value(ONE))?;
    let maker = &built.deployment.plans[encoder];
    // The last parameter, after those of every plan, counts the units that the prompt's kernel is
    // made for.
    let near = maker.frame.params.len() - 1;
    assert_eq!(
        (near, maker.frame.params[near]),
        (PARAMS.len() + 1, (0, 15))
    );
    // No other one has several values: the session takes the unit's parameter by that.
    let several = maker
        .frame
        .params
        .iter()
        .enumerate()
        .filter(|(_, (least, most))| least != most);
    assert_eq!(several.map(|(p, _)| p).collect::<Vec<_>>(), [near]);
    let place = (UNIT, VarWire::Param(ParamIxWire(near as u64)));
    for class in WITH_PICTURES {
        let reader = &built.deployment.plans[of(&PlanRole::Using(class))?];
        let reads = about(&reader.entry, |t| is_number(&t.group, AUXILIARY));
        assert_eq!(reads.len(), 2, "one a card");
        for (w, s) in reads {
            let left = about(&maker.exit, |t| t.node == s.node);
            let [(v, t)] = left[..] else {
                return Err(format!("{} facts about {:?}", left.len(), s.node));
            };
            println!("read {w:?} under {s:?}\nleft {v:?} under {t:?}");
            assert_eq!(
                (v.rank, v.codec, &v.lane, &t.element),
                (w.rank, w.codec, &w.lane, &s.element)
            );
            assert!(
                v.bounds[0]
                    == LinearWire {
                        constant: 1,
                        terms: vec![],
                        stride_terms: vec![]
                    }
            );
            assert_eq!(v.bounds[1..], w.bounds[1..]);
            // The row has a value, and its unit is one of the store's.
            assert!(v.guards.is_empty() && w.guards.len() == 3 && t.pin.is_none());
            let ([made], [found]) = (&v.cells[..], &w.cells[..]) else {
                return Err("not one cell".into());
            };
            assert_eq!((made.buffer, made.width), (found.buffer, found.width));
            let mut at = found.offset.linear.clone();
            at.terms.push(place.clone());
            // The prompt's fact names the unit by the very word that finds its cell, this record's
            // in the inbox: the copy on the device has the last record's until the upload.
            assert_eq!(
                s.index.words,
                [(1, found.offset.words[0].1.clone())],
                "the name's word is not the cell's"
            );
            assert!(
                made.offset.words.is_empty() && made.offset.linear == at,
                "{:?}",
                made.offset
            );
            // The step's own key: it is a row of its record.
            assert!(
                is_number(&t.group, -2)
                    && t.index.words.is_empty()
                    && t.index.linear.terms == [(1, VarWire::Dim(0))]
            );
        }
    }
    Ok(())
}

/// **The number is read by the last product of each card alone**, and the plan is not captured: a
/// graph holds no such launch. A plan that is compared on a card as a whole replay is a captured
/// one.
#[test]
fn the_unit_is_a_number_that_one_launch_a_card_reads() -> Result<(), String> {
    for reads in [TextBeside::Apart, TextBeside::ReadsPictures] {
        let built = plans(&model(&with_layers(2, 2)?, reads, LeafNamed::Named)?, PAGES)?.built;
        for (o, p) in built.plans.iter().zip(&built.deployment.plans) {
            let near = ParamIxWire(PARAMS.len() as u64 + 1);
            let naming = launches(&built, p)
                .iter()
                .filter(|(_, read)| read.contains(&near))
                .count();
            match o.role {
                PlanRole::Value(_) => {
                    println!(
                        "{reads:?}: {} launches, parameters {:?}",
                        launches(&built, p).len(),
                        p.frame.params
                    );
                    assert!(p.captured.is_none() && naming == 2);
                    // No exchange of the cards reads it.
                    let all = launches(&built, p);
                    let joint: Vec<_> = all.iter().filter(|(l, _)| l.comm.is_some()).collect();
                    // On each card the patches, the norm in front of each of two layers, and the
                    // last one.
                    assert!(joint.len() == 2 * 4 && joint.iter().all(|(_, read)| read.is_empty()));
                }
                PlanRole::Serving(_) | PlanRole::Using(_) => {
                    assert!(
                        p.captured.is_some()
                            && naming == 0
                            && p.frame.params.len() == PARAMS.len() + 1
                    );
                }
                _ => assert!(naming == 0),
            }
        }
    }
    Ok(())
}

/// **Each captured plan has a line among the step plans**, those that go with pictures too: whoever
/// compares replays asks for one a captured plan, and is refused where a plan has no size.
#[test]
fn each_captured_plan_with_pictures_has_a_line() -> Result<(), String> {
    let built = plans(
        &model(
            &with_layers(2, 2)?,
            TextBeside::ReadsPictures,
            LeafNamed::Named,
        )?,
        PAGES,
    )?
    .built;
    let mut sizes: Vec<_> = step_sizes(&built);
    let listed = |sizes: &[_]| lines(&built.deployment, sizes, |_| [0; 32]);
    let captured = built
        .deployment
        .plans
        .iter()
        .filter(|p| p.captured.is_some())
        .count();
    assert_eq!(
        listed(&sizes)?.iter().filter(|l| l.captured).count(),
        captured
    );
    let of = |role: &PlanRole| {
        built
            .plans
            .iter()
            .position(|o| o.role == *role)
            .ok_or(format!("no plan {role:?}"))
    };
    // The plan that makes a picture's rows is not captured, and has no size.
    assert_eq!(sizes[of(&PlanRole::Value(ONE))?], None);
    let q = of(&PlanRole::Using(WITH_PICTURES[0]))?;
    sizes[q] = None;
    let refused = listed(&sizes)
        .err()
        .ok_or("a plan without a size has a line")?;
    assert!(
        refused.contains(&format!("plan {q} is captured")),
        "{refused}"
    );
    Ok(())
}
