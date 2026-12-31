//! Llama 3.1 8B over four devices: the partition uses that the plan builder writes, run through the
//! law that judges them, over all 32 layers, and a wrong one of each kind, which the law refuses by
//! its reason. No kernel and no plan: `tests/fake-driver` has these.
use coral_model_llama31::tp2::HALVES;
use coral_model_llama31::{Config, Model};
use coral_planner_lm::plan::halves::{split, Split};
use coral_graph_ir::plugin::law::LawSpec;
use coral_plan_schema::data::{AxisWire, PartUseWire};
use coral_plan_schema::graph::ModelGraph;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::{checked, nothing};
use coral_test_plans::{config, Law, Ops};

fn four() -> Result<(ModelGraph, Split), String> {
    let mut g =
        Model::new(Config::read(&mut config(EIGHT_B)?).map_err(|e| format!("{e:?}"))?)?.graph;
    let s = split(&mut g, &HALVES, 4)?;
    Ok((g, s))
}

fn check(g: &ModelGraph, u: &PartUseWire) -> Result<(), &'static str> {
    let mut d = nothing();
    d.policy.ops = g.registered_specs();
    d.reference_graph.parts = vec![u.clone()];
    let d = checked(&d);
    <Law as LawSpec<Ops>>::check_part(&d.policy.ops, &[], &d.reference_graph.parts[0])
}

/// Every use has four parts and passes, and every split node of the 32 layers has one.
#[test]
fn every_row_of_four_passes_the_law() -> Result<(), String> {
    let (g, s) = four()?;
    assert_eq!(
        (s.cards, s.parts.len(), s.nodes.len()),
        (4, 10, 32 * 11 + 1)
    );
    for (i, u) in s.parts.iter().enumerate() {
        let op = &g.ops[u.op as usize];
        assert_eq!((u.parts.len(), u.ops.len()), (4, 4), "row {i}");
        assert_eq!(
            check(&g, u),
            Ok(()),
            "row {i}: {} {:?}",
            op.id,
            op.attributes
        );
    }
    Ok(())
}

/// The third card's part is planted wrong, in each way that a card can be: its run, its operator,
/// what it reads, what it hands on; a join of too few; and copies that are counted as parts.
#[test]
fn a_wrong_part_of_the_third_card_is_refused() -> Result<(), String> {
    let (g, s) = four()?;
    let row = |axis: AxisWire| {
        let of =
            |p: &&PartUseWire| std::mem::discriminant(&p.axis) == std::mem::discriminant(&axis);
        s.parts.iter().find(of).cloned().ok_or("no such row")
    };
    let (out, sum) = (row(AxisWire::Output)?, row(AxisWire::Reduction)?);
    // The table with the uses of two devices after those of four: a sum of two is the wrong join.
    let mut both = g.clone();
    let halves = split(&mut both, &HALVES, 2)?;
    let half = halves
        .parts
        .iter()
        .find(|p| p.op == sum.op && p.axis == sum.axis)
        .ok_or("no half")?
        .combine;
    type Plant = fn(&mut PartUseWire, u64);
    let faults: [(&PartUseWire, &str, Plant); 6] = [
        (
            &out,
            "partition: a part starts before the part ahead of it ends",
            |u, _| u.parts[2] = u.parts[1].clone(),
        ),
        (
            &out,
            "partition: a part's op is not the split op at the part's size",
            |u, _| u.ops[2] = u.op,
        ),
        (
            &out,
            "partition: an input's slices are not the parts' runs",
            |u, _| {
                let l = u.in_slices.iter_mut().flatten().next();
                l.into_iter().for_each(|l| l.ops[2] = l.ops[1]);
            },
        ),
        (
            &out,
            "partition: the output's slices are not the parts' runs",
            |u, _| {
                u.out_slices.iter_mut().for_each(|l| l.ops[2] = l.ops[3]);
            },
        ),
        (
            &sum,
            "partition: a reduction split's combine is not the sum of its parts",
            |u, half| u.combine = half,
        ),
        // Four copies of the whole product, added: each is right by itself, and their sum is four
        // times the value.
        (
            &sum,
            "partition: a part's op is not the split op at the part's size",
            |u, _| {
                u.ops = vec![u.op; 4];
                u.in_slices.iter_mut().for_each(|l| *l = None);
                u.in_axes.iter_mut().for_each(|a| *a = None);
            },
        ),
    ];
    for (right, why, plant) in faults {
        let mut wrong = right.clone();
        plant(&mut wrong, half);
        assert_eq!(
            (check(&both, right), check(&both, &wrong)),
            (Ok(()), Err(why))
        );
    }
    Ok(())
}
