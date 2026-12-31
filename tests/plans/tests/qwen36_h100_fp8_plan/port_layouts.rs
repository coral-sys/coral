//! **A port in blocks whose layout is wrong is refused by what stored its value.** The unit check
//! asks of a port that its points are its elements, one for each, and not where its cells lie: two
//! elements at one byte, or two blocks at one scale, is no fault of the points. So a port alone
//! with such a layout reads what no unit stored in that form. Where the unit that stores it, and
//! each fact on it, has the same wrong layout, the store is refused: of an output the check asks
//! where the cells lie.
use super::{plans, TWO};
use coral_model_qwen36::Qwen36Fp8;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData, ViewData};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_plan_units::one_output::{BLOCKS_MEET, ELEMENTS_MEET};
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::qwen36_h100::PUBLISHED_FP8;
use coral_test_plans::{config, read};

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn dim_of(t: &(i64, VarData)) -> Option<u64> {
    match t.1 {
        VarData::Dim(d) => Some(d),
        _ => None,
    }
}

/// Codes of one byte, row after row, and one scale for each block of a row.
fn coded(v: &ViewData) -> bool {
    v.rank == 5 && v.cells.len() == 2 && v.cells[0].width == 1 && v.cells[1].width == 4
}

/// Both read the same two places at each point.
fn same_cells(a: &ViewData, b: &ViewData) -> bool {
    let terms = |l: &LinearData| -> Vec<(i64, Option<u64>)> {
        l.terms.iter().map(|t| (t.0, dim_of(t))).collect()
    };
    a.rank == b.rank
        && a.cells.len() == b.cells.len()
        && a.cells.iter().zip(&b.cells).all(|(x, y)| {
            let (p, q) = (&x.offset.linear, &y.offset.linear);
            x.buffer == y.buffer
                && x.width == y.width
                && p.constant == q.constant
                && terms(p) == terms(q)
        })
}

/// A pair of coordinates more, which splits the element into bytes of two: the elements `2 b` and
/// `2 b + 1` are at byte `b`.
fn two_at_a_byte(v: &mut ViewData) {
    let (r, k) = (v.rank, v.bounds[2].constant);
    v.rank = r + 2;
    v.bounds.push(linear(k / 2, vec![]));
    v.bounds.push(linear(2, vec![]));
    for s in [1, -1] {
        let split = vec![
            (s, VarData::Dim(2)),
            (-2 * s, VarData::Dim(r)),
            (-s, VarData::Dim(r + 1)),
        ];
        v.guards.push(AffineData {
            linear: linear(0, split),
            words: vec![],
        });
    }
    let at = &mut v.cells[0].offset.linear.terms;
    at.retain(|t| dim_of(t).is_none_or(|d| d < 2));
    at.push((1, VarData::Dim(r)));
    stores_its_code(v);
}

/// The one write unit of a view that has some is its code.
fn stores_its_code(v: &mut ViewData) {
    if !v.write_units.is_empty() {
        v.write_units = vec![v.cells[0].clone()];
    }
}

type Edit = fn(&mut ViewData);
/// What is wrong, and what the check of the store says of it.
const FAULTS: [(&str, Edit, &str); 3] = [
    ("two elements at one byte", two_at_a_byte, ELEMENTS_MEET),
    (
        "two elements at the halves of a byte",
        |v| {
            two_at_a_byte(v);
            v.lane = linear(0, vec![(1, VarData::Dim(v.rank - 1))]);
        },
        ELEMENTS_MEET,
    ),
    (
        "the scales laid as for a step of one row",
        |v| {
            // The scales of a block lie side by side, one for each row. With the next block's only
            // one scale on, row 1 of a block has that of row 0 of the next.
            let steps = v.cells[1].offset.linear.terms.iter_mut();
            steps.filter(|t| dim_of(t) == Some(3)).for_each(|t| t.0 = 4);
        },
        BLOCKS_MEET,
    ),
];

fn refused(d: &DeploymentData) -> Result<Option<(Rule, &'static str)>, String> {
    let model = read::model(&Qwen36Fp8, config(PUBLISHED_FP8)?)?;
    match verify_plan::<Fp8Library>(&model, d).err() {
        None => Ok(None),
        Some(Refusal::Failed { rule, cause, .. }) => Ok(Some((rule, cause))),
        Some(other) => Err(format!("{other:?}")),
    }
}

/// `edit` on each view with the cells of `like`: ports, outputs and facts. How many ports, outputs
/// and facts they were.
fn everywhere(d: &mut DeploymentData, like: &ViewData, edit: Edit) -> [usize; 3] {
    let mut met = [0; 3];
    let mut each = |v: &mut ViewData, of: usize| {
        if same_cells(v, like) {
            edit(v);
            met[of] += 1;
        }
    };
    for c in &mut d.contracts {
        c.inputs.iter_mut().for_each(|q| each(&mut q.view, 0));
        c.outputs.iter_mut().for_each(|o| each(&mut o.view, 1));
    }
    for p in &mut d.plans {
        for a in p.entry.iter_mut().chain(&mut p.exit) {
            if let AssertData::Stores { view, .. } = a {
                each(view, 2);
            }
        }
    }
    met
}

#[test]
fn a_port_in_blocks_with_a_wrong_layout_is_refused() -> Result<(), String> {
    let d = &plans(&TWO)?.deployment;
    assert_eq!(refused(d)?, None, "the served plans");
    let stored = |v: &ViewData| {
        d.contracts
            .iter()
            .any(|c| c.outputs.iter().any(|o| same_cells(&o.view, v)))
    };
    let (c, p) = (0..d.contracts.len())
        .flat_map(|c| (0..d.contracts[c].inputs.len()).map(move |p| (c, p)))
        .find(|(c, p)| {
            let v = &d.contracts[*c].inputs[*p].view;
            coded(v) && stored(v)
        })
        .ok_or("no port in blocks that a unit stores")?;
    let like = &d.contracts[c].inputs[p].view;
    std::thread::scope(|s| {
        let asked: Vec<_> = FAULTS
            .iter()
            .map(|(what, edit, cause)| {
                s.spawn(move || {
                    let mut alone = d.clone();
                    edit(&mut alone.contracts[c].inputs[p].view);
                    assert_eq!(
                        refused(&alone)?,
                        Some((Rule::ReachingDefs, CAUSE_NO_SOURCE)),
                        "{what}: the port alone"
                    );
                    let mut all = d.clone();
                    let met = everywhere(&mut all, like, *edit);
                    assert!(met[0] > 0 && met[1] > 0, "{what}: {met:?}");
                    assert_eq!(
                        refused(&all)?,
                        Some((Rule::Bindings, *cause)),
                        "{what}: the store and the facts too, {met:?}"
                    );
                    Ok::<(), String>(())
                })
            })
            .collect();
        asked
            .into_iter()
            .try_for_each(|t| t.join().map_err(|_| "a thread stopped".to_string())?)
    })
}
