//! **The weights that the library reads a row for each input**, in the plans of two layers: the
//! load plan brings the weights of a product to a spare place as the file has them, and one launch
//! stores them where every step reads them. The plans are right as they are built. Then one thing
//! changed at a time in that unit or around it: each is refused at the unit where it is wrong, by
//! its own reason.
use super::refusal_of;
use coral_gemma3_mi210::kernels;
use coral_kernel_mi210::declared::table_digest_of;
use coral_device_mi210::Mi210Kernels;
use coral_plan_ir::data::{
    AssertData, ContractData, DeploymentData, ProofHint, LaunchData, UnitData, ViewData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::conflict_seal::UNORDERED_UNITS;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_units::one_output::OUT_LENGTH;
use coral_plan_units::unit::{OUTPUTS_TOUCH, SHAPE};
use coral_plan_dataflow::kept_stated::CAUSE_NOT_STATED;
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::gemma3_27b::{plans_of, two_layers, JUDGED, PAGES};
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, read};

/// The plans of two layers, the load plan's number, and the units there that store weights anew.
struct Loads {
    text: String,
    plans: ReadPlans,
    load: usize,
    stores: Vec<usize>,
}

fn loads() -> Result<Loads, String> {
    let text = two_layers()?;
    let plans = plans_of(&text, &kernels::text(), PAGES)?;
    let load = plans
        .plans
        .iter()
        .position(|b| b.role == PlanRole::Load)
        .ok_or("no load plan")?;
    let of = table_digest_of("store_by_input_bf16").ok_or("no digest")?;
    let d = &plans.deployment;
    let stores = d.plans[load].units.iter().enumerate();
    let ours = |c: &ContractData| {
        c.events
            .iter()
            .flat_map(|e| &e.launches)
            .any(|l| l.digest[..] == of[..])
    };
    let stores = stores
        .filter(|(_, u)| ours(&d.contracts[u.contract.0 as usize]))
        .map(|(n, _)| n)
        .collect();
    Ok(Loads {
        text,
        plans,
        load,
        stores,
    })
}

impl Loads {
    /// The contract of unit `unit` of the load plan.
    fn contract<'a>(&self, d: &'a mut DeploymentData, unit: usize) -> &'a mut ContractData {
        let at = d.plans[self.load].units[unit].contract.0 as usize;
        &mut d.contracts[at]
    }

    /// The first unit that stores three weights: queries, keys and values. The last two are as
    /// large as each other.
    fn three(&self) -> Result<usize, String> {
        let d = &self.plans.deployment;
        let of = |u: &&usize| {
            d.contracts[d.plans[self.load].units[**u].contract.0 as usize]
                .outputs
                .len()
                == 3
        };
        self.stores
            .iter()
            .find(of)
            .copied()
            .ok_or_else(|| "no unit with three weights".to_string())
    }

    /// What refuses the plans with `change`: the cause, and whether it names the load plan and
    /// which unit of it.
    fn refused(
        &self,
        change: impl FnOnce(&mut DeploymentData),
    ) -> Result<Option<(&'static str, Option<usize>)>, String> {
        let mut d = self.plans.deployment.clone();
        change(&mut d);
        let said = refusal_of(&self.text, &d)?;
        println!("{said:?}");
        Ok(match said {
            None => None,
            Some(Refusal::Failed { cause, site, .. }) => {
                let here = site.plan == Some(self.load as u64);
                Some((cause, site.unit.filter(|_| here).map(|u| u.0 as usize)))
            }
            Some(why) => return Err(format!("{why:?}")),
        })
    }
}

/// The first byte that `v` shows, in each of its cells.
fn first(v: &ViewData) -> i64 {
    v.cells[0].offset.linear.constant
}

fn set_first(v: &mut ViewData, at: i64) {
    v.cells
        .iter_mut()
        .chain(&mut v.write_units)
        .for_each(|c| c.offset.linear.constant = at);
}

/// Changes the view of weight `w` in all that the contract says of it, its output and what the
/// launch writes there: the kernel would be true to its words. The writes stand in an order of
/// their own.
fn stored(c: &mut ContractData, w: usize, change: impl Fn(&mut ViewData)) {
    let was = first(&c.outputs[w].view);
    let written = c.events[0].writes.iter_mut().filter(|v| first(v) == was);
    written.chain([&mut c.outputs[w].view]).for_each(change);
}

/// **Each product of each layer has one such unit on each card**, and the plans are right.
#[test]
fn every_product_is_stored_once_on_each_card() -> Result<(), String> {
    let l = loads()?;
    let d = &l.plans.deployment;
    let mut sizes: Vec<usize> = l
        .stores
        .iter()
        .map(|u| {
            d.contracts[d.plans[l.load].units[*u].contract.0 as usize]
                .outputs
                .len()
        })
        .collect();
    sizes.sort_unstable();
    // Two layers on two cards: attention's output and the narrow product, one weight each; gate and
    // up; queries, keys and values.
    assert_eq!(sizes, [[1; 8].as_slice(), &[2; 4], &[3; 4]].concat());
    assert_eq!(l.refused(|_| ())?, None);
    let model = read::model(&JUDGED, config(&l.text)?)?;
    let origins = origins_of(l.plans.built.origins.clone());
    let said = verify_deployment::<LmLibrary<Mi210Kernels>>(&model, d, &origins).err();
    assert_eq!(said, None);
    Ok(())
}

/// The exit of the load plan says so too: each weight of `store` that stood at the first byte of a
/// pair stands at the second.
fn left_at(d: &mut DeploymentData, load: usize, store: BufferIx, moved: &[(i64, i64)]) {
    for f in &mut d.plans[load].exit {
        let AssertData::Stores { view, .. } = f else {
            continue;
        };
        let [cell] = &view.cells[..] else { continue };
        let to = moved
            .iter()
            .find(|(was, _)| cell.buffer == store && cell.offset.linear.constant == *was);
        if let Some((_, to)) = to {
            set_first(view, *to);
        }
    }
}

/// **One thing changed at a time.** Where the contract says of itself what it does, and the load
/// plan's exit says what it leaves, the steps' plans still ask for the weight where they read it.
#[test]
fn a_unit_that_stores_weights_wrongly_is_refused() -> Result<(), String> {
    let l = loads()?;
    let u = l.three()?;
    let d = &l.plans.deployment;
    let units = &d.plans[l.load].units;
    let c = &d.contracts[units[u].contract.0 as usize];
    let at: Vec<i64> = c.outputs.iter().map(|o| first(&o.view)).collect();
    assert_eq!(
        at,
        [0, 4096, 6144],
        "bytes: 2,048 queries, 1,024 keys and 1,024 values of one input"
    );
    let (spare, store): (BufferIx, BufferIx) = (
        c.inputs[0].view.cells[0].buffer,
        c.outputs[0].view.cells[0].buffer,
    );
    let own = units[u].stream.0;
    // The upload of the next product's first weight, into the same spare place.
    let brings = |n: &usize| {
        let c = &d.contracts[units[*n].contract.0 as usize];
        c.outputs.iter().any(|o| o.view.cells[0].buffer == spare)
    };
    let next = (u + 1..units.len()).find(brings).ok_or("no next upload")?;
    let exchange = |d: &mut DeploymentData| {
        let c = l.contract(d, u);
        // By way of a place that nothing has, for the writes are found by where they stand.
        for (w, to) in [(1, -1), (2, at[1]), (1, at[2])] {
            stored(c, w, |v| set_first(v, to));
        }
    };
    type Change<'a> = &'a dyn Fn(&mut DeploymentData);
    let cases: [(&str, Change<'_>, &str, Option<usize>); 12] = [
        (
            "keys and values exchanged",
            &exchange,
            CAUSE_NO_SOURCE,
            None,
        ),
        (
            "keys and values exchanged, and the exit says so",
            &|d| {
                exchange(d);
                left_at(d, l.load, store, &[(at[1], at[2]), (at[2], at[1])]);
            },
            CAUSE_NOT_STATED,
            None,
        ),
        (
            "the keys on the queries' bytes",
            &|d| stored(l.contract(d, u), 1, |v| set_first(v, at[0])),
            OUTPUTS_TOUCH,
            Some(u),
        ),
        (
            "the keys on the queries' bytes, and the exit says so",
            &|d| {
                stored(l.contract(d, u), 1, |v| set_first(v, at[0]));
                left_at(d, l.load, store, &[(at[1], at[0])]);
            },
            OUTPUTS_TOUCH,
            Some(u),
        ),
        (
            "keys and values take each other's input",
            &|d| {
                let c = l.contract(d, u);
                let (keys, values) = (c.outputs[1].source.clone(), c.outputs[2].source.clone());
                (c.outputs[1].source, c.outputs[2].source) = (values, keys);
            },
            SHAPE,
            Some(u),
        ),
        (
            "the queries not turned",
            &|d| {
                let c = l.contract(d, u);
                let mut plain = c.inputs[0].view.clone();
                plain.cells[0].buffer = store;
                plain.write_units = plain.cells.clone();
                stored(c, 0, |v| *v = plain.clone());
            },
            OUTPUTS_TOUCH,
            Some(u),
        ),
        (
            "the queries' rows without room for keys and values",
            &|d| {
                stored(l.contract(d, u), 0, |v| {
                    let terms = v
                        .cells
                        .iter_mut()
                        .chain(&mut v.write_units)
                        .flat_map(|c| &mut c.offset.linear.terms);
                    terms.filter(|t| t.0 == 8192).for_each(|t| t.0 = 4096);
                });
            },
            OUTPUTS_TOUCH,
            Some(u),
        ),
        (
            // The view has fewer numbers than the weight.
            "the values' last output left out",
            &|d| {
                stored(l.contract(d, u), 2, |v| {
                    v.bounds[2].constant -= v.bounds[4].constant;
                    v.bounds[3].constant -= 1;
                });
            },
            OUT_LENGTH,
            Some(u),
        ),
        (
            "no unit stores them",
            &|d| {
                let units = &mut d.plans[l.load].units;
                (units[u].contract, units[u].binding) =
                    (units[u - 1].contract, units[u - 1].binding.clone());
            },
            CAUSE_NO_SOURCE,
            None,
        ),
        // Two orders that nothing keeps: before the last upload has ended, and while the next
        // product's first is on its way to the same place.
        (
            "the launch does not wait for the uploads",
            &|d| d.plans[l.load].units[u].stream = StreamIx(1 - own),
            UNORDERED_UNITS,
            Some(u),
        ),
        (
            "the next product does not wait for the launch",
            &|d| d.plans[l.load].units[next].stream = StreamIx(1 - own),
            UNORDERED_UNITS,
            Some(next),
        ),
        (
            // That plan is true to itself: its product, its entry and its exit speak of one place.
            // The load's exit speaks of another.
            "one plan's step reads the keys as the file has them",
            &|d| {
                let as_in_file = |v: &mut ViewData| {
                    v.cells.clone_from(&c.inputs[1].view.cells);
                    v.cells[0].buffer = store;
                    v.rank = 3;
                    v.bounds.truncate(3);
                    v.guards.clear();
                };
                let keys = |v: &ViewData| {
                    v.cells.len() == 1 && v.cells[0].buffer == store && first(v) == at[1]
                };
                let steps = &mut d.plans[0];
                let mut told = 0;
                for f in steps.entry.iter_mut().chain(&mut steps.exit) {
                    if let AssertData::Stores { view, .. } = f {
                        if keys(view) {
                            as_in_file(view);
                            told += 1;
                        }
                    }
                }
                let of = |u: &UnitData| {
                    d.contracts[u.contract.0 as usize]
                        .inputs
                        .iter()
                        .any(|p| keys(&p.view))
                };
                let reads: Vec<usize> = (0..steps.units.len())
                    .filter(|n| of(&steps.units[*n]))
                    .collect();
                assert_eq!(
                    (told, reads.len()),
                    (2, 1),
                    "its entry, its exit and one product"
                );
                // A contract of its own: the other plans keep theirs.
                let mut product = d.contracts[steps.units[reads[0]].contract.0 as usize].clone();
                let port = product
                    .inputs
                    .iter()
                    .position(|p| keys(&p.view))
                    .expect("a port of the keys");
                as_in_file(&mut product.inputs[port].view);
                steps.units[reads[0]].contract = ContractIx(d.contracts.len() as u64);
                d.contracts.push(product);
                // The plan's proof that each row reads the load's one item: that of a weight which
                // every step reads as the file has it, three coordinates and the item 0.
                let plain = steps.hints.iter().find_map(|h| {
                    let ProofHint::Pieces { guards, pieces, .. } = h;
                    let one = guards.is_empty()
                        && pieces[0].reindex.sig.len() == 3
                        && pieces[0].reindex.sig[0].terms.is_empty();
                    one.then(|| pieces[0].reindex.clone())
                });
                let own = steps.hints.iter_mut().find_map(|h| match h {
                    ProofHint::Pieces {
                        unit: Some(u),
                        port: p,
                        pieces,
                        ..
                    } if (u.0, *p) == (reads[0] as u64, port as u64) => Some(pieces),
                    ProofHint::Pieces { .. } => None,
                });
                own.expect("the keys' proof")[0].reindex =
                    plain.expect("a weight in the file's order");
            },
            CAUSE_NOT_STATED,
            None,
        ),
    ];
    let mut wrong = vec![];
    for (what, change, cause, unit) in cases {
        println!("FAULT {what}");
        let said = l.refused(change)?;
        if said != Some((cause, unit)) {
            wrong.push(format!("{what}: {said:?}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    Ok(())
}

/// What is changed in a launch, and how.
type Planted = (&'static str, fn(&mut LaunchData));

/// **What no plan says of itself: the words that the kernel is given.** A plan whose launch
/// exchanges them is as true to its contract as the right one, and the card's own declaration of
/// the kernel refuses it.
#[test]
fn a_launch_with_other_words_is_none_of_the_card() -> Result<(), String> {
    let l = loads()?;
    let u = l.three()?;
    let model = read::model(&JUDGED, config(&l.text)?)?;
    let origins = origins_of(l.plans.built.origins.clone());
    let mut wrong = vec![];
    // `from`, `to`, the outputs, the inputs.
    let faults: [Planted; 3] = [
        ("outputs and inputs exchanged", |x| x.args.swap(2, 3)),
        ("the two places exchanged", |x| x.args.swap(0, 1)),
        (
            "a block of threads too few, so the last numbers are not stored",
            |x| x.grid[0].linear.constant -= 1,
        ),
    ];
    for (what, planted) in faults {
        let mut d = l.plans.deployment.clone();
        planted(&mut l.contract(&mut d, u).events[0].launches[0]);
        let said = verify_deployment::<LmLibrary<Mi210Kernels>>(&model, &d, &origins).err();
        println!("FAULT {what}: {said:?}");
        if !matches!(
            &said,
            Some(Refusal::Failed {
                rule: Rule::KernelDeclared,
                ..
            })
        ) {
            wrong.push(format!("{what}: {said:?}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    Ok(())
}
