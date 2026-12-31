//! **The weights that this server keeps twice**: q, k and v, and o of every layer, as their files
//! have them for the steps of one to four rows and a row for each input for the others. The load
//! plan brings each to the card once, and the launch that stores it by input reads that copy. The
//! plans are right as they are built. Then one thing changed at a time is refused, by its own
//! reason.
use coral_kernel_mi210::declared::table_digest_of;
use coral_plan_ir::data::{ArgData, AssertData, ContractData, DeploymentData, UnitData, ViewData};
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::conflict_seal::UNORDERED_UNITS;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_dataflow::kept_stated::CAUSE_NOT_STATED;
use coral_plan_dataflow::reach_reindex::CAUSE_REINDEX_CELLS;
use coral_plan_dataflow::values_src::{CAUSE_NO_SOURCE, CAUSE_WRITER_BETWEEN};
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, PictureModel, TextBeside};
use coral_test_plans::read::ReadPlans;
use std::collections::BTreeMap;

/// Two layers of the text and two of the encoder.
struct Twice {
    model: PictureModel,
    plans: ReadPlans,
    load: usize,
    /// The first unit of the load plan that stores queries, keys and values by input.
    stores: usize,
    /// The buffer where they stand as their files have them, and the one with a row for each input.
    file: BufferIx,
    input: BufferIx,
}

fn buffer(v: &ViewData) -> BufferIx {
    v.cells[0].buffer
}

/// The first byte that `v` shows.
fn first(v: &ViewData) -> i64 {
    v.cells[0].offset.linear.constant
}

/// `change` for every view of `c` and every pointer that its launches are given: the buffer and the
/// first byte of each. So the contract says of itself what its launches do.
fn move_views_and_pointers(c: &mut ContractData, change: impl Fn(&mut BufferIx, &mut i64)) {
    let ports = c
        .inputs
        .iter_mut()
        .map(|p| &mut p.view)
        .chain(c.outputs.iter_mut().map(|o| &mut o.view));
    let events = c.events.iter_mut().flat_map(|e| {
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgData::Ptr { buffer, offset } = a {
                change(buffer, &mut offset.linear.constant);
            }
        }
        e.reads.iter_mut().chain(&mut e.writes)
    });
    for v in ports.chain(events) {
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| change(&mut c.buffer, &mut c.offset.linear.constant));
    }
}

fn built() -> Result<Twice, String> {
    let model = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let plans = plans(&model, PAGES)?;
    let load = plans
        .plans
        .iter()
        .position(|b| b.role == PlanRole::Load)
        .ok_or("no load plan")?;
    let of = table_digest_of("store_by_input_bf16").ok_or("no digest")?;
    let d = &plans.deployment;
    let ours = |c: &ContractData| {
        c.events
            .iter()
            .flat_map(|e| &e.launches)
            .any(|l| l.digest[..] == of[..])
    };
    let contract = |u: &UnitData| &d.contracts[u.contract.0 as usize];
    let stores = d.plans[load]
        .units
        .iter()
        .position(|u| ours(contract(u)) && contract(u).outputs.len() == 3);
    let stores = stores.ok_or("no unit with three weights")?;
    let c = contract(&d.plans[load].units[stores]);
    let (file, input) = (buffer(&c.inputs[0].view), buffer(&c.outputs[0].view));
    Ok(Twice {
        model,
        load,
        stores,
        file,
        input,
        plans,
    })
}

impl Twice {
    /// The units of plan `plan` with a contract of which `is` holds.
    fn units(&self, plan: usize, is: impl Fn(&ContractData) -> bool) -> Vec<usize> {
        let d = &self.plans.deployment;
        let units = d.plans[plan].units.iter().enumerate();
        units
            .filter(|(_, u)| is(&d.contracts[u.contract.0 as usize]))
            .map(|(n, _)| n)
            .collect()
    }

    /// Unit `unit` of plan `plan` gets a contract of its own, with `change`: the other plans keep
    /// theirs.
    fn change(
        &self,
        d: &mut DeploymentData,
        plan: usize,
        unit: usize,
        change: impl FnOnce(&mut ContractData),
    ) {
        let mut own = d.contracts[d.plans[plan].units[unit].contract.0 as usize].clone();
        change(&mut own);
        d.plans[plan].units[unit].contract = ContractIx(d.contracts.len() as u64);
        d.contracts.push(own);
    }

    /// What refuses the plans with `change`: the cause, the plan and the unit.
    fn refused(&self, change: impl FnOnce(&mut DeploymentData)) -> Result<Option<Said>, String> {
        let mut d = self.plans.deployment.clone();
        change(&mut d);
        let said = verify_plan::<LmLibrary>(&self.model.data(), &d).err();
        println!("{said:?}");
        Ok(match said {
            None => None,
            Some(Refusal::Failed { cause, site, .. }) => {
                Some((cause, site.plan, site.unit.map(|u| u.0)))
            }
            Some(why) => return Err(format!("{why:?}")),
        })
    }
}

/// The cause of a refusal, its plan and its unit.
type Said = (&'static str, Option<u64>, Option<u64>);

/// **Each of these weights stands in two places and comes from the host once**, and which steps
/// read which.
#[test]
fn the_narrow_products_weights_stand_twice() -> Result<(), String> {
    let t = built()?;
    let d = &t.plans.deployment;
    assert_eq!(t.refused(|_| ())?, None);
    let frame = &d.plans[t.load].frame;
    let mut places: BTreeMap<_, Vec<BufferIx>> = BTreeMap::new();
    for f in &d.plans[t.load].exit {
        if let AssertData::Stores { view, target } = f {
            let card = frame.allocs[frame.buffers[buffer(view).0 as usize].alloc as usize].device;
            places
                .entry((card, target.node.base.0, target.node.sub))
                .or_default()
                .push(buffer(view));
        }
    }
    let twice = places.values().filter(|p| p.len() == 2).count();
    // Queries, keys, values and attention's output, of two layers on two cards.
    assert_eq!(
        (twice, places.values().filter(|p| p.len() > 2).count()),
        (16, 0)
    );
    let mut steps: Vec<([u64; 2], bool, bool)> = vec![];
    for (n, p) in t.plans.plans.iter().enumerate() {
        let PlanRole::Serving(buckets) = p.role else {
            continue;
        };
        let reads = |b| {
            !t.units(n, |c| c.inputs.iter().any(|p| buffer(&p.view) == b))
                .is_empty()
        };
        steps.push((
            [buckets.requests, buckets.tokens],
            reads(t.file),
            reads(t.input),
        ));
    }
    println!("{steps:?}");
    assert!(
        steps.iter().any(|s| s.1) && steps.iter().any(|s| s.2),
        "both are read"
    );
    for ([_, rows], file, input) in steps {
        assert_eq!((file, input), (rows <= 4, rows > 4), "{rows} rows");
    }
    Ok(())
}

/// **One thing changed at a time.**
#[test]
fn a_copy_that_is_not_the_weight_is_refused() -> Result<(), String> {
    let t = built()?;
    let d = &t.plans.deployment;
    let load = Some(t.load as u64);
    let c = &d.contracts[d.plans[t.load].units[t.stores].contract.0 as usize];
    let at: Vec<i64> = c.inputs.iter().map(|p| first(&p.view)).collect();
    let brings = |w: usize| {
        let of = t.units(t.load, |c| {
            c.outputs
                .iter()
                .any(|o| buffer(&o.view) == t.file && first(&o.view) == at[w])
        });
        match of[..] {
            [one] => Ok(one),
            _ => Err(format!("{of:?} bring weight {w}")),
        }
    };
    let (queries, keys, values) = (brings(0)?, brings(1)?, brings(2)?);
    let small = t.units(0, |c| c.inputs.iter().any(|p| buffer(&p.view) == t.file));
    let [small] = small[..] else {
        return Err(format!("{small:?} read them in the first plan"));
    };
    let moved = |c: &mut ContractData, to: i64| {
        move_views_and_pointers(c, |b, first| {
            if *b == t.file {
                *first = to;
            }
        });
    };
    // The keys come where the steps read the values, and the values where they read the keys: both
    // are as large.
    let exchanged = |d: &mut DeploymentData| {
        t.change(d, t.load, keys, |c| moved(c, at[2]));
        t.change(d, t.load, values, |c| moved(c, at[1]));
    };
    type Change<'a> = &'a dyn Fn(&mut DeploymentData);
    let cases: [(&str, Change<'_>, Said); 6] = [
        (
            "a step of one row reads the weights by input as though they were the file's",
            &|d| {
                t.change(d, 0, small, |c| {
                    move_views_and_pointers(c, |b, _| {
                        if *b == t.file {
                            *b = t.input;
                        }
                    });
                });
            },
            (CAUSE_REINDEX_CELLS, Some(0), Some(small as u64)),
        ),
        (
            "nothing brings the keys: the queries come twice",
            &|d| {
                let units = &mut d.plans[t.load].units;
                let other = (units[queries].contract, units[queries].binding.clone());
                (units[keys].contract, units[keys].binding) = other;
            },
            (CAUSE_NO_SOURCE, load, Some(t.stores as u64)),
        ),
        (
            "keys and values exchanged",
            &exchanged,
            (CAUSE_NO_SOURCE, load, Some(t.stores as u64)),
        ),
        (
            "keys and values exchanged, and the launch and the exit say so",
            &|d| {
                exchanged(d);
                let other = |b: &mut BufferIx, first: &mut i64| {
                    let to = [(at[1], at[2]), (at[2], at[1])]
                        .into_iter()
                        .find(|(was, _)| (*b, *first) == (t.file, *was));
                    if let Some((_, to)) = to {
                        *first = to;
                    }
                };
                // The launch reads them at the words that it is given, which a card's own check of
                // its kernels asks about.
                t.change(d, t.load, t.stores, |c| {
                    let reads = c.events.iter_mut().flat_map(|e| &mut e.reads);
                    let views = reads.chain(c.inputs.iter_mut().map(|p| &mut p.view));
                    views
                        .flat_map(|v| &mut v.cells)
                        .for_each(|c| other(&mut c.buffer, &mut c.offset.linear.constant));
                });
                for f in &mut d.plans[t.load].exit {
                    if let AssertData::Stores { view, .. } = f {
                        view.cells
                            .iter_mut()
                            .for_each(|c| other(&mut c.buffer, &mut c.offset.linear.constant));
                    }
                }
            },
            (CAUSE_NOT_STATED, Some(0), None),
        ),
        (
            "the launch does not wait for the copy",
            &|d| {
                let stream = &mut d.plans[t.load].units[t.stores].stream;
                *stream = StreamIx(1 - stream.0);
            },
            (UNORDERED_UNITS, load, Some(t.stores as u64)),
        ),
        (
            "the launch stores over the copy",
            &|d| {
                t.change(d, t.load, t.stores, |c| {
                    move_views_and_pointers(c, |b, _| {
                        if *b == t.input {
                            *b = t.file;
                        }
                    });
                });
            },
            (CAUSE_WRITER_BETWEEN, load, None),
        ),
    ];
    let mut wrong = vec![];
    for (what, change, asked) in cases {
        println!("FAULT {what}");
        let said = t.refused(change)?;
        if said != Some(asked) {
            wrong.push(format!("{what}: {said:?}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    Ok(())
}
