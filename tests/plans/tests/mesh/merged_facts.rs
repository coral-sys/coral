//! **The facts of `facts.rs` on the plans of the claim with their units merged**, N of N, each with
//! a fault of its own there. What a merged program takes is read off the unit's parts, which are
//! the mesh's contracts.
use crate::Of;
use crate::facts::*;
use crate::merged::JOINED;
use crate::plans::{ClonePlans, CLASSES};
use coral_llama31_tpu::Form;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use std::collections::BTreeSet;

/// An argument as its program has it: the name, the array and the rank.
type Named = (&'static str, Array, Option<u64>);

/// A merged unit to plant in: its plan, its contract, and of each argument the place in the launch,
/// the buffer, the name and the rank.
struct Unit {
    at: usize,
    c: usize,
    args: Vec<(usize, BufferIxWire, &'static str, Option<u64>)>,
    results: BTreeSet<BufferIxWire>,
}

/// The merged units of plan `at`, in order: the first of all, then one a layer, and the last with
/// the head.
fn units(p: &Plans, at: usize) -> Vec<Unit> {
    units_that(p, at, |merged, _| merged)
}

/// The units of plan `at` that launch a program and of which `is` says yes, by whether each is a
/// merged one.
fn units_that(p: &Plans, at: usize, is: fn(bool, Runs) -> bool) -> Vec<Unit> {
    let r = Read::of(p, at);
    let wanted = |u: &usize| {
        let c = r.plan.units[*u].contract.0 as usize;
        let merged = p.origins[c].as_ref().is_some_and(|o| o.join.is_some());
        let launch = r
            .contract(*u)
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .next();
        launch.is_some_and(|l| is(merged, runs(&p.deployment, l)))
    };
    let unit = |u: usize| {
        let c = r.plan.units[u].contract.0 as usize;
        let l = &p.deployment.contracts[c].events[0].launches[0];
        let known = program(l).expect("a merged program that was learnt");
        let of = |(n, (a, k)): (usize, (&ArgWire, &Named))| {
            let (b, _) = place(a).expect("an address");
            (n, b, k.0, k.2)
        };
        Unit {
            at,
            c,
            args: l.args.iter().zip(&known.args).enumerate().map(of).collect(),
            results: written(&p.deployment.contracts[c].events[0]),
        }
    };
    (0..r.plan.units.len()).filter(wanted).map(unit).collect()
}

/// The head of a step whose layers are one program: a program of one kernel behind it, which takes
/// the rows that it gives. `None`: a step of another form.
fn head(p: &Plans, at: usize) -> Option<Unit> {
    let mut alone = units_that(p, at, |merged, runs| !merged && runs == Runs::Program);
    let head = alone.pop()?;
    (alone.is_empty() && units(p, at).len() == 1).then_some(head)
}

/// The unit of a layer in the middle, or the one of a whole step.
fn layer(p: &Plans, at: usize) -> Unit {
    let mut all = units(p, at);
    all.swap_remove(5.min(all.len() - 1))
}

impl Unit {
    /// The place and the buffer of the argument `name`.
    fn arg(&self, name: &str) -> (usize, BufferIxWire) {
        let of = self.args.iter().find(|a| a.2 == name);
        of.map(|a| (a.0, a.1))
            .unwrap_or_else(|| panic!("no argument {name}"))
    }

    /// Whether the program is a whole step, which takes the picks of the step before and leaves the
    /// next in their place: it has no new result.
    fn gives_a_token(&self) -> bool {
        let takes = |name: &str| self.args.iter().any(|a| a.2 == name);
        takes("src") && !takes("cos3") && !takes("a0")
    }

    /// The whole numbers of 32 bits that the first operator of a step reads: the tokens, or where
    /// each one is.
    fn tokens(&self) -> Option<usize> {
        let of = |name: &str| self.args.iter().find(|a| a.2 == name);
        of("src").or_else(|| of("tok")).map(|a| a.0)
    }

    /// A new result of rank `rank`, no pool: the first of one name.
    fn result(&self, rank: u64) -> (usize, BufferIxWire) {
        let is = |a: &&(usize, BufferIxWire, &'static str, Option<u64>)| {
            a.3 == Some(rank) && self.results.contains(&a.1) && !a.2.starts_with("pool")
        };
        let of = self.args.iter().find(is).expect("a result");
        (of.0, of.1)
    }
}

fn contract(p: &mut Plans, c: usize) -> &mut ContractWire {
    &mut p.deployment.contracts[c]
}

fn launch(p: &mut Plans, c: usize) -> &mut LaunchWire {
    &mut contract(p, c).events[0].launches[0]
}

/// The picks for the next step, and a weight that the program which leaves them there takes.
fn picks_and_weight(p: &Plans, at: usize) -> (BufferIxWire, BufferIxWire) {
    let is = |h: &Home| matches!(h, Home::Shared(n) if n == "last_picks");
    let picks = p.plans[at].homes.iter().find(|h| is(&h.1));
    let picks = picks.expect("the picks").2;
    let r = Read::of(p, at);
    let mut events = (0..r.plan.units.len()).map(|u| &r.contract(u).events[0]);
    let leaves = |e: &&EventWire| program(&e.launches[0]).is_some() && written(e).contains(&picks);
    let l = &events.find(leaves).expect("a sampler").launches[0];
    let known = program(l).expect("its program");
    let w = known.args.iter().position(|a| a.0 == "w0");
    let w = place(&l.args[w.expect("a weight")]).expect("an address");
    (picks, w.0)
}

/// `a` in the storage of `b`.
fn on_top(p: &mut Plans, at: usize, a: BufferIxWire, b: BufferIxWire) {
    let all = &mut p.deployment.plans[at].frame.buffers;
    all[a.0 as usize] = all[b.0 as usize].clone();
}

/// The first joins of a unit: the node that sums eight products.
fn sum_of(c: &ContractWire) -> usize {
    let is = |n: &BodyNodeWire| {
        n.args.len() == 8 && n.args.iter().all(|a| matches!(a, OperandWire::Body(_)))
    };
    c.body.iter().position(is).expect("a sum of eight")
}

const FAULTS: &[Fault] = &[
    (ONE_DEVICE, |p, at| {
        let c = layer(p, at).c;
        let chip = p.deployment.devices[1].clone();
        p.deployment.devices.push(chip);
        launch(p, c).device = p.deployment.devices.len() as u64 - 1;
    }),
    (ONE_LAUNCH, |p, at| {
        let c = layer(p, at).c;
        let more = launch(p, c).clone();
        contract(p, c).events[0].launches.push(more);
    }),
    (ONE_EVENT, |p, at| {
        let c = layer(p, at).c;
        let more = contract(p, c).events[0].clone();
        contract(p, c).events.push(more);
    }),
    (GRID, |p, at| {
        let c = layer(p, at).c;
        launch(p, c).grid[0].linear.constant = 2;
    }),
    (POINTERS, |p, at| {
        let c = layer(p, at).c;
        launch(p, c).args[0] = ArgWire::Null;
    }),
    // Two ranks' results exchanged.
    (ONE_RESULT, |p, at| {
        let u = layer(p, at);
        let ((a, _), (b, _)) = (u.result(3), u.result(5));
        launch(p, u.c).args.swap(a, b);
    }),
    // Rank 3 is given rank 5's weight.
    (OWN_RANK, |p, at| {
        let u = layer(p, at);
        let ((a, _), (b, _)) = (u.arg("w3"), u.arg("w5"));
        let args = &mut launch(p, u.c).args;
        args[a] = args[b].clone();
    }),
    (WHOLE_PORT, |p, at| {
        let u = layer(p, at);
        let w = u.arg("w3").1;
        let mut ports = contract(p, u.c).inputs.iter_mut();
        let port = ports.find(|q| q.view.cells[0].buffer == w).expect("a port");
        port.view.bounds[2].constant /= 2;
    }),
    // A part that no later node takes, and no result.
    (PART_STORED, |p, at| {
        let c = layer(p, at).c;
        let c = contract(p, c);
        let sum = sum_of(c);
        c.body[sum].args[3] = c.body[sum].args[5].clone();
    }),
    // Two chips' parts exchanged in a join.
    (OWN_VALUES, |p, at| {
        let c = layer(p, at).c;
        let c = contract(p, c);
        let sum = sum_of(c);
        c.body[sum].args.swap(3, 5);
    }),
    // Rank 3's row, a value inside the program, times rank 5's weight.
    (OWN_VALUES, |p, at| {
        let c = layer(p, at).c;
        let c = contract(p, c);
        let sum = sum_of(c);
        let [OperandWire::Body(a), OperandWire::Body(b)] =
            [&c.body[sum].args[3], &c.body[sum].args[5]]
        else {
            panic!("parts of a sum")
        };
        let (a, b) = (*a as usize, *b as usize);
        c.body[a].args[1] = c.body[b].args[1].clone();
    }),
    (OWN_RESULT, |p, at| {
        let u = layer(p, at);
        // Of a whole step it is their pages.
        let own = |rank, pool| match u.gives_a_token() {
            true => u.arg(pool).1,
            false => u.result(rank).1,
        };
        let (r, other) = (own(3, "pool3"), own(5, "pool5"));
        let outputs = &mut contract(p, u.c).outputs;
        let of =
            |b: BufferIxWire, o: &[OutputWire]| o.iter().position(|x| x.view.cells[0].buffer == b);
        let (a, b) = (
            of(r, outputs).expect("one"),
            of(other, outputs).expect("one"),
        );
        outputs[a].source = outputs[b].source.clone();
    }),
    (NO_SLICE, |p, at| {
        let slice = p
            .deployment
            .policy
            .ops
            .iter()
            .position(|o| o.id.contains("slice"));
        // A node that takes pages, which the step before wrote.
        let u = layer(p, at);
        let pool = u.arg("pool3").1;
        let c = contract(p, u.c);
        let from = |a: &OperandWire| match a {
            OperandWire::Input(i) | OperandWire::Extended { init: i, .. } => {
                c.inputs[*i as usize].view.cells[0].buffer == pool
            }
            _ => false,
        };
        let node = c.body.iter().position(|n| n.args.iter().any(from));
        c.body[node.expect("an attention")].op = slice.expect("an operator that slices") as u64;
    }),
    (COPY_WHOLE, |p, at| {
        let u = layer(p, at);
        // In a whole step it is pages.
        let to = match u.gives_a_token() {
            true => u.arg("pool1").1,
            false => u.result(1).1,
        };
        upload_into(p, u.at, to);
    }),
    // A pool's bytes given a second time, as a weight.
    (IN_PLACE, |p, at| {
        let u = layer(p, at);
        let own = |a: &&(usize, BufferIxWire, &'static str, Option<u64>)| {
            a.2 == "pool3" && u.results.contains(&a.1)
        };
        let pool = u
            .args
            .iter()
            .find(own)
            .expect("a pool that the unit stores in")
            .1;
        on_top(p, u.at, u.arg("w3").1, pool);
    }),
    (NAME, |p, at| {
        let u = units(p, at).swap_remove(0);
        let args = &mut launch(p, u.c).args;
        args[u.tokens().expect("tokens")] = args[u.arg("pos").0].clone();
    }),
];

/// That of the picks that stay, for a target that has them: they lie in a weight.
const OF_THE_PICKS: &[Fault] = &[(IN_PLACE, |p, at| {
    let (picks, weight) = picks_and_weight(p, at);
    on_top(p, at, weight, picks);
})];

/// Faults in what one program of a step gives to another. A step of one program has none to plant
/// them in: what it leaves are the pages and the picks, each in its place.
const BETWEEN: &[Fault] = &[
    // Rank 3 is given rank 5's row, which a program wrote.
    (OWN_RANK, |p, at| {
        let u = layer(p, at);
        let ((a, _), (b, _)) = (u.arg("cos3"), u.arg("cos5"));
        let args = &mut launch(p, u.c).args;
        args[a] = args[b].clone();
    }),
    // What a layer gave to the next stands where the page table should.
    (HOSTS_ALONE, |p, at| {
        let last = units(p, at).pop().expect("a last unit");
        let u = layer(p, at);
        let given = launch(p, last.c).args[last.arg("a0").0].clone();
        launch(p, u.c).args[u.arg("table").0] = given;
    }),
    (FRESH, |p, at| {
        let u = layer(p, at);
        on_top(p, u.at, u.result(3).1, u.arg("w3").1);
    }),
    // Two units' results in one place.
    (ALONE, |p, at| {
        let (u, last) = (layer(p, at), units(p, at).pop().expect("a last unit"));
        on_top(p, u.at, u.result(3).1, last.result(3).1);
    }),
    (EVERY_BYTE, |p, at| {
        let u = layer(p, at);
        let r = u.result(3).1;
        let mut views = contract(p, u.c).events[0].writes.iter_mut();
        let v = views
            .find(|v| v.write_units.iter().any(|c| c.buffer == r))
            .expect("its view");
        v.bounds[0].constant -= 1;
    }),
];

/// The same of what the arguments say.
const WRONG_BETWEEN: &[Wrong] = &[(ONE_ARRAY, "turn_h4_", "cos", |a| {
    a.shape = vec![a.shape[0], 2, a.shape[1] / 2];
})];

/// The faults of [`BETWEEN`] in a step whose layers are one program: between that and the head.
const BEFORE_THE_HEAD: &[Fault] = &[
    // The head's rank 3 is given rank 5's row, which the program before wrote.
    (OWN_RANK, |p, at| {
        let u = head(p, at).expect("a head");
        let ((a, _), (b, _)) = (u.arg("x3"), u.arg("x5"));
        let args = &mut launch(p, u.c).args;
        args[a] = args[b].clone();
    }),
    // What the layers gave stands where the head's settings should, which all ranks read.
    (HOSTS_ALONE, |p, at| {
        let h = head(p, at).expect("a head");
        let args = &mut launch(p, h.c).args;
        args[h.arg("words").0] = args[h.arg("x0").0].clone();
    }),
    (FRESH, |p, at| {
        let u = layer(p, at);
        on_top(p, u.at, u.result(3).1, u.arg("w3").1);
    }),
    // The two units' results in one place.
    (ALONE, |p, at| {
        let (u, h) = (layer(p, at), head(p, at).expect("a head"));
        on_top(p, u.at, u.result(3).1, h.result(3).1);
    }),
    (EVERY_BYTE, |p, at| {
        let u = layer(p, at);
        let r = u.result(3).1;
        let mut views = contract(p, u.c).events[0].writes.iter_mut();
        let v = views
            .find(|v| v.write_units.iter().any(|c| c.buffer == r))
            .expect("its view");
        v.bounds[0].constant -= 1;
    }),
];

/// The same of what the arguments say.
const WRONG_BEFORE_THE_HEAD: &[Wrong] = &[(ONE_ARRAY, "picked_heads_", "x", |a| {
    a.shape = vec![a.shape[0], 2, a.shape[1] / 2];
})];

const WRONG: &[Wrong] = &[
    (LENGTH, "norm_", "w", |a| a.shape[0] /= 2),
    (TABLE, "attend_", "table", |a| a.shape[0] /= 2),
    (TABLE, "attend_", "table", |a| a.element = "u32"),
    // The store and the attention say other shapes of one pool.
    (ONE_ARRAY, "attend_", "pool", |a| {
        a.shape = vec![a.shape[0] * a.shape[1], a.shape[2..].iter().product()];
    }),
    (WIDTH, "embed_", "table", |a| a.element = "bf16"),
];

#[test]
fn the_facts_hold_of_the_merged_plans() {
    learn(&JOINED);
    told("8 ranks merged", &JOINED, &shown(&JOINED)).holds_all();
}

#[test]
fn each_fact_sees_its_fault_in_the_merged_plans() {
    learn(&JOINED);
    let picks = if Of::FED { OF_THE_PICKS } else { &[] };
    let faults = [FAULTS, picks].concat();
    let serving = |at: &usize| matches!(JOINED.plans[*at].role, PlanRole::Serving(_));
    let mut steps = (0..JOINED.plans.len()).filter(serving);
    let between = match steps.any(|at| head(&JOINED, at).is_some()) {
        true => (BEFORE_THE_HEAD, WRONG_BEFORE_THE_HEAD),
        false => (BETWEEN, WRONG_BETWEEN),
    };
    each_is_seen(&JOINED, &faults, WRONG, between);
}

/// The numbers of a plan that `c` names: in its views, its facts, its arguments and its nodes.
fn named_numbers(c: &ContractWire) -> BTreeSet<u64> {
    let text = format!("{c:?}");
    let of = text.split("Param(ParamIxWire(").skip(1);
    let numbers = of.filter_map(|t| t.split(')').next()?.parse().ok());
    numbers.collect()
}

/// What the first event of `c` asks of number `n` of its plan by itself: the least and the most.
fn range_of(c: &ContractWire, n: u64) -> (Option<i64>, Option<i64>) {
    let (mut least, mut most) = (None, None);
    for a in &c.events[0].int_pre {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = a
        else {
            continue;
        };
        let l = &conclusion.linear;
        let alone = bounds.is_empty() && guards.is_empty() && conclusion.words.is_empty();
        if !alone || !l.stride_terms.is_empty() {
            continue;
        }
        match &l.terms[..] {
            [(1, VarWire::Param(p))] if p.0 == n => least = least.max(Some(-l.constant)),
            [(-1, VarWire::Param(p))] if p.0 == n => {
                most = Some(most.map_or(l.constant, |m: i64| m.min(l.constant)));
            }
            _ => {}
        }
    }
    (least, most)
}

/// Of each contract of a step's plans with a number of the plan that it names: the plan, the
/// contract, the number, and whether its first event keeps the range that the plan gives it: with
/// the same most, and with the plan's least or a lower one.
fn ranges(p: &Plans) -> Vec<(usize, usize, u64, bool)> {
    let mut all = vec![];
    for (at, plan) in p.deployment.plans.iter().enumerate() {
        if !matches!(p.plans[at].role, PlanRole::Serving(_)) {
            continue;
        }
        let of_a_program = |c: &ContractWire| {
            let l = &c.events[0].launches[0];
            runs(&p.deployment, l) == Runs::Program
        };
        let contracts: BTreeSet<usize> = plan.units.iter().map(|u| u.contract.0 as usize).collect();
        for c in contracts {
            let contract = &p.deployment.contracts[c];
            for n in of_a_program(contract)
                .then(|| named_numbers(contract))
                .into_iter()
                .flatten()
            {
                let (least, most) = plan.frame.params[n as usize];
                let (from, to) = range_of(contract, n);
                let kept = from.is_some_and(|from| from <= least) && to == Some(most);
                all.push((at, c, n, kept));
            }
        }
    }
    all
}

/// **Each live count keeps its range in every merged contract**: the rows, the requests and the
/// picks of a step, the pages and the rows of the page table. The most that the first event allows
/// is just the most that the step's plan gives the number, at each of the step sizes: it is the
/// size that the program is made for. The least may be lower than the plan's, as no live row at
/// all.
///
/// Planted: the most of every number of each contract one higher, and one lower.
#[test]
fn each_live_count_keeps_its_range() {
    let p = &*JOINED;
    let all = ranges(p);
    let steps: BTreeSet<usize> = all.iter().map(|a| a.0).collect();
    let contracts: BTreeSet<usize> = all.iter().map(|a| a.1).collect();
    let kept = all.iter().filter(|a| a.3).count();
    eprintln!(
        "RANGES of live counts: {kept} of {} kept, in {} contracts of {} step sizes",
        all.len(),
        contracts.len(),
        steps.len()
    );
    let lost: Vec<String> = all
        .iter()
        .filter(|a| !a.3)
        .map(|(at, c, n, _)| {
            let said = range_of(&p.deployment.contracts[*c], *n);
            let plan = p.deployment.plans[*at].frame.params[*n as usize];
            format!("plan {at}, contract {c}, number {n}: {said:?} and {plan:?}")
        })
        .collect();
    assert_eq!(lost, Vec::<String>::new());
    assert_eq!(steps.len(), CLASSES.len());
    assert!(!all.is_empty(), "no contract names a number");

    for by in [1, -1] {
        let mut wrong = p.clone_plans();
        for c in &contracts {
            for a in &mut wrong.deployment.contracts[*c].events[0].int_pre {
                let AssertWire::AllHold {
                    conclusion, bounds, ..
                } = a
                else {
                    continue;
                };
                let l = &mut conclusion.linear;
                if bounds.is_empty() && matches!(&l.terms[..], [(-1, VarWire::Param(_))]) {
                    l.constant += by;
                }
            }
        }
        let seen = ranges(&wrong).iter().filter(|a| !a.3).count();
        eprintln!(
            "RANGES planted, the most by {by}: {seen} of {} seen",
            all.len()
        );
        assert_eq!(seen, all.len());
    }
}
