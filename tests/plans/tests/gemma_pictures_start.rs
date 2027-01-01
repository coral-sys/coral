//! **Gemma 3 27B with pictures on the mesh, as far as a start goes without chips**: the plans of
//! the target `tpu-gemma3-pictures` through the plan verifier, the check of each program's data
//! against its launch, what the scheduler is told of a picture, and the memory of each chip.
//!
//! Each step prints what it finds, and the test names what a start would refuse. Beside it what no
//! start says: that the facts of a picture's rows are there, that the twins stand the right way
//! round, and which rows of a weight lie on which chip.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_backend_compiled_fit::plans::{check_moves, check_plans};
use coral_gemma3_tpu::{
    plans_with_pictures, served_plans, tpu_gemma3, tpu_gemma3_pictures, PAGES, PICTURE_PAGES,
};
use coral_kernel_tpu::declared::all_codes;
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_plan_schema::contract_data::{ArgWire, AssertWire, LaunchWire};
use coral_plan_schema::data::{ContractWire, DeploymentWire};
use coral_plan_schema::model::WeightSourceWire;
use coral_plan_schema::program::{ElementWire, ProgramPlaceWire, ProgramTakesWire, ProgramWire};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::{Placement, PlanPurpose, StepLimits};
use coral_plan_schema::token_step::TokenModel;
use coral_server_startup::{check_chips, check_placement, value_plans, Application, Options};
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};

/// The tokens that stand for a picture.
const PICTURE: u32 = 256;

/// The programs with data that the plans of `d` launch, by the digests of their texts, and how many
/// launches there are of no program with data, by the names of their kernels' digests.
fn programs(
    d: &DeploymentWire,
    data: fn(&[u8; 32]) -> Option<ProgramWire>,
) -> (Vec<ProgramWire>, BTreeMap<String, usize>) {
    let (mut all, mut none) = (BTreeMap::new(), BTreeMap::new());
    let units = d.plans.iter().flat_map(|p| &p.units);
    let events = units.flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    for l in events.flat_map(|e| &e.launches) {
        let text = <[u8; 32]>::try_from(&l.digest[..]).expect("a digest");
        match data(&text) {
            Some(p) => {
                all.insert(text, p);
            }
            None => {
                let name: String = l.digest[..6].iter().map(|b| format!("{b:02x}")).collect();
                *none.entry(name).or_default() += 1;
            }
        }
    }
    (all.into_values().collect(), none)
}

/// The planner of a target, before its plans are listed for a start.
type PlansOf =
    fn(ConfigReader, &TokenModel, &KernelCatalogWire, &Placement) -> Result<Plans, String>;

/// The plans of `target`, whose stores have `pages`, where a start puts them.
fn built(target: &Application, pages: [u64; 2], planner: PlansOf) -> (Plans, TokenModel) {
    let options = Options::default();
    let sizing = target.sizing(TWENTY_SEVEN_B.as_bytes(), &options, None);
    let sizing = sizing.unwrap_or_else(|e| panic!("no start: {e}"));
    let at = sizing.placement(pages[0], false);
    let at = at.unwrap_or_else(|e| panic!("no place: {e}"));
    assert_eq!(at.pages, pages);
    let read = config(TWENTY_SEVEN_B).expect("a config");
    let p = planner(read, &sizing.model, &sizing.catalog, &at);
    let p = p.unwrap_or_else(|e| panic!("no plans: {e}"));
    let roles: Vec<_> = p.plans.iter().map(|o| format!("{:?}", o.role)).collect();
    println!("{}: {} plans: {roles:?}", target.name, roles.len());
    (p, sizing.model)
}

/// What the start says, a line each, and the lines that refuse.
#[derive(Default)]
struct Said(Vec<String>);

impl Said {
    fn say(&mut self, what: &str, r: Result<String, String>) {
        match r {
            Ok(found) => println!("OK {what}: {found}"),
            Err(why) => {
                println!("REFUSED {what}: {why}");
                self.0.push(format!("{what}: {why}"));
            }
        }
    }
}

/// What the plan verifier says, with the mesh's own table of kernels.
fn verified(p: &Plans, model: &TokenModel) -> Result<String, String> {
    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let data = model_of(model.reference.data.clone());
    verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&data, &d, &origins)
        .map(|_| "takes them".to_string())
        .map_err(|e| format!("{e:?}"))
}

/// What a start asks of any target's plans beside the plan verifier, with no chip there.
fn checks(target: &Application, batches: u32, p: &Plans, to: &mut Said) {
    let uses = p.uses().unwrap_or_else(|e| panic!("no uses: {e}"));
    let d = checked(&p.deployment);

    // Each program against its launch, and what each chip holds.
    let chips = target.card.chips.expect("the mesh has chips");
    let (all, none) = programs(&p.deployment, chips.program);
    println!(
        "{} programs with data, launches without: {none:?}",
        all.len()
    );
    let refs: Vec<&ProgramWire> = all.iter().collect();
    // A unit whose program is not there refuses the start. It is named, and all others are asked.
    let has = |l: &LaunchWire| {
        let text = <[u8; 32]>::try_from(&l.digest[..]).expect("a digest");
        l.digest.starts_with(b"coral") || (chips.program)(&text).is_some()
    };
    let known = |c: &ContractWire| c.events.iter().flat_map(|e| &e.launches).all(has);
    let mut d = d;
    let mut lacking = vec![];
    for (q, plan) in d.plans.iter_mut().enumerate() {
        let had = plan.units.len();
        let of = |c: usize| known(&p.deployment.contracts[c]);
        plan.units.retain(|u| of(u.contract.0 as usize));
        if plan.units.len() < had {
            let n = had - plan.units.len();
            lacking.push(format!("plan {q} {:?}: {n} of {had}", p.plans[q].role));
        }
    }
    if !lacking.is_empty() {
        to.say("units without a program", Err(lacking.join(", ")));
    }
    let fit = check_moves(&d, &refs).and_then(|()| check_plans(&d, &refs));
    to.say(
        "the programs' data",
        fit.map(|n| format!("{n} launches fit"))
            .map_err(|e| format!("plan {} unit {}: {:?}", e.plan, e.unit, e.why)),
    );
    let most = p.deployment.plans.iter().map(|q| &q.frame.params);
    let most: Vec<i64> = most
        .max_by_key(|q| q.len())
        .map(|q| q.iter().map(|r| r.1).collect())
        .unwrap_or_default();
    let fixed = (target.card.root.constants)();
    let held = check_chips(&p.deployment, &uses, &most, 1, &chips, batches, &fixed);
    let held = held.map(|l| l.join("; ")).and_then(|l| {
        // The start says this in a line and goes on, since it refuses such a program elsewhere.
        if l.contains("was not added up") {
            Err(l)
        } else {
            Ok(l)
        }
    });
    to.say("the memory of each chip", held);
    // The same by the plans alone, all chips together: it needs no program's data.
    let limit = fixed.max_plan_device_bytes;
    let all = check_placement(&p.deployment, &uses, &most, 1, limit);
    to.say(
        "the memory of all chips",
        all.map(|m| format!("{m:?} of {limit}")),
    );
}

/// How often `c` says each of the four facts of a picture's rows, by their form: a group's end is
/// at most a picture away; a row that sees past itself ends with the next one; and the first row of
/// a picture, first of the step or behind another group, has the whole of it before it.
fn facts(c: &ContractWire) -> [usize; 4] {
    let picture = i64::from(PICTURE);
    let mut found = [0; 4];
    for a in c.events.iter().flat_map(|e| &e.int_pre) {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = a
        else {
            continue;
        };
        let two = conclusion.words.len() == 2;
        let far = conclusion.linear.constant.abs() == picture;
        // The two words are of one table, a row apart.
        let neighbours = two && {
            let (x, y) = (&conclusion.words[0].1, &conclusion.words[1].1);
            let by_row = x.index.terms == y.index.terms;
            x.buffer == y.buffer && by_row && x.index.constant != y.index.constant
        };
        let guarded = guards.first().is_some_and(|g| g.words.len() == 2);
        match (guards.len(), far && two, neighbours && guarded) {
            (0, true, _) => found[0] += 1,
            // All tables stand in one buffer: what tells these two apart is the picture's length.
            (1, true, _) => found[2] += 1,
            (1, _, true) => found[1] += 1,
            (2, true, _) => found[3] += 1,
            _ => {}
        }
    }
    found
}

/// The facts of a picture's rows in the plans of a step with a picture, for each plan the sum of
/// its contracts. A plan without one of the four is named: the plan verifier takes it all the same.
fn facts_of_plans(p: &Plans) -> Result<String, String> {
    let mut said = vec![];
    for (q, o) in p.plans.iter().enumerate() {
        if !matches!(o.role, PlanRole::Using(_)) {
            continue;
        }
        let mut sum = [0; 4];
        for u in &p.deployment.plans[q].units {
            let of = facts(&p.deployment.contracts[u.contract.0 as usize]);
            (0..4).for_each(|i| sum[i] += of[i]);
        }
        said.push(format!("plan {q}: {sum:?}"));
        if sum.contains(&0) {
            return Err(format!("not all four: {}", said.join(", ")));
        }
    }
    match said.len() {
        0 => Err("no plan reads a picture".to_string()),
        n => Ok(format!("{n} plans, {}", said.join(", "))),
    }
}

/// The count of the facts sees one that is missing: the last fact of a picture's rows is taken out.
fn planted_without_a_fact(p: &mut Plans) -> Result<String, String> {
    for c in &mut p.deployment.contracts {
        // A fact is the fourth if the contract has one less without it.
        for e in 0..c.events.len() {
            let mut at = 0;
            while at < c.events[e].int_pre.len() {
                let had = facts(c)[3];
                if had == 0 {
                    break;
                }
                let fact = c.events[e].int_pre.remove(at);
                if facts(c)[3] == had {
                    c.events[e].int_pre.insert(at, fact);
                    at += 1;
                }
            }
        }
    }
    match facts_of_plans(p) {
        Err(why) => Ok(why),
        Ok(found) => Err(format!("a missing fact is not seen: {found}")),
    }
}

#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn a_start_without_chips_takes_the_plans_with_pictures() {
    asked(plans_with_pictures);
}

/// The rows of the picture's table of positions that each chip computes, and the numbers of a row.
const PLACES_A_CHIP: i64 = 512;
const PICTURE_WIDTH: i64 = 1152;

/// What a pointer of the encoder's launch leads to: the rank whose buffer it is, which is the chip
/// that its array goes to (to a plan the eight chips are one device), the weight's node, and
/// the first number of that weight that lies there.
type Part = (u64, u64, i64);

/// Where the array of argument `slot` of the encoder's launch lies and what the plan's facts at the
/// start of a run say it holds. `q` is the encoder's plan, `u` its unit with a program.
fn part_under(p: &Plans, q: usize, u: usize, slot: u32) -> Result<Part, String> {
    let d = &p.deployment;
    let plan = &d.plans[q];
    let c = &d.contracts[plan.units[u].contract.0 as usize];
    let launch = &c.events[0].launches[0];
    let ArgWire::Ptr { buffer, offset } = &launch.args[slot as usize] else {
        return Err(format!("argument {slot} is no pointer"));
    };
    let ranks: BTreeSet<u64> = p.plans[q]
        .homes
        .iter()
        .filter(|(_, _, b)| b == buffer)
        .map(|(rank, _, _)| *rank)
        .collect();
    let [chip] = ranks.iter().copied().collect::<Vec<_>>()[..] else {
        return Err(format!(
            "argument {slot} is a buffer of the ranks {ranks:?}"
        ));
    };
    let mut found = vec![];
    for fact in &plan.entry {
        let AssertWire::Stores { view, target } = fact else {
            continue;
        };
        for cell in view.cells.iter().filter(|c| c.buffer == *buffer) {
            let bytes = cell.offset.linear.constant - offset.linear.constant;
            let first = target.element.linear.constant
                - bytes / i64::try_from(cell.width).expect("a width");
            // A rank's part of a weight is a node of its own: a slice of the weight's leaf.
            let cut = match target.node.sub {
                0 => 0,
                sub => {
                    let op = &d.policy.ops[sub as usize - 1];
                    match (op.id.as_str(), &op.attributes[..]) {
                        ("coral/slice", [1, _, from, _]) => *from as i64,
                        _ => return Err(format!("argument {slot} holds a part by {op:?}")),
                    }
                }
            };
            found.push((chip, target.node.base.0, cut + first));
        }
    }
    found.dedup();
    match found[..] {
        [one] => Ok(one),
        _ => Err(format!(
            "argument {slot}, buffer {}: {} facts: {found:?}",
            buffer.0,
            found.len()
        )),
    }
}

/// The arguments of the encoder's program that each chip has its own array of, in the order of the
/// chips, with what lies under each. An array whose parts are not one from each chip in their order
/// is refused: chip `k` has the whole weight, or of the table of positions the rows from `512 k`
/// on.
fn parts_of_the_encoder(
    p: &Plans,
    (q, u): (usize, usize),
    program: &ProgramWire,
    positions: u64,
) -> Result<String, String> {
    let on = |t: &&ProgramTakesWire| match t.array.place {
        // What the program gives back in its place is the kept picture, no weight.
        ProgramPlaceWire::OnChip(k) if !t.donated => Some((k, t.slot, t.array.shape.clone())),
        _ => None,
    };
    let own: Vec<_> = program.takes.iter().filter_map(|t| on(&t)).collect();
    let (mut whole, mut cut) = (0, 0);
    for eight in own.chunks(8) {
        let mut nodes = BTreeSet::new();
        for (k, (chip, slot, shape)) in eight.iter().enumerate() {
            let (lies, node, first) = part_under(p, q, u, *slot)?;
            nodes.insert(node);
            let due = if node == positions {
                k as i64 * PLACES_A_CHIP * PICTURE_WIDTH
            } else {
                0
            };
            if u64::from(*chip) != k as u64 || lies != k as u64 || first != due {
                return Err(format!(
                    "argument {slot} {shape:?} of chip {chip} lies on chip {lies} and holds weight \
                     {node} from number {first} on, where {due} is due"
                ));
            }
            if node == positions {
                println!(
                    "chip {lies}: the positions from row {} on",
                    first / PICTURE_WIDTH
                );
            }
        }
        match nodes.len() {
            1 if nodes.contains(&positions) => cut += 1,
            1 => whole += 1,
            _ => return Err(format!("eight chips take other weights: {nodes:?}")),
        }
    }
    if (cut, own.len() % 8) != (1, 0) {
        return Err(format!("{cut} tables of positions, {} arrays", own.len()));
    }
    Ok(format!(
        "1 weight cut by its rows, {whole} whole on each chip"
    ))
}

/// **Chip `k` has the rows from `512 k` on of the picture's table of positions**, under the very
/// argument that its program takes. The lengths of the arrays cannot tell: all eight are alike.
/// Planted: the facts of chips 2 and 5 say each other's rows, which this test and the plan verifier
/// both have to refuse.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn each_chip_has_its_own_rows_of_the_positions() {
    let target = tpu_gemma3_pictures();
    let (mut p, model) = built(&target, PICTURE_PAGES, plans_with_pictures);
    let named = |w: &&WeightSourceWire| {
        let names = w.tensors.iter();
        names
            .clone()
            .any(|t| t.name.ends_with("position_embedding.weight"))
    };
    let positions = model.reference.data.weights.iter().filter(named);
    let positions: Vec<u64> = positions.map(|w| w.node.0).collect();
    let [positions] = positions[..] else {
        panic!("tables of positions: {positions:?}");
    };
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Value(_)));
    let q = q.expect("the encoder's plan");
    let program = target.card.chips.expect("the mesh has chips").program;
    let units = p.deployment.plans[q].units.iter().enumerate();
    let of = units.filter_map(|(u, unit)| {
        let c = &p.deployment.contracts[unit.contract.0 as usize];
        let text = <[u8; 32]>::try_from(&c.events[0].launches[0].digest[..]).ok()?;
        let program = program(&text)?;
        let takes = |t: &ProgramTakesWire| t.array.element == ElementWire::U8;
        program.takes.iter().any(takes).then_some((u, program))
    });
    let of: Vec<(usize, ProgramWire)> = of.collect();
    let [(u, program)] = &of[..] else {
        panic!("{} programs take a picture", of.len());
    };
    let at = (q, *u);
    let found = parts_of_the_encoder(&p, at, program, positions);
    println!("PARTS {}", found.unwrap_or_else(|e| panic!("{e}")));

    let mut of_chip: BTreeMap<u64, usize> = BTreeMap::new();
    let plan = &p.deployment.plans[q];
    for (f, fact) in plan.entry.iter().enumerate() {
        if let AssertWire::Stores { view, target } = fact {
            if target.node.base.0 == positions {
                let own = |h: &&(u64, _, BufferIxWire)| h.2 == view.cells[0].buffer;
                let home = p.plans[q].homes.iter().find(own).expect("a home");
                of_chip.insert(home.0, f);
            }
        }
    }
    println!("the facts of the positions, by their chips: {of_chip:?}");
    let (two, five) = (of_chip[&2], of_chip[&5]);
    let entry = &mut p.deployment.plans[q].entry;
    let target = |a: &AssertWire| match a {
        AssertWire::Stores { target, .. } => target.clone(),
        _ => panic!("a fact of a weight"),
    };
    let had = [target(&entry[two]), target(&entry[five])];
    for (f, now) in [(two, &had[1]), (five, &had[0])] {
        if let AssertWire::Stores { target, .. } = &mut entry[f] {
            *target = now.clone();
        }
    }
    let why = parts_of_the_encoder(&p, at, program, positions);
    println!("PLANTED, chips 2 and 5: {}", why.expect_err("other rows"));
    let why = verified(&p, &model).expect_err("the other chip's rows are taken");
    println!("PLANTED, the plan verifier: {why}");
    let due = "the slice's target does not name the source's member and element";
    assert!(why.contains("ReachingDefs") && why.contains(due), "{why}");
}

/// The twins alone, of the plans as they are served. Planted: a pair the wrong way round.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn the_steps_come_in_twins() {
    let target = tpu_gemma3_pictures();
    if !(target.policy)().has_greedy_twins() {
        println!("NOT ASKED: the target's policy names no twins");
        return;
    }
    let (mut p, _) = built(&target, PICTURE_PAGES, plans_with_pictures);
    println!("\nTWINS {}", twins(&p).unwrap_or_else(|e| panic!("{e}")));
    // The plans that read a picture: those that draw, by size, and behind them their twins.
    let all = p.plans.iter().enumerate();
    let with: Vec<usize> = all
        .filter(|(_, o)| matches!(o.role, PlanRole::Using(_)))
        .map(|(q, _)| q)
        .collect();
    p.deployment.plans.swap(with[0], with[with.len() / 2]);
    let why = twins(&p).expect_err("a wrong pair");
    println!("PLANTED: {why}");
    assert!(why.contains("choose by"), "{why}");
}

/// **The plans of steps come in twins**, as the start asks it of a target whose policy says so: two
/// that take the very same batches, with a picture and without. The start cannot tell which of the
/// two is the greedy one and leaves that to a test: here the first of them chooses by the sampler
/// alone and the second by the largest logit alone, by the names of its kernels.
fn twins(p: &Plans) -> Result<String, String> {
    let uses = p.uses()?;
    let mut alike: Vec<((bool, StepLimits), Vec<usize>)> = vec![];
    for (q, u) in uses.plans.iter().enumerate() {
        let of = match u.purpose {
            PlanPurpose::Steps(l) => (false, l),
            PlanPurpose::StepsWithAuxiliaryInput(l) => (true, l),
            _ => continue,
        };
        match alike.iter_mut().find(|(had, _)| *had == of) {
            Some((_, plans)) => plans.push(q),
            None => alike.push((of, vec![q])),
        }
    }
    // The programs of a plan that choose a token, by the names that the kernel library has for the
    // digests of its launches and of the parts of its merged units.
    let name = |l: &LaunchWire| {
        let code = all_codes().find(|c| c.1[..] == l.digest[..])?;
        Some(code.0.to_string())
    };
    let heads = |q: usize| -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for u in &p.deployment.plans[q].units {
            let c = u.contract.0 as usize;
            let own = std::iter::once(&p.deployment.contracts[c]);
            let join = p.origins[c].as_ref().and_then(|o| o.join.as_ref());
            let parts = join
                .iter()
                .flat_map(|j| &j.parts)
                .map(|part| &part.contract);
            let events = own.chain(parts).flat_map(|c| &c.events);
            names.extend(events.flat_map(|e| &e.launches).filter_map(&name));
        }
        names.retain(|n| n.contains("heads_"));
        names
    };
    let chooses = |q: usize| -> (bool, bool) {
        let names = heads(q);
        let has = |word: &str| names.iter().any(|n| n.contains(word));
        (has("sampled") || has("once"), has("greedy"))
    };
    for ((_, l), plans) in &alike {
        let [any, greedy] = plans[..] else {
            return Err(format!(
                "{} plans for steps of {} requests and {} tokens: {plans:?}",
                plans.len(),
                l.requests,
                l.steps
            ));
        };
        let said = (chooses(any), chooses(greedy));
        if said != ((true, false), (false, true)) {
            return Err(format!(
                "plans {any} and {greedy} choose by {said:?}: {:?} and {:?}",
                heads(any),
                heads(greedy)
            ));
        }
    }
    Ok(format!("{} pairs, the greedy one behind", alike.len()))
}

fn asked(planner: PlansOf) {
    let target = tpu_gemma3_pictures();
    let (mut p, model) = built(&target, PICTURE_PAGES, planner);
    let mut to = Said::default();
    to.say("the four facts of a picture's rows", facts_of_plans(&p));
    // What the scheduler is told: one place, and a plan that takes a picture beside every request.
    let uses = p.uses().unwrap_or_else(|e| panic!("no uses: {e}"));
    let values = value_plans(&p.deployment, &uses, PICTURE);
    to.say(
        "the kept pictures",
        values.and_then(|v| match v.units {
            1 => Ok(format!("{v:?}")),
            n => Err(format!("{n} places, where the target says one")),
        }),
    );
    let form = target.pictures.expect("the target takes pictures");
    let forms = p.deployment.policy.decode.iter();
    let form = forms.filter_map(|r| form(&r.attributes)).next();
    to.say(
        "the form of a picture",
        form.map(|f| format!("{} tokens, {:?}", f.tokens_per_picture, f.size))
            .ok_or_else(|| "the decode rule names none".to_string()),
    );

    if (target.policy)().has_greedy_twins() {
        to.say("the greedy twins", twins(&p));
    } else {
        println!("NO TWINS: the target's policy names none");
    }
    // The two take about as long, so they run side by side.
    std::thread::scope(|s| {
        let verifier = s.spawn(|| verified(&p, &model));
        checks(&target, 1, &p, &mut to);
        to.say("the plan verifier", verifier.join().expect("it ended"));
    });
    to.say(
        "PLANTED, a plan without the fourth",
        planted_without_a_fact(&mut p),
    );
    assert!(to.0.is_empty(), "a start refuses: {:#?}", to.0);
}

/// Control: the same steps take the text's plans, whose programs are built and have run. The plan
/// verifier is asked of these plans in `mesh_gemma`, beside a planted text.
#[test]
#[ignore = "minutes of a processor: coral-main-daily runs it"]
fn the_same_steps_take_the_plans_of_the_text() {
    let target = tpu_gemma3();
    let (p, _) = built(&target, PAGES, served_plans);
    let mut to = Said::default();
    checks(&target, 2, &p, &mut to);
    assert!(to.0.is_empty(), "a start refuses: {:#?}", to.0);
}
