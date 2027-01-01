//! **Are V4's eight chips alike?** The emitter writes chip 0's program for all of them, so each
//! chip has to have the same ports, nodes and results, up to its buffers. Here the merged step of
//! V4's plan is walked chip by chip: what is alike, what joins several chips, what one chip has
//! alone and what differs, by the operator's name. One layer of each kind and the head; no program
//! is asked.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use std::collections::{BTreeMap, BTreeSet};

#[allow(dead_code, reason = "this test asks the verifier nothing")]
#[path = "support/v4_eight_plan.rs"]
mod v4_eight_plan;
use v4_eight_plan::{model, placement, plans_of, read, LONG, STEP};
#[path = "support/v4_eight_real.rs"]
mod v4_eight_real;
use v4_eight_real::{with_contracts, PAGES};
#[allow(dead_code, reason = "this test asks the verifier nothing")]
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
use v4_eight_stand_ins::{catalog, whole_steps};

#[path = "support/v4_arrays.rs"]
mod v4_arrays;
use v4_arrays::{arrays, program, slot_of, tables_beside};

const CHIPS: usize = 8;

/// The plan with a unit a contract, and which of its plans serves.
fn plan_at(m: &TokenModel, size: BatchBucketWire) -> (Plans, usize) {
    // A model without an index has no store of its rows, which is the last.
    let stores = m.stores.iter().filter(|s| s.cells.is_none()).count();
    for s in &m.stores {
        println!("WALK   the model has a store {s:?}");
    }
    let at = Placement {
        pages: PAGES[..stores].to_vec(),
        ..placement()
    };
    let entries = with_contracts(catalog(&at, &[size]), &at);
    let one = plans_of(m, &at, &entries);
    let serving = |o: &PlanOut| matches!(o.role, PlanRole::Serving(_));
    let q = one.plans.iter().position(serving).expect("a serving plan");
    (one, q)
}

/// What of the plan every chip reads: the homes of the buffers that a program takes for all chips
/// at once, by a parameter whose name ends in no chip's number.
fn taken_by_all(p: &Plans, q: usize) -> BTreeSet<String> {
    let d = &p.deployment;
    let mut home: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for (_, h, b) in &p.plans[q].homes {
        home.entry(b.0).or_default().push(format!("{h:?}"));
    }
    let mut all = BTreeSet::new();
    for unit in &d.plans[q].units {
        let c = &d.contracts[unit.contract.0 as usize];
        let Some(l) = c.events.iter().flat_map(|e| &e.launches).next() else {
            continue;
        };
        let Some(b) = program(l) else { continue };
        for (a, p) in l.args.iter().zip(b.params) {
            let own = slot_of(p.name).1.is_some();
            if let (ArgWire::Ptr { buffer, .. }, false) = (a, own) {
                all.extend(home.get(&buffer.0).into_iter().flatten().cloned());
            }
        }
    }
    all
}

/// Whose something is: one chip's, or what every chip has.
type On = Option<usize>;

struct Walk<'a> {
    c: &'a ContractWire,
    d: &'a DeploymentWire,
    /// The chip of each buffer that lies on one, and what the plan calls it.
    chip: BTreeMap<u64, usize>,
    home: BTreeMap<u64, String>,
    /// Of each chip the place of each buffer among its arguments.
    place: Vec<BTreeMap<u64, usize>>,
    said: BTreeMap<String, usize>,
}

fn buffers_of(v: &ViewWire) -> (BTreeSet<u64>, BTreeSet<u64>) {
    let cells = v.cells.iter().map(|c| c.buffer.0).collect();
    let offsets = v.cells.iter().map(|c| &c.offset);
    let sums = v.guards.iter().chain(offsets);
    let words = sums.flat_map(|a| &a.words).map(|w| w.1.buffer.0).collect();
    (cells, words)
}

impl<'a> Walk<'a> {
    fn new(
        d: &'a DeploymentWire,
        plan: &PlanOut,
        c: &'a ContractWire,
        shared: &BTreeSet<String>,
    ) -> Self {
        let mut on: BTreeMap<u64, BTreeSet<usize>> = BTreeMap::new();
        let mut home = BTreeMap::new();
        for (rank, h, b) in &plan.homes {
            on.entry(b.0).or_default().insert(*rank as usize);
            home.entry(b.0).or_insert_with(|| format!("{h:?}"));
        }
        let one = |(b, ranks): (&u64, &BTreeSet<usize>)| {
            let mut own = ranks.iter();
            let one = *own.next()?;
            own.next().is_none().then_some((*b, one))
        };
        let mut chip: BTreeMap<u64, usize> = on.iter().filter_map(one).collect();
        chip.retain(|b, _| !home.get(b).is_some_and(|h| shared.contains(h)));
        let mut walk = Walk {
            c,
            d,
            chip,
            home,
            place: vec![BTreeMap::new(); CHIPS],
            said: BTreeMap::new(),
        };
        walk.shared_tables();
        let launches = c.events.iter().flat_map(|e| &e.launches);
        for a in launches.flat_map(|l| &l.args) {
            let ArgWire::Ptr { buffer, .. } = a else {
                continue;
            };
            for k in 0..CHIPS {
                if walk.on(buffer.0).is_none_or(|own| own == k) {
                    let next = walk.place[k].len();
                    walk.place[k].entry(buffer.0).or_insert(next);
                }
            }
        }
        walk
    }

    fn on(&self, b: u64) -> On {
        self.chip.get(&b).copied()
    }

    fn say(&mut self, what: String) {
        *self.said.entry(what).or_default() += 1;
    }

    /// A table that the plan has on one chip and by which another chip's numbers are found is a
    /// table of all chips. Each is said once, by its home.
    fn shared_tables(&mut self) {
        let ports = self.c.inputs.iter().map(|p| &p.view);
        let views: Vec<&ViewWire> = ports
            .chain(self.c.outputs.iter().map(|o| &o.view))
            .collect();
        let mut all = BTreeSet::new();
        for v in views {
            let (cells, words) = buffers_of(v);
            let own: BTreeSet<On> = cells.iter().map(|b| self.on(*b)).collect();
            for w in words {
                if self.on(w).is_some() && own.iter().any(|o| *o != self.on(w)) {
                    all.insert(w);
                }
            }
        }
        for b in all {
            let (chip, home) = (self.chip.remove(&b), self.home.get(&b).cloned());
            let kind = home.unwrap_or_else(|| "no home".into());
            self.say(format!(
                "TABLE of all chips, by the plan on {chip:?}: {kind}"
            ));
        }
    }

    fn named(&self, k: usize, b: &mut BufferIxWire) {
        b.0 = match self.place[k].get(&b.0) {
            Some(at) => *at as u64,
            None => 1_000_000 + b.0,
        };
    }

    fn sum(&self, k: usize, a: &AffineWire) -> AffineWire {
        let mut a = a.clone();
        a.words
            .iter_mut()
            .for_each(|w| self.named(k, &mut w.1.buffer));
        a
    }

    /// The view as chip `k` has it, without the numbers of its buffers.
    fn view(&self, k: usize, v: &ViewWire) -> ViewWire {
        let mut v = v.clone();
        v.guards = v.guards.iter().map(|g| self.sum(k, g)).collect();
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset = self.sum(k, &c.offset);
            self.named(k, &mut c.buffer);
        }
        v
    }

    fn view_on(&self, v: &ViewWire) -> BTreeSet<usize> {
        let (cells, words) = buffers_of(v);
        cells
            .iter()
            .chain(&words)
            .filter_map(|b| self.on(*b))
            .collect()
    }

    fn op(&self, at: usize) -> &RegisteredSpecWire {
        &self.d.policy.ops[self.c.body[at].op as usize]
    }

    fn op_of(&self, n: &BodyNodeWire) -> &RegisteredSpecWire {
        &self.d.policy.ops[n.op as usize]
    }
}

/// One chip's ports, nodes and results.
#[derive(Default)]
struct Own {
    ports: Vec<(usize, String)>,
    nodes: Vec<(usize, String)>,
    results: Vec<(usize, String)>,
}

fn walked(m: &TokenModel, name: &str, size: BatchBucketWire) {
    let (one, q) = plan_at(m, size);
    let shared = taken_by_all(&one, q);
    println!("WALK {name}: taken by all chips: {shared:?}");
    let plans = whole_steps(one).plans;
    let d = &plans.deployment;
    for (number, unit) in d.plans[q].units.iter().enumerate() {
        let c = &d.contracts[unit.contract.0 as usize];
        if c.body.is_empty() {
            continue;
        }
        let mut w = Walk::new(d, &plans.plans[q], c, &shared);
        println!(
            "WALK {name}, unit {number}: {} ports, {} nodes, {} results",
            c.inputs.len(),
            c.body.len(),
            c.outputs.len()
        );
        let mut own: Vec<Own> = (0..CHIPS).map(|_| Own::default()).collect();
        let (mut port_on, mut port_at): (Vec<On>, Vec<usize>) = (vec![], vec![]);
        // The copies of a port and the port are one value, which every chip has.
        let copied: BTreeSet<usize> = c
            .inputs
            .iter()
            .filter_map(|p| p.mirror)
            .map(|m| m as usize)
            .collect();
        let mut alike_ports: BTreeMap<String, usize> = BTreeMap::new();
        let mut alike_nodes: BTreeMap<String, usize> = BTreeMap::new();
        // The last step's picks, which chip 0 has and its text gives to all.
        let is_feed = |n: &&BodyNodeWire| w.op_of(n).id == "coral/feed-word";
        let fed: BTreeSet<usize> = c
            .body
            .iter()
            .filter(is_feed)
            .flat_map(|n| &n.args)
            .filter_map(|o| match o {
                OperandWire::Input(i) => Some(*i as usize),
                _ => None,
            })
            .collect();
        for (i, p) in c.inputs.iter().enumerate() {
            if fed.contains(&i) {
                port_on.push(None);
                port_at.push(i);
                continue;
            }
            let on = w.view_on(&p.view);
            if let Some(of) = p.mirror.or_else(|| copied.contains(&i).then_some(i as u64)) {
                w.say(format!(
                    "COPIES: {} of one value",
                    if p.mirror.is_some() {
                        "another"
                    } else {
                        "the first"
                    }
                ));
                port_on.push(None);
                port_at.push(of as usize);
                continue;
            }
            let mirror = "";
            if on.len() > 1 {
                w.say(format!("PORT of chips {on:?}{mirror}"));
            }
            let chip = (on.len() == 1).then(|| *on.first().expect("one"));
            port_on.push(chip);
            let mut first = || {
                *alike_ports
                    .entry(format!("{:?}{:?}", p.view, p.members))
                    .or_insert(i)
            };
            let at = match chip {
                Some(k) => own[k].ports.len(),
                None => first(),
            };
            port_at.push(at);
            if let Some(k) = chip {
                let members = w.sum(k, &p.members);
                let as_it_is = format!("{:?} {members:?}{mirror}", w.view(k, &p.view));
                own[k].ports.push((i, as_it_is));
            }
        }
        let (mut node_on, mut node_at): (Vec<On>, Vec<usize>) = (vec![], vec![]);
        for (at, n) in c.body.iter().enumerate() {
            let source = |o: &OperandWire| match o {
                OperandWire::Input(i) => (port_on[*i as usize], 'p', port_at[*i as usize]),
                OperandWire::Body(j) => (node_on[*j as usize], 'n', node_at[*j as usize]),
                OperandWire::Carry { init, .. } | OperandWire::Extended { init, .. } => {
                    (port_on[*init as usize], 'x', port_at[*init as usize])
                }
            };
            let args: Vec<_> = n.args.iter().map(source).collect();
            let mut on: BTreeSet<usize> = args.iter().filter_map(|a| a.0).collect();
            let id = w.op(at).id.clone();
            // The fed word and the experts' choice are chip 0's, and the text gives them to all.
            let given = ["coral/feed-word", "coral/routed-choice"].contains(&&id[..]);
            if given && on == BTreeSet::from([0]) {
                w.say(format!("CHIP 0 GIVES ALL: {id}"));
                on.clear();
            }
            let chip = (on.len() == 1).then(|| *on.first().expect("one"));
            if on.len() > 1 {
                let by: Vec<_> = args.iter().map(|a| a.0).collect();
                w.say(format!("JOINS chips: {id} of {by:?}"));
            }
            let of: Vec<_> = args.iter().map(|a| (a.1, a.2)).collect();
            let key = format!("{id} {:?} {of:?} {:?}", w.op(at).attributes, n.len);
            let first = *alike_nodes.entry(key).or_insert(at);
            if chip.is_none() && on.is_empty() {
                w.say(format!(
                    "EVERY chip has: {id}{}",
                    if first == at { "" } else { ", the same again" }
                ));
            }
            node_on.push(chip);
            node_at.push(chip.map_or(if on.is_empty() { first } else { at }, |k| {
                own[k].nodes.len()
            }));
            if let Some(k) = chip {
                let args: Vec<_> = args.iter().map(|a| (a.0.is_some(), a.1, a.2)).collect();
                let words = &w.op(at).attributes;
                own[k]
                    .nodes
                    .push((at, format!("{words:?} | {args:?} | {:?}", n.len)));
            }
        }
        for (i, o) in c.outputs.iter().enumerate() {
            let on = w.view_on(&o.view);
            let from = match &o.source {
                OperandWire::Input(p) => (port_on[*p as usize], 'p', port_at[*p as usize]),
                OperandWire::Body(j) => (node_on[*j as usize], 'n', node_at[*j as usize]),
                other => panic!("a result of {other:?}"),
            };
            let id = match &o.source {
                OperandWire::Body(j) => w.op(*j as usize).id.clone(),
                _ => "a port".into(),
            };
            let kept = if o.live.is_empty() { "" } else { ", by slots" };
            match on.iter().collect::<Vec<_>>()[..] {
                [k] => {
                    if from.0.is_some_and(|f| f != *k) {
                        w.say(format!(
                            "RESULT on chip {k} of chip {:?}'s {id}{kept}",
                            from.0
                        ));
                    } else if from.0.is_none() {
                        w.say(format!(
                            "RESULT on a chip of what every chip has: {id}{kept}"
                        ));
                    }
                    let as_it_is = format!(
                        "{id}{kept} {:?} {:?}",
                        (from.0.is_some(), from.1, from.2),
                        w.view(*k, &o.view)
                    );
                    own[*k].results.push((i, as_it_is));
                }
                _ => w.say(format!("RESULT on chips {on:?} of {id}{kept}")),
            }
        }
        for (what, many) in std::mem::take(&mut w.said) {
            println!("WALK   {many} x {what}");
        }
        alike(&mut w, &own);
        for (what, many) in w.said.iter().take(40) {
            println!("WALK   {many} x {what}");
        }
    }
}

/// Each chip's lists against chip 0's.
fn alike(w: &mut Walk<'_>, own: &[Own]) {
    let count = |f: &dyn Fn(&Own) -> usize| own.iter().map(f).collect::<Vec<_>>();
    println!("WALK   ports a chip {:?}", count(&|o| o.ports.len()));
    println!("WALK   nodes a chip {:?}", count(&|o| o.nodes.len()));
    println!("WALK   results a chip {:?}", count(&|o| o.results.len()));
    let mut same: BTreeMap<String, usize> = BTreeMap::new();
    for k in 1..CHIPS {
        for (one, other) in own[0].ports.iter().zip(&own[k].ports) {
            if one.1 != other.1 {
                let at = one
                    .1
                    .bytes()
                    .zip(other.1.bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                let cut = |s: &str| {
                    s.chars()
                        .skip(at.saturating_sub(60))
                        .take(110)
                        .collect::<String>()
                };
                w.say(format!("DIFFERS: a port of chip {k}"));
                if k == 1 && w.said.values().sum::<usize>() < 8 {
                    println!(
                        "WALK   port {} and {}: ..{} || ..{}",
                        one.0,
                        other.0,
                        cut(&one.1),
                        cut(&other.1)
                    );
                }
            }
        }
        for (one, other) in own[0].nodes.iter().zip(&own[k].nodes) {
            let (a, b) = (w.op(one.0).id.clone(), w.op(other.0).id.clone());
            if a != b {
                w.say(format!("DIFFERS: chip {k} has {b} where chip 0 has {a}"));
            } else if one.1 != other.1 {
                let parts = |s: &str| s.split(" | ").map(String::from).collect::<Vec<_>>();
                let (p, r) = (parts(&one.1), parts(&other.1));
                let what = ["words", "operands", "length"];
                let by: Vec<_> = (0..3).filter(|i| p[*i] != r[*i]).map(|i| what[i]).collect();
                w.say(format!("DIFFERS in {by:?}: {a}"));
                if k == 1 && w.said.len() < 12 {
                    println!("WALK   {a}: chip 0 {} || chip 1 {}", one.1, other.1);
                }
            } else {
                *same.entry(a).or_default() += 1;
            }
        }
        for (one, other) in own[0].results.iter().zip(&own[k].results) {
            if one.1 != other.1 {
                w.say(format!("DIFFERS: a result of chip {k}"));
            }
        }
    }
    let all = CHIPS - 1;
    for (id, many) in same {
        println!(
            "WALK   ALIKE {id}: {} of a chip's, {} left over",
            many / all,
            many % all
        );
    }
}

#[test]
fn a_step_of_a_row_a_request() {
    walked(&model(), "32 rows", STEP);
}

#[test]
fn a_step_with_prompts() {
    walked(&model(), "1,024 rows", LONG);
}

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

#[test]
fn a_step_of_all_layers() {
    walked(&read(FLASH), "43 layers, 32 rows", STEP);
}

/// **Each unit of the plan before it is merged, by the emitter**: what a program gets a text and
/// what is refused, in the emitter's words, by the program's name.
fn emitted(m: &TokenModel, name: &str, size: BatchBucketWire) {
    use coral_lowering_stablehlo::calls::{pinned, Generation};
    let (p, q) = plan_at(m, size);
    let d = &p.deployment;
    let calls = pinned(Generation::V6e);
    let mesh = coral_lowering_stablehlo::layout::MeshShape { chips: 8 };
    let mut said: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (n, unit) in d.plans[q].units.iter().enumerate() {
        let c = &d.contracts[unit.contract.0 as usize];
        let launch = c.events.iter().flat_map(|e| &e.launches).next();
        let Some(b) = launch.and_then(program) else {
            let bare = if c.body.is_empty() {
                "a copy or the host's"
            } else {
                "NO PROGRAM"
            };
            *said.entry((bare.into(), String::new())).or_default() += 1;
            continue;
        };
        let what = match arrays(d, q, n) {
            Err(e) => format!("no arrays: {e}"),
            Ok(given) => {
                match coral_lowering_stablehlo::emit(d, q as u64, n as u64, &given, mesh, &calls) {
                    Ok(m) => format!("a text of {} steps", m.steps.len()),
                    Err(e) => {
                        let e = format!("{e:?}");
                        let why = e.split_once("why: ").map_or(e.as_str(), |w| w.1);
                        let of = e
                            .split_once("buffer: ")
                            .and_then(|b| b.1.split([',', ' ']).next());
                        let of = of.and_then(|b| {
                            b.trim_end_matches(')')
                                .trim_start_matches("BufferIxWire(")
                                .parse::<u64>()
                                .ok()
                        });
                        let slot = launch.and_then(|l| {
                            let named = l.args.iter().zip(b.params);
                            named
                                .filter_map(|(a, p)| match a {
                                    ArgWire::Ptr { buffer, .. } if Some(buffer.0) == of => {
                                        Some(p.name)
                                    }
                                    _ => None,
                                })
                                .next()
                        });
                        format!(
                            "REFUSED {why} {}",
                            slot.map_or(String::new(), |s| format!("[{s}]"))
                        )
                    }
                }
            }
        };
        *said.entry((b.entry.into(), what)).or_default() += 1;
    }
    for ((program, what), many) in said {
        println!("WALK {name}: {many} x {program}: {what}");
    }
}

#[test]
fn the_emitter_on_each_unit_of_a_step_of_a_row_a_request() {
    emitted(&model(), "32 rows", STEP);
}

#[test]
fn the_emitter_on_each_unit_of_a_step_with_prompts() {
    emitted(&model(), "1,024 rows", LONG);
}

/// Writes a text where `CORAL_V4_TEXTS` says, with a line for each array that it takes and gives:
/// the slot as `called` has it, the chip, the element and the shape.
fn keep(name: &str, m: &coral_lowering_stablehlo::ir::Module, called: impl Fn(u32) -> String) {
    use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};
    let Some(all) = std::env::var_os("CORAL_V4_TEXTS") else {
        return;
    };
    let line = |kind: &str, slot: u32, a: &ProgramArrayWire| {
        let on = match a.place {
            ProgramPlaceWire::OnChip(k) => k.to_string(),
            _ => "every".into(),
        };
        let of = called(slot);
        format!("{kind} {on} {:?} {:?} {of}\n", a.element, a.shape)
    };
    let takes = m.takes.iter().map(|t| line("takes", t.slot, &t.array));
    let gives = m.gives.iter().map(|g| {
        // A result in the place of an argument names that one by its number among the arguments.
        let slot = match g.into {
            ProgramResultWire::InPlace(a) => m.takes[a as usize].slot,
            ProgramResultWire::Fresh(slot) => slot,
        };
        line("gives", slot, &g.array)
    });
    let at = std::path::Path::new(&all).join(name);
    std::fs::create_dir_all(&at).expect("a folder");
    let names: String = takes.chain(gives).collect();
    std::fs::write(at.join("names"), names).expect("the names");
    std::fs::write(at.join("module.mlir"), m.text()).expect("the text");
}

/// The arrays that a text of V4 is given and leaves alone, each with the reason. Any other is a
/// table whose meaning the text did not see.
const WHY_UNREAD: [(&str, &str); 1] = [("last0", "the new picks replace the whole array")];

/// The exchanges over the chips in the text, of those whose value anything reads: how many of each
/// shape, and how many bytes each chip has of them afterwards. A gather that nobody reads is taken
/// out by the compiler.
fn exchanges(
    name: &str,
    unit: usize,
    m: &coral_lowering_stablehlo::ir::Module,
    called: impl Fn(u32) -> String,
) {
    use coral_lowering_stablehlo::ir::Operation;
    let mut read: BTreeSet<u32> = m.outputs.iter().map(|v| v.0).collect();
    let mut next: u32 = m.inputs.len() as u32;
    let mut first = vec![];
    for s in &m.steps {
        first.push(next);
        next += s.results.len() as u32;
    }
    let mut all: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let (mut unread, mut moved) = (0, 0);
    for (s, first) in m.steps.iter().zip(first).rev() {
        let kind = match &s.op {
            Operation::AllGather(_) => "gather",
            Operation::AllReduce { .. } => "sum",
            Operation::AllToAll { .. } => "exchange",
            _ => "",
        };
        if !(first..first + s.results.len() as u32).any(|v| read.contains(&v)) {
            unread += usize::from(!kind.is_empty());
            continue;
        }
        read.extend(s.operands.iter().map(|v| v.0));
        if !kind.is_empty() {
            let t = &s.results[0];
            let bytes = t.element.bytes() * t.shape.iter().product::<u64>();
            let of = all
                .entry(format!("{kind} {:?} {:?}", t.element, t.shape))
                .or_default();
            *of = (of.0 + 1, of.1 + bytes);
            // A whole sum sends its rows out in parts and then the sums of them back.
            moved += if kind == "sum" { 2 * bytes } else { bytes };
        }
    }
    // A table that the text is given and leaves alone: it did not see what the table is for.
    let chip_0 = m.takes.iter().filter(|t| {
        use coral_plan_schema::program::ProgramPlaceWire;
        matches!(
            t.array.place,
            ProgramPlaceWire::Whole | ProgramPlaceWire::OnChip(0)
        )
    });
    for (v, t) in chip_0.enumerate() {
        if !read.contains(&(v as u32)) {
            let of = called(t.slot);
            let own = of.split(' ').next().unwrap_or_default();
            let why = WHY_UNREAD.iter().find(|w| w.0 == own);
            let (_, why) = why.unwrap_or_else(|| {
                panic!("{name}, unit {unit}: the text leaves {of} unread, and nobody says why")
            });
            println!("WALK   UNREAD: {of}, {:?}: {why}", t.array.shape);
        }
    }
    let (many, bytes) = all
        .values()
        .fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
    println!("WALK {name}, unit {unit}: EXCHANGES {many}, {bytes} bytes a chip, MOVED {moved}, {unread} unread");
    for (what, (many, bytes)) in all {
        println!("WALK   {many} x {what}: {bytes} bytes");
    }
}

/// The arrays that reach over the end of their buffer in the plan: a start refuses them
/// (`ProgramMisfit::NoPlace`), and the emitter, which has the list alone, does not see it.
fn too_long(
    f: &FrameWire,
    given: &[coral_lowering_stablehlo::layout::ArrayAt],
) -> Vec<(u64, u64, u64)> {
    use coral_plan_schema::program::ElementWire;
    let size = |b: BufferIxWire| {
        let b = &f.buffers[b.0 as usize];
        let tiles = &f.allocs[b.alloc as usize].tiles;
        let own = tiles.iter().skip(b.first as usize).take(b.count as usize);
        let most = own.map(|t| {
            let term = |(n, v): &(i64, VarWire)| match v {
                VarWire::Param(p) => n * f.params[p.0 as usize].1,
                other => panic!("a size by {other:?}"),
            };
            t.constant + t.terms.iter().map(term).sum::<i64>()
        });
        most.sum::<i64>() as u64
    };
    let ends = |a: &coral_lowering_stablehlo::layout::ArrayAt| {
        let width = match a.array.element {
            ElementWire::I64 => 8,
            ElementWire::I32 | ElementWire::U32 | ElementWire::F32 => 4,
            ElementWire::Bf16 | ElementWire::U16 => 2,
            _ => 1,
        };
        a.offset + a.array.shape.iter().product::<u64>() * width
    };
    let over = |a| Some((a, ends(a), size(a.buffer))).filter(|(_, end, size)| end > size);
    let over = given.iter().filter_map(over);
    over.map(|(a, end, size)| (a.buffer.0, end, size)).collect()
}

/// Every port of unit `n` that the emitter refuses when it stands alone in the contract, without a
/// body: how many by each reason and slot, and the first of each whole.
fn each_port(
    d: &DeploymentWire,
    q: usize,
    n: usize,
    given: &coral_lowering_stablehlo::layout::BufferArrays,
    called: impl Fn(u64) -> (String, String),
) {
    use coral_lowering_stablehlo::calls::{pinned, Generation};
    use coral_lowering_stablehlo::layout::MeshShape;
    let mut alone = d.clone();
    let at = d.plans[q].units[n].contract.0 as usize;
    alone.contracts[at].body.clear();
    alone.contracts[at].outputs.clear();
    let (mesh, calls) = (MeshShape { chips: 8 }, pinned(Generation::V6e));
    let mut said: BTreeMap<(String, String), (usize, &PortWire)> = BTreeMap::new();
    for p in &d.contracts[at].inputs {
        alone.contracts[at].inputs = vec![PortWire {
            mirror: None,
            ..p.clone()
        }];
        let made = coral_lowering_stablehlo::emit(&alone, q as u64, n as u64, given, mesh, &calls);
        let Err(e) = made else { continue };
        // What a contract without results is refused for is none of the port's.
        let e = format!("{e:?}");
        let no_output = "a table that the launch makes and no output says";
        let of_it = |e: &str| e.starts_with("View") && !e.contains(no_output);
        let Some((_, why)) = e.split_once("why: ").filter(|_| of_it(&e)) else {
            continue;
        };
        let of = p.view.cells.first();
        let of = of.map_or_else(String::new, |c| slot_of(&called(c.buffer.0).0).0.into());
        said.entry((why.into(), of)).or_insert((0, p)).0 += 1;
    }
    println!(
        "WALK   {} kinds of refused ports of {}",
        said.len(),
        d.contracts[at].inputs.len()
    );
    for ((why, of), (many, p)) in said {
        let home = p.view.cells.first().map(|c| called(c.buffer.0).1);
        println!("WALK   {many} x {of}: {why}\nWALK     {home:?} {p:?}");
    }
}

/// **The merged step by the emitter**, over the arrays of the units that it was made of: a text, or
/// the first words that refuse it.
fn whole_by_the_emitter(m: &TokenModel, name: &str, size: BatchBucketWire) {
    use coral_lowering_stablehlo::calls::{pinned, Generation};
    use coral_lowering_stablehlo::layout::{ArrayAt, BufferArrays, MeshShape};
    let calls = &pinned(Generation::V6e);
    let (one, q) = plan_at(m, size);
    let mut all: BTreeMap<(u64, u64), ArrayAt> = BTreeMap::new();
    let units = &one.deployment.plans[q].units;
    // Arrays that two units have in two shapes: no matter where the merged unit has none of them.
    let mut twice: BTreeMap<(u64, u64), String> = BTreeMap::new();
    // What the units' programs call each array.
    let mut names: BTreeMap<(u64, u64), &str> = BTreeMap::new();
    for (n, unit) in units.iter().enumerate() {
        let c = &one.deployment.contracts[unit.contract.0 as usize];
        for l in c.events.iter().flat_map(|e| &e.launches) {
            for (a, p) in l.args.iter().zip(program(l).map_or(&[][..], |b| b.params)) {
                if let ArgWire::Ptr { buffer, offset } = a {
                    let at = (buffer.0, offset.linear.constant as u64);
                    names.entry(at).or_insert(p.name);
                }
            }
        }
        let mut launches = c.events.iter().flat_map(|e| &e.launches);
        if !launches.any(|l| program(l).is_some()) {
            continue;
        }
        let given = arrays(&one.deployment, q, n).unwrap_or_else(|e| panic!("{e}"));
        for a in given.arrays {
            let at = (a.buffer.0, a.offset);
            if let Some(had) = all.get(&at).filter(|had| had.array != a.array) {
                twice.insert(at, format!("{:?} and {:?}", had.array, a.array));
                continue;
            }
            all.insert(at, a);
        }
    }
    // A value that stays inside the merged unit has no buffer, and those that stay have new
    // numbers.
    let made = whole_steps(one);
    let now = &made.how[q].buffers;
    let moved = |(b, at): (u64, u64)| now[b as usize].map(|b| (b.0, at));
    let names: BTreeMap<(u64, u64), &str> = (names.into_iter())
        .filter_map(|(at, name)| Some((moved(at)?, name)))
        .collect();
    let twice: BTreeMap<(u64, u64), String> = (twice.into_iter())
        .filter_map(|(at, two)| Some((moved(at)?, two)))
        .collect();
    let all: BTreeMap<(u64, u64), ArrayAt> = all
        .into_iter()
        .filter_map(|(at, mut a)| {
            let at = moved(at)?;
            a.buffer = BufferIxWire(at.0);
            Some((at, a))
        })
        .collect();
    let plans = made.plans;
    let d = &plans.deployment;
    for (n, unit) in d.plans[q].units.iter().enumerate() {
        let c = &d.contracts[unit.contract.0 as usize];
        if c.body.is_empty() {
            continue;
        }
        let mut given = vec![];
        for a in c
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .flat_map(|l| &l.args)
        {
            if let ArgWire::Ptr { buffer, offset } = a {
                let at = (buffer.0, offset.linear.constant as u64);
                if let Some(two) = twice.get(&at) {
                    println!("WALK {name}, unit {n}: two arrays at {at:?}: {two}");
                }
                match all.get(&at) {
                    Some(a) => given.push(a.clone()),
                    None => println!("WALK {name}, unit {n}: no array at {at:?}"),
                }
            }
        }
        let beside = tables_beside(c, &given, size);
        println!(
            "WALK {name}, unit {n}: {} tables that no program is given",
            beside.len()
        );
        given.extend(beside);
        for (b, end, size) in too_long(&d.plans[q].frame, &given) {
            let called = names.iter().find(|(at, _)| at.0 == b).map(|c| c.1);
            println!(
                "WALK {name}, unit {n}: TOO LONG {called:?}, {end} bytes in a buffer of {size}"
            );
        }
        let given = BufferArrays { arrays: given };
        let mesh = MeshShape { chips: 8 };
        let made =
            coral_lowering_stablehlo::emit_with_notes(d, q as u64, n as u64, &given, mesh, calls);
        match made.map(|(m, who)| (m.into_module(), who)) {
            Ok((m, who)) => {
                // What each node of the body is in the text: chip 0's, or every chip's.
                let called = m.names_in_text();
                let of = |(node, seen): (
                    &BodyNodeWire,
                    &coral_lowering_stablehlo::checked::unit::NodeSeen,
                )| {
                    let op = &d.policy.ops[node.op as usize];
                    let value = &called[seen.at.value.0 as usize];
                    let chip = seen.chip;
                    format!(
                        "{value} chip {chip} {} {:?} {:?}\n",
                        op.id, op.attributes, seen.at.of
                    )
                };
                let nodes: String = c.body.iter().zip(&who.nodes).map(of).collect();
                if let Some(all) = std::env::var_os("CORAL_V4_TEXTS") {
                    let to = format!("{}-{n}", name.replace([',', ' '], ""));
                    let to = std::path::Path::new(&all).join(to);
                    std::fs::create_dir_all(&to).expect("a folder");
                    std::fs::write(to.join("nodes"), nodes).expect("the nodes");
                }
                println!(
                    "WALK {name}, unit {n} of {} nodes: A TEXT of {} steps",
                    c.body.len(),
                    m.steps.len()
                );
                // A node's value stands behind the steps that made it: what each operator took.
                let mut took: BTreeMap<&str, (usize, u32)> = BTreeMap::new();
                let mut before = m.inputs.len() as u32;
                for (node, seen) in c.body.iter().zip(&who.nodes) {
                    let value = seen.at.value.0;
                    if value == u32::MAX || value < before {
                        continue;
                    }
                    let id = &d.policy.ops[node.op as usize].id[..];
                    let of = took.entry(id).or_default();
                    *of = (of.0 + 1, of.1 + value - before);
                    before = value;
                }
                let mut took: Vec<_> = took.into_iter().collect();
                took.sort_by_key(|t| std::cmp::Reverse(t.1 .1));
                for (id, (many, steps)) in took.into_iter().take(8) {
                    println!("WALK   {steps} steps up to {many} x {id}");
                }
                let of_slot = |slot| {
                    let args = c.events.iter().flat_map(|e| &e.launches);
                    match args.flat_map(|l| &l.args).nth(slot as usize) {
                        Some(ArgWire::Ptr { buffer, offset }) => {
                            let at = (buffer.0, offset.linear.constant as u64);
                            let called = names.get(&at).copied().unwrap_or("?");
                            let home = plans.plans[q].homes.iter().find(|h| h.2 == *buffer);
                            format!("{called} {:?}", home.map(|h| &h.1))
                        }
                        _ => "no pointer".into(),
                    }
                };
                exchanges(name, n, &m, of_slot);
                keep(
                    &format!("{}-{n}", name.replace([',', ' '], "")),
                    &m,
                    of_slot,
                );
            }
            Err(e) => {
                let e = format!("{e:?}");
                println!(
                    "WALK {name}, unit {n} of {} nodes: REFUSED {e}",
                    c.body.len()
                );
                let of = e.split_once("buffer: ").map_or("", |b| b.1);
                let of = of.split(|c: char| !c.is_ascii_digit()).next();
                let of = of.and_then(|b| b.parse::<u64>().ok());
                let stored = |o: &&OutputWire| {
                    let cells = o.view.cells.iter().map(|c| c.buffer.0);
                    cells.map(Some).any(|b| b == of)
                };
                for o in c.outputs.iter().filter(stored).take(4) {
                    let at = o.view.cells[0].buffer.0;
                    let slots = names.iter().filter(|(k, _)| k.0 == at);
                    let array = all.iter().filter(|(k, _)| k.0 == at);
                    println!(
                        "WALK   stored there, {:?} {:?}: {o:?}",
                        slots.map(|s| s.1).collect::<Vec<_>>(),
                        array
                            .map(|a| (&a.1.array.element, &a.1.array.shape))
                            .collect::<Vec<_>>()
                    );
                }
                // Of all 43 layers that would be 16,000 walks; three layers have every kind.
                if c.inputs.len() < 3_000 {
                    each_port(d, q, n, &given, |b| {
                        let called = names.iter().find(|(at, _)| at.0 == b);
                        let home = plans.plans[q].homes.iter().find(|h| h.2 .0 == b);
                        let called = called.map_or("?", |c| c.1);
                        (called.to_string(), format!("{:?}", home.map(|h| &h.1)))
                    });
                }
            }
        }
    }
}

#[test]
fn the_emitter_on_the_merged_step() {
    whole_by_the_emitter(&model(), "32 rows, merged", STEP);
}

#[test]
fn the_emitter_on_the_merged_step_with_prompts() {
    whole_by_the_emitter(&model(), "1,024 rows, merged", LONG);
}

/// All 43 layers as one unit.
#[test]
fn the_emitter_on_all_layers() {
    whole_by_the_emitter(&read(FLASH), "43 layers, 32 rows, merged", STEP);
}

#[test]
fn the_emitter_on_all_layers_with_prompts() {
    whole_by_the_emitter(&read(FLASH), "43 layers, 1,024 rows, merged", LONG);
}

/// The published configuration with so many layers of these kinds, a table naming the experts of
/// the first `by_table`.
fn of_kinds(ratios: &[u64], by_table: usize) -> TokenModel {
    let (_, all) = FLASH.split_once("\"compress_ratios\": [").expect("ratios");
    let (all, _) = all.split_once(']').expect("their end");
    let own: Vec<String> = ratios.iter().map(u64::to_string).collect();
    let mut text = FLASH.to_string();
    for (old, new) in [
        (all.to_string(), own.join(", ")),
        (
            "\"num_hidden_layers\": 43".into(),
            format!("\"num_hidden_layers\": {}", ratios.len()),
        ),
        (
            "\"num_hash_layers\": 3".into(),
            format!("\"num_hash_layers\": {by_table}"),
        ),
    ] {
        assert_eq!(text.matches(&old).count(), 1, "{old}");
        text = text.replace(&old, &new);
    }
    read(&text)
}

/// The model's first layer with its feed and its head: the window alone, experts by the table.
#[test]
fn the_emitter_on_the_first_layer() {
    whole_by_the_emitter(&of_kinds(&[0], 1), "first layer, 32", STEP);
}

/// The same with a layer behind it whose entries are all read.
#[test]
fn the_emitter_on_a_layer_with_all_entries() {
    whole_by_the_emitter(&of_kinds(&[0, 128], 1), "window and 128, 32", STEP);
}

/// The same with a layer behind it whose entries an index chooses.
#[test]
fn the_emitter_on_a_layer_with_an_index() {
    whole_by_the_emitter(&of_kinds(&[0, 4], 1), "window and 4, 32", STEP);
}

/// The layers that `CORAL_V4_KINDS` asks, as `0 128 128,0 4 4`: units of these kinds in this
/// order. For what one layer more of a kind costs.
fn asked_layers(name: &str, size: BatchBucketWire) {
    let asked = std::env::var("CORAL_V4_KINDS").unwrap_or_default();
    for kinds in asked.split(',').filter(|k| !k.is_empty()) {
        let ratios: Vec<u64> = (kinds.split(' '))
            .map(|k| k.parse().expect("a kind of layer"))
            .collect();
        // As published, a table names the experts of the first three.
        let m = of_kinds(&ratios, ratios.len().min(3));
        whole_by_the_emitter(&m, &format!("layers {kinds}, {name}"), size);
    }
}

#[test]
fn the_emitter_on_asked_layers() {
    asked_layers("32", STEP);
}

#[test]
fn prompts_on_asked_layers() {
    asked_layers("1024", LONG);
}
