//! **What each argument slot of a shared program is, in every launch of it**: Gemma 3 27B
//! with pictures over eight ranks, all its merged plans. Launches that ask the mesh's table the
//! same question run one text, and a text knows its arguments by their slots alone. So of all
//! launches of one question each slot has to hold the same thing: the same weight of the unit's
//! first layer or of its second one, the pages of that layer, the table of that layer's store. Two
//! weights of one shape in each other's slots pass a start's check of bytes and shapes.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_gemma3_tpu::pictures::{
    kernels_without_picture, picture_merging, picture_plans, PICTURE_PAGES,
};
use coral_gemma3_tpu::{KIND, PAGE_ROWS, PARTS, REQUESTS};
use coral_kernel_tpu::catalog::TARGET_V6E;
use coral_kernel_tpu::programs::question_of;
use coral_model_gemma3::pictures::Gemma3Pictures;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{ArgWire, LaunchWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::merge::merge;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::picture_plan::with_layers;
use std::collections::{BTreeMap, BTreeSet};

/// The model's configuration, with as many layers as the environment asks for.
fn source() -> ConfigReader {
    let text = std::env::var("CORAL_GEMMA_LAYERS").map_or(TWENTY_SEVEN_B.to_string(), |n| {
        let (text, encoder) = n.split_once(',').expect("two numbers");
        let of = |s: &str| s.parse().expect("a number");
        with_layers(of(text), of(encoder)).expect("a config")
    });
    config(&text).expect("a config")
}

fn model() -> TokenModel {
    Gemma3Pictures
        .read(source())
        .unwrap_or_else(|e| panic!("{e:?}"))
}

fn plans(m: &TokenModel) -> Plans {
    let at = Placement {
        device_kind: TARGET_V6E.into(),
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PICTURE_PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).expect("a unit has a launch")
    };
    let made = picture_plans(source(), m, &kernels_without_picture(), &at)
        .unwrap_or_else(|e| panic!("{e}"));
    let made = merge(made, &picture_merging, &one);
    made.unwrap_or_else(|e| panic!("{e:?}")).plans
}

/// The table that says which row of the kept picture a row of the step takes.
const PLACE: &str = "table at at ";

/// What a buffer has, before the unit's first layer is taken off.
#[derive(Clone, Debug)]
enum Thing {
    /// The weight of a text layer: the layer and the rest of its name.
    WeightOf(u64, String),
    /// The pages of a text layer, and its store.
    Pages(u64, u64),
    /// A value of a text layer: the layer, and what it is there.
    Of(u64, String),
    /// All else, by its name.
    Named(String),
}

/// The names of what the buffers of one model's plans have.
struct Things<'a> {
    model: &'a TokenModel,
    weights: BTreeMap<u64, String>,
}

impl<'a> Things<'a> {
    fn of(model: &'a TokenModel) -> Self {
        let all = model.reference.data.weights.iter();
        let weights = all.map(|w| {
            let names: Vec<&str> = w.tensors.iter().map(|t| t.name.as_str()).collect();
            (w.node.0, names.join("+"))
        });
        Things {
            model,
            weights: weights.collect(),
        }
    }

    fn thing(&self, home: &Home) -> Thing {
        match home {
            Home::Pool(r) => match self.model.regions.get(*r as usize) {
                Some(of) => Thing::Pages(*r, of.store),
                None => Thing::Named(format!("pool {r}")),
            },
            Home::Value(n, sub) => match self.weights.get(n) {
                Some(name) => text_layer(name).map_or_else(
                    || Thing::Named(format!("weight {name} {sub}")),
                    |(l, rest)| Thing::WeightOf(l, format!("{rest} {sub}")),
                ),
                None => self.value(*n, *sub),
            },
            Home::Shared(name) => Thing::Named(format!("table {name}")),
            other => Thing::Named(format!("{other:?}")),
        }
    }

    fn operator(&self, node: u64) -> &str {
        let data = &self.model.reference.data;
        let of = data.graph.nodes.get(node as usize);
        let id = of.and_then(|n| data.ops.get(n.op as usize));
        id.map_or("no operator", |o| o.id.as_str())
    }

    /// A value by its layer: the rows that go into a layer, made by the look-up or by the layer
    /// before, or what an operator inside the layer makes, by how far it is behind the first one.
    fn value(&self, node: u64, sub: u64) -> Thing {
        let of = |n: u64| self.model.region_of.get(n as usize).copied().flatten();
        let own = |l: u64| {
            let all = 0..self.model.region_of.len() as u64;
            all.filter(move |n| of(*n) == Some(l))
        };
        let id = self.operator(node);
        match of(node) {
            Some(l) => {
                let sums = own(l).filter(|n| self.operator(*n) == "coral/add");
                if sums.max() == Some(node) {
                    return Thing::Of(l + 1, format!("the rows before it {sub}"));
                }
                let first = own(l).next().expect("its own node");
                Thing::Of(l, format!("value {id} {} {sub}", node - first))
            }
            None if id == "coral/lookup-or-auxiliary" => {
                Thing::Of(0, format!("the rows before it {sub}"))
            }
            None => Thing::Named(format!("value {id} {node} {sub}")),
        }
    }
}

/// `language_model.model.layers.7.mlp.x` as layer 7 and the name without it.
fn text_layer(name: &str) -> Option<(u64, String)> {
    if name.contains("vision") {
        return None;
    }
    let (before, rest) = name.split_once("layers.")?;
    let (layer, rest) = rest.split_once('.')?;
    Some((layer.parse().ok()?, format!("{before}*.{rest}")))
}

/// One merged unit: its plan's role, its text layers, the question that it asks the table, and what
/// each argument slot is: the rank and the thing, by how far its layer is behind the unit's first.
#[derive(Clone, Debug)]
struct Launched {
    at: String,
    layers: Vec<(u64, u64)>,
    question: String,
    slots: Vec<String>,
}

fn launched(m: &TokenModel, p: &Plans) -> Vec<Launched> {
    let things = Things::of(m);
    let mut all = vec![];
    for (q, plan) in p.plans.iter().enumerate() {
        let (d, wire) = (&p.deployment, &p.deployment.plans[q]);
        let mut of: BTreeMap<BufferIxWire, Vec<(u64, &Home)>> = BTreeMap::new();
        for (rank, home, b) in &plan.homes {
            of.entry(*b).or_default().push((*rank, home));
        }
        // Where the members of a block lie in it: the host writes them at the same bytes.
        let mut within: BTreeMap<(u64, &Home), u64> = BTreeMap::new();
        for (rank, home, _, first) in &plan.staged {
            within.insert((*rank, home), *first);
        }
        for (u, unit) in wire.units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            let Some(join) = p.origins[c].as_ref().and_then(|o| o.join.as_ref()) else {
                continue;
            };
            let launches = d.contracts[c].events.iter().flat_map(|e| &e.launches);
            let mut given = vec![];
            for a in launches.flat_map(|l| &l.args) {
                let ArgWire::Ptr { buffer, offset } = a else {
                    panic!("plan {q} unit {u}: no pointer: {a:?}")
                };
                let byte = offset.linear.constant as u64;
                let here = of.get(buffer).map_or(&[][..], Vec::as_slice);
                let mut own: Vec<_> = here
                    .iter()
                    .filter(|h| here.len() == 1 || within.get(&(h.0, h.1)) == Some(&byte))
                    .collect();
                // A buffer of several homes that is no block has the same bytes for all of them.
                if own.is_empty() {
                    own = here.iter().collect();
                }
                let mut said: Vec<(u64, Thing)> =
                    own.iter().map(|(r, h)| (*r, things.thing(h))).collect();
                if said.is_empty() {
                    let on =
                        &wire.frame.allocs[wire.frame.buffers[buffer.0 as usize].alloc as usize];
                    said.push((99, Thing::Named(format!("no home, device {}", on.device))));
                }
                given.push((byte, here.len() > 1, said));
            }
            let layers: BTreeSet<u64> = given
                .iter()
                .flat_map(|(_, _, s)| s)
                .filter_map(|(_, t)| match t {
                    Thing::WeightOf(l, _) | Thing::Pages(l, _) => Some(*l),
                    Thing::Of(..) | Thing::Named(_) => None,
                })
                .collect();
            let first = layers.first().copied().unwrap_or(0);
            let said = |t: &Thing| match t {
                Thing::WeightOf(l, name) | Thing::Of(l, name) => {
                    format!("{:+} {name}", *l as i64 - first as i64)
                }
                Thing::Pages(l, store) => format!("+{} pages of store {store}", l - first),
                Thing::Named(name) => name.clone(),
            };
            let slots = given.iter().map(|(byte, block, s)| {
                let mut all: Vec<String> = s
                    .iter()
                    .map(|(r, t)| format!("rank {r} {}", said(t)))
                    .collect();
                all.sort();
                let place = if *block {
                    format!(" at {byte}")
                } else {
                    String::new()
                };
                format!("{}{place}", all.join(" = "))
            });
            all.push(Launched {
                at: format!("plan {q} {:?} unit {u}", plan.role),
                layers: layers
                    .iter()
                    .map(|l| (*l, m.regions[*l as usize].store))
                    .collect(),
                question: question_of(join, wire.frame.buffers.len() as u64).expect("a question"),
                slots: slots.collect(),
            });
        }
    }
    all
}

/// What is wrong: a slot that is one thing in one launch and another in the next one of the same
/// question.
fn apart(all: &[Launched]) -> Vec<String> {
    let mut first: BTreeMap<&str, &Launched> = BTreeMap::new();
    let mut wrong = vec![];
    for l in all {
        let was = *first.entry(&l.question).or_insert(l);
        if was.slots.len() != l.slots.len() {
            wrong.push(format!("{} and {}: other numbers of slots", was.at, l.at));
        }
        for (i, (a, b)) in was.slots.iter().zip(&l.slots).enumerate() {
            if a != b {
                wrong.push(format!("slot {i}: {a} in {}, {b} in {}", was.at, l.at));
            }
        }
        let kinds = |l: &Launched| l.layers.iter().map(|x| x.1).collect::<Vec<_>>();
        if kinds(was) != kinds(l) {
            wrong.push(format!(
                "one text for the stores {:?} in {} and {:?} in {}",
                kinds(was),
                was.at,
                kinds(l),
                l.at
            ));
        }
    }
    wrong
}

/// `slots` of a launch with two of them exchanged that differ in the thing alone.
fn exchanged(l: &Launched, one: &str, two: &str) -> Launched {
    let at = |n: &str| {
        let found = l
            .slots
            .iter()
            .position(|s| s.starts_with("rank 0 ") && s.contains(n));
        found.unwrap_or_else(|| panic!("no slot with {n} in {}", l.at))
    };
    let mut l = l.clone();
    l.slots.swap(at(one), at(two));
    l
}

/// **Every slot of a shared program is one thing in all its launches**, and each step with a
/// picture goes through the layers one behind the other, from the first unit, which alone reads
/// where the picture lies, to the last.
#[test]
fn a_slot_of_a_shared_program_is_one_thing_in_all_its_launches() {
    let m = model();
    let p = plans(&m);
    let all = launched(&m, &p);
    let mut by: BTreeMap<&str, Vec<&Launched>> = BTreeMap::new();
    for l in &all {
        by.entry(&l.question).or_default().push(l);
    }
    for (i, of) in by.values().enumerate() {
        println!(
            "SHARED {i}: {} launches, {} slots, layers and stores of the first {:?}, {}",
            of.len(),
            of[0].slots.len(),
            of[0].layers.iter().take(3).collect::<Vec<_>>(),
            of[0].at
        );
        for (s, slot) in of[0].slots.iter().enumerate() {
            if slot.contains("rank 0 ") {
                println!("SLOT {i} {s}: {slot}");
            }
        }
    }
    let slots: usize = all.iter().map(|l| l.slots.len()).sum();
    println!(
        "ASKED {} launches, {slots} slots, {} programs",
        all.len(),
        by.len()
    );
    assert_eq!(apart(&all), Vec::<String>::new());

    // The layers of a step with a picture.
    let layers = m.regions.len() as u64;
    for (q, plan) in p.plans.iter().enumerate() {
        if !matches!(plan.role, PlanRole::Using(_)) {
            continue;
        }
        let own: Vec<&Launched> = (all.iter())
            .filter(|l| l.at.starts_with(&format!("plan {q} ")))
            .collect();
        assert_eq!(own.len() as u64, layers + 1, "plan {q}");
        for (i, l) in own.iter().enumerate() {
            let i = i as u64;
            let due: Vec<u64> = (i.saturating_sub(1)..=i.min(layers - 1)).collect();
            let has: Vec<u64> = l.layers.iter().map(|x| x.0).collect();
            assert_eq!(has, due, "{}", l.at);
            let places: Vec<usize> = (l.slots.iter().enumerate())
                .filter(|(_, s)| s.contains(PLACE))
                .map(|(s, _)| s)
                .collect();
            let due = if i == 0 { vec![0] } else { vec![] };
            assert_eq!(places, due, "{}: who reads where the picture lies", l.at);
        }
    }

    // Planted, each in one launch: two weights of one shape, two layers' pages, two stores' tables,
    // and a layer's text at layers of other kinds.
    let shared = by
        .values()
        .find(|of| of.len() > 1 && of[0].layers.len() == 2);
    let Some(shared) = shared else {
        println!("PLANTED none: no program of two launches");
        return;
    };
    let last = *shared.last().expect("two");
    let weights = [("q_norm", "k_norm"), ("q_proj", "o_proj")];
    for (a, b) in weights {
        if !last.slots.iter().any(|s| s.contains(a)) {
            println!("PLANTED not {a}: the plan has none by itself");
            continue;
        }
        let bad = apart(&[shared[0].clone(), exchanged(last, a, b)]);
        println!("PLANTED {a} for {b}: {} slots apart", bad.len());
        assert_eq!(bad.len(), 2);
    }
    let other = by.values().find(|of| {
        of[0].layers.len() == 2
            && of[0].slots.len() == last.slots.len()
            && of[0].layers[1].1 != last.layers[1].1
    });
    let mut bad = other.expect("another kind of middle unit")[0].clone();
    bad.question.clone_from(&last.question);
    let bad = apart(&[shared[0].clone(), bad]);
    println!(
        "PLANTED another kind of layer: {} things apart: {:?}",
        bad.len(),
        bad.first()
    );
    assert!(!bad.is_empty());
}
