//! **DeepSeek-V2-Lite's whole steps as a program without a server takes them**
//! (`support/mesh_step.rs`): `step.json`, the texts and the table of frequencies, for each
//! size of a step, out of the plans that a start accepts. With `CORAL_MESH_TEXTS` set to a folder
//! each step has one there, `DeepSeek-step-<rows>-<form>`, with `-of-32` behind the rows where its
//! page lists are for so few requests, and then `-greedy` for the twin that takes the largest
//! logit. The form is read from the texts that
//! were written: `pinned` where each layer's attention calls its own kernel, `plain` where none
//! does. A step with some of both is a fault, and so is one without a call where the lowering has
//! that kernel.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

/// The target of the shared plans, of which nothing is asked here.
type Of = coral_llama31_tpu::TpuV6e;
/// The kind of the chips.
type Chips = coral_kernel_tpu_declarations::V6e;

#[path = "mesh/deepseek_plans.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "each target asks its own part of it"
)]
mod deepseek_plans;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "how plans are copied, and nothing else of it")]
mod llama_plans;
#[path = "../support/mesh_rank_texts.rs"]
mod mesh_rank_texts;
#[path = "../support/mesh_step.rs"]
mod mesh_step;
#[path = "../support/mesh_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_texts;

use coral_deepseek2_tpu::{tpu_deepseek2, OnMesh, STEP_SIZES};
use coral_kernel_tpu::programs::V6E;
use coral_lowering_stablehlo::calls::{pinned, plain, CallRole, Generation};
use coral_lowering_stablehlo::emit;
use coral_lowering_stablehlo::layout::MeshShape;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::program::{ProgramArrayWire, ProgramWire};
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};
use coral_planner_lm::merge::{Merging, PlanMerged};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::{check_chips, ChipMemory};
use coral_tcb::digest::sha256;
use coral_test_plans::{config, deepseek::LITE};
use deepseek_plans::{model, with_twins, MAX_PAGES, PAGE_ROWS};
use llama_plans::ClonePlans;
use mesh_texts::{
    all_arrays, count_merged, given, listed, merged, norms_of, runs, Arrays, At, Mesh, Runs,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::{LazyLock, OnceLock};

struct Made {
    model: TokenModel,
    tables: Vec<MadeTable>,
    mesh: Mesh,
    arrays: Vec<Arrays>,
    whole: (Plans, Vec<PlanMerged>),
}

static MADE: LazyLock<Made> = LazyLock::new(|| {
    let model = model();
    let mesh = Mesh {
        plans: with_twins(&model),
        launched: listed,
        chips: V6E,
        norms: norms_of("tpu-deepseek2"),
    };
    let (arrays, _) = all_arrays(&mesh).unwrap_or_else(|e| panic!("{e}"));
    Made {
        tables: OnMesh
            .tables(config(LITE).expect("a config"))
            .expect("the frequencies"),
        whole: merged(mesh.plans.clone_plans(), &|_| Merging::WholeStep),
        model,
        mesh,
        arrays,
    }
});

fn folder(name: &str) -> PathBuf {
    let own = || std::env::temp_dir().join(format!("coral-steps-{}", std::process::id()));
    let to = std::env::var_os("CORAL_MESH_TEXTS").map_or_else(own, PathBuf::from);
    to.join(name)
}

/// A step plan: its size, and whether it takes the largest logit.
#[derive(Clone, Copy)]
struct Step {
    of: BatchBucketWire,
    greedy: bool,
}

impl Step {
    /// The step of `rows` rows for `requests` requests.
    fn of(rows: u64, requests: u64, greedy: bool) -> Step {
        let mut all = STEP_SIZES.iter();
        let of = all.find(|s| (s.tokens, s.requests) == (rows, requests));
        Step {
            of: *of.expect("a size of the target"),
            greedy,
        }
    }

    /// What its folder is called behind the name of the model.
    fn name(self) -> String {
        let few = self.of.requests < 256 && self.of.tokens > self.of.requests;
        let few = few.then(|| format!("-of-{}", self.of.requests));
        let greedy = if self.greedy { "-greedy" } else { "" };
        format!("{}{}{greedy}", self.of.tokens, few.unwrap_or_default())
    }
}

/// The plan of `step` out of the merged plans `whole`, written.
fn written(whole: &(Plans, Vec<PlanMerged>), step: Step, name: &str) -> Value {
    let m = &*MADE;
    let (rows, requests) = (step.of.tokens, step.of.requests);
    let is = |r: &PlanRole| matches!(r, PlanRole::Serving(size) if *size == step.of);
    let mut all = (0..).zip(&m.mesh.plans.plans).filter(|(_, o)| is(&o.role));
    // The twins stand behind all plans for any request.
    let q = all.nth(usize::from(step.greedy)).expect("such a step").0;
    let name = format!("{name}-{}", step.name());
    let of_role =
        |c: &coral_lowering_stablehlo::calls::PinnedCall| c.role == CallRole::AttendLatentPart;
    let has = std::env::var_os("CORAL_MESH_PLAIN").is_none()
        && pinned(Generation::V6e).all().iter().any(of_role);
    let calls = if has {
        pinned(Generation::V6e)
    } else {
        plain()
    };
    let to = folder(&name);
    let step = mesh_step::write(
        &m.mesh,
        &m.model,
        &m.tables,
        whole,
        (q, &m.arrays[q]),
        &calls,
        [rows, requests, PAGE_ROWS, MAX_PAGES],
        &to,
    );
    let texts = std::fs::read_dir(to.join("texts")).expect("the texts");
    let called: usize = texts
        .map(|t| std::fs::read_to_string(t.expect("a text").path()).expect("a text"))
        .map(|t| t.matches("callee = @attend_latent_part").count())
        .sum();
    println!("TEXTS {name}: {called} calls of the attention's own kernel");
    assert_eq!(called, if has { 27 } else { 0 });
    let form = if has { "pinned" } else { "plain" };
    std::fs::rename(&to, folder(&format!("{name}-{form}"))).expect("a new folder");
    step
}

/// The bytes of a chip's part of `a`.
fn bytes(a: &Value) -> u64 {
    let each = match a["dtype"].as_str().expect("a word") {
        "bf16" | "ui16" => 2,
        "i32" | "ui32" | "f32" => 4,
        "i64" => 8,
        other => panic!("{other}"),
    };
    let shape = a["shape"].as_array().expect("a shape").iter();
    shape
        .map(|n| n.as_u64().expect("a length"))
        .product::<u64>()
        * each
}

fn list<'a>(v: &'a Value, name: &str) -> &'a Vec<Value> {
    v[name].as_array().unwrap_or_else(|| panic!("no {name}"))
}

fn asked(step: Step, launches: usize) {
    let name = step.name();
    let step = written(&MADE.whole, step, "DeepSeek-step");
    let arrays = list(&step, "arrays");
    let mut by: BTreeMap<String, usize> = BTreeMap::new();
    for a in arrays {
        let from = &a["from"];
        let kind = match from.as_object() {
            Some(o) => o.keys().next().expect("a kind").clone(),
            None => from.as_str().expect("a word").to_string(),
        };
        *by.entry(kind).or_default() += 1;
    }
    let is_weight = |a: &&Value| a.get("tensors").is_some();
    let weights: u64 = arrays.iter().filter(is_weight).map(bytes).sum();
    let tensors: BTreeSet<&str> = arrays
        .iter()
        .filter(is_weight)
        .flat_map(|a| list(a, "tensors"))
        .map(|t| t.as_str().expect("a name"))
        .collect();
    println!(
        "STEP {name}: {} launches, arrays by who makes them {by:?}, {weights} bytes of weights a chip, {} tensors",
        list(&step, "launches").len(),
        tensors.len()
    );
    assert_eq!(list(&step, "launches").len(), launches);
    // Every weight of the model, and the bytes that the plan has on a chip for them.
    let all = MADE.model.reference.data.weights.iter();
    let all: BTreeSet<&str> = all
        .flat_map(|w| &w.tensors)
        .map(|t| t.name.as_str())
        .collect();
    assert_eq!(tensors, all);
    assert_eq!(weights, 4_977_679_360);
    assert_eq!(by["kept"], 27);
    // Nobody takes what no earlier launch has made, and each pool comes back in its own place.
    let mut there: Vec<bool> = arrays.iter().map(|a| a["from"] != "made").collect();
    for l in list(&step, "launches") {
        let (args, results) = (list(l, "args"), list(l, "results"));
        let at = |x: &Value| x["array"].as_u64().expect("a number") as usize;
        for (n, a) in args.iter().enumerate() {
            assert!(there[at(a)], "{a}");
            // What a program takes for good it gives back in the same place: the pools, and in the
            // program that chooses the words those that the first chip keeps for the next step.
            let comes_back = results.iter().any(|r| r["in_place"] == n);
            assert_eq!(a["donated"] == true, comes_back, "{a}");
            assert!(comes_back || arrays[at(a)]["from"] != "kept", "{a}");
        }
        for r in results {
            match r["in_place"].as_u64() {
                Some(n) => assert_eq!(args[n as usize]["array"], r["array"]),
                None => there[at(r)] = true,
            }
        }
    }
    assert!(there[step["out"].as_u64().expect("the words") as usize]);
}

/// Both plans of a size: the one for any request, and its twin.
fn both(rows: u64, requests: u64, launches: usize) {
    for greedy in [false, true] {
        asked(Step::of(rows, requests, greedy), launches);
    }
}

#[test]
fn a_step_of_32_rows() {
    both(32, 32, 1);
}

#[test]
fn a_step_of_64_rows() {
    both(64, 64, 1);
}

#[test]
fn a_step_of_128_rows() {
    both(128, 128, 1);
}

#[test]
fn a_step_of_256_rows() {
    both(256, 256, 1);
}

#[test]
fn a_step_of_512_rows() {
    both(512, 256, 2);
}

#[test]
fn a_step_of_1024_rows() {
    both(1_024, 256, 2);
}

#[test]
fn a_step_of_2048_rows() {
    both(2_048, 256, 2);
}

#[test]
fn a_step_of_512_rows_for_few() {
    both(512, 32, 2);
}

#[test]
fn a_step_of_1024_rows_for_few() {
    both(1_024, 32, 2);
}

#[test]
fn a_step_of_2048_rows_for_few() {
    both(2_048, 32, 2);
}

/// **What a start asks of the data of these programs** (`support/mesh_fit.rs`): each launch fits
/// its program, no program cuts a value itself, and none hands on floats that it was given; with
/// the faults that the same check has for the other models' programs. In plain operations: with the
/// pinned kernel a start asks the vendor's table too, which has no program of this model.
#[test]
fn the_programs_data_is_what_a_start_takes() {
    let wrong = count_merged(&MADE.mesh, &MADE.whole, "DeepSeek", &[], None);
    assert_eq!(wrong, Vec::<String>::new());
}

/// The programs of all steps, by their texts.
static PROGRAMS: OnceLock<BTreeMap<[u8; 32], ProgramWire>> = OnceLock::new();

fn program(text: &[u8; 32]) -> Option<ProgramWire> {
    PROGRAMS.get()?.get(text).cloned()
}

/// The merged plans, each launch of a step with the digest of its text, and the programs.
fn with_programs() -> (Plans, BTreeMap<[u8; 32], ProgramWire>) {
    let m = &*MADE;
    let (now, how) = &m.whole;
    let (mut all, mut programs) = (now.clone_plans(), BTreeMap::new());
    for (q, out) in now.plans.iter().enumerate() {
        if !matches!(out.role, PlanRole::Serving(_)) {
            continue;
        }
        let number = |((b, offset), a): (&At, &ProgramArrayWire)| {
            Some(((how[q].buffers[b.0 as usize]?, *offset), a.clone()))
        };
        let own = given(m.arrays[q].iter().filter_map(number));
        for (u, unit) in now.deployment.plans[q].units.iter().enumerate() {
            let mut of = (0..).zip(&how[q].now_in).filter(|(_, in_it)| **in_it == u);
            if !of.any(|(x, _)| matches!(runs(&m.mesh, q, x), Runs::Program(..))) {
                continue;
            }
            let shape = MeshShape { chips: 8 };
            let made = emit(&now.deployment, q as u64, u as u64, &own, shape, &plain());
            let made = made.unwrap_or_else(|why| panic!("plan {q}, unit {u}: {why:?}"));
            let text = sha256(&made.text());
            let contract = &mut all.deployment.contracts[unit.contract.0 as usize];
            contract.events[0].launches[0].digest = text.to_vec();
            let wire = ProgramWire {
                text_sha256: text,
                mesh: made.chips as u32,
                takes: made.takes,
                gives: made.gives,
            };
            programs.insert(text, wire);
        }
    }
    (all, programs)
}

/// **Two steps under way have room on the fullest chip**, by the start's own sum over all plans
/// with the arrays of their programs. What a program has for itself while it runs is not in it.
/// Planted: a chip with one byte less than that is refused.
#[test]
fn two_steps_under_way_have_room() {
    let (plans, programs) = with_programs();
    println!("CHIPS {} programs", programs.len());
    assert!(PROGRAMS.set(programs).is_ok());
    let target = tpu_deepseek2();
    let mut fixed = (target.card.root.constants)();
    (fixed.copy_digest, fixed.host_copy_digest) = (vec![0; 32], [1; 32]);
    (fixed.host_read_digest, fixed.host_slice_digest) = ([2; 32], [6; 32]);
    let of_card = target.card.chips.as_ref().expect("a mesh of chips");
    let chips = ChipMemory {
        count: 8,
        program,
        beside: of_card.beside,
    };
    let uses = plans.uses().unwrap_or_else(|e| panic!("{e}"));
    let sizing = [MAX_PAGES as i64, 0, 0, 0, target_requests()];
    let asked = |batches, fixed: &_| {
        check_chips(&plans.deployment, &uses, &sizing, 1, &chips, batches, fixed)
    };
    let bytes = |said: &str| -> u64 {
        let of = said
            .split_once("together ")
            .and_then(|(_, x)| x.split_once(' '));
        let of = of.unwrap_or_else(|| panic!("no sum: {said}"));
        of.0.parse().expect("a number")
    };
    let mut needs = vec![];
    for batches in [1, 2] {
        let said = asked(batches, &fixed).unwrap_or_else(|e| panic!("{e}"));
        println!("CHIPS {batches} under way: {said:?}");
        assert!(said[0].contains("the fullest of 8: "));
        needs.push(bytes(&said[0]));
    }
    assert!(needs[0] < needs[1], "the second step has arrays of its own");
    fixed.max_plan_device_bytes = needs[1] * 8;
    assert!(asked(2, &fixed).is_ok());
    fixed.max_plan_device_bytes = (needs[1] - 1) * 8;
    let why = asked(2, &fixed).expect_err("one byte less");
    assert!(why.starts_with("the plans do not fit on one chip"), "{why}");
}

/// The most requests of a step.
fn target_requests() -> i64 {
    let most = STEP_SIZES.iter().map(|s| s.requests).max();
    most.expect("a size") as i64
}

/// Two ranks' parts of a weight exchanged in what the plan says of its buffers: the slices of the
/// chips do not follow each other any more, and nothing is written.
#[test]
fn parts_in_another_order_are_no_step() {
    let of = "model.layers.13.mlp.gate.weight";
    let weights = &MADE.model.reference.data.weights;
    let node = weights.iter().find(|w| w.tensors[0].name == of);
    let node = node.expect("the weight").node.0;
    let (now, how) = merged(MADE.mesh.plans.clone_plans(), &|_| Merging::WholeStep);
    let mut now = now;
    for p in &mut now.plans {
        let is =
            |h: &(u64, Home, _), rank| h.0 == rank && matches!(h.1, Home::Value(n, _) if n == node);
        let at = |rank| p.homes.iter().position(|h| is(h, rank));
        if let (Some(a), Some(b)) = (at(2), at(3)) {
            let one = p.homes[a].2;
            p.homes[a].2 = p.homes[b].2;
            p.homes[b].2 = one;
        }
    }
    let wrong = (now, how);
    let ask = std::panic::AssertUnwindSafe(|| written(&wrong, Step::of(32, 32, false), "planted"));
    let said = std::panic::catch_unwind(ask);
    let why = said.expect_err("a step of exchanged parts");
    let why = why.downcast_ref::<String>().expect("words");
    println!("PLANTED two ranks' parts exchanged: {why:.200}");
    assert!(why.contains(of), "{why}");
}
