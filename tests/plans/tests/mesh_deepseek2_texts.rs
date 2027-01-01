//! **The StableHLO lowering takes what DeepSeek-V2-Lite's plans over eight ranks launch**: the
//! model's own plans at the published sizes, from the mesh's own contracts, each unit by itself and
//! each step merged into one program. Whether a text computes the right numbers is not asked here:
//! the lowering's own cases do that for each operator, at small sizes.
//!
//! [`the_texts_of_whole_steps`] writes what a judge of numbers reads
//! (`tests/run/run_whole_latent.py` of the lowering), to the folder `CORAL_MESH_TEXTS`.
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
#[path = "../support/mesh_rank_texts.rs"]
mod mesh_rank_texts;
#[path = "../support/mesh_texts.rs"]
#[allow(dead_code, reason = "each target asks its own part of it")]
mod mesh_texts;
#[path = "mesh/plans.rs"]
#[allow(dead_code, reason = "how plans are copied, and nothing else of it")]
mod llama_plans;

use coral_kernel_tpu::catalog::HeadChoice;
use coral_kernel_tpu::pools::dealt::REQUESTS;
use coral_kernel_tpu::programs::V6E;
use coral_lowering_stablehlo::calls::plain;
use coral_lowering_stablehlo::ir::Operation;
use coral_lowering_stablehlo::layout::MeshShape;
use coral_lowering_stablehlo::{emit, Module};
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_deepseek2_tpu::OnMesh;
use coral_plan_schema::data::{ArgWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_test_plans::{config, deepseek::LITE};
use llama_plans::ClonePlans;
use mesh_texts::{
    all_arrays, buffer_arrays, count, count_merged, given, listed, merged, norms_of, refusals, Mesh,
};
use std::collections::BTreeSet;
use std::sync::LazyLock;

const LAYERS: usize = 27;
const RANKS: u64 = 8;

static MESH: LazyLock<Mesh> = LazyLock::new(|| Mesh {
    plans: deepseek_plans::plans(&deepseek_plans::model()),
    launched: listed,
    chips: V6E,
    norms: norms_of("tpu-deepseek2"),
});

/// The plans of steps, with their rows.
fn steps() -> Vec<(usize, u64)> {
    let of = |(q, role): (usize, &PlanRole)| match role {
        PlanRole::Serving(size) => Some((q, size.tokens)),
        _ => None,
    };
    let roles = MESH.plans.plans.iter().map(|o| &o.role).enumerate();
    roles.filter_map(of).collect()
}

/// Each program by itself, the experts with one array of a choice for all chips.
#[test]
fn each_unit_has_a_text() {
    let mesh = Mesh {
        plans: with_one_choice(MESH.plans.clone_plans()),
        launched: listed,
        chips: V6E,
        norms: MESH.norms,
    };
    let (mut asked, mut wrong) = (BTreeSet::new(), vec![]);
    for (q, rows) in steps() {
        let arrays = buffer_arrays(&mesh, q).unwrap_or_else(|e| panic!("{e}"));
        for (entry, why) in refusals(&mesh, q, arrays) {
            asked.insert(entry);
            println!(
                "DEEPSEEK {rows} rows, {entry}: {}",
                if why.is_empty() { "a text" } else { &why }
            );
            wrong.extend((!why.is_empty()).then(|| format!("{rows} rows, {entry}: {why}")));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    // A program goes by its rows; the attention by the requests of its page lists too.
    let (sizes, rows): (Vec<_>, BTreeSet<_>) = steps().into_iter().unzip();
    for (operator, programs) in [
        ("dealt8_latent_in_", rows.len()),
        ("dealt8_attend_latent_", sizes.len()),
        ("dealt8_experts_shared_", rows.len()),
        ("dealt8_routes_f32_undivided_", rows.len()),
    ] {
        let found = asked.iter().filter(|e| e.starts_with(operator)).count();
        assert_eq!(found, programs, "{operator} in each size of a step");
    }
}

/// How many operations of a kind a program has.
fn how_many(m: &Module, of: fn(&Operation) -> bool) -> usize {
    m.steps.iter().filter(|s| of(&s.op)).count()
}

/// Each step as one program, by plain operations. Every layer stores into its pool once and gives
/// it back in place, and so are the kept tokens, where the head stands in the same program.
#[test]
fn a_whole_step_has_a_text() {
    let (arrays, _) = all_arrays(&MESH).unwrap_or_else(|e| panic!("{e}"));
    let (now, how) = merged(MESH.plans.clone_plans(), &|_| Merging::WholeStep);
    let (shape, calls) = (MeshShape { chips: RANKS }, plain());
    for (q, rows) in steps() {
        let number = |((b, offset), a): (_, _)| {
            let b: coral_plan_schema::ids::BufferIxWire = b;
            Some(((how[q].buffers[b.0 as usize]?, offset), a))
        };
        let own = given(arrays[q].clone().into_iter().filter_map(number));
        // The unit that most of the plan's units went into.
        let sizes = |unit: usize| how[q].now_in.iter().filter(|now| **now == unit).count();
        let units = now.deployment.plans[q].units.len();
        let whole = (0..units).max_by_key(|u| sizes(*u)).expect("a unit");
        let made = emit(&now.deployment, q as u64, whole as u64, &own, shape, &calls);
        let made = made.unwrap_or_else(|why| panic!("{rows} rows: {why:?}"));
        let stores = how_many(&made, |o| {
            matches!(o, Operation::PutRows | Operation::PutRowsAllDiffer)
        });
        let in_place = made.in_place.iter().flatten().count();
        println!(
            "DEEPSEEK a step of {rows} rows in {units} units, {} of {} in one: {} operations, {stores} stores, {in_place} arrays in place, {} arguments, {} results",
            sizes(whole),
            how[q].now_in.len(),
            made.steps.len(),
            made.inputs.len(),
            made.outputs.len()
        );
        let tokens = (made.in_place.iter().flatten())
            .filter(|at| made.inputs[**at].shape == [REQUESTS as u64])
            .count();
        assert_eq!((stores, in_place - tokens), (LAYERS, LAYERS));
        assert_eq!(tokens, usize::from(rows <= REQUESTS as u64));
    }
}

/// The model with its first `layers` layers alone: the first is dense, the others have experts.
fn with_layers(layers: &str) -> TokenModel {
    let all = format!("\"num_hidden_layers\":{LAYERS}");
    assert_eq!(LITE.matches(&all).count(), 1);
    let few = LITE.replace(&all, &format!("\"num_hidden_layers\":{layers}"));
    let read = config(&few).expect("a config");
    OnMesh.read(read).unwrap_or_else(|e| panic!("{e:?}"))
}

/// `plans` in which each router gives its choice in one array, which every chip has whole, and so
/// the feed its tokens. The contract gives them eight times, since a program has a result on one
/// chip alone, and the experts, or the embedding, read the first: inside a whole step that is one
/// value, and between two single programs the chain needs it as one.
fn with_one_choice(mut plans: Plans) -> Plans {
    for c in &mut plans.deployment.contracts {
        let launches = c.events.iter().flat_map(|e| &e.launches);
        let Some(program) = launches.filter_map(listed).next() else {
            continue;
        };
        let given = [("dealt8_routes_", "ids1"), ("dealt8_feed_once_", "tok1")];
        let mut given = given.iter().filter(|g| program.entry.starts_with(g.0));
        let Some((_, second)) = given.next() else {
            continue;
        };
        let first = program.params.iter().position(|p| p.name == *second);
        let first = first.expect("a choice for the second chip");
        let own = &c.events[0].launches[0].args[first..];
        let copies: BTreeSet<BufferIxWire> = own.iter().map(buffer_of).collect();
        assert_eq!(
            copies.len(),
            7,
            "the other chips' choices are the last arguments"
        );
        let of_one = |v: &ViewWire| !v.cells.iter().any(|x| copies.contains(&x.buffer));
        c.outputs.retain(|o| of_one(&o.view));
        let words: Vec<String> = copies.iter().map(|b| format!("{b:?}")).collect();
        for e in &mut c.events {
            e.writes.retain(of_one);
            e.int_post.retain(|f| {
                let said = format!("{f:?}");
                !words.iter().any(|b| said.contains(b))
            });
            e.launches[0].args.truncate(first);
        }
    }
    plans
}

fn buffer_of(a: &ArgWire) -> BufferIxWire {
    match a {
        ArgWire::Ptr { buffer, .. } => *buffer,
        other => panic!("{other:?}"),
    }
}

/// The names under which the programs of both choices are counted.
const CHOICES: [(HeadChoice, &str); 2] = [
    (HeadChoice::Sampled, "DeepSeek"),
    (HeadChoice::Greedy, "DeepSeekGreedy"),
];

/// Writes each step as one program, for each choice of the token in a folder of its own, with its
/// parts and how they are wired; with
/// `DEEPSEEK_KERNELS=none` in plain operations, which simulated chips can run. `DEEPSEEK_LAYERS`:
/// only so many layers. `DEEPSEEK_SINGLES`: the single programs too, the chain that a judge holds
/// the step against. The programs of the whole model with the served kernels are the target's, and
/// are held to the kernel library's table; of the others, which are nobody's, what the table does
/// not have is printed.
#[test]
#[ignore = "writes texts: run it with --ignored and CORAL_MESH_TEXTS set"]
fn the_texts_of_whole_steps() {
    let layers = std::env::var("DEEPSEEK_LAYERS").unwrap_or_else(|_| LAYERS.to_string());
    let plain = std::env::var("DEEPSEEK_KERNELS").is_ok_and(|k| k == "none");
    let kernels: &[&str] = if plain {
        &[]
    } else {
        &["attend_latent_part_h16n128e64l512v128_"]
    };
    let model = with_layers(&layers);
    let target = if plain || layers != LAYERS.to_string() {
        None
    } else {
        Some("tpu-deepseek2")
    };
    for (choice, name) in CHOICES {
        let mesh = |plans| Mesh {
            plans,
            launched: listed,
            chips: V6E,
            norms: MESH.norms,
        };
        let mesh_of_steps = mesh(deepseek_plans::plans_of(choice, &model));
        let whole = merged(mesh_of_steps.plans.clone_plans(), &|_| Merging::WholeStep);
        let mut wrong = count_merged(&mesh_of_steps, &whole, name, kernels, target);
        wrong.iter().for_each(|told| println!("TOLD {told}"));
        wrong.retain(|_| target.is_some());
        assert_eq!(wrong, Vec::<String>::new());
        if std::env::var_os("DEEPSEEK_SINGLES").is_some() {
            let single = mesh(with_one_choice(mesh_of_steps.plans.clone_plans()));
            for told in count(&single, name, kernels) {
                println!("TOLD {told}");
            }
        }
    }
}
