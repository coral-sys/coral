//! **The picture's encoder cut by its patches over eight ranks, by the mesh's own contracts**: the
//! plans of the target with pictures go through a start's checks, a unit an operator and with the
//! encoder as one unit. Rank 0 makes the patches; the keys and the values are gathered.
//!
//! `CORAL_GEMMA_LAYERS=<text>,<encoder>`: so many layers of each, else two of both.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "picture_cut_declared/text.rs"]
mod text;

use coral_gemma3_tpu::pictures::{
    kernels_without_picture, picture_merging, picture_plans, PICTURE_PAGES,
};
use coral_gemma3_tpu::{KIND, PAGE_ROWS, PARTS, REQUESTS};
use coral_kernel_tpu::catalog::TARGET_V6E;
use coral_kernel_tpu::programs::question_of;
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_model_gemma3::pictures::Gemma3Pictures;
use coral_model_gemma3::vision::{Vision, VisionConfig, BY_PATCHES};
use coral_plan_devices::declared::{no_program, DeclarationCheck};
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::{LaunchWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::merge::merge;
use coral_planner_lm::plan::halves::{split_but, ByRows};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::picture_plan::with_layers;
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

static LAYERS: LazyLock<(u64, u64)> = LazyLock::new(|| {
    std::env::var("CORAL_GEMMA_LAYERS").map_or((2, 2), |n| {
        let (text, encoder) = n.split_once(',').expect("two numbers");
        let of = |s: &str| s.parse().expect("a number");
        (of(text), of(encoder))
    })
});

static TEXT: LazyLock<String> = LazyLock::new(|| match *LAYERS {
    (62, 27) => TWENTY_SEVEN_B.to_string(),
    (text, encoder) => with_layers(text, encoder).expect("a config"),
});

static MODEL: LazyLock<TokenModel> = LazyLock::new(|| {
    let read = config(&TEXT).expect("a config");
    let read = Gemma3Pictures.read(read);
    read.unwrap_or_else(|e| panic!("{e:?}"))
});

/// The target's plans, a unit an operator.
fn plans() -> Plans {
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
    let source = config(&TEXT).expect("a config");
    let made = picture_plans(source, &MODEL, &kernels_without_picture(), &at);
    made.unwrap_or_else(|e| panic!("{e}"))
}

/// The number of the encoder's plan.
fn encoder_of(p: &Plans) -> usize {
    let mut all = p.plans.iter();
    let of = |o: &coral_planner_lm::plan::PlanOut| matches!(o.role, PlanRole::Value(_));
    all.position(of).expect("the encoder's plan")
}

/// What a start's check of the whole deployment says.
fn refused(p: &Plans) -> Option<String> {
    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let model = model_of(MODEL.reference.data.clone());
    let why = verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&model, &d, &origins).err()?;
    Some(format!("{why:?}"))
}

/// What the declarations say of the contract of unit `unit` of plan `plan`.
fn declared(p: &Plans, plan: usize, unit: usize) -> String {
    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let check = DeclarationCheck::<LmLibrary<TpuKernels<V6e>>>::of(&d, &origins);
    let of = ContractIx(p.deployment.plans[plan].units[unit].contract.0);
    format!("{:?}", check.contract_verdict(PlanIx(plan as u64), of))
}

/// **The declarations and the plan verifier take the cut encoder with a unit an operator**, each by
/// the contract that the mesh declares.
#[test]
fn a_start_takes_the_cut_encoder_a_unit_an_operator() {
    let p = plans();
    let at = encoder_of(&p);
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for u in &p.deployment.plans[at].units {
        let origin = p.origins[u.contract.0 as usize].as_ref();
        *names
            .entry(origin.map_or("no origin", |o| &o.name))
            .or_default() += 1;
    }
    println!("CUT {:?} layers: {names:?}", *LAYERS);
    let layers = LAYERS.1 as usize;
    for (name, many) in [
        ("all_picture_patches_cut", 1),
        ("all_picture_biases_joined", 2 * layers),
        ("all_picture_attends_rows", layers),
        ("all_picture_layer_norms_joined", 1),
        ("all_picture_attends", 0),
        ("all_picture_patches", 0),
    ] {
        assert_eq!(names.get(name).copied().unwrap_or(0), many, "{name}");
    }
    assert_eq!(refused(&p), None);
}

/// **And with the encoder as one unit**: it is the declared join of its operators, and lacks
/// nothing but its program, which the mesh's table has not. Planted in it: two chips' own patches
/// exchanged, two parts of what is gathered, and the keys for the values.
#[test]
fn the_cut_encoder_is_one_unit_that_lacks_its_program_alone() {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let made = merge(plans(), &picture_merging, &one).unwrap_or_else(|e| panic!("{e:?}"));
    let mut p = made.plans;
    let at = encoder_of(&p);
    println!("CUT cuts: {:?}", made.how[at].cuts);
    let joined = |p: &Plans, u: usize| {
        let c = p.deployment.plans[at].units[u].contract.0 as usize;
        p.origins[c].as_ref().is_some_and(|o| o.join.is_some())
    };
    let units = 0..p.deployment.plans[at].units.len();
    let own: Vec<usize> = units.filter(|u| joined(&p, *u)).collect();
    let [unit] = own[..] else {
        panic!("{} joined units", own.len())
    };
    let c = p.deployment.plans[at].units[unit].contract.0 as usize;
    let buffers = p.deployment.plans[at].frame.buffers.len() as u64;
    let join = p.origins[c].as_ref().and_then(|o| o.join.as_ref());
    let asked = question_of(join.expect("a join"), buffers);
    assert!(asked.is_some(), "no table can be asked for it");
    let lacks = format!("Lacks({:?})", no_program());
    assert_eq!(declared(&p, at, unit), lacks);
    let right = p.deployment.contracts[c].clone();
    let ops = p.deployment.policy.ops.clone();
    let of = |id: &str| -> Vec<usize> {
        let all = right.body.iter().enumerate();
        let own = all.filter(|(_, b)| ops[b.op as usize].id == id);
        own.map(|(i, _)| i).collect()
    };
    let (slices, gathers, attends) = (
        of("coral/slice"),
        of("coral/concat"),
        of("coral/attention-rows"),
    );
    let layers = LAYERS.1 as usize;
    assert_eq!(
        [slices.len(), gathers.len(), attends.len()],
        [8, 2 * layers + 1, 8 * layers]
    );
    let mut planted = vec![];
    // Chip 3 goes on with chip 5's patches, and chip 5 with chip 3's.
    let mut bad = right.clone();
    let (a, b) = (slices[3], slices[5]);
    let op = bad.body[a].op;
    bad.body[a].op = bad.body[b].op;
    bad.body[b].op = op;
    planted.push(("another chip's patches", bad));
    let mut bad = right.clone();
    bad.body[gathers[0]].args.swap(2, 6);
    planted.push(("two parts of the keys exchanged", bad));
    let mut bad = right.clone();
    bad.body[attends[4]].args.swap(1, 2);
    planted.push(("keys for values", bad));
    let mut bad = right.clone();
    let queries = bad.body[attends[2]].args[0].clone();
    assert!(matches!(queries, OperandWire::Body(_)));
    bad.body[attends[6]].args[0] = queries;
    planted.push(("another chip's queries", bad));
    for (what, bad) in &planted {
        p.deployment.contracts[c] = bad.clone();
        let said = declared(&p, at, unit);
        println!("CUT planted, {what}: {said}");
        assert_ne!(said, lacks, "{what}");
    }
    println!(
        "CUT planted: {} of {} refused",
        planted.len(),
        planted.len()
    );
}

/// **The plan builder refuses a cut in which each rank makes its own patches**: it would cut a
/// rank's own copy, and it cuts only what one rank handed to all. With the patches of rank 0, as
/// the target has them, the same cut gives steps.
#[test]
fn no_rank_cuts_its_own_copy() {
    let sizes = VisionConfig::read(&mut config(TWENTY_SEVEN_B).expect("a config"));
    let sizes = sizes.expect("sizes");
    let steps = |by_rank_0: bool| {
        let (mut g, v) = Vision::alone(sizes.clone()).expect("a graph");
        let first = if by_rank_0 {
            v.before_the_patches().to_vec()
        } else {
            vec![]
        };
        let cut = v.by_patches_with_keys_and_values();
        let own = g.computed().into_iter().collect();
        let rows = ByRows {
            lines: &BY_PATCHES,
            first: &first,
            cut: &cut,
        };
        let split = split_but(&mut g, &[], &own, Some(&rows), PARTS as u64)?;
        split.steps(&g).map(|all| all.len())
    };
    assert!(steps(true).is_ok_and(|n| n > 0));
    let why = steps(false).expect_err("a rank cuts its own copy");
    println!("OWN COPY: {why}");
    assert!(why.contains("sliced: that is no leaf, and no value that was handed over"));
}
