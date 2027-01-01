//! **Gemma 3 27B with pictures over eight ranks**: its plans through a start's checks, a
//! unit an operator and merged, and what a chip holds. `CORAL_GEMMA_LAYERS=<text>,<encoder>`: so
//! many layers of each, of which every second of the text sees the whole text; else all of them.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_gemma3_tpu::pictures::{
    kernels_with_picture, kernels_without_picture, picture_merging, picture_plans, PICTURE_PAGES,
    STEPS_WITH_PICTURE,
};
use coral_gemma3_tpu::{KIND, PAGE_ROWS, PARTS, REQUESTS, STEP_SIZES};
use coral_kernel_tpu::catalog::TARGET_V6E;
use coral_kernel_tpu::programs::question_of;
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_model_gemma3::pictures::Gemma3Pictures;
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::merge::merge;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::made_up::undeclared;
use coral_test_plans::picture_plan::with_layers;
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// The model's configuration, with as many layers as the environment asks for.
fn source() -> ConfigReader {
    let text = std::env::var("CORAL_GEMMA_LAYERS").map_or(TWENTY_SEVEN_B.to_string(), |n| {
        let (text, encoder) = n.split_once(',').expect("two numbers");
        let of = |s: &str| s.parse().expect("a number");
        with_layers(of(text), of(encoder)).expect("a config")
    });
    config(&text).expect("a config")
}

static MODEL: LazyLock<TokenModel> = LazyLock::new(|| {
    Gemma3Pictures
        .read(source())
        .unwrap_or_else(|e| panic!("{e:?}"))
});

fn at() -> Placement {
    Placement {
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
    }
}

fn plans() -> Plans {
    picture_plans(source(), &MODEL, &kernels_without_picture(), &at())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// What a start's check of the whole deployment says.
fn refused(p: &Plans) -> Option<String> {
    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let model = model_of(MODEL.reference.data.clone());
    let why = verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&model, &d, &origins).err()?;
    Some(format!("{why:?}"))
}

fn said_of(p: &Plans, what: &str) {
    for (q, plan) in p.plans.iter().enumerate() {
        let units = &p.deployment.plans[q].units;
        let mut names: BTreeMap<String, usize> = BTreeMap::new();
        for u in units {
            let o = p.origins[u.contract.0 as usize].as_ref();
            let name = match o {
                Some(o) if o.join.is_some() => {
                    format!("{} parts", o.join.as_ref().map_or(0, |j| j.parts.len()))
                }
                Some(o) => o.name.clone(),
                None => "no origin".into(),
            };
            *names.entry(name).or_default() += 1;
        }
        println!(
            "{what} {q} {:?}: {} units {names:?}",
            plan.role,
            units.len()
        );
    }
}

/// The bytes that each kind of array takes of chip 0 over all plans, each allocation once a plan.
fn held(p: &Plans) {
    let weights: BTreeSet<u64> = (MODEL.reference.data.weights.iter())
        .map(|w| w.node.0)
        .collect();
    for (q, plan) in p.plans.iter().enumerate() {
        if !matches!(plan.role, PlanRole::Using(_) | PlanRole::Value(_)) {
            continue;
        }
        let f = &p.deployment.plans[q].frame;
        let bytes = |b: &BufferIxWire| -> i64 {
            let of = &f.buffers[b.0 as usize];
            let tiles = &f.allocs[of.alloc as usize].tiles;
            let own = tiles.iter().skip(of.first as usize).take(of.count as usize);
            own.map(|t| {
                let by = |(k, v): &(i64, VarWire)| match v {
                    VarWire::Param(p) => k * f.params[p.0 as usize].1,
                    other => panic!("a size by {other:?}"),
                };
                t.constant + t.terms.iter().map(by).sum::<i64>()
            })
            .sum()
        };
        let mut seen = BTreeSet::new();
        let mut all: BTreeMap<String, i64> = BTreeMap::new();
        for (r, home, b) in &plan.homes {
            let on = f.allocs[f.buffers[b.0 as usize].alloc as usize].device;
            if *r != 0 || on != 1 || !seen.insert(*b) {
                continue;
            }
            let kind = match home {
                Home::Value(n, 0) if weights.contains(n) => "weights, whole".into(),
                Home::Value(n, _) if weights.contains(n) => "weights, a part".into(),
                Home::Pool(region) => format!("pages {}", MODEL.regions[*region as usize].store),
                Home::Shared(name) => format!("shared {name}"),
                Home::Value(..) => "values".into(),
                _ => "other".into(),
            };
            *all.entry(kind).or_default() += bytes(b);
        }
        println!("HELD {:?}: {all:?}", plan.role);
    }
}

/// **A start's plan rules and the declarations take the plans with a unit an operator.**
#[test]
fn the_plan_verifier_takes_the_plans_with_pictures() {
    let named = |c: &coral_plan_schema::kernel::KernelCatalogWire| c.entries.len();
    println!(
        "CATALOGS without {} entries, with {}",
        named(&kernels_without_picture()),
        named(&kernels_with_picture())
    );
    let p = plans();
    said_of(&p, "PLAN");
    held(&p);
    assert_eq!(refused(&p), None);
}

/// **And those that are merged**: a step without a picture is one program, one with a picture a
/// program a layer, the encoder one. The programs are not asked of the mesh's table here.
#[test]
fn it_takes_the_merged_plans_with_pictures() {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let made = merge(plans(), &picture_merging, &one).unwrap_or_else(|e| panic!("{e:?}"));
    for (q, how) in made.how.iter().enumerate() {
        let role = &made.plans.plans[q].role;
        println!(
            "CUTS {q} {role:?}: {} {:?}",
            how.cuts.len(),
            how.cuts.iter().take(6).collect::<Vec<_>>()
        );
    }
    let mut p = made.plans;
    said_of(&p, "MERGED");
    let mut asked: BTreeSet<String> = BTreeSet::new();
    let mut without = 0;
    for plan in &p.deployment.plans {
        for u in &plan.units {
            let origin = p.origins[u.contract.0 as usize].as_ref();
            let Some(join) = origin.and_then(|o| o.join.as_ref()) else {
                continue;
            };
            match question_of(join, plan.frame.buffers.len() as u64) {
                Some(q) => drop(asked.insert(q)),
                None => without += 1,
            }
        }
    }
    println!(
        "PROGRAMS {} asked for, {without} units that cannot ask",
        asked.len()
    );
    for q in &asked {
        println!("ASKED {}", q.chars().take(400).collect::<String>());
    }
    // **Which steps read rows that they store themselves**: every one without a picture, in each
    // layer, and none with one, since a program of it ends behind the store of a layer.
    for (plan, own) in p.deployment.plans.iter().zip(&p.plans) {
        let contracts = plan.units.iter().map(|u| u.contract.0 as usize);
        let body = contracts.flat_map(|c| &p.deployment.contracts[c].body);
        let goes_on = |a: &&OperandWire| matches!(a, OperandWire::Extended { .. });
        let on = body.flat_map(|b| &b.args).filter(goes_on).count();
        match &own.role {
            PlanRole::Serving(size) => {
                println!("OWN ROWS {size:?}: {on} operands");
                assert!(on > 0, "{size:?} reads no row of its own");
            }
            role => assert_eq!(on, 0, "{role:?} reads what it stored itself"),
        }
    }
    let said = refused(&p);
    println!("MERGED said: {said:?}");
    let joins = |p: &Plans, u: &UnitWire| {
        let origin = p.origins[u.contract.0 as usize].as_ref();
        origin.is_some_and(|o| o.join.is_some())
    };
    for q in 0..p.deployment.plans.len() {
        let mut units = std::mem::take(&mut p.deployment.plans[q].units);
        units.retain(|u| !joins(&p, u));
        p.deployment.plans[q].units = units;
    }
    let d: DeploymentData = checked(&p.deployment);
    let rest = undeclared::<LmLibrary<TpuKernels<V6e>>>(&d, p.origins.clone());
    assert_eq!(rest, None, "without the merged units");
    assert_eq!(without, 0, "a unit that no table can be asked for");
    assert!(said.is_some_and(|w| w.contains("KernelDeclared")));
    assert_eq!(STEP_SIZES.len() + STEPS_WITH_PICTURE.len(), 8);
}

/// **Each plan of steps has a greedy twin behind it**, with a picture and without: the same step
/// with another head. Every merged unit that has no head asks for the program of its plan's own
/// one, so the twins bring a program for each head, and for each whole step that has one inside.
#[test]
fn each_plan_of_steps_has_a_greedy_twin() {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let made = merge(plans(), &picture_merging, &one).unwrap_or_else(|e| panic!("{e:?}"));
    let p = made.plans;
    let is_head = |k: &&String| k.contains("heads_");
    let heads = |q: usize| -> Vec<String> {
        let of = p.plans[q].kernels.iter().flat_map(|k| k.split_whitespace());
        let all: Vec<String> = of.map(String::from).collect();
        all.iter().filter(is_head).cloned().collect()
    };
    let asked = |q: usize| -> Vec<String> {
        let plan = &p.deployment.plans[q];
        let of = |u: &UnitWire| {
            let join = p.origins[u.contract.0 as usize].as_ref()?.join.as_ref()?;
            question_of(join, plan.frame.buffers.len() as u64)
        };
        plan.units.iter().filter_map(of).collect()
    };
    let steps = |q: &usize| {
        let role = &p.plans[*q].role;
        matches!(role, PlanRole::Serving(_) | PlanRole::Using(_))
    };
    let all: Vec<usize> = (0..p.plans.len()).filter(steps).collect();
    assert_eq!(all.len(), 2 * (STEP_SIZES.len() + STEPS_WITH_PICTURE.len()));
    let mut more = BTreeSet::new();
    let mut wrong = vec![];
    for q in &all {
        let role = &p.plans[*q].role;
        let same: Vec<usize> = all
            .iter()
            .copied()
            .filter(|o| p.plans[*o].role == *role)
            .collect();
        let [first, twin] = same[..] else {
            panic!("{role:?}: plans {same:?}");
        };
        if *q == twin {
            continue;
        }
        let buffers = |q: usize| p.deployment.plans[q].frame.buffers.len();
        let (was, now) = (asked(first), asked(twin));
        let apart: Vec<&String> = now.iter().filter(|a| !was.contains(a)).collect();
        println!(
            "TWIN {role:?}: plans {first} and {twin}, {} and {} buffers, {} and {} merged units, {} ask for a program of their own, heads {:?} and {:?}",
            buffers(first), buffers(twin), was.len(), now.len(), apart.len(), heads(first), heads(twin)
        );
        more.extend(apart.into_iter().cloned());
        let greedy = |q: usize| heads(q).iter().any(|h| h.contains("heads_greedy_"));
        if greedy(first) || !greedy(twin) {
            wrong.push(format!(
                "{role:?}: the first is to have the sampler, the second not"
            ));
        }
    }
    println!("TWINS ask for {} merged programs of their own", more.len());
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(more.len(), 2, "the whole steps of 32 and of 64 rows");
}
