//! **Llama 3.1 8B at its published sizes over eight ranks, a chip each, with neighbouring units
//! merged** (`coral_planner_lm::merge`): how many programs a step is, and that the plan verifier
//! takes them, on made-up declarations. Nothing runs. A program of its own beside `merged`: a
//! process has made-up kernels of one backend.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "merged/asked.rs"]
mod asked;
#[path = "merged/cpu_open.rs"]
#[allow(dead_code, unused_imports, reason = "nothing runs here")]
mod cpu_open;
#[path = "merged/members.rs"]
mod members;
#[path = "merged/reads_and_facts.rs"]
mod reads_and_facts;
#[path = "merged/stand_in.rs"]
#[allow(dead_code, reason = "nothing runs here")]
mod stand_in;
#[path = "whole_step/plants.rs"]
#[allow(dead_code, reason = "each target asks for its own verdict")]
mod plants;

use asked::{merged_steps_are_joins, wrong_steps_are_no_joins};
use members::{compared, store_facts};
use stand_in::{all_are_joins, merged, merged_as, told};
use coral_kernel_tpu::catalog::{catalog_ranks, TARGET};
use coral_kernel_tpu::declared::declared;
use coral_kernel_tpu::launch_digests::LAUNCH_DIGESTS;
use coral_kernel_tpu::pools::{MAX_SLOTS, MOST_PAGES, PAGE};
use coral_kernel_tpu::programs::{digest_for, question_of, V5E};
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_kernel_tpu_declarations::{TpuKernels, V5e};
use coral_plan_ir::model::ModelData;
use coral_plan_devices::declared::{no_program, not_as_declared, not_made_for};
use coral_plan_schema::contract_form::with_digest;
use coral_plan_schema::origin::{DeclarationOriginWire, JoinOriginWire};
use coral_planner_lm::merge::{in_programs as in_programs_of_the_mesh, Merging};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::config;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::made_up::{refusal, undeclared, Kernels};
use coral_test_plans::read::checked;
use coral_tcb::digest::sha256;
use std::cell::Cell;
use std::time::Instant;

const SIZES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 32,
        tokens: 32,
    },
    BatchBucketWire {
        requests: 32,
        tokens: 512,
    },
];

/// Llama 3.1 8B and its plans for eight ranks on the one device, a chip each.
fn llama_over_ranks() -> (TokenModel, Plans) {
    let cut = Parallelism::of(&[8], &HALVES).on_whole_arrays();
    let m = Llama31
        .read(config(EIGHT_B).expect("a config"))
        .unwrap_or_else(|e| panic!("{e:?}"));
    let at = Placement {
        device_kind: TARGET.into(),
        backend: "tpu:v5e".into(),
        devices: vec![1; 8],
        rows_per_page: PAGE as u64,
        pages: vec![MOST_PAGES as u64],
        slots: MAX_SLOTS as u64,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    let plans = plans_on_gpus(&m, &cut, &catalog_ranks(&SIZES), &at)
        .unwrap_or_else(|e| panic!("no plans: {e:?}"));
    (m, plans)
}

/// A unit of all ranks is one kernel with one launch, and the sums over the chips are inside, so
/// neighbouring units merge.
#[test]
fn llama_over_eight_ranks() {
    let (m, plans) = llama_over_ranks();
    let units = in_programs(
        "Llama 3.1 8B over eight ranks",
        &model_of(m.reference.data.clone()),
        plans,
    );
    println!("RANKS {units:?}");
    assert!(units.iter().all(|(old, now)| old > now), "{units:?}");
}

/// **A whole step of all ranks in one program**, or two where fewer rows give a token than the step
/// has. Each attention goes on from the pages with the unit's own rows, member by member as today,
/// and the plan verifier takes it. Whether it is the join of its parts is the next test's.
#[test]
fn a_step_of_eight_ranks_is_one_program() {
    let (m, plans) = llama_over_ranks();
    let old = plans.deployment.clone();
    let now = merged_as(plans, Merging::WholeStep);
    println!(
        "WHOLE {:?}",
        told("Llama 3.1 8B over eight ranks, whole", &old, &now)
    );
    let d = &now.plans.deployment;
    for p in 0..2 {
        println!("WHOLE plan {p}: {:?} go on", compared(&old, &now, p));
        for unit in &d.plans[p].units {
            let k = &d.contracts[unit.contract.0 as usize];
            let (n, e) = (k.body.len(), &k.events[0]);
            if n > 1 {
                println!(
                    "WHOLE plan {p}: {n} body nodes, {} ports, {} outputs, {} facts, {} reads, {} writes, {} arguments; its store: {:?}",
                    k.inputs.len(),
                    k.outputs.len(),
                    e.int_pre.len(),
                    e.reads.len(),
                    e.writes.len(),
                    e.launches[0].args.len(),
                    store_facts(k)
                );
            }
        }
    }
    let d = checked(d);
    let model = model_of(m.reference.data);
    let began = Instant::now();
    let said = refusal::<LmLibrary<Kernels>>(&model, &d);
    println!("WHOLE checked in {:?}: {said:?}", began.elapsed());
    assert_eq!(said, Ok(None));
}

/// Every plan a whole step.
fn whole(_: &PlanRole) -> Merging {
    Merging::WholeStep
}

/// **A merged unit for which the table has no row is refused for that alone**: its parts are all
/// declared, and it runs a program that a digest names. Planted: whole steps, for which the table
/// of these chips has no program.
#[test]
fn a_merged_unit_without_a_row_is_refused_for_that_alone() {
    let without = Cell::new(0);
    let digest = |join: &JoinOriginWire, buffers| {
        let own = question_of(join, buffers).and_then(|q| digest_for(V5E, &q));
        without.set(without.get() + usize::from(own.is_none()));
        own.or(Some([7; 32]))
    };
    let plans = in_programs_of_the_mesh(llama_over_ranks().1, &whole, &digest);
    let plans = plans.unwrap_or_else(|e| panic!("{e:?}"));
    println!("{} merged units without a row", without.get());
    assert!(without.get() > 0);
    let d = checked(&plans.deployment);
    assert_eq!(
        undeclared::<LmLibrary<TpuKernels<V5e>>>(&d, plans.origins),
        Some(no_program())
    );
}

#[test]
fn whole_steps_of_llama_are_joins() {
    merged_steps_are_joins("Llama 3.1 8B", llama_over_ranks(), &whole);
}

#[test]
fn a_wrong_whole_step_of_llama_is_not_the_join_of_its_parts() {
    wrong_steps_are_no_joins::<V5e>("Llama 3.1 8B", llama_over_ranks().1, &whole);
}

/// Merges `plans`: each merged unit is the join of its parts, and the plan verifier takes the
/// result. The units of each serving plan, before and after.
fn in_programs(name: &str, model: &ModelData, plans: Plans) -> Vec<(usize, usize)> {
    let old = plans.deployment.clone();
    // A merged unit is refused if a part places the rows of a call by a port. No kernel of these
    // plans does.
    let kernels: Vec<_> = plans.origins.iter().flatten().collect();
    assert!(kernels.len() > 500, "{} declared contracts", kernels.len());
    for o in kernels {
        let k = declared(&o.name, o.variant, &o.sizes)
            .unwrap_or_else(|| panic!("{} is declared", o.name));
        assert!(k.placement_ports.is_empty(), "{}", o.name);
    }
    let began = Instant::now();
    let now = merged(plans);
    println!("merged in {:?}", began.elapsed());
    let units = told(name, &old, &now);
    let d = checked(&now.plans.deployment);
    let began = Instant::now();
    let said = refusal::<LmLibrary<Kernels>>(model, &d);
    println!("{name}: checked in {:?}: {said:?}", began.elapsed());
    assert_eq!(said, Ok(None));
    all_are_joins(name, &old, &now);
    units
}

/// **The merged plan of Llama over eight ranks against the mesh's own declarations**, as a start
/// asks: each merged unit is declared by its parts and runs the program that the mesh's table has
/// for them. Refused, each by its own name: the program of another merged unit, a part that is
/// another kernel than its contract says, one that no table has, two places of a part exchanged, a
/// part left out.
#[test]
fn the_mesh_declares_the_merged_units() {
    let digest = |join: &JoinOriginWire, buffers| digest_for(V5E, &question_of(join, buffers)?);
    let plans = in_programs_of_the_mesh(llama_over_ranks().1, &|_| Merging::ONE_LAYER, &digest);
    let plans = plans.unwrap_or_else(|e| panic!("{e:?}"));
    let d = checked(&plans.deployment);
    let says = |o: &[Option<DeclarationOriginWire>]| {
        undeclared::<LmLibrary<TpuKernels<V5e>>>(&d, o.to_vec())
    };
    assert_eq!(says(&plans.origins), None);
    let is_merged = |c: &usize| plans.origins[*c].as_ref().is_some_and(|o| o.join.is_some());
    let merged: Vec<usize> = (0..plans.origins.len()).filter(is_merged).collect();
    assert_eq!(merged.len(), 66);
    let code = |c: usize| &plans.deployment.contracts[c].events[0].launches[0].digest;
    // The head of the larger step is merged with nothing. Its program has a text too: its digest is
    // not the one that stands for none.
    let is_alone = |c: &usize| plans.origins[*c].as_ref().is_some_and(|o| o.join.is_none());
    let alone: Vec<usize> = (0..plans.origins.len()).filter(is_alone).collect();
    assert_eq!(alone.len(), 1);
    let hex: String = code(alone[0]).iter().map(|b| format!("{b:02x}")).collect();
    let row = LAUNCH_DIGESTS.iter().find(|(_, digest)| *digest == hex);
    let name = row.expect("a program of the table").0;
    let no_text = sha256(format!("no text yet: {name}").as_bytes());
    assert_ne!(*code(alone[0]), no_text, "{name}");
    // The first two merged units of a step do other things.
    let [a, b] = [merged[0], merged[1]];
    assert_ne!(code(a), code(b));
    let mut other = plans.deployment.clone();
    with_digest(
        &mut other.contracts[a],
        code(b).as_slice().try_into().expect("a digest"),
    );
    let refused = undeclared::<LmLibrary<TpuKernels<V5e>>>(&checked(&other), plans.origins.clone());
    assert_eq!(refused, Some(no_program()));
    let change = |change: &dyn Fn(&mut JoinOriginWire)| {
        let mut origins = plans.origins.clone();
        let join = origins[a].as_mut().and_then(|o| o.join.as_mut());
        change(join.expect("a merged unit"));
        says(&origins)
    };
    let part = |k: usize, by: &dyn Fn(&mut DeclarationOriginWire)| {
        change(&|join| by(&mut join.parts[k].origin))
    };
    let another = change(&|join| {
        let own = join.parts[1].origin.name.clone();
        let mut names = join.parts.iter().map(|p| p.origin.name.clone());
        join.parts[1].origin.name = names.find(|n| *n != own).expect("a part of another kernel");
    });
    assert!(
        another.is_some_and(|why| why != no_program()),
        "{another:?}"
    );
    assert_eq!(
        part(1, &|o| o.name = "no-kernel".into()),
        Some(not_made_for())
    );
    assert_eq!(part(1, &|o| o.places.swap(0, 1)), Some(not_as_declared()));
    let short = change(&|join| drop(join.parts.pop()));
    assert!(short.is_some_and(|why| why != no_program()), "{short:?}");
}

/// **What became of each read and of each fact of the parts**, in every merged unit of the whole
/// steps: printed for whoever judges the rule. Each read of an array is one of three, and their
/// numbers come to all of them.
#[test]
fn what_became_of_reads_and_facts() {
    reads_and_facts::of_whole_steps("Llama", llama_over_ranks().1);
}
