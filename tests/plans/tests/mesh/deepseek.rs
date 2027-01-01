//! **DeepSeek-V2-Lite over eight ranks**: what a start says of the plans, each split asked of the
//! law by itself, the plans with a whole step merged into one program, what such a program takes
//! and gives, and the bytes on each chip.
use crate::deepseek_plans::{at_mesh, model, plans, with_twins, MAX_PAGES, PAGE_ROWS, RANKS};
use crate::plans::ClonePlans;
use coral_deepseek2_tpu::{made_once, over_ranks, whole_steps, STEP_SIZES};
use coral_graph_ir::plugin::law::LawSpec;
use coral_kernel_tpu::catalog::{catalog_dealt, faults_dealt, head_choice_v6e, HeadChoice};
use coral_kernel_tpu::pools::dealt::REQUESTS;
use coral_kernel_tpu::programs::{digest_for, question_of, V6E};
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_model_deepseek2::graph::own;
use coral_plan_devices::declared::{no_program, DeclarationCheck, DeclaredVerdict};
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::origin::JoinOriginWire;
use coral_plan_schema::token_step::TokenModel;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_planner_lm::merge::{merge, Merging};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::halves::uncovered;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_planner_lm::twins::without;
use coral_server_startup::{check_uses, sizes};
use coral_tcb::digest::sha256;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::checked;
use coral_test_plans::start::check_placement;
use coral_test_plans::{Law, Ops};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;
use std::time::Instant;

type Mesh = LmLibrary<TpuKernels<V6e>>;

/// The model and its plans over the ranks, a unit an operator, built once.
pub static PLANS: LazyLock<(TokenModel, Plans)> = LazyLock::new(|| {
    let m = model();
    let p = plans(&m);
    (m, p)
});

/// They and their greedy twins with every step merged as far as it joins. A unit without a program
/// of the mesh's table has the digest of the question by which the table is asked.
pub static WHOLE: LazyLock<Plans> = LazyLock::new(|| {
    let program = |join: &JoinOriginWire, buffers| {
        let asked = question_of(join, buffers)?;
        Some(digest_for(V6E, &asked).unwrap_or_else(|| sha256(asked.as_bytes())))
    };
    whole_steps(with_twins(&PLANS.0), &program).unwrap_or_else(|e| panic!("{e:?}"))
});

/// The plans of steps, with their rows.
fn steps(p: &Plans) -> Vec<(usize, u64)> {
    let of = |(q, role): (usize, &PlanRole)| match role {
        PlanRole::Serving(size) => Some((q, size.tokens)),
        _ => None,
    };
    let roles = p.plans.iter().map(|o| &o.role).enumerate();
    roles.filter_map(of).collect()
}

/// How many nodes of the certificate each operator has for which `is` holds.
fn nodes_by_operator(is: impl Fn(&RewriteWire) -> bool) -> BTreeMap<&'static str, usize> {
    let g = &PLANS.0.graph;
    let mut all: BTreeMap<&str, usize> = BTreeMap::new();
    for (n, _) in PLANS
        .1
        .deployment
        .cert
        .iter()
        .enumerate()
        .filter(|(_, r)| is(r))
    {
        *all.entry(&g.ops[g.nodes[n].op].id).or_default() += 1;
    }
    all
}

#[test]
fn every_step_has_a_program() {
    assert_eq!(faults_dealt(), Vec::<String>::new());
    let m = model();
    let whole = made_once(&m.graph);
    for choice in [HeadChoice::Sampled, HeadChoice::Greedy] {
        let other = |e: &_| head_choice_v6e(e).is_some_and(|c| c != choice);
        let catalog = without(&catalog_dealt(), other);
        let lacking = uncovered(&m, &over_ranks(&whole), &catalog, &at_mesh());
        let lacking = lacking.unwrap_or_else(|e| panic!("no walk: {e:?}"));
        for (size, why) in lacking.iter().take(12) {
            let why = format!("{why:?}");
            eprintln!("LACKS {choice:?}, {} rows: {why:.900}", size.tokens);
        }
        assert_eq!(lacking.len(), 0, "{choice:?}");
    }
}

#[test]
fn what_the_ranks_share_and_what_each_has_whole() {
    let (m, p) = &*PLANS;
    let copied = nodes_by_operator(|r| matches!(r, RewriteWire::Replicate { .. }));
    let cut = nodes_by_operator(|r| matches!(r, RewriteWire::Partition { .. }));
    for (q, rows) in steps(p) {
        let units = p.deployment.plans[q].units.len();
        eprintln!("DEEPSEEK a step of {rows} rows: {units} units");
    }
    let (n, of) = (copied.values().sum::<usize>(), m.graph.nodes.len());
    eprintln!("DEEPSEEK {n} nodes of {of} in eight copies: {copied:?}");
    let n = cut.values().sum::<usize>();
    eprintln!("DEEPSEEK {n} nodes cut: {cut:?}");
    // What is not cut is made once: the attention is, and no rank has a copy of anything.
    assert_eq!(copied, BTreeMap::new());
    assert_eq!(cut.get(own::ATTEND_LATENT), None);
    assert_eq!(cut.get(own::ROTATE_PAIRS), None);
    // One store, whose pages lie in a part on each chip.
    let parts: Vec<u64> = p.stores.iter().map(|s| s.parts).collect();
    assert_eq!(parts, [RANKS as u64]);
}

/// **Each split of the certificate, asked of the law by itself**: the plan verifier stops at the
/// first that it refuses, and this names all.
#[test]
fn the_law_takes_every_split() {
    let d = checked(&PLANS.1.deployment);
    let g = &PLANS.0.graph;
    let mut refused: BTreeMap<(&str, &'static str), usize> = BTreeMap::new();
    for u in &d.reference_graph.parts {
        if let Err(why) = <Law as LawSpec<Ops>>::check_part(&d.policy.ops, &[], u) {
            let cut = |n: &usize| {
                g.nodes[*n].op as u64 == u.op
                    && matches!(PLANS.1.deployment.cert[*n], RewriteWire::Partition { .. })
            };
            let nodes = (0..g.nodes.len()).filter(cut).count();
            let id = d.policy.ops[u.op as usize].id.as_str();
            *refused.entry((id, why)).or_default() += nodes;
        }
    }
    let rows = d.reference_graph.parts.len();
    eprintln!("LAW asked of {rows} rows; nodes refused: {refused:?}");
    assert!(rows > 0);
    assert_eq!(refused, BTreeMap::new());
}

#[test]
fn a_start_accepts_the_plans() {
    let (m, p) = &*PLANS;
    let d = checked(&p.deployment);
    let model = model_of(m.reference.data.clone());
    let began = Instant::now();
    let said = verify_deployment::<Mesh>(&model, &d, &origins_of(p.origins.clone())).err();
    eprintln!(
        "VERIFIER of a unit an operator: {said:?}, {:?}",
        began.elapsed()
    );
    assert_eq!(said, None);
}

/// **A whole step**: the plan verifier takes the merged plans, and each merged unit is the join of
/// its parts, each a declared contract. Such a unit lacks its program alone. Printed: where a unit
/// begins anew, and why.
#[test]
fn a_start_takes_whole_steps_but_for_their_programs() {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let old = &PLANS.1.deployment;
    let m = merge(PLANS.1.clone_plans(), &|_| Merging::WholeStep, &one);
    let m = m.unwrap_or_else(|e| panic!("{e:?}"));
    for (q, rows) in steps(&PLANS.1) {
        let told: Vec<String> = m.how[q]
            .cuts
            .iter()
            .map(|(u, why)| {
                let c = &old.contracts[old.plans[q].units[*u].contract.0 as usize];
                let ops: BTreeSet<&str> = c
                    .body
                    .iter()
                    .map(|b| old.policy.ops[b.op as usize].id.as_str())
                    .collect();
                format!("unit {u} of {ops:?}: {why:?}")
            })
            .collect();
        eprintln!("WHOLE a step of {rows} rows begins anew at {told:?}");
    }
    let p = &*WHOLE;
    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let model = model_of(PLANS.0.reference.data.clone());
    let began = Instant::now();
    let said = verify_plan::<Mesh>(&model, &d).err();
    eprintln!("VERIFIER of whole steps: {said:?}, {:?}", began.elapsed());
    let check = DeclarationCheck::<Mesh>::of(&d, &origins);
    let mut verdicts: BTreeMap<(bool, String), usize> = BTreeMap::new();
    let mut asked = BTreeSet::new();
    for (q, plan) in p.deployment.plans.iter().enumerate() {
        for c in plan.units.iter().map(|u| u.contract.0) {
            if asked.insert(c) {
                let origin = p.origins[c as usize].as_ref();
                let merged = origin.is_some_and(|o| o.join.is_some());
                let said = check.contract_verdict(PlanIx(q as u64), ContractIx(c));
                *verdicts.entry((merged, format!("{said:?}"))).or_default() += 1;
            }
        }
    }
    eprintln!("WHOLE verdicts by merged or not: {verdicts:?}");
    assert_eq!(said, None);
    let lacks = format!("{:?}", DeclaredVerdict::Lacks(no_program()));
    let right = |merged: bool, said: &str| {
        said == "Declared" || said == if merged { &lacks } else { "NeedsNone" }
    };
    assert!(verdicts.keys().all(|(merged, said)| right(*merged, said)));
    assert!(verdicts.keys().any(|(merged, _)| *merged));
}

/// **The plans as a start makes them**, for each size one for any request and behind all of these
/// one for steps in which nobody draws: what each is for fits it, a plan and its twin hold the same
/// batches, and they differ in the unit that chooses the token and in no other.
#[test]
fn a_start_takes_the_plans_with_their_twins() {
    let (p, d) = (&*WHOLE, &WHOLE.deployment);
    let of = |q: &usize| p.plans[*q].role.clone();
    let serving: Vec<usize> = steps(p).into_iter().map(|(q, _)| q).collect();
    let roles: Vec<PlanRole> = STEP_SIZES.iter().map(|s| PlanRole::Serving(*s)).collect();
    let (full, twins) = serving.split_at(STEP_SIZES.len());
    for set in [full, twins] {
        assert_eq!(set.iter().map(of).collect::<Vec<_>>(), roles);
    }
    let uses = p.uses().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(check_uses(d, &uses), Ok(()));
    // The start pairs them by what a step of each may hold, the first of two for any request.
    let holds = sizes(&uses);
    let of_text = |q: usize, u: usize| {
        let c = d.plans[q].units[u].contract.0 as usize;
        // A unit of one kernel has its declaration's name, a merged one its question.
        p.origins[c].as_ref().map(|o| match &o.join {
            Some(j) => question_of(j, d.plans[q].frame.buffers.len() as u64),
            None => Some(o.name.clone()),
        })
    };
    for (f, t) in full.iter().zip(twins) {
        assert!(holds[*f].is_some() && holds[*f] == holds[*t], "{f} and {t}");
        assert_eq!(d.plans[*f].frame, d.plans[*t].frame);
        let units = d.plans[*f].units.len();
        assert_eq!(units, d.plans[*t].units.len());
        let other = (0..units).filter(|u| of_text(*f, *u) != of_text(*t, *u));
        let other: Vec<usize> = other.collect();
        eprintln!(
            "TWINS {:?}: programs {other:?} of {units} units differ",
            of(f)
        );
        assert_eq!(other.len(), 1);
    }
}

/// **A plan that is said to take more requests than it has page lists for is refused**, and one
/// that is said to take more rows: the scheduler goes by that word alone. Planted in each plan of
/// steps, the twins too.
#[test]
fn a_plan_that_is_said_to_take_more_is_refused() {
    let mut planted = 0;
    let of = steps(&WHOLE);
    let said_of = |q: usize, change: fn(&mut BatchBucketWire)| {
        let mut p = WHOLE.clone_plans();
        let PlanRole::Serving(size) = &mut p.plans[q].role else {
            panic!("plan {q} serves");
        };
        let was = *size;
        change(size);
        (was, p.uses().err())
    };
    for (q, _) in &of {
        let (was, why) = said_of(*q, |s| s.requests += 1);
        if was.requests < REQUESTS as u64 {
            let (more, room) = (was.requests + 1, was.requests);
            let said =
                format!("plan {q} is said to take {more} requests, and it has room for {room}");
            assert_eq!(why, Some(said));
            planted += 1;
        }
        let (was, why) = said_of(*q, |s| s.tokens += 1);
        let why = why.expect("more rows than the plan has");
        assert!(why.ends_with(&format!("room for {}", was.tokens)), "{why}");
        planted += 1;
    }
    eprintln!("TWINS {planted} plans that are said to take more: refused");
    assert!(planted > of.len());
}

/// **The twin's head asks that nobody draws**: one fact more than the sampler, and without any one
/// of what it asks the mesh's own table does not know the contract.
#[test]
fn a_greedy_head_that_asks_less_is_not_declared() {
    let p = with_twins(&PLANS.0);
    let serving: Vec<usize> = steps(&p).into_iter().map(|(q, _)| q).collect();
    let (full, twins) = serving.split_at(STEP_SIZES.len());
    let units = |q: usize| p.deployment.plans[q].units.iter().map(|u| u.contract);
    let asks = |c: ContractIxWire| -> usize {
        let events = p.deployment.contracts[c.0 as usize].events.iter();
        events.map(|e| e.int_pre.len()).sum()
    };
    let is_head = |c: &ContractIxWire| {
        let origin = p.origins[c.0 as usize].as_ref();
        origin.is_some_and(|o| o.name.contains("head_greedy"))
    };
    let mut planted = 0;
    for (f, t) in full.iter().zip(twins) {
        let (at, head) = units(*t)
            .enumerate()
            .find(|(_, c)| is_head(c))
            .expect("a greedy head");
        let sampler = units(*f).nth(at).expect("the sampler in its place");
        assert_eq!(asks(head), asks(sampler) + 1, "plan {t}");
        assert!(!units(*f).any(|c| is_head(&c)), "plan {f} is for anyone");
    }
    // Each size has its own contract; one of them loses one fact after the other.
    let (q, head) = (twins[0], units(twins[0]).find(is_head).expect("its head"));
    let origins = origins_of(p.origins.clone());
    let verdict = |d: &DeploymentWire| {
        let d = checked(d);
        let check = DeclarationCheck::<Mesh>::of(&d, &origins);
        check.contract_verdict(PlanIx(q as u64), ContractIx(head.0))
    };
    let good = format!("{:?}", verdict(&p.deployment));
    assert_eq!(good, "Declared");
    for fact in 0..asks(head) {
        let mut wrong = p.deployment.clone();
        let events = &mut wrong.contracts[head.0 as usize].events;
        assert_eq!(events.len(), 1);
        events[0].int_pre.remove(fact);
        let said = format!("{:?}", verdict(&wrong));
        eprintln!("GREEDY without fact {fact}: {said:.200}");
        assert_ne!(said, good, "fact {fact}");
        planted += 1;
    }
    assert!(planted > 1);
}

/// The buffers that the views name for numbers.
fn named<'a>(views: impl Iterator<Item = &'a ViewWire>) -> BTreeSet<u64> {
    let cells = views.flat_map(|v| v.cells.iter().chain(&v.write_units));
    cells.map(|c| c.buffer.0).collect()
}

#[test]
fn how_much_a_whole_step_takes_and_gives() {
    let p = &*WHOLE;
    let d = &p.deployment;
    for (q, rows) in steps(p) {
        let pools: BTreeSet<u64> = p.plans[q]
            .homes
            .iter()
            .filter(|h| matches!(h.1, Home::Pool(_)))
            .map(|h| h.2 .0)
            .collect();
        assert_eq!(pools.len(), 27);
        for (u, unit) in d.plans[q].units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            let k = &d.contracts[c];
            let join = p.origins[c].as_ref().and_then(|o| o.join.as_ref());
            let Some(join) = join else { continue };
            let l = &k.events[0].launches[0];
            let written = named(k.events[0].writes.iter());
            let kept = written.intersection(&pools).count();
            let given = |a: &&ArgWire| matches!(a, ArgWire::Ptr { buffer, .. } if written.contains(&buffer.0) && !pools.contains(&buffer.0));
            let new = l.args.iter().filter(given).count();
            // A pool has a pointer for each chip's part, and each part is an array of its own.
            let parts = l
                .args
                .iter()
                .filter(|a| matches!(a, ArgWire::Ptr { buffer, .. } if pools.contains(&buffer.0)));
            let parts = parts.count();
            assert_eq!(parts, 27 * RANKS, "each chip has a part of each pool");
            let args = k.body.iter().flat_map(|b| &b.args);
            let on = args
                .filter(|x| matches!(x, OperandWire::Extended { .. }))
                .count();
            eprintln!(
                "LAUNCH {rows} rows, unit {u}: takes {} arrays, {parts} of them for good, the parts of {kept} pools; gives {}, {new} new; {} nodes of {} kernels; {on} ports go on",
                l.args.len() - new,
                new + parts,
                k.body.len(),
                join.parts.len()
            );
        }
        let units = d.plans[q].units.len();
        eprintln!("WHOLE a step of {rows} rows: {units} units, host's and copies among them");
    }
}

/// The bytes of a tile at the largest size of each parameter.
fn tile(frame: &FrameWire, l: &LinearWire) -> i64 {
    let of_params = l.terms.iter().map(|(k, v)| match v {
        VarWire::Param(n) => k * frame.params[n.0 as usize].1,
        _ => panic!("a tile of {l:?}"),
    });
    l.constant + of_params.sum::<i64>()
}

/// The device's memory that a plan sets aside, whichever rank's: the bytes that grow with the
/// pages, and how many allocations no buffer names.
fn set_aside(frame: &FrameWire) -> (i64, usize) {
    let named: BTreeSet<u64> = frame.buffers.iter().map(|b| b.alloc).collect();
    let on_the_mesh = (0..).zip(&frame.allocs).filter(|(_, a)| a.device == 1);
    let idle = on_the_mesh.filter(|(n, _)| !named.contains(n)).count();
    let tiles = frame.allocs.iter().flat_map(|a| &a.tiles);
    let grows = tiles.filter(|l| !l.terms.is_empty());
    (grows.map(|l| tile(frame, l)).sum(), idle)
}

/// The bytes of the weights and of the pools on each chip, in the plan of the largest step: of a
/// cut weight the rank's own part, every whole weight on each chip, and an eighth of each pool. The
/// memory that the plan sets aside for all ranks together is that and no more, but that it has a
/// whole weight once and each chip has one.
#[test]
fn the_bytes_of_each_chip() {
    let p = &PLANS.1;
    let (q, _) = *steps(p).last().expect("a step");
    let frame = &p.deployment.plans[q].frame;
    let bytes = |b: BufferIxWire| -> i64 {
        let of = &frame.buffers[b.0 as usize];
        let tiles = &frame.allocs[of.alloc as usize].tiles;
        let own = &tiles[of.first as usize..(of.first + of.count) as usize];
        own.iter().map(|l| tile(frame, l)).sum()
    };
    let weight = |n: u64| {
        let g = &PLANS.0.graph;
        g.ops[g.nodes[n as usize].op].kind == coral_plan_schema::graph::Kind::Weight
    };
    let mut chips = vec![0i64; RANKS];
    let (mut once, mut pools) = (0i64, 0i64);
    let mut seen = BTreeSet::new();
    for (rank, home, b) in &p.plans[q].homes {
        if !seen.insert(b.0) {
            continue;
        }
        let chip = &mut chips[*rank as usize];
        match home {
            Home::Pool(_) => pools += bytes(*b),
            Home::Value(n, 0) | Home::ByInput(n, 0) if weight(*n) => once += bytes(*b),
            Home::Value(n, _) | Home::ByInput(n, _) if weight(*n) => *chip += bytes(*b),
            _ => {}
        }
    }
    assert_eq!(once as u64, WHOLE_WEIGHTS);
    eprintln!("CHIPS weights of each, bytes: {once} whole and {chips:?}; all pools: {pools}");
    // What is set aside for all ranks is what the chips hold.
    for (q, _) in steps(p) {
        assert_eq!(
            set_aside(&p.deployment.plans[q].frame),
            (pools, 0),
            "plan {q}"
        );
    }
    // Planted: a second rank has a pool too, which nothing names.
    let mut twice = frame.clone();
    twice.allocs.push(twice.allocs[0].clone());
    assert_eq!(set_aside(&twice), (pools + pools / 27, 1));
    // The pages, each its positions of 640 numbers of 16 bits, a pool a layer.
    assert_eq!(pools, 27 * (MAX_PAGES * PAGE_ROWS) as i64 * 640 * 2);
    // From the shapes, in bytes of 16 bits a number: whole on each chip the norms, all that the
    // attention reads, the product of its output, and the embedding; all else in eight.
    let (hidden, vocab) = (2_048, 102_400);
    let gated = |inner: i64| 3 * inner * hidden;
    let heads = 16 * (128 + 64) * hidden + 16 * (128 + 128) * 512 + hidden * 16 * 128;
    let whole = 2 * hidden + 512 + 576 * hidden + heads;
    let experts = 64 * hidden + 64 * gated(1_408) + gated(2_816);
    let layers = 27 * whole + (gated(10_944) + 26 * experts) / 8;
    let numbers = vocab * hidden + layers + hidden + vocab * hidden / 8;
    // The table of the angles, 32 cosines and 32 sines of each position, is of 32 bits.
    let want = 2 * numbers + 4 * 131_072 * 64;
    assert!(
        chips.iter().all(|c| once + c == want),
        "{want} of the shapes"
    );
}

/// **What a start counts before the plan verifier is asked**: what the builder says of its plans
/// fits them, the bytes of a page among it. The early sum of the device's memory has a whole weight
/// once, though each chip has one, so the seven others are added here.
#[test]
fn a_start_counts_the_pool_once() {
    let p = &PLANS.1;
    let said = p.uses().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(check_uses(&p.deployment, &said), Ok(()));
    let page = 27 * PAGE_ROWS * 640 * 2;
    assert_eq!((said.stores.len(), said.stores[0].unit_bytes), (1, page));
    let sizing = [MAX_PAGES as i64, 0, 0, 0, REQUESTS as i64];
    let held = check_placement(p, &sizing, 1, u64::MAX).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("START {}: {} bytes", held.report[0], held.bytes);
    // A pool for each rank would be seven times the pages more.
    let (pages, room) = (page * MAX_PAGES, 33_546_039_296 * RANKS as u64);
    assert!(held.bytes > pages && held.bytes + 7 * WHOLE_WEIGHTS < room);
}

/// The bytes of the weights that each chip has whole.
const WHOLE_WEIGHTS: u64 = 1_196_416_000;
