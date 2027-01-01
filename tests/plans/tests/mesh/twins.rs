//! **The plans of the target as a start makes them, the greedy twins among them**: each serving
//! plan has a second one behind it that takes the same batches, and the start takes them all. The
//! other modules ask the plans of one way to choose a token.
use crate::merged::{reads_the_fed_token_by_its_key, takes_the_arrays_beside};
use crate::plans::{at_mesh, model, ClonePlans, Kind, CLASSES};
use crate::Of;
use coral_kernel_tpu::programs::{digest_for, question_of};
use coral_kernel_tpu_declarations::{ChipKind, TpuKernels};
use coral_llama31_tpu::{merged_plans, Form};
use coral_plan_schema::data::{ContractWire, PlanWire};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::checked;
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// The name that these plans have for a copy to the device.
const COPIED: [u8; 32] = [0; 32];

/// As a start makes them.
static SERVED: LazyLock<Plans> = LazyLock::new(|| {
    let program_of = |unit: &_, buffers| digest_for(Kind::target(), &question_of(unit, buffers)?);
    merged_plans::<Of>(&model(), &Of::catalog(), &at_mesh(), &program_of)
        .unwrap_or_else(|e| panic!("no plans: {e}"))
});

/// The serving plans, by their numbers.
fn serving() -> Vec<usize> {
    let of = SERVED.plans.iter().enumerate();
    of.filter(|(_, p)| matches!(p.role, PlanRole::Serving(_)))
        .map(|(q, _)| q)
        .collect()
}

/// **The start's checks take them**: the plan verifier with the declarations of the mesh's own
/// table, what each plan is for, and the memory of the fullest chip with two steps under way.
#[test]
fn a_start_takes_the_plans_with_their_twins() {
    let (first, second) = (CLASSES.len(), usize::from(Of::GREEDY_TWINS) * CLASSES.len());
    let serving = serving();
    assert_eq!(serving.len(), first + second);
    let of = |q: &usize| SERVED.plans[*q].role.clone();
    let roles: Vec<PlanRole> = CLASSES.iter().map(|s| PlanRole::Serving(*s)).collect();
    for set in serving.chunks(first) {
        assert_eq!(set.iter().map(of).collect::<Vec<_>>(), roles);
    }
    let d = &SERVED.deployment;
    println!(
        "TWINS {} plans, {} contracts",
        d.plans.len(),
        d.contracts.len()
    );
    let model = model_of(model().reference.data);
    let origins = origins_of(SERVED.origins.clone());
    let data = checked(d);
    let said = verify_deployment::<LmLibrary<TpuKernels<Kind>>>(&model, &data, &origins);
    println!("TWINS the start's check: {:?}", said.as_ref().err());
    assert!(said.is_ok());
    let target = coral_llama31_tpu::tpu_v6e();
    let mut fixed = (target.card.root.constants)();
    (fixed.copy_digest, fixed.host_copy_digest) = (vec![0; 32], [1; 32]);
    (fixed.host_read_digest, fixed.host_slice_digest) = ([2; 32], [6; 32]);
    let uses = SERVED.uses().unwrap_or_else(|e| panic!("{e}"));
    coral_server_startup::check_uses(d, &uses).unwrap_or_else(|e| panic!("{e}"));
    // The start pairs them by what a step of each may hold, the first of two for any request.
    let holds = coral_server_startup::sizes(&uses);
    for (f, t) in serving[..first].iter().zip(&serving[first..]) {
        assert!(
            holds[*f].is_some() && holds[*f] == holds[*t],
            "plans {f} and {t}"
        );
    }
    let chips = target.card.chips.expect("the mesh is several chips");
    let sizing = [Of::PAGES as i64, 0, 0, 0, Of::REQUESTS as i64];
    for batches in [1, 2] {
        let said = coral_server_startup::check_chips(d, &uses, &sizing, 1, &chips, batches, &fixed);
        println!("TWINS {batches} under way: {said:?}");
        let sum = |l: &String| l.contains("the fullest of 8: ");
        assert!(said.is_ok_and(|l| l.iter().any(sum)), "no sum");
    }
}

/// **A plan that is said to take more requests than it has page lists for is refused**, and one
/// that is said to take more rows: the scheduler goes by that word alone. Planted in each serving
/// plan.
#[test]
fn a_plan_that_is_said_to_take_more_is_refused() {
    let mut planted = 0;
    for q in serving() {
        let mut p = SERVED.clone_plans();
        let PlanRole::Serving(size) = &mut p.plans[q].role else {
            panic!("plan {q} serves");
        };
        let was = *size;
        if was.requests < Of::REQUESTS {
            size.requests = was.requests + 1;
            let why = p.uses().expect_err("more requests than page lists");
            let said = format!(
                "plan {q} is said to take {} requests, and it has room for {}",
                was.requests + 1,
                was.requests
            );
            assert_eq!(why, said);
            planted += 1;
        }
        let mut p = SERVED.clone_plans();
        if let PlanRole::Serving(size) = &mut p.plans[q].role {
            size.tokens += 1;
        }
        let why = p.uses().expect_err("more rows than the plan has");
        assert!(why.ends_with(&format!("room for {}", was.tokens)), "{why}");
        planted += 1;
    }
    println!("TWINS {planted} plans that are said to take more: refused");
    assert!(planted > serving().len());
}

/// **A twin differs from its plan in the unit that chooses the token, and in what the upload of the
/// host's block says of the settings in it**, and what outlives a step lies in the same buffers.
#[test]
fn a_twin_has_another_choice_and_nothing_else() {
    if !Of::GREEDY_TWINS {
        return;
    }
    let (serving, d) = (serving(), &SERVED.deployment);
    let (full, twins) = serving.split_at(CLASSES.len());
    let mut programs = BTreeSet::new();
    for (f, t) in full.iter().zip(twins) {
        let (a, b) = (&d.plans[*f], &d.plans[*t]);
        assert_eq!(a.frame, b.frame, "{:?}", SERVED.plans[*f].role);
        assert_eq!(a.units.len(), b.units.len());
        // A merge gives each merged unit a contract and a kernel's number of its own, so what
        // the contracts say is compared and not where they stand.
        let says = |q: &PlanWire, u: usize| {
            let mut k = d.contracts[q.units[u].contract.0 as usize].clone();
            let launches = k.events.iter_mut().flat_map(|e| &mut e.launches);
            launches.for_each(|l| l.kernel = 0);
            k
        };
        let other: Vec<usize> = (0..a.units.len())
            .filter(|u| says(a, *u) != says(b, *u))
            .collect();
        println!(
            "TWINS {:?}: units {other:?} of {} differ",
            SERVED.plans[*f].role,
            a.units.len()
        );
        // One runs a program: it chooses the token. The other is the upload of the host's block,
        // whose contract hands on what the chooser asks of the settings in it.
        let programs_of = |u: &&usize| {
            let events = &says(a, **u).events;
            let launches = events.iter().flat_map(|e| &e.launches);
            launches.clone().count() > 0 && launches.clone().all(|l| l.digest != COPIED)
        };
        for u in &other {
            let (x, y) = (says(a, *u), says(b, *u));
            let facts = |k: &ContractWire| -> Vec<(usize, usize)> {
                let events = k.events.iter();
                events
                    .map(|e| (e.int_pre.len(), e.int_post.len()))
                    .collect()
            };
            let same_launches = x.events.iter().zip(&y.events).all(|(e, f)| {
                e.launches == f.launches && e.reads == f.reads && e.writes == f.writes
            });
            println!(
                "TWINS   unit {u}: facts asked and left {:?} and {:?}; the same launches, reads and writes: {same_launches}",
                facts(&x),
                facts(&y)
            );
            assert!(programs_of(&u) || same_launches, "unit {u}");
        }
        assert_eq!(other.iter().filter(programs_of).count(), 1);
        // The twin's chooser asks one fact more, that nobody draws, and so it is the second.
        let asks = |q: &PlanWire| -> usize {
            let chooser = other.iter().find(programs_of).expect("one");
            says(q, *chooser)
                .events
                .iter()
                .map(|e| e.int_pre.len())
                .sum()
        };
        assert_eq!(
            asks(b),
            asks(a) + 1,
            "the greedy plan stands behind the other"
        );
        assert!(other.len() <= 2);
        for q in [a, b] {
            for u in &q.units {
                let events = &d.contracts[u.contract.0 as usize].events;
                programs.extend(
                    events
                        .iter()
                        .flat_map(|e| &e.launches)
                        .map(|l| l.digest.clone()),
                );
            }
        }
    }
    println!(
        "TWINS {} digests launched by the {} serving plans",
        programs.len(),
        serving.len()
    );
}

/// **A twin's launch takes the picks and the arrays beside them as its plan's does**, each chip its
/// own: one launch a serving plan, the twins counted.
#[test]
fn each_twin_takes_the_same_arrays_beside_the_picks() {
    if !Of::FED {
        return;
    }
    let of = |q: usize| -> BTreeSet<(u64, u64)> {
        let is =
            |h: &Home| matches!(h, Home::Shared(n) if n == "last_picks" || n.starts_with("beside"));
        let homes = SERVED.plans[q].homes.iter().filter(|(_, h, _)| is(h));
        homes.map(|(rank, _, b)| (*rank, b.0)).collect()
    };
    let serving = serving();
    assert_eq!(of(serving[0]).len(), 8);
    for q in &serving {
        assert_eq!(of(*q), of(serving[0]), "plan {q}");
    }
    assert_eq!(takes_the_arrays_beside(&SERVED), Ok(serving.len()));
    assert_eq!(reads_the_fed_token_by_its_key(&SERVED), Ok(serving.len()));
}
