//! **Each session of a served plan that nothing stopped has a run that meets the claim's premises,
//! also after it has told its clients tokens, until a page comes back to it from the host's
//! memory** (`session::check_deployment`, a proof behind the yes). Asked of the plans of Llama on
//! one H100 and on one MI210, as a start without options builds them, accepted by the plan verifier
//! with the target's own library. No card opens, and no session either: the yes is about every
//! session of the deployment.
//!
//! Where no plan sends a page back, none ever comes (`sent_back::check_none_sent_back`): so it is
//! on the H100, and on the MI210 in a start with `--host-cache-pages 0`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_device_h100::H100Kernels;
use coral_device_mi210::Mi210Kernels;
use coral_backend_compiled_fit::sent_back::check_none_sent_back;
use coral_plan_ir::data::DeploymentData;
use coral_plan_schema::planned::CopyPages;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::{verify_deployment, VerifiedDeployment};
use coral_server_startup::{Application, OwnHostCache};
use coral_test_plans::libraries::{H100LmLibrary, LmLibrary};
use coral_witness_one_layer::session::{check_deployment, NotShown, Shown};

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "one program asks each part of it")]
mod as_started;

/// What the unit is of which nothing is known.
fn said(d: &DeploymentData, why: NotShown) -> String {
    let NotShown::Unit(q, u) = why else {
        return format!("{why:?}");
    };
    let k = &d.contracts[d.plans[q].units[u].contract.0 as usize];
    let ops: Vec<_> = k
        .body
        .iter()
        .map(|b| &d.policy.ops[b.op as usize].id)
        .collect();
    let launches: Vec<_> = k
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .map(|l| (l.device, l.peer))
        .collect();
    format!(
        "unit {u} of plan {q}: {ops:?}, {} events, launches {launches:?}",
        k.events.len()
    )
}

/// The answer for the target `t`, over the model of `text`, with its library `L`, as a start has
/// it: of which sessions it is, and whether no page ever comes back.
fn asked<L: SessionLibrary>(
    t: &Application,
    text: &str,
    check: impl Fn(&VerifiedDeployment<'_, L>) -> Result<Shown, NotShown>,
) -> Result<(Shown, bool), String> {
    let x = as_started::quick(text).expect("its text");
    let made = as_started::started(t, &x).unwrap_or_else(|e| panic!("{}: {e}", t.name));
    // The start's own copy plans are in already (`as_started::started`).
    let planned = made
        .plans
        .planned(&CopyPages::default())
        .expect("the plans");
    let origins = origins_of(planned.origins);
    let d = deployment_of(planned.deployment);
    let m = model_of(made.model);
    let v = verify_deployment::<L>(&m, &d, &origins)
        .unwrap_or_else(|e| panic!("{}: the plan verifier: {e:?}", t.name));
    let units: usize = d.plans.iter().map(|p| p.units.len()).sum();
    println!("SHOWN {}: {} plans, {units} units", t.name, d.plans.len());
    check(&v)
        .map(|shown| (shown, check_none_sent_back(&d)))
        .map_err(|e| said(&d, e))
}

#[test]
fn llama_on_one_h100() {
    let (t, text) = as_started::TARGETS[4];
    let r = asked::<H100LmLibrary<H100Kernels>>(t, text, check_deployment);
    assert_eq!(r, Ok((Shown::WithAnswers, true)));
}

#[test]
fn llama_on_one_mi210_without_pages_on_the_host() {
    let (t, text) = as_started::TARGETS[0];
    let mut alone = *t;
    alone.config.world.host_cache_pages = OwnHostCache::NONE;
    let r = asked::<LmLibrary<Mi210Kernels>>(&alone, text, check_deployment);
    assert_eq!(r, Ok((Shown::WithAnswers, true)));
}

#[test]
fn llama_on_one_mi210_until_a_page_comes_back() {
    let (t, text) = as_started::TARGETS[0];
    let r = asked::<LmLibrary<Mi210Kernels>>(t, text, check_deployment);
    assert_eq!(r, Ok((Shown::WithAnswers, false)));
}

/// **No plan of a target on compiled programs sends a page back from the host**, of any step size:
/// what the claim over such a device asks of the start (`none_sent_back`).
#[test]
fn no_plan_for_the_tpu_sends_a_page_back() {
    let mut asked = Vec::new();
    for (t, text) in as_started::TARGETS {
        if !t.name.starts_with("tpu") {
            continue;
        }
        let made = as_started::started(t, text).unwrap_or_else(|e| panic!("{}: {e}", t.name));
        let d = deployment_of(made.plans.deployment);
        println!("SENT BACK {}: {} plans", t.name, d.plans.len());
        assert!(check_none_sent_back(&d), "{}", t.name);
        asked.push(t.name);
    }
    as_started::none_left_out("tpu", &asked).expect("each listed target on a TPU is asked");
}
