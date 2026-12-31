//! **The plan of a picture's encoder on two pretend GPUs**: an encoder of two layers of the 27B's
//! widths beside the small Gemma 3 of `support/two_gpus`. The encoder's contracts are the card's,
//! their files stand-ins, and the words of the served step rule name the kind of value that a
//! picture is.
//!
//! The plan passes `verify_deployment` with that rule; its devices, files, pins and memory open
//! with those of the text's plans; and its events go through the engine runner in the plan's order:
//! each GPU gets the plan's own launches and the picture's bytes once. Nothing here is about a
//! kernel: none runs, and the weights are not loaded.
//!
//! **No session opens it here**: no step of this text reads its rows, and what makes a value is
//! told by who reads it. The last test holds that startup names the plan. A text that reads the
//! rows is opened in `tests/plans/tests/gemma3_picture_plan/opened.rs`.
#![cfg(coral_fake_driver)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a test: it fails loudly"
)]
use coral_fake_driver::all_without_loader_variables;
use coral_ffi_fakes::recorder::{take_calls, Call};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeploymentData;
use two_gpus::alone::run_alone;
use two_gpus::run::{How, Run};
use std::sync::{Mutex, PoisonError};
use two_gpus::{small_gemma_with_pictures, Small, GPUS};

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

/// The bytes of a picture: 3 x 896 x 896.
const PIXELS: usize = 2_408_448;

/// The fakes' record is the process's, so the tests that run a plan take turns.
static TURN: Mutex<()> = Mutex::new(());

/// The launches of plan `p` on GPU row `row`, each by how many arguments it has, in the plan's
/// order.
fn launches(d: &DeploymentData, p: usize, row: u64) -> Vec<usize> {
    let contracts = d.plans[p]
        .units
        .iter()
        .map(|u| &d.contracts[usize::try_from(u.contract.0).expect("a number")]);
    let all = contracts.flat_map(|c| &c.events).flat_map(|e| &e.launches);
    all.filter(|l| l.device == row && l.peer.is_none())
        .map(|l| l.args.len())
        .collect()
}

/// The number and the leaf of the encoder's plan.
fn encoder(small: &Small) -> (usize, Home) {
    let plans = &small.plans().plans;
    let p = plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Value(_)))
        .expect("the encoder's plan");
    let leaf = plans[p]
        .staged
        .iter()
        .find(|(_, h, _, _)| matches!(h, Home::Value(..)))
        .expect("the picture's leaf");
    (p, leaf.1.clone())
}

/// The bytes of a picture's leaf, and where its rows begin for the attention and how many it has.
fn given(leaf: &Home, picture: &[u8], what: impl Fn(&[(Home, &[u8])])) {
    let [first, many] = [0i32, 4_096].map(i32::to_le_bytes);
    let table = |name: &str| Home::Shared(name.into());
    what(&[
        (leaf.clone(), picture),
        (table("first"), &first),
        (table("many"), &many),
    ]);
}

/// GPU 0 makes the patches for both, and then each computes its half. The launches, products and
/// exchanges that they got are as many as the plan's, and each GPU got the picture once.
#[test]
fn a_picture_is_encoded_on_both_gpus() {
    if !all_without_loader_variables("a_picture_is_encoded_on_both_gpus")
        .unwrap_or_else(|e| panic!("{e}"))
    {
        return;
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let small = small_gemma_with_pictures().unwrap_or_else(|e| panic!("{e}"));
    let (p, leaf) = encoder(&small);
    given(&leaf, &vec![7; PIXELS], |given| {
        let _before = take_calls();
        let events = run_alone(&small, p, given).unwrap_or_else(|e| panic!("{e}"));
        let calls = take_calls();
        let count = |is: fn(&Call) -> bool| calls.iter().filter(|c| is(c)).count();
        let (launched, products) = (
            count(|c| matches!(c, Call::Launch { .. })),
            count(|c| matches!(c, Call::Matmul(_))),
        );
        let exchanged = count(|c| matches!(c, Call::Coll(_)));
        let copied: Vec<usize> = calls
            .iter()
            .filter_map(|c| {
                if let Call::Copy { len, .. } = c {
                    Some(*len)
                } else {
                    None
                }
            })
            .collect();
        let planned = GPUS.map(|row| launches(small.data(), p, row));
        println!("{events} events: {launched} launches, {products} products, {exchanged} sides of an exchange, copies of {copied:?} bytes");
        println!("planned a GPU, by their arguments: {planned:?}");
        assert_eq!(
            planned[0].split_first(),
            Some((&5, &planned[1][..])),
            "GPU 0 makes the patches, and then both do the same"
        );
        assert_eq!(
            launched + products + exchanged,
            planned.iter().map(Vec::len).sum::<usize>()
        );
        // Of a layer q, k, v, the output and the two of the feed-forward half; at the ends the
        // patches' and the projector's.
        assert_eq!(products, 2 * (2 * 6 + 2));
        // Each GPU gives its part of the patches, of the norm before each layer's attention and of
        // the last norm.
        assert_eq!(exchanged, 2 * 4);
        assert_eq!(
            copied.iter().filter(|len| **len >= PIXELS).count(),
            2,
            "the picture goes to each GPU once"
        );
    });
}

/// Planted: the last launch names a code that no file has. The plan verifier does not see it, and
/// the run stops at that event.
#[test]
fn a_launch_of_unknown_code_stops_the_plan() {
    if !all_without_loader_variables("a_launch_of_unknown_code_stops_the_plan")
        .unwrap_or_else(|e| panic!("{e}"))
    {
        return;
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let small = small_gemma_with_pictures().unwrap_or_else(|e| panic!("{e}"));
    let (p, leaf) = encoder(&small);
    let small = small.changed(|d, _| {
        let last = d.plans[p].units.last().expect("a unit").contract.0;
        let last = &mut d.contracts[usize::try_from(last).expect("a number")];
        last.events[0].launches[0].digest[0] ^= 1;
    });
    let small = small.unwrap_or_else(|e| panic!("{e}"));
    given(&leaf, &vec![7; PIXELS], |given| {
        let why = run_alone(&small, p, given).expect_err("it runs");
        println!("{why}");
        assert!(why.starts_with("event "), "{why}");
    });
}

/// **Startup refuses it by its place beside a text that does not read it**: nobody reads what it
/// makes.
#[test]
fn no_session_opens_it_beside_a_text_that_does_not_read_it() {
    if !all_without_loader_variables("no_session_opens_it_beside_a_text_that_does_not_read_it")
        .unwrap_or_else(|e| panic!("{e}"))
    {
        return;
    }
    let small = small_gemma_with_pictures().unwrap_or_else(|e| panic!("{e}"));
    small
        .verified()
        .unwrap_or_else(|e| panic!("the plan verifier takes it: {e}"));
    let why = Run::open(&small, How::Eager).err().expect("it opens");
    println!("{why}");
    let at = encoder(&small).0;
    assert!(why.starts_with("verified startup: "), "{why}");
    assert!(
        [" ", ","]
            .iter()
            .any(|end| why.contains(&format!("plan: {at}{end}"))),
        "{why}"
    );
}
