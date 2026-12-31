//! **What the pages of Gemma's target with pictures leave of a card**: its plans, built as a start
//! builds them, take no more of either card than they may. The target fixes its number of pages:
//! with other pages every plan is another one, to be compared on cards anew. The text's start
//! counts its own.
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::Options;
use coral_test_plans::start::{check_placement, started};
use coral_gemma3_mi210::{kernels, plans_with_pictures, MI210_GEMMA3_PICTURES};
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;

/// The bytes of each card with `more` pages a card beside the target's own number.
fn bytes(p: &Plans, more: i64) -> Result<[u64; 2], String> {
    let load = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .ok_or("no load plan")?;
    // As the start reads it: every parameter of the load plan at its least. The first counts the
    // pages of the store that keeps every step, half of each on a card.
    let mut sizing: Vec<i64> = p.deployment.plans[load]
        .frame
        .params
        .iter()
        .map(|(least, _)| *least)
        .collect();
    sizing[0] += 2 * more;
    let on = |card| check_placement(p, &sizing, card, u64::MAX).map(|m| m.bytes);
    Ok([on(1)?, on(2)?])
}

#[test]
fn the_pages_leave_the_room_that_is_said_here() -> Result<(), String> {
    let target = &MI210_GEMMA3_PICTURES;
    let options = Options::default();
    let limit = target
        .sizing(TWENTY_SEVEN_B.as_bytes(), &options, None)?
        .limit_bytes;
    let p = started(target, plans_with_pictures, TWENTY_SEVEN_B)?.plans;
    let (own, next) = (bytes(&p, 0)?, bytes(&p, 1)?);
    let page = next[0] - own[0];
    let room = (limit as i64 - own[0].max(own[1]) as i64).div_euclid(page as i64);
    println!(
        "{} plans, {own:?} bytes, a page a card {page}, room for {room} more",
        p.plans.len()
    );
    // The pages a card that it leaves, by its own page's words.
    assert_eq!(room, 3_020);
    Ok(())
}

/// The plans for records with a picture are of the text's largest class of requests: a picture's
/// prompt goes in beside every running request.
#[test]
fn a_picture_goes_in_beside_all_active_requests() {
    let catalog = (MI210_GEMMA3_PICTURES.catalog)();
    let most = catalog
        .classes_on(2)
        .unwrap_or_default()
        .iter()
        .map(|c| c.requests)
        .max();
    let places = kernels::with_picture();
    let with = places.classes_on(2).unwrap_or_default();
    assert!(
        !with.is_empty() && with.iter().all(|c| Some(c.requests) == most),
        "{with:?}, {most:?}"
    );
}
