//! **Every contract says what it said when its digest was written into the list**: the second third
//! of the H100's, as `pinned.rs` holds those of the other cards.
use coral_test_contract_answers::hold::*;

#[test]
fn every_contract_of_this_third_says_what_its_digest_was_made_of() {
    let HeldPart {
        contracts,
        sizes,
        plans,
        wrong,
    } = hold(FILES[2]);
    println!("{contracts} contracts held, {sizes} sizes, {plans} answers to a plan");
    assert!(
        wrong.is_empty() && contracts > 0 && sizes > 0 && plans > 0,
        "{}\n{PIN}",
        wrong.join("\n")
    );
}
