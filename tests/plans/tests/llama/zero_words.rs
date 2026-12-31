//! **Every word that a contract of the Llama 3.1 8B plans holds at 0 is held from below too**
//! (`support/zero_words.rs`), on one and on two MI210s and on one H100; and of Gemma 3 27B's plans
//! on two MI210s. `tests/zero_words.rs` asks it of the small models' plans, and holds the planted
//! contracts.
use crate::floors::in_plans;
use crate::plans;
use coral_test_plans::gemma3_27b::whole;
use coral_test_plans::h100;
use coral_test_plans::llama::EIGHT_B;

#[test]
fn every_word_held_at_zero_has_a_lower_bound() -> Result<(), String> {
    let on_h100 = h100::plans_of(EIGHT_B, &(coral_llama31_h100::H100.catalog)(), h100::PAGES)?;
    let of_llama = [
        ("one MI210", plans(1)?),
        ("two MI210s", plans(2)?),
        ("one H100", &on_h100),
    ];
    let all = of_llama.map(|(name, p)| (name, &p.deployment));
    for (name, d) in all
        .into_iter()
        .chain([("Gemma 3 27B on two MI210s", &whole()?.deployment)])
    {
        let (asked, open) = in_plans(d).map_err(|e| format!("{name}: {e}"))?;
        println!("{name}: {asked} contracts");
        assert!(asked > 0, "{name}: no contract was asked");
        assert_eq!(open, Vec::<String>::new(), "{name}");
    }
    Ok(())
}
