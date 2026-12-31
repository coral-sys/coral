//! `OneByOne` is made from the one list of words that describes it, the empty one. The contract of
//! `of_words` says only what a rule that it gives was made from, so one that refuses every list
//! would verify too: it serves nothing wrong, and nothing at all.
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_skeleton::chain::OneByOne;

#[test]
fn the_empty_list_makes_the_rule_and_no_other_does() {
    let made = |w: &[u64]| <OneByOne as DecodeSpec<()>>::of_words(w).is_some();
    assert!(made(&[]), "the rule's own words");
    assert!(
        !made(&[0]) && !made(&[1, 2]),
        "words that the rule does not have"
    );
}
