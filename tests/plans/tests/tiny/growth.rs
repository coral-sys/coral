//! The plan builder's work grows with the model and not with its square: a model of many experts
//! has thousands of weights. Counted are the homes that the walks look up or copy and the places
//! that they compare (`Plans::work`), never seconds.
use coral_planner_lm::plan::frame::Home;
use coral_test_plans::tiny::paged::build_layers;

/// The work, and the values that have a home in the first plan, of the model with `layers` layers.
fn counted(layers: i64) -> (u64, u64) {
    let built = build_layers(layers).expect("plans");
    let values = built.plans[0]
        .homes
        .iter()
        .filter(|(_, h, _)| matches!(h, Home::Value(..)))
        .count();
    (built.work, values as u64)
}

#[test]
fn eight_times_the_layers_take_eight_times_the_work() {
    let ((few, small), (many, large)) = (counted(8), counted(64));
    println!(
        "8 layers: {few} looked at, {small} values; 64 layers: {many} looked at, {large} values"
    );
    assert!(
        few > small && large > 7 * small,
        "the work is counted, and the model grows"
    );
    // With the square it would be 64 times.
    assert!(
        many <= 9 * few,
        "{few} looked at with 8 layers, {many} with 64"
    );
}
