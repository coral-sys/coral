//! The digest that names the opened model, on the real Llama 3.1 8B: two of its weight names
//! swapped, which every other check of a deployment accepts, give another digest.
use coral_model_llama31::Llama31;
use coral_plan_devices::model_bytes::{model_bytes, model_digest};
use coral_test_plans::config;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::model;
use std::time::Instant;

#[test]
fn two_swapped_weight_names_give_another_digest() {
    let read = || model(&Llama31, config(EIGHT_B).expect("a configuration")).expect("the model");
    let (m, mut swapped) = (read(), read());
    let start = Instant::now();
    let digest = model_digest(&m);
    let took = start.elapsed();
    println!("digest of {} bytes in {took:?}", model_bytes(&m).len());
    assert_eq!(
        model_digest(&read()),
        digest,
        "the same configuration gives the same digest"
    );

    let j = (1..m.weights.len())
        .find(|&j| m.weights[j].tensors[0].shape == m.weights[0].tensors[0].shape)
        .expect("two weights of one shape");
    let first = std::mem::take(&mut swapped.weights[0].tensors);
    swapped.weights[0].tensors = std::mem::replace(&mut swapped.weights[j].tensors, first);
    assert_ne!(model_digest(&swapped), digest);
}
