//! **The operators that the start lets take floats are those of the served libraries that make
//! numbers of their own** (`coral_backend_compiled_fit::operators`). All others hand on what they
//! were given, and a chip that hands on a 16-bit float turns the smallest numbers into 0. The class
//! of an operator is the library's; a start has its name alone.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_compiled_fit::operators::{check_makes_numbers, NAMED};
use coral_graph_ir::plugin::list::IdList;
use coral_graph_ir::plugin::op::{OpClass, OpList};
use coral_op_dense::operators::DenseOperators;
use coral_rewrite_deepseek4::lists::{V4MeshOperators, V4Operators};
use std::collections::BTreeSet;

/// Of the class `Exact`, and yet no copy: they choose among floats and give a whole number.
const CHOOSE: [&str; 3] = [
    "coral/first-largest",
    "coral/choice-of-parts",
    "coral/choice-by-scores",
];

/// Of the class `Rounded`, and yet they give a row of a table as it stands there: the class is that
/// of all operators of their form.
const MOVE: [&str; 2] = ["coral/lookup-back", "coral/lookup-in-block"];

/// Of DeepSeek-V4's list and in no plan of the model for these chips. They make numbers, and a
/// start refuses them until somebody needs one and reads it.
const NOT_ASKED_FOR: [&str; 6] = [
    "coral/attend-block",
    "coral/block-choice",
    "coral/block-choice-part",
    "coral/choice-of-parts",
    "coral/hadamard",
    "coral/rounded-experts",
];

/// The operators of a library, each with its class.
fn all_of<L: IdList + OpList>() -> Vec<(&'static str, OpClass)> {
    let many = L::len_exec().expect("a short list");
    let class = |at| L::class_at_exec(at, &[]).expect("a class");
    (0..many).map(|at| (L::id_at_exec(at), class(at))).collect()
}

#[test]
fn the_names_are_those_of_the_library() {
    let mut all = all_of::<DenseOperators>();
    all.extend(all_of::<V4Operators>());
    all.extend(all_of::<V4MeshOperators>());
    let (mut makes, mut asked) = (BTreeSet::new(), BTreeSet::new());
    for (id, class) in all {
        let own = class != OpClass::Exact && !MOVE.contains(&id) || CHOOSE.contains(&id);
        let own = own && !NOT_ASKED_FOR.contains(&id);
        assert_eq!(check_makes_numbers(id), own, "{id}: {class:?}");
        asked.insert(id);
        if own {
            makes.insert(id);
        }
    }
    // The statement names as many, so it has no name beside those of the libraries.
    assert_eq!(makes.len(), NAMED);
    for id in ["coral/lookup", "coral/anything", "a name of nobody"] {
        assert!(!check_makes_numbers(id), "{id}");
    }
    // Each exception is an operator of a library.
    for id in CHOOSE.iter().chain(&MOVE).chain(&NOT_ASKED_FOR) {
        assert!(asked.contains(id), "{id}");
    }
    println!("{} of {} operators make numbers", makes.len(), asked.len());
}
