use crate::inputs::shown::{all_shown, shown, Made};
use crate::inputs::{plain, PortNumbers, InputCase, Set};
use crate::judge::stored::Elem;

/// A block that holds two rows is one kernel's, for rows of 14,336: it is asked there.
#[test]
fn each_mistake_of_a_gate_is_refused_and_open_gates_hide_a_lost_one() {
    let unit = |id, words| Made {
        id,
        words,
        ports: vec![(Elem::Bf16, None); 2],
        out: Elem::Bf16,
        largest: None,
    };
    all_shown(
        &unit("coral/gated-silu", vec![14_336, 0]),
        &["first-row-of-a-block"],
    );
    all_shown(&unit("coral/gated-gelu-tanh", vec![21_504, 0]), &[]);
    let shared = unit("coral/gated-sigmoid", vec![1, 2048, 0]);
    let all = all_shown(&shared, &[]);
    assert!(
        !all.refuses("gate-open", "gate-left-out"),
        "an open gate hides it"
    );
    // The same gate in both rows.
    let row = |at| {
        InputCase::one(
            "one-gate-for-all",
            &[],
            vec![
                PortNumbers::Of(vec![1.0]),
                PortNumbers::Of(plain(at, 1, 2048)),
            ],
        )
    };
    let sets = [Set::of(vec![row(0), row(1)])];
    assert!(!shown(&shared, &sets).refuses("one-gate-for-all", "next-rows-gate"));
}
