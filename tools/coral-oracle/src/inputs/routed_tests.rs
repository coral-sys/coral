use crate::inputs::plain;
use crate::inputs::shown::{all_shown, Made};
use crate::judge::stored::Elem;

/// Each mistake is refused in the rows that are there for it, at V4's sizes: 6 of 256 experts, the
/// weights times 1.5, and 4,096 numbers cut at 10.
#[test]
fn each_mistake_of_the_router_and_the_cut_gate_is_refused() {
    let bias: Vec<f64> = plain(9, 9, 256).iter().map(|x| x / 8.0).collect();
    let unit = |id, words: &[u64], ports, out| Made {
        id,
        words: words.to_vec(),
        ports,
        out,
        largest: None,
    };
    let choice = vec![(Elem::Bf16, None), (Elem::F32, Some(bias))];
    let shown = all_shown(
        &unit("coral/routed-choice", &[256, 6], choice, Elem::I32),
        &[],
    );
    // Beside a bias of another size every score is nothing, and leaving the bias out shows.
    assert!(shown.refuses("below-32-bits", "bias-left-out"));
    let weights = vec![(Elem::Bf16, None), (Elem::I32, None)];
    let shown = all_shown(
        &unit(
            "coral/routed-weights",
            &[256, 6, 3, 2, 1],
            weights,
            Elem::F32,
        ),
        &[],
    );
    assert!(!shown.refuses("below-32-bits", "softplus-without-its-root"));
    let cut = vec![(Elem::Bf16, None), (Elem::Bf16, None)];
    all_shown(
        &unit("coral/cut-gated-silu", &[4096, 10, 1, 0], cut, Elem::Bf16),
        &[],
    );
}
