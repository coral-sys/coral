//! **How large a scaled attention score `q.k / sqrt(168)` of the pinned Gemma 3 27B can get, for
//! any prompt**: at most 1,872. An attention kernel adds a score in 32 bits, so a very large one is
//! off by more than the kernel's bound allows.
//!
//! Each head's query and key is normalized by itself, so its 2-norm is at most `sqrt(128)`,
//! whatever the layers before it gave. Then come the scale `1 + w` and the rotation. What each of
//! the two operators may store beside its exact result is what the rule allows that its kernels are
//! tested by ([`Allowed`]). The weights' sizes are the committed table's
//! ([`weights`](super::weights)), which a scan holds to the pinned checkpoint.
//!
//! The bound is of `sum |q_i k_i| / sqrt(168)`, which no score and no partial sum of one exceeds.
//! It rests on the two rotary tables' elements being those of a rotation to half a bf16 step, as
//! the premise ROPE-T says of Llama's table, and on finite hidden values. It says nothing of
//! another checkpoint.
use super::pinned::Allowed;
use super::weights::{model, stored, Sizes, Table};
use coral_model_gemma3::config::Gemma3Config;

/// Each layer's queries' and its keys' norm.
fn layers(c: &Gemma3Config, t: &Table) -> Result<Vec<[Sizes; 2]>, String> {
    let norm = |l: u64, of: &str| {
        let name = format!("{}model.layers.{l}.self_attn.{of}_norm.weight", c.prefix);
        t.get(&name).copied().ok_or(format!("{name} has no entry"))
    };
    (0..c.layers)
        .map(|l| Ok([norm(l, "q")?, norm(l, "k")?]))
        .collect()
}

/// The norm's and the rotation's.
fn allowed() -> [Allowed; 2] {
    ["coral/rms-norm-plus-one", "coral/rotate"].map(|id| Allowed::by_rule(id, &[]))
}

/// **The largest scaled score**, with its layer.
fn largest_score(
    c: &Gemma3Config,
    layers: &[[Sizes; 2]],
    [norm, turn]: [Allowed; 2],
) -> (f64, usize) {
    let root = (c.head_dim as f64).sqrt();
    // The norm's row is one head. Its exact 2-norm is at most `most`, and so is its largest
    // element, whose share of the error may lie on every element.
    let turned = |e: Sizes| {
        let most = root * e.scale();
        ((1.0 + norm.own) * most + root * norm.row * most) * turn.rotation_growth_bound()
    };
    let mut top = (0.0, 0);
    for (layer, [q, k]) in layers.iter().enumerate() {
        let score = turned(*q) * turned(*k) / (c.query_pre_attn_scalar as f64).sqrt();
        if score.is_nan() || score > top.0 {
            top = (score, layer);
        }
    }
    top
}

/// **No prompt gives this model a scaled score above 1,872.** Exact operators and rotary tables
/// would leave it at 1,627.
#[test]
fn no_prompt_gives_a_very_large_attention_score() -> Result<(), String> {
    let c = model()?;
    assert_eq!(
        (c.head_dim, c.query_pre_attn_scalar, c.layers),
        (128, 168, 62)
    );
    let layers = layers(&c, &stored(&c)?)?;
    let (score, layer) = largest_score(&c, &layers, allowed());
    println!("the largest scaled score: {score:.2}, in layer {layer}");
    assert_eq!((score.ceil(), layer), (1_872.0, 36));
    let (exact, _) = largest_score(&c, &layers, [Allowed::default(); 2]);
    // Two rotations by tables that are half a step off.
    let by_hand = 128.0 * 15.875 * 10.375 / 168f64.sqrt();
    assert!(
        (exact - by_hand * (1.0 + 0.5f64.powi(8)).powi(2)).abs() < 1e-9,
        "{exact} {by_hand}"
    );
    assert_eq!(by_hand.ceil(), 1_627.0);
    Ok(())
}

/// Planted, one at a time: an operator that may be off by more moves the bound, and so does either
/// end of either norm's weight.
#[test]
fn what_makes_a_score_larger_moves_the_bound() -> Result<(), String> {
    let c = model()?;
    let layers = layers(&c, &stored(&c)?)?;
    let score = |layers: &[[Sizes; 2]], a| largest_score(&c, layers, a).0;
    let right = score(&layers, allowed());
    for n in 0..2 {
        let mut a = allowed();
        a[n].own += 0.5f64.powi(7);
        assert!(
            score(&layers, a) > right * 1.01,
            "one unit more in operator {n}"
        );
        a = allowed();
        a[n].row = if a[n].row == 0.0 {
            0.5f64.powi(8)
        } else {
            4.0 * a[n].row
        };
        assert!(
            score(&layers, a) > right * 1.05,
            "a larger share of the row in operator {n}"
        );
    }
    // A scale of 64 for every head of layer 7, from an element 63 above 0 and from one 65 below it:
    // with the other norm's 3.8 or 4.2 past 165.
    for norm in [0, 1] {
        for (n, change) in [
            |e: &mut Sizes| e.greatest = 63.0,
            |e: &mut Sizes| e.least = -65.0,
        ]
        .into_iter()
        .enumerate()
        {
            let mut layers = layers.clone();
            change(&mut layers[7][norm]);
            assert!(
                score(&layers, allowed()) > right * 1.05,
                "end {n} of norm {norm}"
            );
        }
    }
    Ok(())
}
