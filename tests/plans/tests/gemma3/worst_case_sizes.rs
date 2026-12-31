//! **How large a number can get in a run of the pinned Gemma 3 27B, for any prompt**, from the
//! sizes of its weights ([`weights`]). No sum inside a kernel comes near the largest number of an
//! `f32` or a bf16, about `2^128`, and every value that a kernel reads or stores is one at which
//! the kernels' corner cases run. So no prompt makes a norm, an attention score, the product of the
//! activation or the logits overflow. What a kernel does inside `tanh` is not looked at.
//!
//! The bound ([`worst_case`]) follows one hidden row through the model. A normalized row has a
//! 2-norm of at most `sqrt(n)` times the largest `|1 + w|`, whatever the row was, and what a layer
//! adds to the hidden row is such a row. An element of a product is a sum of at most the row's
//! 2-norm times the 2-norm of the matrix's row (Cauchy-Schwarz), and so is every partial sum, in
//! any order and on either GPU of the two. Attention gives a weighted mean of values. What an
//! operator may store beside its exact result is what the rule allows that its kernels are tested
//! by (`coral_oracle::policy`).
//!
//! What an overflow of a sum of squares would do, by the kernels' source: the norm's row becomes 0,
//! which is finite and wrong. So it is in the norms of a query and of a key (`ind_8694c5e8`), in
//! the plain norm (`rmsnorm.hip`) and in the norms after attention and after the feed-forward block
//! (`ind_e8dd7a8e`, `ind_1fbd4e9c`).
//!
//! It assumes that every kernel keeps to the rule that it is tested by and that the two tables of
//! angles hold a rotation's cosines and sines, as the premise ROPE-T says of Llama's table. It is a
//! test of size only: it says nothing of a NaN made in another way, of how accurate a kernel is,
//! nor of another checkpoint.
use super::pinned::Allowed;
use super::weights::{model, stored, Sizes, Table};
use coral_oracle::policy::Size;
use coral_oracle::large::LARGE;
use coral_model_gemma3::config::Gemma3Config;
use std::collections::BTreeMap;

/// The sums inside a kernel stay below this power of two: half the largest number of an `f32` or a
/// bf16.
const FINITE: f64 = 127.0;
/// The sums that no kernel reads or stores. Every other value is read or stored, and stays below
/// [`LARGE`], where the kernels are tested.
const INSIDE: [&str; 7] = [
    "sum of squares between the layers",
    "sum of squares of a query's head",
    "sum of squares of a key's head",
    "sum of squares behind attention",
    "sum of squares behind the feed-forward block",
    "attention score, a sum over one head",
    "attention's sum of values, before the division",
];

/// The bound of an operator whose rule reads no size but the row's.
fn allowed(id: &str) -> Allowed {
    Allowed::by_rule(id, &[])
}

/// The most that an operator with the bound `a` stores for a row whose exact elements are at most
/// `x`.
fn stored_bound(a: Allowed, x: f64) -> f64 {
    x * (1.0 + a.own + a.row)
}

/// **The largest size of each value that a run of `c` with the weights of `t` can hold**, by name,
/// as a power of two with its layer. The last norm and the logits are of the layer after the last.
fn worst_case(c: &Gemma3Config, t: &Table) -> Result<BTreeMap<&'static str, (f64, u64)>, String> {
    let (hidden, ffn, head, queries) = (
        c.hidden as f64,
        c.ffn_dim as f64,
        c.head_dim as f64,
        c.q_width() as f64,
    );
    let mut top = BTreeMap::<&'static str, (f64, u64)>::new();
    let mut note = |name: &'static str, x: f64, layer: u64| {
        // A size that is no number counts as endless.
        let x = if x.is_nan() { f64::INFINITY } else { x.log2() };
        let e = top.entry(name).or_insert((f64::MIN, layer));
        if x > e.0 {
            *e = (x, layer);
        }
    };
    let find = |name: &str| {
        t.get(&format!("{}model.{name}.weight", c.prefix))
            .copied()
            .ok_or(format!("{name} has no entry"))
    };
    // A normalized row of `n` elements. Its exact 2-norm is at most sqrt(n) times the largest |1 +
    // w|, and so is an element. An error with a share of the row's largest element may lie on each
    // of the n.
    let norm = allowed("coral/rms-norm-plus-one");
    let two = |n: f64, w: Sizes| n.sqrt() * w.scale() * (1.0 + norm.own + n.sqrt() * norm.row);
    let normed = |n: f64, w: Sizes| stored_bound(norm, n.sqrt() * w.scale());
    let sum = allowed("coral/matmul");
    let product = |two: f64, w: Sizes| stored_bound(sum, two * f64::from(w.row));
    // Each GPU stores its half of the sum, off by a share of the largest element of its own row,
    // then both are added.
    let halves = |two: f64, w: Sizes| {
        stored_bound(
            allowed("coral/add"),
            two * f64::from(w.row) * (1.0 + sum.own + 2.0 * sum.row),
        )
    };
    // The terms' sizes, weights that add up to 1 times values, add up to at most the largest value.
    let attention = Allowed::by_rule("coral/attention-scaled", &[Size::Terms]);
    let mean = |x: f64| stored_bound(attention, x) + x * attention.terms;
    let activation = Allowed::by_rule("coral/gated-gelu-tanh", &[Size::Beside]);

    let embedding = find("embed_tokens")?;
    let (numerator, denominator) = c.embed_scale();
    let mut h = stored_bound(
        allowed("coral/scale"),
        embedding.largest() * numerator as f64 / denominator as f64,
    );
    for l in 0..c.layers {
        let w = |role: &str| find(&format!("layers.{l}.{role}"));
        note("hidden", h, l);
        note("sum of squares between the layers", hidden * h * h, l);
        let n = w("input_layernorm")?;
        note("normed", normed(hidden, n), l);
        let n = two(hidden, n);
        let [q, k, v] = [
            product(n, w("self_attn.q_proj")?),
            product(n, w("self_attn.k_proj")?),
            product(n, w("self_attn.v_proj")?),
        ];
        note("query", q, l);
        note("key", k, l);
        note("value", v, l);
        note("sum of squares of a query's head", head * q * q, l);
        note("sum of squares of a key's head", head * k * k, l);
        // A rotation keeps a head's 2-norm but for its error.
        let turned = |w: Sizes| two(head, w) * allowed("coral/rotate").rotation_growth_bound();
        let (q, k) = (
            turned(w("self_attn.q_norm")?),
            turned(w("self_attn.k_norm")?),
        );
        note("query or key, normalized and rotated", q.max(k), l);
        note("attention score, a sum over one head", q * k, l);
        // The kernels add weight times value over the keys and divide by the sum of the weights at
        // the end. A weight is the exponential of a score less the largest so far, at most 1.
        note(
            "attention's sum of values, before the division",
            c.max_context_tokens as f64 * v,
            l,
        );
        let o = halves(mean(v) * queries.sqrt(), w("self_attn.o_proj")?);
        note("attention's projection and its partial sums", o, l);
        note("sum of squares behind attention", hidden * o * o, l);
        h = stored_bound(
            allowed("coral/add"),
            h + normed(hidden, w("post_attention_layernorm")?),
        );
        note("hidden", h, l);
        note("sum of squares between the layers", hidden * h * h, l);
        let n = w("pre_feedforward_layernorm")?;
        note("normed", normed(hidden, n), l);
        let n = two(hidden, n);
        let (gate, up) = (
            product(n, w("mlp.gate_proj")?),
            product(n, w("mlp.up_proj")?),
        );
        note("gate", gate, l);
        note("up", up, l);
        // |gelu(x)| <= |x|. A share of `up` is allowed beside it.
        let act = stored_bound(activation, gate * up) + up * activation.beside;
        note("activation", act, l);
        let d = halves(act * ffn.sqrt(), w("mlp.down_proj")?);
        note("down projection and its partial sums", d, l);
        note(
            "sum of squares behind the feed-forward block",
            hidden * d * d,
            l,
        );
        h = stored_bound(
            allowed("coral/add"),
            h + normed(hidden, w("post_feedforward_layernorm")?),
        );
    }
    note("hidden", h, c.layers);
    note(
        "sum of squares between the layers",
        hidden * h * h,
        c.layers,
    );
    let n = find("norm")?;
    note("normed", normed(hidden, n), c.layers);
    // The head is the embedding table.
    note("logit", product(two(hidden, n), embedding), c.layers);
    Ok(top)
}

/// The values of `top` past their limit, by name: [`FINITE`] for the sums [`INSIDE`] a kernel, and
/// [`LARGE`] for all that a kernel reads or stores.
fn too_large(top: &BTreeMap<&'static str, (f64, u64)>) -> Vec<&'static str> {
    let limit = |name: &str| {
        if INSIDE.contains(&name) {
            FINITE
        } else {
            LARGE.log2()
        }
    };
    top.iter()
        .filter(|(name, x)| x.0 >= limit(name))
        .map(|(name, _)| *name)
        .collect()
}

/// **No prompt makes a value of Gemma 3 27B too large for its format.**
#[test]
fn no_prompt_makes_a_value_too_large() -> Result<(), String> {
    let c = model()?;
    let top = worst_case(&c, &stored(&c)?)?;
    for (name, (x, layer)) in &top {
        println!("{name}: at most 2^{x:.1}, layer {layer}");
    }
    assert_eq!(
        top.len(),
        19,
        "every kind of value of a layer, the sums inside its kernels and the logits"
    );
    assert!(INSIDE.iter().all(|name| top.contains_key(name)));
    assert_eq!(too_large(&top), Vec::<&str>::new());
    // `docs/guarantee/05i-wrong-numbers.md` says the largest sum.
    let most = INSIDE
        .iter()
        .map(|name| top[name].0)
        .fold(f64::MIN, f64::max);
    assert!(
        (85.0..86.0).contains(&most)
            && most == top["sum of squares behind the feed-forward block"].0,
        "2^{most}"
    );
    Ok(())
}

/// Planted, one at a time. An element of a projection a million times larger moves what is made
/// from it; each value passes its limit by the weight that makes it, and the sums of squares with
/// it. A weight missing, or whose sizes are no numbers, gives no bound.
#[test]
fn a_weight_that_is_too_large_is_seen() -> Result<(), String> {
    let c = model()?;
    let t = stored(&c)?;
    let name = |role: &str| format!("{}model.{role}.weight", c.prefix);
    let with = |role: &str, change: &dyn Fn(&mut Sizes)| {
        let mut t = t.clone();
        change(
            t.get_mut(&name(role))
                .ok_or(format!("{role} has no entry"))?,
        );
        worst_case(&c, &t)
    };
    let times = |log2: i32| {
        move |s: &mut Sizes| {
            let by = 2f32.powi(log2);
            *s = Sizes {
                least: s.least * by,
                greatest: s.greatest * by,
                row: s.row * by,
            };
        }
    };
    let past = |role: &str, log2: i32| with(role, &times(log2)).map(|top| too_large(&top));
    let (down, after) = (
        "down projection and its partial sums",
        "sum of squares behind the feed-forward block",
    );
    assert_eq!(past("layers.32.mlp.down_proj", 0)?, Vec::<&str>::new());
    // One element of layer 32's down projection a million times larger: the row that holds it has
    // at least that 2-norm.
    let one = |s: &mut Sizes| {
        s.greatest *= 1e6;
        s.row = s.row.max(s.greatest);
    };
    assert_eq!(too_large(&with("layers.32.mlp.down_proj", &one)?), [down]);
    assert_eq!(past("layers.32.mlp.down_proj", 40)?, [down, after]);
    let head = "sum of squares of a query's head";
    assert_eq!(past("layers.46.self_attn.q_proj", 60)?, ["query", head]);
    for (value, role) in [
        ("hidden", "embed_tokens"),
        (
            "sum of squares between the layers",
            "layers.61.post_feedforward_layernorm",
        ),
        ("normed", "layers.45.input_layernorm"),
        ("query", "layers.46.self_attn.q_proj"),
        ("key", "layers.57.self_attn.k_proj"),
        (
            "sum of squares of a key's head",
            "layers.57.self_attn.k_proj",
        ),
        ("value", "layers.57.self_attn.v_proj"),
        (
            "query or key, normalized and rotated",
            "layers.56.self_attn.q_norm",
        ),
        (
            "attention score, a sum over one head",
            "layers.56.self_attn.k_norm",
        ),
        (
            "attention's sum of values, before the division",
            "layers.57.self_attn.v_proj",
        ),
        (
            "attention's projection and its partial sums",
            "layers.57.self_attn.o_proj",
        ),
        (
            "sum of squares behind attention",
            "layers.57.self_attn.o_proj",
        ),
        ("gate", "layers.32.mlp.gate_proj"),
        ("up", "layers.0.mlp.up_proj"),
        ("activation", "layers.32.mlp.up_proj"),
        ("logit", "norm"),
    ] {
        // The sums inside attention have the largest limit, 2^127.
        let inside = value.starts_with("attention score") || value.starts_with("attention's sum");
        let log2 = if inside { 120 } else { 64 };
        assert!(past(role, log2)?.contains(&value), "{value}: {role}");
    }
    let endless = with("layers.7.mlp.up_proj", &|s| s.row = f32::NAN)?;
    assert_eq!(too_large(&endless), ["activation", down, after, "up"]);
    let mut gone = t.clone();
    gone.remove(&name("layers.7.mlp.up_proj"));
    assert_eq!(
        worst_case(&c, &gone).err(),
        Some("layers.7.mlp.up_proj has no entry".into())
    );
    Ok(())
}
