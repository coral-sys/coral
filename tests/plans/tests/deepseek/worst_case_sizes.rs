//! **How large a number can get in a run of a pinned DeepSeek-V2-Lite, the base or the chat
//! checkpoint, for any prompt**, from the sizes of its weights ([`weights`](super::weights)). No
//! sum that is followed here comes near the largest number of an `f32` or a bf16, about `2^128`,
//! and every value that a kernel stores stays below the size at which the kernels' corner cases
//! run. So no prompt makes a norm, a product of the experts or the logits overflow.
//!
//! **Not followed:** `1 + exp(-x)` in a SiLU, which may reach infinity for `x` below about -88: the
//! kernels divide by it, and 0 is then right to the `2^-121` that the operator accepts. And the
//! scaled score of the latent attention, which its kernel for the H100 is derived for up to a limit
//! far below infinity: the sum of a score's terms is bounded here by whole matrices, which is
//! enough for "finite" and says nothing of that limit.
//!
//! The bound ([`worst_case`]) follows one hidden row through the model, as the one of Qwen3.6 does.
//! A normalized row has a 2-norm of at most `sqrt(n)` times the largest weight of its norm,
//! whatever the row was, and each part that a layer adds is made from a normalized row, so it is
//! bounded by its own weights. An element of a product is at most the row's 2-norm times the 2-norm
//! of the matrix's row (Cauchy-Schwarz), and so is every partial sum, in any order. Attention gives
//! a weighted mean of values. An expert's weight is its share of a softmax over all 64, so the
//! weights of the six that a token takes add up to at most 1.
//!
//! **It assumes** that each result that a kernel stores is off by at most [`OWN`] of itself and
//! [`SHARE`] of the largest of its row, and a norm by [`UNSTORED`] of itself more. That is no less
//! than the kernel tests let any operator of this model be off by (a test below holds it to their
//! rule), but for attention, whose allowance goes with the terms that it sums: a 128th of the
//! result and [`TERMS`] of the largest value ([`weighed`]). It assumes too that the cosines and
//! sines are those of a rotation. It is a test of size only: it says nothing of a NaN made in
//! another way, of how accurate a kernel is, or of another checkpoint.
use super::pinned::Allowed;
use super::weights::{model, stored, Sizes, Table, CHECKPOINTS};
use coral_oracle::policy::{rule, Size};
use coral_oracle::large::{LARGE, LARGE_OF_SIX};
use coral_model_deepseek2::config::DeepSeekConfig;
use coral_model_deepseek2::graph::{own::ATTEND_LATENT, DeepSeekModel};
use std::collections::{BTreeMap, BTreeSet};

/// What a stored result may be off by: this part of itself, two units in the last place of a bf16.
const OWN: f64 = 1.0 / 64.0;
/// And this part of the largest number of its row.
const SHARE: f64 = 1.0 / 128.0;
/// And, for a result of attention, this part of the largest value that it sums.
const TERMS: f64 = 5.0 / 256.0;
/// And, for a norm, this part more of itself: where a kernel adds and norms in one launch the sum
/// is not stored, and the tests allow for how far it may be off.
const UNSTORED: f64 = 1.0 / 32.0;

/// The sums inside a kernel stay below this power of two: half the largest number of an `f32` or a
/// bf16.
const FINITE: f64 = 127.0;
/// The sums that no kernel reads or stores. Every other value is read or stored, and stays below
/// [`LARGE`], where the kernels are tested.
const INSIDE: [&str; 5] = [
    "attention's sum of latents, before the division",
    "attention's sum of values, before the division",
    "sum of squares between the layers",
    "sum of squares of the latent",
    "terms of a score, before the gain and the root",
];
/// What the kernels of the experts read: products there are multiplied by one another, so their
/// corner cases run at [`LARGE_OF_SIX`].
const INTO_THE_EXPERTS: &str = "normed";

/// The largest sizes so far, by name: a power of two and its layer.
type Top = BTreeMap<&'static str, (f64, u64)>;

/// The most that is stored for a number whose exact value is at most `x`, as is each of its row.
fn stored_bound(x: f64) -> f64 {
    x * (1.0 + OWN + SHARE)
}

/// The most that attention stores for a mean of values of at most `x`.
fn weighed(x: f64) -> f64 {
    x * (1.0 + SHARE + TERMS)
}

/// The largest number that is stored of a normalized row of `n` numbers.
fn normed(n: f64, scale: Sizes) -> f64 {
    n.sqrt() * scale.largest() * (1.0 + OWN + UNSTORED + SHARE)
}

/// The 2-norm of a normalized row of `n` numbers: exactly at most `sqrt(n)` times the largest
/// scale, and so is each number. The share of the largest may lie on each of the `n`.
fn two(n: f64, scale: Sizes) -> f64 {
    n.sqrt() * scale.largest() * (1.0 + OWN + UNSTORED + n.sqrt() * SHARE)
}

/// An element of the product of a row with the 2-norm `two` and the matrix `w`.
fn product(two: f64, w: Sizes) -> f64 {
    stored_bound(two * f64::from(w.row))
}

/// **The largest size of each value that a run of `c` with the weights of `t` can hold**, by name,
/// as a power of two with its layer. The last norm and the logits are of the layer after the last.
fn worst_case(c: &DeepSeekConfig, t: &Table) -> Result<Top, String> {
    let [hidden, heads, nope, rope, latent, value] = [
        c.hidden,
        c.heads,
        c.nope_dim,
        c.rope_dim,
        c.latent_dim,
        c.value_dim,
    ]
    .map(|n| n as f64);
    let mut top = Top::new();
    let mut note = |name: &'static str, x: f64, layer: u64| {
        // A size that is no number counts as endless.
        let x = if x.is_nan() { f64::INFINITY } else { x.log2() };
        let e = top.entry(name).or_insert((f64::MIN, layer));
        if x > e.0 {
            *e = (x, layer);
        }
    };
    let find = |name: &str| t.get(name).copied().ok_or(format!("{name} has no entry"));
    let mut h = find("model.embed_tokens.weight")?.largest();
    for l in 0..c.layers {
        let w = |role: &str| find(&format!("model.layers.{l}.{role}"));
        note("hidden", h, l);
        note("sum of squares between the layers", hidden * h * h, l);
        let n = w("input_layernorm.weight")?;
        note("normed", normed(hidden, n), l);
        let n = two(hidden, n);
        let q = product(n, w("self_attn.q_proj.weight")?);
        let a = product(n, w("self_attn.kv_a_proj_with_mqa.weight")?);
        note("query", q, l);
        note("latent, or a key's part with position", a, l);
        note("sum of squares of the latent", latent * a * a, l);
        let n = w("self_attn.kv_a_layernorm.weight")?;
        let small = normed(latent, n);
        note("latent, normalized", small, l);
        let (n, w_kv) = (two(latent, n), w("self_attn.kv_b_proj.weight")?);
        let v = product(n, w_kv);
        note("key or value of a head", v, l);
        // The H100's kernel moves the weight onto the query: `nope` numbers of a head times its key
        // rows, stored between its launches. By the triangle inequality that row's 2-norm, and so
        // each of its numbers, is at most the sum of the sizes times the rows' 2-norms.
        let moved = stored_bound(q * nope * f64::from(w_kv.row));
        note("query times the key's weight", moved, l);
        // A rotation keeps a pair's 2-norm, so a turned number is at most sqrt(2) times the
        // largest.
        let turned = |x: f64| stored_bound(2f64.sqrt() * x);
        note(
            "terms of a score, before the gain and the root",
            moved * latent.sqrt() * n + rope * turned(q) * turned(a),
            l,
        );
        // The kernels add weight times latent, or value, over the keys and divide by the sum of the
        // weights at the end. A weight is the exponential of a score less the largest so far, at
        // most 1.
        let keys = c.max_context_tokens as f64;
        note(
            "attention's sum of latents, before the division",
            keys * small,
            l,
        );
        note(
            "attention's sum of values, before the division",
            keys * v,
            l,
        );
        // Three results are stored between the attention's launches, one of them the mean.
        let out = product(
            stored_bound(stored_bound(weighed(v))) * (heads * value).sqrt(),
            w("self_attn.o_proj.weight")?,
        );
        note("attention's projection and its partial sums", out, l);
        h = stored_bound(h + out);
        note("hidden", h, l);
        note("sum of squares between the layers", hidden * h * h, l);
        let n = w("post_attention_layernorm.weight")?;
        note("normed", normed(hidden, n), l);
        let n = two(hidden, n);
        let block = |of: &str, inner: u64| -> Result<[f64; 3], String> {
            let part = |p: &str| w(&format!("mlp.{of}{p}_proj.weight"));
            // `silu(gate) * up` is at most the product of the two sizes, and what is allowed beside
            // it for a faint gate is far below that.
            let (gate, up) = (product(n, part("gate")?), product(n, part("up")?));
            let act = stored_bound(gate * up) + up * 2f64.powi(-121);
            Ok([
                gate.max(up),
                act,
                product(act * (inner as f64).sqrt(), part("down")?),
            ])
        };
        let mut add = |[gate_up, act, down]: [f64; 3]| {
            note("gate or up", gate_up, l);
            note("activation", act, l);
            note("a block's result and its partial sums", down, l);
            down
        };
        let out = if l < c.dense_layers {
            add(block("", c.ffn_dim)?)
        } else {
            let routed = add(block("experts.*.", c.expert_ffn)?);
            let shared = add(block("shared_experts.", c.shared_experts * c.expert_ffn)?);
            // The kernel takes the largest score off before the exponential, so no exponential is
            // above 1.
            note("router's score", product(n, w("mlp.gate.weight")?), l);
            let factor = c.expert_factor.0 as f64 / c.expert_factor.1 as f64;
            let out = stored_bound(
                stored_bound(routed * factor * (1.0 + OWN + c.experts_per_token as f64 * SHARE))
                    + shared,
            );
            note("experts' sum", out, l);
            out
        };
        h = stored_bound(h + out);
    }
    let last = c.layers;
    note("hidden", h, last);
    note("sum of squares between the layers", hidden * h * h, last);
    let n = find("model.norm.weight")?;
    note("normed", normed(hidden, n), last);
    note(
        "logit",
        product(two(hidden, n), find("lm_head.weight")?),
        last,
    );
    Ok(top)
}

/// The values of `top` past their limit, by name: [`FINITE`] for the sums [`INSIDE`] a kernel,
/// [`LARGE_OF_SIX`] for what goes [`INTO_THE_EXPERTS`] and [`LARGE`] for all else that a kernel
/// reads or stores.
fn too_large(top: &Top) -> Vec<&'static str> {
    let limit = |name: &str| match name {
        n if INSIDE.contains(&n) => FINITE,
        INTO_THE_EXPERTS => LARGE_OF_SIX.log2(),
        _ => LARGE.log2(),
    };
    top.iter()
        .filter(|(name, x)| x.0 >= limit(name))
        .map(|(name, _)| *name)
        .collect()
}

/// **No prompt makes a value of DeepSeek-V2-Lite too large for its format.**
#[test]
fn no_prompt_makes_a_value_too_large() -> Result<(), String> {
    let c = model()?;
    for of in &CHECKPOINTS {
        let top = worst_case(&c, &stored(&c, of)?)?;
        println!("{}", of.name);
        for (name, (x, layer)) in &top {
            println!("{name}: at most 2^{x:.1}, layer {layer}");
        }
        assert_eq!(
            top.len(),
            19,
            "every kind of value of a layer, the sums inside its kernels and the logits"
        );
        assert!(
            INSIDE.iter().all(|name| top.contains_key(name)) && top.contains_key(INTO_THE_EXPERTS)
        );
        assert_eq!(too_large(&top), Vec::<&str>::new(), "{}", of.name);
        // The guarantee's page of the target says the largest sum.
        let most = top["sum of squares between the layers"];
        assert_eq!(
            INSIDE
                .iter()
                .map(|name| top[name].0)
                .fold(f64::MIN, f64::max),
            most.0
        );
        assert!(
            (69.0..70.0).contains(&most.0) && most.1 == c.layers,
            "2^{} in layer {}",
            most.0,
            most.1
        );
    }
    Ok(())
}

/// **The errors that the bound reckons with are no less than those that the kernels' rule allows**,
/// for each operator of the model that rounds. A rule that reads a size not named here is refused:
/// the terms of the attention, and what stands beside a faint gate.
#[test]
fn the_errors_are_no_less_than_the_rule_allows() -> Result<(), String> {
    let graph = DeepSeekModel::new(model()?)?.graph;
    let rounds: BTreeSet<&str> = graph
        .ops
        .iter()
        .map(|r| r.id.as_str())
        .filter(|id| rule(id).is_some())
        .collect();
    for id in &rounds {
        let (a, own, row) = match *id {
            ATTEND_LATENT => (Allowed::by_rule(id, &[Size::Terms]), SHARE, 0.0),
            "coral/gated-silu" => (Allowed::by_rule(id, &[Size::Beside]), OWN, SHARE),
            _ => (Allowed::by_rule(id, &[]), OWN, SHARE),
        };
        assert!(
            a.own <= own && a.row <= row && a.terms <= TERMS && a.beside <= 2f64.powi(-121),
            "{id}: {a:?}"
        );
    }
    assert!(
        [
            ATTEND_LATENT,
            "coral/gated-silu",
            "coral/matmul",
            "coral/rms-norm"
        ]
        .iter()
        .all(|id| rounds.contains(id)),
        "{rounds:?}"
    );
    Ok(())
}

/// Planted in the base checkpoint's table, one at a time: each value passes its limit by the weight
/// that makes it. A weight missing, or whose sizes are no numbers, gives no bound.
#[test]
fn a_weight_that_is_too_large_is_seen() -> Result<(), String> {
    let c = model()?;
    let t = stored(&c, &CHECKPOINTS[0])?;
    let with = |name: &str, change: &dyn Fn(&mut Sizes)| {
        let mut t = t.clone();
        change(t.get_mut(name).ok_or(format!("{name} has no entry"))?);
        worst_case(&c, &t)
    };
    let past = |role: &str, log2: i32| {
        let by = 2f32.powi(log2);
        let times = |s: &mut Sizes| {
            *s = Sizes {
                least: s.least * by,
                greatest: s.greatest * by,
                row: s.row * by,
            }
        };
        with(&format!("model.{role}"), &times).map(|top| too_large(&top))
    };
    assert_eq!(
        past("layers.26.mlp.experts.*.down_proj.weight", 0)?,
        Vec::<&str>::new()
    );
    for (value, role, log2) in [
        ("hidden", "layers.26.mlp.experts.*.down_proj.weight", 24),
        (
            "sum of squares between the layers",
            "layers.26.mlp.experts.*.down_proj.weight",
            40,
        ),
        ("normed", "layers.19.input_layernorm.weight", 12),
        ("query", "layers.0.self_attn.q_proj.weight", 40),
        (
            "latent, or a key's part with position",
            "layers.0.self_attn.kv_a_proj_with_mqa.weight",
            40,
        ),
        (
            "sum of squares of the latent",
            "layers.0.self_attn.kv_a_proj_with_mqa.weight",
            60,
        ),
        (
            "latent, normalized",
            "layers.24.self_attn.kv_a_layernorm.weight",
            40,
        ),
        (
            "key or value of a head",
            "layers.24.self_attn.kv_b_proj.weight",
            40,
        ),
        (
            "query times the key's weight",
            "layers.0.self_attn.kv_b_proj.weight",
            30,
        ),
        (
            "terms of a score, before the gain and the root",
            "layers.0.self_attn.q_proj.weight",
            110,
        ),
        (
            "attention's sum of latents, before the division",
            "layers.24.self_attn.kv_a_layernorm.weight",
            110,
        ),
        (
            "attention's sum of values, before the division",
            "layers.24.self_attn.kv_b_proj.weight",
            110,
        ),
        (
            "attention's projection and its partial sums",
            "layers.24.self_attn.o_proj.weight",
            40,
        ),
        ("gate or up", "layers.26.mlp.experts.*.gate_proj.weight", 40),
        ("activation", "layers.0.mlp.up_proj.weight", 40),
        (
            "a block's result and its partial sums",
            "layers.26.mlp.shared_experts.down_proj.weight",
            30,
        ),
        (
            "experts' sum",
            "layers.26.mlp.experts.*.down_proj.weight",
            24,
        ),
        ("router's score", "layers.13.mlp.gate.weight", 40),
    ] {
        assert!(past(role, log2)?.contains(&value), "{value}: {role}");
    }
    let logits = with("lm_head.weight", &|s| s.row *= 2f32.powi(40))?;
    assert_eq!(too_large(&logits), ["logit"]);
    let endless = with("model.layers.7.mlp.gate.weight", &|s| s.row = f32::NAN)?;
    assert_eq!(too_large(&endless), ["router's score"]);
    let mut gone = t.clone();
    gone.remove("model.layers.7.mlp.gate.weight");
    assert_eq!(
        worst_case(&c, &gone).err(),
        Some("model.layers.7.mlp.gate.weight has no entry".into())
    );
    Ok(())
}
