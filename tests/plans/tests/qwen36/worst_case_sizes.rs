//! **How large a number can get in a run of the pinned Qwen3.6-35B-A3B, with its 16-bit or its FP8
//! weights, for any prompt**, from the sizes of its weights ([`weights`](super::weights)). No sum
//! that is followed here comes near the largest number of an `f32` or a bf16, about `2^128`, and
//! every value stays below the size at which the kernels' corner cases run. So no prompt makes a
//! norm, an attention score, a product of the experts, the state of a recurrent layer or the logits
//! overflow.
//!
//! **One sum is not followed, and may reach infinity**: `1 + exp(-x)` in a sigmoid or a SiLU, for
//! `x` below about -88, which the bounds here allow. The kernels divide by it, and 0 is then right
//! to the `2^-121` that the operators accept.
//!
//! The bound ([`worst_case`]) follows one hidden row through the model. A normalized row has a
//! 2-norm of at most `sqrt(n)` times the largest `|1 + w|`, whatever the row was. No norm stands
//! after the parts that a layer adds, so each part is bounded by its own weights: it is made from a
//! normalized row. An element of a product is a sum of at most the row's 2-norm times the 2-norm of
//! the matrix's row (Cauchy-Schwarz), and so is every partial sum, in any order. Attention gives a
//! weighted mean of values, and the experts a sum whose weights add up to 1.
//!
//! **The state of a recurrent layer** is the one place that the length of a text reaches. For a
//! head with the unit key `k`, the write gate `b` and the decay `d`, both between 0 and 1, a row
//! `s` of the state goes to `d s + b (v - d s.k) k`. Along `k` that is `(1 - b) d s.k + b v` and
//! across it `d s`, so the row's sum of squares grows by at most `v^2` at a token, and after `T`
//! tokens its 2-norm is at most `sqrt(T)` times the largest value written.
//!
//! **With FP8 weights a row is rounded to 8 bits before most products**, in groups of 128 numbers
//! with the scale `S`, the group's largest number over 448. A number of at least `2^-6 S` moves by
//! at most a 17th of itself and a smaller one by at most `2^-10 S`, so a faint number may come out
//! twice as large, but the group's largest stays what it was, and the row's 2-norm grows by at most
//! `18/17 + sqrt(128) / (448 * 2^10)` ([`Rounded`]). The norms, the queries and keys after theirs,
//! the router and the shared expert's gate read no rounded row, so what they make has the same
//! bound with both kinds of weights.
//!
//! **The drafter** that proposes tokens for the model has a bound of its own. It starts from two
//! rows, the token's and the last one of the model or of its own step before, and normalizes both.
//! So nothing of the size that the model's rows have enters it. It has one layer, which attends,
//! and no state. With FP8 weights its head is a copy of the model's in FP8, so its last row is
//! rounded too, and the matrix's rows are as long as its codes can make them.
//!
//! That is the exact rule. What a kernel may be off is allowed anew at each token, so it gives no
//! bound for a long text. **This test assumes that the kernels' rounding makes a state at most
//! [`ROUNDING`] times larger than the exact rule can**, and everything made from the state is
//! calculated with that.
//!
//! It assumes too that every other kernel keeps to the rule that it is tested by and that the table
//! of angles holds a rotation's cosines and sines, as the premise ROPE-T says of Llama's table. It
//! is a test of size only: it says nothing of a NaN made in another way, of how accurate a kernel
//! is or of another checkpoint. The older tester's corner cases of the gated delta rule hold
//! ordinary numbers in the two gates and the weights of the decay, so for those four a size is not
//! a tested one. The exponent of a decay that is made from them is followed. The kernels take the
//! exponential of that exponent, which is not above 0, of the logarithm of its rate, and in the
//! softplus of a number up to 20; for a larger one they take the number itself.
use super::pinned::Allowed;
use super::weights::{in_codes, model, model_fp8, stored, stored_drafter, Net, Sizes, Table};
use coral_kernel_h100::contracts::paged::flash_rows::MOST_SCORE;
use coral_oracle::policy::{Size, QUANT_SLACK};
use coral_oracle::large::{LARGE, LARGE_OF_SIX};
use coral_model_qwen36::config::{LayerKind, Qwen36Config};
use coral_model_qwen36::graph::drafter;
use std::collections::BTreeMap;

/// **The assumption**: a state that the kernels computed is at most this many times larger than the
/// exact rule can make one. About a million.
const ROUNDING: f64 = (1u64 << 20) as f64;
/// The tokens that the kernels for a prompt take as one chunk of the recurrent rule.
const CHUNK: f64 = 64.0;

/// The sums inside a kernel stay below this power of two: half the largest number of an `f32` or a
/// bf16.
const FINITE: f64 = 127.0;
/// The sums inside a kernel, which no kernel reads or stores. Every other value is read or stored,
/// and stays below [`LARGE`], where the kernels are tested, but for what goes [`INTO_THE_EXPERTS`].
const INSIDE: [&str; 9] = [
    "attention score, a sum over one head",
    "attention's sum of values, before the division",
    "exponents of a chunk's decays, added",
    "sum inside the state's kernels",
    "sum of squares between the layers",
    "sum of squares of a head read from the state",
    "sum of squares of a key's head",
    "sum of squares of a query's head",
    "sum of squares of a recurrent query or key",
];
/// Two more that a run with FP8 weights has. No weight enters them: a code is at most 448, and the
/// scale of a group is at least [`FAINTEST`] over 448.
const INSIDE_FP8: [&str; 2] = [
    "codes of a group times codes of a weight, added before the scales",
    "one over the scale of a group",
];
/// The largest FP8 number, and the largest number that a group is taken to have at least.
const TOP_CODE: f64 = 448.0;
const FAINTEST: f64 = 1e-10;
/// What the kernels of the experts read: products there are multiplied by one another, so their
/// corner cases run at [`LARGE_OF_SIX`].
const INTO_THE_EXPERTS: &str = "normed";

/// The bound of an operator whose rule reads no size but the row's.
fn allowed(id: &str) -> Allowed {
    Allowed::by_rule(id, &[])
}

/// The most that an operator with the bound `a` stores for a row whose exact elements are at most
/// `x`.
fn stored_bound(a: Allowed, x: f64) -> f64 {
    x * (1.0 + a.own + a.row)
}

/// **What the rounding of rows to 8 bits does to a 2-norm**, in groups of so many numbers. The
/// tester lets each number move by a share first.
struct Rounded(u64);

impl Rounded {
    /// The most that the 2-norm of a rounded row of `n` numbers is, if the row's is at most `two`.
    /// With a group `x` of `g` numbers and its scale `S`, each number moves by at most the larger
    /// of `|x_i| / 17` and `S / 2^10`, and `S` is at most the group's 2-norm over 448, or
    /// [`FAINTEST`] over 448.
    fn two(&self, two: f64, n: f64) -> f64 {
        let grows = 18.0 / 17.0 + (self.0 as f64).sqrt() / (TOP_CODE * 1024.0);
        two.max(n.sqrt() * FAINTEST) * (1.0 + 1.0 / QUANT_SLACK as f64) * grows
    }
}

/// The largest sizes so far, by name: a power of two and its layer.
type Top = BTreeMap<&'static str, (f64, usize)>;

/// [`follow`] for the model.
fn worst_case(c: &Qwen36Config, t: &Table) -> Result<Top, String> {
    follow(c, t, Net::Model)
}

/// **The largest size of each value that a run of `net` of `c` with the weights of `t` can hold**,
/// by name, as a power of two with its layer. The last norm and the logits are of the layer after
/// the last.
fn follow(c: &Qwen36Config, t: &Table, net: Net) -> Result<Top, String> {
    let (hidden, a, r, e) = (c.hidden as f64, &c.attention, &c.recurrent, &c.experts);
    let (head, queries) = (a.dim as f64, (a.heads * a.dim) as f64);
    let (key, value, outputs) = (
        r.key_dim as f64,
        r.value_dim as f64,
        (r.v_heads * r.value_dim) as f64,
    );
    let mut top = Top::new();
    let mut note = |name: &'static str, x: f64, layer: usize| {
        // A size that is no number counts as endless.
        let x = if x.is_nan() { f64::INFINITY } else { x.log2() };
        let e = top.entry(name).or_insert((f64::MIN, layer));
        if x > e.0 {
            *e = (x, layer);
        }
    };
    let find = |name: &str| t.get(name).copied().ok_or(format!("{name} has no entry"));
    // A normalized row of `n` elements. Its exact 2-norm is at most sqrt(n) times the largest
    // scale, and so is an element. An error with a share of the row's largest element may lie on
    // each of the n.
    let long =
        |of: Allowed, n: f64, scale: f64| n.sqrt() * scale * (1.0 + of.own + n.sqrt() * of.row);
    let (norm, plain) = (
        allowed("coral/rms-norm-plus-one"),
        allowed("coral/rms-norm"),
    );
    let two = |n: f64, w: Sizes| long(norm, n, w.scale());
    let normed = |n: f64, w: Sizes| stored_bound(norm, n.sqrt() * w.scale());
    // A product of a row of `n` numbers with the 2-norm `two` and the matrix `name`. Where the
    // matrix is FP8 codes, the row is rounded first.
    let (codes, rounded) = (
        in_codes(c, net)?,
        c.fp8.as_ref().map(|q| Rounded(q.scale_block_shape[1])),
    );
    let times = |id: &str, name: &str, (two, n): (f64, f64)| {
        let two = rounded
            .as_ref()
            .filter(|_| codes.contains(name))
            .map_or(two, |r| r.two(two, n));
        Ok::<f64, String>(stored_bound(allowed(id), two * f64::from(find(name)?.row)))
    };
    // `silu(gate) * up` is at most the product of the two sizes, a sigmoid at most 1; a faint share
    // of what stands beside is allowed.
    let silu = Allowed::by_rule("coral/gated-silu", &[Size::Beside]);
    let gated = |gate: f64, up: f64| stored_bound(silu, gate * up) + up * silu.beside;
    let gate = Allowed::by_rule("coral/gated-sigmoid", &[Size::Beside, Size::Moved]);
    let sigmoid = |up: f64| stored_bound(gate, up * (1.0 + gate.moved)) * (1.0 + gate.beside);
    // The terms' sizes, weights that add up to 1 times values, add up to at most the largest value.
    let attention = Allowed::by_rule("coral/attention", &[Size::Terms]);
    let mean = |x: f64| stored_bound(attention, x) + x * attention.terms;
    let convolution = Allowed::by_rule("coral/conv-step", &[Size::Beside, Size::Moved]);
    let of_the_state = Allowed::by_rule("coral/gated-delta-read", &[Size::Moved]);
    let add = |x: f64| stored_bound(allowed("coral/add"), x);

    let (own, kinds) = match net {
        Net::Model => ("model.language_model", &c.layers[..]),
        Net::Drafter => ("mtp", &[LayerKind::Attention][..]),
    };
    let mut h = match net {
        Net::Model => find("model.language_model.embed_tokens.weight")?.largest(),
        // The word's row and the last one, each normalized, side by side, times one matrix.
        Net::Drafter => {
            let [word, row] = [
                find("mtp.pre_fc_norm_embedding.weight")?,
                find("mtp.pre_fc_norm_hidden.weight")?,
            ];
            note("normed", normed(hidden, word).max(normed(hidden, row)), 0);
            times(
                "coral/matmul",
                "mtp.fc.weight",
                (two(hidden, word).hypot(two(hidden, row)), 2.0 * hidden),
            )?
        }
    };
    for (l, kind) in kinds.iter().enumerate() {
        let w = |role: &str| find(&format!("{own}.layers.{l}.{role}"));
        let of = |id: &str, role: &str, row| times(id, &format!("{own}.layers.{l}.{role}"), row);
        let product = |role: &str, row: (f64, f64)| of("coral/matmul", role, row);
        let one_of = |role: &str, row: (f64, f64)| of("coral/expert-product", role, row);
        note("hidden", h, l);
        note("sum of squares between the layers", hidden * h * h, l);
        let n = w("input_layernorm.weight")?;
        note("normed", normed(hidden, n), l);
        let n = (two(hidden, n), hidden);
        let out = match kind {
            LayerKind::Recurrent => {
                let (qkv, z) = (
                    product("linear_attn.in_proj_qkv.weight", n)?,
                    product("linear_attn.in_proj_z.weight", n)?,
                );
                note("query, key or value before the convolution", qkv, l);
                note("gate of a recurrent layer's output", z, l);
                let (b, a) = (
                    product("linear_attn.in_proj_b.weight", n)?,
                    product("linear_attn.in_proj_a.weight", n)?,
                );
                note("number of a write gate or a decay", b.max(a), l);
                // The softplus of x is at most |x| + 1, and the kernels take x itself for a large
                // one. Those for a prompt add the exponents of a chunk.
                let rate = w("linear_attn.A_log")?.largest().exp();
                note(
                    "exponents of a chunk's decays, added",
                    CHUNK * rate * (a + w("linear_attn.dt_bias")?.largest() + 1.0),
                    l,
                );
                // A channel's last inputs, each at most `qkv`, times its row of the weight: at most
                // sqrt(their number) times the row's 2-norm.
                let sum = (1.0 + convolution.moved)
                    * qkv
                    * ((r.taps + 1) as f64).sqrt()
                    * f64::from(w("linear_attn.conv1d.weight")?.row);
                let x = stored_bound(convolution, sum) + convolution.beside;
                note("convolution", x, l);
                note("sum of squares of a recurrent query or key", key * x * x, l);
                let state = (c.max_context_tokens as f64).sqrt() * x * ROUNDING;
                note("state", state, l);
                // The kernels for a prompt add over a chunk's tokens or a key's elements. Each term
                // is a value or a row of the state times numbers of at most 1: unit keys, gates,
                // decays, and the entries of the inverse of the chunk's triangle, which are
                // products of steps that make no row longer.
                note(
                    "sum inside the state's kernels",
                    CHUNK.max(key) * (state + x),
                    l,
                );
                // Entry by entry the state's row times a unit query, over sqrt(key). The state may
                // move by a share of its largest number, on each element.
                let moved = 1.0 + key.sqrt() * of_the_state.moved;
                let read = stored_bound(of_the_state, state * moved / key.sqrt());
                note("read from the state", read, l);
                note(
                    "sum of squares of a head read from the state",
                    value * read * read,
                    l,
                );
                let scale = w("linear_attn.norm.weight")?.largest();
                let one = stored_bound(plain, value.sqrt() * scale);
                note("read from the state, normalized", one, l);
                note("gated output of a recurrent layer", gated(z, one), l);
                // Every head's row is normalized by itself. The gated row's 2-norm is at most the
                // gates' size times that of all heads together.
                let row = (r.v_heads as f64).sqrt() * long(plain, value, scale);
                let row = gated(z, row) + outputs.sqrt() * silu.beside * one;
                product("linear_attn.out_proj.weight", (row, outputs))?
            }
            LayerKind::Attention => {
                let [q, k, v] = [
                    product("self_attn.q_proj.weight", n)?,
                    product("self_attn.k_proj.weight", n)?,
                    product("self_attn.v_proj.weight", n)?,
                ];
                note("query and its gate", q, l);
                note("key", k, l);
                note("value", v, l);
                note("sum of squares of a query's head", head * q * q, l);
                note("sum of squares of a key's head", head * k * k, l);
                // A rotation keeps a head's 2-norm but for its error; here it turns the first part
                // of the head alone.
                let turned =
                    |w: Sizes| two(head, w) * allowed("coral/rotate").rotation_growth_bound();
                let (q, k) = (
                    turned(w("self_attn.q_norm.weight")?),
                    turned(w("self_attn.k_norm.weight")?),
                );
                note("query or key, normalized and rotated", q.max(k), l);
                note("attention score, a sum over one head", q * k, l);
                // The kernels add weight times value over the keys and divide by the sum of the
                // weights at the end. A weight is the exponential of a score less the largest so
                // far, at most 1.
                note(
                    "attention's sum of values, before the division",
                    c.max_context_tokens as f64 * v,
                    l,
                );
                product(
                    "self_attn.o_proj.weight",
                    (sigmoid(mean(v)) * queries.sqrt(), queries),
                )?
            }
        };
        note("mixer's projection and its partial sums", out, l);
        h = add(h + out);
        note("hidden", h, l);
        note("sum of squares between the layers", hidden * h * h, l);
        let n = w("post_attention_layernorm.weight")?;
        note("normed", normed(hidden, n), l);
        let n = (two(hidden, n), hidden);
        // The kernel takes the largest score off before the exponential, so no exponential is
        // above 1.
        note("router's score", product("mlp.gate.weight", n)?, l);
        let half = one_of("mlp.experts.gate_up_proj", n)?;
        let act = gated(half, half);
        let inner = e.inner as f64;
        let expert = one_of("mlp.experts.down_proj", (act * inner.sqrt(), inner))?;
        let (gate, up) = (
            product("mlp.shared_expert.gate_proj.weight", n)?,
            product("mlp.shared_expert.up_proj.weight", n)?,
        );
        let shared_act = gated(gate, up);
        let inner = e.shared_inner as f64;
        let shared = product(
            "mlp.shared_expert.down_proj.weight",
            (shared_act * inner.sqrt(), inner),
        )?;
        note("expert's gate or up", half.max(gate).max(up), l);
        note("expert's activation", act.max(shared_act), l);
        note(
            "expert's result and its partial sums",
            expert.max(shared),
            l,
        );
        note(
            "shared expert's gate number",
            product("mlp.shared_expert_gate.weight", n)?,
            l,
        );
        // The weights add up to 1, each off by its bound. With the shared expert as one more of
        // them the sum is the same.
        let off = allowed("coral/expert-weights");
        let routed = stored_bound(
            allowed("coral/expert-sum"),
            expert * (1.0 + off.own + e.chosen as f64 * off.row),
        );
        let out = add(routed + sigmoid(shared));
        note("experts' sum", out, l);
        h = add(h + out);
    }
    let last = kinds.len();
    note("hidden", h, last);
    note("sum of squares between the layers", hidden * h * h, last);
    let n = find(&format!("{own}.norm.weight"))?;
    note("normed", normed(hidden, n), last);
    let head = if codes.contains(drafter::OWN_HEAD) {
        drafter::OWN_HEAD
    } else {
        "lm_head.weight"
    };
    note(
        "logit",
        times("coral/matmul", head, (two(hidden, n), hidden))?,
        last,
    );
    if let Some(Rounded(group)) = rounded {
        let [codes, scale] = INSIDE_FP8;
        note(codes, group as f64 * TOP_CODE * TOP_CODE, 0);
        note(scale, TOP_CODE / FAINTEST, 0);
    }
    Ok(top)
}

/// The values of `top` past their limit, by name: [`FINITE`] for the sums [`INSIDE`] a kernel and
/// [`INSIDE_FP8`], [`LARGE_OF_SIX`] for what goes [`INTO_THE_EXPERTS`] and [`LARGE`] for all else
/// that a kernel reads or stores.
fn too_large(top: &Top) -> Vec<&'static str> {
    let limit = |name: &str| match name {
        n if INSIDE.contains(&n) || INSIDE_FP8.contains(&n) => FINITE,
        INTO_THE_EXPERTS => LARGE_OF_SIX.log2(),
        _ => LARGE.log2(),
    };
    top.iter()
        .filter(|(name, x)| x.0 >= limit(name))
        .map(|(name, _)| *name)
        .collect()
}

/// **No prompt makes a value of Qwen3.6-35B-A3B too large for its format.**
#[test]
fn no_prompt_makes_a_value_too_large() -> Result<(), String> {
    let c = model()?;
    let top = worst_case(&c, &stored(&c)?)?;
    for (name, (x, layer)) in &top {
        println!("{name}: at most 2^{x:.1}, layer {layer}");
    }
    assert_eq!(
        top.len(),
        31,
        "every kind of value of a layer, the sums inside its kernels and the logits"
    );
    assert!(INSIDE.iter().all(|name| top.contains_key(name)) && top.contains_key(INTO_THE_EXPERTS));
    assert_eq!(too_large(&top), Vec::<&str>::new());
    // `docs/guarantee/05k-target-h100-qwen36.md` says the largest sum, the router's largest score
    // and the largest number of the shared expert's gate. The sum between the layers, the second
    // one checked, is the largest that no state enters.
    let largest = |of: &str| top[of].0;
    let read = largest("sum of squares of a head read from the state");
    assert_eq!(
        INSIDE
            .iter()
            .map(|name| largest(name))
            .fold(f64::MIN, f64::max),
        read
    );
    assert!((81.0..82.0).contains(&read), "2^{read}");
    assert!((61.0..62.0).contains(&largest("sum of squares between the layers")));
    assert!(
        largest("router's score").exp2() < 121.0
            && largest("shared expert's gate number").exp2() < 27.0
    );
    // The softmax takes a score over sqrt(the numbers of a head). The attention kernel for many
    // rows on the H100 is right only up to a limit of it.
    let (score, layer) = top["attention score, a sum over one head"];
    assert_eq!(
        (
            (score.exp2() / (c.attention.dim as f64).sqrt()).ceil(),
            layer
        ),
        (131.0, 27)
    );
    Ok(())
}

/// **Nor does one with its FP8 weights.** Every value has the limit that it has with the 16-bit
/// weights.
#[test]
fn no_prompt_makes_a_value_too_large_with_fp8_weights() -> Result<(), String> {
    let (c, sixteen) = (model_fp8()?, model()?);
    let (t, top) = (stored(&c)?, worst_case(&c, &stored(&c)?)?);
    let of_16_bits = worst_case(&sixteen, &stored(&sixteen)?)?;
    for (name, (x, layer)) in &top {
        let other = of_16_bits
            .get(name)
            .map_or("no such value".into(), |(x, _)| format!("2^{x:.2}"));
        println!(
            "{name}: at most 2^{x:.2} ({:.1}), layer {layer}; with 16-bit weights {other}",
            x.exp2()
        );
    }
    assert_eq!(
        top.len(),
        33,
        "the 31 kinds of value, and the two that only the 8-bit products have"
    );
    assert!(INSIDE
        .iter()
        .chain(&INSIDE_FP8)
        .all(|name| top.contains_key(name)));
    assert_eq!(too_large(&top), Vec::<&str>::new());
    // `docs/guarantee/05k-target-h100-qwen36-fp8.md` says the largest sum of these weights and the
    // largest between the layers. The state and the logits stay small too.
    let largest = |of: &str| top[of].0;
    let read = largest("sum of squares of a head read from the state");
    assert_eq!(
        INSIDE
            .iter()
            .chain(&INSIDE_FP8)
            .map(|name| largest(name))
            .fold(f64::MIN, f64::max),
        read
    );
    assert!((81.0..82.0).contains(&read), "2^{read}");
    assert!((62.0..63.0).contains(&largest("sum of squares between the layers")));
    assert!((40.0..41.0).contains(&largest("state")) && largest("logit").exp2() < 309.0);
    // No rounded row and no FP8 matrix enters these, so they are the 16-bit model's. The first is
    // far below 16,256, the limit of the H100's attention kernels.
    for name in [
        "attention score, a sum over one head",
        "query or key, normalized and rotated",
        "normed",
        "router's score",
        "shared expert's gate number",
        "number of a write gate or a decay",
    ] {
        assert_eq!(top[name], of_16_bits[name], "{name}");
    }
    let score =
        top["attention score, a sum over one head"].0.exp2() / (c.attention.dim as f64).sqrt();
    assert_eq!(score.ceil(), 131.0);
    // Planted: every weight's greatest element raised to 400 or more, which passes the attention
    // kernels' limit on the score; and the same FP8 tables with no row rounded (the 16-bit
    // configuration), which gives smaller bounds.
    let mut large = t.clone();
    large
        .values_mut()
        .for_each(|w| w.greatest = w.greatest.max(400.0));
    let past = worst_case(&c, &large)?["attention score, a sum over one head"]
        .0
        .exp2()
        / (c.attention.dim as f64).sqrt();
    assert!(past > f64::from(MOST_SCORE), "{past}");
    let plain = worst_case(&sixteen, &t)?;
    assert!([
        "key",
        "expert's gate or up",
        "mixer's projection and its partial sums",
        "state",
        "hidden"
    ]
    .iter()
    .all(|n| plain[n].0 < top[n].0));
    Ok(())
}

/// **Nor does a step of the drafter**, with the FP8 weights.
#[test]
fn no_prompt_makes_a_value_of_the_drafter_too_large() -> Result<(), String> {
    let c = model_fp8()?;
    let t = stored_drafter(&c)?;
    let top = follow(&c, &t, Net::Drafter)?;
    for (name, (x, layer)) in &top {
        println!("{name}: at most 2^{x:.2} ({:.1}), layer {layer}", x.exp2());
    }
    assert_eq!(
        top.len(),
        21,
        "the 33 kinds of value of the model, without the 12 that a recurrent layer makes"
    );
    assert_eq!(too_large(&top), Vec::<&str>::new());
    let largest = |of: &str| top[of].0;
    let score =
        largest("attention score, a sum over one head").exp2() / (c.attention.dim as f64).sqrt();
    assert_eq!(score.ceil(), 173.0);
    assert!(score < f64::from(MOST_SCORE));
    assert_eq!(
        top.values().map(|x| x.0).fold(f64::MIN, f64::max),
        largest("sum of squares between the layers")
    );
    assert!((61.0..62.0).contains(&largest("sum of squares between the layers")));
    assert!(largest("router's score").exp2() < 100.0);
    // Its row and its matrix are both rounded: with the model's head in 16 bits it would be 351 at
    // the most.
    assert!(
        (394.0..395.0).contains(&largest("logit").exp2()),
        "{}",
        largest("logit").exp2()
    );
    // Planted: with one weight so much larger the value that it makes passes its limit; without its
    // line there is no bound.
    for (role, log2, value) in [
        ("mtp.pre_fc_norm_embedding.weight", 60, "normed"),
        ("mtp.pre_fc_norm_hidden.weight", 60, "normed"),
        ("mtp.fc.weight", 60, "hidden"),
        ("mtp.layers.0.input_layernorm.weight", 60, "normed"),
        (
            "mtp.layers.0.self_attn.q_norm.weight",
            120,
            "attention score, a sum over one head",
        ),
        ("mtp.layers.0.self_attn.k_proj.weight", 60, "key"),
        (
            "mtp.layers.0.mlp.experts.down_proj",
            60,
            "expert's result and its partial sums",
        ),
        (
            "mtp.layers.0.mlp.shared_expert_gate.weight",
            60,
            "shared expert's gate number",
        ),
        ("mtp.norm.weight", 60, "logit"),
        (drafter::OWN_HEAD, 60, "logit"),
    ] {
        let (mut large, mut gone, by) = (t.clone(), t.clone(), 2f32.powi(log2));
        let s = large.get_mut(role).ok_or(format!("{role} has no entry"))?;
        *s = Sizes {
            least: s.least * by,
            greatest: s.greatest * by,
            row: s.row * by,
        };
        assert!(
            too_large(&follow(&c, &large, Net::Drafter)?).contains(&value),
            "{role}: {value}"
        );
        gone.remove(role);
        assert_eq!(
            follow(&c, &gone, Net::Drafter).err(),
            Some(format!("{role} has no entry"))
        );
    }
    Ok(())
}

/// **The rounding's own bound**, on rows made to grow: a number just above the middle of two codes
/// goes up to the next. A group's largest stays itself, a faint number may double, and the row's
/// 2-norm keeps to [`Rounded::two`], which is not far above the largest seen.
#[test]
fn a_rounded_row_grows_by_no_more_than_a_seventeenth_and_a_little() -> Result<(), String> {
    use coral_oracle::judge::stored::{e4m3_bits, e4m3_val};
    let round = |x: &[f64]| {
        let scale = x.iter().fold(FAINTEST, |a, x| a.max(x.abs())) / TOP_CODE;
        x.iter()
            .map(|x| f64::from(e4m3_val(e4m3_bits((x / scale) as f32))) * scale)
            .collect::<Vec<f64>>()
    };
    let two = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
    let exact = Rounded(128).two(1.0, 1.0) / (1.0 + 1.0 / QUANT_SLACK as f64);
    assert!((1.0588..1.0589).contains(&exact), "{exact}");
    let mut most = 0.0f64;
    // The largest number, then 127 just above the middle of code `c` and the next.
    for c in 0..126u8 {
        let middle = (f64::from(e4m3_val(c)) + f64::from(e4m3_val(c + 1))) / 2.0 * 1.000_001;
        let x = [&[TOP_CODE][..], &[middle; 127]].concat();
        let y = round(&x);
        assert_eq!(
            (y[0], y[1]),
            (TOP_CODE, f64::from(e4m3_val(c + 1))),
            "code {c}"
        );
        most = most.max(two(&y) / two(&x));
    }
    assert!((1.05..exact).contains(&most), "{most}");
    assert!(
        (1.99..2.0).contains(&(round(&[TOP_CODE, 0.000_977])[1] / 0.000_977)),
        "a faint number doubles"
    );
    Ok(())
}

/// Planted, one at a time: each value passes its limit by the weight that makes it. A convolution
/// weight four times larger, so that the values written to the state are, passes the state's limit
/// alone. A weight that is missing gives no bound, and one whose row norm is no number puts its
/// value past every limit.
#[test]
fn a_weight_that_is_too_large_is_seen() -> Result<(), String> {
    let c = model()?;
    let t = stored(&c)?;
    let name = |role: &str| {
        if role == "lm_head" {
            "lm_head.weight".into()
        } else {
            format!("model.language_model.{role}")
        }
    };
    let with = |role: &str, change: &dyn Fn(&mut Sizes)| {
        let mut t = t.clone();
        change(
            t.get_mut(&name(role))
                .ok_or(format!("{role} has no entry"))?,
        );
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
        with(role, &times).map(|top| too_large(&top))
    };
    // Layer 37 is recurrent, layer 31 attends.
    assert_eq!(
        past("layers.37.linear_attn.conv1d.weight", 0)?,
        Vec::<&str>::new()
    );
    assert_eq!(past("layers.37.linear_attn.conv1d.weight", 2)?, ["state"]);
    for (value, role, log2) in [
        ("hidden", "layers.39.mlp.experts.down_proj", 24),
        (
            "sum of squares between the layers",
            "layers.39.mlp.experts.down_proj",
            40,
        ),
        ("normed", "layers.19.input_layernorm.weight", 12),
        (
            "query, key or value before the convolution",
            "layers.38.linear_attn.in_proj_qkv.weight",
            40,
        ),
        (
            "gate of a recurrent layer's output",
            "layers.38.linear_attn.in_proj_z.weight",
            40,
        ),
        (
            "number of a write gate or a decay",
            "layers.37.linear_attn.in_proj_a.weight",
            40,
        ),
        (
            "exponents of a chunk's decays, added",
            "layers.17.linear_attn.A_log",
            5,
        ),
        (
            "exponents of a chunk's decays, added",
            "layers.0.linear_attn.dt_bias",
            126 - 5,
        ),
        ("convolution", "layers.37.linear_attn.conv1d.weight", 40),
        (
            "sum of squares of a recurrent query or key",
            "layers.37.linear_attn.conv1d.weight",
            60,
        ),
        ("state", "layers.37.linear_attn.in_proj_qkv.weight", 4),
        (
            "sum inside the state's kernels",
            "layers.37.linear_attn.conv1d.weight",
            90,
        ),
        (
            "read from the state",
            "layers.37.linear_attn.conv1d.weight",
            8,
        ),
        (
            "sum of squares of a head read from the state",
            "layers.37.linear_attn.conv1d.weight",
            30,
        ),
        (
            "read from the state, normalized",
            "layers.34.linear_attn.norm.weight",
            42,
        ),
        (
            "gated output of a recurrent layer",
            "layers.38.linear_attn.norm.weight",
            40,
        ),
        (
            "query and its gate",
            "layers.23.self_attn.q_proj.weight",
            40,
        ),
        ("key", "layers.31.self_attn.k_proj.weight", 40),
        ("value", "layers.31.self_attn.v_proj.weight", 40),
        (
            "sum of squares of a query's head",
            "layers.23.self_attn.q_proj.weight",
            60,
        ),
        (
            "sum of squares of a key's head",
            "layers.31.self_attn.k_proj.weight",
            60,
        ),
        (
            "query or key, normalized and rotated",
            "layers.35.self_attn.k_norm.weight",
            42,
        ),
        (
            "attention score, a sum over one head",
            "layers.27.self_attn.q_norm.weight",
            120,
        ),
        (
            "attention's sum of values, before the division",
            "layers.31.self_attn.v_proj.weight",
            110,
        ),
        (
            "mixer's projection and its partial sums",
            "layers.31.self_attn.o_proj.weight",
            40,
        ),
        ("router's score", "layers.0.mlp.gate.weight", 40),
        (
            "expert's gate or up",
            "layers.39.mlp.experts.gate_up_proj",
            40,
        ),
        (
            "expert's activation",
            "layers.36.mlp.shared_expert.up_proj.weight",
            40,
        ),
        (
            "expert's result and its partial sums",
            "layers.34.mlp.shared_expert.down_proj.weight",
            30,
        ),
        (
            "shared expert's gate number",
            "layers.4.mlp.shared_expert_gate.weight",
            40,
        ),
        ("experts' sum", "layers.39.mlp.experts.down_proj", 24),
        ("logit", "lm_head", 40),
    ] {
        assert!(past(role, log2)?.contains(&value), "{value}: {role}");
    }
    let endless = with("layers.7.mlp.gate.weight", &|s| s.row = f32::NAN)?;
    assert_eq!(too_large(&endless), ["router's score"]);
    let mut gone = t.clone();
    gone.remove(&name("layers.7.mlp.gate.weight"));
    assert_eq!(
        worst_case(&c, &gone).err(),
        Some("model.language_model.layers.7.mlp.gate.weight has no entry".into())
    );
    Ok(())
}
