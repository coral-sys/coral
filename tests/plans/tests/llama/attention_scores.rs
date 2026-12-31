//! **How large a scaled attention score `q.k / sqrt(128)` of the pinned Llama 3.1 8B can get, for
//! any prompt**: at most 14,876. An attention kernel adds a score in 32 bits, so a very large one
//! is off by more than the kernel's bound allows.
//!
//! A normalized row `x` has 2-norm at most `sqrt(4096)`. The norm's weight `w`, a head's 128 rows
//! `W` of the query or key projection and the rotation follow. What each operator may store beside
//! its exact result is what the rule allows that its kernels are tested by ([`Allowed`]): the
//! norm's error is a share of its row's largest element, on every element, and meets `W` without
//! `w`. So three numbers a head are needed, `||W diag(w)||_2`, `||W||_2` and the largest column of
//! `W`: `data/llama31_8b_head_norms.tsv`, each rounded up.
//!
//! The bound is of `sum |q_i k_i| / sqrt(128)`, which no score and no partial sum of one exceeds.
//! It rests on the rotary table's elements being those of a rotation to half a bf16 step (the
//! premise ROPE-T, `tests/rope_file.rs`), and on finite hidden values (`worst_case_sizes.rs`). It
//! says nothing of another checkpoint.
//!
//! - **The scan** (`the_checkpoint_gives_the_norms`, ignored: it reads the files) holds the table
//!   to the pinned checkpoint. By name, with `--release`: the two variables of
//!   `worst_case_sizes.rs`, then `cargo test --release -p coral-test-plans --test llama
//!   attention_scores::the_checkpoint_gives_the_norms -- --ignored --nocapture`.
//! - **The fast tests** compute the bound from the table and plant what must move it.
use super::pinned::{bf16_numbers, hex, Allowed};
use super::two_norm::{below, gram};
use super::worst_case_sizes::{largest, model, pinned_checkpoint, table, Pinned, TABLE_SHA256};
use coral_model_llama31::Config;
use coral_tcb::digest::sha256;
use std::collections::BTreeMap;

/// The norms and their SHA-256.
const NORMS: &str = include_str!("../../data/llama31_8b_head_norms.tsv");
const NORMS_SHA256: &str = "09c930a9f1221fa0cc2a9e6a80aecf60b61a433b733f2e0b844ab4af1985e51d";

/// The largest score up to which the H100's attention kernel is taken to be right at heads of 128,
/// as its contract states it.
const H100_LIMIT: f64 = coral_kernel_h100::contracts::paged::attention::MOST_SCORE as f64;

/// The width of a head.
const HEAD: usize = 128;

/// The queries' or the keys' projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Side {
    Query,
    Key,
}

impl Side {
    const BOTH: [Side; 2] = [Side::Query, Side::Key];

    /// Its letter in the table and in the weights' names.
    fn letter(self) -> &'static str {
        match self {
            Side::Query => "q",
            Side::Key => "k",
        }
    }

    fn heads(self, c: &Config) -> usize {
        match self {
            Side::Query => c.heads as usize,
            Side::Key => c.kv_heads as usize,
        }
    }
}

/// One head's 128 rows `W` of a projection, with the weight `w` of the norm before it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Head {
    /// `||W diag(w)||_2`.
    weighted: f64,
    /// `||W||_2`.
    plain: f64,
    /// The largest 2-norm of a column of `W`.
    column: f64,
}

/// Each layer's heads.
type Heads = BTreeMap<(usize, Side), Vec<Head>>;

/// The norms that `text` states for `c`: every head once, in order.
fn heads(c: &Config, text: &str) -> Result<Heads, String> {
    let mut out = Heads::new();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    for layer in 0..c.layers as usize {
        for side in Side::BOTH {
            for head in 0..side.heads(c) {
                let line = lines
                    .next()
                    .ok_or(format!("no line for layer {layer}, {side:?} head {head}"))?;
                let of = line
                    .strip_prefix(&format!("{layer}\t{}\t{head}\t", side.letter()))
                    .ok_or(format!(
                        "{line:?} is not layer {layer}, {side:?} head {head}"
                    ))?;
                let numbers: Vec<f64> = of.split('\t').filter_map(|x| x.parse().ok()).collect();
                let [weighted, plain, column] = numbers[..] else {
                    return Err(format!("{line:?}: not three numbers"));
                };
                if [weighted, plain, column]
                    .iter()
                    .any(|x| !x.is_finite() || *x <= 0.0)
                {
                    return Err(format!("{line:?}: a norm that is no size"));
                }
                out.entry((layer, side)).or_default().push(Head {
                    weighted,
                    plain,
                    column,
                });
            }
        }
    }
    lines
        .next()
        .map_or(Ok(out), |l| Err(format!("{l:?}: one line too many")))
}

/// The norm's, the projections' and the rotation's.
fn allowed() -> [Allowed; 3] {
    ["coral/rms-norm", "coral/matmul", "coral/rotate"].map(|id| Allowed::by_rule(id, &[]))
}

/// **The largest 2-norm of each head's rotated query or key**, for rows `heads` after a norm whose
/// weight's largest element is `big`.
fn turned(heads: &[Head], big: f64, hidden: f64, [norm, product, turn]: [Allowed; 3]) -> Vec<f64> {
    // The normalized row is `x`, `||x|| <= sqrt(hidden)`, and `y = diag(w) x` has its largest
    // element at `j`: `t` is the share of its most, `sqrt(hidden) big`. That element meets column
    // `j` of `W`, and the row's share of the error, `t` times its most on all `hidden` elements,
    // meets `W`; the rest of `x` has at most `sqrt(1 - t^2)` of its norm left. The largest value of
    // `t a + sqrt(1 - t^2) b` over `t` is `hypot(a, b)`.
    let after = |h: &Head| {
        let a = (1.0 + norm.own) * big * h.column + hidden.sqrt() * norm.row * big * h.plain;
        hidden.sqrt() * a.hypot((1.0 + norm.own) * h.weighted)
    };
    let exact: Vec<f64> = heads.iter().map(after).collect();
    // The product's row is all heads; no element of it is larger than its head's 2-norm.
    let row = exact.iter().copied().fold(0.0, f64::max);
    let stored = |x: &f64| (1.0 + product.own) * x + (HEAD as f64).sqrt() * product.row * row;
    exact
        .iter()
        .map(|x| stored(x) * turn.rotation_growth_bound())
        .collect()
}

/// **The largest scaled score**, with its layer and query head: `bigs` are the largest elements of
/// the layers' norm weights.
fn largest_score(
    c: &Config,
    heads: &Heads,
    bigs: &[f64],
    allowed: [Allowed; 3],
) -> Result<(f64, usize, usize), String> {
    let mut top = (0.0, 0, 0);
    for (layer, big) in bigs.iter().enumerate() {
        let of = |side| -> Result<Vec<f64>, String> {
            let all = heads
                .get(&(layer, side))
                .ok_or(format!("layer {layer} has no {side:?} heads"))?;
            Ok(turned(all, *big, c.hidden as f64, allowed))
        };
        let (q, k) = (of(Side::Query)?, of(Side::Key)?);
        for (h, q) in q.iter().enumerate() {
            let score = q * k[h / (c.heads / c.kv_heads) as usize] / (HEAD as f64).sqrt();
            if score.is_nan() || score > top.0 {
                top = (score, layer, h);
            }
        }
    }
    Ok(top)
}

/// The committed norms, and the largest element of each layer's norm weight from the weights'
/// table.
fn stored(c: &Config) -> Result<(Heads, Vec<f64>), String> {
    let digest = hex(&sha256(NORMS.as_bytes()));
    if digest != NORMS_SHA256 {
        return Err(format!(
            "data/llama31_8b_head_norms.tsv has SHA-256 {digest}, not the pinned {NORMS_SHA256}"
        ));
    }
    if !NORMS
        .lines()
        .take_while(|l| l.starts_with('#'))
        .any(|l| l.ends_with(TABLE_SHA256))
    {
        return Err("the norms are of another table of weights".into());
    }
    let t = table()?;
    let big = |i| largest(&t, &format!("model.layers.{i}.input_layernorm.weight"));
    Ok((
        heads(c, NORMS)?,
        (0..c.layers).map(big).collect::<Result<_, _>>()?,
    ))
}

/// **No prompt gives this model a scaled score above 14,876**, which is below the limit that the
/// H100's attention kernel is stated for.
#[test]
fn no_prompt_gives_a_very_large_attention_score() -> Result<(), String> {
    let c = model()?.config;
    let (heads, bigs) = stored(&c)?;
    let (score, layer, head) = largest_score(&c, &heads, &bigs, allowed())?;
    println!("the largest scaled score: {score:.2}, in layer {layer} by query head {head}");
    assert_eq!((score.ceil(), layer, head), (14_876.0, 0, 31));
    assert!(
        score < H100_LIMIT,
        "{score} is over the limit of the H100's attention kernel"
    );
    // Exact operators would leave it at 5,424.
    let exact = [Allowed::default(); 3];
    let weighted = |side, h: usize| heads[&(0, side)][h].weighted;
    let by_hand = 4096.0 * weighted(Side::Query, 2) * weighted(Side::Key, 0) / 128f64.sqrt();
    let (least, ..) = largest_score(&c, &heads, &bigs, exact)?;
    assert!(by_hand <= least && least < score, "{by_hand} {least}");
    assert_eq!(by_hand.ceil(), 5_424.0);
    Ok(())
}

/// Planted, one at a time: an operator that may be off by more moves the bound, and so does each of
/// a head's three norms and the norm weight's largest element; a table with a line missing, in
/// another order, one too many or with a norm that is no size is refused.
#[test]
fn what_makes_a_score_larger_moves_the_bound() -> Result<(), String> {
    let c = model()?.config;
    let (heads, bigs) = stored(&c)?;
    let score = |heads: &Heads, bigs: &[f64], a| largest_score(&c, heads, bigs, a).map(|s| s.0);
    let right = score(&heads, &bigs, allowed())?;
    for n in 0..3 {
        let mut a = allowed();
        a[n].own += 0.5f64.powi(7);
        assert!(
            score(&heads, &bigs, a)? > right * 1.01,
            "one unit more in operator {n}"
        );
        a = allowed();
        a[n].row = if a[n].row == 0.0 {
            0.5f64.powi(8)
        } else {
            4.0 * a[n].row
        };
        assert!(
            score(&heads, &bigs, a)? > right * 1.05,
            "a larger share of the row in operator {n}"
        );
    }
    let change: [fn(&mut Head); 3] = [
        |h| h.weighted *= 4.0,
        |h| h.plain *= 4.0,
        |h| h.column *= 4.0,
    ];
    for (n, change) in change.into_iter().enumerate() {
        for at in [(0, Side::Query, 31), (0, Side::Key, 7)] {
            let mut heads = heads.clone();
            change(&mut heads.get_mut(&(at.0, at.1)).ok_or("the layer")?[at.2]);
            assert!(
                score(&heads, &bigs, allowed())? > right * 1.2,
                "norm {n} of {at:?}"
            );
        }
    }
    let mut bigs = bigs;
    bigs[0] *= 2.0;
    assert!(
        score(&heads, &bigs, allowed())? > right * 1.5,
        "the norm weight's largest element"
    );
    let lines: Vec<&str> = NORMS.lines().collect();
    let read = |lines: &[&str]| self::heads(&c, &lines.join("\n")).map(|_| ()).err();
    assert_eq!(read(&lines), None);
    let mut turned = lines.clone();
    turned.swap(5, 6);
    let zero = lines[2].rsplit_once('\t').ok_or("a line")?.0.to_string() + "\t0";
    let mut no_size = lines.clone();
    no_size[2] = &zero;
    for (lines, why) in [
        (
            lines[..lines.len() - 1].to_vec(),
            "no line for layer 31, Key head 7",
        ),
        (turned, "is not layer 0, Query head 3"),
        (
            [&lines[..], &lines[lines.len() - 1..]].concat(),
            "one line too many",
        ),
        (no_size, "a norm that is no size"),
    ] {
        let said = read(&lines).ok_or(format!("{why}: passed"))?;
        assert!(said.contains(why), "{said}");
    }
    Ok(())
}

/// Why `stated` are not the norms of the head's rows `a` after the norm weight `w`, rounded up in
/// the fifth place.
fn not_the_norms(stated: &Head, a: &[f64], w: &[f64]) -> Option<String> {
    const PLACE: f64 = 1e-5;
    let weighted: Vec<f64> = a
        .chunks(w.len())
        .flat_map(|r| r.iter().zip(w).map(|(x, w)| x * w))
        .collect();
    let column = (0..w.len())
        .map(|j| {
            a.iter()
                .skip(j)
                .step_by(w.len())
                .map(|x| x * x)
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
        .sqrt();
    for (what, a, x) in [
        ("weighted", &weighted[..], stated.weighted),
        ("plain", a, stated.plain),
    ] {
        let gram = gram(a, HEAD);
        if !below(&gram, x) || below(&gram, x - 1.01 * PLACE) {
            return Some(format!("the {what} norm is not {x}"));
        }
    }
    (stated.column < column || stated.column > column + 1.01 * PLACE)
        .then(|| format!("the largest column is {column}"))
}

/// A matrix of known norms passes with them, and with none of them a little smaller or larger.
#[test]
fn the_scan_knows_a_norm() {
    // Row `i` has one element, at place `i`: 3 in row 5, 1 in the others; the weight halves place 5
    // and has 1.25 at place 9.
    let width = 200;
    let mut a = vec![0.0; HEAD * width];
    (0..HEAD).for_each(|i| a[i * width + i] = if i == 5 { 3.0 } else { 1.0 });
    let mut w = vec![1.0; width];
    (w[5], w[9]) = (0.5, 1.25);
    let up = 1e-6;
    let right = Head {
        weighted: 1.5 + up,
        plain: 3.0 + up,
        column: 3.0 + up,
    };
    assert_eq!(not_the_norms(&right, &a, &w), None);
    let change: [fn(&mut Head, f64); 3] = [
        |h, x| h.weighted += x,
        |h, x| h.plain += x,
        |h, x| h.column += x,
    ];
    for (n, change) in change.into_iter().enumerate() {
        for by in [-1e-4, 1e-4] {
            let mut wrong = right;
            change(&mut wrong, by);
            assert!(
                not_the_norms(&wrong, &a, &w).is_some(),
                "norm {n} off by {by}"
            );
        }
    }
}

/// **The scan**: the pinned checkpoint, read as the server reads it, has the committed norms.
#[test]
#[ignore = "reads the 16 GB checkpoint, which the checks on main do not hold"]
fn the_checkpoint_gives_the_norms() -> Result<(), String> {
    let c = model()?.config;
    let (heads, _) = stored(&c)?;
    let (files, ..): Pinned = pinned_checkpoint()?;
    let numbers = |name: String| -> Result<Vec<f64>, String> {
        let at = files.iter().find_map(|f| {
            (0..f.count())
                .find(|&i| f.entry(i).name == name.as_bytes())
                .map(|i| f.tensor(i))
        });
        Ok(bf16_numbers(at.ok_or(format!("{name} is in no file"))?)
            .map(f64::from)
            .collect())
    };
    let layer = |i: usize| -> Result<Vec<String>, String> {
        let w = numbers(format!("model.layers.{i}.input_layernorm.weight"))?;
        let mut bad = vec![];
        for side in Side::BOTH {
            let all = numbers(format!(
                "model.layers.{i}.self_attn.{}_proj.weight",
                side.letter()
            ))?;
            let of = all
                .chunks(HEAD * w.len())
                .zip(&heads[&(i, side)])
                .enumerate();
            bad.extend(of.filter_map(|(h, (a, s))| {
                not_the_norms(s, a, &w).map(|e| format!("layer {i}, {side:?} head {h}: {e}"))
            }));
        }
        Ok(bad)
    };
    let layers: Vec<usize> = (0..c.layers as usize).collect();
    let mut bad = vec![];
    for some in layers.chunks(8) {
        let found = std::thread::scope(|s| {
            let running: Vec<_> = some.iter().map(|&i| s.spawn(move || layer(i))).collect();
            running
                .into_iter()
                .map(|t| t.join().unwrap_or(Err("a scan panicked".into())))
                .collect::<Result<Vec<_>, _>>()
        })?;
        bad.extend(found.into_iter().flatten());
    }
    assert_eq!(bad, Vec::<String>::new());
    println!(
        "== {} heads have the committed norms",
        heads.values().map(Vec::len).sum::<usize>()
    );
    Ok(())
}
