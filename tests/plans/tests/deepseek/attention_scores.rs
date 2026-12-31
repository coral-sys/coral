//! **How large a scaled attention score of a pinned DeepSeek-V2-Lite can get, for any prompt**: at
//! most 7,068 with the base checkpoint's weights and 7,012 with the chat checkpoint's, by a kernel
//! that stores each result within the rule that it is tested by. The H100's latent attention is
//! derived for scores up to 7,256 ([`LIMIT`]).
//!
//! What is bounded is `gain^2 / sqrt(192) * sum |q_i k_i|` over both parts of a score, the 512
//! products of the absorbed query with the latent and the 64 of the turned parts, which no score
//! and no partial sum of one exceeds.
//!
//! A normalized row is `x = D u` with `D` the norm's weight and `|u|_2` at most `sqrt(2048)`,
//! whatever the layers before gave. A matrix `M` on it gives at most `|M D|_2 |u|_2`. What a stored
//! result may be off by comes from its operator's rule ([`Allowed`]): a share of itself, and one of
//! its row's largest number, which may lie on each number of the row at once. Two things keep the
//! second share from being counted too high ([`Matrix::on`]):
//!
//! - the row's largest number stands at one place `j`, so weight `j` and column `j` of `M` go
//!   together, and the rest of the row has what is left of its 2-norm;
//! - numbers that are each at most 1 give at most `sqrt(sum d)` through `M`, for any `d > 0` with
//!   `diag(d) - M'M` positive semidefinite. The table has it for `d` in proportion to the 2-norms
//!   of the columns.
//!
//! **After layer 0 the norm is fused with the sum before it**, which no output holds. The rule of
//! the tests (`tools/coral-oracle`) allows such a norm what two roundings of that sum may move it,
//! beside its own line: a 64th of each number itself ([`Rules::hidden`]). A share of itself goes
//! into `u`, so it stretches a query and a key by no more.
//!
//! **Layer 0 reads the embeddings of the words and no other row**, so there the table has the
//! largest over all 102,400 words. By matrices alone its bound would be past the limit, by a row
//! that no word gives.
//!
//! It rests on finite hidden values (`worst_case_sizes`), and says nothing of a third checkpoint or
//! of how accurate a kernel is.
//!
//! - **The scan** (`the_checkpoint_gives_the_norms`, ignored: it reads the files) holds each table
//!   to its pinned checkpoint, by the command in [`weights`](super::weights) with this test's name.
//! - **The fast tests** compute both bounds from the tables, and plant in the base checkpoint's
//!   what must move it.
use super::pinned::{bf16_numbers, digest, hex, pinned_file, weight_pins, Allowed};
use super::two_norm::{below, gram};
use super::weights::{model, stored, Checkpoint, CHECKPOINTS};
use coral_kernel_h100::contracts::paged::latent_split::MOST_SCORE;
use coral_kernel_h100::pools::{latent_scale, LATENT_16};
use coral_model_deepseek2::config::DeepSeekConfig;
use coral_tcb::digest::sha256;
use std::collections::BTreeMap;

/// The largest score up to which the H100's latent attention is taken to be right, as its contract
/// states it.
const LIMIT: f64 = MOST_SCORE as f64;

/// **What a matrix makes of a stored normalized row**, each number not below the exact one.
#[derive(Clone, Debug, PartialEq)]
enum Matrix {
    /// Of any row.
    Any {
        /// `|M D|_2`.
        weighted: f64,
        /// The most that numbers of at most 1 give through `M`.
        spread: f64,
        /// The places that a row's largest number may stand at, without those that another one
        /// beats in both: the 2-norm of the column times the weight, and the weight.
        places: Vec<[f64; 2]>,
    },
    /// Of the words' rows, in layer 0.
    Words {
        /// The largest `|M x|_2` of one.
        most: f64,
        /// `|M|_2`.
        plain: f64,
    },
}

/// The rows of a layer's norm.
#[derive(Clone, Copy, Debug)]
struct Rows {
    /// The most of `|u|_2`.
    root: f64,
    /// The largest weight of the norm; in layer 0 the largest number of a word's row.
    largest: f64,
    /// The largest 2-norm of a word's row; not read in another layer.
    two: f64,
}

impl Rows {
    /// The 2-norm of what a stored word's row is off by.
    fn off(self, norm: Allowed) -> f64 {
        norm.own * self.two + self.root * norm.row * self.largest
    }
}

impl Matrix {
    /// **The largest 2-norm of `M x`**, `x` a row as a kernel stored it.
    fn largest_product_norm(&self, rows: Rows, norm: Allowed) -> f64 {
        match self {
            // The largest number is a share `t` of its most, `root * weight j`. It meets column
            // `j`, and its share of the error meets `M`; the rest of `u` has at most
            // `sqrt(1 - t^2)` of its norm. The largest `t a + sqrt(1 - t^2) b` over `t` is
            // `hypot(a, b)`.
            Matrix::Any {
                weighted,
                spread,
                places,
            } => {
                let at = |[column, weight]: &[f64; 2]| {
                    (1.0 + norm.own) * column + norm.row * spread * weight
                };
                rows.root
                    * places
                        .iter()
                        .map(at)
                        .fold(0.0, f64::max)
                        .hypot((1.0 + norm.own) * weighted)
            }
            Matrix::Words { most, plain } => most + plain * rows.off(norm),
        }
    }
}

/// One query head.
#[derive(Clone, Debug, PartialEq)]
struct Head {
    /// Its rows of the queries' weight for the part that turns, and for the part that stays.
    turned: Matrix,
    still: Matrix,
    /// The rows for the part that stays followed by the head's key rows, which the kernel moves
    /// onto the query; and the same with each row times the weight of the latent's norm.
    moved: Matrix,
    scaled: Matrix,
    /// The 2-norm of those key rows, and with the weights.
    back: [f64; 2],
}

/// One layer.
#[derive(Clone, Debug, PartialEq)]
struct Layer {
    /// The largest 2-norm and 1-norm of a row of the queries' weight and of the latent's and the
    /// key's, on normalized rows; in layer 0 the largest number of a word's product, and a row's
    /// 2-norm.
    elements: [[f64; 2]; 2],
    /// The rows of the part of the key that turns.
    key: Matrix,
    heads: Vec<Head>,
    /// The words' rows: the largest 2-norm and the largest number.
    words: Option<[f64; 2]>,
}

/// The layers that `text` states for `c`: every line once, in order.
fn layers(c: &DeepSeekConfig, text: &str) -> Result<Vec<Layer>, String> {
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let mut line = |layer: u64, name: &str| -> Result<Vec<&str>, String> {
        let l = lines
            .next()
            .ok_or(format!("no line for layer {layer}, {name}"))?;
        let of = l
            .strip_prefix(&format!("{layer}\t{name}\t"))
            .ok_or(format!("{l:?} is not layer {layer}, {name}"))?;
        Ok(of.split('\t').collect())
    };
    let number = |s: &str| {
        s.parse::<f64>()
            .ok()
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or(format!("{s:?}: a norm that is no size"))
    };
    let two = |of: &[&str]| match of {
        [a, b] => Ok([number(a)?, number(b)?]),
        _ => Err(format!("{of:?}: not two numbers")),
    };
    let matrix = |layer: u64, of: Vec<&str>| {
        let [a, b] = two(&of[..of.len().min(2)])?;
        if layer == 0 {
            return if of.len() == 2 {
                Ok(Matrix::Words { most: a, plain: b })
            } else {
                Err(format!("{of:?}: a word's row has no place"))
            };
        }
        let places = of.get(2).ok_or(format!("{of:?}: no place"))?;
        let places = places
            .split(';')
            .map(|p| two(&p.split(',').collect::<Vec<_>>()))
            .collect::<Result<_, _>>()?;
        Ok(Matrix::Any {
            weighted: a,
            spread: b,
            places,
        })
    };
    let mut out = vec![];
    for l in 0..c.layers {
        let words = if l == 0 {
            Some(two(&line(l, "words")?)?)
        } else {
            None
        };
        let elements = [two(&line(l, "rows.query")?)?, two(&line(l, "rows.key")?)?];
        let key = matrix(l, line(l, "key")?)?;
        let mut heads = vec![];
        for h in 0..c.heads {
            let mut of = |part: &str| matrix(l, line(l, &format!("{h}.{part}"))?);
            let [turned, still, moved, scaled] =
                [of("turned")?, of("still")?, of("moved")?, of("scaled")?];
            heads.push(Head {
                turned,
                still,
                moved,
                scaled,
                back: [0.0; 2],
            });
        }
        for (h, head) in heads.iter_mut().enumerate() {
            head.back = two(&line(l, &format!("{h}.back"))?)?;
        }
        out.push(Layer {
            elements,
            key,
            heads,
            words,
        });
    }
    lines
        .next()
        .map_or(Ok(out), |l| Err(format!("{l:?}: one line too many")))
}

/// What the operators on the way to a score may store beside their exact results: the norms', the
/// products', the cosines' and sines', the turn's.
#[derive(Clone, Copy, Debug)]
struct Rules {
    norm: Allowed,
    product: Allowed,
    angle: Allowed,
    turn: Allowed,
    /// What a number of a norm may be off by beside its line, as a share of itself, for the hidden
    /// sum that the norm is fused with.
    hidden: f64,
}

fn rules() -> Rules {
    let [norm, product, angle, turn] = [
        "coral/rms-norm",
        "coral/matmul",
        "coral/turn-cos",
        "coral/rotate-pairs",
    ]
    .map(|id| Allowed::by_rule(id, &[]));
    Rules {
        norm,
        product,
        angle,
        turn,
        hidden: 1.0 / 64.0,
    }
}

/// **The largest scaled score**, with its layer and head: `largest` are the largest weights of each
/// layer's two norms, the hidden row's and the latent's.
fn largest_score(
    c: &DeepSeekConfig,
    layers: &[Layer],
    largest: &[[f64; 2]],
    r: Rules,
) -> (f64, usize, usize) {
    let [hidden, latent, nope, rope] =
        [c.hidden, c.latent_dim, c.nope_dim, c.rope_dim].map(|n| (n as f64).sqrt());
    let scale = f64::from(latent_scale(&LATENT_16));
    // A head's turned part: the cosine and the sine are each off by their row's share of at most 1,
    // and a unit of an f32. Then the turn stores the head.
    let turn = (1.0 + 2f64.sqrt() * (r.angle.row + 0.5f64.powi(20)))
        * (1.0 + r.turn.own + rope * r.turn.row);
    let mut top = (0.0, 0, 0);
    for (l, (layer, [w, of_latent])) in layers.iter().zip(largest).enumerate() {
        let first = match layer.words {
            Some(_) => r.norm,
            None => Allowed {
                own: r.norm.own + r.hidden,
                ..r.norm
            },
        };
        let rows = match layer.words {
            Some([two, number]) => Rows {
                root: hidden,
                largest: number,
                two,
            },
            None => Rows {
                root: hidden,
                largest: *w,
                two: 0.0,
            },
        };
        // The largest number of a product's exact row, all heads or both parts of it.
        let element = |[a, b]: [f64; 2]| match layer.words {
            Some(_) => a + b * rows.off(first),
            None => hidden * ((1.0 + first.own) * a + first.row * rows.largest * b),
        };
        let (of_query, of_key) = (element(layer.elements[0]), element(layer.elements[1]));
        let stored = |two: f64, root: f64, row: f64| {
            (1.0 + r.product.own) * two + root * r.product.row * row
        };
        let key = stored(layer.key.largest_product_norm(rows, first), rope, of_key) * turn;
        // Each head's part that stays: what its product is off by, and the 2-norm of what the key
        // rows make of the stored one.
        let still: Vec<(f64, f64)> = (layer.heads.iter())
            .map(|h| {
                let off = r.product.own * h.still.largest_product_norm(rows, first)
                    + nope * r.product.row * of_query;
                (
                    off,
                    h.moved.largest_product_norm(rows, first) + h.back[0] * off,
                )
            })
            .collect();
        let of_moved = still.iter().map(|s| s.1).fold(0.0, f64::max);
        for (i, (h, (off, moved))) in layer.heads.iter().zip(&still).enumerate() {
            let query = stored(h.turned.largest_product_norm(rows, first), rope, of_query) * turn;
            // The latent is a normalized row of its own: number `i` is at most weight `i` times its
            // share of `sqrt(512)`, off by its own part and by one of the row's largest.
            let off_moved = r.product.own * moved + latent * r.product.row * of_moved;
            let scaled = h.scaled.largest_product_norm(rows, first)
                + h.back[1] * off
                + of_latent * off_moved;
            let other = latent * (1.0 + r.norm.own) * scaled
                + (moved + off_moved) * latent * latent * r.norm.row * of_latent;
            let score = scale * (query * key + other);
            if score.is_nan() || score > top.0 {
                top = (score, l, i);
            }
        }
    }
    top
}

/// The committed norms of `of`, and each layer's largest weights from the table of the weights.
fn stored_norms(
    c: &DeepSeekConfig,
    of: &Checkpoint,
) -> Result<(Vec<Layer>, Vec<[f64; 2]>), String> {
    let digest = hex(&sha256(of.norms.text.as_bytes()));
    if digest != of.norms.sha256 {
        return Err(format!(
            "{} has SHA-256 {digest}, not the pinned {}",
            of.norms.file, of.norms.sha256
        ));
    }
    let norms = of.norms.text;
    if norms.lines().next() != Some(of.norms.head) {
        return Err(format!(
            "{} does not begin with {:?}",
            of.norms.file, of.norms.head
        ));
    }
    let t = stored(c, of)?;
    let of = |l: u64, name: &str| {
        let name = format!("model.layers.{l}.{name}.weight");
        t.get(&name)
            .map(|s| s.largest())
            .ok_or(format!("{name} has no entry"))
    };
    let largest = (0..c.layers).map(|l| {
        Ok([
            of(l, "input_layernorm")?,
            of(l, "self_attn.kv_a_layernorm")?,
        ])
    });
    Ok((layers(c, norms)?, largest.collect::<Result<_, String>>()?))
}

/// **No prompt gives a scaled score above the one that the guarantee states of each checkpoint,
/// under the limit**, with every result of a step as far off as its rule allows. Layer 0 stays
/// below 1,700.
#[test]
fn no_prompt_gives_a_score_past_the_kernels_limit() -> Result<(), String> {
    let c = model()?;
    assert_eq!(
        [
            c.hidden,
            c.heads,
            c.nope_dim,
            c.rope_dim,
            c.latent_dim,
            c.layers
        ],
        [2048, 16, 128, 64, 512, 27]
    );
    for of in &CHECKPOINTS {
        let (layers, largest) = stored_norms(&c, of)?;
        let (score, layer, head) = largest_score(&c, &layers, &largest, rules());
        println!(
            "{}: the largest scaled score: {score:.1}, in layer {layer} by query head {head}",
            of.name
        );
        assert_eq!(
            (score.ceil(), layer, head),
            (of.score, 25, 8),
            "{}",
            of.name
        );
        assert!(
            score < LIMIT,
            "{score} is over the limit of the H100's latent attention"
        );
        let (first, ..) = largest_score(&c, &layers[..1], &largest[..1], rules());
        assert!(first < 1_700.0, "layer 0: {first}");
        by_hand(&c, &layers, &largest, score)?;
    }
    Ok(())
}

/// Exact operators, by hand, against the bound `score` of the whole: the turned part of layer 25's
/// head 8.
fn by_hand(
    c: &DeepSeekConfig,
    layers: &[Layer],
    largest: &[[f64; 2]],
    score: f64,
) -> Result<(), String> {
    let none = Allowed::default();
    let (exact, ..) = largest_score(
        c,
        layers,
        largest,
        Rules {
            norm: none,
            product: none,
            angle: none,
            turn: none,
            hidden: 0.0,
        },
    );
    let (Matrix::Any { weighted: q, .. }, Matrix::Any { weighted: k, .. }) =
        (&layers[25].heads[8].turned, &layers[25].key)
    else {
        return Err("layer 25 is not of the words".into());
    };
    let by_hand = 2048.0 * q * k * 1.589_626_165 / 192f64.sqrt();
    assert!(by_hand < exact && exact < score / 2.0, "{by_hand} {exact}");
    Ok(())
}

/// Planted, one at a time: an operator that may be off by more moves the bound, and a norm with
/// twice its share of the row, or a 16th for the hidden sum, passes the limit. Each number of a
/// head in the layer that decides moves it too, doubled, and so does each norm's largest weight. A
/// table with a line missing, in another order, one too many or with a norm that is no size is
/// refused.
#[test]
fn what_makes_a_score_larger_moves_the_bound() -> Result<(), String> {
    let c = model()?;
    let base = &CHECKPOINTS[0];
    let (layers, largest) = stored_norms(&c, base)?;
    let score = |layers: &[Layer], largest: &[[f64; 2]], r| largest_score(&c, layers, largest, r).0;
    let right = score(&layers, &largest, rules());
    let of: [fn(&mut Rules) -> &mut Allowed; 4] = [
        |r| &mut r.norm,
        |r| &mut r.product,
        |r| &mut r.angle,
        |r| &mut r.turn,
    ];
    for (n, of) in of.into_iter().enumerate() {
        let mut r = rules();
        of(&mut r).row *= 2.0;
        let more = score(&layers, &largest, r);
        assert!(
            more > right * 1.005,
            "twice the share of the row in operator {n}: {more}"
        );
        assert!(
            n != 0 || more > LIMIT,
            "a norm with twice the share stays below the limit: {more}"
        );
        // The cosines and sines are f32: a unit of theirs is nothing here.
        if n != 2 {
            let mut r = rules();
            of(&mut r).own *= 2.0;
            assert!(
                score(&layers, &largest, r) > right * 1.005,
                "one unit more in operator {n}"
            );
        }
    }
    let more = score(
        &layers,
        &largest,
        Rules {
            hidden: 1.0 / 16.0,
            ..rules()
        },
    );
    assert!(
        more > LIMIT,
        "a 16th of each number for the hidden sum stays below the limit: {more}"
    );
    let change: [fn(&mut Layer); 7] = [
        |l| twice(&mut l.key),
        |l| twice(&mut l.heads[8].turned),
        |l| twice(&mut l.heads[8].still),
        |l| twice(&mut l.heads[8].moved),
        |l| twice(&mut l.heads[8].scaled),
        |l| l.heads[8].back = l.heads[8].back.map(|x| 2.0 * x),
        |l| l.elements = l.elements.map(|e| e.map(|x| 2.0 * x)),
    ];
    for (n, change) in change.into_iter().enumerate() {
        let mut layers = layers.clone();
        change(&mut layers[25]);
        let more = score(&layers, &largest, rules());
        // The parts that stay are a sixth of the score, and what their product is off by a
        // thousandth.
        assert!(more > right + 5.0, "number {n} of layer 25: {more}");
    }
    for n in 0..2 {
        let mut largest = largest.clone();
        largest[25][n] *= 2.0;
        assert!(
            score(&layers, &largest, rules()) > right * 1.002,
            "the largest weight of norm {n}"
        );
    }
    let lines: Vec<&str> = base.norms.text.lines().collect();
    let read = |lines: &[&str]| self::layers(&c, &lines.join("\n")).map(|_| ()).err();
    assert_eq!(read(&lines), None);
    let mut turned = lines.clone();
    turned.swap(5, 6);
    let zero = lines[2].rsplit_once('\t').ok_or("a line")?.0.to_string() + "\t0";
    let mut no_size = lines.clone();
    no_size[2] = &zero;
    for (lines, why) in [
        (
            lines[..lines.len() - 1].to_vec(),
            "no line for layer 26, 15.back",
        ),
        (turned, "is not layer 0, 0.turned"),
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

/// The numbers of `m` that count for a row that a kernel stored, doubled.
fn twice(m: &mut Matrix) {
    match m {
        Matrix::Any {
            weighted,
            spread,
            places,
        } => {
            (*weighted, *spread) = (2.0 * *weighted, 2.0 * *spread);
            places.iter_mut().for_each(|p| p[0] *= 2.0);
        }
        Matrix::Words { most, plain } => (*most, *plain) = (2.0 * *most, 2.0 * *plain),
    }
}

/// How far above the exact number a stated one may lie: it is rounded up at the fifth place, and
/// once more by one there.
const PLACE: f64 = 3e-5;

/// Whether `stated` is the number `exact`, rounded up.
fn right(stated: f64, exact: f64) -> bool {
    exact <= stated && stated <= exact + PLACE
}

/// Whether `stated` is the 2-norm of the `rows` rows of `a`, rounded up.
fn is_norm(stated: f64, a: &[f64], rows: usize) -> bool {
    let gram = gram(a, rows);
    below(&gram, stated) && !below(&gram, stated - PLACE)
}

/// `a` with column `j` times `by[j]`.
fn columns(a: &[f64], by: &[f64]) -> Vec<f64> {
    a.chunks(by.len())
        .flat_map(|r| r.iter().zip(by).map(|(x, b)| x * b))
        .collect()
}

/// The part of `stated` that the `rows` rows of `a` after the norm's weight `w` do not have. The
/// words' rows are looked at beside it.
fn not_the_matrix(stated: &Matrix, a: &[f64], rows: usize, w: &[f64]) -> Option<&'static str> {
    match stated {
        Matrix::Words { plain, .. } => (!is_norm(*plain, a, rows)).then_some("plain"),
        Matrix::Any {
            weighted,
            spread,
            places,
        } => {
            let mut two = vec![0.0; w.len()];
            a.chunks(w.len())
                .for_each(|r| two.iter_mut().zip(r).for_each(|(s, x)| *s += x * x));
            two.iter_mut().for_each(|s| *s = s.sqrt());
            let (sum, by): (f64, Vec<f64>) = (
                two.iter().sum(),
                two.iter().map(|t| 1.0 / t.sqrt()).collect(),
            );
            let gram = gram(&columns(a, &by), rows);
            // Every place of a row is one of the stated, or one of them beats it in both.
            let beaten = |(t, w): (&f64, &f64)| {
                places
                    .iter()
                    .any(|p| t * w.abs() <= p[0] && w.abs() <= p[1])
            };
            if !is_norm(*weighted, &columns(a, w), rows) {
                Some("weighted")
            } else if !below(&gram, spread / sum.sqrt())
                || below(&gram, (spread - PLACE) / sum.sqrt())
            {
                Some("spread")
            } else {
                (!two.iter().zip(w).all(beaten)).then_some("places")
            }
        }
    }
}

/// `a`, whose rows are as wide as `x`, on `x`.
fn matrix_times(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks(x.len())
        .map(|r| r.iter().zip(x).map(|(a, x)| a * x).sum())
        .collect()
}

/// A layer's weights, as rows: the hidden row's norm, the queries', the latent's and the key's, the
/// latent's norm, and the values' with the keys' (one row a number).
struct Weights([Vec<f64>; 5]);

/// The transposed of `a`, whose rows have `width` numbers.
fn turned_about(a: &[f64], width: usize) -> Vec<f64> {
    (0..width)
        .flat_map(|j| a.iter().skip(j).step_by(width).copied())
        .collect()
}

/// `b` times `a`, whose rows have `width` numbers.
fn times(b: &[f64], a: &[f64], width: usize) -> Vec<f64> {
    b.chunks(a.len() / width)
        .flat_map(|b| {
            let mut out = vec![0.0; width];
            b.iter()
                .zip(a.chunks(width))
                .for_each(|(b, r)| out.iter_mut().zip(r).for_each(|(o, x)| *o += b * x));
            out
        })
        .collect()
}

/// What the table says wrongly of layer `l`.
fn not_the_layer(
    c: &DeepSeekConfig,
    l: usize,
    stated: &Layer,
    Weights([w, q, a, of_latent, kv]): &Weights,
) -> Vec<String> {
    let [hidden, nope, rope, latent, value] =
        [c.hidden, c.nope_dim, c.rope_dim, c.latent_dim, c.value_dim]
            .map(|n| usize::try_from(n).expect("a size"));
    let mut bad = vec![];
    let mut say = |name: String, why: Option<&str>| {
        bad.extend(why.map(|why| format!("layer {l}, {name}: {why}")))
    };
    let most = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0, f64::max);
    let two = |r: &[f64]| r.iter().map(|x| x * x).sum::<f64>().sqrt();
    let one = |r: &[f64]| r.iter().map(|x| x.abs()).sum::<f64>();
    for (name, a, [x, y]) in [
        ("rows.query", q, stated.elements[0]),
        ("rows.key", a, stated.elements[1]),
    ] {
        let ok = match stated.words {
            Some(_) => right(y, most(&mut a.chunks(hidden).map(two))),
            None => {
                right(x, most(&mut columns(a, w).chunks(hidden).map(two)))
                    && right(y, most(&mut a.chunks(hidden).map(one)))
            }
        };
        say(name.into(), (!ok).then_some("rows"));
    }
    say(
        "key".into(),
        not_the_matrix(&stated.key, &a[latent * hidden..], rope, w),
    );
    for (h, head) in stated.heads.iter().enumerate() {
        let of = &q[h * (nope + rope) * hidden..][..(nope + rope) * hidden];
        let (still, turned) = of.split_at(nope * hidden);
        let keys = &kv[h * (nope + value) * latent..][..nope * latent];
        let moved = times(&turned_about(keys, latent), still, hidden);
        let scaled: Vec<f64> = moved
            .chunks(hidden)
            .zip(of_latent)
            .flat_map(|(r, s)| r.iter().map(move |x| x * s))
            .collect();
        for (name, m, a, rows) in [
            ("turned", &head.turned, turned, rope),
            ("still", &head.still, still, nope),
            ("moved", &head.moved, &moved[..], latent),
            ("scaled", &head.scaled, &scaled[..], latent),
        ] {
            say(format!("{h}.{name}"), not_the_matrix(m, a, rows, w));
        }
        let back = is_norm(head.back[0], keys, nope)
            && is_norm(head.back[1], &columns(keys, of_latent), nope);
        say(format!("{h}.back"), (!back).then_some("back"));
    }
    bad
}

/// The largest of each number that layer 0 has over the words `embedded`: a row's 2-norm and its
/// largest number; the largest of the two products; then the 2-norms for the key and for each
/// head's four matrices.
fn over_the_words(
    c: &DeepSeekConfig,
    embedded: &[f32],
    Weights([w, q, a, of_latent, kv]): &Weights,
) -> Vec<f64> {
    let [hidden, nope, rope, latent, value] =
        [c.hidden, c.nope_dim, c.rope_dim, c.latent_dim, c.value_dim]
            .map(|n| usize::try_from(n).expect("a size"));
    let two = |r: &[f64]| r.iter().map(|x| x * x).sum::<f64>().sqrt();
    let largest = |r: &[f64]| r.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let mut top: Vec<f64> = vec![];
    for e in embedded.chunks(hidden) {
        let e: Vec<f64> = e.iter().copied().map(f64::from).collect();
        let root = (e.iter().map(|x| x * x).sum::<f64>() / hidden as f64 + 1e-6).sqrt();
        let x: Vec<f64> = e.iter().zip(w).map(|(e, w)| e / root * w).collect();
        let (q, a) = (matrix_times(q, &x), matrix_times(a, &x));
        let mut of = vec![
            two(&x),
            largest(&x),
            largest(&q),
            largest(&a),
            two(&a[latent..]),
        ];
        for (h, q) in q.chunks(nope + rope).enumerate() {
            let keys = &kv[h * (nope + value) * latent..][..nope * latent];
            let moved = times(&q[..nope], keys, latent);
            let scaled: Vec<f64> = moved.iter().zip(of_latent).map(|(x, s)| x * s).collect();
            of.extend([two(&q[nope..]), two(&q[..nope]), two(&moved), two(&scaled)]);
        }
        top.resize(of.len(), 0.0);
        top.iter_mut().zip(of).for_each(|(t, x)| *t = t.max(x));
    }
    top
}

/// The same numbers as the table states them.
fn stated_words(layer: &Layer) -> Result<Vec<f64>, String> {
    let most = |m: &Matrix| match m {
        Matrix::Words { most, .. } => Ok(*most),
        Matrix::Any { .. } => Err("layer 0 is of the words"),
    };
    let mut out = layer.words.ok_or("layer 0 has no words")?.to_vec();
    out.extend(layer.elements.map(|e| e[0]));
    out.push(most(&layer.key)?);
    for h in &layer.heads {
        out.extend([
            most(&h.turned)?,
            most(&h.still)?,
            most(&h.moved)?,
            most(&h.scaled)?,
        ]);
    }
    Ok(out)
}

/// A small matrix passes with its own numbers, and with none of them off by a little.
#[test]
fn the_scan_knows_a_matrix() {
    // Row `i` has one number, at place `i`: 4 in row 5, 1 in the others. The weight has 0.5 at
    // place 5 and 1.5 at place 9; places 12 to 19 are in no row.
    let (rows, width) = (12, 20);
    let mut a = vec![1e-9; rows * width];
    (0..rows).for_each(|i| a[i * width + i] = if i == 5 { 4.0 } else { 1.0 });
    let mut w = vec![1.0; width];
    (w[5], w[9]) = (0.5, 1.5);
    let up = 1e-5;
    // The columns' 2-norms are 4 and eleven times 1, and near 0: they add up to 15, and the matrix
    // over their roots has the 2-norm 2.
    let any = Matrix::Any {
        weighted: 2.0 + up,
        spread: 60f64.sqrt() + up,
        places: vec![[1.5 + up, 1.5 + up], [2.0 + up, 1.0]],
    };
    let words = Matrix::Words {
        most: 1.0,
        plain: 4.0 + up,
    };
    assert_eq!(
        (
            not_the_matrix(&any, &a, rows, &w),
            not_the_matrix(&words, &a, rows, &w)
        ),
        (None, None)
    );
    for by in [-1e-4, 1e-4] {
        let mut planted = [any.clone(), any.clone(), words.clone()];
        let [Matrix::Any { weighted, .. }, Matrix::Any { spread, .. }, Matrix::Words { plain, .. }] =
            &mut planted
        else {
            panic!("as made")
        };
        [weighted, spread, plain].into_iter().for_each(|x| *x += by);
        let said = planted.map(|m| not_the_matrix(&m, &a, rows, &w));
        assert_eq!(
            said,
            [Some("weighted"), Some("spread"), Some("plain")],
            "off by {by}"
        );
    }
    let mut less = any;
    if let Matrix::Any { places, .. } = &mut less {
        places.pop();
    }
    assert_eq!(not_the_matrix(&less, &a, rows, &w), Some("places"));
}

/// **The scan**: each pinned checkpoint, read as the server reads it, has the committed norms.
#[test]
#[ignore = "reads two checkpoints of 31 GB, which the checks on main do not hold"]
fn the_checkpoint_gives_the_norms() -> Result<(), String> {
    CHECKPOINTS
        .iter()
        .try_for_each(|of| has_the_norms(of).map_err(|e| format!("{}: {e}", of.name)))
}

/// Whether the files of `of` have its committed norms.
fn has_the_norms(of: &Checkpoint) -> Result<(), String> {
    const EMBEDDED: &str = "model.embed_tokens.weight";
    const OF_A_LAYER: [&str; 5] = [
        "input_layernorm",
        "self_attn.q_proj",
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_a_layernorm",
        "self_attn.kv_b_proj",
    ];
    let c = model()?;
    let (layers, _) = stored_norms(&c, of)?;
    let name = |l: usize, of: &str| format!("model.layers.{l}.{of}.weight");
    let wanted: Vec<String> = (0..layers.len())
        .flat_map(|l| OF_A_LAYER.map(|of| name(l, of)))
        .chain([EMBEDDED.to_string()])
        .collect();
    let dir = std::env::var(of.var).map_err(|_| format!("{} is not set", of.var))?;
    let mut all: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    // One file after the other: its bytes are dropped when its tensors are read.
    for (file, pin) in &weight_pins(of.files)? {
        let file = pinned_file(&std::path::Path::new(&dir).join(file), digest(pin)?)?;
        for i in 0..file.count() {
            if let Some(name) = wanted.iter().find(|n| n.as_bytes() == file.entry(i).name) {
                all.insert(name.clone(), bf16_numbers(file.tensor(i)).collect());
            }
        }
    }
    let numbers = |name: String| all.get(&name).ok_or(format!("{name} is in no file"));
    let weights = |l: usize| -> Result<Weights, String> {
        let mut of = [const { vec![] }; 5];
        for (out, part) in of.iter_mut().zip(OF_A_LAYER) {
            *out = numbers(name(l, part))?
                .iter()
                .copied()
                .map(f64::from)
                .collect();
        }
        Ok(Weights(of))
    };
    let mut bad = vec![];
    let every: Vec<usize> = (0..layers.len()).collect();
    for some in every.chunks(9) {
        let found = std::thread::scope(|s| {
            let one = |l: usize| Ok::<_, String>(not_the_layer(&c, l, &layers[l], &weights(l)?));
            let running: Vec<_> = some.iter().map(|&l| s.spawn(move || one(l))).collect();
            running
                .into_iter()
                .map(|t| t.join().unwrap_or(Err("a scan panicked".into())))
                .collect::<Result<Vec<_>, _>>()
        })?;
        bad.extend(found.into_iter().flatten());
    }
    assert_eq!(bad, Vec::<String>::new());
    let (first, embedded) = (weights(0)?, numbers(EMBEDDED.into())?);
    let width = usize::try_from(c.hidden).map_err(|e| e.to_string())?;
    let part = embedded.len().div_ceil(16 * width) * width;
    let found = std::thread::scope(|s| {
        let running: Vec<_> = embedded
            .chunks(part)
            .map(|e| s.spawn(|| over_the_words(&c, e, &first)))
            .collect();
        running
            .into_iter()
            .map(|t| t.join().map_err(|_| "a scan panicked".to_string()))
            .collect::<Result<Vec<_>, _>>()
    })?;
    let stated = stated_words(&layers[0])?;
    for (n, stated) in stated.iter().enumerate() {
        let exact = found.iter().map(|f| f[n]).fold(0.0, f64::max);
        assert!(
            right(*stated, exact),
            "number {n} over the words is {exact}, not {stated}"
        );
    }
    println!(
        "== {} layers have the committed norms, over {} words",
        layers.len(),
        embedded.len() / width
    );
    Ok(())
}
