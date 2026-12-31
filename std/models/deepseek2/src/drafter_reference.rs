//! The draft head's graph against EAGLE's published code (`eagle/model/cnets1.py` at cb7e0841), on
//! a tiny head with a different weight in every role. What the published code itself gives is in
//! `tiny_eagle_deepseek.json`: its own loop makes the draft tokens there, in 64-bit numbers. The
//! two graphs are walked node by node, each weight taken by its leaf's place in the part's list of
//! tensors, and make them in a server's order: [`Eagle1Keep`] on every row of the model, then a
//! step of [`Eagle1Step`] for each draft token, the first on the model's last row and each further
//! one on the head's own, over the keys and values that both have kept. With a planted mistake the
//! two differ.
use crate::graph::own;
use crate::reference::{dot, linear, rms_norm, silu, softmax};
use crate::tests::{reader, LITE};
use crate::with_drafter::base;
use crate::DeepSeekConfig;
use coral_drafter_eagle1::{tensors, Eagle1Config, Eagle1Keep, Eagle1Step};
use coral_plan_schema::config::{ConfigValue, ModelError};
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{elements, ops, slot, CheckpointTensor};
use coral_plan_schema::token_step::slot::ROW;
use coral_plan_schema::token_step::{PROPOSER_ANGLES as ANGLES, PROPOSER_PREFIX as PREFIX};
use std::collections::BTreeMap;

type Row = Vec<f64>;

const PUBLISHED: &str =
    include_str!("../../../../tests/hardware/bench/reference/tiny_eagle_deepseek.json");

/// The published head's own settings (`std/models/configs/README.md`).
const LITE_HEAD: &str = include_str!("../../configs/eagle_deepseek_v2_lite.config.json");

/// How many draft tokens the published code made behind each prompt.
const DRAFTS: usize = 5;

/// The model whose rows the published head reads.
fn lite() -> DeepSeekConfig {
    DeepSeekConfig::read(&mut reader(LITE)).expect("config.json")
}

/// The published code attends to the whole text: a window over every position of the tiny drafter.
const WHOLE: u64 = 64;

fn head(text: &str, m: &DeepSeekConfig) -> Result<Eagle1Config, ModelError> {
    Eagle1Config::read(
        &mut reader(&format!("{{\"drafter\": {text}}}")),
        &base(m),
        WHOLE,
    )
}

/// The number of element `i` of the tensor `name`, as `tiny_checkpoint.py` makes it (`rows_stay`),
/// in the 32 bits of its file.
fn number(name: &str, i: u64) -> f64 {
    let step = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    let mut x =
        name.bytes().fold(0xcbf2_9ce4_8422_2325u64, step) ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    let x = (x % 1_000_000) as f64 / 1_000_000.0 - 0.5;
    let twice = [
        "q_proj.weight",
        "k_proj.weight",
        "rows",
        "embed_tokens.weight",
        "bias",
    ];
    let scaled = match name {
        _ if name.contains("norm") => 1.0 + x / 2.0,
        "lm_head.weight" => 3.0 * x,
        _ if twice.iter().any(|end| name.ends_with(end)) => 2.0 * x,
        _ => x / 2.0,
    };
    f64::from(scaled as f32)
}

/// One prompt of the file: its tokens, the draft tokens behind it, and the logits of each.
struct Case {
    prompt: Vec<u64>,
    drafts: Vec<(u64, Row)>,
}

struct Tiny {
    keep: Eagle1Keep,
    m: Eagle1Step,
    /// By the tensor's name.
    w: BTreeMap<String, Row>,
    /// Made-up rows of the model, in the order of a prompt's positions.
    rows: Vec<Row>,
    cases: Vec<Case>,
}

fn row_of(v: &ConfigValue) -> Row {
    let ConfigValue::List(l) = v else {
        panic!("no list: {v:?}")
    };
    let number = |v: &ConfigValue| match v {
        ConfigValue::Int(n) => *n as f64,
        ConfigValue::Real(x) => *x,
        other => panic!("no number: {other:?}"),
    };
    l.iter().map(number).collect()
}

fn tiny() -> Tiny {
    let (_, rest) = PUBLISHED.split_once("\"config\": ").expect("a config");
    let (text, _) = rest.split_once("},").expect("its end");
    let model = DeepSeekConfig {
        hidden: 24,
        vocab: 32,
        format: 1,
        ..lite()
    };
    let c = head(&format!("{text}}}"), &model).expect("the tiny head");
    let made = |name: &str, n: u64| -> Row { (0..n).map(|i| number(name, i)).collect() };
    // The angles as the definition has them, in 64 bits as the published code computed them there.
    let (d, theta) = (c.head_dim() as usize, c.theta as f64);
    let angle = |p: u64, i: usize| p as f64 * theta.powf(-2.0 * i as f64 / d as f64);
    let turns = |p: u64| {
        (0..d).map(move |i| {
            if i < d / 2 {
                angle(p, i).cos()
            } else {
                angle(p, i - d / 2).sin()
            }
        })
    };
    let leaf = |name: &str, n: u64| match name {
        ANGLES => (0..c.max_context_tokens).flat_map(turns).collect(),
        _ => made(name, n),
    };
    let w = tensors(&c)
        .into_iter()
        .map(|t| (t.name.clone(), leaf(&t.name, elements(&t.shape))))
        .collect();
    let rows = made("rows", c.max_context_tokens * c.hidden)
        .chunks(c.hidden as usize)
        .map(<[f64]>::to_vec)
        .collect();
    let Some(ConfigValue::List(cases)) = reader(PUBLISHED).get("cases").cloned() else {
        panic!("no cases")
    };
    let case = |v: ConfigValue| {
        let ConfigValue::Map(case) = v else {
            panic!("no case")
        };
        let ids = |key: &str| {
            row_of(&case[key])
                .iter()
                .map(|x| *x as u64)
                .collect::<Vec<_>>()
        };
        let ConfigValue::List(logits) = &case["logits"] else {
            panic!("no logits")
        };
        assert_eq!((ids("tokens").len(), logits.len()), (DRAFTS, DRAFTS));
        Case {
            prompt: ids("prompt"),
            drafts: ids("tokens")
                .into_iter()
                .zip(logits.iter().map(row_of))
                .collect(),
        }
    };
    let cases = cases.into_iter().map(case).collect();
    Tiny {
        keep: Eagle1Keep::new(&c).expect("graph"),
        m: Eagle1Step::new(c).expect("graph"),
        w,
        rows,
        cases,
    }
}

/// The keys and the values kept so far, a row for each position.
type KeysAndValues = [Vec<Row>; 2];

/// The value of every node of `g` at position `p`, for `token` and `row`. The step's own key and
/// value, the nodes `keeps`, go to their position in `kept`, over what stood there.
fn walk(
    (g, w): (&ModelGraph, &[&Row]),
    (token, p, row): (u64, usize, &Row),
    keeps: [NodeIxWire; 2],
    kept: &mut KeysAndValues,
) -> Vec<Row> {
    let mut made: Vec<Row> = vec![];
    for (n, node) in g.nodes.iter().enumerate() {
        let op = &g.ops[node.op];
        let k = |i: usize| op.attributes[i] as usize;
        let now = |i: usize| -> &[f64] { &made[node.inputs[i].0 .0 as usize] };
        let value: Row = match op.id.as_str() {
            ops::INPUT => match op.attributes[0] {
                slot::TOKEN => vec![token as f64],
                slot::POSITION => vec![p as f64],
                ROW => row.clone(),
                _ => vec![0.0; node.len as usize],
            },
            ops::WEIGHT => w[k(0)].to_vec(),
            ops::LOOKUP => now(1)
                .chunks_exact(k(2))
                .nth(now(0)[0] as usize)
                .expect("a row")
                .to_vec(),
            own::CONCAT => [now(0), now(1)].concat(),
            ops::REPEAT_SLICE => now(0)[k(1)..k(1) + k(2)].repeat(k(3)),
            ops::MATMUL => linear(now(1), now(0)),
            ops::ADD => now(0).iter().zip(now(1)).map(|(a, b)| a + b).collect(),
            ops::GATED_SILU => now(0)
                .iter()
                .zip(now(1))
                .map(|(gate, up)| silu(*gate) * up)
                .collect(),
            ops::RMS_NORM => rms_norm(
                now(0),
                now(1),
                op.attributes[2] as f64 / op.attributes[3] as f64,
            ),
            ops::ROTATE => {
                let (d, x) = (k(2), now(0));
                let turned = |i: usize| {
                    if i % d < d / 2 {
                        -x[i + d / 2]
                    } else {
                        x[i - d / 2]
                    }
                };
                (0..x.len())
                    .map(|i| x[i] * now(1)[i % d] + turned(i) * now(2)[i % d])
                    .collect()
            }
            ops::ATTENTION => {
                let (heads, kv_heads, d) = (k(1), k(2), k(3));
                let window = op.attributes[5];
                assert_eq!(
                    (op.attributes[4], op.attributes[6]),
                    (2, 0),
                    "the last steps up to its own, no marks"
                );
                // The keys and values of the steps so far, or of this one alone if the graph says
                // so.
                let seen = |i: usize| match node.inputs[i].1 {
                    Reach::Last(n) => {
                        assert_eq!(n, window, "the words and the reach say the same");
                        &kept[i - 1][(p + 1).saturating_sub(n as usize)..=p]
                    }
                    _ => &kept[i - 1][p..=p],
                };
                let one = |h: usize| {
                    let (q, at) = (&now(0)[h * d..(h + 1) * d], h * kv_heads / heads * d);
                    let score = |key: &Row| dot(q, &key[at..at + d]) / (d as f64).sqrt();
                    let share = softmax(&seen(1).iter().map(score).collect::<Row>());
                    let part = |i: usize| {
                        seen(2)
                            .iter()
                            .zip(&share)
                            .map(|(v, s)| s * v[at + i])
                            .sum::<f64>()
                    };
                    (0..d).map(part).collect::<Row>()
                };
                (0..heads).flat_map(one).collect()
            }
            ops::FIRST_LARGEST => vec![best(now(0)) as f64],
            other => panic!("an op the walk does not know: {other}"),
        };
        assert_eq!(value.len() as u64, node.len, "node {n}, {}", op.id);
        if let Some(i) = keeps.iter().position(|k| k.0 == n as u64) {
            kept[i].truncate(p);
            assert_eq!(kept[i].len(), p, "a position without a key before this one");
            kept[i].push(value.clone());
        }
        made.push(value);
    }
    made
}

/// The first of the largest.
fn best(logits: &[f64]) -> u64 {
    (0..logits.len())
        .rev()
        .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
        .expect("a token") as u64
}

/// The leaves of a part, in the order of its list of tensors.
fn by_leaf(all: Vec<CheckpointTensor>, w: &BTreeMap<String, Row>) -> Vec<&Row> {
    all.iter().map(|t| &w[&t.name]).collect()
}

/// A step that a server would run for a request whose tokens end with `prompt`'s: which token it
/// reads, at which place, and whether it goes on from the model's last row in every pass.
#[derive(Clone, Copy)]
struct Order {
    /// 0: the token behind the row. 1: the row's own.
    back: usize,
    /// How far the first pass stands behind the last kept row.
    on: usize,
    /// Every pass on the model's last row.
    stale: bool,
}

const RIGHT: Order = Order {
    back: 0,
    on: 0,
    stale: false,
};

/// The draft tokens behind each prompt of the file, each with its logits, by the parts `keep` and
/// `m`.
fn draft_tokens(
    t: &Tiny,
    keep: &Eagle1Keep,
    m: &Eagle1Step,
    w: &BTreeMap<String, Row>,
    o: Order,
) -> Vec<Vec<(u64, Row)>> {
    let c = &t.m.config;
    let (first, whole) = (by_leaf(Eagle1Keep::tensors(c), w), by_leaf(tensors(c), w));
    let read = &m.graph.nodes[m.attention.0 as usize].inputs;
    let one = |case: &Case| {
        let (mut kept, last) = (KeysAndValues::default(), case.prompt.len() - 2);
        for p in 0..=last {
            let step = (case.prompt[p + 1 - o.back], p, &t.rows[p]);
            walk(
                (&keep.graph, &first),
                step,
                [keep.kept.key_turned, keep.kept.value],
                &mut kept,
            );
        }
        let (mut token, mut row, mut out) =
            (case.prompt[last + 1 - o.back], t.rows[last].clone(), vec![]);
        for p in (last + o.on..).take(DRAFTS) {
            let made = walk(
                (&m.graph, &whole),
                (token, p, &row),
                [read[1].0, read[2].0],
                &mut kept,
            );
            let logits = made[m.logits.0 as usize].clone();
            token = best(&logits);
            assert_eq!(made[m.draft_token.0 as usize], [token as f64]);
            out.push((token, logits));
            if !o.stale {
                row = made[m.made.0 as usize].clone();
            }
        }
        out
    };
    t.cases.iter().map(one).collect()
}

/// The largest distance between the logits of the first draft token that differs from the file's,
/// or of all if none does: behind another token the two answer other questions.
fn far(t: &Tiny, made: &[Vec<(u64, Row)>]) -> (usize, f64) {
    let (mut same, mut worst) = (0, 0.0f64);
    for (made, case) in made.iter().zip(&t.cases) {
        for (a, b) in made.iter().zip(&case.drafts) {
            worst =
                a.1.iter()
                    .zip(&b.1)
                    .map(|(x, y)| (x - y).abs())
                    .fold(worst, f64::max);
            if a.0 != b.0 {
                break;
            }
            same += 1;
        }
    }
    (same, worst)
}

#[test]
fn the_graph_makes_the_published_draft_tokens() {
    let t = tiny();
    let (same, error) = far(&t, &draft_tokens(&t, &t.keep, &t.m, &t.w, RIGHT));
    println!(
        "{same} draft tokens of {} are the published code's, the logits differ by {error:e}",
        t.cases.len() * DRAFTS
    );
    assert_eq!((t.cases.len(), same), (6, 6 * DRAFTS));
    assert!(error < 1e-9, "{error}");
}

/// Any two tensors of one shape exchanged, as by a target that binds each to the other's leaf.
#[test]
fn every_exchange_of_two_tensors_of_one_shape_is_seen() {
    let t = tiny();
    let all = tensors(&t.m.config);
    let mut tried = 0;
    for (i, a) in all.iter().enumerate() {
        for b in all[i + 1..].iter().filter(|b| b.shape == a.shape) {
            let mut w = t.w.clone();
            w.insert(a.name.clone(), t.w[&b.name].clone());
            w.insert(b.name.clone(), t.w[&a.name].clone());
            let (_, error) = far(&t, &draft_tokens(&t, &t.keep, &t.m, &w, RIGHT));
            println!("{} for {}: {error:.4}", a.name, b.name);
            assert!(
                error > 1e-3,
                "{} and {} exchanged went unseen ({error})",
                a.name,
                b.name
            );
            tried += 1;
        }
    }
    // The model's two tables; the bias and the norm; the four matrices of attention; gate and up.
    assert_eq!(tried, 1 + 1 + 6 + 1);
}

/// What is unlike a layer of Llama, and what a step continues from: each done the other way, in the
/// part that proposes.
#[test]
fn each_mistake_in_the_graph_is_seen() {
    let t = tiny();
    let m = &t.m;
    type Plant = (&'static str, NodeIxWire, usize, NodeIxWire);
    let plants: [Plant; 9] = [
        ("the row's half first", m.kept.joined, 0, m.row),
        ("the token's half twice", m.kept.joined, 1, m.kept.embed),
        ("the query without the bias", m.query, 0, m.kept.product),
        (
            "the residual without the bias",
            m.sum_attn,
            0,
            m.kept.product,
        ),
        ("the key not turned", m.attention, 1, m.kept.key),
        ("the query not turned", m.attention, 0, m.query),
        (
            "the sines for the cosines",
            m.query_turned,
            1,
            m.kept.angles[1],
        ),
        (
            "the feed-forward block without its norm",
            m.gate_up[0],
            0,
            m.sum_attn,
        ),
        (
            "the output matrix on the row before the feed-forward block",
            m.logits,
            0,
            m.sum_attn,
        ),
    ];
    let seen = |what: &str, m: &Eagle1Step| {
        let (_, error) = far(&t, &draft_tokens(&t, &t.keep, m, &t.w, RIGHT));
        println!("{what}: {error:.4}");
        assert!(error > 1e-3, "{what} went unseen ({error})");
    };
    for (what, node, input, source) in plants {
        let mut changed = m.clone();
        let input = &mut changed.graph.nodes[node.0 as usize].inputs[input];
        assert_ne!(input.0, source, "{what}");
        input.0 = source;
        seen(what, &changed);
    }
    let mut alone = m.clone();
    alone.graph.nodes[m.attention.0 as usize].inputs[1..]
        .iter_mut()
        .for_each(|i| i.1 = Reach::Now);
    seen("attention to its own step alone", &alone);
    let at = m.graph.nodes[m.norm_ffn.0 as usize].op;
    let mut small = m.clone();
    small.graph.ops[at].attributes[3] *= 1000;
    seen("another epsilon", &small);
}

/// The same in the part that keeps, where only later steps can tell.
#[test]
fn each_mistake_in_what_is_kept_is_seen() {
    let t = tiny();
    let (k, g) = (&t.keep, &t.keep.kept);
    type Plant = (&'static str, NodeIxWire, usize, NodeIxWire);
    let plants: [Plant; 4] = [
        ("the row's half first", g.joined, 0, k.row),
        ("the key without the bias", g.key, 0, g.product),
        ("the value without the bias", g.value, 0, g.product),
        ("the sines for the cosines", g.key_turned, 1, g.angles[1]),
    ];
    for (what, node, input, source) in plants {
        let mut changed = k.clone();
        let input = &mut changed.graph.nodes[node.0 as usize].inputs[input];
        assert_ne!(input.0, source, "{what}");
        input.0 = source;
        let (_, error) = far(&t, &draft_tokens(&t, &changed, &t.m, &t.w, RIGHT));
        println!("{what}: {error:.4}");
        assert!(error > 1e-3, "{what} went unseen ({error})");
    }
    let mut unturned = k.clone();
    unturned.kept.key_turned = g.key;
    let (_, error) = far(&t, &draft_tokens(&t, &unturned, &t.m, &t.w, RIGHT));
    println!("the key not turned: {error:.4}");
    assert!(error > 1e-3, "{error}");
}

/// **A window of `n` steps gives the draft token of a text of its last `n` steps alone**: one
/// layer, whose scores hang on how far apart two steps are and not on where they stand. The graph
/// over a whole text is held against the published code above.
#[test]
fn a_window_is_the_end_of_the_text() {
    let t = tiny();
    let c = &t.m.config;
    let (first, whole) = (
        by_leaf(Eagle1Keep::tensors(c), &t.w),
        by_leaf(tensors(c), &t.w),
    );
    let logits = |m: &Eagle1Step, tokens: &[u64], rows: &[Row]| {
        let (mut kept, last) = (KeysAndValues::default(), rows.len() - 1);
        for (p, row) in rows.iter().enumerate() {
            let keeps = [t.keep.kept.key_turned, t.keep.kept.value];
            walk(
                (&t.keep.graph, &first),
                (tokens[p], p, row),
                keeps,
                &mut kept,
            );
        }
        let step = (tokens[last], last, &rows[last]);
        walk(
            (&m.graph, &whole),
            step,
            [m.kept.key_turned, m.kept.value],
            &mut kept,
        )
        .swap_remove(m.logits.0 as usize)
    };
    let off = |a: &Row, b: &Row| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    };
    let case = t
        .cases
        .iter()
        .find(|c| c.prompt.len() == 25)
        .expect("a prompt of 25 tokens");
    let (tokens, rows) = (&case.prompt[1..], &t.rows[..24]);
    for window in [1, 7, 23, 24] {
        let m = Eagle1Step::new(Eagle1Config {
            window,
            ..c.clone()
        })
        .expect("graph");
        let from = rows.len() - window as usize;
        let (seen, cut) = (
            logits(&m, tokens, rows),
            logits(&t.m, &tokens[from..], &rows[from..]),
        );
        let (same, all) = (off(&seen, &cut), off(&seen, &case.drafts[0].1));
        println!("a window of {window}: {same:e} from the cut text, {all:.4} from the whole");
        assert!(same < 1e-9, "{window}: {same}");
        assert!(
            window == 24 || all > 1e-3,
            "{window}: a window that hides nothing"
        );
    }
}

/// The order of the passes: a token too early, and the later passes on the model's last row in
/// place of the drafter's own.
#[test]
fn each_mistake_in_the_passes_is_seen() {
    let t = tiny();
    let orders = [
        ("a token too early", Order { back: 1, ..RIGHT }),
        (
            "every pass on the model's row",
            Order {
                stale: true,
                ..RIGHT
            },
        ),
    ];
    for (what, order) in orders {
        let (_, error) = far(&t, &draft_tokens(&t, &t.keep, &t.m, &t.w, order));
        println!("{what}: {error:.4}");
        assert!(error > 1e-3, "{what} went unseen ({error})");
    }
}

/// **A server's first pass is not the published one**: it stands one place behind the last kept
/// row, whose key then stands there twice, with all others one step further away. So its draft
/// tokens are not the published code's to the last bit, and this says that they differ. What that
/// costs in accepted tokens only recorded answers tell.
#[test]
fn a_servers_first_pass_is_not_the_published_one() {
    let t = tiny();
    let (same, error) = far(
        &t,
        &draft_tokens(&t, &t.keep, &t.m, &t.w, Order { on: 1, ..RIGHT }),
    );
    println!(
        "one place on: {same} draft tokens of {}, the logits differ by {error:.4}",
        t.cases.len() * DRAFTS
    );
    assert!(error > 1e-3, "{error}");
}

/// The first pass makes the last kept key and value again, to the last bit.
#[test]
fn the_first_pass_writes_the_same_numbers_again() {
    let t = tiny();
    let c = &t.m.config;
    let (first, whole) = (
        by_leaf(Eagle1Keep::tensors(c), &t.w),
        by_leaf(tensors(c), &t.w),
    );
    let (mut kept, k) = (KeysAndValues::default(), &t.keep);
    for (p, row) in t.rows.iter().enumerate().take(5) {
        walk(
            (&k.graph, &first),
            (p as u64 + 3, p, row),
            [k.kept.key_turned, k.kept.value],
            &mut kept,
        );
    }
    let before = kept.clone();
    walk(
        (&t.m.graph, &whole),
        (7, 4, &t.rows[4]),
        [t.m.kept.key_turned, t.m.kept.value],
        &mut kept,
    );
    assert_eq!(kept, before);
}

/// The published head: its settings, its tensors as the file has them, and how many numbers are its
/// own.
#[test]
fn the_published_head_is_read_whole() {
    let c = head(LITE_HEAD, &lite()).expect("the published head");
    let want = Eagle1Config {
        hidden: 2048,
        ffn_dim: 10_944,
        heads: 16,
        kv_heads: 16,
        vocab: 102_400,
        eps: (1, 1_000_000),
        theta: 10_000,
        max_context_tokens: 163_840,
        format: 0,
        window: WHOLE,
    };
    assert_eq!((&c, c.head_dim()), (&want, 128));
    // The names and shapes in the header of the published file, less its copy of the model's table.
    let published: [(&str, &[u64]); 10] = [
        ("fc.weight", &[2048, 4096]),
        ("fc.bias", &[2048]),
        ("layers.0.self_attn.q_proj.weight", &[2048, 2048]),
        ("layers.0.self_attn.k_proj.weight", &[2048, 2048]),
        ("layers.0.self_attn.v_proj.weight", &[2048, 2048]),
        ("layers.0.self_attn.o_proj.weight", &[2048, 2048]),
        ("layers.0.post_attention_layernorm.weight", &[2048]),
        ("layers.0.mlp.gate_proj.weight", &[10_944, 2048]),
        ("layers.0.mlp.up_proj.weight", &[10_944, 2048]),
        ("layers.0.mlp.down_proj.weight", &[2048, 10_944]),
    ];
    let all = tensors(&c);
    let own: Vec<(&str, &[u64])> = all
        .iter()
        .filter(|t| t.name != ANGLES)
        .filter_map(|t| Some((t.name.strip_prefix(PREFIX)?, &t.shape[..])))
        .collect();
    assert_eq!(own, published);
    assert_eq!(
        own.iter().map(|(_, shape)| elements(shape)).sum::<u64>(),
        92_409_856
    );
    let m = Eagle1Step::new(c).expect("graph");
    // The keys and the values of a step: 16 heads of 128 numbers each.
    let numbers = |n: NodeIxWire| m.graph.nodes[n.0 as usize].len;
    assert_eq!(
        (
            numbers(m.kept.key_turned),
            numbers(m.kept.value),
            m.weights.len()
        ),
        (2048, 2048, 13)
    );
    assert!(m.step().graph_data(&m.graph).is_ok());
    // The three products of the layer's row are neighbours, and nothing between them is turned.
    assert_eq!(
        [m.kept.key.0, m.kept.value.0],
        [m.query.0 + 1, m.query.0 + 2]
    );
}

/// Each row: what is replaced in the published head's configuration, by what, and the key that the
/// refusal names.
#[test]
fn what_the_graph_does_not_compute_is_refused_by_name() {
    for (old, new, key) in [
        (
            "\"num_hidden_layers\": 1",
            "\"num_hidden_layers\": 2",
            "num_hidden_layers",
        ),
        (
            "\"rope_scaling\": null",
            "\"rope_scaling\": \"linear\"",
            "rope_scaling",
        ),
        (
            "\"hidden_size\": 2048",
            "\"hidden_size\": 4096",
            "hidden_size",
        ),
        (
            "\"vocab_size\": 102400",
            "\"vocab_size\": 32000",
            "vocab_size",
        ),
        (
            "\"num_attention_heads\": 16",
            "\"num_attention_heads\": 2048",
            "num_attention_heads",
        ),
        (
            "\"num_key_value_heads\": 16",
            "\"num_key_value_heads\": 5",
            "num_key_value_heads",
        ),
        ("\"silu\"", "\"gelu\"", "hidden_act"),
        (
            "\"tie_word_embeddings\": false",
            "\"tie_word_embeddings\": true",
            "tie_word_embeddings",
        ),
        (
            "LlamaForCausalLM",
            "LlamaForCausalLMEagle3",
            "architectures",
        ),
    ] {
        assert!(LITE_HEAD.contains(old), "{old}");
        let why = head(&LITE_HEAD.replacen(old, new, 1), &lite());
        assert!(
            matches!(&why, Err(ModelError::Unsupported(k, _)) if k.strip_prefix(PREFIX) == Some(key)),
            "{new}: {why:?}"
        );
    }
}
