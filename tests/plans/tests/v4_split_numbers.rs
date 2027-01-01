//! **What DeepSeek-V4's split law says of an operator, held against numbers**: that a row of its
//! result is made from the same row of the inputs that are cut and from the others whole. The law
//! is `coral-rewrite-deepseek4`'s; here its uses are those of the whole published model and of its
//! drafter over four GPUs, at the published sizes, each different one once. Of each the operator is
//! computed whole and in its parts, from random numbers cut and joined as the use says, by the
//! plain functions of `coral-operator-values`, which are held to the authors' numbers. Both have to
//! be one row, bit for bit. No kernel and no plan of a card is asked.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek4_h100::LINES;
use coral_model_deepseek4::graph::own;
use coral_model_deepseek4::{DeepSeek4, WindowReads};
use coral_planner_lm::plan::halves::split;
use coral_operator_values::{value, Rows};
use coral_plan_schema::data::{PartUseWire, RegisteredSpecWire};
use coral_plan_schema::graph::ModelGraph;
use coral_deepseek4_h100::ModelAndDrafter;
use coral_test_plans::config;
use std::collections::BTreeMap;

const PUBLISHED: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");
const GPUS: u64 = 4;
/// The law whose rows are asked.
const LAW: &str = "coral/partition-deepseek4";
/// The kept rows that attention reads: more than the window, and as many entries as leave some out.
const KEPT: usize = 140;
const ENTRIES: usize = 530;

/// An input: one row for each step or closed block that is read.
type Input = Vec<Vec<f64>>;

/// Numbers between -1 and 1, others for each `seed`: a step of a 64-bit counter through a mixer.
fn some(seed: u64, n: u64) -> Vec<f64> {
    let one = |i: u64| {
        let mut x =
            seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    (0..n).map(one).collect()
}

/// What the operator of `row` gives of `ins`. The drafter's attention over a block is that over its
/// rows as one window, as its meaning says.
fn result(spec: &RegisteredSpecWire, ins: &[Input]) -> Vec<f64> {
    let ins: Vec<Rows> = ins
        .iter()
        .map(|rows| rows.iter().map(|r| &r[..]).collect())
        .collect();
    let w = &spec.attributes;
    let given = match spec.id.as_str() {
        own::ATTEND_BLOCK => value(
            own::ATTEND_BLOCKS,
            &[w[0], w[1], w[2], w[3], w[4] + w[5], 0, 0, w[6]],
            &ins,
        ),
        id => value(id, w, &ins),
    };
    given.unwrap_or_else(|| panic!("no function for {} {w:?}", spec.id))
}

/// Random inputs of the operator of `row`; `None` for the operators that the dense law shares out,
/// whose split is proved.
fn inputs(spec: &RegisteredSpecWire) -> Option<Vec<Input>> {
    let w = &spec.attributes;
    let one = |i: u64, n: u64| vec![some(i, n)];
    let kept = |i: u64, rows: usize| -> Vec<Input> {
        let of = |part: u64, n: u64| {
            (0..rows as u64)
                .map(|r| some(1000 * (i + part) + r, n))
                .collect()
        };
        vec![of(0, w[1] - w[2]), of(1, (w[1] - w[2]) / w[3]), of(2, w[2])]
    };
    Some(match spec.id.as_str() {
        own::RMS_SCALE => vec![one(1, w[0] * w[1])],
        own::ROTATE_PAIRS => vec![
            one(1, w[0] * w[1] * w[2]),
            one(2, w[2] / 2),
            one(3, w[2] / 2),
        ],
        own::UNROTATE_PAIRS => vec![one(1, w[0] * w[1]), one(2, w[1] / 2), one(3, w[1] / 2)],
        own::GROUPED_MATMUL => vec![one(1, w[0] * w[2]), one(2, w[0] * w[1] * w[2])],
        // Some of the numbers lie beyond the limit, which cuts them.
        own::CUT_GATED_SILU => [1, 2]
            .map(|i| vec![some(i, w[0]).iter().map(|x| 20.0 * x).collect()])
            .into(),
        own::QUANT_MX => vec![one(1, w[0])],
        own::ATTEND_BLOCK => [vec![one(1, w[0] * w[1]), one(2, w[0])], kept(3, KEPT)].concat(),
        own::ATTEND_BLOCKS => {
            let mut all = [vec![one(1, w[0] * w[1]), one(2, w[0])], kept(3, KEPT)].concat();
            if w[5] != 0 {
                all.extend(kept(6, ENTRIES));
            }
            if w[6] != 0 {
                // Every other name stands for no entry.
                let named = |c: u64| {
                    if c.is_multiple_of(2) {
                        (c * 7 % ENTRIES as u64) as f64
                    } else {
                        -1.0
                    }
                };
                all.push(vec![(0..w[6]).map(named).collect()]);
            }
            all
        }
        "coral/matmul" | own::SLICE | own::CONCAT => return None,
        other => panic!("{other} is cut over the GPUs, and this test has no numbers for it"),
    })
}

/// The slice that the operator of `row` cuts out of each row of `x`.
fn cut(spec: &RegisteredSpecWire, x: &Input) -> Input {
    x.iter().map(|r| result(spec, &[vec![r.clone()]])).collect()
}

/// The result of the parts of the row `u`, joined as it says.
fn joined(ops: &[RegisteredSpecWire], u: &PartUseWire, ins: &[Input]) -> Vec<f64> {
    let part = |k: usize| {
        let read =
            |(x, slices): (&Input, &Option<coral_plan_schema::data::OpListWire>)| match slices {
                Some(l) => cut(&ops[l.ops[k] as usize], x),
                None => x.clone(),
            };
        let own: Vec<Input> = ins.iter().zip(&u.in_slices).map(read).collect();
        result(&ops[u.ops[k] as usize], &own)
    };
    let parts: Vec<Vec<f64>> = (0..u.ops.len()).map(part).collect();
    let join = &ops[u.combine as usize];
    assert_eq!(
        (&join.id[..], join.attributes[0]),
        (own::CONCAT, 1),
        "the parts stand one behind the other"
    );
    assert!(
        join.attributes[1..]
            .iter()
            .zip(&parts)
            .all(|(n, p)| *n == p.len() as u64)
            && join.attributes.len() == parts.len() + 1
    );
    parts.concat()
}

/// Every different use of the law in the whole model and in its drafter, with the operators that it
/// names.
fn rows() -> Vec<(Vec<RegisteredSpecWire>, PartUseWire)> {
    let model = DeepSeek4 {
        longest: Some(524_288),
        max_request_tokens: None,
        reads: WindowReads::LastSteps,
        chips: None,
        floats: false,
    };
    let source = config(PUBLISHED).expect("JSON");
    let (m, drafter) = ModelAndDrafter { model, cards: GPUS }
        .both(&source)
        .expect("the model and its drafter");
    let block = drafter
        .parts
        .iter()
        .map(|p| &p.graph)
        .find(|g| g.ops.iter().any(|r| r.id == own::ATTEND_BLOCK));
    let mut all = BTreeMap::new();
    for graph in [&m.graph, block.expect("the drafter's block")] {
        let mut g: ModelGraph = graph.clone();
        let s = split(&mut g, LINES, GPUS).expect("a split");
        let ops = g.registered_specs();
        for (u, law) in s.parts.iter().zip(&s.laws) {
            assert_eq!(u.ops.len() as u64, GPUS);
            if law.id == LAW {
                let name = |n: &u64| {
                    (
                        ops[*n as usize].id.clone(),
                        ops[*n as usize].attributes.clone(),
                    )
                };
                let lists = u.in_slices.iter().map(|l| {
                    l.as_ref()
                        .map(|l| l.ops.iter().map(name).collect::<Vec<_>>())
                });
                let key = (
                    name(&u.op),
                    u.ops.iter().map(name).collect::<Vec<_>>(),
                    lists.collect::<Vec<_>>(),
                );
                all.entry(key).or_insert_with(|| (ops.clone(), u.clone()));
            }
        }
    }
    all.into_values().collect()
}

/// **Each operator that the law shares out by what the operator says of itself gives in four parts
/// what it gives whole**; and with two GPUs' runs of any one cut input exchanged it does not.
#[test]
fn an_operator_in_four_parts_gives_the_whole_ones_numbers() {
    let (mut asked, mut dense) = (BTreeMap::new(), 0);
    for (ops, u) in rows() {
        let spec = &ops[u.op as usize];
        let Some(ins) = inputs(spec) else {
            dense += 1;
            continue;
        };
        let whole = result(spec, &ins);
        assert!(
            whole.iter().all(|x| x.is_finite()) && whole.iter().any(|x| *x != whole[0]),
            "{} {:?}",
            spec.id,
            spec.attributes
        );
        let parts = joined(&ops, &u, &ins);
        let off = whole
            .iter()
            .zip(&parts)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(
            (whole.len(), off),
            (parts.len(), None),
            "{} {:?}: the first number that is another",
            spec.id,
            spec.attributes
        );
        // The part that each GPU gives is the run of the whole that the row names for it.
        let runs = u
            .out_slices
            .as_ref()
            .expect("a result that is cut")
            .ops
            .iter();
        let runs: Vec<f64> = runs
            .flat_map(|n| result(&ops[*n as usize], &[vec![whole.clone()]]))
            .collect();
        assert!(
            runs == whole,
            "{} {:?}: the runs of the result",
            spec.id,
            spec.attributes
        );
        let cuts: Vec<usize> = (0..ins.len())
            .filter(|i| u.in_slices[*i].is_some())
            .collect();
        assert!(!cuts.is_empty(), "{}: nothing is cut", spec.id);
        for i in &cuts {
            let mut wrong = u.clone();
            wrong.in_slices[*i].as_mut().expect("cut").ops.swap(1, 2);
            assert!(
                joined(&ops, &wrong, &ins) != whole,
                "{} {:?}: input {i} exchanged is not seen",
                spec.id,
                spec.attributes
            );
        }
        println!(
            "SPLIT {} {:?}: inputs {cuts:?} of {} are cut, {} numbers",
            spec.id,
            spec.attributes,
            ins.len(),
            whole.len()
        );
        *asked.entry(spec.id.clone()).or_insert(0) += 1;
    }
    println!("asked: {asked:?}; of the dense law's operators: {dense}");
    let mut want = [
        own::ATTEND_BLOCK,
        own::ATTEND_BLOCKS,
        own::CUT_GATED_SILU,
        own::GROUPED_MATMUL,
        own::QUANT_MX,
        own::RMS_SCALE,
        own::ROTATE_PAIRS,
        own::UNROTATE_PAIRS,
    ];
    want.sort_unstable();
    assert_eq!(asked.keys().map(String::as_str).collect::<Vec<_>>(), want);
}

/// **A rounding in groups that is cut inside a group is no split**, which is why the law asks where
/// a part ends: numbers that share a scale have to stay on one GPU.
#[test]
fn a_rounding_cut_inside_a_group_gives_other_numbers() {
    let row = |n: u64| RegisteredSpecWire {
        id: own::QUANT_MX.into(),
        attributes: vec![n, 128.min(n), 8, 22],
    };
    // The second half of the group is smaller by 2^16. Under the scale of the first it lies at the
    // end of the format, where codes are far apart; alone it has a finer scale. A half that is
    // smaller by some hundred times shows nothing: the format's own exponent holds it under either
    // scale.
    let x: Vec<f64> = some(1, 128)
        .iter()
        .enumerate()
        .map(|(i, x)| if i < 64 { *x } else { x / 65_536.0 })
        .collect();
    let whole = result(&row(128), &[vec![x.clone()]]);
    let halves = [&x[..64], &x[64..]]
        .map(|h| result(&row(64), &[vec![h.to_vec()]]))
        .concat();
    assert_ne!(whole, halves);
}
