//! The tiny block-diffusion plan on the simulated device: each unit's launch in plan order, one
//! record a round, as an engine would submit them. Every round's block must be the one a separate
//! program computes.
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_keys::{OneRequestEntry, InvocationKeys};
use coral_runtime_table_checks::staged_facts::record_group::TableState;
use coral_model_diffusion::graph::{nodes, Nodes};
use coral_planner_block_diffusion::plan::{
    BEFORE, INPUT_PLAN, LOAD_PLAN, ROUND_PLAN, ROWS, UNIT, PROMPT_TOKENS,
};
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::block::{plans as block_plans, *};
use coral_test_plans::read::ReadBlockPlan;
use crate::records::{key_parts, listed, value, Given, PlanRecords};
use std::collections::BTreeMap;
use vstd::prelude::Ghost;

use crate::support::{floats, Machine};

/// 64-bit words as the device stores them.
fn to_le_bytes(x: &[i64]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A device with the weights loaded, which runs records of block requests one after another.
pub(crate) struct Served<'a> {
    pub(crate) device: Machine<'a>,
    built: &'a ReadBlockPlan,
    n: &'a Nodes,
}

impl<'a> Served<'a> {
    pub(crate) fn new(built: &'a ReadBlockPlan, n: &'a Nodes, context: i64) -> Served<'a> {
        Served::with(built, n, context, false)
    }

    /// The device with every run kept from the load on (`Machine::keep`).
    pub(crate) fn kept(built: &'a ReadBlockPlan, n: &'a Nodes, context: i64) -> Served<'a> {
        Served::with(built, n, context, true)
    }

    fn with(built: &'a ReadBlockPlan, n: &'a Nodes, context: i64, keep: bool) -> Served<'a> {
        assert_eq!((ROWS.0, PROMPT_TOKENS.0, BEFORE.0, UNIT.0), (0, 1, 2, 3));
        // What outlives a record is one piece of memory in every plan; all else is the plan's own.
        let piece = |plan: usize, alloc: usize| match alloc < built.lasting {
            true => alloc.to_string(),
            false => format!("{plan} {alloc}"),
        };
        let mut device = Machine::new(&built.data, vec![1, 1, 0, 0], piece);
        device.keep = keep;
        for w in weights(context).expect("weights") {
            let (.., host) = built
                .weights
                .iter()
                .find(|(n, ..)| n.0 == w.node)
                .expect("a weight of the plan");
            device.write(LOAD_PLAN, *host, &floats(&w.values));
        }
        device.run(LOAD_PLAN);
        Served { device, built, n }
    }

    /// Round `round` of the request with `prompt`, which has unit `unit`, and before its first the
    /// record that takes the prompt in: its block as the host gets it, and the bits of its logits,
    /// two a word.
    pub(crate) fn round(
        &mut self,
        unit: usize,
        prompt: &[i64],
        round: usize,
    ) -> (Vec<i64>, Vec<i64>) {
        let plan = ROUND_PLAN;
        self.device.params = vec![1, prompt.len() as i64, 0, unit as i64];
        if round == 0 {
            // What an earlier request left behind: the first round must not read it.
            let (kept, stride) = (
                self.built.buffers[self.n.unmask.0 as usize],
                self.built.strides[self.n.unmask.0 as usize],
            );
            self.device.write_at(
                INPUT_PLAN,
                kept,
                unit as u64 * stride,
                &to_le_bytes(&[4; BLOCK]),
            );
            self.device
                .write(INPUT_PLAN, self.built.prompt, &self.staged(prompt));
            self.device.run(INPUT_PLAN);
        }
        self.device.params[BEFORE.0 as usize] = i64::from(round > 0);
        self.device.run(plan);
        let logits = self.built.buffers[self.n.logits.0 as usize];
        let read =
            |b: BufferIx, count: usize| (0..count).map(|j| self.device.word(plan, b, j)).collect();
        (
            read(self.built.block, BLOCK),
            read(logits, BLOCK * VOCAB / 2),
        )
    }
}

impl Served<'_> {
    /// The inbox of the input record of the request with `prompt`, as checked code writes it.
    fn staged(&self, prompt: &[i64]) -> Vec<u8> {
        let d = &self.built.data;
        let keys = key_parts(d).expect("known keys");
        let o = PlanRecords::open(d, &keys, INPUT_PLAN, InvocationKind::TakesInput)
            .expect("the input plan");
        let values: Vec<_> = prompt
            .iter()
            .zip(1..)
            .map(|(w, step)| value(step, self.n.prompt.0, vec![*w]))
            .collect();
        let last = OneRequestEntry {
            first: 1,
            input_tokens: prompt.len(),
            takes_input: true,
            back: None,
            den: Ghost::assume_new(),
            load: Ghost::assume_new(),
        };
        let g = Given {
            pages: &listed(0, &[]),
            values: &values,
            fed: &[],
            feed: None,
        };
        o.written(&InvocationKeys::Last(&last), &g, &TableState::open(vec![]))
            .expect("a record")
    }
}

/// The blocks that `prompt` gets, one a round, from the plan for prompts of up to `context` tokens.
pub(crate) fn on_device(
    built: &ReadBlockPlan,
    n: &Nodes,
    context: i64,
    prompt: &[i64],
) -> Vec<Vec<i64>> {
    with_logits(built, n, context, prompt)
        .into_iter()
        .map(|(block, _)| block)
        .collect()
}

/// Each round's block, and the bits of its logits.
fn with_logits(
    built: &ReadBlockPlan,
    n: &Nodes,
    context: i64,
    prompt: &[i64],
) -> Vec<(Vec<i64>, Vec<i64>)> {
    let mut s = Served::new(built, n, context);
    (0..SCHEDULE.len())
        .map(|round| s.round(1, prompt, round))
        .collect()
}

/// The model once more, straight from its definition: no padding, no buffers kept, 64-bit numbers
/// throughout.
pub(crate) struct Reference {
    w: BTreeMap<String, Vec<f64>>,
}

type Rows = Vec<Vec<f64>>;

impl Reference {
    pub(crate) fn new(context: i64) -> Reference {
        let all = weights(context).expect("weights");
        let wide = |t: BlockWeight| (t.name, t.values.iter().map(|x| f64::from(*x)).collect());
        Reference {
            w: all.into_iter().map(wide).collect(),
        }
    }

    fn row(&self, name: &str, i: usize) -> Vec<f64> {
        self.w[&format!("{name}.weight")][i * HIDDEN..(i + 1) * HIDDEN].to_vec()
    }

    fn norm(&self, name: &str, x: &Rows) -> Rows {
        let g = self.row(name, 0);
        x.iter()
            .map(|r| {
                let rms = (r.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64 + 1e-5).sqrt();
                r.iter().zip(&g).map(|(v, g)| v / rms * g).collect()
            })
            .collect()
    }

    fn times(&self, name: &str, x: &Rows) -> Rows {
        let w = &self.w[&format!("{name}.weight")];
        x.iter()
            .map(|r| {
                w.chunks(r.len())
                    .map(|c| c.iter().zip(r).map(|(a, b)| a * b).sum())
                    .collect()
            })
            .collect()
    }

    /// The logits of the block's places for the ids of prompt and block.
    fn logits(&self, ids: &[i64]) -> Rows {
        let sum = |a: &Rows, b: &Rows| -> Rows {
            a.iter()
                .zip(b)
                .map(|(p, q)| p.iter().zip(q).map(|(x, y)| x + y).collect())
                .collect()
        };
        let mut x: Rows = ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let (t, p) = (
                    self.row("embed_tokens", *id as usize),
                    self.row("embed_places", i),
                );
                t.iter().zip(&p).map(|(a, b)| a + b).collect()
            })
            .collect();
        for l in 0..LAYERS {
            let name = |s: &str| format!("layers.{l}.{s}");
            let n = self.norm(&name("input_norm"), &x);
            let [q, k, v] = ["q_proj", "k_proj", "v_proj"].map(|s| self.times(&name(s), &n));
            let dim = HIDDEN / HEADS;
            let seen: Rows = q
                .iter()
                .map(|q| {
                    (0..HEADS)
                        .flat_map(|h| {
                            let part = h * dim..(h + 1) * dim;
                            let score = |k: &Vec<f64>| {
                                let dot: f64 = q[part.clone()]
                                    .iter()
                                    .zip(&k[part.clone()])
                                    .map(|(a, b)| a * b)
                                    .sum();
                                (dot / (dim as f64).sqrt()).exp()
                            };
                            let s: Vec<f64> = k.iter().map(score).collect();
                            let total: f64 = s.iter().sum();
                            let v = &v;
                            part.clone()
                                .map(move |c| s.iter().zip(v).map(|(s, v)| s / total * v[c]).sum())
                                .collect::<Vec<f64>>()
                        })
                        .collect()
                })
                .collect();
            x = sum(&x, &self.times(&name("o_proj"), &seen));
            let n = self.norm(&name("ffn_norm"), &x);
            let (gate, up) = (
                self.times(&name("gate_proj"), &n),
                self.times(&name("up_proj"), &n),
            );
            let act: Rows = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| {
                    g.iter()
                        .zip(u)
                        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                        .collect()
                })
                .collect();
            x = sum(&x, &self.times(&name("down_proj"), &act));
        }
        self.times(
            "lm_head",
            &self.norm("norm", &x)[ids.len() - BLOCK..].to_vec(),
        )
    }

    pub(crate) fn blocks(&self, prompt: &[i64]) -> Vec<Vec<i64>> {
        let mut block = vec![MASK; BLOCK];
        SCHEDULE
            .iter()
            .map(|goal| {
                let logits = self.logits(&[prompt, &block].concat());
                // Every masked place with its best token, the surest place first.
                let mut open: Vec<(f64, usize, i64)> = (0..BLOCK)
                    .filter(|j| block[*j] == MASK)
                    .map(|j| {
                        let best = (0..VOCAB - 1)
                            .max_by(|a, b| logits[j][*a].total_cmp(&logits[j][*b]))
                            .expect("a token");
                        (logits[j][best], j, best as i64)
                    })
                    .collect();
                open.sort_by(|a, b| b.0.total_cmp(&a.0));
                let filled = BLOCK - open.len();
                for (_, j, token) in open.into_iter().take(goal - filled) {
                    block[j] = token;
                }
                block.clone()
            })
            .collect()
    }
}

pub(crate) const PROMPTS: [&[i64]; 4] = [&[3], &[7, 1, 4], &[2, 2, 9, 0], &[5, 8, 6, 1, 0, 3]];
pub(crate) const CONTEXT: i64 = 6;

pub(crate) fn built(context: i64) -> (ReadBlockPlan, Nodes) {
    (
        block_plans(config(context)).expect("a plan"),
        nodes(&mut config(context)).expect("nodes"),
    )
}

#[test]
fn every_round_leaves_the_block_the_model_defines() {
    let (p, n) = built(CONTEXT);
    let reference = Reference::new(CONTEXT);
    let mut order = vec![];
    for prompt in PROMPTS {
        let got = on_device(&p, &n, CONTEXT, prompt);
        assert_eq!(got, reference.blocks(prompt), "{prompt:?}");
        for (block, goal) in got.iter().zip(SCHEDULE) {
            assert_eq!(block.iter().filter(|x| **x != MASK).count(), goal);
        }
        for w in got.windows(2) {
            assert!(
                w[0].iter().zip(&w[1]).all(|(a, b)| *a == MASK || a == b),
                "a filled place keeps its word"
            );
        }
        order.push(
            got[0]
                .iter()
                .position(|x| *x != MASK)
                .expect("a filled place"),
        );
    }
    // Places are not filled from the left.
    assert!(order.iter().any(|first| *first > 0), "{order:?}");
}

/// The blocks of three requests, each with the unit `units` gives it. They run in turn, and each
/// starts one turn after the one before it, so a first round comes between later ones.
fn in_turn(
    built: &ReadBlockPlan,
    n: &Nodes,
    units: [usize; 3],
    prompts: [&[i64]; 3],
) -> [Vec<Vec<i64>>; 3] {
    let mut s = Served::new(built, n, CONTEXT);
    let mut got = [vec![], vec![], vec![]];
    for turn in 0..SCHEDULE.len() + 2 {
        for r in 0..3 {
            if let Some(round) = turn.checked_sub(r).filter(|k| *k < SCHEDULE.len()) {
                got[r].push(s.round(units[r], prompts[r], round).0);
            }
        }
    }
    got
}

#[test]
fn requests_in_turn_get_the_blocks_they_get_alone() {
    let (p, n) = built(CONTEXT);
    assert_eq!(REQUESTS, 3);
    let mut mixed = 0;
    for (a, b, c) in [(0, 1, 2), (1, 2, 3), (3, 0, 1), (2, 3, 0)] {
        let prompts = [PROMPTS[a], PROMPTS[b], PROMPTS[c]];
        let alone = prompts.map(|x| on_device(&p, &n, CONTEXT, x));
        assert_eq!(in_turn(&p, &n, [0, 1, 2], prompts), alone, "{prompts:?}");
        assert_eq!(in_turn(&p, &n, [2, 0, 1], prompts), alone, "{prompts:?}");
        // The control: two requests with one unit read each other's prompt and block.
        mixed += usize::from(in_turn(&p, &n, [0, 0, 1], prompts) != alone);
    }
    assert_eq!(mixed, 4);
}

/// Units are used again, after a finished or a dropped request, while the request in unit 2 waits
/// after its first round.
#[test]
fn a_unit_can_be_used_again() {
    let (p, n) = built(CONTEXT);
    let alone = |x: &[i64]| on_device(&p, &n, CONTEXT, x);
    let rounds = |s: &mut Served, unit: usize, x: &[i64]| -> Vec<Vec<i64>> {
        (0..SCHEDULE.len()).map(|k| s.round(unit, x, k).0).collect()
    };
    let (long, short, other) = (PROMPTS[3], PROMPTS[0], PROMPTS[1]);
    assert!(short.len() < long.len());
    let mut s = Served::new(&p, &n, CONTEXT);
    let first = s.round(2, other, 0).0;
    // A shorter prompt after a longer one: the longer one's last tokens stay in the unit, and
    // nothing reads them.
    assert_eq!(rounds(&mut s, 0, long), alone(long));
    assert_eq!(rounds(&mut s, 0, short), alone(short));
    // A request dropped after two rounds: another takes its unit, and it starts again in a third
    // one.
    let dropped: Vec<Vec<i64>> = (0..2).map(|k| s.round(1, long, k).0).collect();
    assert_eq!(dropped, alone(long)[..2]);
    assert_eq!(rounds(&mut s, 1, short), alone(short));
    assert_eq!(rounds(&mut s, 0, long), alone(long));
    // The one that waited goes on where it was.
    let rest: Vec<Vec<i64>> = (1..SCHEDULE.len())
        .map(|k| s.round(2, other, k).0)
        .collect();
    assert_eq!([vec![first], rest].concat(), alone(other));
}

#[test]
fn more_room_for_the_prompt_changes_no_block() {
    let (small, big) = (built(CONTEXT), built(CONTEXT + 5));
    for prompt in PROMPTS {
        let a = on_device(&small.0, &small.1, CONTEXT, prompt);
        assert_eq!(
            a,
            on_device(&big.0, &big.1, CONTEXT + 5, prompt),
            "{prompt:?}"
        );
    }
}

#[test]
fn a_changed_plan_computes_something_else() {
    let (good, n) = built(CONTEXT);
    let blocks = |p: &ReadBlockPlan| PROMPTS.map(|x| on_device(p, &n, CONTEXT, x));
    let logits = |p: &ReadBlockPlan| PROMPTS.map(|x| with_logits(p, &n, CONTEXT, x).remove(0).1);
    // The launch argument `slot` of the kernels whose entry id has `name` in it, set to the
    // constant `value`.
    let changed = |name: &str, slot: usize, value: i64| {
        let (mut p, _) = built(CONTEXT);
        let mut hits = 0;
        // A round's kernels come first in its plan, whose contracts come after the input plan's.
        let first = p.data.plans[INPUT_PLAN].units.len();
        for (i, k) in p
            .kernels
            .iter()
            .enumerate()
            .filter(|(_, k)| k.contains(name))
        {
            match p.data.contracts[first + i].events[0].launches[0]
                .args
                .get_mut(slot)
            {
                Some(coral_plan_ir::data::ArgData::Scalar { value: v, .. }) => {
                    v.linear.constant = value;
                    v.linear.terms.clear();
                    hits += 1;
                }
                _ => panic!("{k} has no number in slot {slot}"),
            }
        }
        assert!(hits > 0, "{name}");
        p
    };
    // Every round starts from masks: the later blocks differ.
    assert_ne!(blocks(&changed("block-ids", 4, 0)), blocks(&good));
    // Padding counts as a place, or attention sees it: the first round's logits differ for every
    // prompt that has padding.
    for name in ["block-places", "block-marks"] {
        let (got, want) = (logits(&changed(name, 3, -1)), logits(&good));
        for ((got, want), prompt) in got.iter().zip(&want).zip(PROMPTS) {
            assert_eq!(
                got == want,
                prompt.len() as i64 == CONTEXT,
                "{name} {prompt:?}"
            );
        }
    }
}

#[test]
fn a_record_stages_its_prompts_tokens_and_nothing_else() {
    let (p, n) = built(CONTEXT);
    let s = Served::new(&p, &n, CONTEXT);
    let room = CONTEXT as usize * 8;
    let mut want = to_le_bytes(&[7, 1, 4]);
    want.resize(room, 0);
    assert_eq!(s.staged(&[7, 1, 4]), want);
    // The longest prompt leaves no zeros.
    assert_eq!(
        s.staged(&[5, 8, 6, 1, 0, 3]),
        to_le_bytes(&[5, 8, 6, 1, 0, 3])
    );
}
