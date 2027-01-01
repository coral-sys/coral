//! **A wrong plan of DeepSeek-V2-Lite over eight chips is refused at the start**: the plans of
//! `deepseek_plans.rs` with one fault each, their steps merged whole, and the honest plans accepted
//! beside them. What no other model of the mesh has: values and whole weights that are there once
//! for all ranks, so that the wrong one is another layer's; a latent and a turned key at one
//! position of one pool; and that pool under eight pointers, a part on each chip. How a case is
//! planted, judged and counted stands in `planted.rs`.
use crate::deepseek_plans::{model, plans};
use crate::planted::*;
use coral_kernel_tpu::programs::V6E;
use coral_model_deepseek2::graph::own as own_ops;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};
use coral_plan_schema::token_step::ops;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::Plans;
use std::sync::LazyLock;

static DEEPSEEK: LazyLock<Honest> = LazyLock::new(|| {
    let model = model();
    let plans = plans(&model);
    Honest::new(model, plans, 2048, &[], (V6E, |_| Merging::WholeStep))
});

/// The layer in which most faults stand.
const LAYER: u64 = 13;

/// Weights that are cut: by the scores, by the inner width of the shared block and of the dense
/// layer, by the vocabulary.
const SCORES: &str = "model.layers.13.mlp.gate.weight";
const SHARED_DOWN: &str = "model.layers.13.mlp.shared_experts.down_proj.weight";
const DENSE_UP: &str = "model.layers.0.mlp.up_proj.weight";
const HEAD: &str = "lm_head.weight";
const CUT: [&str; 4] = [SCORES, SHARED_DOWN, DENSE_UP, HEAD];
/// Weights that are there once, whole on each chip, each with another of its shape.
const EMBED: &str = "model.embed_tokens.weight";
const ONCE: [(&str, &str); 6] = [
    (
        "model.layers.13.self_attn.q_proj.weight",
        "model.layers.14.self_attn.q_proj.weight",
    ),
    (
        "model.layers.13.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.14.self_attn.kv_a_proj_with_mqa.weight",
    ),
    (
        "model.layers.13.self_attn.kv_a_layernorm.weight",
        "model.layers.14.self_attn.kv_a_layernorm.weight",
    ),
    (
        "model.layers.13.self_attn.kv_b_proj.weight",
        "model.layers.14.self_attn.kv_b_proj.weight",
    ),
    (
        "model.layers.13.self_attn.o_proj.weight",
        "model.layers.14.self_attn.o_proj.weight",
    ),
    (EMBED, HEAD),
];

#[test]
fn a_wrong_slice_of_a_cut_weight() {
    let cases: Vec<_> = CUT
        .into_iter()
        .flat_map(|name| of_a_cut_weight(&DEEPSEEK, name))
        .collect();
    all_refused(&DEEPSEEK, &cases);
}

/// A weight that all chips have whole gets the bytes of another one.
#[test]
fn a_whole_weight_with_the_bytes_of_another() {
    let cases: Vec<_> = ONCE
        .into_iter()
        .flat_map(|(name, from)| of_a_copied_weight(&DEEPSEEK, name, from))
        .collect();
    all_refused(&DEEPSEEK, &cases);
}

#[test]
fn a_unit_that_reads_another_ranks_weight() {
    let mut cases: Vec<_> = CUT
        .into_iter()
        .map(|name| names_the_next(&DEEPSEEK, name))
        .collect();
    for name in CUT {
        // Two steps without a head of its own, the one of 1,024 rows, and one with few lists.
        cases.extend([0, 1, 5, 7].map(|step| reads_the_next(&DEEPSEEK, name, step, NOT_THERE)));
    }
    all_refused(&DEEPSEEK, &cases);
}

#[test]
fn a_certificate_of_another_cut() {
    let cases: Vec<_> = [SCORES, SHARED_DOWN, HEAD]
        .into_iter()
        .flat_map(|name| of_the_certificate(&DEEPSEEK, name))
        .collect();
    all_refused(&DEEPSEEK, &cases);
}

// ---------------------------------------------------------------- What is made once
/// The node of the operator `id` in `layer`.
fn node_of(p: &Plans, id: &str, layer: u64) -> usize {
    let g = &p.deployment.reference_graph;
    let is = |n: &usize| {
        p.deployment.policy.ops[g.nodes[*n].op as usize].id == id
            && DEEPSEEK.model.region_of[*n] == Some(layer)
    };
    (0..g.nodes.len()).find(is).expect("a node")
}

/// The one buffer of the value of `n` in plan `q`.
fn value(p: &Plans, q: usize, n: usize) -> BufferIxWire {
    let mut homes = p.plans[q].homes.iter();
    let of = homes.find(|(r, h, _)| *r == 0 && matches!(h, Home::Value(m, 0) if *m == n as u64));
    of.unwrap_or_else(|| panic!("node {n} has no buffer")).2
}

/// A unit takes the value of `id` from the layer before. The planner looks for the hints of the
/// faulty plan, so that no old one is refused in place of the value.
fn takes_the_layer_before(id: &'static str, why: &'static str) -> Case {
    case(
        ("l1", why),
        format!("a unit takes {id} of the layer before"),
        move |p| {
            let q = serving(p)[0];
            let [n, m] = [LAYER, LAYER - 1].map(|l| node_of(p, id, l));
            let (a, b) = (value(p, q, n), value(p, q, m));
            let (u, _) = reader(p, q, n as u64, 0);
            moved(p, q, u, &instead(a, b));
            (q, u)
        },
    )
}

/// A unit reads the whole weight of the next layer.
fn reads_the_next_layers(name: &'static str, from: &'static str) -> Case {
    with_old_hints(case(
        ("l2", NOT_THERE),
        format!("a unit reads {from} in place of {name}"),
        move |p| {
            let q = serving(p)[0];
            let (u, a) = reader(p, q, node(&DEEPSEEK, name), 0);
            let (_, b) = reader(p, q, node(&DEEPSEEK, from), 0);
            moved(p, q, u, &instead(a, b));
            (q, u)
        },
    ))
}

#[test]
fn a_value_or_a_weight_of_another_layer() {
    // The experts ask for bounds of the choice that they read, and those are another buffer's.
    let mut cases = vec![
        takes_the_layer_before(own_ops::ATTEND_LATENT, NOT_THERE),
        takes_the_layer_before(own_ops::EXPERT_CHOICE, OTHER_FACT),
    ];
    // The embedding has no other layer.
    let layers = ONCE.into_iter().filter(|(name, _)| *name != EMBED);
    cases.extend(layers.map(|(name, from)| reads_the_next_layers(name, from)));
    all_refused(&DEEPSEEK, &cases);
}

/// The certificate cuts the attention in eight, as it does a product.
#[test]
fn a_certificate_that_cuts_the_attention() {
    let cases = [case(
        ("h", NO_SUCH_CUT),
        "the certificate cuts the attention in eight",
        |p| {
            let cut = product(&DEEPSEEK, p, SCORES);
            let n = node_of(p, own_ops::ATTEND_LATENT, LAYER);
            assert_eq!(p.deployment.cert[n], RewriteWire::Identity);
            p.deployment.cert[n] = p.deployment.cert[cut].clone();
            attends(p)
        },
    )];
    all_refused(&DEEPSEEK, &cases);
}

// ---------------------------------------------------------------- The pool
/// The one pool of `layer`, in the plan `q`.
fn pool(p: &Plans, q: usize, layer: u64) -> BufferIxWire {
    kept(p, q, layer, 0)
}

/// The plan of the smallest step, and in it the unit that attends in the layer.
fn attends(p: &Plans) -> At {
    let q = serving(p)[0];
    let all = units(p, q, own_ops::ATTEND_LATENT, pool(p, q, LAYER));
    assert_eq!(all.len(), 1);
    (q, all[0])
}

/// The unit that stores in the layer, in the same plan.
fn stores(p: &Plans) -> At {
    let q = serving(p)[0];
    let all = writers(p, q, pool(p, q, LAYER));
    assert_eq!(all.len(), 1);
    (q, all[0])
}

/// The bytes of a position at which its latent and its turned key begin, and the first that no
/// contract writes.
const LATENT: i64 = 0;
const KEY: i64 = 1_024;
const FREE: i64 = 1_152;

/// The ports of the attention over its pool: the latents', then the turned keys'.
fn ports(p: &Plans, (q, u): At) -> [usize; 2] {
    let of = pool(p, q, LAYER);
    [LATENT, KEY].map(|at| {
        let all = contract(p, q, u).inputs.iter();
        let is = |i: &PortWire| {
            let c = &i.view.cells[0];
            c.buffer == of && c.offset.linear.constant == at
        };
        let found: Vec<_> = all.enumerate().filter(|(_, i)| is(i)).collect();
        assert_eq!(found.len(), 1, "one port at byte {at}");
        found[0].0
    })
}

/// The launch of a unit has two of its eight pointers into the pool in each other's place, or one
/// of them twice: a chip gets the pages of another one.
fn pointers(what: &'static str, at: fn(&Plans) -> At, twice: bool) -> Case {
    let how = if twice {
        "one chip's part twice"
    } else {
        "two chips' parts exchanged"
    };
    with_old_hints(case(
        ("p1", OTHER_KERNEL),
        format!("{what}: {how} in the launch"),
        move |p| {
            let (q, u) = at(p);
            let of = pool(p, q, LAYER);
            let args = &mut own(p, q, u).events[0].launches[0].args;
            let to: Vec<usize> = (0..args.len())
                .filter(|n| matches!(&args[*n], ArgWire::Ptr { buffer, .. } if *buffer == of))
                .collect();
            assert_eq!(to.len(), 8, "a pointer for each chip");
            let (a, b) = (to[RANK as usize], to[OTHER as usize]);
            assert_ne!(args[a], args[b]);
            if twice {
                args[b] = args[a].clone();
            } else {
                args.swap(a, b);
            }
            (q, u)
        },
    ))
}

#[test]
fn a_chip_that_gets_the_pages_of_another() {
    let cases = [false, true].into_iter().flat_map(|twice| {
        [
            pointers("the attention", attends, twice),
            pointers("the store", stores, twice),
        ]
    });
    all_refused(&DEEPSEEK, &cases.collect::<Vec<_>>());
}

/// One port of a contract lies in a pool that its launch is not given.
const NOT_GIVEN: &str = "Devices: the contract cites a buffer no event reads";

/// The attention reads the pool of the layer before, wholly or in one of its two ports.
#[test]
fn an_attention_over_another_layers_pool() {
    let before = |p: &Plans, q| (pool(p, q, LAYER), pool(p, q, LAYER - 1));
    let port = |which: usize| {
        let what = ["the latents", "the turned keys"][which];
        with_old_hints(case(
            ("p2", NOT_GIVEN),
            format!("an attention reads {what} of the layer before, and the rest of its own"),
            move |p| {
                let at = attends(p);
                let (port, (_, other)) = (ports(p, at)[which], before(p, at.0));
                for c in &mut own(p, at.0, at.1).inputs[port].view.cells {
                    c.buffer = other;
                }
                at
            },
        ))
    };
    let all = with_old_hints(case(
        ("p3", READS_OTHER_PAGES),
        "an attention reads the pool of the layer before",
        move |p| {
            let at = attends(p);
            let (a, b) = before(p, at.0);
            moved(p, at.0, at.1, &instead(a, b));
            at
        },
    ));
    all_refused(&DEEPSEEK, &[port(0), port(1), all]);
}

/// A latent has 512 numbers and a key 64, so a port or a stored value that goes by the other's name
/// is of another length than the value.
const OTHER_LENGTH: &str = "members of another length than its value";
const OTHER_FORM: &str = "Bindings: the binding's lists, names or views do not have the contract's form, or a port feeds nothing";

/// The latent and the turned key of one position, each taken for the other.
#[test]
fn the_latent_and_the_key_of_a_position_exchanged() {
    let cases = [
        case(
            ("x1", OTHER_NODE),
            "the attention takes the turned keys for the latents",
            |p| {
                let at = attends(p);
                let [latent, key] = ports(p, at).map(|n| OperandWire::Input(n as u64));
                let body = &mut own(p, at.0, at.1).body;
                let mut args = body.iter_mut().map(|b| &mut b.args);
                let args = args.find(|a| a.contains(&latent)).expect("the attention");
                assert_eq!(args[3..], [latent, key]);
                args.swap(3, 4);
                at
            },
        ),
        with_old_hints(case(
            ("x2", OTHER_LENGTH),
            "the ports of the attention name each other's value",
            |p| {
                let at = attends(p);
                let [latent, key] = ports(p, at);
                let c = own(p, at.0, at.1);
                let args = c.body.iter_mut().flat_map(|b| &mut b.args);
                for x in args {
                    if let OperandWire::Input(n) = x {
                        let to = swap(BufferIxWire(latent as u64), BufferIxWire(key as u64));
                        *n = to(BufferIxWire(*n)).0;
                    }
                }
                let named = &mut p.deployment.plans[at.0].units[at.1].binding.inputs;
                named.swap(latent, key);
                at
            },
        )),
        with_old_hints(case(
            ("x3", OTHER_FORM),
            "the store names what it keeps at each place of a position by the other's name",
            |p| {
                let (q, u) = stores(p);
                let of = pool(p, q, LAYER);
                let outs: Vec<_> = contract(p, q, u)
                    .outputs
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.view.cells[0].buffer == of)
                    .map(|(n, _)| n)
                    .collect();
                assert_eq!(outs.len(), 2, "a latent and a key");
                own(p, q, u);
                let named = &mut p.deployment.plans[q].units[u].binding.outputs;
                named.swap(outs[0], outs[1]);
                (q, u)
            },
        )),
        with_old_hints(case(
            ("x4", OWN_STATE),
            "the attention reads the turned keys where nobody writes",
            |p| {
                let at = attends(p);
                let [_, key] = ports(p, at);
                for c in &mut own(p, at.0, at.1).inputs[key].view.cells {
                    c.offset.linear.constant = FREE;
                }
                at
            },
        )),
    ];
    all_refused(&DEEPSEEK, &cases);
}

// ---------------------------------------------------------------- Values and joins
#[test]
fn values_handed_to_another_rank() {
    let cases = [
        crosswise(
            own_ops::EXPERT_PRODUCT,
            "two ranks' experts have each other's inner numbers",
        ),
        crosswise(
            ops::GATED_SILU,
            "two ranks' gates have each other's numbers",
        ),
    ];
    all_refused(&DEEPSEEK, &cases);
}

#[test]
fn a_value_of_another_rank() {
    let all = kept_by_all(&DEEPSEEK.plans);
    let of = |m: Made| all.iter().filter(|x| x.2 == m).count();
    let (parts, copies, once) = (of(Made::Parts), of(Made::Copies), of(Made::Once));
    eprintln!("WRONG values asked: {parts} parts, {copies} copies, {once} made once");
    assert!(parts > 0 && copies == 0);
    let cases: Vec<_> = all
        .iter()
        .map(|(n, id, made)| takes_the_next(*n, id, *made))
        .collect();
    all_refused(&DEEPSEEK, &cases);
}

#[test]
fn every_join_in_another_order() {
    let all = joins(&DEEPSEEK.plans);
    eprintln!("WRONG joins asked: {all:?}");
    let of = |name: &str| all.iter().filter(|j| j.0.contains(name)).count();
    // The router's scores and the head at the least, and a sum of the experts.
    assert!(of("routes") == 1 && of("head") == 1 && of("experts") > 0);
    let cases: Vec<_> = all
        .iter()
        .flat_map(|(name, u, n)| [false, true].map(|twice| of_the_join(name, *u, *n, twice)))
        .collect();
    all_refused(&DEEPSEEK, &cases);
}

/// The certificate has the choice of the experts made by each rank for itself.
#[test]
fn a_choice_that_each_rank_makes() {
    let cases = [case(
        ("e", NO_COPIES),
        "each rank chooses its experts for itself, in the certificate",
        |p| {
            let q = serving(p)[0];
            let g = &p.deployment.reference_graph;
            let is = |n: &usize| {
                p.deployment.policy.ops[g.nodes[*n].op as usize].id == own_ops::EXPERT_CHOICE
                    && DEEPSEEK.model.region_of[*n] == Some(LAYER)
            };
            let n = (0..g.nodes.len()).find(is).expect("a choice") as u64;
            // Copy `c` is the node's `c + 1`. The whole of a cut reader has the first copy, and
            // part `k` that of its rank.
            let mut uses = vec![];
            for (at, node) in g.nodes.iter().enumerate() {
                let cut = matches!(p.deployment.cert[at], RewriteWire::Partition { .. });
                for (input, i) in (0..).zip(&node.inputs) {
                    if i.source.base.0 == n {
                        uses.extend((0..=if cut { 8 } else { 0 }).map(|sub: u64| UseWire {
                            consumer: NodeIdWire {
                                base: NodeIxWire(at as u64),
                                sub,
                            },
                            input,
                            copy: sub.saturating_sub(1),
                        }));
                    }
                }
            }
            assert_eq!(p.deployment.cert[n as usize], RewriteWire::Identity);
            p.deployment.cert[n as usize] = RewriteWire::Replicate { copies: 8, uses };
            let makes = |u: &usize| {
                let of = &p.deployment.plans[q].units[*u].binding.body_nodes;
                of.iter().any(|b| b.base.0 == n)
            };
            let u = (0..p.deployment.plans[q].units.len()).find(makes);
            (q, u.expect("the router"))
        },
    )];
    all_refused(&DEEPSEEK, &cases);
}

// ---------------------------------------------------------------- The token of the step before
/// The unit that gives each row its token, in the plan of the smallest step, and the buffers that
/// its launch names, in the order of its text: the host's tokens, the picks that the first chip
/// kept, the seven arrays beside them, whether a row takes one, which, and the token on each chip.
fn feeds(p: &Plans) -> (At, Vec<BufferIxWire>) {
    let q = serving(p)[0];
    let is = |u: &usize| {
        let mut body = contract(p, q, *u).body.iter();
        body.any(|b| p.deployment.policy.ops[b.op as usize].id == ops::FEED_TOKEN)
    };
    let all: Vec<usize> = (0..p.deployment.plans[q].units.len()).filter(is).collect();
    assert_eq!(all.len(), 1);
    let args = &contract(p, q, all[0]).events[0].launches[0].args;
    let named = args.iter().map(|a| match a {
        ArgWire::Ptr { buffer, .. } => *buffer,
        other => panic!("{other:?}"),
    });
    let named: Vec<_> = named.collect();
    assert_eq!(named.len(), 19);
    ((q, all[0]), named)
}

/// The places of [`feeds`]' buffers.
const TOLD: usize = 0;
const LAST: usize = 1;
const BESIDE: usize = 2;
const HAS: usize = 9;
const WHICH: usize = 10;
const TOKEN: usize = 11;

/// The port of the kept picks in the unit that feeds.
fn fed_port(p: &Plans) -> usize {
    let ((q, u), named) = feeds(p);
    let mut all = contract(p, q, u).inputs.iter();
    let at = all.position(|i| i.view.cells[0].buffer == named[LAST]);
    at.expect("the kept picks are read")
}

/// The pick that a row takes is not shown to be one that the step before left.
const NO_SUCH_WORD: &str = "a cell loads an index word that is not shown to be written";

/// **A token of another place, or of nobody**: a row that takes its token on the chips takes the
/// pick that the host's table says, out of what the first chip kept of the step before.
#[test]
fn a_token_that_is_not_the_one_of_the_step_before() {
    let of_feed =
        |why: &'static str, what: &'static str, change: fn(&mut Plans, At, &[BufferIxWire])| {
            with_old_hints(case(("y", why), what, move |p| {
                let (at, named) = feeds(p);
                change(p, at, &named);
                at
            }))
        };
    let cases = [
        of_feed(
            READS_OTHER_PAGES,
            "the tokens are taken from what lies on the second chip",
            |p, (q, u), b| moved(p, q, u, &instead(b[LAST], b[BESIDE])),
        ),
        of_feed(
            NOT_THERE,
            "each row takes the pick of its own number, and not the one that the table says",
            |p, (q, u), _| {
                let port = fed_port(p);
                own(p, q, u).inputs[port].view.cells[0].offset.words.clear();
            },
        ),
        of_feed(
            NO_SUCH_WORD,
            "the table of picks says who takes one, and the other one which",
            |p, (q, u), b| {
                // Both lie in the block of the step's tables, as words of 4 bytes.
                assert_eq!(b[HAS], b[WHICH]);
                let args = &contract(p, q, u).events[0].launches[0].args;
                let [has, which] = [HAS, WHICH].map(|n| match &args[n] {
                    ArgWire::Ptr { offset, .. } => offset.linear.constant / 4,
                    other => panic!("{other:?}"),
                });
                each_word(own(p, q, u), &mut |w| {
                    let at = &mut w.index.constant;
                    if *at == has {
                        *at = which;
                    } else if *at == which {
                        *at = has;
                    }
                });
            },
        ),
        of_feed(
            OTHER_FORM,
            "every row takes the host's token",
            |p, (q, u), _| {
                let port = fed_port(p) as u64;
                let c = own(p, q, u);
                let args = c.body.iter_mut().flat_map(|b| &mut b.args);
                for a in args.filter(|a| **a == OperandWire::Input(port)) {
                    *a = OperandWire::Input(0);
                }
            },
        ),
        with_old_hints(case(
            ("y", OTHER_FACT),
            "the embedding reads the host's tokens, past the feed",
            |p| {
                let ((q, _), named) = feeds(p);
                let is = |u: &usize| {
                    let mut inputs = contract(p, q, *u).inputs.iter();
                    inputs.any(|i| i.view.cells[0].buffer == named[TOKEN])
                };
                let u = (0..p.deployment.plans[q].units.len()).find(is);
                let u = u.expect("the embedding");
                moved(p, q, u, &instead(named[TOKEN], named[TOLD]));
                (q, u)
            },
        )),
        with_old_hints(case(
            ("y", NOT_THERE),
            "the head leaves its tokens on the second chip",
            |p| {
                let ((q, _), named) = feeds(p);
                let u = *writers(p, q, named[LAST]).last().expect("the head");
                moved(p, q, u, &swap(named[LAST], named[BESIDE]));
                (q, u)
            },
        )),
    ];
    all_refused(&DEEPSEEK, &cases);
}
