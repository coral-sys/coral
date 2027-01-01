//! `derive_expansions`: the optimized graph's expansions from the reference graph and the
//! certificate. An accepted replicated graph, and a negative control for each of these refusals,
//! asserting its cause: a derived graph past G2_NODE_CAP, uses out of order, and the replicated
//! expansion of a kept node. (Partitions, slices and laws: `tests/derive_parts.rs`.)
use coral_graph_ir::data::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_graph_ir::ids::*;
use coral_graph_ir::refusal::*;

fn nid(base: u64, sub: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub,
    }
}

fn cur(base: u64) -> InputData {
    InputData {
        source: nid(base, 0),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

/// `a` (input), `s = add(a, a)`, `n = norm(s)`, `r = relu(s)`: two nodes read `s`.
fn graph() -> GraphData {
    GraphData {
        nodes: vec![
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 1,
                inputs: vec![cur(0), cur(0)],
            },
            NodeData {
                op: 2,
                inputs: vec![cur(1)],
            },
            NodeData {
                op: 3,
                inputs: vec![cur(1)],
            },
        ],
        kinds: vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Continuous,
            OpKindData::Continuous,
        ],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![4, 4, 4, 4],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

fn replicate(copies: u64) -> Vec<RewriteData> {
    let uses = vec![
        UseData {
            consumer: nid(2, 0),
            input: 0,
            copy: 0,
        },
        UseData {
            consumer: nid(3, 0),
            input: 0,
            copy: 1,
        },
    ];
    vec![
        RewriteData::Identity,
        RewriteData::Replicate { copies, uses },
        RewriteData::Identity,
        RewriteData::Identity,
    ]
}

#[test]
fn replicated_add_gives_copies_and_rewired_readers() {
    let (ns, t) = derive_expansions(&graph(), &replicate(2), &mut 0).expect("accepted");
    assert_eq!(ns.expansions[1].subs.len(), 3);
    assert!(whole(&ns.expansions[1].subs).iter().all(|x| x.is_some()));
    // The norm reads copy 1 (sub 1), relu copy 2 (sub 2).
    assert_eq!(
        whole(&ns.expansions[2].subs)[0].as_ref().unwrap().inputs[0]
            .source
            .sub,
        1
    );
    assert_eq!(
        whole(&ns.expansions[3].subs)[0].as_ref().unwrap().inputs[0]
            .source
            .sub,
        2
    );
    assert!(t
        .expansion_lens
        .iter()
        .all(|r| whole(&r.subs).iter().all(|&l| l == 4)));
}

/// The refusal of a derived graph past `G2_NODE_CAP` at node `node`, reaching `size` nodes.
fn too_many(node: u64, size: u64) -> GraphRefusal {
    GraphRefusal::Failed {
        rule: GraphRule::InputBounds,
        cause: CAUSE_TOO_MANY_NODES,
        node: Some(NodeIx(node)),
        values: vec![size as i64],
    }
}

/// Control: one expansion past `G2_NODE_CAP` is refused before it is built, with the size it would
/// reach.
#[test]
fn one_expansion_past_the_cap_is_refused() {
    // Node 0 is one node; node 1's expansion would be the base and `G2_NODE_CAP` copies.
    assert_eq!(
        derive_expansions(&graph(), &replicate(G2_NODE_CAP), &mut 0).map(|_| ()),
        Err(too_many(1, G2_NODE_CAP + 2))
    );
}

/// Control: expansions that fit one by one but pass `G2_NODE_CAP` together are refused at the
/// expansion that passes it.
#[test]
fn expansions_past_the_cap_together_are_refused() {
    // Node 1's expansion is 3 nodes and fits; node 2's would be `G2_NODE_CAP - 2`, which alone fits
    // too, but not after nodes 0 and 1 (4 nodes).
    let mut cert = replicate(2);
    cert[2] = RewriteData::Replicate {
        copies: G2_NODE_CAP - 3,
        uses: vec![],
    };
    assert_eq!(
        derive_expansions(&graph(), &cert, &mut 0).map(|_| ()),
        Err(too_many(2, G2_NODE_CAP + 2))
    );
}

/// Control: `replicate_expansion` alone refuses an expansion past the cap (it assumes nothing about
/// its caller).
#[test]
fn replicated_expansion_past_the_cap_is_refused() {
    match replicate_expansion(&graph(), &replicate(G2_NODE_CAP), 1) {
        Err(GraphRefusal::Failed {
            rule: GraphRule::InputBounds,
            cause,
            node,
            values,
        }) => {
            assert_eq!(cause, CAUSE_TOO_MANY_NODES);
            assert_eq!(node, Some(NodeIx(1)));
            assert_eq!(values, vec![G2_NODE_CAP as i64]);
        }
        Err(other) => panic!("expected InputBounds, got {other:?}"),
        Ok(_) => panic!("expected InputBounds, got an expansion"),
    }
}

/// Accepted: the tiny model's last layer. The fused add+norm keeps two copies of the sum; the final
/// norm reads the unstored one, nothing reads the stored one.
#[test]
fn an_unread_stored_copy_passes() {
    let mut g = graph();
    g.nodes.truncate(3);
    g.lens.truncate(3);
    let uses = vec![UseData {
        consumer: nid(2, 0),
        input: 0,
        copy: 0,
    }];
    let cert = vec![
        RewriteData::Identity,
        RewriteData::Replicate { copies: 2, uses },
        RewriteData::Identity,
    ];
    match derive_expansions(&g, &cert, &mut 0) {
        Ok((ns, _)) => {
            assert_eq!(ns.expansions[1].subs.len(), 3);
            assert_eq!(
                whole(&ns.expansions[2].subs)[0]
                    .as_ref()
                    .map(|x| x.inputs[0].source.sub),
                Some(1)
            );
        }
        Err(e) => panic!("an unread stored copy must pass, got {e:?}"),
    }
}

/// Accepted: the two-GPU shared sum: four copies in one base, two a rank; one copy a rank
/// is read, the other stored and unread.
#[test]
fn a_two_rank_shared_sum_passes() {
    let uses = vec![
        UseData {
            consumer: nid(2, 0),
            input: 0,
            copy: 0,
        },
        UseData {
            consumer: nid(3, 0),
            input: 0,
            copy: 2,
        },
    ];
    let mut cert = replicate(2);
    cert[1] = RewriteData::Replicate { copies: 4, uses };
    match derive_expansions(&graph(), &cert, &mut 0) {
        Ok((ns, _)) => {
            assert_eq!(ns.expansions[1].subs.len(), 5);
            assert_eq!(
                whole(&ns.expansions[3].subs)[0]
                    .as_ref()
                    .map(|x| x.inputs[0].source.sub),
                Some(3)
            );
        }
        Err(e) => panic!("the two-rank shared sum must pass, got {e:?}"),
    }
}

/// Control: the replicated expansion of a node that is not replicated is refused.
#[test]
fn replicated_expansion_of_kept_node_is_refused() {
    match replicate_expansion(&graph(), &replicate(2), 2) {
        Err(GraphRefusal::Failed {
            rule: GraphRule::InputBounds,
            cause,
            node,
            values: _,
        }) => {
            assert_eq!(cause, CAUSE_NOT_REPLICATE);
            assert_eq!(node, Some(NodeIx(2)));
        }
        Err(other) => panic!("expected InputBounds, got {other:?}"),
        Ok(_) => panic!("expected InputBounds, got an expansion"),
    }
}

/// `layers` copies of the replicated block (`s = add(x, x)`, read by a norm on copy 1 and by the
/// next block on copy 2).
fn chain(layers: u64) -> (GraphData, Vec<RewriteData>) {
    let mut nodes = vec![NodeData {
        op: 0,
        inputs: vec![],
    }];
    let mut cert = vec![RewriteData::Identity];
    let mut x = 0u64;
    for _ in 0..layers {
        let s = nodes.len() as u64;
        nodes.push(NodeData {
            op: 1,
            inputs: vec![cur(x), cur(x)],
        });
        nodes.push(NodeData {
            op: 2,
            inputs: vec![cur(s)],
        });
        let uses = vec![
            UseData {
                consumer: nid(s + 1, 0),
                input: 0,
                copy: 0,
            },
            UseData {
                consumer: nid(s + 2, 0),
                input: 0,
                copy: 1,
            },
        ];
        cert.push(RewriteData::Replicate { copies: 2, uses });
        cert.push(RewriteData::Identity);
        x = s;
    }
    nodes.push(NodeData {
        op: 3,
        inputs: vec![cur(x)],
    });
    cert.push(RewriteData::Identity);
    let n = nodes.len();
    let g = GraphData {
        nodes,
        kinds: vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Continuous,
            OpKindData::Continuous,
        ],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![4; n],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    (g, cert)
}

/// Linear cost: the step count per layer stays the same from 10 to 10,000 layers.
#[test]
fn cost_is_linear_in_layers() {
    let mut per_layer = vec![];
    for layers in [10u64, 100, 1_000, 10_000] {
        let (g, cert) = chain(layers);
        let mut steps = 0u64;
        assert!(derive_expansions(&g, &cert, &mut steps).is_ok());
        println!(
            "{layers} layers: {steps} steps ({} a layer)",
            steps / layers
        );
        per_layer.push(steps / layers);
    }
    assert!(per_layer.iter().all(|&p| p <= per_layer[0] + 1));
}

/// Control: a replicated node whose uses are not in (consumer base, consumer sub, input) order is
/// refused, with the index.
#[test]
fn unsorted_uses_are_refused() {
    let mut cert = replicate(2);
    cert[1] = RewriteData::Replicate {
        copies: 2,
        uses: vec![
            UseData {
                consumer: nid(3, 0),
                input: 0,
                copy: 1,
            },
            UseData {
                consumer: nid(2, 0),
                input: 0,
                copy: 0,
            },
        ],
    };
    match derive_expansions(&graph(), &cert, &mut 0) {
        Err(GraphRefusal::Failed {
            rule: GraphRule::InputBounds,
            cause,
            node,
            values,
        }) => {
            assert_eq!(cause, CAUSE_USES_ORDER);
            assert_eq!(node, Some(NodeIx(1)));
            assert_eq!(values, vec![1]);
        }
        Err(other) => panic!("expected InputBounds, got {other:?}"),
        Ok(_) => panic!("expected InputBounds, got an accepted plan"),
    }
}

/// One replicated node read by `readers` nodes, each on its own copy.
fn fan_out(readers: u64) -> (GraphData, Vec<RewriteData>) {
    let mut nodes = vec![
        NodeData {
            op: 0,
            inputs: vec![],
        },
        NodeData {
            op: 1,
            inputs: vec![cur(0), cur(0)],
        },
    ];
    let mut cert = vec![RewriteData::Identity];
    let mut uses = vec![];
    for r in 0..readers {
        uses.push(UseData {
            consumer: nid(2 + r, 0),
            input: 0,
            copy: r,
        });
        nodes.push(NodeData {
            op: 2,
            inputs: vec![cur(1)],
        });
    }
    cert.push(RewriteData::Replicate {
        copies: readers,
        uses,
    });
    for _ in 0..readers {
        cert.push(RewriteData::Identity);
    }
    let n = nodes.len();
    let g = GraphData {
        nodes,
        kinds: vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Continuous,
        ],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![4; n],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    (g, cert)
}

/// A read of a replicated node does not scan its readers: the steps per reader grow by at most the
/// binary search's depth (log2 of the reader count) from 10 to 10,000 readers.
#[test]
fn cost_per_reader_does_not_follow_fan_out() {
    let mut per_reader = vec![];
    for readers in [10u64, 100, 1_000, 10_000] {
        let (g, cert) = fan_out(readers);
        let mut steps = 0u64;
        assert!(derive_expansions(&g, &cert, &mut steps).is_ok());
        println!(
            "{readers} readers: {steps} steps ({} a reader)",
            steps / readers
        );
        per_reader.push(steps / readers);
    }
    // The copies' own expansions grow with the reader count (one copy per reader); per reader that
    // is constant.
    assert!(per_reader.iter().all(|&p| p <= per_reader[0] + 2 * 14));
}

/// A Llama-shaped decoder (the 32-layer, 8B layout): per layer an RMS norm, q/k/v projections, RoPE
/// on q and k, attention, the output projection, the residual add `h`, a second norm, gate and up
/// projections, SiLU-times-up, the down projection and the residual add `y`. Each residual add is
/// fused with the next norm, so it is replicated: copy 1 (unstored) feeds the norm, copy 2 (stored)
/// the next residual add. Ops: 0 token, 1 weight, 2 embed, 3 norm, 4 matmul, 5 rope, 6 attention, 7
/// add, 8 silu-mul.
fn llama(layers: u64) -> (GraphData, Vec<RewriteData>) {
    let mut nodes: Vec<NodeData> = vec![];
    let mut cert: Vec<RewriteData> = vec![];
    let mut add = |op: u64, ins: &[u64], rw: RewriteData| {
        nodes.push(NodeData {
            op,
            inputs: ins.iter().map(|&s| cur(s)).collect(),
        });
        cert.push(rw);
        nodes.len() as u64 - 1
    };
    let id = || RewriteData::Identity;
    let tok = add(0, &[], id());
    let emb_w = add(1, &[], id());
    // The residual stream entering each layer, and whether it is a replicated add (its uses are
    // filled in later).
    let mut x = add(2, &[tok, emb_w], id());
    let mut x_rep = false;
    let mut reps: Vec<(u64, u64, u64)> = vec![]; // (add, norm reading it, add reading it)
    for _ in 0..layers {
        let w: Vec<u64> = (0..9).map(|_| add(1, &[], id())).collect();
        let n1 = add(3, &[x, w[0]], id());
        let q = add(4, &[n1, w[1]], id());
        let k = add(4, &[n1, w[2]], id());
        let v = add(4, &[n1, w[3]], id());
        let qr = add(5, &[q], id());
        let kr = add(5, &[k], id());
        let a = add(6, &[qr, kr, v], id());
        let o = add(4, &[a, w[4]], id());
        let h = add(7, &[x, o], id());
        if x_rep {
            reps.push((x, n1, h));
        }
        let n2 = add(3, &[h, w[5]], id());
        let g = add(4, &[n2, w[6]], id());
        let u = add(4, &[n2, w[7]], id());
        let s = add(8, &[g, u], id());
        let d = add(4, &[s, w[8]], id());
        let y = add(7, &[h, d], id());
        reps.push((h, n2, y));
        x = y;
        x_rep = true;
    }
    let fw = add(1, &[], id());
    let fnorm = add(3, &[x, fw], id());
    let head_w = add(1, &[], id());
    add(4, &[fnorm, head_w], id());
    for (r, norm, next) in reps {
        let uses = vec![
            UseData {
                consumer: nid(norm, 0),
                input: 0,
                copy: 0,
            },
            UseData {
                consumer: nid(next, 0),
                input: 0,
                copy: 1,
            },
        ];
        cert[r as usize] = RewriteData::Replicate { copies: 2, uses };
    }
    let n = nodes.len();
    let mut kinds = vec![OpKindData::ClientInput, OpKindData::Weight];
    kinds.extend((2..9).map(|_| OpKindData::Continuous));
    let g = GraphData {
        nodes,
        kinds,
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![4; n],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    (g, cert)
}

/// The step count of `derive_expansions` on the full 32-layer Llama graph (and its per-layer rate
/// at 1 and 32 layers).
#[test]
fn llama_32_layers_step_count() {
    for layers in [1u64, 32] {
        let (g, cert) = llama(layers);
        let mut steps = 0u64;
        let (ns, _) = derive_expansions(&g, &cert, &mut steps).expect("accepted");
        assert_eq!(ns.expansions.len(), g.nodes.len());
        println!(
            "llama {layers} layers: {} G1 nodes, {steps} steps ({} a layer)",
            g.nodes.len(),
            steps / layers
        );
    }
}

/// Every place of a table's row, those where nothing is kept too.
fn whole<T: Clone>(row: &Places<T>) -> Vec<T> {
    (0..row.len()).filter_map(|i| row.get(i).cloned()).collect()
}
