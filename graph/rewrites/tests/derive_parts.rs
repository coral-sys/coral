//! `derive_expansions` on partitioned, sliced and law-rewritten bases (`derive_parts`): an accepted
//! partition with its slices, an accepted law, and one negative control per refusal, each asserting
//! its cause or feature. (These run the exec code only, so a control may break `admissible_data`,
//! which the verified caller checks first.)
use coral_graph_ir::data::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derive_parts::*;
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

/// `a` (input), `s = add(a, a)`, `n = norm(s)`, `r = relu(s)`.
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

fn halves() -> Vec<IntervalsData> {
    vec![
        IntervalsData {
            ranges: vec![(0, 2)],
        },
        IntervalsData {
            ranges: vec![(2, 4)],
        },
    ]
}

/// The relu (op 3) split along its output into halves of 0..4: part ops 4 and 5, combine 6, reading
/// `s` through slice ops 7 and 8.
fn relu_split() -> PartUseData {
    PartUseData {
        op: 3,
        axis: AxisData::Output,
        extent: 4,
        parts: halves(),
        ops: vec![4, 5],
        combine: 6,
        in_axes: vec![Some(AxisData::Output)],
        in_slices: vec![Some(OpListData { ops: vec![7, 8] })],
        out_slices: Some(OpListData { ops: vec![9, 10] }),
    }
}

/// `graph()` with the relu partitioned (`relu_split` in the table) and every other node kept.
fn partitioned() -> (GraphData, Vec<RewriteData>) {
    let mut g = graph();
    g.parts = vec![relu_split()];
    let cert = vec![
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Partition {
            axis: AxisData::Output,
            extent: 4,
            parts: halves(),
        },
    ];
    (g, cert)
}

/// `graph()` with the relu (base 3) rewritten by law 0: sub 0 (op 11) reads sub 1 (op 12, reading
/// `s`), whose length is `2 * len(s) + 1`.
fn law_graph() -> (GraphData, Vec<RewriteData>) {
    let mut g = graph();
    g.laws = vec![LawUseData {
        law: 0,
        node: 3,
        nodes: vec![
            (
                nid(3, 0),
                NodeData {
                    op: 11,
                    inputs: vec![InputData {
                        source: nid(3, 1),
                        edge: 0,
                        lo: 0,
                        hi: Some(1),
                        pick: PickData::Each,
                    }],
                },
            ),
            (
                nid(3, 1),
                NodeData {
                    op: 12,
                    inputs: vec![cur(1)],
                },
            ),
        ],
        lens: vec![(
            nid(3, 1),
            LenRuleData {
                konst: 1,
                coeff: 2,
                of: nid(1, 0),
            },
        )],
    }];
    let cert = vec![
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::Identity,
        RewriteData::ProvedLaw { law: 0, added: 1 },
    ];
    (g, cert)
}

/// The rule, cause and node of a `Failed` refusal (`None` for any other result).
fn failed<T>(r: Result<T, GraphRefusal>) -> Option<(GraphRule, &'static str, Option<NodeIx>)> {
    match r {
        Err(GraphRefusal::Failed {
            rule,
            cause,
            node,
            values: _,
        }) => Some((rule, cause, node)),
        _ => None,
    }
}

/// The refusal of a result (`None` when accepted).
fn refusal<T>(r: Result<T, GraphRefusal>) -> Option<GraphRefusal> {
    r.err()
}

#[test]
fn partitioned_relu_gives_combine_parts_and_slices() {
    let (g, cert) = partitioned();
    let (ns, t) = derive_expansions(&g, &cert, &mut 0).expect("accepted");
    // The relu's expansion: the combine (op 6) at sub 0 reading subs 1 and 2, then the parts (ops
    // 4, 5).
    let r = &whole(&ns.expansions[3].subs);
    assert_eq!(r.len(), 3);
    let comb = r[0].as_ref().unwrap();
    assert_eq!(comb.op, 6);
    assert_eq!(
        comb.inputs
            .iter()
            .map(|i| (i.source.base.0, i.source.sub))
            .collect::<Vec<_>>(),
        vec![(3, 1), (3, 2)]
    );
    assert_eq!(
        (r[1].as_ref().unwrap().op, r[2].as_ref().unwrap().op),
        (4, 5)
    );
    assert_eq!(whole(&t.expansion_lens[3].subs), vec![4, 2, 2]);
    // Each part reads its slice of `s` (slice ops 7 and 8 at subs 8 and 9 of `s`'s base), half of
    // `s`'s length.
    for (k, part) in r.iter().enumerate().skip(1) {
        let src = &part.as_ref().unwrap().inputs[0].source;
        assert_eq!((src.base, src.sub), (NodeIx(1), 7 + k as u64));
        let row = whole(&ns.expansions[1].subs);
        let sl = row[src.sub as usize].as_ref().expect("slice node listed");
        assert_eq!(sl.op, 6 + k as u64);
        assert_eq!(whole(&t.expansion_lens[1].subs)[src.sub as usize], 2);
    }
    // No consumer reads slice ops 0..7 of `s`: those subs are empty, at `s`'s length.
    assert!(whole(&ns.expansions[1].subs)[1..8]
        .iter()
        .all(|x| x.is_none()));
    assert_eq!(ns.expansions[1].subs.len(), 10);
    // Of these ten places three have a node, and no more are kept.
    assert_eq!(ns.expansions[1].subs.kept_len(), 3);
}

#[test]
fn law_rewritten_relu_gives_the_law_nodes() {
    let (g, cert) = law_graph();
    let (ns, t) = derive_expansions(&g, &cert, &mut 0).expect("accepted");
    let r = &whole(&ns.expansions[3].subs);
    assert_eq!(r.len(), 2);
    assert_eq!(
        (r[0].as_ref().unwrap().op, r[1].as_ref().unwrap().op),
        (11, 12)
    );
    assert_eq!(whole(&t.expansion_lens[3].subs), vec![4, 9]);
}

/// The split relu reads `s` in slices, and a law that adds 100 nodes replaces `s`: the slices come
/// after the law's nodes.
#[test]
fn slices_of_a_law_s_result_follow_its_nodes() {
    let (mut g, mut cert) = partitioned();
    let read = |sub| InputData {
        source: nid(1, sub),
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let mut nodes = vec![(
        nid(1, 0),
        NodeData {
            op: 11,
            inputs: vec![read(100)],
        },
    )];
    nodes.extend((1..=100).map(|s| {
        (
            nid(1, s),
            NodeData {
                op: 12,
                inputs: if s == 1 {
                    vec![cur(0), cur(0)]
                } else {
                    vec![read(s - 1)]
                },
            },
        )
    }));
    let lens = (1..=100)
        .map(|s| {
            (
                nid(1, s),
                LenRuleData {
                    konst: 3,
                    coeff: 1,
                    of: nid(1, 0),
                },
            )
        })
        .collect();
    g.laws = vec![LawUseData {
        law: 0,
        node: 1,
        nodes,
        lens,
    }];
    cert[1] = RewriteData::ProvedLaw { law: 0, added: 100 };
    let (ns, t) = derive_expansions(&g, &cert, &mut 0).expect("accepted");
    // Subs 0 to 100 are the law's; slice ops 7 and 8 are subs 101 + 7 and 101 + 8, half of `s`'s
    // length each.
    let (s, l) = (
        &whole(&ns.expansions[1].subs),
        &whole(&t.expansion_lens[1].subs),
    );
    assert_eq!((s.len(), l.len()), (110, 110));
    assert!(
        s[1..=100].iter().all(|x| x.as_ref().unwrap().op == 12)
            && l[1..=100].iter().all(|x| *x == 7)
    );
    assert!(s[101..108].iter().all(|x| x.is_none()));
    for k in 0..2 {
        let sl = s[108 + k].as_ref().unwrap();
        assert_eq!(
            (
                sl.op,
                sl.inputs[0].source.base,
                sl.inputs[0].source.sub,
                l[108 + k]
            ),
            (7 + k as u64, NodeIx(1), 0, 2)
        );
        assert_eq!(
            whole(&ns.expansions[3].subs)[1 + k]
                .as_ref()
                .unwrap()
                .inputs[0]
                .source
                .sub,
            108 + k as u64
        );
    }
}

/// Control: a certificate longer than the reference graph is refused.
#[test]
fn longer_certificate_is_refused() {
    let (g, mut cert) = partitioned();
    cert.push(RewriteData::Identity);
    let e = refusal(derive_expansions(&g, &cert, &mut 0));
    assert_eq!(
        e,
        Some(GraphRefusal::Failed {
            rule: GraphRule::InputBounds,
            cause: CAUSE_CERT_LONGER,
            node: None,
            values: vec![5]
        })
    );
}

/// Control: a partition table entry whose parts overlap is unsupported.
#[test]
fn overlapping_table_parts_are_unsupported() {
    let (mut g, cert) = partitioned();
    g.parts[0].parts = vec![
        IntervalsData {
            ranges: vec![(0, 3)],
        },
        IntervalsData {
            ranges: vec![(2, 4)],
        },
    ];
    assert_eq!(
        refusal(derive_expansions(&g, &cert, &mut 0)),
        Some(GraphRefusal::Unsupported(FEATURE_NON_CANONICAL_PARTS))
    );
}

/// Control: a partition whose own parts overlap is unsupported.
#[test]
fn overlapping_partition_is_unsupported() {
    let (g, mut cert) = partitioned();
    cert[3] = RewriteData::Partition {
        axis: AxisData::Output,
        extent: 4,
        parts: vec![
            IntervalsData {
                ranges: vec![(0, 3)],
            },
            IntervalsData {
                ranges: vec![(2, 4)],
            },
        ],
    };
    assert_eq!(
        refusal(derive_expansions(&g, &cert, &mut 0)),
        Some(GraphRefusal::Unsupported(FEATURE_NON_CANONICAL_PARTS))
    );
}

/// Control: a partition that the partition table does not list.
#[test]
fn unpriced_partition_is_refused() {
    let (mut g, cert) = partitioned();
    g.parts.clear();
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((GraphRule::Admissible, CAUSE_NO_PARTITION, Some(NodeIx(3))))
    );
}

/// Control: fewer part operators than parts.
#[test]
fn too_few_part_ops_are_refused() {
    let (mut g, cert) = partitioned();
    g.parts[0].ops = vec![4];
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((GraphRule::Admissible, CAUSE_PART_OPS_COUNT, Some(NodeIx(3))))
    );
}

/// Control: more slice operators than parts at a sliced input.
#[test]
fn too_many_slice_ops_are_refused() {
    let (mut g, cert) = partitioned();
    g.parts[0].in_slices = vec![Some(OpListData { ops: vec![7, 8, 9] })];
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((
            GraphRule::Admissible,
            CAUSE_SLICE_OPS_COUNT,
            Some(NodeIx(3))
        ))
    );
}

/// Control: fewer slice operators than parts at a sliced input (the second part has none to read).
#[test]
fn too_few_slice_ops_are_refused() {
    let (mut g, cert) = partitioned();
    g.parts[0].in_slices = vec![Some(OpListData { ops: vec![7] })];
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((
            GraphRule::Admissible,
            CAUSE_SLICE_OPS_COUNT,
            Some(NodeIx(3))
        ))
    );
}

/// Control: a partitioned consumer whose sliced input names a node past the reference graph.
#[test]
fn source_past_reference_graph_is_refused() {
    let (mut g, cert) = partitioned();
    g.nodes[3].inputs = vec![cur(9)];
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((
            GraphRule::InputBounds,
            CAUSE_SOURCE_PAST_REFERENCE_GRAPH,
            Some(NodeIx(3))
        ))
    );
}

/// Control: a law the table does not list at the node.
#[test]
fn unknown_law_is_refused() {
    let (g, mut cert) = law_graph();
    cert[3] = RewriteData::ProvedLaw { law: 99, added: 1 };
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((GraphRule::Admissible, CAUSE_NO_LAW, Some(NodeIx(3))))
    );
}

/// Control: a law node at a sub past the number that the rewrite says.
#[test]
fn law_node_past_its_number_is_refused() {
    let (mut g, cert) = law_graph();
    g.laws[0].nodes.push((
        nid(3, 2),
        NodeData {
            op: 13,
            inputs: vec![],
        },
    ));
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((GraphRule::Admissible, CAUSE_LAW_NODE_SUB, Some(NodeIx(3))))
    );
}

/// Control: a rewrite that says it adds the most nodes that a plan can name is refused before an
/// expansion is made for them.
#[test]
fn the_largest_number_of_added_nodes_is_refused() {
    let (g, mut cert) = law_graph();
    for added in [G2_NODE_CAP, u64::MAX - 1, u64::MAX] {
        cert[3] = RewriteData::ProvedLaw { law: 0, added };
        let e = failed(derive_expansions(&g, &cert, &mut 0));
        assert_eq!(
            e,
            Some((
                GraphRule::InputBounds,
                CAUSE_TOO_MANY_NODES,
                Some(NodeIx(3))
            ))
        );
    }
}

/// Control: a length rule at the law's own node (sub 0).
#[test]
fn law_rule_at_sub_0_is_refused() {
    let (mut g, cert) = law_graph();
    g.laws[0].lens.push((
        nid(3, 0),
        LenRuleData {
            konst: 0,
            coeff: 1,
            of: nid(1, 0),
        },
    ));
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((GraphRule::Admissible, CAUSE_LAW_RULE_SUB0, Some(NodeIx(3))))
    );
}

/// Control: a law length that does not fit 64 bits.
#[test]
fn overflowing_law_length_is_refused() {
    let (mut g, cert) = law_graph();
    g.laws[0].lens[0].1.konst = u64::MAX;
    assert_eq!(
        failed(derive_expansions(&g, &cert, &mut 0)),
        Some((GraphRule::InputBounds, CAUSE_LEN_FITS, Some(NodeIx(3))))
    );
}

/// A chain of `n` law-rewritten nodes, each reading the one before: base 0 is the input, base
/// `b >= 1` is rewritten by law 0 into one node (op 11) reading `(b - 1, 0)`.
fn law_chain(n: u64) -> (GraphData, Vec<RewriteData>) {
    let mut nodes = vec![NodeData {
        op: 0,
        inputs: vec![],
    }];
    let mut laws = vec![];
    let mut cert = vec![RewriteData::Identity];
    for b in 1..=n {
        nodes.push(NodeData {
            op: 3,
            inputs: vec![cur(b - 1)],
        });
        laws.push(LawUseData {
            law: 0,
            node: b,
            nodes: vec![(
                nid(b, 0),
                NodeData {
                    op: 11,
                    inputs: vec![cur(b - 1)],
                },
            )],
            lens: vec![],
        });
        cert.push(RewriteData::ProvedLaw { law: 0, added: 0 });
    }
    let g = GraphData {
        lens: vec![4; nodes.len()],
        nodes,
        kinds: vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Continuous,
            OpKindData::Continuous,
        ],
        laws,
        parts: vec![],
        stages: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    (g, cert)
}

/// Linear cost: the steps per law-rewritten node stay the same from 10 to 10,000 law nodes (one
/// pass over the law table finds every node's expansion).
#[test]
fn law_cost_per_node_does_not_follow_the_table() {
    let mut per_node = vec![];
    for n in [10u64, 100, 1_000, 10_000] {
        let (g, cert) = law_chain(n);
        let mut steps = 0u64;
        assert!(derive_expansions(&g, &cert, &mut steps).is_ok());
        println!("{n} law nodes: {steps} steps ({} a node)", steps / n);
        per_node.push(steps / n);
    }
    assert!(per_node.iter().all(|&p| p <= per_node[0] + 1));
}

/// Every place of a table's row, those where nothing is kept too.
fn whole<T: Clone>(row: &Places<T>) -> Vec<T> {
    (0..row.len()).filter_map(|i| row.get(i).cloned()).collect()
}
