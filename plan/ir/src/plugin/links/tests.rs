//! Which links fit a graph, and which are refused, each by its cause.
mod picks;

use super::*;
use coral_spec::serving::links::LeafDependence;
use coral_spec::model::value::WordKindData;

fn input(base: u64, edge: u64, lo: u64) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        edge,
        lo,
        hi: Some(lo + 1),
        pick: PickData::Each,
    }
}

const EMIT: u64 = 0;
const FILL: u64 = 1;
const LOAD: u64 = 2;
const LOAD_EDGE: u64 = 9;
/// What `check_input_token_look_back` refuses with.
const OTHER_EDGE: &str =
    "a step that takes in a row looks back over an edge other than the rule's input edge, its load edge, its feed edge and those of its kinds of value";

/// Node 0 takes in a word, 1 the position, 2 a setting. Node 3 is a state over the word, the
/// position and the state of the step before; node 4 is the output, from the state and the setting.
/// The emitting stage has every node; the filling one leaves out the setting and the output. Node 5
/// is a weight of the load stage, which the output reads.
fn graph() -> GraphData {
    let node = |op, inputs| NodeData { op, inputs };
    let state = vec![input(0, 0, 0), input(1, 0, 0), input(3, 0, 1)];
    GraphData {
        nodes: vec![
            node(0, vec![]),
            node(0, vec![]),
            node(0, vec![]),
            node(1, state),
            node(
                2,
                vec![input(3, 0, 0), input(2, 0, 0), input(5, LOAD_EDGE, 1)],
            ),
            node(3, vec![]),
        ],
        kinds: vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Discrete,
            OpKindData::Weight,
        ],
        laws: vec![],
        parts: vec![],
        stages: vec![
            StageData {
                nodes: vec![0, 1, 2, 3, 4],
                outputs: vec![4],
            },
            StageData {
                nodes: vec![0, 1, 3],
                outputs: vec![],
            },
            StageData {
                nodes: vec![5],
                outputs: vec![],
            },
        ],
        lens: vec![1; 6],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

/// The graph of [`graph`] whose emitting stage takes the word before through a window on the
/// output, not at the leaf.
fn chained() -> GraphData {
    let mut g = graph();
    g.nodes[3].inputs.push(input(4, 0, 1));
    g.stages.push(StageData {
        nodes: vec![1, 2, 3, 4],
        outputs: vec![4],
    });
    g
}

fn leaf(node: u64, mark: LeafDependence) -> LinkedLeaf {
    LinkedLeaf {
        node: NodeIx(node),
        mark,
    }
}

fn links() -> Links {
    Links {
        across: 0,
        within: 0,
        kept: vec![],
        input_edge: 0,
        input_node: NodeIx(0),
        input_first: true,
        input_stage: FILL,
        first_stage: EMIT,
        stage: EMIT,
        fed: true,
        feed: None,
        output: NodeIx(4),
        leaves: vec![
            leaf(1, LeafDependence::ByPlace),
            leaf(2, LeafDependence::ByRequestLocal),
        ],
        load_edge: LOAD_EDGE,
        load_stage: LOAD,
        aux_input_kinds: vec![],
    }
}

fn refused(g: &GraphData, l: &Links, cause: &'static str) {
    assert_eq!(check_links(g, l), Err(cause));
}

#[test]
fn two_stages_and_one_stage_are_accepted() {
    assert_eq!(check_links(&graph(), &links()), Ok(()));
    assert_eq!(
        check_links(
            &graph(),
            &Links {
                input_stage: EMIT,
                ..links()
            }
        ),
        Ok(())
    );
}

/// A step that takes in a row looks back over the input edge, and not over another edge of the
/// rule, where its parent may hang on how the prompt was cut into records. An edge that the graph
/// pads is let through.
#[test]
fn a_step_that_takes_in_a_row_looks_back_over_the_input_edge() {
    const KEPT: u64 = 7;
    let (mut g, l) = reading(input(4, 0, 1));
    let l = Links {
        kept: vec![KEPT],
        ..l
    };
    assert_eq!(check_links(&g, &l), Ok(()));
    g.nodes[3].inputs[2].edge = KEPT;
    refused(&g, &l, OTHER_EDGE);
    g.padding.padded = vec![(KEPT, PadEdgeData { base: 0, steps: 1 })];
    assert_eq!(check_links(&g, &l), Ok(()));
}

#[test]
fn a_leaf_is_no_output() {
    let mut g = graph();
    g.stages[EMIT as usize].outputs = vec![1];
    let l = Links {
        output: NodeIx(1),
        ..links()
    };
    refused(
        &g,
        &l,
        "the rule's output is a leaf of the graph and no result of an operator",
    );
}

#[test]
fn a_step_that_goes_on_needs_exactly_one_source() {
    let mut none = graph();
    none.stages.push(StageData {
        nodes: vec![1, 2, 3, 4],
        outputs: vec![4],
    });
    let next = Links {
        stage: 3,
        ..links()
    };
    refused(
        &none,
        &next,
        "a step that goes on has no source for the output before it",
    );
    let mut two = graph();
    two.stages.push(StageData {
        nodes: vec![0, 1, 2, 3, 4, 6],
        outputs: vec![4],
    });
    two.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(4, 0, 1)],
    });
    two.lens.push(1);
    refused(
        &two,
        &next,
        "a step that goes on has two sources for the output before it",
    );
    // The same on the edge inside a record.
    two.nodes[6].inputs[0].edge = 7;
    refused(
        &two,
        &Links { within: 7, ..next },
        "a step that goes on has two sources for the output before it",
    );
}

/// A stage beside [`graph`]'s that reads the output before through node 6, whose one input is
/// `back`.
fn reading(back: InputData) -> (GraphData, Links) {
    let mut g = graph();
    g.stages.push(StageData {
        nodes: vec![1, 2, 3, 4, 6],
        outputs: vec![4],
    });
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![back],
    });
    g.lens.push(1);
    (
        g,
        Links {
            stage: 3,
            fed: false,
            ..links()
        },
    )
}

#[test]
fn an_output_is_read_from_the_step_before_alone() {
    let (g, l) = reading(input(4, 0, 1));
    assert_eq!(check_links(&g, &l), Ok(()));
    // Two steps back, the step itself as well, two steps, and every earlier step.
    let none = "a step that goes on has no source for the output before it";
    for (lo, hi) in [(2, Some(3)), (0, Some(2)), (1, Some(3)), (1, None)] {
        let (g, l) = reading(InputData {
            lo,
            hi,
            ..input(4, 0, 1)
        });
        refused(&g, &l, none);
    }
    // A wide window beside the right one, and a wide one in an input step, which reads no output.
    let wide = || InputData {
        hi: None,
        ..input(4, 0, 1)
    };
    let other = "a step reads an output that is not the one of the step before";
    let (mut g, l) = reading(input(4, 0, 1));
    g.nodes[6].inputs.push(wide());
    refused(&g, &l, other);
    let mut g = graph();
    g.nodes[3].inputs.push(wide());
    refused(&g, &links(), other);
    // On a kept edge the output would be another chain's.
    let (mut g, l) = reading(input(4, 0, 1));
    g.nodes[6].inputs.push(input(4, 5, 1));
    refused(&g, &Links { kept: vec![5], ..l }, other);
}

/// An input that reads one step reads it by `Each`: a pick among more steps, over the same range,
/// is refused where one step alone may be read.
#[test]
fn one_step_is_read_by_no_other_pick() {
    for pick in [PickData::Group, PickData::Ends(4), PickData::Ends(1)] {
        // The output of the step before, over the rule's edge and over the feed edge.
        let (g, l) = reading(InputData {
            pick,
            ..input(4, 0, 1)
        });
        refused(
            &g,
            &l,
            "a step that goes on has no source for the output before it",
        );
        let (mut g, l) = on_device();
        g.nodes[6].inputs[1].pick = pick;
        refused(
            &g,
            &l,
            "a step reads an output that is not the one of the step before",
        );
        // The word leaf of the step itself.
        let (mut g, l) = on_device();
        g.nodes[6].inputs[0].pick = pick;
        refused(&g, &l, "a node reads the input leaf and not the output over the feed edge, or the other way round");
        // The load step, and the load stage's own step.
        let mut g = graph();
        g.nodes[4].inputs[2].pick = pick;
        refused(
            &g,
            &links(),
            "a node reads the load step at another place than over the load edge",
        );
        let mut g = graph();
        g.nodes.push(NodeData {
            op: 1,
            inputs: vec![InputData {
                pick,
                ..input(5, 0, 0)
            }],
        });
        g.lens.push(1);
        g.stages[2].nodes.push(6);
        refused(
            &g,
            &links(),
            "a node reads the load step at another place than over the load edge",
        );
    }
}

/// A pick among more steps looks back, whatever its range: over an edge that the rule names, and in
/// a step that takes in a row over the input edge.
#[test]
fn a_pick_among_steps_looks_back() {
    const KEPT: u64 = 7;
    for pick in [PickData::Group, PickData::Ends(4)] {
        let now = |edge| InputData {
            pick,
            ..input(3, edge, 0)
        };
        let (mut on_chain, mut unnamed, mut kept) = (graph(), graph(), graph());
        on_chain.nodes[4].inputs.push(now(0));
        assert_eq!(check_links(&on_chain, &links()), Ok(()));
        unnamed.nodes[4].inputs.push(now(KEPT));
        refused(
            &unnamed,
            &links(),
            "a step reads an earlier one over an edge the rule does not name",
        );
        kept.nodes[4].inputs.push(now(KEPT));
        refused(
            &kept,
            &Links {
                kept: vec![KEPT],
                ..links()
            },
            OTHER_EDGE,
        );
        // What a setting reaches stays in its own step.
        let mut setting = graph();
        setting.nodes[4].inputs[1].pick = pick;
        refused(
            &setting,
            &links(),
            "a later step reads what a leaf by request reaches",
        );
    }
}

/// The edge over which a step may read the output before on the device.
const FEED: u64 = 8;
/// Node 6 of [`on_device`] joins the two words.
const BY: FeedLink = FeedLink {
    edge: FEED,
    join: NodeIx(6),
    from: NodeIx(4),
};

/// [`graph`] with node 6 between the word leaf and the state: it reads the leaf now and the output
/// over the feed edge.
fn on_device() -> (GraphData, Links) {
    let mut g = graph();
    g.nodes[3].inputs[0] = input(6, 0, 0);
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(0, 0, 0), input(4, FEED, 1)],
    });
    g.lens.push(1);
    g.stages[0].nodes.push(6);
    g.stages[1].nodes.push(6);
    (
        g,
        Links {
            feed: Some(BY),
            ..links()
        },
    )
}

#[test]
fn a_feed_edge_that_fits_the_graph_is_accepted() {
    let (g, l) = on_device();
    assert_eq!(check_links(&g, &l), Ok(()));
    // The same graph under a rule that names no feed edge.
    refused(
        &g,
        &links(),
        "a step reads an earlier one over an edge the rule does not name",
    );
    // The same rule over a graph that never reads the edge.
    let one =
        "a node reads the input leaf and not the output over the feed edge, or the other way round";
    refused(&graph(), &l, one);
}

#[test]
fn one_node_reads_the_leaf_and_the_feed_edge() {
    let one =
        "a node reads the input leaf and not the output over the feed edge, or the other way round";
    // The state reads the leaf as well, now or at the step before.
    for back in [0, 1] {
        let (mut g, l) = on_device();
        g.nodes[3].inputs.push(input(0, 0, back));
        refused(&g, &l, one);
    }
    // The state reads the output as well.
    let (mut g, l) = on_device();
    g.nodes[3].inputs.push(input(4, FEED, 1));
    refused(&g, &l, one);
    // Nothing takes a word in.
    let (mut g, l) = on_device();
    g.nodes[6].inputs.clear();
    refused(
        &g,
        &l,
        "the joining node does not read the leaf and then the output over the feed edge",
    );
    // The node that joins them is in no step that goes on.
    let (mut g, l) = on_device();
    g.stages.push(StageData {
        nodes: vec![0, 1, 2, 3, 4],
        outputs: vec![4],
    });
    refused(
        &g,
        &Links { stage: 3, ..l },
        "a step that goes on reads nothing over the feed edge",
    );
}

#[test]
fn the_rule_names_the_node_that_joins_the_words() {
    let one = "a node other than the joining one reads the output over the feed edge";
    // The links name another node, or one that is not in the graph.
    let (g, _) = on_device();
    for join in [3, 99] {
        refused(
            &g,
            &Links {
                feed: Some(FeedLink {
                    join: NodeIx(join),
                    ..BY
                }),
                ..links()
            },
            one,
        );
    }
    // A second node joins the words too.
    let (mut g, l) = on_device();
    g.nodes.push(g.nodes[6].clone());
    g.lens.push(1);
    g.stages[1].nodes.push(7);
    refused(&g, &l, one);
    // The two words in the other order, and a third input.
    let two = "the joining node does not read the leaf and then the output over the feed edge";
    let (mut g, l) = on_device();
    g.nodes[6].inputs.swap(0, 1);
    refused(&g, &l, two);
    let (mut g, l) = on_device();
    g.nodes[6].inputs.push(input(1, 0, 0));
    refused(&g, &l, two);
}

/// Nodes of no stage of the rule: the run as it is read once a word is known has no feed edge, and
/// the word in the leaf, for them too.
#[test]
fn no_node_of_another_stage_takes_words() {
    let one =
        "a node reads the input leaf and not the output over the feed edge, or the other way round";
    let other = "a node reads something other than the output over the feed edge";
    for (stray, why) in [
        (input(0, 0, 0), one),
        (input(4, FEED, 1), one),
        (input(3, FEED, 1), other),
    ] {
        let (mut g, l) = on_device();
        g.nodes.push(NodeData {
            op: 1,
            inputs: vec![stray],
        });
        g.lens.push(1);
        refused(&g, &l, why);
    }
}

#[test]
fn a_padded_feed_edge_is_refused() {
    let (mut g, l) = on_device();
    g.padding.padded = vec![(FEED + 1, PadEdgeData { base: 0, steps: 1 })];
    assert_eq!(check_links(&g, &l), Ok(()), "another edge may be padded");
    g.padding
        .padded
        .push((FEED, PadEdgeData { base: 0, steps: 1 }));
    refused(&g, &l, "the graph pads the feed edge");
}

#[test]
fn the_leaf_the_output_and_the_joining_node_are_three_nodes() {
    let (g, l) = on_device();
    let why = "the input leaf, the output and the joining node are not three nodes";
    for join in [BY.from, l.input_node] {
        let feed = Some(FeedLink { join, ..BY });
        refused(
            &g,
            &Links {
                feed,
                ..on_device().1
            },
            why,
        );
    }
}

#[test]
fn the_leaf_holds_what_the_edge_reads() {
    let (mut g, l) = on_device();
    g.lens[4] = 2;
    refused(
        &g,
        &l,
        "the input leaf and the output that the feed edge reads have two lengths",
    );
    let (mut g, l) = on_device();
    g.stages[1].outputs = vec![0];
    refused(
        &g,
        &l,
        "a stage emits the input leaf of a rule with a feed edge",
    );
}

#[test]
fn the_feed_edge_carries_the_output_of_the_step_before_alone() {
    let (mut g, l) = on_device();
    g.nodes[6].inputs[1].hi = None;
    refused(
        &g,
        &l,
        "a step reads an output that is not the one of the step before",
    );
    let (mut g, l) = on_device();
    g.nodes[3].inputs[2].edge = FEED;
    refused(
        &g,
        &l,
        "a step reads something other than the output over the feed edge",
    );
    // The links say that the edge reads another node than the rule's output.
    let (g, l) = on_device();
    let state = Links {
        feed: Some(FeedLink {
            from: NodeIx(3),
            ..BY
        }),
        ..l
    };
    refused(
        &g,
        &state,
        "a step reads an output that is not the one of the step before",
    );
    // A graph that reads that other node over the edge, so that every window is one the links name.
    let (mut g, _) = on_device();
    g.nodes[6].inputs[1] = input(3, FEED, 1);
    refused(
        &g,
        &state,
        "the feed edge reads another node than the rule's output",
    );
}

#[test]
fn a_rule_with_a_feed_edge_takes_words_at_the_leaf_and_keeps_the_edge_apart() {
    let apart = "the feed edge is one of the rule's other edges";
    let e = "a rule with a feed edge has a step that does not take its word in at the input leaf";
    let (g, _) = on_device();
    for l in [
        Links {
            across: FEED,
            ..links()
        },
        Links {
            within: FEED,
            ..links()
        },
        Links {
            input_edge: FEED,
            ..links()
        },
        Links {
            kept: vec![FEED],
            ..links()
        },
    ] {
        // An output over `across` or `within` is a window of the old kind, which a fed step may not
        // have.
        let l = Links {
            feed: Some(BY),
            ..l
        };
        let two = "an input step has two sources for its word";
        refused(
            &g,
            &l,
            if l.across == FEED || l.within == FEED {
                two
            } else {
                apart
            },
        );
    }
    let (g, l) = reading(input(4, 0, 1));
    refused(
        &g,
        &Links {
            feed: Some(BY),
            ..l
        },
        e,
    );
}

#[test]
fn an_earlier_step_is_read_over_a_named_edge() {
    let mut g = graph();
    g.nodes[3].inputs[2].edge = 5;
    let unnamed = "a step reads an earlier one over an edge the rule does not name";
    refused(&g, &links(), unnamed);
    // It takes in a row, so naming the edge is not enough: it has to be the input edge.
    refused(
        &g,
        &Links {
            kept: vec![6, 5],
            ..links()
        },
        OTHER_EDGE,
    );
    // Naming edge 5 as `within` or as the input edge passes every check but the last: a fed rule
    // follows one edge.
    let one = "a fed rule needs one edge between records, inside a record and along the input";
    refused(
        &g,
        &Links {
            within: 5,
            ..links()
        },
        one,
    );
    refused(
        &g,
        &Links {
            input_edge: 5,
            ..links()
        },
        one,
    );
    // A window on the step itself names an edge without using it, and another rule's stage may use
    // its own.
    let mut g = graph();
    g.nodes[3].inputs[0].edge = 5;
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(3, 7, 1)],
    });
    g.lens.push(1);
    g.stages.push(StageData {
        nodes: vec![3, 6],
        outputs: vec![],
    });
    assert_eq!(check_links(&g, &links()), Ok(()));
}

/// A first output step without a row: stage 3 reads the output before, and is every output step's.
#[test]
fn a_first_step_without_a_row_keeps_the_input_edge_apart() {
    let (mut g, _) = reading(input(4, 0, 1));
    let own = || Links {
        input_first: false,
        first_stage: 3,
        stage: 3,
        fed: false,
        ..links()
    };
    let e = "the first output step takes in no row, and the input edge is one on which outputs are read";
    let on_five = || Links {
        input_edge: 5,
        kept: vec![5],
        ..own()
    };
    refused(&g, &on_five(), OTHER_EDGE);
    refused(&g, &own(), e);
    refused(
        &g,
        &Links {
            input_edge: 5,
            within: 5,
            ..own()
        },
        e,
    );
    refused(
        &g,
        &Links {
            input_edge: 5,
            across: 5,
            within: 0,
            ..own()
        },
        e,
    );
    // The state follows the input edge.
    g.nodes[3].inputs[2].edge = 5;
    assert_eq!(check_links(&g, &on_five()), Ok(()));
}

/// A rule that is not fed needs one edge for its own steps too, and the input edge is that one or
/// one it keeps.
#[test]
fn an_unfed_rule_goes_on_over_edges_that_its_history_follows() {
    let mut g = graph();
    g.stages.push(StageData {
        nodes: vec![1, 2, 3, 4, 6],
        outputs: vec![4],
    });
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(4, 0, 1)],
    });
    g.lens.push(1);
    let unfed = || Links {
        stage: 3,
        fed: false,
        ..links()
    };
    assert_eq!(check_links(&g, &unfed()), Ok(()));
    refused(
        &g,
        &Links {
            input_edge: 5,
            kept: vec![6, 5],
            ..unfed()
        },
        OTHER_EDGE,
    );
    // The state follows the input edge, and a step that takes in no row may look back over the
    // other kept edge too.
    let mut own_edge = g.clone();
    own_edge.nodes[3].inputs[2].edge = 5;
    own_edge.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(3, 6, 1)],
    });
    own_edge.lens.push(1);
    own_edge.stages[3].nodes.push(7);
    assert_eq!(
        check_links(
            &own_edge,
            &Links {
                input_edge: 5,
                kept: vec![6, 5],
                ..unfed()
            }
        ),
        Ok(())
    );
    refused(
        &g,
        &Links {
            within: 5,
            ..unfed()
        },
        "a rule's edge between records (across) is not its edge inside a record (within)",
    );
    let e = "the rule's input edge is neither its edge between steps (across) nor one that it keeps (kept)";
    refused(
        &g,
        &Links {
            input_edge: 5,
            ..unfed()
        },
        e,
    );
    refused(
        &g,
        &Links {
            input_edge: 5,
            kept: vec![6],
            ..unfed()
        },
        e,
    );
}

#[test]
fn an_input_step_may_not_read_an_output() {
    refused(
        &chained(),
        &links(),
        "an input step has two sources for its word",
    );
}

#[test]
fn a_first_output_step_that_takes_a_row_may_not_read_an_output() {
    // Stage 3 has every node, and node 6 reads the output of the step before.
    let mut g = graph();
    g.stages.push(StageData {
        nodes: vec![0, 1, 2, 3, 4, 6],
        outputs: vec![4],
    });
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(4, 0, 1)],
    });
    g.lens.push(1);
    refused(
        &g,
        &Links {
            first_stage: 3,
            ..links()
        },
        "the first output step has two sources for its word",
    );
}

#[test]
fn the_rule_and_the_graph_must_agree_on_the_sources() {
    let mut g = graph();
    g.stages.push(StageData {
        nodes: vec![1, 2, 3, 4, 6],
        outputs: vec![4],
    });
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(4, 0, 1)],
    });
    g.lens.push(1);
    assert_eq!(
        check_links(
            &g,
            &Links {
                stage: 3,
                fed: false,
                ..links()
            }
        ),
        Ok(())
    );
    let where_ = "the rule and the graph differ on where a step takes the output before it";
    refused(
        &g,
        &Links {
            stage: 3,
            ..links()
        },
        where_,
    );
    let first = "the rule and the graph differ on whether the first output step takes in a row";
    refused(
        &g,
        &Links {
            input_first: false,
            ..links()
        },
        first,
    );
}

#[test]
fn a_stage_must_exist_take_rows_and_emit_the_output_alone() {
    refused(
        &graph(),
        &Links {
            stage: 9,
            ..links()
        },
        "a stage the rule names is not in the graph",
    );
    let mut g = graph();
    g.stages[1].nodes.remove(0);
    refused(&g, &links(), "an input step does not take its row in");
    let alone = "a step whose output is delivered does not emit the rule's output node alone";
    refused(
        &graph(),
        &Links {
            output: NodeIx(1),
            ..links()
        },
        alone,
    );
    refused(
        &graph(),
        &Links {
            first_stage: FILL,
            ..links()
        },
        alone,
    );
    let mut g = graph();
    g.stages[0].outputs.push(3);
    refused(&g, &links(), alone);
}

#[test]
fn every_input_leaf_has_one_giver() {
    let some = |leaves| Links { leaves, ..links() };
    let place = || leaf(1, LeafDependence::ByPlace);
    let local = || leaf(2, LeafDependence::ByRequestLocal);
    refused(
        &graph(),
        &some(vec![place()]),
        "the graph has an input leaf the rule gives no value",
    );
    let own = some(vec![place(), local(), leaf(0, LeafDependence::ByPlace)]);
    refused(
        &graph(),
        &own,
        "the rule gives the input leaf a value of its own",
    );
    let mut g = graph();
    g.kinds[0] = OpKindData::Weight;
    refused(
        &g,
        &links(),
        "the rule's input node is not an input leaf of the graph",
    );
}

#[test]
fn a_leaf_by_request_may_not_reach_a_later_step() {
    let reads = "a later step reads what a leaf by request reaches";
    // The setting feeds the state directly.
    let mut g = graph();
    g.nodes[3].inputs.push(input(2, 0, 0));
    refused(&g, &links(), reads);
    // The state reads the setting of the step before.
    let mut g = graph();
    g.nodes[3].inputs.push(input(2, 0, 1));
    refused(&g, &links(), reads);
    // The setting reaches the state through a node listed after it.
    let mut g = graph();
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(2, 0, 0)],
    });
    g.lens.push(1);
    g.nodes[3].inputs.push(input(6, 0, 0));
    refused(&g, &links(), reads);
}

/// Node 6 is computed from the output, and the state of the next step reads it. Where the output
/// reads a setting of the request the first cause names it, for the output is what that reaches.
#[test]
fn what_a_step_computes_from_its_output_stays_in_it() {
    let by_place = || Links {
        leaves: vec![
            leaf(1, LeafDependence::ByPlace),
            leaf(2, LeafDependence::ByPlace),
        ],
        ..links()
    };
    let mut g = graph();
    assert_eq!(check_links(&g, &by_place()), Ok(()));
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(4, 0, 0)],
    });
    g.lens.push(1);
    g.stages[EMIT as usize].nodes.push(6);
    assert_eq!(check_links(&g, &by_place()), Ok(()));
    assert_eq!(check_links(&g, &links()), Ok(()));
    g.nodes[3].inputs.push(input(6, 0, 1));
    refused(
        &g,
        &by_place(),
        "a later step reads what a step computes from its own output, and not the output alone",
    );
    refused(
        &g,
        &links(),
        "a later step reads what a leaf by request reaches",
    );
}

/// A step that goes on has the parent of the step before on a kept edge. Of a fed rule each of them
/// leads to an auxiliary input of the request.
#[test]
fn a_fed_rule_keeps_the_edges_of_values_alone() {
    let e = "a rule that is fed its words keeps an edge that is not the edge of a kind of value";
    refused(
        &graph(),
        &Links {
            kept: vec![7],
            ..links()
        },
        e,
    );
    let l = with_pictures(vec![picture()]);
    assert_eq!(check_links(&pictured(), &l), Ok(()));
    refused(
        &pictured(),
        &Links {
            kept: vec![VALUE_EDGE, 7],
            ..l
        },
        e,
    );
    let (g, l) = reading(input(4, 0, 1));
    assert_eq!(check_links(&g, &Links { kept: vec![7], ..l }), Ok(()));
}

#[test]
fn a_leaf_outside_the_graph_is_refused() {
    let leaves = vec![
        leaf(1, LeafDependence::ByPlace),
        leaf(2, LeafDependence::ByRequestLocal),
        leaf(9, LeafDependence::ByRequestLocal),
    ];
    refused(
        &graph(),
        &Links { leaves, ..links() },
        "the rule names a leaf that is not in the graph",
    );
}

#[test]
fn a_weight_is_read_from_the_load_step_alone() {
    let place = "a node reads the load step at another place than over the load edge";
    // At the step's own time, on another edge, two steps back.
    for bad in [
        input(5, LOAD_EDGE, 0),
        input(5, 0, 1),
        input(5, LOAD_EDGE, 2),
    ] {
        let mut g = graph();
        g.nodes[4].inputs[2] = bad;
        refused(&g, &links(), place);
    }
    // Something else over the load edge.
    let mut g = graph();
    g.nodes[3].inputs.push(input(3, LOAD_EDGE, 1));
    refused(&g, &links(), place);
    // A node of the load stage that reads another step, or a node outside the stage.
    let history = InputData {
        hi: None,
        ..input(5, 0, 0)
    };
    for bad in [
        input(5, LOAD_EDGE, 1),
        input(5, 0, 1),
        history,
        input(3, 0, 0),
    ] {
        let mut g = graph();
        g.nodes.push(NodeData {
            op: 1,
            inputs: vec![bad],
        });
        g.lens.push(1);
        g.stages[2].nodes.push(6);
        refused(&g, &links(), place);
    }
    // A table computed in the load stage from a weight is read in the same way.
    let mut g = graph();
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(5, 0, 0)],
    });
    g.lens.push(1);
    g.stages[2].nodes.push(6);
    g.nodes[3].inputs.push(input(6, LOAD_EDGE, 1));
    assert_eq!(check_links(&g, &links()), Ok(()));
}

#[test]
fn the_load_stage_holds_the_weights_and_nothing_of_a_request() {
    let mut g = graph();
    g.stages[2].nodes.clear();
    g.nodes[4].inputs.pop();
    refused(&g, &links(), "a weight is not in the load stage");
    let mut g = graph();
    g.nodes.push(NodeData {
        op: 0,
        inputs: vec![],
    });
    g.lens.push(1);
    g.stages[2].nodes.push(6);
    let leaves = vec![
        leaf(1, LeafDependence::ByPlace),
        leaf(2, LeafDependence::ByRequestLocal),
        leaf(6, LeafDependence::ByPlace),
    ];
    refused(
        &g,
        &Links { leaves, ..links() },
        "the load stage takes in a leaf of a request",
    );
    let mut g = graph();
    g.stages[1].nodes.push(5);
    refused(
        &g,
        &links(),
        "a step of a request instantiates a node of the load stage",
    );
    let mut g = graph();
    g.stages[2].outputs.push(5);
    refused(&g, &links(), "the load stage emits a value");
    let mut g = graph();
    g.stages[2].nodes.push(77);
    refused(
        &g,
        &links(),
        "the load stage lists a node that is not in the graph",
    );
    refused(
        &graph(),
        &Links {
            load_stage: 9,
            ..links()
        },
        "the load stage is not in the graph",
    );
}

#[test]
fn the_load_edge_is_no_other_edge() {
    let e = "the load edge is one of the rule's other edges";
    refused(
        &graph(),
        &Links {
            load_edge: 0,
            ..links()
        },
        e,
    );
    refused(
        &graph(),
        &Links {
            kept: vec![LOAD_EDGE],
            ..links()
        },
        e,
    );
}

// ---------------------------------------------------------------- The auxiliary inputs of a
// request
const VALUE_EDGE: u64 = 5;
const VALUE: u64 = 3;

/// The graph of [`graph`] whose state reads, over an edge of its own, what a step computed of a
/// picture: node 6 takes the picture in, node 7 computes from it, and stage 3 holds the two.
fn pictured() -> GraphData {
    let mut g = graph();
    g.nodes.push(NodeData {
        op: 0,
        inputs: vec![],
    });
    g.nodes.push(NodeData {
        op: 1,
        inputs: vec![input(6, 0, 0)],
    });
    g.nodes[3].inputs.push(input(7, VALUE_EDGE, 1));
    g.stages.push(StageData {
        nodes: vec![6, 7],
        outputs: vec![],
    });
    g.lens = vec![1; 8];
    g
}

fn picture() -> AuxInputKindData {
    AuxInputKindData {
        name: "picture".into(),
        codec: TensorCodec::Int(WordKindData::U8),
        shape: vec![2],
        edge: VALUE_EDGE,
        stage: VALUE,
        leaf: NodeIx(6),
        places: Some(PlaceholderTokensData {
            first: 100,
            rows: 2,
            together: true,
        }),
    }
}

fn with_pictures(aux_input_kinds: Vec<AuxInputKindData>) -> Links {
    Links {
        kept: vec![VALUE_EDGE],
        aux_input_kinds,
        ..links()
    }
}

#[test]
fn a_kind_of_value_with_a_step_of_its_own_is_accepted() {
    assert_eq!(
        check_links(&pictured(), &with_pictures(vec![picture()])),
        Ok(())
    );
    // One for the whole request has no word that stands for it.
    assert_eq!(
        check_links(
            &pictured(),
            &with_pictures(vec![AuxInputKindData {
                places: None,
                ..picture()
            }])
        ),
        Ok(())
    );
}

#[test]
fn a_kind_whose_stage_is_not_its_own_is_refused() {
    let at = |stage| with_pictures(vec![AuxInputKindData { stage, ..picture() }]);
    refused(
        &pictured(),
        &at(9),
        "the stage of an auxiliary input of a request is not in the graph",
    );
    for stage in [EMIT, FILL, LOAD] {
        refused(
            &pictured(),
            &at(stage),
            "an auxiliary input of a request has a stage of the rule's other steps",
        );
    }
    let mut g = pictured();
    g.stages[VALUE as usize].outputs.push(7);
    refused(
        &g,
        &with_pictures(vec![picture()]),
        "the stage of an auxiliary input of a request emits a value",
    );
    // It reads the step before: then what the value is hangs on who came first.
    let mut g = pictured();
    g.nodes[7].inputs.push(input(7, 0, 1));
    let other = "the stage of an auxiliary input of a request looks back at another step than the load step";
    refused(&g, &with_pictures(vec![picture()]), other);
    // The load step's weights it may read.
    let mut g = pictured();
    g.nodes[7].inputs.push(input(5, LOAD_EDGE, 1));
    assert_eq!(check_links(&g, &with_pictures(vec![picture()])), Ok(()));
}

#[test]
fn a_kind_whose_leaf_is_not_its_own_is_refused() {
    let none = "the leaf of an auxiliary input of a request is no input leaf of its stage";
    for other in [7, 2] {
        // The picture's leaf has a value of the rule here, so that no leaf goes without one.
        let mut l = with_pictures(vec![AuxInputKindData {
            leaf: NodeIx(other),
            ..picture()
        }]);
        l.leaves.push(leaf(6, LeafDependence::ByPlace));
        refused(&pictured(), &l, none);
    }
    // The setting of a request stands at the value's stage too: nobody says what it is there.
    let mut g = pictured();
    g.stages[VALUE as usize].nodes.push(2);
    refused(
        &g,
        &with_pictures(vec![picture()]),
        "the stage of an auxiliary input of a request takes in another leaf",
    );
    let mut g = pictured();
    g.stages[FILL as usize].nodes.push(6);
    refused(
        &g,
        &with_pictures(vec![picture()]),
        "the leaf of an auxiliary input of a request stands at another stage",
    );
    let mut l = with_pictures(vec![picture()]);
    l.leaves.push(leaf(6, LeafDependence::ByPlace));
    refused(
        &pictured(),
        &l,
        "the rule gives the leaf of an auxiliary input of a request another value",
    );
}

#[test]
fn a_kind_whose_edge_is_not_its_own_is_refused() {
    let l = Links {
        kept: vec![],
        ..with_pictures(vec![picture()])
    };
    // Where a step reads over it, the check of all edges says so first.
    refused(
        &pictured(),
        &l,
        "a step reads an earlier one over an edge the rule does not name",
    );
    let mut g = pictured();
    g.nodes[3].inputs.pop();
    refused(
        &g,
        &l,
        "a step does not keep the edge to an auxiliary input of its request",
    );
    let l = Links {
        kept: vec![VALUE_EDGE, 0],
        ..with_pictures(vec![AuxInputKindData {
            edge: 0,
            ..picture()
        }])
    };
    refused(
        &g,
        &l,
        "the edge to an auxiliary input of a request has another use",
    );
}

#[test]
fn kinds_that_share_something_or_have_no_row_are_refused() {
    let none = AuxInputKindData {
        places: Some(PlaceholderTokensData {
            first: 100,
            rows: 0,
            together: true,
        }),
        ..picture()
    };
    refused(
        &pictured(),
        &with_pictures(vec![none]),
        "an auxiliary input of a request has places and no row",
    );
    refused(
        &pictured(),
        &with_pictures(vec![picture(), picture()]),
        "two kinds of auxiliary input of a request share a name, an edge, a stage or a word",
    );
}

/// Only places of the prompt are computed together, and they follow each other on the input edge.
#[test]
fn a_group_on_another_edge_is_refused() {
    let mut g = pictured();
    g.nodes[3].inputs[3].pick = PickData::Group;
    refused(
        &g,
        &with_pictures(vec![picture()]),
        "a node reads its whole group on another edge than the rule's input edge",
    );
}
