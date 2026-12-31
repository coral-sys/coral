//! What the rule's links say of an input that picks steps of its range.
use super::*;

/// An input that reads one step reads it by `Each`: a pick among more steps, over the same range,
/// is refused where one step alone may be read.
#[test]
fn one_step_is_read_by_no_other_pick() {
    for pick in [PickData::Ends(4), PickData::Ends(1)] {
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
    for pick in [PickData::Ends(4), PickData::Ends(1)] {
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
