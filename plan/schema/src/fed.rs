//! **The edge by which a step takes its word from the step before on the device**, put into a
//! finished model, whatever the model is ([`TokenModel::fed`]). With it a step may start before the
//! host has read the last one's word.
use crate::graph::{Kind, Node, Reach, FEED_EDGE};
use crate::ids::NodeIxWire;
use crate::token_step::{ops, TokenModel, RULE_WORDS};

/// Where the words of `coral/sample-one` name the token leaf and the sampled token, as
/// [`TokenStep::rule_words`](crate::token_step::TokenStep::rule_words) writes them.
const TOKEN: usize = 3;
const SAMPLE: usize = 8;
/// Those that name a node: these two, and the leaves of the position and the settings.
const NODES: [usize; 4] = [TOKEN, SAMPLE, 9, 10];
/// The three words of the edge: whether there is one, its number, and the node that reads it.
const FEEDS: usize = 13;
/// The vocabulary.
const VOCAB: usize = 16;

impl TokenModel {
    /// The same model with one node more, [`ops::FEED_TOKEN`], in front of the first that reads the
    /// token leaf: the token that the step before put out if the device has it, else the one that
    /// the host put into the leaf. Who read the leaf reads that node, and the numbers of the nodes
    /// behind it go up by one.
    ///
    /// # Errors
    /// A sentence: the step rule is not that of one token a step; no node reads the token leaf, or
    /// one reads it of another step; the edge is there already; or the graph and its reference are
    /// not one graph, or the reference has padding, laws or parts, which no model of one word a
    /// step has.
    pub fn fed(mut self) -> Result<TokenModel, String> {
        let data = &mut self.reference.data;
        let [rule] = &mut data.decode[..] else {
            return Err(format!(
                "the model has {} step rules, and a word goes on the device by one",
                data.decode.len()
            ));
        };
        if rule.id != ops::SAMPLE_ONE {
            return Err(format!(
                "the step rule {} is not {}, whose one word a step the next step takes on the device",
                rule.id,
                ops::SAMPLE_ONE
            ));
        }
        let words = <&mut [u64; RULE_WORDS]>::try_from(&mut rule.attributes[..]).map_err(|_| {
            format!(
                "the step rule {} has not its {RULE_WORDS} words",
                ops::SAMPLE_ONE
            )
        })?;
        if words[FEEDS] != 0 || !self.graph.fed().is_empty() {
            return Err("a step of the model takes its word on the device already".into());
        }
        let (nodes, rows) = (self.graph.nodes.len(), self.graph.ops.len());
        if (nodes, nodes, rows) != (data.graph.nodes.len(), self.region_of.len(), data.ops.len()) {
            return Err("the model's graph and its reference are not one graph".into());
        }
        let of = &data.graph;
        if !(of.hist.pad.is_none()
            && of.hist.padded.is_empty()
            && of.laws.is_empty()
            && of.parts.is_empty())
        {
            return Err(
                "the model's reference has padding, laws or parts, whose numbers nobody moves here"
                    .into(),
            );
        }
        let token = NodeIxWire(words[TOKEN]);
        let of_leaf = |n: &Node| n.inputs.iter().any(|(s, _)| *s == token);
        let readers: Vec<u64> = (0..)
            .zip(&self.graph.nodes)
            .filter(|(_, n)| of_leaf(n))
            .map(|(i, _)| i)
            .collect();
        let first = *readers
            .first()
            .ok_or("no node of the model reads the token leaf")?;
        let elsewhere = |n: &Node| {
            n.inputs
                .iter()
                .any(|(s, reach)| *s == token && *reach != Reach::Now)
        };
        if let Some(n) = self.graph.nodes.iter().position(elsewhere) {
            return Err(format!("node {n} reads the token leaf of another step, whose word the host may not have yet"));
        }

        let (join, at) = (NodeIxWire(first), first as usize);
        let moved = |n: u64| n + u64::from(n >= first);
        let read = |n: NodeIxWire| {
            if n == token {
                join
            } else {
                NodeIxWire(moved(n.0))
            }
        };
        let sample = NodeIxWire(moved(words[SAMPLE]));

        // The graph that the plans are built from.
        let g = &mut self.graph;
        g.nodes
            .iter_mut()
            .flat_map(|n| &mut n.inputs)
            .for_each(|(s, _)| *s = read(*s));
        g.emitting.iter_mut().for_each(|n| n.0 = moved(n.0));
        let op = g.op_index(ops::FEED_TOKEN, &[words[VOCAB]], Kind::Continuous)?;
        g.nodes.insert(
            at,
            Node {
                op,
                inputs: vec![(token, Reach::Now)],
                len: 1,
            },
        );
        g.read_fed(join, sample)?;
        self.region_of.insert(at, None);

        // The reference that they are held against.
        (data.ops, data.graph.kinds) = (g.registered_specs(), g.kinds());
        data.graph
            .nodes
            .iter_mut()
            .flat_map(|n| &mut n.inputs)
            .for_each(|i| i.source.base = read(i.source.base));
        data.graph.nodes.insert(at, g.node_data().swap_remove(at));
        data.graph.lens.insert(at, 1);
        for stage in &mut data.graph.stages {
            // A stage that computes a reader of the word computes the word.
            let reads = readers.iter().any(|n| stage.nodes.contains(n));
            stage
                .nodes
                .iter_mut()
                .chain(&mut stage.outputs)
                .for_each(|n| *n = moved(*n));
            if reads {
                stage
                    .nodes
                    .insert(stage.nodes.partition_point(|n| *n < first), first);
            }
        }
        data.weights
            .iter_mut()
            .for_each(|w| w.node.0 = moved(w.node.0));
        data.leaves
            .iter_mut()
            .for_each(|l| l.node.0 = moved(l.node.0));
        NODES.into_iter().for_each(|w| words[w] = moved(words[w]));
        words[FEEDS..VOCAB].copy_from_slice(&[1, FEED_EDGE, first]);
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{GraphWire, RegisteredSpecWire};
    use crate::graph::ModelGraph;
    use crate::model::{ModelWire, ReferenceModelWire, WeightSourceWire};
    use crate::token_step::{PromptForm, TokenStep, SETTINGS_WORDS, STAGE_EMIT, STAGE_FILL, STAGE_LOAD};

    /// A model with a weight behind the first reader of the token, and a second reader behind that.
    /// `reach`: how the second reads it.
    fn small(reach: Reach) -> (TokenModel, TokenStep) {
        let mut g = ModelGraph::default();
        let mut leaf = |id: &str, words: &[u64], kind, len| {
            let row = g.op_index(id, words, kind).expect("a row");
            g.node(row, &[], len).expect("a leaf")
        };
        let token = leaf(ops::INPUT, &[0], Kind::ClientInput, 1);
        let position = leaf(ops::INPUT, &[1], Kind::ClientInput, 1);
        let settings = leaf(ops::INPUT, &[2], Kind::ClientInput, SETTINGS_WORDS);
        let table = leaf(ops::WEIGHT, &[0, 40], Kind::Weight, 40);
        let mut node = |id: &str, kind, inputs: &[(NodeIxWire, Reach)], len| {
            let row = g.op_index(id, &[len], kind).expect("a row");
            g.node(row, inputs, len).expect("a node")
        };
        let now = |n| (n, Reach::Now);
        let embed = node("t/embed", Kind::Continuous, &[now(token), now(table)], 4);
        let late = node("t/late-weight", Kind::Weight, &[], 4);
        let logits = node(
            "t/head",
            Kind::Continuous,
            &[(embed, Reach::Prefix), (token, reach), now(late)],
            10,
        );
        let sample = node(
            ops::SAMPLE,
            Kind::Discrete,
            &[now(logits), now(settings), now(position)],
            1,
        );
        g.emitting = vec![logits, sample];
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: 10,
        };
        let row = |node| WeightSourceWire {
            node,
            tensors: vec![],
            dtype: String::new(),
            codec: RegisteredSpecWire {
                id: "t/f32".into(),
                attributes: vec![],
            },
            scales: None,
        };
        let data = ModelWire {
            graph: step.graph_data(&g).expect("a graph"),
            ops: g.registered_specs(),
            decode: vec![RegisteredSpecWire {
                id: ops::SAMPLE_ONE.into(),
                attributes: step.rule_words(),
            }],
            weights: vec![row(table), row(late)],
            leaves: step.leaf_codecs(),
        };
        let model = TokenModel {
            region_of: vec![None, None, None, None, Some(7), None, Some(8), None],
            graph: g,
            reference: ReferenceModelWire {
                data,
                codecs: vec![],
            },
            stores: vec![],
            regions: vec![],
            max_context_tokens: 8,
            prompt: PromptForm::Pieces,
        };
        (model, step)
    }

    /// Every number, by hand: the node 4 is new, and what was 4 to 7 is 5 to 8. The reference is
    /// what the writer of every model makes of the new graph.
    #[test]
    fn one_node_goes_in_before_the_first_reader() {
        let (before, _) = small(Reach::Now);
        let old = before.graph.nodes.clone();
        let after = before.fed().expect("a model with the edge");
        let n = |n| NodeIxWire(n);
        let now = |x| (n(x), Reach::Now);
        let inputs: Vec<_> = after.graph.nodes.iter().map(|x| x.inputs.clone()).collect();
        assert_eq!(inputs[..4], [vec![], vec![], vec![], vec![]]);
        assert_eq!(inputs[4], [now(0), (n(8), Reach::Fed)]);
        assert_eq!(
            inputs[5..],
            [
                vec![now(4), now(3)],
                vec![],
                vec![(n(5), Reach::Prefix), now(4), now(6)],
                vec![now(7), now(2), now(1)],
            ]
        );
        let op = &after.graph.ops[after.graph.nodes[4].op];
        assert_eq!(
            (op.id.as_str(), &op.attributes[..], op.kind),
            (ops::FEED_TOKEN, &[10][..], Kind::Continuous)
        );
        let others: Vec<_> = after
            .graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 4)
            .collect();
        assert!(others
            .iter()
            .zip(&old)
            .all(|((_, x), old)| (x.op, x.len) == (old.op, old.len)));
        assert_eq!(after.graph.emitting, [n(7), n(8)]);
        assert_eq!(
            after.region_of,
            [None, None, None, None, None, Some(7), None, Some(8), None]
        );

        let step = TokenStep {
            token: n(0),
            position: n(1),
            settings: n(2),
            logits: n(7),
            sample: n(8),
            vocab: 10,
        };
        let data = &after.reference.data;
        assert_eq!(data.graph, step.graph_data(&after.graph).expect("a graph"));
        assert_eq!(
            (&data.ops, &data.leaves),
            (&after.graph.registered_specs(), &step.leaf_codecs())
        );
        assert_eq!(
            data.weights.iter().map(|w| w.node).collect::<Vec<_>>(),
            [n(3), n(6)]
        );
        let mut words = step.rule_words();
        words[13..16].copy_from_slice(&[1, FEED_EDGE, 4]);
        assert_eq!(data.decode[0].attributes, words);
        let stage = |s: u64| data.graph.stages[s as usize].nodes.clone();
        assert_eq!(stage(STAGE_EMIT), [0, 1, 2, 4, 5, 7, 8]);
        assert_eq!(
            (stage(STAGE_FILL), stage(STAGE_LOAD)),
            (vec![0, 1, 4, 5], vec![3, 6])
        );
    }

    /// Each refusal by its own sentence.
    #[test]
    fn a_model_that_cannot_take_it_is_refused_by_name() {
        let why = |change: &dyn Fn(&mut TokenModel)| {
            let mut m = small(Reach::Now).0;
            change(&mut m);
            m.fed().err().unwrap_or_default()
        };
        assert_eq!(why(&|_| ()), "");
        let other_rule = why(&|m| m.reference.data.decode[0].id = "t/other".into());
        assert!(
            other_rule.contains("the step rule t/other is not coral/sample-one"),
            "{other_rule}"
        );
        assert!(why(&|m| m.reference.data.decode.clear()).contains("has 0 step rules"));
        assert!(why(&|m| m.reference.data.decode[0].attributes.truncate(16))
            .contains("has not its 17 words"));
        assert!(why(&|m| m.reference.data.decode[0].attributes[TOKEN] = 7)
            .contains("no node of the model reads the token leaf"));
        assert!(why(&|m| m.region_of.truncate(7)).contains("are not one graph"));
        let padded = why(&|m| m.reference.data.graph.hist.pad = Some(STAGE_FILL));
        assert!(padded.contains("has padding, laws or parts"), "{padded}");
        let twice = small(Reach::Now).0.fed().expect("once").fed().err();
        assert_eq!(
            twice.as_deref(),
            Some("a step of the model takes its word on the device already")
        );
        let older = small(Reach::Prefix).0.fed().err().unwrap_or_default();
        assert!(
            older.starts_with("node 6 reads the token leaf of another step"),
            "{older}"
        );
    }

    /// Planted: one number that stays where it was, in each list that has numbers. The writer's
    /// graph is another one each time.
    #[test]
    fn a_number_that_was_not_moved_is_seen() {
        let step = |n: [u64; 3]| TokenStep {
            token: NodeIxWire(0),
            position: NodeIxWire(1),
            settings: NodeIxWire(2),
            logits: NodeIxWire(n[0]),
            sample: NodeIxWire(n[1]),
            vocab: n[2],
        };
        let right = small(Reach::Now).0.fed().expect("a model with the edge");
        let written = step([7, 8, 10]).graph_data(&right.graph).expect("a graph");
        let faults: [&dyn Fn(&mut GraphWire); 4] = [
            &|g| g.nodes[8].inputs[0].source.base.0 = 6,
            &|g| g.nodes[4].inputs[1].source.base.0 = 7,
            &|g| g.stages[0].outputs[0] = 7,
            &|g| g.nodes[7].inputs[1].source.base.0 = 0,
        ];
        for fault in faults {
            let mut g = right.reference.data.graph.clone();
            assert_eq!(g, written);
            fault(&mut g);
            assert_ne!(g, written);
        }
    }
}
