//! **The model with its drafter, in the form that a server with speculative decoding takes**
//! ([`HasDrafter::read_with_drafter`]): the graph of the model, with the drafter's own tensors
//! (`mtp.*`) as further weight leaves, and beside it the drafter's step. With an FP8 checkpoint one
//! of these tensors does not come from the checkpoint: the drafter's head in FP8, which `coral pin`
//! makes ([`drafter::own_head`]).
//!
//! **The model itself is unchanged.** Its graph has the same nodes, followed by the added leaves,
//! and no step reads one of those. They are in the graph only so that the load, which brings the
//! weights that the graph names, brings them too. The authors' code does not use these tensors. No
//! token that a client gets is computed from them.
use crate::config::Qwen36Config;
use crate::graph::drafter::{self, Drafter};
use crate::graph::{stored_rows, MixerNodes, Qwen36Model};
use crate::{configured, Fp8, Qwen36, Qwen36Fp8, PAGES};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::graph::Kind;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{
    ops, with_more_steps, Fp8WeightCopy, MadeTable, Proposer, ProposerPart, RegionWire, TokenRule,
    TokenFamily, TokenModel,
};

fn refused(why: String) -> ModelError {
    ModelError::Unsupported(why, ConfigValue::Null)
}

/// A model whose checkpoint has a drafter.
pub trait HasDrafter: TokenFamily {
    /// Whether the checkpoint stores the weights of its larger products, the drafter's too, in 8
    /// bits.
    const FP8: Fp8;

    /// The model of `source` and its drafter. The drafter keeps keys and values of its own, in one
    /// more region of the model's pages. Refused: what the model refuses, and a checkpoint without
    /// such a drafter.
    fn read_with_drafter(
        &self,
        source: ConfigReader,
    ) -> Result<(TokenModel, Proposer), ModelError> {
        let c: Qwen36Config = configured(&mut source.clone(), Self::FP8)?;
        let mut model = self.read(source)?;
        let (m, d) = (
            Qwen36Model::new(c.clone()).map_err(refused)?,
            Drafter::new(c.clone()).map_err(refused)?,
        );
        // Each leaf of the drafter: the model's leaf of the same tensors, or a new one.
        let (mut weights, mut own) = (vec![], vec![]);
        for (leaf, stored) in d.weights.iter().zip(drafter::tensors(&c)) {
            let rows = &model.reference.data.weights;
            let held = match rows.iter().find(|w| w.tensors == stored.tensors) {
                Some(w) => w.node,
                None => {
                    let words = [(rows.len() + own.len()) as u64, stored.elements()];
                    let row = model
                        .graph
                        .op_index(ops::WEIGHT, &words, Kind::Weight)
                        .map_err(refused)?;
                    let node = model
                        .graph
                        .node(row, &[], stored.elements())
                        .map_err(refused)?;
                    own.push((stored, node));
                    node
                }
            };
            weights.push((*leaf, held));
        }
        let data = &mut model.reference.data;
        data.weights.extend(stored_rows(&c, own));
        data.ops = model.graph.registered_specs();
        data.graph = m
            .step()
            .graph_data(&model.graph)
            .map_err(|e| refused(format!("{e:?}")))?;
        model.region_of.resize(model.graph.nodes.len(), None);

        let MixerNodes::Attention(a) = &d.layer.mixer else {
            return Err(refused("a drafter whose layer does not attend".into()));
        };
        let region = model.regions.len() as u64;
        let numbers = |n: NodeIxWire| d.graph.nodes[n.0 as usize].len;
        let element = if c.format == 0 { 2 } else { 4 };
        let cell_bytes = (numbers(a.rotated[1]) + numbers(a.kv[1])) * element;
        model.regions.push(RegionWire {
            store: PAGES,
            cell_bytes,
            has_stated_values: false,
        });
        let of_layer = d.layer.norm_in.0..=d.layer.sum_experts.0;
        let region_of = (0..d.graph.nodes.len() as u64)
            .map(|n| of_layer.contains(&n).then_some(region))
            .collect();
        let step = d.step();
        let whole = vec![d.into];
        let rows = TokenRule::Every;
        let first = ProposerPart {
            tokens: rows,
            graph: d.graph,
            token: Some(step.token),
            position: Some(step.position),
            pick: Some(step.pick()),
            input_node: Some(d.row),
            output_node: d.norm_out,
            stored_nodes: vec![],
            unsplit_nodes: whole,
            weights,
            region_by_node: region_of,
        };
        // The same step again for each further draft token.
        let further = ProposerPart {
            tokens: TokenRule::One,
            ..first.clone()
        };
        Ok((
            model,
            Proposer {
                parts: vec![first, further],
                start_node: m.norm_out,
            },
        ))
    }
}

impl HasDrafter for Qwen36 {
    const FP8: Fp8 = false;
}

impl HasDrafter for Qwen36Fp8 {
    const FP8: Fp8 = true;
}

/// How many draft tokens the drafter proposes behind a request's last token: as many as the
/// checkpoint's authors serve it with.
pub const DRAFT_TOKENS: u64 = 3;

/// The most draft tokens that a plan invocation verifies behind a request's last token: the
/// drafter's [`DRAFT_TOKENS`] and five that a server found in the request's own text. With the last
/// token these are nine rows, the most that vLLM's gated delta rule over draft tokens takes.
pub const VERIFIED_DRAFT_TOKENS: u64 = DRAFT_TOKENS + 5;

/// **The model of checkpoint `M` in the form that a server with speculative decoding takes**: with
/// the drafter's tensors as further leaves, which the load brings and no step of the model reads;
/// with up to [`VERIFIED_DRAFT_TOKENS`] draft tokens for each request of a plan invocation in its
/// token rule; and with no recurrent state written over the one before it, since a draft token may
/// be rejected.
pub struct WithDrafter<M>(pub M);

impl<M: HasDrafter> ModelSpec for WithDrafter<M> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        let (m, _) = self.0.read_with_drafter(config.clone())?;
        // Marks as read what the model reads of its configuration.
        self.0.reference(config)?;
        with_more_steps(m.reference, VERIFIED_DRAFT_TOKENS).map_err(refused)
    }
}

impl<M: HasDrafter> TokenFamily for WithDrafter<M> {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let (mut m, _) = self.0.read_with_drafter(source)?;
        m.stores
            .iter_mut()
            .filter(|s| s.cells.is_some())
            .for_each(|s| s.in_place = false);
        m.reference = with_more_steps(m.reference, VERIFIED_DRAFT_TOKENS).map_err(refused)?;
        Ok(m)
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }

    /// The drafter's own head.
    fn coded_copies(&self, mut source: ConfigReader) -> Result<Vec<Fp8WeightCopy>, String> {
        let c = configured(&mut source, M::FP8).map_err(|e| format!("config.json: {e:?}"))?;
        Ok(drafter::own_head(&c).into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::own_ops;
    use coral_plan_schema::graph::ModelGraph;
    use coral_plan_schema::read_config::read_config;
    use coral_plan_schema::token_step::ROPE_TABLE;

    fn published() -> ConfigReader {
        read_config(include_bytes!("../../configs/qwen36_35b_a3b.config.json"))
            .expect("config.json")
    }

    /// Whether one of the first `nodes` nodes reads a leaf after them.
    fn reads_behind(g: &ModelGraph, nodes: usize) -> bool {
        g.nodes[..nodes]
            .iter()
            .flat_map(|n| &n.inputs)
            .any(|(s, _)| s.0 >= nodes as u64)
    }

    /// The graph without the drafter's leaves is the model's, node for node, and no step reads one
    /// of those leaves. Planted: a step that reads one is found.
    #[test]
    fn the_model_with_the_drafters_weights_is_the_model() {
        let alone = Qwen36.read(published()).expect("the model");
        let (with, _) = Qwen36
            .read_with_drafter(published())
            .expect("the model and its drafter");
        let nodes = alone.graph.nodes.len();
        assert_eq!(with.graph.nodes[..nodes], alone.graph.nodes);
        assert_eq!(with.graph.ops[..alone.graph.ops.len()], alone.graph.ops);
        assert_eq!(
            with.reference.data.graph.nodes[..nodes],
            alone.reference.data.graph.nodes
        );
        assert_eq!(with.reference.data.decode, alone.reference.data.decode);
        assert_eq!(with.regions[..alone.regions.len()], alone.regions);
        assert!((nodes..with.graph.nodes.len())
            .all(|n| with.graph.kind(NodeIxWire(n as u64)) == Kind::Weight));
        assert!(!reads_behind(&with.graph, nodes));
        let mut planted = with.graph;
        let reader = planted.nodes[..nodes]
            .iter_mut()
            .rev()
            .find(|n| !n.inputs.is_empty())
            .expect("a step");
        reader.inputs[0].0 = NodeIxWire(nodes as u64);
        assert!(reads_behind(&planted, nodes));
    }

    /// Three leaves are the model's own: the embedding table, the head and the table of angles. The
    /// others are the checkpoint's `mtp.*` tensors, 1.57 GiB of 16-bit floats (bf16).
    #[test]
    fn only_the_drafters_own_tensors_are_new() {
        let alone = Qwen36
            .read(published())
            .expect("the model")
            .reference
            .data
            .weights;
        let (with, d) = Qwen36
            .read_with_drafter(published())
            .expect("the model and its drafter");
        let all = &with.reference.data.weights;
        assert_eq!(all[..alone.len()], alone);
        let own = &all[alone.len()..];
        assert!(own
            .iter()
            .all(|w| w.tensors.iter().all(|t| t.name.starts_with("mtp.")) && w.dtype == "BF16"));
        assert_eq!(
            own.iter()
                .flat_map(|w| &w.tensors)
                .map(|t| t.shape.iter().product::<u64>())
                .sum::<u64>(),
            844_640_768
        );
        let shared: Vec<&str> = alone
            .iter()
            .filter(|w| d.parts[0].weights.iter().any(|(_, held)| *held == w.node))
            .map(|w| &w.tensors[0].name[..])
            .collect();
        assert_eq!(
            shared,
            [
                "model.language_model.embed_tokens.weight",
                "lm_head.weight",
                ROPE_TABLE
            ]
        );
        // A row of keys and values: two heads of 256 numbers for each of the two, in 16 bits.
        assert_eq!(with.regions.last().map(|r| r.cell_bytes), Some(2048));
    }

    /// The FP8 checkpoint has the drafter's weights of the experts and of the products in 8 bits,
    /// each with its scales, and the tensors that its own list names in 16 bits.
    #[test]
    fn the_fp8_drafter_is_stored_as_its_checkpoint_says() {
        let fp8 = || {
            read_config(include_bytes!(
                "../../configs/qwen36_35b_a3b_fp8.config.json"
            ))
            .expect("config.json")
        };
        let alone = Qwen36Fp8.read(fp8()).expect("the model");
        let (with, d) = Qwen36Fp8
            .read_with_drafter(fp8())
            .expect("the model and its drafter");
        let nodes = alone.graph.nodes.len();
        assert_eq!(with.graph.nodes[..nodes], alone.graph.nodes);
        assert!(!reads_behind(&with.graph, nodes));
        let own = &with.reference.data.weights[alone.reference.data.weights.len()..];
        let names = |eight: bool| -> Vec<&str> {
            let of = own
                .iter()
                .filter(|w| (w.dtype == "F8_E4M3") == eight && w.scales.is_some() == eight);
            of.flat_map(|w| &w.tensors)
                .filter_map(|t| t.name.strip_prefix("mtp."))
                .collect()
        };
        let plain = [
            "pre_fc_norm_embedding",
            "pre_fc_norm_hidden",
            "fc",
            "layers.0.input_layernorm",
            "layers.0.self_attn.q_norm",
            "layers.0.self_attn.k_norm",
            "layers.0.post_attention_layernorm",
            "layers.0.mlp.gate",
            "layers.0.mlp.shared_expert_gate",
            "norm",
        ];
        let mut sixteen = names(false);
        sixteen.sort_unstable();
        let mut want = plain.map(|n| format!("{n}.weight"));
        want.sort_unstable();
        assert_eq!(sixteen, want);
        // Four products of the attention, three of the shared expert, three of each of the 256
        // other experts, and the drafter's own head.
        assert_eq!(names(true).len(), 4 + 3 + 3 * 256 + 1);
        // The embedding table and the angles are the model's.
        assert_eq!(d.parts[0].weights.len(), own.len() + 2);
        assert_eq!(with.regions.last().map(|r| r.cell_bytes), Some(2048));
    }

    /// **The drafter of the FP8 checkpoint has a head of its own, in FP8, and the model keeps the
    /// checkpoint's head in 16 bits.** The product and the rounding before it are ops that the
    /// model has too. No step of the model reads the new leaf, and no part of the drafter reads the
    /// model's head. Planted: a model that computes its logits from the new leaf is found.
    #[test]
    fn the_fp8_drafter_has_a_head_of_its_own() {
        let fp8 = || {
            read_config(include_bytes!(
                "../../configs/qwen36_35b_a3b_fp8.config.json"
            ))
            .expect("config.json")
        };
        let (with, d) = Qwen36Fp8
            .read_with_drafter(fp8())
            .expect("the model and its drafter");
        let row = |name: &str| {
            let mut all = with
                .reference
                .data
                .weights
                .iter()
                .filter(|w| w.tensors.iter().any(|t| t.name == name));
            let one = all.next().expect(name);
            assert_eq!((one.tensors.len(), all.count()), (1, 0), "{name}");
            one
        };
        let (own, head) = (row(drafter::OWN_HEAD), row("lm_head.weight"));
        assert_eq!(
            (&own.tensors[0].shape[..], &own.dtype[..]),
            (&[248_320, 2048][..], "F8_E4M3")
        );
        assert_eq!(
            (&own.codec.id[..], &own.codec.attributes[..]),
            ("coral/fp8-e4m3-blk", &[0][..])
        );
        let scales = own.scales.as_ref().expect("scales");
        assert_eq!(
            (&scales.dtype[..], scales.block_rows, scales.block_cols),
            ("F32", 128, 128)
        );
        assert_eq!(
            (scales.tensors.len(), &scales.tensors[0].shape[..]),
            (1, &[1940, 16][..])
        );
        assert_eq!((&head.dtype[..], head.scales.is_none()), ("BF16", true));

        // `coral pin` makes these tensors, by these names.
        let copies = WithDrafter(Qwen36Fp8).coded_copies(fp8()).expect("copies");
        let [copy] = &copies[..] else {
            panic!("{} copies", copies.len())
        };
        assert_eq!(
            (copy.codes, copy.scales),
            (&own.tensors[0].name[..], &scales.tensors[0].name[..])
        );
        assert_eq!(
            (&copy.source.name, &copy.source.shape),
            (&head.tensors[0].name, &head.tensors[0].shape)
        );
        assert_eq!(
            (copy.block, copy.file),
            ([128, 128], "mtp-lm-head-fp8.safetensors")
        );
        assert_eq!(WithDrafter(Qwen36).coded_copies(published()), Ok(vec![]));
        assert_eq!(
            Qwen36Fp8.coded_copies(fp8()),
            Ok(vec![]),
            "the plain server has no drafter"
        );

        // The ops of the nodes that read a leaf. In a part of the drafter the leaf is found by the
        // model's leaf that holds it.
        let readers = |g: &ModelGraph, leaf: NodeIxWire| {
            let reads = |n: &&coral_plan_schema::graph::Node| {
                n.inputs.iter().any(|(from, _)| *from == leaf)
            };
            g.nodes
                .iter()
                .filter(reads)
                .map(|n| g.ops[n.op].id.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(readers(&with.graph, own.node), [""; 0]);
        assert_eq!(readers(&with.graph, head.node), [ops::MATMUL]);
        for part in &d.parts {
            let held = |leaf| {
                part.weights
                    .iter()
                    .find(|(_, held)| *held == leaf)
                    .map(|(at, _)| *at)
            };
            assert_eq!(held(head.node), None);
            assert_eq!(
                readers(&part.graph, held(own.node).expect("the head")),
                [ops::MATMUL]
            );
            let product = part.graph.nodes.len() - 2;
            let (logits, rounded) = (&part.graph.nodes[product], &part.graph.nodes[product - 1]);
            assert_eq!(part.graph.ops[logits.op].attributes, [1, 248_320, 2048, 0]);
            assert_eq!(logits.inputs[0].0, NodeIxWire(product as u64 - 1));
            let op = &part.graph.ops[rounded.op];
            assert_eq!(
                (&op.id[..], &op.attributes[..]),
                (own_ops::QUANT_FP8, &[1, 2048, 128, 0][..])
            );
            assert_eq!(
                rounded.inputs[0].0, part.output_node,
                "the next pass goes on from the row that is not rounded"
            );
        }
        let mut planted = with.graph.clone();
        planted
            .nodes
            .iter_mut()
            .flat_map(|n| &mut n.inputs)
            .filter(|(n, _)| *n == head.node)
            .for_each(|i| i.0 = own.node);
        assert_eq!(readers(&planted, own.node), [ops::MATMUL]);
    }

    /// **A server with speculative decoding takes the model with its drafter's weights, with up to
    /// four steps of a request in one plan invocation in its rule, and with every state kept.**
    /// Everything else is the model's own: a change of the graph would be another model.
    #[test]
    fn a_server_with_speculative_decoding_takes_the_same_model() {
        let fp8 = || {
            read_config(include_bytes!(
                "../../configs/qwen36_35b_a3b_fp8.config.json"
            ))
            .expect("config.json")
        };
        let (alone, drafting) = (
            Qwen36Fp8.read_with_drafter(fp8()).expect("both").0,
            WithDrafter(Qwen36Fp8).read(fp8()).expect("the model"),
        );
        assert_eq!(
            (&drafting.graph.nodes, &drafting.graph.ops),
            (&alone.graph.nodes, &alone.graph.ops)
        );
        assert_eq!(drafting.regions, alone.regions);
        let states = |m: &TokenModel| {
            m.stores
                .iter()
                .map(|s| (s.cells, s.in_place))
                .collect::<Vec<_>>()
        };
        assert_eq!(states(&alone), [(None, false), (Some(1), true)]);
        assert_eq!(states(&drafting), [(None, false), (Some(1), false)]);
        let rules = |m: &TokenModel| {
            m.reference
                .data
                .decode
                .iter()
                .map(|r| (r.id.clone(), r.attributes.clone()))
                .collect::<Vec<_>>()
        };
        let (one, ours) = (rules(&alone), rules(&drafting));
        assert_eq!(
            (one.len(), ours.len(), &one[0].0[..], &ours[0].0[..]),
            (1, 1, ops::SAMPLE_ONE, ops::SAMPLE_ONE)
        );
        // A request's last token, three draft tokens of the drafter and five of its own text.
        assert_eq!([&one[0].1[..], &[9]].concat(), ours[0].1);
        // The graph and weights that the loader and the plan verifier use are those that the plans
        // are built from.
        let read = coral_plan_schema::config::reference_of(&WithDrafter(Qwen36Fp8), &mut fp8())
            .expect("the reference");
        assert_eq!(
            (&read.data.graph, &read.data.weights),
            (
                &drafting.reference.data.graph,
                &drafting.reference.data.weights
            )
        );
        assert!(
            WithDrafter(Qwen36).read(fp8()).is_err(),
            "the 16-bit model takes no FP8 checkpoint"
        );
    }

    /// A checkpoint that has no drafter is refused.
    #[test]
    fn a_checkpoint_without_a_drafter_is_refused() {
        let text = include_str!("../../configs/qwen36_35b_a3b.config.json");
        let none = text.replace("\"mtp_num_hidden_layers\":1", "\"mtp_num_hidden_layers\":0");
        assert_ne!(none, text);
        assert!(Qwen36
            .read_with_drafter(read_config(none.as_bytes()).expect("config.json"))
            .is_err());
    }
}
