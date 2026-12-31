//! **DeepSeek-V2 and its drafter** ([`coral_drafter_eagle1`]) as one value ([`ProposerInTwo`]),
//! from which the plan builder makes what a server with speculative decoding takes. The drafter
//! starts from the model's own last row, after its norm, so nothing is added to the model's graph
//! but the drafter's weights, which no step of the model reads.
use crate::config::DeepSeekConfig;
use crate::graph::DeepSeekModel;
use coral_drafter_eagle1::{Eagle1Base, Eagle1Config, Eagle1Keep, Eagle1Step};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::token_step::{MadeTable, ProposerInTwo, ProposerOnward, ProposerStep};

/// The settings of both.
/// What the drafter takes of the model `c`.
pub(crate) fn base(c: &DeepSeekConfig) -> Eagle1Base {
    Eagle1Base {
        model_type: "deepseek_v2",
        architecture: "LlamaForCausalLM",
        hidden: c.hidden,
        vocab: c.vocab,
        max_context_tokens: c.max_context_tokens,
        format: c.format,
    }
}

fn settings(
    source: &mut ConfigReader,
    window: u64,
) -> Result<(DeepSeekConfig, Eagle1Config), ModelError> {
    let c = DeepSeekConfig::read(source)?;
    let d = Eagle1Config::read(source, &base(&c), window)?;
    Ok((c, d))
}

fn in_two(c: DeepSeekConfig, d: &Eagle1Config) -> Result<ProposerInTwo, String> {
    let (m, keep, draft) = (
        DeepSeekModel::new(c)?,
        Eagle1Keep::new(d)?,
        Eagle1Step::new(d.clone())?,
    );
    let weights = |own: &[_], all: Vec<_>| own.iter().copied().zip(all).collect();
    Ok(ProposerInTwo {
        step: m.step,
        start_node: m.norm_out,
        model: m.token_model()?,
        onward: ProposerOnward {
            attention: draft.attention,
            made: draft.made,
            pick: draft.step().pick(),
        },
        keep: ProposerStep {
            weights: weights(&keep.weights, Eagle1Keep::tensors(d)),
            graph: keep.graph,
            token: keep.token,
            position: keep.position,
            row: keep.row,
            kept: [keep.kept.key_turned, keep.kept.value],
        },
        propose: ProposerStep {
            weights: weights(&draft.weights, coral_drafter_eagle1::tensors(d)),
            graph: draft.graph,
            token: draft.token,
            position: draft.position,
            row: draft.row,
            kept: [draft.kept.key_turned, draft.kept.value],
        },
        whole_numbers: &[],
    })
}

/// The model of `source` and its drafter, which attends to its last `window` positions. Reads the
/// settings of both; the caller refuses the keys that neither reads.
///
/// # Errors
/// What either does not compute, and a checkpoint without such a drafter.
pub fn read_with_drafter(
    source: &mut ConfigReader,
    window: u64,
) -> Result<ProposerInTwo, ModelError> {
    let (c, d) = settings(source, window)?;
    in_two(c, &d).map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
}

/// The drafter's table of angles.
///
/// # Errors
/// As [`read_with_drafter`], and a table that cannot be made.
pub fn drafter_angles(source: &mut ConfigReader, window: u64) -> Result<MadeTable, String> {
    settings(source, window)
        .map_err(|e| format!("config.json: {e:?}"))?
        .1
        .table()
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::graph::{Kind, ModelGraph};
    use coral_plan_schema::ids::NodeIxWire;
    use coral_plan_schema::model::WeightSourceWire;
    use coral_plan_schema::token_step::{PROPOSER_ANGLES as ANGLES, PROPOSER_PREFIX as PREFIX};
    use crate::graph::DeepSeek;
    use coral_plan_schema::token_step::{
        elements, ops, Proposer, ProposerPart, TokenFamily, TokenModel, TokenRule,
    };
    use crate::tests::{reader, LITE};
    use coral_plan_schema::token_step::ProposerSampling;

    const HEAD: &str = include_str!("../../configs/eagle_deepseek_v2_lite.config.json");

    /// The model's `config.json` with the drafter's under its key.
    fn config(drafter: &str) -> ConfigReader {
        reader(&LITE.replacen('{', &format!("{{\"drafter\": {drafter},"), 1))
    }

    /// The two as the plan builder takes them.
    fn read(mut source: ConfigReader) -> Result<(TokenModel, Proposer), ModelError> {
        let read = read_with_drafter(&mut source, 512)?;
        source.finish()?;
        Ok(read.joined().expect("a graph"))
    }

    fn both() -> (TokenModel, Proposer) {
        read(config(HEAD)).expect("the model and its drafter")
    }

    /// The graph without the head's leaves is the model's, node for node, and no step reads one of
    /// them. Planted: a step that reads one is found.
    #[test]
    fn the_model_with_its_head_is_the_model() {
        let (alone, (with, _)) = (DeepSeek.read(reader(LITE)).expect("the model"), both());
        let nodes = alone.graph.nodes.len();
        assert_eq!(with.graph.nodes[..nodes], alone.graph.nodes);
        assert_eq!(with.graph.ops[..alone.graph.ops.len()], alone.graph.ops);
        assert_eq!(
            with.reference.data.graph.nodes[..nodes],
            alone.reference.data.graph.nodes
        );
        assert_eq!(with.reference.data.decode, alone.reference.data.decode);
        assert_eq!(with.region_of[..nodes], alone.region_of);
        assert_eq!(with.region_of.len(), with.graph.nodes.len());
        assert_eq!(with.regions[..alone.regions.len()], alone.regions);
        assert!((nodes..with.graph.nodes.len())
            .all(|n| with.graph.kind(NodeIxWire(n as u64)) == Kind::Weight));
        let reads_behind = |g: &ModelGraph| {
            g.nodes[..nodes]
                .iter()
                .flat_map(|n| &n.inputs)
                .any(|(from, _)| from.0 >= nodes as u64)
        };
        assert!(!reads_behind(&with.graph));
        let mut planted = with.graph;
        let reader = planted.nodes[..nodes]
            .iter_mut()
            .rev()
            .find(|n| !n.inputs.is_empty())
            .expect("a step");
        reader.inputs[0].0 = NodeIxWire(nodes as u64);
        assert!(reads_behind(&planted));
    }

    /// Two leaves are the model's own: the table of the tokens and the output matrix. The others
    /// are the head's ten tensors, 184,819,712 bytes of 16-bit floats, and its angles.
    #[test]
    fn only_the_heads_own_tensors_are_new() {
        let alone = DeepSeek
            .read(reader(LITE))
            .expect("the model")
            .reference
            .data
            .weights;
        let (with, d) = both();
        let all = &with.reference.data.weights;
        assert_eq!(all[..alone.len()], alone);
        let own = &all[alone.len()..];
        assert_eq!(own.len(), 11);
        assert!(own.iter().all(|w| w.dtype == "BF16"
            && w.tensors.len() == 1
            && w.tensors[0].name.starts_with(PREFIX)));
        let bytes = |w: &WeightSourceWire| 2 * elements(&w.tensors[0].shape);
        assert_eq!(
            own.iter()
                .filter(|w| w.tensors[0].name != ANGLES)
                .map(bytes)
                .sum::<u64>(),
            184_819_712
        );
        let shared: Vec<&str> = alone
            .iter()
            .filter(|w| d.parts[1].weights.iter().any(|(_, held)| *held == w.node))
            .map(|w| &w.tensors[0].name[..])
            .collect();
        assert_eq!(shared, ["model.embed_tokens.weight", "lm_head.weight"]);
        // Each leaf of a part has the length of the leaf that holds it.
        for part in &d.parts {
            assert!(part
                .weights
                .iter()
                .all(|(at, held)| part.graph.nodes[at.0 as usize].len
                    == with.graph.nodes[held.0 as usize].len));
        }
    }

    /// The first part keeps two rows of every step and hands the model's row on. The second picks
    /// one token for one row a request, over what both have kept.
    #[test]
    fn the_two_parts_share_one_region() {
        let (with, d) = both();
        let [past, one] = &d.parts[..] else {
            panic!("{} parts", d.parts.len())
        };
        assert_eq!(
            (past.tokens, one.tokens),
            (TokenRule::Every, TokenRule::One)
        );
        assert_eq!(
            (past.pick, Some(past.output_node), past.stored_nodes.len()),
            (None::<ProposerSampling>, past.input_node, 2)
        );
        assert_eq!(one.pick.map(|p| p.vocab), Some(102_400));
        assert_ne!(
            Some(one.output_node),
            one.input_node,
            "a further pass goes on from the head's own row"
        );
        assert_eq!(with.graph.nodes[d.start_node.0 as usize].len, 2048);
        // 16 heads of 128 numbers for the keys and as many for the values, in 16 bits: 8 KiB a
        // token.
        let region = with.regions.len() as u64 - 1;
        assert_eq!(
            (
                with.regions[region as usize].store,
                with.regions[region as usize].cell_bytes
            ),
            (0, 8192)
        );
        let named = |p: &ProposerPart| {
            p.region_by_node
                .iter()
                .flatten()
                .filter(|r| **r == region)
                .count()
        };
        assert_eq!((named(past), named(one)), (2, 3));
        assert!([past, one].iter().all(|p| p
            .region_by_node
            .iter()
            .flatten()
            .all(|r| *r == region)));
        // The part that keeps computes no query, no attention and no logits.
        assert!(past
            .graph
            .ops
            .iter()
            .all(|op| ![ops::ATTENTION, ops::FIRST_LARGEST].contains(&&op.id[..])));
    }

    /// The drafter's table of angles stands beside the model's own table, which is the same as
    /// without.
    #[test]
    fn the_drafter_has_a_table_of_its_own() {
        let source = config(&HEAD.replacen("163840", "64", 1));
        let angles = drafter_angles(&mut source.clone(), 512).expect("a table");
        assert_eq!(
            (angles.name, angles.dtype, &angles.shape[..]),
            (ANGLES, "BF16", &[64, 128][..])
        );
        let models = DeepSeek
            .tables(source.without(PREFIX))
            .expect("the model's");
        assert_eq!(models, DeepSeek.tables(reader(LITE)).expect("the model's"));
        assert_eq!(models[0].name, "rope.inv_freq");
    }

    /// The model's own server refuses the folder with a drafter, by the first key that it does not
    /// read; the one with a drafter refuses a folder without one, a drafter of another width, and a
    /// key that neither reads: here a bias of the query, key and value, which the published code
    /// can have (209-212).
    #[test]
    fn a_folder_that_nobody_reads_whole_is_refused() {
        let unread = |why: Result<(), ModelError>, key: &str| {
            assert!(
                matches!(&why, Err(ModelError::Unread(k)) if k.iter().any(|k| k == key)),
                "{why:?}"
            );
        };
        unread(
            DeepSeek.read(config(HEAD)).map(|_| ()),
            "drafter.hidden_size",
        );
        let biased = HEAD.replacen('{', "{\"qkv_bias\": true,", 1);
        unread(read(config(&biased)).map(|_| ()), "drafter.qkv_bias");
        let without = read(reader(LITE)).map(|_| ());
        assert_eq!(
            without,
            Err(ModelError::Missing("drafter.model_type".into()))
        );
        let other = HEAD.replacen("\"hidden_size\": 2048", "\"hidden_size\": 4096", 1);
        let why = read(config(&other)).map(|_| ());
        assert!(
            matches!(&why, Err(ModelError::Unsupported(k, _)) if k == "drafter.hidden_size"),
            "{why:?}"
        );
    }
}
