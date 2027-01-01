//! **The model with its drafter, in the form that a server with speculative decoding takes**: the
//! graph of the model, followed by the nodes that give the drafter's first row and by the drafter's
//! own tensors (`mtp.*`) as further weight leaves, and beside it the drafter's parts
//! ([`crate::graph::drafter`]).
//!
//! **The model itself is unchanged.** Its nodes are the same, they come before everything that is
//! added, and none of them reads an added node. No token that a client gets is computed from an
//! added node.
//!
//! **Where the drafter's rows are stored**: in three regions, one for each of its layers, of the
//! store that the model's own rows for the window are in, which gives old pages back. The part that
//! keeps the rows of the model's tokens and the part that runs a block of draft tokens write to the
//! same positions, and the attention of the block reads the last `window` of them before the block.
//! That is one position farther back than a step of the model reads, and still in a page that is
//! there: a page leaves once `window` positions follow its last one.
use crate::config::DeepSeek4Config;
use crate::graph::drafter::{DraftBlock, DraftChain, DrafterConfig, Keep, Start};
use crate::graph::{rows_of, DeepSeek4, DeepSeek4Model, KeptParts, NamedLeaf};
use crate::{kept_bytes, window_store};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, Proposer, ProposerPart, RegionWire, TokenRule, TokenModel};
use std::num::NonZeroU64;

fn refused(why: String) -> ModelError {
    ModelError::Unsupported(why, ConfigValue::Null)
}

/// The nodes of the model's graph that hold `leaves`. A leaf whose tensors the graph already has
/// gives that node; any other gives a new node at the end of the graph.
fn held(model: &mut TokenModel, leaves: Vec<NamedLeaf>) -> Result<Vec<NodeIxWire>, String> {
    let mut nodes = vec![];
    for leaf in leaves {
        let rows = &mut model.reference.data.weights;
        let node = match rows.iter().find(|w| w.tensors == leaf.tensors) {
            Some(w) => w.node,
            None => {
                let words = [rows.len() as u64, leaf.numbers()];
                let row = model.graph.op_index(ops::WEIGHT, &words, Kind::Weight)?;
                let node = model.graph.node(row, &[], leaf.numbers())?;
                rows.extend(rows_of(vec![leaf], &[node]));
                node
            }
        };
        nodes.push(node);
    }
    Ok(nodes)
}

/// The region of each node of a part. `layers` has, for each layer, the nodes whose values it keeps
/// and those that read them; layer `l` has region `first + l`.
fn regions<'a>(
    graph: &ModelGraph,
    first: u64,
    layers: impl Iterator<Item = &'a [NodeIxWire]>,
) -> Vec<Option<u64>> {
    let mut all = vec![None; graph.nodes.len()];
    for (l, nodes) in (first..).zip(layers) {
        nodes.iter().for_each(|n| all[n.0 as usize] = Some(l));
    }
    all
}

impl DeepSeek4 {
    /// The model of `source` and its drafter.
    ///
    /// # Errors
    /// What the model refuses, a checkpoint without such a drafter, and a key that neither of the
    /// two reads or that occurs twice.
    ///
    /// `each`: the draft tokens of a block in place of the checkpoint's own number. The weights are
    /// the same.
    pub fn read_with_drafter(
        &self,
        source: &ConfigReader,
        each: Option<NonZeroU64>,
    ) -> Result<(TokenModel, Proposer), ModelError> {
        // Every key is read, by the model or by the drafter.
        let mut source = source.clone();
        let c = self.config(&mut source)?;
        let mut d = DrafterConfig::read(&mut source, &c)?;
        d.each = each.map_or(d.each, NonZeroU64::get);
        source.finish()?;
        with_drafter(c, &d).map_err(refused)
    }
}

/// The model `c` with the drafter `d`.
fn with_drafter(c: DeepSeek4Config, d: &DrafterConfig) -> Result<(TokenModel, Proposer), String> {
    let (keep, block, chain) = (
        Keep::new(&c)?,
        DraftBlock::new(&c, d)?,
        DraftChain::new(&c, d)?,
    );
    let mut m = DeepSeek4Model::new(c.clone())?;
    let step = m.step;
    let start = Start::append_start(&mut m, d)?;
    let mut model = m.token_model()?;
    model
        .reference
        .data
        .weights
        .extend(rows_of(Start::tensors(&c, d), &start.weights));

    let first = model.regions.len() as u64;
    let len = |n: NodeIxWire| keep.graph.nodes[n.0 as usize].len;
    let of = |parts: KeptParts| RegionWire {
        store: window_store(c.reads),
        cell_bytes: kept_bytes(c.format, parts.map(len)),
        has_stated_values: false,
    };
    model.regions.extend(keep.kept.map(of));
    let kept: Vec<Vec<NodeIxWire>> = keep.kept.iter().map(|parts| parts.to_vec()).collect();
    let read: Vec<Vec<NodeIxWire>> = block
        .layers
        .iter()
        .map(|l| {
            l.attention
                .kept
                .iter()
                .copied()
                .chain([l.attention.attention])
                .collect()
        })
        .collect();

    let mut weights =
        |own: Vec<NodeIxWire>, leaves| -> Result<Vec<(NodeIxWire, NodeIxWire)>, String> {
            Ok(own.into_iter().zip(held(&mut model, leaves)?).collect())
        };
    let past = ProposerPart {
        tokens: TokenRule::Every,
        weights: weights(keep.weights, Keep::tensors(&c))?,
        region_by_node: regions(&keep.graph, first, kept.iter().map(Vec::as_slice)),
        graph: keep.graph,
        token: None,
        position: Some(keep.position),
        pick: None,
        input_node: Some(keep.row),
        output_node: keep.row,
        stored_nodes: kept.concat(),
        unsplit_nodes: vec![],
    };
    let drafted = ProposerPart {
        tokens: TokenRule::Block {
            tokens: d.each,
            token: u32::try_from(d.filler).map_err(|e| format!("{}: {e}", d.filler))?,
        },
        weights: weights(block.weights, DraftBlock::tensors(&c))?,
        region_by_node: regions(&block.graph, first, read.iter().map(Vec::as_slice)),
        graph: block.graph,
        token: Some(block.token),
        position: Some(block.position),
        pick: None,
        input_node: None,
        output_node: block.logits,
        stored_nodes: vec![],
        unsplit_nodes: vec![],
    };
    // The part that runs again for each further draft token. Each GPU has its small table whole and
    // computes its product whole, so all GPUs pick the same token without communication.
    let one = ProposerPart {
        tokens: TokenRule::One,
        weights: weights(chain.weights, DraftChain::tensors(&c, d))?,
        region_by_node: vec![None; chain.graph.nodes.len()],
        graph: chain.graph,
        token: Some(chain.step.token),
        position: Some(chain.step.position),
        pick: Some(chain.step.pick()),
        input_node: Some(chain.row),
        output_node: chain.row,
        stored_nodes: vec![],
        unsplit_nodes: vec![chain.more],
    };

    let data = &mut model.reference.data;
    data.ops = model.graph.registered_specs();
    data.graph = step
        .graph_data(&model.graph)
        .map_err(|e| format!("{e:?}"))?;
    model.region_of.resize(model.graph.nodes.len(), None);
    Ok((
        model,
        Proposer {
            parts: vec![past, drafted, one],
            start_node: start.row,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::drafter::LAYERS;
    use crate::{WindowReads, WINDOW_STORE};
    use coral_plan_schema::read_config::read_config;
    use coral_plan_schema::token_step::TokenFamily;

    const FLASH: &[u8] = include_bytes!("../../configs/deepseek_v4_flash.config.json");

    /// As the DeepSeek-V4 application reads the model: with stores that give old pages back.
    const SERVED: DeepSeek4 = DeepSeek4 {
        longest: None,
        max_request_tokens: None,
        reads: WindowReads::LastSteps,
        chips: None,
        floats: false,
    };

    /// A key that neither the model nor its drafter reads is refused by name, and so is a key that
    /// occurs twice, as by the server without a drafter.
    #[test]
    fn a_key_that_nobody_reads_is_refused() {
        let whole = std::str::from_utf8(FLASH).expect("text");
        let refused = |more: &str| {
            let source = read_config(whole.replacen('{', &format!("{{{more},"), 1).as_bytes())
                .expect("config.json");
            SERVED
                .read_with_drafter(&source, None)
                .map(|_| ())
                .expect_err(more)
        };
        assert_eq!(
            refused("\"rope_mscale\": 2"),
            ModelError::Unread(vec!["rope_mscale".into()])
        );
        // A key twice in one object is refused as `config.json` is parsed. Here it occurs once
        // inside its object and once at the top level under its full name.
        assert_eq!(
            refused("\"rope_scaling.factor\": 16"),
            ModelError::Twice(vec!["rope_scaling.factor".into()])
        );
    }

    /// The nodes before the added ones are the model's, node for node, and read no added node. The
    /// parts name leaves that the model holds, of the same length, and keep their rows in three
    /// regions of the store of the window's rows, or of the only store where nothing leaves.
    #[test]
    fn the_model_with_its_drafter_is_the_model() {
        let source = read_config(FLASH).expect("config.json");
        let alone = SERVED.read(source.clone()).expect("the model");
        let (with, network) = SERVED
            .read_with_drafter(&source, None)
            .expect("the model and its drafter");
        let nodes = alone.graph.nodes.len();
        assert_eq!(with.graph.nodes[..nodes], alone.graph.nodes);
        assert_eq!(with.region_of[..nodes], alone.region_of);
        assert_eq!(with.region_of.len(), with.graph.nodes.len());
        let leaves = alone.reference.data.weights.len();
        assert_eq!(
            with.reference.data.weights[..leaves],
            alone.reference.data.weights
        );
        assert_eq!(with.reference.data.decode, alone.reference.data.decode);
        // The drafter's experts have only scales that their operator can compute with, as the
        // model's have.
        let scales = with.reference.data.weights[leaves..]
            .iter()
            .filter(|w| w.dtype == "F8_E8M0");
        let of = |w: &coral_plan_schema::model::WeightSourceWire| {
            (w.codec.id.clone(), w.codec.attributes.clone())
        };
        assert!(scales.clone().count() >= 2 * LAYERS);
        assert!(scales
            .clone()
            .all(|w| of(w) == ("coral/u8-within".to_string(), vec![118, 129])));
        assert!((nodes as u64..with.graph.nodes.len() as u64).contains(&network.start_node.0));
        assert_eq!(with.graph.nodes[network.start_node.0 as usize].len, 4096);

        assert_eq!(with.regions[..alone.regions.len()], alone.regions);
        let own: Vec<_> = with.regions[alone.regions.len()..]
            .iter()
            .map(|r| (r.store, r.cell_bytes))
            .collect();
        let bytes = 448 + 7 + 1 + 2 * 64;
        assert_eq!(own, [(WINDOW_STORE, bytes); LAYERS]);
        let all = DeepSeek4 {
            reads: WindowReads::AllSteps,
            ..SERVED
        };
        let (whole, _) = all.read_with_drafter(&source, None).expect("one store");
        assert!(whole.regions.iter().all(|r| r.store == 0));

        let [past, block, chain] = &network.parts[..] else {
            panic!("{} parts", network.parts.len())
        };
        assert_eq!(
            (past.tokens, chain.tokens),
            (TokenRule::Every, TokenRule::One)
        );
        assert_eq!(
            block.tokens,
            TokenRule::Block {
                tokens: 5,
                token: 128_799
            }
        );
        assert_eq!(past.stored_nodes.len(), 3 * LAYERS);
        for part in &network.parts {
            for (leaf, held) in &part.weights {
                assert_eq!(with.graph.kind(*held), Kind::Weight);
                assert_eq!(
                    part.graph.nodes[leaf.0 as usize].len,
                    with.graph.nodes[held.0 as usize].len
                );
            }
            assert_eq!(part.region_by_node.len(), part.graph.nodes.len());
        }
        // Both parts name the same three regions, and the embedding table and the head are the
        // model's own leaves.
        let named = |p: &ProposerPart| {
            p.region_by_node
                .iter()
                .flatten()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
        };
        assert_eq!(
            (named(past), named(block)),
            (
                named(block),
                (0..3).map(|l| alone.regions.len() as u64 + l).collect()
            )
        );
        assert!(
            block
                .weights
                .iter()
                .filter(|(_, held)| (held.0 as usize) < nodes)
                .count()
                >= 3
        );
    }
}
