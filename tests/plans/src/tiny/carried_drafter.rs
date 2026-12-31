//! **The small model with a kept state and a network that proposes tokens**: the model of
//! [`super::carried`], whose short convolution goes on from the state of the last step, and behind
//! it the network of [`super::drafter`], as Qwen3.6's checkpoint has its own. The network keeps its
//! keys and values in one more region of the store of pages; the state lies in a store of states.
use super::carried::{parts, placement, CHANNELS, TAPS};
use super::drafter::drafted;
use super::StoredTensor;
use crate::checkpoint::one_name;
use coral_cpu_kernels::with_first_rows;
use coral_model_llama31::elements;
use coral_planner_lm::plan::halves::plans_on_one_gpu_with_drafter;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::one_card::StepsKept;
use coral_planner_lm::plan::{BuildError, DrafterSpec, Plans};
use coral_plan_schema::graph::Kind;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::model::WeightSourceWire;
use coral_plan_schema::token_step::{ops, Proposer, RegionWire, TokenModel};
use std::num::NonZeroU64;

/// The model, its network, and the numbers of both.
pub struct Both {
    /// The model, with the network's weights as leaves that no step reads.
    pub model: TokenModel,
    /// The network.
    pub network: Proposer,
    /// The checkpoint: the model's tensors, the convolution's, then the network's own.
    pub stored: Vec<StoredTensor>,
}

/// The model and its network.
///
/// # Errors
/// What the model's reader or a graph refuses.
pub fn both() -> Result<Both, String> {
    let d = drafted()?;
    let (mut model, _, step, norm) = parts(false)?;
    let (mut weights, rows) = (vec![], &mut model.reference.data.weights);
    for (leaf, held) in &d.weights {
        let stored = d
            .reference
            .data
            .weights
            .iter()
            .find(|w| w.node == *held)
            .ok_or("a leaf without a tensor")?;
        let name = one_name(&stored.tensors);
        let there = rows
            .iter()
            .find(|w| one_name(&w.tensors) == name)
            .map(|w| w.node);
        let node = match there {
            Some(node) => node,
            None => {
                let n = elements(&stored.tensors[0].shape);
                let row =
                    model
                        .graph
                        .op_index(ops::WEIGHT, &[rows.len() as u64, n], Kind::Weight)?;
                let node = model.graph.node(row, &[], n)?;
                rows.push(WeightSourceWire {
                    node,
                    ..stored.clone()
                });
                node
            }
        };
        weights.push((*leaf, node));
    }
    let data = &mut model.reference.data;
    data.ops = model.graph.registered_specs();
    data.graph = step
        .graph_data(&model.graph)
        .map_err(|e| format!("{e:?}"))?;
    model.region_of.resize(model.graph.nodes.len(), None);
    // Its layer has the shape of the model's own.
    let region = model.regions.len() as u64;
    model.regions.push(RegionWire {
        has_stated_values: false,
        ..model.regions[0]
    });
    let network = Proposer {
        start_node: norm,
        ..d.proposer_in(region, &weights)
    };
    let numbers = d.tensors()?;
    let values = |name: &str| {
        let theirs = numbers
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.values.clone());
        theirs
            .or_else(|| (name == "conv.weight").then(convolution))
            .ok_or(format!("no numbers for {name}"))
    };
    let mut stored = vec![];
    for w in &model.reference.data.weights {
        let name = one_name(&w.tensors);
        stored.push(StoredTensor {
            values: values(&name)?,
            name,
            node: w.node.0,
        });
    }
    Ok(Both {
        model,
        network,
        stored,
    })
}

/// The convolution's numbers, a row a channel, the oldest input's first: multiples of a 32nd from
/// -1 to 1 by a fixed formula. Its one free number was searched for: with it the greedy tokens of
/// the tests' prompts are many different ones, and each of the first twenty leads the next best by
/// 0.02 at least, far above the kernels' error.
fn convolution() -> Vec<f32> {
    let mixed = |i: u64| ((211 * 7919 + i * 104_729 + 577) * 2_654_435_761 % (1 << 32)) >> 16;
    (0..CHANNELS * (TAPS + 1))
        .map(|i| (mixed(i) % 65) as f32 / 32.0 - 1.0)
        .collect()
}

impl Both {
    /// The plans of the classes that `catalog` lists, with as many passes after each as `behind`
    /// says, for a rule that judges `width` steps of a request at once. A class with so many rows
    /// for each request keeps the state after each. `recurrent_states`: the units of the store of
    /// states, where it keeps more than the records need.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans(
        &self,
        catalog: &KernelCatalogWire,
        passes_after: &[u64],
        width: NonZeroU64,
        recurrent_states: Option<u64>,
    ) -> Result<Plans, BuildError> {
        self.plans_at(
            catalog,
            passes_after,
            width,
            &Placement {
                recurrent_states,
                ..placement()
            },
        )
    }

    /// The same at another place, with more pages.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans_at(
        &self,
        catalog: &KernelCatalogWire,
        passes_after: &[u64],
        width: NonZeroU64,
        at: &Placement,
    ) -> Result<Plans, BuildError> {
        let classes = catalog.batch_buckets.iter().flat_map(|c| &c.buckets);
        let written = classes.map(|c| {
            if c.tokens == c.requests * width.get() {
                c.tokens
            } else {
                c.requests
            }
        });
        let kept = StepsKept {
            width,
            fresh: written.max(),
        };
        // Its passes begin at the first row that the record names, as those of [`super::drafter`]
        // do.
        let of_passes = with_first_rows(catalog.clone());
        // A step whose requests all stand at a page's last place wants no draft token: its rows are
        // written by a plan of the first pass alone.
        let alone: Vec<bool> = passes_after.iter().map(|n| *n > 1).collect();
        let spec = DrafterSpec {
            network: &self.network,
            kernels: &of_passes,
            passes_after,
            alone: &alone,
            keeps_first: &[],
        };
        plans_on_one_gpu_with_drafter(&self.model, catalog, at, kept, spec)
    }
}
