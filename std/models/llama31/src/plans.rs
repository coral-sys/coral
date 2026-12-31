//! Llama 3.1 in the form in which the plan builder takes any model ([`TokenModel`]): what each of
//! its layers keeps of a token, and which nodes belong to a layer.
use super::Model;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{PromptForm, RegionWire, StoreWire, TokenModel};

/// The layer that a node belongs to, which is also the number of its region.
pub fn layer_of(m: &Model) -> impl Fn(NodeIxWire) -> Option<u64> + '_ {
    // The nodes of the layers follow one another, layer by layer.
    move |n| {
        let l = m.layers.partition_point(|l| l.sum_ffn.0 < n.0);
        m.layers
            .get(l)
            .filter(|x| x.norm_in.0 <= n.0)
            .map(|_| l as u64)
    }
}

/// How a prompt goes in: in pieces of many tokens.
const PROMPT: PromptForm = PromptForm::Pieces;

impl Model {
    /// What a layer keeps of each token, one region per layer: the keys of its heads, then their
    /// values, in the model's format. The size does not depend on the number of layers, so kernels
    /// built for the full model serve a model cut to fewer.
    pub fn regions(&self) -> Vec<RegionWire> {
        let c = &self.config;
        let element = if c.format == 0 { 2 } else { 4 };
        let layer = RegionWire {
            store: 0,
            cell_bytes: 2 * c.kv_heads * c.head_dim() * element,
            has_stated_values: true,
        };
        vec![layer; c.layers as usize]
    }

    /// The model as a plan builder takes it, with `reference` as its reference model.
    pub fn token_model(&self, reference: ReferenceModelWire) -> TokenModel {
        let layer_of = layer_of(self);
        TokenModel {
            // One store of pages: a later step reads the rows of all of them.
            stores: vec![StoreWire {
                cells: None,
                steps_read: None,
                in_place: false,
            }],
            regions: self.regions(),
            region_of: (0..self.graph.nodes.len() as u64)
                .map(|n| layer_of(NodeIxWire(n)))
                .collect(),
            graph: self.graph.clone(),
            reference,
            max_context_tokens: self.config.max_context_tokens,
            prompt: PROMPT,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::eight_b;

    /// The bytes of a page of 16 rows in each layer.
    fn pages(m: &Model) -> Vec<u64> {
        m.regions().iter().map(|r| 16 * r.cell_bytes).collect()
    }

    #[test]
    fn a_cut_model_keeps_the_full_models_page() {
        let mut m = eight_b();
        m.config.layers = 2;
        assert_eq!(pages(&m), [65_536; 2]);
    }

    #[test]
    fn the_8b_pool_matches_the_served_layout() {
        // 16 rows a page: 64 KiB for each page and layer, K then V of 32 KiB each; 21,056 pages of
        // 32 layers are 44,157,632,512 B.
        let p = pages(&eight_b());
        assert_eq!(p, [65_536; 32]);
        assert_eq!(
            p.iter().map(|bytes| bytes * 21_056).sum::<u64>(),
            44_157_632_512
        );
    }
}
