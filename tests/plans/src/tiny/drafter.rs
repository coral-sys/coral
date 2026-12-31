//! **The two-layer model with a small network that proposes tokens**, and the plans of both. The
//! network is one more layer of the model's own shape, with weights of its own: it normalizes the
//! word's row and the row that the model made, sums the two, and goes through the layer, a norm and
//! the model's own head. No published model has it. It has the parts of a real one: a token and a
//! row that stay on the device, a cache of its own, and the model's two big tables.
use super::carried::kernels;
use super::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use super::paged::{CLASSES, PAGES, PAGE_ROWS};
use super::plan::DEVICE;
use super::{config_of, number, StoredTensor};
use crate::checkpoint::one_name;
use crate::llama;
use coral_cpu_kernels::{catalog, slid, with_first_rows, TARGET};
use coral_model_llama31::plans::layer_of;
use coral_model_llama31::{codec_specs, elements, Config, Model, ROPE_TABLE};
use coral_planner_lm::plan::frame::{PoolRegion, PoolUnits};
use coral_planner_lm::plan::{
    build_proposing, BuildError, DrafterSpec, PlanLayout, Plans, Target, PARAMS,
};
use coral_plan_schema::data::{PolicyWire, RegisteredSpecWire};
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::model::{ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::token_step::{ops, slot, Proposer, ProposerPart, TokenRule, TokenStep};
use std::collections::BTreeMap;
use std::num::NonZeroU64;

/// How many tokens a record of the tests proposes for a request.
pub const PASSES: u64 = 3;
/// The input leaf of the network that holds the row it goes on from.
const ROW: u64 = slot::SETTINGS + 1;

/// The model with the network's weights as leaves that no step reads, and the network.
pub struct Drafted {
    /// The model.
    pub model: Model,
    /// Its reference, with the network's weights after its own.
    pub reference: ReferenceModelWire,
    /// The graph of one step of the network.
    pub graph: ModelGraph,
    /// Its leaves and what it gives.
    pub step: TokenStep,
    /// The leaf that holds the row it goes on from.
    pub row: NodeIxWire,
    /// What its next step goes on from.
    pub made: NodeIxWire,
    /// Each of its weight leaves, and the leaf of the model's graph that holds it.
    pub weights: Vec<(NodeIxWire, NodeIxWire)>,
    /// The store for its rows and for those of the model's last layer. `None`: they lie beside the
    /// others, in the store that keeps every page.
    pub apart: Option<Apart>,
}

/// A second store of pages, which gives old pages back: for the rows of the model's last layer,
/// whose attention then sees a window, and for the network's ([`windowed`]).
#[derive(Clone, Copy, Debug)]
pub struct Apart {
    /// How many steps back the last layer reads, its own among them. A page leaves once so many
    /// follow it.
    pub steps: u64,
    /// The pages of the store.
    pub pages: u64,
}

/// [`drafted`] with `apart` as the store of the model's last layer and of its network. The model is
/// another one than [`super::model`]: that layer sees the last `apart.steps` steps alone.
///
/// # Errors
/// What the model's reader or a graph refuses.
pub fn windowed(apart: Apart) -> Result<Drafted, String> {
    let mut d = drafted()?;
    let g = &mut d.model.graph;
    let last = g
        .nodes
        .iter()
        .rposition(|n| g.ops[n.op].id == ops::ATTENTION)
        .ok_or("no attention")?;
    let mut words = g.ops[g.nodes[last].op].attributes.clone();
    (words[4], words[5]) = (2, apart.steps);
    g.nodes[last].op = g.op_index(ops::ATTENTION, &words, Kind::Continuous)?;
    for (_, reach) in g.nodes[last]
        .inputs
        .iter_mut()
        .filter(|(_, r)| r.reads_many_steps())
    {
        *reach = Reach::Last(apart.steps);
    }
    d.reference.data.graph = d.model.graph_data().map_err(|e| format!("{e:?}"))?;
    d.reference.data.ops = d.model.graph.registered_specs();
    d.apart = Some(apart);
    Ok(d)
}

/// The model of [`super::model`] and its network.
///
/// # Errors
/// What the model's reader or a graph refuses.
pub fn drafted() -> Result<Drafted, String> {
    let read = |layers| {
        Config::read(&mut config_of(layers))
            .map_err(|e| format!("{e:?}"))
            .and_then(Model::new)
    };
    let (mut model, one) = (read(2)?, read(1)?);
    let now = |n: NodeIxWire| (n, Reach::Now);
    let mut g = ModelGraph::default();
    let (mut to, mut weights, mut sources) = (vec![], vec![], model.weight_sources());
    // A weight leaf of the network: the model's leaf of that name, or a new one after all of the
    // model's.
    let mut leaf = |g: &mut ModelGraph, name: &str, shape: &[u64]| -> Result<NodeIxWire, String> {
        let there = sources
            .iter()
            .find(|w| one_name(&w.tensors) == name)
            .map(|w| w.node);
        let n = elements(shape);
        let held = match there {
            Some(held) => held,
            None => {
                let row =
                    model
                        .graph
                        .op_index(ops::WEIGHT, &[sources.len() as u64, n], Kind::Weight)?;
                let held = model.graph.node(row, &[], n)?;
                sources.push(WeightSourceWire {
                    node: held,
                    tensors: CheckpointTensorWire::alike(vec![name.to_string()], shape),
                    ..sources[0].clone()
                });
                held
            }
        };
        let row = g.op_index(ops::WEIGHT, &[weights.len() as u64, n], Kind::Weight)?;
        let own = g.node(row, &[], n)?;
        weights.push((own, held));
        Ok(own)
    };
    // The one-layer model's step, with the two norms and the sum after its lookup.
    let stored = one.weight_sources();
    let shared =
        |name: &str| ["model.embed_tokens.weight", "lm_head.weight", ROPE_TABLE].contains(&name);
    let mut row = None;
    for (at, node) in (0..).map(NodeIxWire).zip(&one.graph.nodes) {
        let op = &one.graph.ops[node.op];
        let new = match stored.iter().find(|w| w.node == at) {
            // Each row of this model is one tensor.
            Some(w) if shared(&w.tensors[0].name) => {
                leaf(&mut g, &w.tensors[0].name, &w.tensors[0].shape)?
            }
            Some(w) => leaf(
                &mut g,
                &format!("mtp.{}", w.tensors[0].name),
                &w.tensors[0].shape,
            )?,
            None => {
                let inputs: Vec<_> = node
                    .inputs
                    .iter()
                    .map(|(s, r)| (to[s.0 as usize], *r))
                    .collect();
                let op = g.op_index(&op.id, &op.attributes, op.kind)?;
                g.node(op, &inputs, node.len)?
            }
        };
        to.push(new);
        if at == one.settings {
            let input = g.op_index(ops::INPUT, &[ROW], Kind::ClientInput)?;
            row = Some(g.node(input, &[], one.config.hidden)?);
        }
        if at == one.embed {
            let (h, eps, f) = (one.config.hidden, one.config.eps, one.config.format);
            let normed = [
                ("mtp.word_norm.weight", new),
                ("mtp.row_norm.weight", row.ok_or("no row leaf")?),
            ];
            let mut both = vec![];
            for (name, x) in normed {
                let w = leaf(&mut g, name, &[h])?;
                let norm = g.op_index(ops::RMS_NORM, &[1, h, eps.0, eps.1, f], Kind::Continuous)?;
                both.push(now(g.node(norm, &[now(x), now(w)], h)?));
            }
            let add = g.op_index(ops::ADD, &[h, 2, f], Kind::Continuous)?;
            to[at.0 as usize] = g.node(add, &both, h)?;
        }
    }
    let at = |n: NodeIxWire| to[n.0 as usize];
    g.emitting = one.graph.emitting.iter().map(|n| at(*n)).collect();
    let step = TokenStep {
        token: at(one.token),
        position: at(one.position),
        settings: at(one.settings),
        logits: at(one.logits),
        sample: at(one.sample),
        vocab: one.config.vocab,
    };
    let data = ModelWire {
        graph: model.graph_data().map_err(|e| format!("{e:?}"))?,
        ops: model.graph.registered_specs(),
        decode: vec![RegisteredSpecWire {
            id: ops::SAMPLE_ONE.to_string(),
            attributes: model.sample_one_words(),
        }],
        weights: sources,
        leaves: model.leaf_codecs(),
    };
    let reference = ReferenceModelWire {
        data,
        codecs: codec_specs(&model.config),
    };
    let row = row.ok_or("no row leaf")?;
    Ok(Drafted {
        made: at(one.norm_out),
        model,
        reference,
        graph: g,
        step,
        row,
        weights,
        apart: None,
    })
}

/// The sizes that the steps of `classes` and the passes of `p` behind them run in.
fn sizes_of(p: &Proposer, classes: &[BatchBucketWire]) -> Vec<BatchBucketWire> {
    // A further pass has one row for each request, or a few.
    let few = p.parts.iter().map(|part| match part.tokens {
        TokenRule::Block { tokens, .. } => tokens,
        TokenRule::Every | TokenRule::One => 1,
    });
    let further = few.flat_map(|n| {
        classes.iter().map(move |c| BatchBucketWire {
            requests: c.requests,
            tokens: n * c.requests,
        })
    });
    let mut runs = classes.to_vec();
    for c in further {
        if !runs.contains(&c) {
            runs.push(c);
        }
    }
    runs
}

impl Drafted {
    /// The network as the plan builder takes it. Its cache is the region after the model's layers.
    pub fn proposer(&self) -> Proposer {
        self.proposer_in(self.model.config.layers, &self.weights)
    }

    /// The same with its cache in `region`, and with `weights` as the leaves of a model that has
    /// them at other nodes.
    pub fn proposer_in(&self, region: u64, weights: &[(NodeIxWire, NodeIxWire)]) -> Proposer {
        let first = ProposerPart {
            tokens: TokenRule::Every,
            graph: self.graph.clone(),
            token: Some(self.step.token),
            position: Some(self.step.position),
            pick: Some(self.step.pick()),
            input_node: Some(self.row),
            output_node: self.made,
            stored_nodes: vec![],
            unsplit_nodes: vec![],
            weights: weights.to_vec(),
            region_by_node: self.region_of(region),
        };
        let further = ProposerPart {
            tokens: TokenRule::One,
            ..first.clone()
        };
        Proposer {
            parts: vec![first, further],
            start_node: self.model.norm_out,
        }
    }

    /// The same network in two parts: the first makes the key and value of every row and proposes
    /// nothing, the second is the whole step, for one row a request. For as many draft tokens it
    /// takes a pass more than [`Drafted::proposer`].
    ///
    /// # Errors
    /// What the graph's builder refuses.
    pub fn proposer_in_two(&self) -> Result<Proposer, String> {
        let whole = self.proposer().parts.remove(1);
        let nodes = &whole.graph.nodes;
        let kept: Vec<NodeIxWire> = nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .filter(|(_, r)| r.reads_many_steps())
            .map(|(s, _)| *s)
            .collect();
        // The nodes that lead to what is kept, in their order.
        let mut leads = vec![false; nodes.len()];
        kept.iter().for_each(|n| leads[n.0 as usize] = true);
        for at in (0..leads.len()).rev() {
            if leads[at] {
                nodes[at]
                    .inputs
                    .iter()
                    .for_each(|(s, _)| leads[s.0 as usize] = true);
            }
        }
        let (mut graph, mut to, mut weights) = (ModelGraph::default(), BTreeMap::new(), vec![]);
        for (at, node) in (0..)
            .map(NodeIxWire)
            .zip(nodes)
            .filter(|(at, _)| leads[at.0 as usize])
        {
            let of = &whole.graph.ops[node.op];
            let words = if of.kind == Kind::Weight {
                vec![weights.len() as u64, node.len]
            } else {
                of.attributes.clone()
            };
            let op = graph.op_index(&of.id, &words, of.kind)?;
            let inputs: Vec<_> = node.inputs.iter().map(|(s, r)| (to[s], *r)).collect();
            let new = graph.node(op, &inputs, node.len)?;
            weights.extend(
                whole
                    .weights
                    .iter()
                    .filter(|(own, _)| *own == at)
                    .map(|(_, held)| (new, *held)),
            );
            to.insert(at, new);
        }
        let keeps: Vec<NodeIxWire> = kept.iter().map(|n| to[n]).collect();
        graph.emitting.clone_from(&keeps);
        let mut region_of = vec![None; graph.nodes.len()];
        keeps
            .iter()
            .for_each(|n| region_of[n.0 as usize] = Some(self.model.config.layers));
        let row = to[&self.row];
        let first = ProposerPart {
            tokens: TokenRule::Every,
            token: Some(to[&self.step.token]),
            position: Some(to[&self.step.position]),
            pick: None,
            input_node: Some(row),
            output_node: row,
            unsplit_nodes: vec![],
            graph,
            stored_nodes: keeps,
            weights,
            region_by_node: region_of,
        };
        Ok(Proposer {
            parts: vec![first, whole],
            start_node: self.model.norm_out,
        })
    }

    /// `region` for each node of the network's graph that keeps a value or reads a kept one.
    pub fn region_of(&self, region: u64) -> Vec<Option<u64>> {
        let keeps = self.graph.nodes_read_over_steps();
        let of = |(at, node): (u64, &coral_plan_schema::graph::Node)| {
            let reads = node.inputs.iter().any(|(_, r)| r.reads_many_steps());
            (reads || keeps.contains(&NodeIxWire(at))).then_some(region)
        };
        (0..).zip(&self.graph.nodes).map(of).collect()
    }

    /// The plans of [`super::paged`]'s classes, and behind each one a draft plan of the network `p`
    /// with as many passes as `passes_after` says for it; 0: none.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans(&self, p: &Proposer, passes_after: [u64; 3]) -> Result<Plans, BuildError> {
        self.plans_by(
            &catalog(),
            p,
            (&CLASSES, &passes_after, &[]),
            &[],
            NonZeroU64::MIN,
        )
    }

    /// The same where the first pass only keeps keys and values behind every class, with
    /// `draft_tokens` passes of one row after it, and beside each such plan one of the first pass
    /// alone.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans_that_keep_first(
        &self,
        p: &Proposer,
        draft_tokens: u64,
    ) -> Result<Plans, BuildError> {
        self.plans_keeping(p, &CLASSES, &[draft_tokens; 3], NonZeroU64::MIN)
    }

    /// The same for `classes`, with as many draft tokens after each as `draft_tokens` says, 0 for a
    /// class without a draft plan, and for a rule that judges `width` steps of a request at once.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans_keeping(
        &self,
        p: &Proposer,
        classes: &[BatchBucketWire],
        draft_tokens: &[u64],
        width: NonZeroU64,
    ) -> Result<Plans, BuildError> {
        let drafts: Vec<bool> = draft_tokens.iter().map(|n| *n > 0).collect();
        let passes: Vec<u64> = draft_tokens
            .iter()
            .map(|n| if *n > 0 { n + 1 } else { 0 })
            .collect();
        let kernels = kernels(&sizes_of(p, classes));
        self.plans_by(&kernels, p, (classes, &passes, &drafts), &drafts, width)
    }

    /// The same for `classes`, with as many passes after each as `passes_after` says, and for a
    /// rule that judges `width` steps of a request at once: each step of a row may give an output.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans_of(
        &self,
        p: &Proposer,
        classes: &[BatchBucketWire],
        passes_after: &[u64],
        width: NonZeroU64,
    ) -> Result<Plans, BuildError> {
        self.plans_alone(p, classes, (passes_after, &[]), width)
    }

    /// The same with a second plan, of the first pass alone, after each class that `alone` marks.
    ///
    /// # Errors
    /// What the builder refuses.
    pub fn plans_alone(
        &self,
        p: &Proposer,
        classes: &[BatchBucketWire],
        (passes_after, alone): (&[u64], &[bool]),
        width: NonZeroU64,
    ) -> Result<Plans, BuildError> {
        self.plans_by(
            &kernels(&sizes_of(p, classes)),
            p,
            (classes, passes_after, alone),
            &[],
            width,
        )
    }

    fn plans_by(
        &self,
        catalog: &KernelCatalogWire,
        p: &Proposer,
        (classes, passes_after, alone): (&[BatchBucketWire], &[u64], &[bool]),
        keeps_first: &[bool],
        width: NonZeroU64,
    ) -> Result<Plans, BuildError> {
        let data = self.reference.data.clone();
        let policy = PolicyWire {
            ops: data.ops,
            codecs: self.reference.codecs.clone(),
            decode: data.decode,
            laws: vec![],
            parts: vec![],
        };
        // The network's cache has rows of the model's length, in pages of the same numbers.
        let mut pool = llama::pool(&self.model, PAGE_ROWS, 1);
        let mut pages = vec![(PAGES as i64, PAGES as i64)];
        let mut region = PoolRegion {
            stated: false,
            ..pool.regions[0]
        };
        if let Some(apart) = self.apart {
            for r in pool.regions.last_mut().into_iter().chain([&mut region]) {
                (r.store, r.steps_read) = (1, Some(apart.steps));
                r.units = PoolUnits::Pages(ParamIxWire(PARAMS.len() as u64));
            }
            pages.push((apart.pages as i64, apart.pages as i64));
        }
        pool.regions.push(region);
        let target = Target {
            device_kind: TARGET.to_string(),
            backend: TARGET.to_string(),
            ranks: vec![DEVICE],
            classes: classes.to_vec(),
            pool,
            pages,
            slots: 32,
            width,
            silent_steps: false,
            copy_digest: COPY_DIGEST.to_vec(),
            host_copy_digest: HOST_COPY_DIGEST.to_vec(),
            host_read_digest: HOST_READ_DIGEST.to_vec(),
            host_slice_digest: vec![6; 32],
        };
        let layer = layer_of(&self.model);
        let layout =
            PlanLayout::one_device(&self.model.graph, data.graph, policy, data.leaves, &layer)?;
        // What stands in the network's pages need not be of the request's own text, so its
        // attention begins at the first row that the record names.
        let of_passes = with_first_rows(catalog.clone());
        // The model's own steps name the pages that have left. A pass is told of its places from
        // the first page that is held, so its kernels are those for a store that keeps every page.
        let of_the_model = match self.apart {
            None => catalog.clone(),
            Some(_) => slid(catalog.clone()),
        };
        let guessing = DrafterSpec {
            network: p,
            kernels: &of_passes,
            passes_after,
            alone,
            keeps_first,
        };
        build_proposing(layout, &of_the_model, &target, guessing, &[])
    }

    /// The model's checkpoint, and after it the network's own tensors from the same fixed formula.
    ///
    /// # Errors
    /// What the model's reader refuses.
    pub fn tensors(&self) -> Result<Vec<StoredTensor>, String> {
        let mut all = super::weights().map_err(|e| format!("{e:?}"))?;
        let own = self
            .reference
            .data
            .weights
            .iter()
            .enumerate()
            .skip(all.len());
        all.extend(own.map(|(n, w)| {
            StoredTensor {
                name: one_name(&w.tensors),
                node: w.node.0,
                values: (0..elements(&w.tensors[0].shape))
                    .map(|i| number(n as u64, i, w.tensors[0].name.contains("norm")))
                    .collect(),
            }
        }));
        Ok(all)
    }
}
