//! Builds the plans of a deployment: walks the graph's steps, asks the catalog for the kernel that
//! covers the next ones, and places in the frame what each chosen contract reads and writes. The
//! builder knows no kernel: fusion, copies of a value and the layout of a buffer all come from the
//! entries that the catalog picks.
mod again;
mod all_ranks;
mod arena;
mod asks;
mod adjacent_buffers;
mod copies;
mod error;
mod feed;
pub mod frame;
pub mod halves;
mod draft_tokens;
mod kv;
mod load;
mod made;
mod moves;
mod named;
mod names;
mod once;
mod outlive;
mod own_rows;
mod stores;
mod given;
pub mod one_card;
pub mod one_place;
mod prompts;
mod role;
mod inbox;
mod keeps;
mod projection;
pub mod proposes;
mod room;
mod side_by_side;
mod state_rows;
mod survey;
mod texts;
mod threads;
mod twins;
mod update;
mod uses;
mod walk;
pub mod visit;
pub use load::{host_unit, HostDigests};

pub use error::BuildError;
pub use draft_tokens::check_draft_tokens;
pub use prompts::check_prompts;
pub use proposes::DrafterSpec;
pub use feed::{LAST_PICKS, PREV};
pub use moves::{add_moves, MoveError, MoveParams, TransferDirection};
pub use role::PlanRole;
pub use side_by_side::side_by_side;
pub use survey::{survey, survey_proposing, Survey};
pub use twins::with_twins;
pub use update::{check_runs, run_lengths};
pub use uses::{on_one_gpu, ModelPlans};

use walk::Walk;
use coral_plan_schema::graph::{ModelGraph, Kind};
use coral_plan_schema::halves::{LaidOperator, DeviceOpSplit};
use crate::walk::Item;
use again::Done;
use all_ranks::{Cards, Walked};
use asks::{closest, split_after_copy, max_body_nodes, need_op, one_kernel, ReadSub};
use coral_plan_schema::data::{
    AffineWire, AssertWire, ContractWire, DeploymentWire, DeviceWire, DeviceKindWire, LinearWire,
    TargetWire, ViewWire, EventSrcsWire, GraphWire, NodeIdWire, OperandWire, PlanWire, PolicyWire,
    PortWire, RewriteWire, SrcWire, UnitWire, UseWire,
};
use coral_plan_schema::ids::{
    BufferIxWire, ContractIxWire, NodeIxWire, ParamIxWire, StreamIxWire, UnitIxWire,
};
use coral_plan_schema::model::LeafCodecWire;
use given::Given;
use texts::Texts;
use threads::on_threads;
use coral_plan_schema::declared::ONCE;
use coral_plan_schema::origin::{OriginPlaceWire, DeclarationOriginWire};
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::place::{place, PlaceError, Placed};
use coral_plan_schema::planned::PagedStore;
use coral_plan_schema::select::SelectError;
use coral_plan_schema::kernel::{
    ItemFormWire, KernelBuild, KernelCatalogWire, NeedWire, NeedOpWire, PartNeedWire,
    BatchBucketWire,
};
use copies::{
    block_words, empty_binding, fill_contract, host_read_contract, moved, readback_contract,
    state_copy, word_is_there, upload_contract, Leaf, Upload, HOST,
};
use feed::Feed;
use frame::{
    one_block_layout, BlockMembers, Frame, Home, Homes, Pool, PoolRegion, PoolUnits, RankIx, Table,
};
use std::collections::{BTreeMap, BTreeSet};
use adjacent_buffers::{held_before, byte_after};
use outlive::{
    persistent_tables, bytes_by_input, merge_outliving, outliving, weight_fact, weight_home,
    whole_products, PassedOn, WeightFact, WeightRead,
};
pub use own_rows::OwnRows;
use projection::{own_runs, stretch, DoneBy, Order};
use proposes::{check_handed, no_name, number, Passes, Unrolled};
use room::{too_few, TooFew};
use names::{
    begins_at, first_number, held_nodes, held_targets, one_step_back, reads_back, shows_inputs,
};
use update::KeptTable;
use visit::{fact_buffers, over_at_most_one_param};

/// The frame parameters that every plan has, by role, in the order of `ParamIxWire`: the pages of
/// the first store of pages; the token rows N of the plan invocation; its requests S; its emitting
/// rows, at most [`Target::width`] for each request, on which the head and the sampler run; and the
/// slots, which have one value in every plan: the most requests held at once, the rows of a table
/// that stays on the device. No kernel receives N, S, the emitting rows or the slots. A plan of a
/// graph with a feed edge has one more parameter, [`PREV`]; after it comes one for the pages of
/// each further store of pages. A kernel is told the parameter of its own store as `pages`, so it
/// does not know how many stores there are, and that of a second store that its nodes touch as
/// `pages_2`.
pub const PARAMS: [&str; 5] = ["pages", "rows", "requests", "picks", "slots"];

/// The tables that say something of a token row that is the same for every store of pages: where
/// the group of rows ends that are computed together with it, its request, and its position there.
/// The upload block has one of each, whichever store's unit reads it: a session writes one and
/// refuses a plan with two (`record_open_aux_inputs` of `coral-runtime-table-checks`).
const OF_A_TOKEN: [&str; 3] = ["high", "req", "pos"];

/// Where the plans run and the classes of steps that they serve.
#[derive(Clone, Debug)]
pub struct Target {
    /// The device kind and architecture, for example `hip:gfx90a:64`.
    pub device_kind: String,
    /// The backend's long id, for the device table, for example `hip:gfx90a`.
    pub backend: String,
    /// The device of every rank, in rank order (rows of the device table; row 0 is the host).
    /// Several ranks may lie on one device. The devices are numbered from 1 on, without a gap.
    pub ranks: Vec<u64>,
    /// The row bucket of each class. There is one serving plan for each class.
    pub classes: Vec<BatchBucketWire>,
    /// The layout of what outlives a plan invocation: the KV cache and recurrent states.
    pub pool: Pool,
    /// The pages of each store of pages, as the ranges of the frame's parameters for them, in the
    /// model's order.
    pub pages: Vec<(i64, i64)>,
    /// The most requests a step holds (the engine's slots).
    pub slots: u64,
    /// The most outputs of one request in a plan invocation, by the decode rule. A batch that fits
    /// a class by its requests and steps has room in the pick table.
    pub width: std::num::NonZeroU64,
    /// Whether a plan invocation with one step for each request may hold steps that give no output,
    /// as when a prompt is taken one token at a time. Its class then has a pick table too.
    pub silent_steps: bool,
    /// The backend's copy code digest: the upload unit's launch.
    pub copy_digest: Vec<u8>,
    /// The digest of the host's copy code: the host unit that fills the staging slot from the
    /// inbox.
    pub host_copy_digest: Vec<u8>,
    /// The digest of the host's slice kernel: the host unit of the load plan that cuts a weight
    /// part from the whole weight's image into a staging slot, on several devices. Its launch's
    /// arguments say which part.
    pub host_slice_digest: Vec<u8>,
    /// The digest of the reading host's code: the host unit that reads a read-back output from its
    /// host buffer.
    pub host_read_digest: Vec<u8>,
}

impl Target {
    /// The device of rank `r`.
    fn device(&self, r: u64) -> u64 {
        self.ranks.get(r as usize).copied().unwrap_or(0)
    }

    /// How many devices the ranks lie on. Refused: numbers other than 1 up to that count, since
    /// each is a row of the device table, and the reading host has the row behind them.
    fn devices(&self) -> Result<u64, BuildError> {
        let all: BTreeSet<u64> = self.ranks.iter().copied().collect();
        if all.iter().copied().eq(1..=all.len() as u64) {
            Ok(all.len() as u64)
        } else {
            Err(BuildError::DeviceRows {
                ranks: self.ranks.clone(),
            })
        }
    }

    /// The row of the reading host in the device table: behind the last device.
    fn reading_host(&self) -> u64 {
        self.ranks.iter().copied().max().unwrap_or(0) + 1
    }

    /// The first rank on the device of rank `r`. It has what lies on a device once, whatever number
    /// of ranks is there.
    fn first_beside(&self, r: u64) -> u64 {
        let first = self.ranks.iter().position(|d| *d == self.device(r));
        first.map_or(r, |at| at as u64)
    }

    /// The most ranks that lie on one device.
    fn most_on_a_device(&self) -> u64 {
        let on = |d: &u64| self.ranks.iter().filter(|x| *x == d).count() as u64;
        self.ranks.iter().map(on).max().unwrap_or(0)
    }
}

/// Where a step's input, or its own node, is read from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Src {
    /// This exact graph node.
    Node(NodeIxWire, u64),
    /// The node's copy that the step's rank keeps for later readers. The number is its `sub` until
    /// a unit stored one.
    Copy(NodeIxWire, u64),
}

/// One step of a plan's walk: what to compute, store or gather, on which rank, which part of the
/// node, and where each input comes from. The steps of a one-device plan are the walk's items on
/// rank 0, whole.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WalkStep {
    /// The walk item.
    pub item: Item,
    /// The rank whose stream runs the step. A joint step runs on stream 0, with a launch on every
    /// rank.
    pub rank: u64,
    /// Whether the step spans every rank (a collective).
    pub joint: bool,
    /// Which part of the node.
    pub part: PartNeedWire,
    /// The op spec the kernel computes: the node's own, a part op or a combine.
    pub op: u64,
    /// The graph node that the step makes. A copy is given by its local sub.
    pub node: Src,
    /// The element count of what the step makes: the node's, or that of one part.
    pub len: u64,
    /// The source of each input, in the node's input order.
    pub inputs: Vec<Src>,
    /// The rank computes its own rows alone, or, of a joint step, each rank has or gets its own
    /// ([`OwnRows`]).
    pub by_rows: bool,
}

/// A deployment and what the builder knows about its plans.
pub struct Plans {
    /// The deployment.
    pub deployment: DeploymentWire,
    /// The declaration that each contract of the deployment is an instance of, in the deployment's
    /// order. `None` for a copy, for the host's own work and for a kernel without a declaration.
    pub origins: Vec<Option<DeclarationOriginWire>>,
    /// What the builder knows about each plan beyond its data, in plan order.
    pub plans: Vec<PlanOut>,
    /// The stores of pages, in the order in which the plans' entry facts first name their tables.
    pub stores: Vec<PagedStore>,
    /// For each cache of the plans, in the plan verifier's order, the index of its store in
    /// `stores`.
    pub store_of: Vec<u64>,
    /// The regions of what outlives a plan invocation, by their numbers.
    pub regions: Vec<PoolRegion>,
    /// The regions about whose contents no plan states a value: those of a draft model.
    pub unstated: Vec<u64>,
    /// The homes that the walks looked up or copied plus the places that they compared. A test
    /// checks that this grows with the model, not with its square.
    pub work: u64,
}

/// What the builder knows about one plan: its role, its chosen entries, its frame homes and what a
/// batch may hold.
#[derive(Clone)]
pub struct PlanOut {
    /// What the plan is for.
    pub role: PlanRole,
    /// The entries that the walk chose, in unit order, without the copies, uploads and readbacks. A
    /// unit that runs once in a step for all units that need it
    /// (`coral_plan_schema::kernel::BuiltWire::run_first`) is listed as its entry's id and `.once`.
    pub kernels: Vec<String>,
    /// The frame's buffers by rank and what they hold, for the loader, the runner and the allocator
    /// that write them.
    pub homes: Homes,
    /// Where the host writes each client leaf and each table of a plan invocation: the rank, the
    /// home (`Value`, `Gathered` or `Shared`), the inbox block's buffer, and the first byte there.
    pub staged: Vec<(u64, Home, BufferIxWire, u64)>,
    /// Whether the plan has a pick table, which names the rows that emit. Without one every row
    /// emits.
    pub has_pick_table: bool,
    /// The most draft tokens that a request may have in one plan invocation, after its last
    /// accepted token: as many as its class, the decode rule and the recurrent states that it keeps
    /// allow. [`check_draft_tokens`] checks it.
    pub draft_tokens: u64,
    /// Whether tokens of a request's input may run in the plan ([`check_prompts`]). `false` if a
    /// kernel needs each request's recurrent state of the step before, or if the plan leaves no
    /// state after a row's last step.
    pub takes_prompts: bool,
}

/// Whether the plan of the class `rows` for `t` has a pick table. If there are as many steps as
/// requests and each gives an output, the picks are the rows themselves, so no table names them.
fn has_picks(t: &Target, bucket: BatchBucketWire) -> bool {
    bucket.requests != bucket.tokens || t.silent_steps
}

/// One class's plan with its chosen entries, their copies, the frame's homes, and where the facts
/// about weights and persistent tables are in its entry.
struct OnePlan {
    staged: Vec<(u64, Home, BufferIxWire, u64)>,
    plan: PlanWire,
    chosen: Vec<String>,
    copies: Copies,
    /// The units that span all GPUs, by their index in the plan, with the GPU of each name in their
    /// binding.
    spanning: BTreeMap<usize, Cards>,
    homes: Homes,
    weights: usize,
    /// The facts about weights, each with its rank, node and sub.
    weighed: Vec<WeightFact>,
    carried: usize,
    carried_len: usize,
    /// The members of each upload block, as the build without a layout found them.
    blocks: Vec<(u64, bool, BlockMembers)>,
    /// The contracts of its units, numbered from the first of these until [`OnePlan::behind`]
    /// renumbers them.
    contracts: Vec<ContractWire>,
    /// The declaration of each contract of a kernel, by the contract's index in `contracts`.
    origins: Vec<(usize, DeclarationOriginWire)>,
    /// The persistent tables, each with its rank, home and bytes.
    persistent: Vec<Table>,
    /// The buffers of the weights and the pool's regions, each with all its homes, by weight node,
    /// then by region.
    outlive: Vec<Table>,
    /// The work done on its frame ([`Frame::work`]).
    work: u64,
    /// What it finds and leaves of the values in pages that it reads, of a build without a layout.
    kept_facts: Vec<kv::PassedOn>,
}

/// What the plans of all classes take from the first build of one. The rest of that build ends in
/// its own thread.
struct FirstBuild {
    persistent: Vec<Table>,
    outlive: Vec<Table>,
    blocks: Vec<(u64, bool, BlockMembers)>,
    homes: Homes,
    by_input: Vec<((u64, u64, u64), u64)>,
    reads: Vec<WeightRead>,
    work: u64,
    kept_facts: Vec<kv::PassedOn>,
}

impl FirstBuild {
    fn of(probe: OnePlan) -> FirstBuild {
        FirstBuild {
            persistent: probe.persistent,
            blocks: one_block_layout(probe.blocks),
            homes: probe.homes,
            by_input: probe.weighed.iter().filter_map(bytes_by_input).collect(),
            reads: WeightRead::all(probe.weighed, &probe.outlive),
            outlive: probe.outlive,
            work: probe.work,
            kept_facts: probe.kept_facts,
        }
    }
}

impl OnePlan {
    /// The plan with its contracts appended to `contracts` and renumbered: a walk numbers its own
    /// from 0.
    fn behind(mut self, contracts: &mut Vec<ContractWire>) -> OnePlan {
        let first = contracts.len();
        self.plan
            .units
            .iter_mut()
            .for_each(|u| u.contract.0 += first as u64);
        self.origins.iter_mut().for_each(|(at, _)| *at += first);
        contracts.append(&mut self.contracts);
        self
    }
}

/// One use of a copy. The subs of both nodes are those of their rank's local numbering.
#[derive(Clone, PartialEq, Eq, Debug)]
struct CopyUse {
    /// The node that reads the copy.
    consumer: NodeIdWire,
    /// The consumer's rank, when the consumer is itself a copy.
    consumer_rank: Option<u64>,
    /// Which of the consumer's inputs reads it.
    input: u64,
    /// The copy that is read.
    source: NodeIdWire,
    /// The rank that keeps it.
    source_rank: u64,
}

/// The copies of nodes that the chosen kernels need, in each rank's local numbering.
#[derive(Default, Clone, PartialEq, Eq, Debug)]
struct Copies {
    /// The most local copies that a rank keeps, by the node's base.
    nodes: BTreeMap<u64, u64>,
    /// Every use of a copy.
    uses: Vec<CopyUse>,
    /// The nodes that are one value on all ranks: a kernel's copies of such a node have one name on
    /// every rank.
    one: BTreeSet<u64>,
}

impl Copies {
    /// The global sub of rank `rank`'s local copy `sub` of node `base`: `rank * L + sub`, where L
    /// is the most copies that a rank keeps. A node that is not copied keeps its sub, and so does a
    /// copy of a node that is one value on all ranks.
    fn global(&self, base: u64, sub: u64, rank: u64) -> u64 {
        match self.nodes.get(&base) {
            Some(l) if sub >= 1 && !self.one.contains(&base) => rank * l + sub,
            _ => sub,
        }
    }

    /// These, and behind them the uses that `other` has besides.
    fn with_uses_of(mut self, other: Option<Copies>) -> Copies {
        let key = |u: &CopyUse| {
            let named = |n: &NodeIdWire| (n.base, n.sub);
            (
                (named(&u.consumer), u.consumer_rank, u.input),
                (named(&u.source), u.source_rank),
            )
        };
        let has: BTreeSet<_> = self.uses.iter().map(key).collect();
        let more = other.into_iter().flat_map(|o| o.uses);
        self.uses.extend(more.filter(|u| !has.contains(&key(u))));
        self
    }

    /// Adds the copies and uses of `more`. Refused: a node of which the two keep different numbers
    /// of copies, since that number is part of each copy's name in every plan.
    fn take(&mut self, more: &Copies) -> Result<(), BuildError> {
        if let Some((n, _)) = more
            .nodes
            .iter()
            .find(|(n, v)| self.nodes.get(n).is_some_and(|own| own != *v))
        {
            return Err(BuildError::Rewrite { node: *n });
        }
        self.nodes.extend(&more.nodes);
        self.uses.extend(more.uses.iter().cloned());
        self.one.extend(&more.one);
        Ok(())
    }

    /// The entries of the certificate for the copies of node `base`: which copy each input of each
    /// reader reads. Refused: a copy or a part of a reader (sub 1 and up) of which one input reads
    /// one copy in one place and another in a second, for the certificate has one entry for it, and
    /// every plan is held against that. A reader that is neither has the first copy that is named,
    /// though each of several cards may compute it from its own: the plan check finds that.
    fn uses_of(&self, base: u64) -> Result<Vec<UseWire>, BuildError> {
        let mut uses: Vec<UseWire> = vec![];
        for CopyUse {
            consumer,
            consumer_rank,
            input,
            source,
            source_rank,
        } in self.uses.iter().filter(|u| u.source.base.0 == base)
        {
            let global_sub =
                |node: &NodeIdWire, rank: u64| self.global(node.base.0, node.sub, rank);
            let sub = consumer_rank.map_or(consumer.sub, |rank| global_sub(consumer, rank));
            let consumer = NodeIdWire {
                base: consumer.base,
                sub,
            };
            let copy = global_sub(source, *source_rank) - 1;
            let had = uses.iter().find(|u| {
                (u.consumer.base, u.consumer.sub, u.input) == (consumer.base, sub, *input)
            });
            match had {
                Some(had) if sub >= 1 && had.copy != copy => {
                    return Err(BuildError::TwoCopies {
                        node: base,
                        reader: (consumer.base.0, sub),
                        input: *input,
                        copies: (had.copy, copy),
                    });
                }
                Some(_) => {}
                None => uses.push(UseWire {
                    consumer,
                    input: *input,
                    copy,
                }),
            }
        }
        // The reference graph's own edge needs an entry too, with consumer sub 0, whichever copy it
        // names (`uses_complete` in the core). The entries of the consumer's copies and parts take
        // precedence over it.
        let mut edges: Vec<UseWire> = vec![];
        for u in &uses {
            let seen = |v: &UseWire| {
                v.consumer.base == u.consumer.base && v.consumer.sub == 0 && v.input == u.input
            };
            if !uses.iter().chain(&edges).any(seen) {
                edges.push(UseWire {
                    consumer: NodeIdWire {
                        base: u.consumer.base,
                        sub: 0,
                    },
                    input: u.input,
                    copy: u.copy,
                });
            }
        }
        uses.extend(edges);
        // The core reads the uses in (consumer base, consumer sub, input) order.
        uses.sort_by_key(|u| (u.consumer.base.0, u.consumer.sub, u.input));
        Ok(uses)
    }
}

/// What a plan builder is given about the model: its graph and plan data, the walk's steps, each
/// node's rewrite before copies (all identity on one device, partitions for the split nodes on
/// several) and each node's region (for the layout of the pool).
pub struct PlanLayout<'a> {
    /// The graph the builder walks.
    pub graph: &'a ModelGraph,
    /// The graph as plan data: the reference model graph.
    pub reference_graph: GraphWire,
    /// The model's operator rows, followed by those that a split added.
    pub policy: PolicyWire,
    /// The number formats of the model's client inputs and outputs, in which a kernel must read and
    /// write them.
    pub leaves: Vec<LeafCodecWire>,
    /// The steps of the walk.
    pub steps: Vec<WalkStep>,
    /// Each node's rewrite before copies. The copies that the chosen kernels name become
    /// `Replicate` rewrites.
    pub cert: Vec<RewriteWire>,
    /// The region of the values that a node keeps or reads: its layer, if each layer has one.
    /// `None`: no region.
    pub layer_of: &'a (dyn Fn(NodeIxWire) -> Option<u64> + Sync),
    /// The number format of each weight in the checkpoint, by its index in the policy's list, in
    /// which the host reads it to make the bytes of a part. A weight that is not listed is in the
    /// format in which the plans read it.
    pub weight_file_formats: BTreeMap<u64, u64>,
    /// The operators that lay weights out anew, which the host computes at the load.
    pub laid: Vec<LaidOperator>,
    /// The nodes that each rank computes for its own rows alone, in which steps.
    pub own_rows: OwnRows,
    /// Whether the devices work on whole arrays and have no graphs
    /// ([`halves::Parallelism::on_whole_arrays`]).
    pub whole_arrays: bool,
    /// The items of the walk in the order in which its steps were made, where the ranks share one
    /// device: a later rank may do there what the first one does not. Else empty.
    pub order: Vec<Item>,
}

impl<'a> PlanLayout<'a> {
    /// The layout of a one-device plan: every walk item on rank 0, whole, and each node with the
    /// identity rewrite. Refused: what [`halves::Split::steps`] refuses, which is nothing for a
    /// graph without a split.
    pub fn one_device(
        graph: &'a ModelGraph,
        g1: GraphWire,
        policy: PolicyWire,
        leaves: Vec<LeafCodecWire>,
        layer_of: &'a (dyn Fn(NodeIxWire) -> Option<u64> + Sync),
    ) -> Result<PlanLayout<'a>, BuildError> {
        let steps = halves::Split::none()
            .steps(graph)
            .map_err(BuildError::NoSplit)?;
        let cert = g1.nodes.iter().map(|_| RewriteWire::Identity).collect();
        Ok(PlanLayout {
            own_rows: crate::plan::OwnRows::default(),
            whole_arrays: false,
            order: vec![],
            graph,
            reference_graph: g1,
            policy,
            leaves,
            steps,
            cert,
            layer_of,
            weight_file_formats: BTreeMap::new(),
            laid: vec![],
        })
    }
}

/// Builds one plan per class of `t` from `layout` and the kernels of `catalog`.
pub fn build(
    layout: PlanLayout<'_>,
    catalog: &KernelCatalogWire,
    t: &Target,
) -> Result<Plans, BuildError> {
    build_all(layout, catalog, t, None, &[])
}

/// A plan in addition to those of the model's classes, with kernels of its own.
#[derive(Clone, Copy)]
pub struct ExtraPlan<'a> {
    /// The steps of the walk. Their nodes are in the layout's graph.
    pub steps: &'a [WalkStep],
    /// The kernels for these steps.
    pub kernels: &'a KernelCatalogWire,
    /// The class of its plan invocations.
    pub rows: BatchBucketWire,
    /// What its plan invocations do.
    pub does: Beside,
}

/// What a plan invocation of an [`ExtraPlan`] does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Beside {
    /// It computes the value of an auxiliary input of a request, by the steps of a stage of their
    /// own. These read no token and give the host nothing. The plan's last parameter names the unit
    /// of the store for it.
    Makes,
    /// It runs the model's own steps, some of which use such a value.
    Uses,
    /// It runs the model's own steps and nothing else, so it is a serving plan like those of the
    /// model's classes. It may have the same size as one of them: whoever submits a batch chooses
    /// between the two.
    Serves,
}

/// As [`build`], followed by the plans of `beside`, in order. Each of these passes on what the
/// model's plans find at an execution's start and it does not touch, and the model's plans pass on
/// the weights that only they read.
pub fn build_with_extra_plans(
    layout: PlanLayout<'_>,
    catalog: &KernelCatalogWire,
    t: &Target,
    beside: &[ExtraPlan<'_>],
) -> Result<Plans, BuildError> {
    build_all(layout, catalog, t, None, beside)
}

/// As [`build`], followed by a draft plan for each class for which `g` asks for one. Refused in
/// addition to what [`build`] refuses: a draft model that does not fit the model, and a plan that
/// writes over the row that the model hands to the draft model. On several devices the draft model
/// is cut by the lines `how`, as the model is: each device takes the row that the model left there,
/// and the first one makes the draft tokens.
pub fn build_proposing(
    layout: PlanLayout<'_>,
    catalog: &KernelCatalogWire,
    t: &Target,
    g: DrafterSpec<'_>,
    how: &[DeviceOpSplit],
) -> Result<Plans, BuildError> {
    let marks = [g.alone, g.keeps_first]
        .iter()
        .all(|m| m.is_empty() || m.len() == t.classes.len());
    if g.passes_after.len() != t.classes.len() || g.passes_after.iter().all(|n| *n == 0) || !marks {
        return Err(BuildError::Proposer(
            "no pass, or not one number a class".into(),
        ));
    }
    build_all(layout, catalog, t, Some((g, how)), &[])
}

fn build_all(
    layout: PlanLayout<'_>,
    catalog: &KernelCatalogWire,
    t: &Target,
    drafter: Option<(DrafterSpec<'_>, &[DeviceOpSplit])>,
    beside: &[ExtraPlan<'_>],
) -> Result<Plans, BuildError> {
    let PlanLayout {
        graph,
        reference_graph: g1,
        policy,
        leaves,
        steps,
        cert,
        layer_of,
        weight_file_formats,
        laid,
        own_rows,
        whole_arrays,
        order,
    } = layout;
    let on_devices = t.devices()?;
    let outputs = g1
        .stages
        .iter()
        .flat_map(|s| s.outputs.iter().copied())
        .collect();
    let how = drafter.map_or(&[][..], |(_, how)| how);
    let drafter = drafter.map(|(g, _)| g);
    let from = drafter.map(|g| g.network.start_node);
    let cards = t.ranks.len() as u64;
    // Which copy of that node each device keeps is known once the kernels are chosen.
    let mut hands = from.map(|n| (n, vec![0; t.ranks.len()]));
    // The value of an auxiliary input counts as one even if no step here reads it. A draft model
    // reads none.
    let made = beside
        .iter()
        .filter(|b| b.does == Beside::Makes)
        .flat_map(|b| made::results(graph, b.steps));
    let aux_inputs: BTreeSet<u64> = graph.aux_inputs().iter().map(|n| n.0).chain(made).collect();
    let none = BTreeSet::new();
    let whole_rows = OwnRows::default();
    let texts = Texts::default();
    let mut walk = Walk {
        graph,
        feeds: graph.feeds(),
        outputs,
        policy: &policy,
        leaves: &leaves,
        catalog,
        texts: &texts,
        t,
        steps: &steps,
        layer_of,
        each: vec![1; t.classes.len()],
        hands: hands.clone(),
        passes: None,
        makes: false,
        aux_inputs: &aux_inputs,
        own_rows: &own_rows,
        whole_arrays,
        order: &order,
        passed: vec![],
        others: 0,
    };
    let mut unrolled: Vec<(usize, Unrolled)> = vec![];
    let kernels = drafter.map_or(catalog, |g| g.kernels);
    for g in drafter.iter() {
        let networks = proposes::Forms::of(g.network, g.keeps_first)?;
        let alone = g.alone.iter().map(|a| u64::from(*a)).enumerate();
        for (class, passes) in g
            .passes_after
            .iter()
            .copied()
            .enumerate()
            .chain(alone)
            .filter(|(_, passes)| *passes > 0)
        {
            // The parameters that count the rows of a block come after those that every plan has.
            let first_block = feed::pages_param(graph, t.pages.len().max(1) as u64);
            let across = proposes::Across {
                how,
                cards,
                steps: &steps,
            };
            unrolled.push((
                class,
                Unrolled::new(
                    graph,
                    &policy,
                    &leaves,
                    networks.behind(class),
                    passes,
                    first_block,
                    across,
                )?,
            ));
        }
    }
    let blocks = unrolled
        .iter()
        .map(|(_, u)| u.passes.blocks().count() as u64)
        .max()
        .unwrap_or(0);
    let others = blocks.max(u64::from(beside.iter().any(|b| b.does == Beside::Makes)));
    walk.others = others;
    let regions: Vec<_> = unrolled
        .iter()
        .map(|(_, u)| move |n: NodeIxWire| u.region(n, layer_of))
        .collect();
    // The walk of the draft model for each class that has one.
    let mut drafter: Vec<(usize, Walk<'_>)> = unrolled
        .iter()
        .zip(&regions)
        .map(|((class, u), region)| {
            let walk = Walk {
                graph: &u.graph,
                feeds: u.graph.feeds(),
                outputs: vec![],
                policy: &u.policy,
                leaves: &u.leaves,
                catalog: kernels,
                texts: &texts,
                t,
                steps: &u.steps,
                layer_of: region,
                each: vec![1; t.classes.len()],
                hands: hands.clone(),
                passes: Some(&u.passes),
                makes: false,
                aux_inputs: &none,
                own_rows: &whole_rows,
                whole_arrays,
                order: &[],
                passed: vec![],
                others,
            };
            (*class, walk)
        })
        .collect();
    // The operators that fewer passes add are the first of those that more passes add.
    let longest = unrolled
        .iter()
        .map(|(_, u)| u)
        .max_by_key(|u| u.policy.ops.len());
    let further = longest.map(|u| u.further_ops(policy.ops.len()));
    let mut contracts = vec![];
    let mut origins = BTreeMap::new();
    let mut plans = vec![];
    let mut spanning = vec![];
    let mut out = vec![];
    let mut copies: Option<Copies> = None;
    let mut first: Option<(usize, usize, usize)> = None;
    // The first build of each class finds its upload blocks and its persistent tables. Every plan,
    // the load and update plans included, then numbers the tables of all classes first, in (rank,
    // home) order, so that a carried integer fact names the same buffer ids in each plan (`carried`
    // in the core compares such facts word for word).
    let mut probes = vec![];
    // The weights that each plan reads.
    let mut reads: Vec<Vec<WeightRead>> = vec![];
    let mut kept: BTreeMap<(u64, Home), u64> = BTreeMap::new();
    let mut outlive: Vec<Table> = vec![];
    let mut by_input: BTreeMap<(u64, u64, u64), u64> = BTreeMap::new();
    let mut work = 0;
    let mut passed: Vec<kv::PassedOn> = vec![];
    let mut learn = |build: FirstBuild| -> Result<(), BuildError> {
        for of in build.kept_facts {
            if !passed.iter().any(|p| p.key == of.key) {
                passed.push(of);
            }
        }
        for (r, h, n) in &build.persistent {
            let at = kept.entry((*r, h[0].0.clone())).or_insert(0);
            *at = (*at).max(*n);
        }
        outlive = merge_outliving(std::mem::take(&mut outlive), build.outlive)?;
        probes.push(build.blocks);
        by_input.extend(build.by_input);
        reads.push(build.reads);
        work += build.work;
        Ok(())
    };
    let classes: Vec<(usize, BatchBucketWire)> = t.classes.iter().copied().enumerate().collect();
    let built = on_threads(&classes, |(class, rows)| {
        let (probe, each) = walk.probed(*class, *rows)?;
        Ok((FirstBuild::of(probe), each))
    })?;
    for (class, (build, each)) in built.into_iter().enumerate() {
        walk.each[class] = each;
        if let Some((n, copies)) = &mut hands {
            *copies = proposes::handed(&build.homes, *n, cards).ok_or(BuildError::HandedToken {
                plan: class,
                unit: None,
            })?;
        }
        learn(build)?;
    }
    drafter
        .iter_mut()
        .for_each(|(_, walk)| walk.hands.clone_from(&hands));
    let probe = |(class, walk): &(usize, Walk<'_>)| {
        let probe = walk.plan(*class, t.classes[*class], None, &[], &[])?;
        Ok(FirstBuild::of(probe))
    };
    on_threads(&drafter, probe)?
        .into_iter()
        .try_for_each(&mut learn)?;
    let of_beside: Vec<Target> = beside
        .iter()
        .map(|b| Target {
            classes: vec![b.rows],
            ..t.clone()
        })
        .collect();
    let mut walks: Vec<(PlanRole, Walk<'_>)> = beside
        .iter()
        .zip(&of_beside)
        .map(|(b, t)| {
            let (role, outputs) = match b.does {
                Beside::Makes => (PlanRole::Value(b.rows), vec![]),
                Beside::Uses => (PlanRole::Using(b.rows), walk.outputs.clone()),
                Beside::Serves => (PlanRole::Serving(b.rows), walk.outputs.clone()),
            };
            let walk = Walk {
                graph,
                feeds: graph.feeds(),
                outputs,
                policy: &policy,
                leaves: &leaves,
                catalog: b.kernels,
                texts: &texts,
                t,
                steps: b.steps,
                layer_of,
                each: vec![1],
                hands: None,
                passes: None,
                makes: b.does == Beside::Makes,
                aux_inputs: &aux_inputs,
                own_rows: &own_rows,
                whole_arrays,
                order: &order,
                passed: vec![],
                others,
            };
            (role, walk)
        })
        .collect();
    let probe = |(role, w): &(PlanRole, Walk<'_>)| {
        let (probe, each) = match role {
            // A second plan of a size takes the same batches as the first one.
            PlanRole::Serving(_) => w.probed(0, w.t.classes[0])?,
            _ => (w.plan(0, w.t.classes[0], None, &[], &[])?, w.each[0]),
        };
        Ok((FirstBuild::of(probe), each))
    };
    let probed = on_threads(&walks, probe)?;
    for ((_, w), (build, each)) in walks.iter_mut().zip(probed) {
        w.each[0] = each;
        learn(build)?;
    }
    for w in [&mut walk]
        .into_iter()
        .chain(walks.iter_mut().map(|(_, w)| w))
    {
        w.passed.clone_from(&passed);
    }
    // The persistent tables, then the weights and the pool's regions: every buffer that outlives a
    // plan invocation.
    let mut tables: Vec<Table> = kept
        .into_iter()
        .map(|((r, h), n)| (r, vec![(h, 0)], n))
        .collect();
    tables.extend(whole_products(outlive, &by_input)?);
    // The draft plans are built first, though listed last: each serving plan passes on weights that
    // only they read.
    let mut proposing = vec![];
    let mut held = PassedOn::default();
    let laid_out: Vec<_> = drafter.iter().zip(&probes[t.classes.len()..]).collect();
    let made = on_threads(&laid_out, |((class, walk), blocks)| {
        walk.plan(*class, t.classes[*class], Some(blocks), &tables, &[])
    })?;
    for ((class, walk), made) in drafter.iter().zip(made) {
        let (bucket, made) = (t.classes[*class], made.behind(&mut contracts));
        for w in &made.weighed {
            held.add(w);
        }
        work += made.work;
        proposing.push((bucket, made, walk.passes));
    }
    // Every plan passes on the weights that another one reads: those of the plans of `beside`,
    // which are listed after the model's, and those of the classes, whose plans may not all read
    // the same weights in the same order. The first builds have read them, each in its own buffers;
    // here they lie in those that every plan numbers first.
    let frame = Frame::with_tables(t.pool.clone(), &tables, &[]);
    let (of_classes, others) = reads.split_at(t.classes.len());
    let of_beside = &others[drafter.len()..];
    for read in of_beside.iter().chain(of_classes).flatten() {
        held.add(&read.in_frame(&frame)?);
    }
    let of_walks: Vec<_> = walks
        .iter()
        .zip(&probes[probes.len() - walks.len()..])
        .collect();
    let mut read_by_all: Vec<WeightFact> = vec![];
    let made = on_threads(&classes, |(class, rows)| {
        walk.plan(*class, *rows, Some(&probes[*class]), &tables, held.facts())
    })?;
    for (bucket, one) in t.classes.iter().zip(made) {
        let one = one.behind(&mut contracts);
        if read_by_all.is_empty() {
            read_by_all.clone_from(&one.weighed);
        }
        let OnePlan {
            plan,
            chosen,
            copies: c,
            homes: home,
            staged,
            weights,
            carried,
            carried_len,
            work: n,
            ..
        } = one;
        spanning.push(one.spanning);
        origins.extend(one.origins);
        work += n;
        first.get_or_insert((weights, carried, carried_len));
        if let Some(prev) = &copies {
            if let Some((n, _)) = prev.nodes.iter().find(|(n, v)| c.nodes.get(n) != Some(v)) {
                return Err(BuildError::Rewrite { node: *n });
            }
            if let Some((n, _)) = c.nodes.iter().find(|(n, _)| !prev.nodes.contains_key(n)) {
                return Err(BuildError::Rewrite { node: *n });
            }
        }
        // Not every plan names every copy: where the cards share a step's rows, all rows are of the
        // first card's copy.
        copies = Some(c.with_uses_of(copies.take()));
        let draft_tokens = draft_tokens::max_draft_tokens(&plan, *bucket, t.width.get());
        let prompts = prompts::takes_prompts(&plan, &contracts);
        plans.push(plan);
        out.push(PlanOut {
            role: PlanRole::Serving(*bucket),
            kernels: chosen,
            homes: home,
            staged,
            has_pick_table: has_picks(t, *bucket),
            draft_tokens,
            takes_prompts: prompts,
        });
    }
    let mut own = vec![];
    let made = on_threads(&of_walks, |((_, w), blocks)| {
        w.plan(0, w.t.classes[0], Some(blocks), &tables, &read_by_all)
    })?;
    for ((role, w), one) in walks.iter().zip(made) {
        let one = one.behind(&mut contracts);
        work += one.work;
        if let Some(copies) = &mut copies {
            copies.take(&one.copies)?;
        }
        let draft_tokens = match role {
            PlanRole::Serving(bucket) => {
                draft_tokens::max_draft_tokens(&one.plan, *bucket, t.width.get())
            }
            _ => 0,
        };
        own.push((
            role.clone(),
            has_picks(w.t, w.t.classes[0]) && !w.makes,
            draft_tokens,
            one,
        ));
    }
    // From the model's serving plans alone: the plans of `beside` use pages of the same stores.
    let mut stores = stores::paged_stores(&plans, &out, t, &tables)?;
    let copies = copies.unwrap_or_default();
    // Number every copy that a binding names: rank r's local copy j of a node is r * L + j.
    for (plan, o) in plans.iter_mut().zip(&out) {
        // A value that a GPU keeps whole for later steps is its own copy, which facts about it
        // name. The buffer says where.
        let homes = load::by_buffer(&o.homes);
        for fact in plan.entry.iter_mut().chain(&mut plan.exit) {
            let AssertWire::Stores { view, target } = fact else {
                continue;
            };
            let home = visit::view_cells(view)
                .first()
                .and_then(|b| homes.get(&b.0));
            if let Some((rank, _)) = home {
                target.node.sub = copies.global(target.node.base.0, target.node.sub, *rank);
            }
        }
    }
    let of_beside = own
        .iter_mut()
        .map(|(_, _, _, one)| (&mut one.plan, &one.spanning));
    for (plan, spanning) in plans.iter_mut().zip(&spanning).chain(of_beside) {
        for (at, u) in plan.units.iter_mut().enumerate() {
            let (alone, cards) = (u.stream.0, spanning.get(&at));
            let b = &mut u.binding;
            let number = |n: &mut NodeIdWire, of: Option<&Vec<u64>>, i: usize| {
                let rank = of.and_then(|of| of.get(i)).copied().unwrap_or(alone);
                n.sub = copies.global(n.base.0, n.sub, rank);
            };
            for (i, n) in b.body_nodes.iter_mut().enumerate() {
                number(n, cards.map(|c| &c.body), i);
            }
            for (i, t) in b.inputs.iter_mut().enumerate() {
                number(&mut t.node, cards.map(|c| &c.inputs), i);
            }
            for (i, t) in b.outputs.iter_mut().enumerate() {
                number(&mut t.node, cards.map(|c| &c.outputs), i);
            }
        }
    }
    // The load plan, after the serving plans: the entry of each of these asks for the same weights
    // and tables.
    if let (Some(serving), Some((weights, carried, carried_len))) = (plans.first(), first) {
        let s = load::Serving {
            plan: serving,
            params: walk.further_param() as usize,
            homes: load::by_buffer(&out[0].homes),
            weights,
            carried,
            carried_len,
            tables: &tables,
            ops: &policy.ops,
            by_load: load::made_at_the_load(graph),
            weight_file_formats: &weight_file_formats,
            laid: &laid,
            layouts: &catalog.weight_relayouts,
            asked: (&policy, &leaves),
        };
        // Kernel numbers are per plan. Here 0 is the driver's copy, 1 the host's copy (of a whole
        // weight or a table), 2 the host's slice (of a weight part, on several devices), 3 the
        // host's kernel that makes bytes, and 4 the one that cuts codes with their scales.
        let kernels = contracts.len();
        let loaded = load::load_plan(&s, t, (0, 1, [1, 2, 3, 4]), &mut contracts)?;
        origins.extend(loaded.origins);
        // The update plans of each persistent table, one for each length of a run.
        let carried_facts = load::carried_tables(&s);
        let mut roles: Vec<String> = carried_facts.iter().map(|(r, _, _, _)| r.clone()).collect();
        roles.sort();
        roles.dedup();
        let mut updates = vec![];
        for role in roles {
            let of_role = || carried_facts.iter().filter(|(r, _, _, _)| *r == role);
            let facts: Vec<(u64, AssertWire)> =
                of_role().map(|(_, r, _, f)| (*r, f.clone())).collect();
            let sizes: Vec<(u64, u64)> = of_role().map(|(_, r, bytes, _)| (*r, *bytes)).collect();
            let home = Home::Shared(role.clone());
            let buffers: Vec<BufferIxWire> = out[0]
                .homes
                .iter()
                .filter(|(_, h, _)| *h == home)
                .map(|(_, _, b)| *b)
                .collect();
            let kept = KeptTable::read((&role, &sizes), facts, &buffers, &contracts[..kernels])?;
            for rows in run_lengths(kept.rows) {
                let (plan, homes) =
                    update::update_plan(&kept, rows, &s, t, (0, 1), &mut contracts)?;
                updates.push((
                    PlanRole::Update {
                        table: role.clone(),
                        rows,
                    },
                    plan,
                    homes,
                ));
            }
        }
        plans.push(loaded.plan);
        out.push(PlanOut {
            role: PlanRole::Load,
            kernels: loaded.stores,
            homes: loaded.homes,
            staged: vec![],
            has_pick_table: false,
            draft_tokens: 0,
            takes_prompts: false,
        });
        for (role, plan, homes) in updates {
            plans.push(plan);
            out.push(PlanOut {
                role,
                kernels: vec![],
                homes,
                staged: vec![],
                has_pick_table: false,
                draft_tokens: 0,
                takes_prompts: false,
            });
        }
        check_runs(&plans, &contracts, &out)?;
        let carried = plans[0].entry[carried..carried + carried_len].to_vec();
        for (
            role,
            picks,
            draft_tokens,
            OnePlan {
                mut plan,
                chosen,
                homes,
                staged,
                origins: of,
                ..
            },
        ) in own
        {
            origins.extend(of);
            let prompts =
                !matches!(role, PlanRole::Value(_)) && prompts::takes_prompts(&plan, &contracts);
            // The tables that stay on the device are passed on unchanged, including those that the
            // plan itself reads.
            for fact in carried
                .iter()
                .filter(|f| !plan.entry.contains(f))
                .collect::<Vec<_>>()
            {
                plan.exit_srcs.push(SrcWire::Entry(plan.entry.len() as u64));
                plan.entry.push(fact.clone());
                plan.exit.push(fact.clone());
            }
            plans.push(plan);
            out.push(PlanOut {
                takes_prompts: prompts,
                role,
                kernels: chosen,
                homes,
                staged,
                has_pick_table: picks,
                draft_tokens,
            });
        }
        for (rows, made, passes) in proposing {
            if let Some(passes) = passes {
                let (plan, o, of) =
                    proposes::finished(made, (rows, passes), &mut contracts, &t.ranks, &carried);
                origins.extend(of);
                plans.push(plan);
                out.push(o);
            }
        }
        if let Some((from, copies)) = &hands {
            check_handed(&plans, &contracts, &out, (*from, copies))?;
        }
    }
    // Of every plan, since one of `beside` may keep a value in these stores that the model's
    // serving plans never read.
    let store_of = stores::store_of_caches(&plans, &out, &stores);
    let ranks = t.ranks.len() as u64;
    let mut cert = cert;
    // The contracts of the draft model's kernels, which are kept with their values, name its
    // operators too. The rows of these operators come after the model's, and no node of the graph
    // has one.
    let (mut policy, mut g1) = (policy, g1);
    if let Some((ops, kinds)) = further {
        policy.ops.extend(ops);
        g1.kinds.extend(kinds);
    }
    for (base, l) in &copies.nodes {
        let Some(r) = cert.get_mut(*base as usize) else {
            return Err(BuildError::Rewrite { node: *base });
        };
        if !matches!(r, RewriteWire::Identity) {
            return Err(BuildError::Rewrite { node: *base });
        }
        let uses = copies.uses_of(*base)?;
        let each = if copies.one.contains(base) { 1 } else { ranks };
        *r = RewriteWire::Replicate {
            copies: each * l,
            uses,
        };
    }
    let mut devices = vec![DeviceWire {
        node: 0,
        kind: DeviceKindWire::Host,
        ordinal: 0,
    }];
    devices.extend((0..on_devices).map(|ordinal| DeviceWire {
        node: 0,
        kind: DeviceKindWire::Device {
            backend: t.backend.clone(),
        },
        ordinal,
    }));
    // The reading host: a second row for the same machine, where the read-back outputs are stored
    // and read.
    devices.push(DeviceWire {
        node: 0,
        kind: DeviceKindWire::Host,
        ordinal: 1,
    });
    // Each plan's hints are searched in that plan and the contracts alone.
    let hints = on_threads(&plans, |p| Ok::<_, BuildError>(pieces(p, &contracts)))?;
    for (p, hints) in plans.iter_mut().zip(hints) {
        p.hints = hints;
    }
    stores::set_aside(&mut stores, &plans, &out, &contracts, t);
    let origins = (0..contracts.len()).map(|at| origins.remove(&at)).collect();
    Ok(Plans {
        origins,
        deployment: DeploymentWire {
            policy,
            devices,
            reference_graph: g1,
            cert,
            contracts,
            plans,
        },
        plans: out,
        stores,
        store_of,
        regions: t.pool.regions.clone(),
        unstated: (0..)
            .zip(&t.pool.regions)
            .filter(|(_, r)| !r.stated)
            .map(|(region, _)| region)
            .collect(),
        work,
    })
}

/// `of` with each of its buffers at its place in the frame; `places` has one place for each buffer
/// of the contract. `alone`: the contract is the one that runs once in a step ([`ONCE`]).
fn origin_at(of: &DeclarationOriginWire, places: &[Placed], alone: bool) -> DeclarationOriginWire {
    let name = if alone {
        format!("{}{ONCE}", of.name)
    } else {
        of.name.clone()
    };
    let place = |of: &OriginPlaceWire| {
        let p = &places[of.buffer.0 as usize];
        OriginPlaceWire {
            buffer: p.buffer,
            offset: p.offset.clone(),
        }
    };
    DeclarationOriginWire {
        name,
        places: of.places.iter().map(place).collect(),
        ..of.clone()
    }
}

#[cfg(test)]
mod tests;
