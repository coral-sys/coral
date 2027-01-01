//! **The plans of a small draft model, which proposes the tokens after the next one**
//! ([`Proposer`], the drafter). Its draft tokens are judged later, and nothing is claimed of what
//! they mean. So such a plan states which bytes its launches touch and no value (`without_values`).
//! The plan verifier treats it as a plan that only proposes, and refuses one that writes where
//! another plan finds a value.
//!
//! **One plan invocation makes all draft tokens of a batch.** Its units are the network's parts,
//! one pass after the other (`Unrolled`), each with the rows that its [rule](TokenRule) says:
//!
//! - The first pass ([`TokenRule::Every`]) runs over all rows of the model's plan invocation before
//!   it. Each has the row that the model left there and the token after it, which the host gives.
//!   So the network's own cache has every position. A request's draft token comes from the row that
//!   the pick table names.
//!   Or it proposes nothing and hands the model's row on, gathered at those rows.
//! - A block ([`TokenRule::Block`]) has a few rows for each request, at the positions after its
//!   last token. A parameter of its own counts them.
//! - Each further pass ([`TokenRule::One`]) has one row for each request. It takes the draft token
//!   and the row of the pass before it, on the GPU.
//!
//! **The model's row** is the one value that such a plan invocation finds from another plan
//! invocation. It lies in an allocation of its own, which has the same number in every plan and
//! which the model's own unit is the last to write ([`check_handed`]). The model's next plan
//! invocation writes it again. Whoever submits the plan invocations must see to it that none of the
//! model's runs in between: no plan can state that.
//!
//! **Weights.** The network's weights are leaves of the model's graph; a weight that both have is
//! one leaf. So the load plan loads them, and every serving plan passes them on.
use super::copies::empty_binding;
use super::frame::{Home, TILE_ALIGN};
use super::halves::{made_part, reads_part, split_part};
use super::projection::DoneBy;
use super::{has_picks, visit, BuildError, OnePlan, PlanOut, PlanRole, Src, Walk, WalkStep};
use crate::walk::{order, Item};
use coral_plan_schema::data::{
    AffineWire, AssertWire, ContractWire, LaunchWire, LinearWire, OpKindWire, PlanWire, PolicyWire,
    RegisteredSpecWire, SrcWire, TargetWire,
};
use coral_plan_schema::experts::SLICE;
use coral_plan_schema::graph::{Kind, ModelGraph, Node, RegisteredOp, Reach};
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::{KernelCatalogWire, PartNeedWire, BatchBucketWire};
use coral_plan_schema::model::LeafCodecWire;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_plan_schema::token_step::{ops, PassLayout, Proposer, ProposerPart, TokenRule};
use std::collections::BTreeMap;

/// The rows of one part of a plan's walk.
#[derive(Clone, Copy, Debug)]
pub(super) struct PartSize {
    /// The most requests and rows.
    pub(super) bucket: BatchBucketWire,
    /// A pick table names the rows that emit.
    pub(super) picks: bool,
    /// The parameters that count the rows and the emitting rows, which are one parameter where
    /// every row emits. `None`: those that every plan has for them. The requests are counted as in
    /// the first part, since a request keeps its row of the block table.
    pub(super) counts: Option<[ParamIxWire; 2]>,
}

impl PartSize {
    /// The parameters `all`, by role, as a kernel of this part is told them.
    pub(super) fn params(&self, mut all: Vec<(String, ParamIxWire)>) -> Vec<(String, ParamIxWire)> {
        if let Some([rows, picks]) = self.counts {
            all.retain(|(role, _)| role != super::PREV);
            all.push((super::PREV.to_string(), picks));
            for (role, p) in &mut all {
                match role.as_str() {
                    "rows" => *p = rows,
                    "picks" => *p = picks,
                    _ => {}
                }
            }
        }
        all
    }
}

/// The passes, whose nodes come after the model's in the graph.
#[derive(Clone, Debug)]
pub(super) struct Passes {
    /// The first node of each.
    first: Vec<u64>,
    /// The rule for the rows of each.
    rules: Vec<TokenRule>,
    /// The draft token of each pass that gives one.
    draft_tokens: Vec<Option<NodeIxWire>>,
    /// How far each looks back ([`looks_back`]).
    reach: Vec<Option<u64>>,
    /// How far ahead the row of each is ([`PassLayout::ahead`]).
    ahead: Vec<u64>,
    /// The leaves of each that the host fills: the token, the position and the settings.
    leaves: Vec<[Option<NodeIxWire>; 3]>,
    /// The nodes that read a row of a block, each in a pass with one row for each request. They run
    /// over the block's rows, and the pass's own rows are the picks among them.
    of_block: Vec<NodeIxWire>,
    /// The parameter that counts the rows of the first block. Each further block has the next one.
    first_block: ParamIxWire,
}

/// How many positions of a request the rows of `g` look back over at most, as in
/// [`PassLayout::reach`]: the largest window among its reads, or all if one of them has none.
fn looks_back(g: &ModelGraph) -> Option<u64> {
    let reads = g
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .map(|(_, r)| *r)
        .filter(|r| r.reads_many_steps());
    let window = |r| if let Reach::Last(n) = r { n } else { 0 };
    reads
        .map(window)
        .reduce(|a, b| if a == 0 || b == 0 { 0 } else { a.max(b) })
}

impl Passes {
    /// The pass that node `n` belongs to. `None`: the node is the model's.
    pub(super) fn of(&self, n: NodeIxWire) -> Option<usize> {
        self.first.partition_point(|f| *f <= n.0).checked_sub(1)
    }

    /// The rows of the pass of node `n` in a plan invocation of class `class`. A pass with one row
    /// for each request has a row for each draft token of the first pass.
    pub(super) fn rows(&self, n: NodeIxWire, class: BatchBucketWire) -> PartSize {
        let picks = class.requests != class.tokens;
        let Some(k) = self.of(n) else {
            return PartSize {
                bucket: class,
                picks,
                counts: None,
            };
        };
        // The blocks up to this pass, each with its parameter.
        let last = self.blocks_of(k + 1).last();
        let own = ParamIxWire(if picks { 3 } else { 1 });
        let of_block = |(count, rows): (ParamIxWire, u64), picked: Option<ParamIxWire>| PartSize {
            bucket: BatchBucketWire {
                requests: class.requests,
                tokens: class.requests.saturating_mul(rows),
            },
            picks: picked.is_some(),
            counts: Some([count, picked.unwrap_or(count)]),
        };
        match (self.rules[k], last) {
            (TokenRule::Block { .. }, Some(block)) => of_block(block, None),
            (TokenRule::One, Some(block)) if self.of_block.contains(&n) => {
                of_block(block, Some(own))
            }
            (TokenRule::One, _) => PartSize {
                bucket: BatchBucketWire {
                    requests: class.requests,
                    tokens: class.requests,
                },
                picks: false,
                counts: Some([own; 2]),
            },
            _ => PartSize {
                bucket: class,
                picks,
                counts: None,
            },
        }
    }

    /// For each block, the parameter that counts its rows, and the number of rows for each request.
    pub(super) fn blocks(&self) -> impl Iterator<Item = (ParamIxWire, u64)> + '_ {
        self.blocks_of(self.rules.len())
    }

    /// The same for the blocks among the first `passes` passes.
    fn blocks_of(&self, passes: usize) -> impl Iterator<Item = (ParamIxWire, u64)> + '_ {
        let rows = self.rules[..passes].iter().filter_map(|r| match r {
            TokenRule::Block { tokens, .. } => Some(*tokens),
            _ => None,
        });
        (self.first_block.0..).map(ParamIxWire).zip(rows)
    }

    /// The first draft token of a plan invocation. `None`: it gives none, and the host reads
    /// nothing.
    pub(super) fn first_draft_token(&self) -> Option<NodeIxWire> {
        self.draft_tokens.iter().flatten().next().copied()
    }

    /// What each pass takes from the host and gives back in a plan invocation of class `class`. The
    /// draft tokens of each pass are whole tiles, one pass after the other.
    pub(super) fn words(&self, class: BatchBucketWire) -> Vec<PassLayout> {
        let mut first = 0;
        let tiles = draft_token_bytes(class).div_ceil(TILE_ALIGN) * TILE_ALIGN;
        let of = |k: usize| {
            let draft_tokens = self.draft_tokens[k].map(|_| first);
            first += draft_tokens.map_or(0, |_| tiles);
            let [token, place, settings] = self.leaves[k].map(|n| n.map(|n| n.0));
            PassLayout {
                tokens: self.rules[k],
                token,
                place,
                settings,
                proposed_tokens: draft_tokens,
                reach: self.reach[k],
                ahead: self.ahead[k],
            }
        };
        (0..self.rules.len()).map(of).collect()
    }

    /// The size in bytes of the draft tokens of each pass that gives some.
    pub(super) fn bytes(&self, class: BatchBucketWire) -> Vec<(Home, u64)> {
        self.draft_tokens
            .iter()
            .flatten()
            .map(|n| (Home::Value(n.0, 0), draft_token_bytes(class)))
            .collect()
    }
}

/// The size in bytes of one pass's draft tokens: 64-bit words, one for each request of the class.
fn draft_token_bytes(class: BatchBucketWire) -> u64 {
    8 * class.requests
}

fn refused(why: &str) -> BuildError {
    BuildError::Proposer(why.to_string())
}

/// The length of node `n` of `g`. `None`: there is no such node.
fn len_of(g: &ModelGraph, n: NodeIxWire) -> Option<u64> {
    g.nodes.get(n.0 as usize).map(|n| n.len)
}

/// Checks that every node which `p` names is in its own graph. What the host fills must be an input
/// leaf other than the row that the part continues from. What the part keeps for a later part must
/// be a value that it computes, named once, and not one that its own graph keeps. No node may be
/// made by a load step: the model's load step makes what the devices hold of the network's weights.
fn names_its_own(p: &ProposerPart) -> Result<(), BuildError> {
    let nodes = p.graph.nodes.len();
    if p.region_by_node.len() != nodes {
        return Err(refused("not one region a node"));
    }
    let there = |n: &NodeIxWire| (n.0 as usize) < nodes;
    let leaf = |n: &NodeIxWire| {
        there(n) && p.graph.kind(*n) == Kind::ClientInput && Some(*n) != p.input_node
    };
    let named = p
        .stored_nodes
        .iter()
        .chain(&p.graph.emitting)
        .chain([&p.output_node])
        .chain(&p.input_node);
    if !p.filled().iter().flatten().all(leaf)
        || !named
            .chain(p.pick.iter().map(|x| &x.proposed_token))
            .all(there)
    {
        return Err(refused(
            "its token, place or settings is no leaf that the host fills, or a node is not there",
        ));
    }
    if p.stored_nodes
        .iter()
        .any(|n| p.region_by_node[n.0 as usize].is_none())
    {
        return Err(refused("what it keeps for a later part has no region"));
    }
    let (own, computed) = (p.graph.nodes_read_over_steps(), p.graph.computed());
    let once = |(at, n): (usize, &NodeIxWire)| {
        computed.contains(n) && !own.contains(n) && !p.stored_nodes[..at].contains(n)
    };
    if !p.stored_nodes.iter().enumerate().all(once) {
        return Err(refused(
            "what it keeps for a later part is no value that it computes and has kept nowhere else",
        ));
    }
    if !p.graph.loaded.is_empty() {
        return Err(refused(
            "a node of it is made by a load step, and a network has none of its own",
        ));
    }
    Ok(())
}

/// Whether only some rows of the part go on to its emitting nodes: of all rows of the plan
/// invocation before, those after which a draft token is wanted.
fn picks_tokens(p: &ProposerPart) -> bool {
    p.tokens == TokenRule::Every && p.pick.is_some()
}

/// A draft model that runs after a model's plan invocations, as the plans of both need it.
#[derive(Clone, Copy)]
pub struct DrafterSpec<'a> {
    /// What the model's crate says about the draft model.
    pub network: &'a Proposer,
    /// The kernels of its passes. The first pass has the sizes of the class that it follows; a
    /// further pass has one row for each request.
    pub kernels: &'a KernelCatalogWire,
    /// For each class of the model's plans, how many passes run after its plan invocations. 0: the
    /// class has no draft plan.
    pub passes_after: &'a [u64],
    /// The classes that have a second draft plan, of the first pass alone. It is for a batch for
    /// which no draft token is wanted, such as one of prompts that continue in the next batch. One
    /// flag for each class, or none at all.
    pub alone: &'a [bool],
    /// The classes behind which the first pass only keeps keys and values (`Forms`). `passes_after`
    /// counts it, though it gives no draft token. One flag for each class, or none at all.
    pub keeps_first: &'a [bool],
}

/// A draft model as the passes behind one class run it.
#[derive(Clone, Copy)]
pub(super) struct Form<'a> {
    network: &'a Proposer,
    /// The pass behind the first computes rows whose keys and values the first one has stored, at
    /// those rows' own positions: it reads them and stores none. No shape of a network says that:
    /// one whose first part only keeps may as well store a further row in the next.
    ///
    /// So its rows must be stored as they would be made here. A page's last row is not, in a
    /// network that needs the token after a row: it is stored with a placeholder for that token. No
    /// draft token may be asked for behind such a row, which is the scheduler's rule
    /// (`Drafter::needs_next_token`).
    only_reads: bool,
}

/// A draft model in the form that each class of the model's plans has behind it.
pub(super) struct Forms<'a> {
    network: &'a Proposer,
    /// The form whose first pass only keeps, if some class has it.
    keeping: Option<Proposer>,
    /// The classes that have that form.
    keeps_first: &'a [bool],
}

impl<'a> Forms<'a> {
    /// `keeps_first`: one flag for each class, or none at all. Refused: what [`keeping_first`]
    /// refuses, if a class asks for that form.
    pub(super) fn of(network: &'a Proposer, keeps_first: &'a [bool]) -> Result<Self, BuildError> {
        let asked = keeps_first.contains(&true);
        let keeping = asked.then(|| keeping_first(network)).transpose()?;
        Ok(Forms {
            network,
            keeping,
            keeps_first,
        })
    }

    /// The form behind class `class`.
    pub(super) fn behind(&self, class: usize) -> Form<'_> {
        match &self.keeping {
            Some(p) if self.keeps_first.get(class) == Some(&true) => Form {
                network: p,
                only_reads: true,
            },
            _ => Form {
                network: self.network,
                only_reads: false,
            },
        }
    }
}

/// **The network `p` in the form for a batch of which few rows get draft tokens**, such as one with
/// prompts. Of the rows that its first part makes, later passes read the keys and values alone, but
/// for the rows that the draft tokens continue from. So the first part ends where it has made
/// those, for every row, and gives no draft token. What it was given is handed on, and the part
/// with one row for each request makes every draft token. The first pass of that part computes a
/// row that has its keys and values already: it reads them and stores none ([`Form::only_reads`]),
/// so what the first part made stays as it is and counts for later batches.
///
/// The first part is cut where the walk of its graph has its last store ([`order`]). Refused: a
/// network whose first part keeps nothing of its own, or whose further parts are no passes of one
/// row.
fn keeping_first(p: &Proposer) -> Result<Proposer, BuildError> {
    let [first, further] = &p.parts[..] else {
        return Err(refused(
            "a first part and one of one row, or its first part cannot only keep",
        ));
    };
    let walk = order(&first.graph);
    let last = walk.iter().rposition(|i| matches!(i, Item::Store(_)));
    let (Some(last), Some(row)) = (last, first.input_node) else {
        return Err(refused(
            "its first part keeps nothing of its own or goes on from no row, so it cannot only keep",
        ));
    };
    if !picks_tokens(first) || !first.stored_nodes.is_empty() || further.tokens != TokenRule::One {
        return Err(refused(
            "its first part gives no draft token, or the next has other rows than one a request",
        ));
    }
    let keeps: Vec<NodeIxWire> = walk
        .iter()
        .filter_map(|i| match i {
            Item::Store(n) => Some(*n),
            _ => None,
        })
        .collect();
    // Everything from the first node behind the last store on is computed for the row's own sake.
    let end = walk[last + 1..]
        .iter()
        .map(|i| i.node().0 as usize)
        .min()
        .unwrap_or(first.graph.nodes.len());
    let mut part = ProposerPart {
        pick: None,
        output_node: row,
        stored_nodes: keeps,
        ..first.clone()
    };
    part.graph.nodes.truncate(end);
    part.graph.emitting.clear();
    part.region_by_node.truncate(end);
    part.weights.retain(|(own, _)| (own.0 as usize) < end);
    Ok(Proposer {
        parts: vec![part, further.clone()],
        start_node: p.start_node,
    })
}

/// Whether the part proposes nothing for the rows of the plan invocation before, and another part
/// goes on from some of them: the row that it hands on is then gathered after it.
fn hands_rows_on(p: &ProposerPart) -> bool {
    p.tokens == TokenRule::Every && p.pick.is_none()
}

/// Whether the node returns its input unchanged.
fn whole_slice(g: &ModelGraph, n: &Node) -> bool {
    g.ops[n.op].id == SLICE && g.ops[n.op].attributes == [1, n.len, 0, n.len]
}

/// The parts that a plan invocation of `passes` passes runs, where the model's row has `handed`
/// numbers: each part once, and the last one again for the rest. Refused: see [`Unrolled::new`].
fn run_of(
    p: &Proposer,
    passes: u64,
    mut handed: Option<u64>,
) -> Result<Vec<&ProposerPart>, BuildError> {
    let last = p.parts.last().ok_or_else(|| refused("it has no part"))?;
    p.parts.iter().try_for_each(names_its_own)?;
    let run: Vec<&ProposerPart> = p
        .parts
        .iter()
        .chain(std::iter::repeat(last))
        .take(passes as usize)
        .collect();
    if run
        .iter()
        .enumerate()
        .any(|(k, part)| (part.tokens == TokenRule::Every) != (k == 0))
    {
        return Err(refused(
            "its first part, and no other, has every row of the record before it",
        ));
    }
    for (k, part) in run.iter().enumerate() {
        if let TokenRule::Block { tokens, .. } = part.tokens {
            if tokens == 0 || part.input_node.is_some() || part.pick.is_some() {
                return Err(refused(
                    "a block has a row at least, goes on from none and gives no draft token",
                ));
            }
        }
        if part.input_node.is_some()
            && (handed.is_none() || part.input_node.and_then(|n| len_of(&part.graph, n)) != handed)
        {
            return Err(refused(
                "the row that a part goes on from and the one that it is given differ in length",
            ));
        }
        let block = run[..k]
            .iter()
            .rev()
            .find(|p| matches!(p.tokens, TokenRule::Block { .. }));
        if let (Some(_), Some(row)) = (block, part.input_node) {
            // One node takes the row out of the block, so everything after it has the pass's own
            // rows.
            let reads: Vec<_> = part
                .graph
                .nodes
                .iter()
                .filter(|n| n.inputs.iter().any(|(s, _)| *s == row))
                .collect();
            if part.output_node != row
                || reads.len() != 1
                || !reads.iter().all(|n| whole_slice(&part.graph, n))
            {
                return Err(refused(
                    "a part behind a block hands the block's row on, and takes it by one slice of the whole row",
                ));
            }
        }
        // If only some rows give a draft token, the next pass finds those rows gathered.
        let goes_on = run.get(k + 1).is_some_and(|next| next.input_node.is_some());
        let brought = part.tokens != TokenRule::Every
            || hands_rows_on(part)
            || (picks_tokens(part) && order(&part.graph).contains(&Item::Gather(part.output_node)));
        if goes_on && !brought {
            return Err(refused(
                "no node that makes the draft token reads the row for the next pass, so it is not brought together",
            ));
        }
        handed = len_of(&part.graph, part.output_node);
    }
    follows(&run)?;
    Ok(run)
}

/// Checks that **after the first part there is at most one block, and then passes of one row**.
/// Each of these continues from the row of the pass right before it and from its draft token, or
/// from the request's last token if none was proposed yet, and proposes a token itself. So no pass
/// reads what an earlier one left, which on several devices only the next pass is given. No pass
/// before a block proposes a token. After a block there are at most as many passes as it has rows
/// for each request, since the row after a request's last one belongs to the next request.
fn follows(run: &[&ProposerPart]) -> Result<(), BuildError> {
    let block = run.get(1).and_then(|p| {
        if let TokenRule::Block { tokens, .. } = p.tokens {
            Some(tokens)
        } else {
            None
        }
    });
    let ones = run.get(1 + usize::from(block.is_some())..).unwrap_or(&[]);
    let goes_on = |p: &&ProposerPart| {
        p.tokens == TokenRule::One
            && p.input_node.is_some()
            && p.token.is_some()
            && p.pick.is_some()
    };
    if !ones.iter().all(goes_on) {
        return Err(refused(
            "behind its first part, and one block at most, each pass has one row, goes on from the row and the draft token before it, and proposes one",
        ));
    }
    if block.is_some_and(|rows| run[0].pick.is_some() || ones.len() as u64 > rows) {
        return Err(refused(
            "in front of a block no pass proposes a token, and behind it are as many passes as it has rows at most",
        ));
    }
    Ok(())
}

/// How the passes are divided over the devices: the rules by which the model is divided, the number
/// of devices, and the steps of the model's own walk.
#[derive(Clone, Copy)]
pub(super) struct Across<'a> {
    pub(super) how: &'a [DeviceOpSplit],
    pub(super) cards: u64,
    pub(super) steps: &'a [WalkStep],
}

/// The model's graph with the passes after it, and what the walk of the passes alone needs.
pub(super) struct Unrolled {
    pub(super) graph: ModelGraph,
    pub(super) policy: PolicyWire,
    pub(super) leaves: Vec<LeafCodecWire>,
    pub(super) steps: Vec<WalkStep>,
    pub(super) passes: Passes,
    /// The region of each node of the passes, from the first such node on.
    regions: Vec<Option<u64>>,
    /// The number of nodes of the model.
    model: u64,
}

impl Unrolled {
    /// Adds `passes` passes of the network of `form` to `model`, whose operators and formats are in
    /// `policy` and `leaves`: each part once, and the last one again for the rest. The plan's
    /// parameters from `first_block` on count the rows of blocks. Each part is divided over the
    /// devices as `across` says. Refused: what [`split`](super::halves::split) refuses of a part; a
    /// device's part of a weight that no device is given; no part; a leaf or a node that is not
    /// what a part says; rows that do not fit those before them; and a weight that is no leaf of
    /// the model with the same length.
    pub(super) fn new(
        model: &ModelGraph,
        policy: &PolicyWire,
        leaves: &[LeafCodecWire],
        form: Form<'_>,
        passes: u64,
        first_block: ParamIxWire,
        across: Across<'_>,
    ) -> Result<Unrolled, BuildError> {
        let p = form.network;
        if form.only_reads && across.cards != 1 {
            return Err(refused(
                "a pass that only reads what the first one stored, on several devices: nobody tried it",
            ));
        }
        let run = run_of(p, passes, len_of(model, p.start_node))?;
        // A device's part of the row has the same node and would be taken for the whole row. If it
        // is a part of a sum, it even has the row's length.
        let whole = |card: u64| {
            let all =
                |s: &WalkStep| matches!(s.part, PartNeedWire::Whole | PartNeedWire::Copy { .. });
            let is = |s: &WalkStep| {
                s.item == Item::Compute(p.start_node) && s.done_by() == DoneBy::Rank(card) && all(s)
            };
            across.steps.iter().any(is)
        };
        if run[0].input_node.is_some() && !(0..across.cards).all(whole) {
            return Err(refused(
                "the row of the model that it goes on from is not computed whole on each card",
            ));
        }
        let mut u = Unrolled {
            graph: model.clone(),
            policy: policy.clone(),
            leaves: leaves.to_vec(),
            steps: vec![],
            passes: Passes {
                first: vec![],
                rules: vec![],
                draft_tokens: vec![],
                reach: vec![],
                ahead: vec![],
                leaves: vec![],
                of_block: vec![],
                first_block,
            },
            regions: vec![],
            model: model.nodes.len() as u64,
        };
        // What the next pass continues from, and the last draft token with its vocabulary size.
        let mut handed = p.start_node;
        let mut last_draft_token: Option<(NodeIxWire, u64)> = None;
        let mut after_block = false;
        for (k, part) in run.iter().enumerate() {
            after_block |= matches!(part.tokens, TokenRule::Block { .. });
            u.passes.first.push(u.graph.nodes.len() as u64);
            u.passes.rules.push(part.tokens);
            let (formats, named) = (part.leaf_codecs(), part.filled());
            let mut leaves = named;
            let fed = last_draft_token.filter(|_| part.tokens == TokenRule::One);
            let mut to: Vec<NodeIxWire> = Vec::with_capacity(part.graph.nodes.len());
            for (at, node) in (0..).map(NodeIxWire).zip(&part.graph.nodes) {
                let op = &part.graph.ops[node.op];
                let new = if Some(at) == part.input_node {
                    handed
                } else if op.kind == Kind::Weight {
                    let (_, leaf) =
                        *part
                            .weights
                            .iter()
                            .find(|(own, _)| *own == at)
                            .ok_or_else(|| {
                                refused(&format!(
                                    "weight leaf {} of the network is no leaf of the model",
                                    at.0
                                ))
                            })?;
                    if leaf.0 >= u.model
                        || !model.lasts(leaf)
                        || len_of(model, leaf) != Some(node.len)
                    {
                        return Err(refused(&format!(
                            "leaf {} of the model does not hold weight leaf {}",
                            leaf.0, at.0
                        )));
                    }
                    leaf
                } else {
                    let inputs: Vec<_> = node
                        .inputs
                        .iter()
                        .map(|(s, r)| (to[s.0 as usize], *r))
                        .collect();
                    let new = u.add(
                        (&op.id, &op.attributes, op.kind),
                        &inputs,
                        node.len,
                        part.region_by_node[at.0 as usize],
                    )?;
                    if let Some(f) = formats.iter().find(|f| f.node == at) {
                        u.leaves.push(LeafCodecWire {
                            node: new,
                            codec: f.codec.clone(),
                        });
                    }
                    if after_block && node.inputs.iter().any(|(s, _)| Some(*s) == part.input_node) {
                        u.passes.of_block.push(new);
                    }
                    // A kernel that takes the row out of the block is also asked for its other
                    // steps as steps over picked rows. A kernel that begins after that node has the
                    // pass's own rows.
                    if after_block && part.tokens == TokenRule::One && op.kind != Kind::ClientInput
                    {
                        u.graph.emitting.push(new);
                    }
                    // The host fills this leaf itself, even if a further pass reads the previous
                    // draft token in its place.
                    leaves
                        .iter_mut()
                        .zip(named)
                        .filter(|(_, n)| *n == Some(at))
                        .for_each(|(l, _)| *l = Some(new));
                    match fed {
                        // The token is the previous draft token, which the kernel checks against
                        // the vocabulary size. The kernel reads the host's token where the table
                        // says so.
                        Some((draft_token, vocab)) if Some(at) == part.token => {
                            let inputs = [(new, Reach::Now), (draft_token, Reach::Now)];
                            u.add(
                                (ops::FEED_TOKEN, &[vocab], Kind::Continuous),
                                &inputs,
                                1,
                                None,
                            )?
                        }
                        _ => new,
                    }
                };
                to.push(new);
            }
            let at = |n: NodeIxWire| to[n.0 as usize];
            if picks_tokens(part) {
                u.graph
                    .emitting
                    .extend(part.graph.emitting.iter().map(|n| at(*n)));
            }
            if let (Some(_), Some(token)) = (fed, part.token) {
                (0..across.cards)
                    .try_for_each(|card| u.walks(Item::Compute(at(token)), (card, across.cards)))?;
            }
            let goes_on = run.get(k + 1).is_some_and(|next| next.input_node.is_some());
            u.walks_part(part, &to, across, goes_on, !(form.only_reads && k == 1))?;
            // The row may be the model's own, so it is gathered as the node that it is in this
            // graph.
            if goes_on && hands_rows_on(part) {
                (0..across.cards).try_for_each(|card| {
                    u.walks(Item::Gather(at(part.output_node)), (card, across.cards))
                })?;
            }
            // Every device takes the draft token as the input token of the next pass, and the first
            // device made it.
            if let (true, Some(pick), Some(next)) = (across.cards > 1, part.pick, run.get(k + 1)) {
                if next.tokens == TokenRule::One && next.token.is_some() {
                    u.broadcast_draft_token(at(pick.proposed_token))?;
                }
            }
            let draft_token = part.pick.map(|p| (at(p.proposed_token), p.vocab));
            u.passes.draft_tokens.push(draft_token.map(|g| g.0));
            u.passes.reach.push(looks_back(&part.graph));
            // The passes of one row a request stand one position after the other.
            u.passes.ahead.push(if part.tokens == TokenRule::One {
                run[..k]
                    .iter()
                    .filter(|p| p.tokens == TokenRule::One)
                    .count() as u64
                    + u64::from(!form.only_reads)
            } else {
                0
            });
            u.passes.leaves.push(leaves);
            handed = at(part.output_node);
            last_draft_token = draft_token.or(last_draft_token);
        }
        Ok(u)
    }

    /// Adds a node of an operator, in `region`.
    fn add(
        &mut self,
        (id, words, kind): (&str, &[u64], Kind),
        inputs: &[(NodeIxWire, Reach)],
        len: u64,
        region: Option<u64>,
    ) -> Result<NodeIxWire, BuildError> {
        let row = self
            .graph
            .op_index(id, words, kind)
            .map_err(BuildError::Proposer)?;
        self.regions.push(region);
        self.graph
            .node(row, inputs, len)
            .map_err(BuildError::Proposer)
    }

    /// The number of the operator `row` in the policy. If the model does not have it, it is
    /// appended.
    fn op(&mut self, op: &RegisteredOp) -> Result<u64, BuildError> {
        // The graph's row gives its kind ([`Unrolled::further_ops`]).
        self.graph
            .op_index(&op.id, &op.attributes, op.kind)
            .map_err(BuildError::Proposer)?;
        let same = |o: &RegisteredSpecWire| o.id == op.id && o.attributes == op.attributes;
        Ok(self.policy.ops.iter().position(same).unwrap_or_else(|| {
            self.policy.ops.push(RegisteredSpecWire {
                id: op.id.clone(),
                attributes: op.attributes.clone(),
            });
            self.policy.ops.len() - 1
        }) as u64)
    }

    /// Appends `item` to the walk, computed whole on device `card` of `cards`.
    fn walks(&mut self, item: Item, (card, cards): (u64, u64)) -> Result<(), BuildError> {
        let node = self.graph.nodes[item.node().0 as usize].clone();
        let op = self.op(&self.graph.ops[node.op].clone())?;
        self.steps.push(WalkStep {
            by_rows: false,
            item,
            rank: card,
            joint: false,
            part: if cards == 1 {
                PartNeedWire::Whole
            } else {
                PartNeedWire::Copy {
                    rank: card,
                    count: cards,
                }
            },
            op,
            node: Src::Node(item.node(), 0),
            len: node.len,
            inputs: node.inputs.iter().map(|(s, _)| Src::Copy(*s, 0)).collect(),
        });
        Ok(())
    }

    /// Sends the draft token `n`, which the first device made, to every device.
    fn broadcast_draft_token(&mut self, n: NodeIxWire) -> Result<(), BuildError> {
        let node = self.graph.nodes[n.0 as usize].clone();
        let op = self.op(&self.graph.ops[node.op].clone())?;
        self.steps.push(WalkStep {
            by_rows: false,
            item: Item::Gather(n),
            rank: 0,
            joint: true,
            part: PartNeedWire::Whole,
            op,
            node: Src::Node(n, 0),
            len: node.len,
            inputs: vec![Src::Node(n, 0)],
        });
        Ok(())
    }

    /// Appends `part`, whose nodes are `to` in this graph, to the walk, divided over the devices.
    /// `goes_on`: the next pass reads the row that it makes.
    fn walks_part(
        &mut self,
        part: &ProposerPart,
        to: &[NodeIxWire],
        across: Across<'_>,
        goes_on: bool,
        stores: bool,
    ) -> Result<(), BuildError> {
        let mut g = part.graph.clone();
        let cut =
            split_part(&mut g, part, across.how, across.cards).map_err(BuildError::Proposer)?;
        // Or all of it, where the model's rule says that each device keeps the value whole.
        let held = |n: &NodeIxWire| cut.by_output(*n) || cut.whole.contains(n);
        if let Some(n) = part
            .stored_nodes
            .iter()
            .find(|n| across.cards > 1 && !held(n))
        {
            return Err(refused(&format!(
                "a card's page holds its share of what is kept, and node {} is not cut",
                n.0
            )));
        }
        if goes_on && across.cards > 1 && cut.first.contains(&part.output_node) {
            return Err(refused(
                "the first card alone makes the row that the next pass goes on from",
            ));
        }
        // A part that picks no rows computes every row to its end, where it lies.
        let mut items = order(&part.graph);
        items.retain(|i| picks_tokens(part) || !matches!(i, Item::Gather(_)));
        items.extend(part.stored_nodes.iter().map(|n| Item::Store(*n)));
        items.retain(|i| stores || !matches!(i, Item::Store(_)));
        let whole = if goes_on {
            vec![part.output_node]
        } else {
            vec![]
        };
        let at = |n: NodeIxWire| to[n.0 as usize];
        for s in cut
            .steps_of(&g, items, &whole)
            .map_err(BuildError::Proposer)?
        {
            let mut inputs = Vec::with_capacity(s.inputs.len());
            for i in &s.inputs {
                inputs.push(match *i {
                    Src::Node(n, 0) if s.gives_to_all().is_none() => Src::Copy(at(n), 0),
                    Src::Copy(n, _) => Src::Copy(at(n), 0),
                    Src::Node(n, sub) if sub > 0 && g.kind(n) == Kind::Weight => {
                        self.part_of_weight(at(n), &g.ops[sub as usize - 1], across.steps)?
                    }
                    Src::Node(n, sub) if sub > 0 && g.kind(n) == Kind::ClientInput => {
                        return Err(refused(&format!(
                            "node {} is no weight, and a card reads a part of it",
                            n.0
                        )));
                    }
                    Src::Node(n, sub) => Src::Node(at(n), sub),
                });
            }
            let item = match s.item {
                Item::Compute(n) => Item::Compute(at(n)),
                Item::Store(n) => Item::Store(at(n)),
                Item::Gather(n) => Item::Gather(at(n)),
            };
            let node = match s.node {
                Src::Node(n, sub) => Src::Node(at(n), sub),
                Src::Copy(n, sub) => Src::Copy(at(n), sub),
            };
            let op = self.op(&g.ops[s.op as usize])?;
            self.steps.push(WalkStep {
                item,
                op,
                node,
                inputs,
                ..s
            });
        }
        Ok(())
    }

    /// Where a device finds the part of the weight `leaf` that the operator `row` cuts out: what
    /// the load step makes for it, or the part that the model's own steps read. Refused: neither
    /// exists.
    fn part_of_weight(
        &self,
        leaf: NodeIxWire,
        op: &RegisteredOp,
        steps: &[WalkStep],
    ) -> Result<Src, BuildError> {
        if let Some(n) = made_part(&self.graph, leaf, op) {
            return Ok(Src::Copy(n, 0));
        }
        let at = self
            .policy
            .ops
            .iter()
            .position(|o| (&o.id, &o.attributes) == (&op.id, &op.attributes));
        match at.filter(|at| reads_part(steps, leaf, *at as u64)) {
            Some(at) => Ok(Src::Node(leaf, 1 + at as u64)),
            None => Err(refused(&format!(
                "no card is given the part {} {:?} of weight {}",
                op.id, op.attributes, leaf.0
            ))),
        }
    }

    /// The operators that the passes have and the model's policy, with its `known` rows, does not,
    /// and the kind of each.
    pub(super) fn further_ops(&self, known: usize) -> (Vec<RegisteredSpecWire>, Vec<OpKindWire>) {
        let kind = |o: &RegisteredSpecWire| {
            let op = self
                .graph
                .ops
                .iter()
                .find(|r| r.id == o.id && r.attributes == o.attributes);
            op.map_or(OpKindWire::Continuous, |r| r.kind.data())
        };
        let further = &self.policy.ops[known..];
        (further.to_vec(), further.iter().map(kind).collect())
    }

    /// The region of a node of the graph with the passes. `of_model` gives the region of a node of
    /// the model.
    pub(super) fn region(
        &self,
        n: NodeIxWire,
        of_model: &(dyn Fn(NodeIxWire) -> Option<u64> + Sync),
    ) -> Option<u64> {
        match n.0.checked_sub(self.model) {
            None => of_model(n),
            Some(at) => self.regions.get(at as usize).copied().flatten(),
        }
    }
}

/// A name without meaning, for a copy whose value is not stated.
pub(super) fn no_name(node: NodeIxWire) -> TargetWire {
    TargetWire {
        node: coral_plan_schema::data::NodeIdWire { base: node, sub: 0 },
        group: number(0),
        index: number(0),
        element: number(0),
        pin: None,
    }
}

/// The number `constant`.
pub(super) fn number(constant: i64) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// `all`, one for each thing that event `event` asks, without those of what it asks for the value
/// alone.
fn keep_unmarked<T>(all: &mut Vec<T>, event: u64, for_value: &[(u64, u64)]) {
    let mut place = 0..;
    all.retain(|_| {
        !place
            .next()
            .is_some_and(|p| for_value.contains(&(event, p)))
    });
}

/// Removes every value from `plan`. Its contracts, which no other plan runs, then say only what
/// their launches read and write and which integer facts hold before and after them, and the plan's
/// own facts are the integer ones. `carried` are the facts that every plan of the deployment passes
/// on. This plan passes them on too, whether or not one of its kernels reads them.
///
/// What a launch asks for the value alone goes too (`DeclarationOriginWire::for_value`): a start
/// refuses a contract without values that asks it.
///
/// **The original of each kernel's contract stays in the list**, after the others, and no unit runs
/// it. It says exactly the same of the launch, and also what the launch computes. A test of the
/// kernel uses that one, since a test needs a result to judge.
fn without_values(
    plan: &mut PlanWire,
    (contracts, origins): (
        &mut Vec<ContractWire>,
        &mut Vec<(usize, DeclarationOriginWire)>,
    ),
    devices: &[u64],
    carried: &[AssertWire],
) {
    let stored = |f: &AssertWire| matches!(f, AssertWire::Stores { .. });
    // The new number of each entry fact that stays.
    let mut place = BTreeMap::new();
    let entry: Vec<_> = std::mem::take(&mut plan.entry)
        .into_iter()
        .zip(0u64..)
        .filter(|(f, _)| !stored(f))
        .collect();
    for (new, (fact, old)) in (0u64..).zip(entry) {
        place.insert(old, new);
        plan.entry.push(fact);
    }
    let moved = |s: &mut SrcWire| {
        if let SrcWire::Entry(x) = s {
            *x = place.get(x).copied().unwrap_or(u64::MAX);
        }
    };
    let ends: Vec<_> = std::mem::take(&mut plan.exit)
        .into_iter()
        .zip(std::mem::take(&mut plan.exit_srcs))
        .collect();
    for (fact, mut src) in ends.into_iter().filter(|(f, _)| !stored(f)) {
        moved(&mut src);
        plan.exit.push(fact);
        plan.exit_srcs.push(src);
    }
    for fact in carried {
        let key = visit::assert_key(fact);
        if !plan.entry.iter().any(|f| visit::assert_key(f) == key) {
            plan.exit_srcs.push(SrcWire::Entry(plan.entry.len() as u64));
            plan.exit.push(fact.clone());
            plan.entry.push(fact.clone());
        }
    }
    for u in &mut plan.units {
        let usual = contracts[u.contract.0 as usize].clone();
        // A kernel's launch uses devices alone. A copy between host and device names a peer, and
        // the host's own work runs on the host. Those two are not tested, so their original is not
        // kept.
        let kernel = |l: &LaunchWire| l.peer.is_none() && devices.contains(&l.device);
        let of = origins
            .iter_mut()
            .find(|(at, _)| *at == u.contract.0 as usize)
            .map(|(_, of)| of);
        let for_value = of.as_ref().map_or_else(Vec::new, |of| of.for_value.clone());
        let whole = of.map(|of| DeclarationOriginWire {
            states_values: true,
            ..std::mem::replace(
                of,
                DeclarationOriginWire {
                    states_values: false,
                    ..of.clone()
                },
            )
        });
        if usual.events.iter().flat_map(|e| &e.launches).any(kernel) {
            origins.extend(whole.map(|of| (contracts.len(), of)));
            contracts.push(usual);
        }
        let k = &mut contracts[u.contract.0 as usize];
        k.items = number(1);
        k.inputs.clear();
        k.body.clear();
        k.outputs.clear();
        for ((e, asked), sources) in (0..).zip(&mut k.events).zip(&mut u.int_srcs) {
            keep_unmarked(&mut asked.int_pre, e, &for_value);
            keep_unmarked(&mut sources.srcs, e, &for_value);
        }
        u.binding = empty_binding();
        u.int_srcs
            .iter_mut()
            .flat_map(|e| &mut e.srcs)
            .for_each(moved);
    }
}

impl Walk<'_> {
    /// The rows of the part of the walk that node `n` belongs to, in a plan of class `rows`.
    pub(super) fn rows_at(&self, n: NodeIxWire, bucket: BatchBucketWire) -> PartSize {
        match self.passes {
            Some(p) => p.rows(n, bucket),
            None => PartSize {
                bucket,
                picks: has_picks(self.t, bucket),
                counts: None,
            },
        }
    }

    /// The pass that node `n` belongs to, if the walk has passes.
    pub(super) fn pass(&self, n: NodeIxWire) -> Option<usize> {
        self.passes.and_then(|p| p.of(n))
    }
}

/// The plan `made` that runs after the plan invocations of `class`, without its values
/// ([`without_values`]), and what the builder says of it.
pub(super) fn finished(
    made: OnePlan,
    (class, passes): (BatchBucketWire, &Passes),
    contracts: &mut Vec<ContractWire>,
    devices: &[u64],
    carried: &[AssertWire],
) -> (PlanWire, PlanOut, Vec<(usize, DeclarationOriginWire)>) {
    let OnePlan {
        mut plan,
        chosen,
        homes,
        staged,
        mut origins,
        ..
    } = made;
    without_values(&mut plan, (contracts, &mut origins), devices, carried);
    let role = PlanRole::Proposes {
        after_class: class,
        passes: passes.words(class),
    };
    let picks = class.requests != class.tokens;
    (
        plan,
        PlanOut {
            role,
            kernels: chosen,
            homes,
            staged,
            has_pick_table: picks,
            draft_tokens: 0,
            takes_prompts: false,
        },
        origins,
    )
}

/// For each of `cards` devices, the number of its copy of the model's node `n`, by the homes of a
/// plan. The number is 0 where a value is made once, for all devices or from parts. `None`: on some
/// device the plan does not make it.
pub(super) fn handed(
    homes: &[(u64, Home, BufferIxWire)],
    n: NodeIxWire,
    cards: u64,
) -> Option<Vec<u64>> {
    let on = |card: u64| {
        let of = |(rank, home, _): &(u64, Home, BufferIxWire)| match home {
            Home::Value(base, sub) if (*rank, *base) == (card, n.0) => Some(*sub),
            _ => None,
        };
        homes.iter().filter_map(of).min()
    };
    (0..cards).map(on).collect()
}

/// Checks that **the model's row lies apart**. On each device, whose copy has the number in
/// `copies`, the row must have one allocation, with the same number in every plan. Every serving
/// plan must make node `from` there, and nothing may write into that allocation afterwards. No plan
/// of another kind may write into it at all. If a plan's scratch lay there, or a pass wrote it, the
/// next pass would get another row, and no check of values would see it.
pub fn check_handed(
    plans: &[PlanWire],
    contracts: &[ContractWire],
    out: &[PlanOut],
    (from, copies): (NodeIxWire, &[u64]),
) -> Result<(), BuildError> {
    (0..)
        .zip(copies)
        .try_for_each(|(card, copy)| check_handed_on(plans, contracts, out, (from, card, *copy)))
}

/// [`check_handed`] for the copy on device `card`.
fn check_handed_on(
    plans: &[PlanWire],
    contracts: &[ContractWire],
    out: &[PlanOut],
    (from, card, copy): (NodeIxWire, u64, u64),
) -> Result<(), BuildError> {
    let mut first = None;
    for (q, (plan, o)) in plans.iter().zip(out).enumerate() {
        let serves = matches!(o.role, PlanRole::Serving(_));
        let mut made = false;
        let alloc_of = |b: u64| plan.frame.buffers.get(b as usize).map(|b| b.alloc);
        let there = |(rank, h, _): &&(u64, Home, BufferIxWire)| {
            *rank == card && *h == Home::Value(from.0, copy)
        };
        let row = o
            .homes
            .iter()
            .find(there)
            .and_then(|(_, _, b)| alloc_of(b.0));
        let Some(row) = row.filter(|row| *first.get_or_insert(*row) == *row) else {
            return Err(BuildError::HandedToken {
                plan: q,
                unit: None,
            });
        };
        for (at, u) in plan.units.iter().enumerate() {
            // The allocation says which device's copy it is: the binding numbers the copies of all
            // devices in one sequence.
            let makes = serves && u.binding.outputs.iter().any(|t| t.node.base == from);
            let events = contracts
                .get(u.contract.0 as usize)
                .map_or(&[][..], |k| &k.events);
            let mut writes = events
                .iter()
                .flat_map(|e| &e.writes)
                .flat_map(|v| v.cells.iter().chain(&v.write_units));
            let writes_row = writes.any(|c| alloc_of(c.buffer.0) == Some(row));
            // A norm that works in place makes the row in the buffer of its summand, which the unit
            // before it wrote.
            if writes_row && !makes && (made || !serves) {
                return Err(BuildError::HandedToken {
                    plan: q,
                    unit: Some(at),
                });
            }
            made |= writes_row && makes;
        }
        if serves && !made {
            return Err(BuildError::HandedToken {
                plan: q,
                unit: None,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an event asks for the value alone goes by its place, out of that event and no other.
    #[test]
    fn what_is_asked_for_the_value_alone_goes_by_its_place() {
        let left = |event| {
            let mut all = vec!["a", "b", "c"];
            keep_unmarked(&mut all, event, &[(0, 1), (2, 0), (2, 2)]);
            all
        };
        assert_eq!(left(0), ["a", "c"]);
        assert_eq!(left(1), ["a", "b", "c"]);
        assert_eq!(left(2), ["b"]);
    }

    /// **How far a network looks back** is its largest window, and all positions as soon as one
    /// read has none. A network whose rows read no other row says so.
    #[test]
    fn a_network_looks_back_as_far_as_its_widest_read() -> Result<(), String> {
        let back = |reads: &[Reach]| {
            let mut g = ModelGraph::default();
            let (x, f) = (
                g.op_index("t/in", &[], Kind::ClientInput)?,
                g.op_index("t/f", &[], Kind::Continuous)?,
            );
            let leaf = g.node(x, &[], 4)?;
            let mut kept = g.node(f, &[(leaf, Reach::Now)], 4)?;
            for r in reads {
                kept = g.node(f, &[(kept, *r), (leaf, Reach::Now)], 4)?;
            }
            Ok::<_, String>(looks_back(&g))
        };
        assert_eq!((back(&[])?, back(&[Reach::Prefix])?), (None, Some(0)));
        assert_eq!(
            (
                back(&[Reach::Last(2_048)])?,
                back(&[Reach::Last(8), Reach::Last(32), Reach::Last(16)])?
            ),
            (Some(2_048), Some(32))
        );
        for mixed in [
            [Reach::Last(8), Reach::Prefix],
            [Reach::Prefix, Reach::Last(8)],
        ] {
            assert_eq!(back(&mixed)?, Some(0));
        }
        Ok(())
    }
}
