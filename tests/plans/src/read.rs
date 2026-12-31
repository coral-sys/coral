//! What a plan builder wrote, as the checked crates read it: the deployment through
//! `deployment_of`, and what the builder says of it with the checked crates' buffer numbers. The
//! builder's own value stays beside it.
use coral_planner_block_diffusion::plan::BlockPlan;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_ir::data::{AffineData, AssertData, ContractData, DeploymentData, LinearData, PlanData};
use coral_plan_verifier::from_wire::deployment_of;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ContractIx, ParamIx};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_schema::config::{reference_of, ConfigReader, ModelSpec};
use coral_plan_schema::data::{DeploymentWire, GraphWire, HistoryWire, PolicyWire};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use std::collections::BTreeSet;

/// The buffer's number.
pub fn buffer(b: BufferIxWire) -> BufferIx {
    BufferIx(b.0)
}

/// The node's number.
pub fn node(n: NodeIxWire) -> NodeIx {
    NodeIx(n.0)
}

/// The parameter's number.
pub fn param(p: ParamIxWire) -> ParamIx {
    ParamIx(p.0)
}

/// The contracts that the units of `plan` run, each once: the units of all layers share a few, and
/// what one says of a plan needs one look.
pub fn run_by(plan: &PlanData) -> Vec<ContractIx> {
    let numbers: BTreeSet<u64> = plan.units.iter().map(|u| u.contract.0).collect();
    numbers.into_iter().map(ContractIx).collect()
}

/// The plan `d` as the checked crates read it.
pub fn checked(d: &DeploymentWire) -> DeploymentData {
    deployment_of(d.clone())
}

/// `d` with the plans of `keep` alone, for a control that changes one of them: a copy of the whole
/// deployment costs more than the check that the control asks. Every plan and every contract keeps
/// its number. A plan that is not kept has its frame and nothing else, and a contract that no kept
/// plan runs has nothing. The graph, the certificate and the devices are whole.
pub fn only(d: &DeploymentData, keep: &[usize]) -> DeploymentData {
    let runs: BTreeSet<usize> = keep
        .iter()
        .flat_map(|q| &d.plans[*q].units)
        .map(|u| u.contract.0 as usize)
        .collect();
    let contract = |(i, c): (usize, &ContractData)| {
        if runs.contains(&i) {
            return c.clone();
        }
        let items = AffineData {
            linear: LinearData {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        ContractData {
            events: vec![],
            items,
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }
    };
    let plan = |(q, p): (usize, &PlanData)| {
        if keep.contains(&q) {
            return p.clone();
        }
        PlanData {
            units: vec![],
            streams: p.streams,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: p.frame.clone(),
            captured: None,
            hints: vec![],
        }
    };
    DeploymentData {
        policy: d.policy.clone(),
        devices: d.devices.clone(),
        reference_graph: d.reference_graph.clone(),
        cert: d.cert.clone(),
        contracts: d.contracts.iter().enumerate().map(contract).collect(),
        plans: d.plans.iter().enumerate().map(plan).collect(),
    }
}

/// Of the facts that plan `p` starts with and ends with: how many lie where a word says, and how
/// many of those are about a page.
pub fn facts_by_word(p: &PlanData) -> (usize, usize) {
    let by_word = |a: &&AssertData| matches!(a, AssertData::Stores { view, .. } if view.cells.iter().any(|c| !c.offset.words.is_empty()));
    let found: Vec<_> = p.entry.iter().chain(&p.exit).filter(by_word).collect();
    (found.len(), found.iter().filter(|a| paged_x(a)).count())
}

/// A deployment of nothing, for a test that has one part of a plan alone: it puts the part in, and
/// [`checked`] reads it.
pub fn nothing() -> DeploymentWire {
    let hist = HistoryWire {
        pad: None,
        padded: vec![],
    };
    DeploymentWire {
        policy: PolicyWire {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphWire {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            hist,
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

/// The reference model that `spec` reads out of `config`, as the checked crates read it.
///
/// # Errors
/// The model refuses the configuration.
pub fn model(spec: &dyn ModelSpec, mut config: ConfigReader) -> Result<ModelData, String> {
    reference_of(spec, &mut config)
        .map(|r| model_of(r.data))
        .map_err(|e| format!("{e:?}"))
}

/// A language model's plans.
pub struct ReadPlans {
    /// The deployment.
    pub deployment: DeploymentData,
    /// What the builder says of each plan, in plan order.
    pub plans: Vec<ReadPlan>,
    /// What the builder wrote.
    pub built: Plans,
}

/// What the builder says of one plan (`PlanOut`).
#[derive(Clone)]
pub struct ReadPlan {
    /// What the plan is for.
    pub role: PlanRole,
    /// The entries the walk chose, in unit order.
    pub kernels: Vec<String>,
    /// The frame's buffers by rank and what they hold.
    pub homes: Vec<(u64, Home, BufferIx)>,
    /// Where the host writes each client leaf and table of a record.
    pub staged: Vec<(u64, Home, BufferIx, u64)>,
}

impl From<Plans> for ReadPlans {
    fn from(built: Plans) -> ReadPlans {
        let plan = |p: &coral_planner_lm::plan::PlanOut| ReadPlan {
            role: p.role.clone(),
            kernels: p.kernels.clone(),
            homes: p
                .homes
                .iter()
                .map(|(r, h, b)| (*r, h.clone(), buffer(*b)))
                .collect(),
            staged: p
                .staged
                .iter()
                .map(|(r, h, b, at)| (*r, h.clone(), buffer(*b), *at))
                .collect(),
        };
        let plans = built.plans.iter().map(plan).collect();
        ReadPlans {
            deployment: checked(&built.deployment),
            plans,
            built,
        }
    }
}

/// The block-diffusion model's plans (`BlockPlan`).
pub struct ReadBlockPlan {
    /// The deployment.
    pub data: DeploymentData,
    /// The chosen entries of a round's kernels, in unit order.
    pub kernels: Vec<String>,
    /// The device buffer that holds each graph node's value.
    pub buffers: Vec<BufferIx>,
    /// How many buffers hold what outlives a record.
    pub lasting: usize,
    /// The bytes from one request's unit to the next in each of them.
    pub strides: Vec<u64>,
    /// The reader's buffer the block of a round is copied to.
    pub block: BufferIx,
    /// The host buffer the engine puts a prompt into.
    pub prompt: BufferIx,
    /// Each weight leaf with its device buffer and its host buffer, in the load plan.
    pub weights: Vec<(NodeIx, BufferIx, BufferIx)>,
    /// What the builder wrote.
    pub built: BlockPlan,
}

impl From<BlockPlan> for ReadBlockPlan {
    fn from(b: BlockPlan) -> ReadBlockPlan {
        ReadBlockPlan {
            data: checked(&b.data),
            kernels: b.kernels.clone(),
            buffers: b.buffers.iter().map(|x| buffer(*x)).collect(),
            lasting: b.lasting,
            strides: b.strides.clone(),
            block: buffer(b.block),
            prompt: buffer(b.prompt),
            weights: b
                .weights
                .iter()
                .map(|(n, x, y)| (node(*n), buffer(*x), buffer(*y)))
                .collect(),
            built: b,
        }
    }
}
