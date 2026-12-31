//! The plans of a block-diffusion deployment on one device. A plan invocation serves one request.
//!
//! The first plan invocation of a run loads the weights ([`LOAD_PLAN`]). The first one of a request
//! takes in its prompt and computes nothing ([`INPUT_PLAN`]). Each later one runs one round
//! ([`ROUND_PLAN`]) and takes nothing in. The weights, the prompt tokens and the block stay in
//! their buffers from one execution to the next.
//!
//! The rounds of several requests run in turn, so each request keeps its prompt tokens and its
//! block in a unit of its own: those two buffers hold [`BlockTarget::requests`] units, and the
//! frame parameter [`UNIT`] says which one an execution uses. A unit belongs to one request from
//! its first execution to its last. All executions of a request must name the same unit and the
//! same number of prompt tokens ([`PROMPT_TOKENS`]): a later round with another number would read
//! another part of the prompt. The plans can check neither; whoever submits the executions must.
//!
//! The prompt comes in through the host. One unit of the input plan copies it from the execution's
//! inbox, which only the engine writes, to the buffer that the device reads from, and a second one
//! copies it to the device. The last two units of a round bring its block out: the device copies it
//! to the host's memory, and the host reads it there. The builder walks the graph in order and asks
//! the catalog for the kernel of what comes next. Every value has a buffer of its own, as large as
//! the kernels that use it say.
//!
//! These plans cannot be captured. A launch that is captured once and replayed may depend only on
//! parameters fixed at the capture, and the kernels here take the unit and the prompt's length as
//! launch arguments. One capture for each unit and each length would be too many. A plan that can
//! be captured has to load both as words from a table that each execution uploads, as the plans
//! with pages load their slots.
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::model::{LeafCodecWire, ModelWire};
use coral_plan_schema::copy::{copy, host_read, Copier, CopyError, CopySpan, CopyUnit};
use coral_plan_schema::select::SelectError;
use coral_plan_schema::kernel::{
    ItemFormWire, KernelCatalogWire, NeedWire, NeedOpWire, PartNeedWire, BatchBucketWire, StepsWire,
};
use coral_plan_schema::config::ModelError;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::place::{place, PlaceError, Placed};
use coral_plan_schema::planned::{
    BufferContent, PlanPurpose, PlanUse, PlanUses, PlannedBuffer, PlannedDeployment, StepLimits,
};

/// The frame parameter with the number of rounds in the plan invocation: always 1.
pub const ROWS: ParamIxWire = ParamIxWire(0);
/// The frame parameter with the number of the request's prompt tokens.
pub const PROMPT_TOKENS: ParamIxWire = ParamIxWire(1);
/// The frame parameter that says whether an earlier round of the request precedes this one: 0 in
/// its first round, else 1.
pub const BEFORE: ParamIxWire = ParamIxWire(2);
/// The frame parameter with the request's unit in the buffers that keep something of a request.
pub const UNIT: ParamIxWire = ParamIxWire(3);

/// The start of each unit is a multiple of this many bytes, as the start of a buffer is.
const UNIT_ALIGN: u64 = 256;

/// The plan of a request's first execution, which takes in its prompt, as an index into the
/// deployment's plans.
pub const INPUT_PLAN: usize = 0;
/// The plan of a round.
pub const ROUND_PLAN: usize = 1;
/// The plan of a run's first execution, which loads the weights.
pub const LOAD_PLAN: usize = 2;

const MANY: BlockPlanRefusal = BlockPlanRefusal::Shape("too many requests at once");
const LARGE: BlockPlanRefusal = BlockPlanRefusal::Shape("a value is too large");

/// The key group of the load step, whose one index is 0.
const LOAD: i64 = -1;

/// Where the plan runs.
#[derive(Clone, Debug)]
pub struct BlockTarget {
    /// The device kind and architecture, as the catalog's entries name it.
    pub device_kind: String,
    /// The backend's id, for the device table.
    pub backend: String,
    /// The digest that the backend gives a copy between the host and the device.
    pub copy_digest: Vec<u8>,
    /// The digest of the host's own copy, inside its memory.
    pub host_copy_digest: Vec<u8>,
    /// The digest of the host's code that reads a block.
    pub host_read_digest: Vec<u8>,
    /// The most requests that may be in progress at once: the number of units in each buffer that
    /// keeps something of a request.
    pub requests: u64,
}

/// The host. It holds the checkpoint and gets the clients' tokens.
pub const HOST: u64 = 0;
/// The device the kernels run on.
pub const DEVICE: u64 = 1;
/// The part of the host that reads the blocks: the same machine, with buffers and a stream of its
/// own.
pub const READER: u64 = 2;

/// A deployment.
pub struct BlockPlan {
    /// What `verify_plan` checks.
    pub data: DeploymentWire,
    /// The chosen entries of a round's kernels, in unit order. The two units that bring the block
    /// out come after them.
    pub kernels: Vec<String>,
    /// The device buffer that holds each graph node's value, the same one in every plan. The input
    /// plan and the load plan have only the first [`BlockPlan::lasting`] of them.
    pub buffers: Vec<BufferIxWire>,
    /// How many buffers hold what outlives a plan invocation: the weights, the prompts and the
    /// blocks. They are the first buffers of each plan, in the same order and of the same size.
    pub lasting: usize,
    /// The bytes from one request's unit to the next in each buffer; 0 where nothing is kept for a
    /// later execution of the request.
    pub strides: Vec<u64>,
    /// The host buffer to which a round's block is copied and where the host reads it, in
    /// [`ROUND_PLAN`].
    pub block: BufferIxWire,
    /// The host buffer into which the engine puts a prompt, in [`INPUT_PLAN`]: the execution's
    /// inbox.
    pub prompt: BufferIxWire,
    /// Each weight leaf with its device buffer and its host buffer, in [`LOAD_PLAN`].
    pub weights: Vec<(NodeIxWire, BufferIxWire, BufferIxWire)>,
    /// The most tokens of a prompt.
    pub max_prompt_tokens: u64,
}

impl BlockPlan {
    /// **What each plan is for, and what its buffers hold.** The input plan runs the steps of a
    /// prompt, and the plan of a round one step. A request keeps its prompt and its block in
    /// buffers of their own, so there is no store of pages.
    pub fn uses(&self) -> PlanUses {
        let steps = |steps, prompts| {
            PlanPurpose::Steps(StepLimits {
                requests: 1,
                steps,
                // The steps of a prompt give nothing, and each round a block.
                takes_silent_steps: prompts,
                proposed_tokens: 0,
                takes_prompts: prompts,
                takes_answers: !prompts,
            })
        };
        let named = |buffer, name, holds| PlannedBuffer {
            buffer,
            name,
            holds,
            read_later: false,
        };
        // The buffers that last are the first of every plan, and the same ones there.
        let lasting = || -> Vec<PlannedBuffer> {
            let first = self.buffers.iter().enumerate();
            first
                .filter(|(_, b)| (b.0 as usize) < self.lasting)
                .map(
                    |(n, b)| match self.weights.iter().any(|(w, ..)| w.0 == n as u64) {
                        true => named(*b, format!("weight {n}"), BufferContent::Weight),
                        false => named(*b, format!("node {n}"), BufferContent::Kept),
                    },
                )
                .collect()
        };
        let of = |plan: usize| match plan {
            LOAD_PLAN => {
                let mut buffers = lasting();
                for (n, _, host) in &self.weights {
                    // The staging slot comes right after the weight's host buffer.
                    let slot = BufferIxWire(host.0 + 1);
                    buffers.push(named(
                        *host,
                        format!("whole weight {}", n.0),
                        BufferContent::WholeWeight(n.0),
                    ));
                    buffers.push(named(
                        slot,
                        format!("slot of weight {}", n.0),
                        BufferContent::UploadSlot,
                    ));
                }
                PlanUse {
                    purpose: PlanPurpose::BetweenSteps,
                    buffers,
                }
            }
            plan => PlanUse {
                purpose: match plan {
                    INPUT_PLAN => steps(self.max_prompt_tokens, true),
                    _ => steps(1, false),
                },
                buffers: lasting(),
            },
        };
        PlanUses {
            load_plan: LOAD_PLAN as u64,
            plans: (0..self.data.plans.len()).map(of).collect(),
            stores: vec![],
            store_of: vec![],
            proposing: None,
        }
    }

    /// The deployment as a server's start takes it. No contract is an instance of a declaration
    /// that this builder knows.
    pub fn planned(self) -> PlannedDeployment {
        PlannedDeployment {
            uses: self.uses(),
            origins: vec![None; self.data.contracts.len()],
            deployment: self.data,
        }
    }
}

/// Why there is no plan.
#[derive(Debug)]
pub enum BlockPlanRefusal {
    /// The model refused the configuration.
    Model(ModelError),
    /// The catalog has no kernel for a node.
    Select(SelectError),
    /// A contract's buffers were not placed.
    Place(PlaceError),
    /// A value cannot be copied between the host and the device.
    Copy(CopyError),
    /// The builder cannot use the graph, the target or a chosen kernel, for this reason.
    Shape(&'static str),
}

fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

/// What the builder reads of the model.
struct Walk<'a> {
    graph: &'a GraphWire,
    policy: &'a PolicyWire,
    leaves: &'a [LeafCodecWire],
    catalog: &'a KernelCatalogWire,
    target: &'a BlockTarget,
    /// The computed nodes, in graph order.
    order: Vec<usize>,
    /// `BlockPlan::buffers`.
    buffers: Vec<BufferIxWire>,
    /// `BlockPlan::strides`.
    strides: Vec<u64>,
}

impl Walk<'_> {
    fn kind(&self, n: usize) -> Option<&OpKindWire> {
        self.graph.kinds.get(self.graph.nodes.get(n)?.op as usize)
    }

    /// The first byte of node `n`'s value in its buffer.
    fn start(&self, n: usize) -> LinearWire {
        match self.strides.get(n) {
            Some(stride) if *stride > 0 => linear(0, vec![(*stride as i64, VarWire::Param(UNIT))]),
            _ => linear(0, vec![]),
        }
    }

    /// Whether a later plan invocation of the same request reads the value of node `n`.
    fn stays(&self, n: usize) -> bool {
        let read_later = |i: &InputWire| i.lo > 0 && i.source.base.0 as usize == n;
        !matches!(self.kind(n), Some(OpKindWire::Weight))
            && self
                .graph
                .nodes
                .iter()
                .flat_map(|x| &x.inputs)
                .any(read_later)
    }

    /// What the catalog is asked for: the nodes from walk position `at` on.
    fn need(&self, at: usize) -> NeedWire<'_> {
        let op = |n: &usize| NeedOpWire {
            node: NodeIdWire {
                base: NodeIxWire(*n as u64),
                sub: 0,
            },
            mode: OpModeWire::Compute,
            steps: StepsWire::All,
            inputs: self.graph.nodes[*n]
                .inputs
                .iter()
                .map(|i| NodeIdWire {
                    base: i.source.base,
                    sub: i.source.sub,
                })
                .collect(),
            op: self.graph.nodes[*n].op,
            len: self.graph.lens[*n],
        };
        let param = |role: &str, p| (role.to_string(), p);
        NeedWire {
            policy: self.policy,
            leaves: self.leaves,
            target: self.target.device_kind.clone(),
            ops: self.order[at..].iter().map(op).collect(),
            bucket: BatchBucketWire {
                requests: 1,
                tokens: 1,
            },
            max_picked_tokens: 1,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            second_state_layout: None,
            state_layout: None,
            params: vec![
                param("rows", ROWS),
                param("words", PROMPT_TOKENS),
                param("before", BEFORE),
            ],
            rank: 0,
            device: DEVICE,
            ranks: vec![DEVICE],
        }
    }

    /// The kernel for walk position `at`, placed: buffer `n` of the frame holds node `n`'s value,
    /// by `buffers`. `bytes` grows to what the kernel says that it touches. The catalog builds the
    /// same contract each time it is asked.
    fn unit(&self, at: usize, bytes: &mut [u64]) -> Result<Placement, BlockPlanRefusal> {
        let need = self.need(at);
        let pick = self
            .catalog
            .select(&need)
            .map_err(BlockPlanRefusal::Select)?;
        let built = pick.built;
        let views = built
            .contract
            .inputs
            .iter()
            .map(|p| &p.view)
            .chain(built.contract.outputs.iter().map(|o| &o.view));
        let nodes = built
            .binding
            .inputs
            .iter()
            .chain(&built.binding.outputs)
            .map(|t| t.node.base.0);
        let mut held: Vec<Option<u64>> = vec![None; built.buffers.len()];
        for (view, n) in views.zip(nodes) {
            let cell = view
                .cells
                .first()
                .ok_or(BlockPlanRefusal::Shape("a view has no cell"))?;
            *held
                .get_mut(cell.buffer.0 as usize)
                .ok_or(BlockPlanRefusal::Shape("a view's buffer has no role"))? = Some(n);
        }
        let mut places = vec![];
        for (role, n) in built.buffers.iter().zip(held) {
            let n = n.ok_or(BlockPlanRefusal::Shape(
                "a buffer of the contract holds no graph value",
            ))?;
            let need = role.bytes.ok_or(BlockPlanRefusal::Shape(
                "a kernel does not say how much of a buffer it touches",
            ))?;
            let have = bytes.get_mut(n as usize).ok_or(BlockPlanRefusal::Shape(
                "a kernel names no node of the graph",
            ))?;
            *have = (*have).max(need);
            let buffer = *self.buffers.get(n as usize).ok_or(BlockPlanRefusal::Shape(
                "a kernel names no node of the graph",
            ))?;
            places.push(Placed {
                buffer,
                offset: self.start(n as usize),
            });
        }
        let (entry, covered) = (pick.entry.id.clone(), pick.covered);
        let (contract, mut binding) = place(built, &places).map_err(BlockPlanRefusal::Place)?;
        for t in &mut binding.inputs {
            if matches!(self.kind(t.node.base.0 as usize), Some(OpKindWire::Weight)) {
                (t.group, t.index) = (plain(linear(LOAD, vec![])), plain(linear(0, vec![])));
            }
        }
        Ok(Placement {
            contract,
            binding,
            covered,
            entry,
        })
    }
}

/// One kernel in the frame.
struct Placement {
    contract: ContractWire,
    binding: BindingWire,
    /// How many nodes of the walk it computes.
    covered: usize,
    entry: String,
}

/// A plan's parameters and allocations. Each buffer is one allocation.
struct Frame {
    params: Vec<(i64, i64)>,
    allocs: Vec<AllocWire>,
}

/// **Each parameter of `params` lies in its range**: two facts for each parameter, the one about
/// its largest value first. They hold for every argument that the plan's frame admits, and each
/// kernel of a round has them as facts that must hold before it starts.
fn in_range(params: &[(i64, i64)]) -> Vec<AssertWire> {
    let at_least_0 = |constant, times, p| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: plain(linear(
            constant,
            vec![(times, VarWire::Param(ParamIxWire(p)))],
        )),
    };
    (0..)
        .zip(params)
        .flat_map(|(p, (lo, hi))| [at_least_0(*hi, -1, p), at_least_0(-lo, 1, p)])
        .collect()
}

fn alloc(device: u64, bytes: u64) -> AllocWire {
    AllocWire {
        device,
        tiles: vec![linear(bytes as i64, vec![])],
    }
}

/// The plan that loads the weights.
struct Load {
    plan: PlanWire,
    contracts: Vec<ContractWire>,
    /// Each weight leaf with its device buffer and its host buffer.
    weights: Vec<(NodeIxWire, BufferIxWire, BufferIxWire)>,
}

/// The kernels of a round, and what they need and leave.
#[derive(Default)]
struct Round {
    units: Vec<UnitWire>,
    contracts: Vec<ContractWire>,
    kernels: Vec<String>,
    /// The values that the round finds on the device, each with the walk position and the input
    /// port that read it first.
    found: Vec<(usize, usize, usize)>,
    /// The value that the round emits, its block: the node, and the walk position and the output
    /// port that make it.
    block: Option<(usize, usize, usize)>,
}

impl Walk<'_> {
    /// The fact that input `port` of the kernel at walk position `at` relies on: the port's own
    /// view and name of the value.
    fn read(&self, at: usize, port: usize) -> Result<AssertWire, BlockPlanRefusal> {
        let unit = self.unit(at, &mut vec![0; self.graph.nodes.len()])?;
        let mut views = unit.contract.inputs.into_iter();
        let mut targets = unit.binding.inputs.into_iter();
        let (p, target) = views
            .nth(port)
            .zip(targets.nth(port))
            .ok_or(BlockPlanRefusal::Shape("a kernel changed its ports"))?;
        Ok(AssertWire::Stores {
            view: p.view,
            target,
        })
    }

    fn round(&self, bytes: &mut [u64]) -> Result<Round, BlockPlanRefusal> {
        let emitted: Vec<u64> = self
            .graph
            .stages
            .iter()
            .flat_map(|s| s.outputs.iter().copied())
            .collect();
        // The nodes that some node reads from another step.
        let kept: Vec<u64> = self
            .graph
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .filter(|i| i.lo > 0)
            .map(|i| i.source.base.0)
            .collect();
        let mut r = Round::default();
        let mut at = 0;
        while at < self.order.len() {
            let unit = self.unit(at, bytes)?;
            for (port, target) in unit.binding.inputs.iter().enumerate() {
                let n = target.node.base.0 as usize;
                if kept.contains(&(n as u64)) && !r.found.iter().any(|(m, ..)| *m == n) {
                    r.found.push((n, at, port));
                }
            }
            for (port, target) in unit.binding.outputs.iter().enumerate() {
                if emitted.contains(&target.node.base.0) {
                    r.block = Some((target.node.base.0 as usize, at, port));
                }
            }
            if unit.contract.events.iter().any(|e| !e.int_pre.is_empty()) {
                return Err(BlockPlanRefusal::Shape(
                    "a kernel asks for an integer fact, and no unit gives one",
                ));
            }
            let int_srcs = unit
                .contract
                .events
                .iter()
                .map(|_| EventSrcsWire { srcs: vec![] })
                .collect();
            r.units.push(UnitWire {
                contract: ContractIxWire(0),
                int_srcs,
                binding: unit.binding,
                stream: StreamIxWire(0),
                waits: vec![],
            });
            r.contracts.push(unit.contract);
            r.kernels.push(unit.entry);
            at += unit.covered;
        }
        Ok(r)
    }

    /// The fact that output `port` of the kernel at walk position `at` leaves.
    fn made(&self, at: usize, port: usize) -> Result<AssertWire, BlockPlanRefusal> {
        let unit = self.unit(at, &mut vec![0; self.graph.nodes.len()])?;
        let mut outputs = unit.contract.outputs.into_iter();
        let mut targets = unit.binding.outputs.into_iter();
        let (o, target) = outputs
            .nth(port)
            .zip(targets.nth(port))
            .ok_or(BlockPlanRefusal::Shape("a kernel changed its outputs"))?;
        Ok(AssertWire::Stores {
            view: o.view,
            target,
        })
    }

    /// The copy that makes `fact` true. The value starts at byte `goal_at` of the fact's buffer. It
    /// is copied, in the same form, from byte `source_at` of the buffer `source`.
    fn copied(
        &self,
        fact: impl Fn() -> Result<AssertWire, BlockPlanRefusal>,
        (source, source_at): (BufferIxWire, LinearWire),
        goal_at: LinearWire,
        bytes: u64,
        by: Copier<'_>,
    ) -> Result<CopyUnit, BlockPlanRefusal> {
        // Built once here, so that a failure is returned; the later builds are the same.
        if !matches!(fact()?, AssertWire::Stores { .. }) {
            return Err(BlockPlanRefusal::Copy(CopyError::NoValue));
        }
        let bytes =
            i64::try_from(bytes).map_err(|_| BlockPlanRefusal::Shape("a value is too large"))?;
        let none = || AssertWire::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            conclusion: plain(linear(0, vec![])),
        };
        let span = CopySpan {
            source,
            source_offset: source_at,
            destination_offset: goal_at,
            bytes: linear(bytes, vec![]),
        };
        copy(|| fact().unwrap_or_else(|_| none()), &span, by).map_err(BlockPlanRefusal::Copy)
    }

    /// The device's copy between itself and `peer`, a part of the host.
    fn device_copy(&self, peer: u64) -> Copier<'_> {
        Copier {
            device: DEVICE,
            peer: Some(peer),
            digest: &self.target.copy_digest,
        }
    }

    /// The first `n` of the nodes' buffers on the device, each as large as `bytes` and the units
    /// say.
    fn on_device(&self, bytes: &[u64], n: usize) -> Result<Vec<AllocWire>, BlockPlanRefusal> {
        let mut allocs: Vec<(u64, AllocWire)> = vec![];
        for ((buffer, b), stride) in self.buffers.iter().zip(bytes).zip(&self.strides) {
            let size = if *stride > 0 {
                stride.checked_mul(self.target.requests)
            } else {
                Some(*b)
            };
            allocs.push((
                buffer.0,
                alloc(
                    DEVICE,
                    size.filter(|n| i64::try_from(*n).is_ok()).ok_or(MANY)?,
                ),
            ));
        }
        allocs.sort_by_key(|(at, _)| *at);
        Ok(allocs.into_iter().take(n).map(|(_, a)| a).collect())
    }

    /// The parameters of a plan invocation for a request, where `before` is the range of
    /// [`BEFORE`].
    fn params(
        &self,
        max_prompt_tokens: u64,
        before: (i64, i64),
    ) -> Result<Vec<(i64, i64)>, BlockPlanRefusal> {
        let last = i64::try_from(self.target.requests).map_err(|_| MANY)? - 1;
        // One row; 1 to `max_prompt_tokens` prompt tokens; whether a round comes before; the
        // request's unit.
        Ok(vec![
            (1, 1),
            (1, i64::try_from(max_prompt_tokens).map_err(|_| LARGE)?),
            before,
            (0, last),
        ])
    }

    /// How many nodes have a value that outlives a plan invocation. Their buffers are the first
    /// ones.
    fn lasting(&self) -> usize {
        (0..self.graph.nodes.len())
            .filter(|n| self.lasts(*n))
            .count()
    }

    /// Whether node `n`'s value is a weight, or one that a later plan invocation of the same
    /// request reads.
    fn lasts(&self, n: usize) -> bool {
        matches!(self.kind(n), Some(OpKindWire::Weight)) || self.stays(n)
    }

    /// A buffer for each node: first those of the weights, in node order, then those of what is
    /// kept for a request, then the rest.
    fn number(&self) -> Vec<BufferIxWire> {
        let place = |n: &usize| {
            (
                !matches!(self.kind(*n), Some(OpKindWire::Weight)),
                !self.lasts(*n),
                *n,
            )
        };
        let mut order: Vec<usize> = (0..self.graph.nodes.len()).collect();
        order.sort_by_key(place);
        let mut buffers = vec![BufferIxWire(0); order.len()];
        for (at, n) in order.into_iter().enumerate() {
            buffers[n] = BufferIxWire(at as u64);
        }
        buffers
    }

    /// The plan of a request's first execution. It takes in the prompt, up to `max_prompt_tokens`
    /// tokens, and computes nothing.
    fn input(
        &self,
        max_prompt_tokens: u64,
    ) -> Result<(PlanWire, Vec<ContractWire>), BlockPlanRefusal> {
        let mut bytes = vec![0; self.graph.nodes.len()];
        let r = self.round(&mut bytes)?;
        let prompt = |(n, ..): &&(usize, usize, usize)| {
            matches!(self.kind(*n), Some(OpKindWire::ClientInput))
        };
        let (n, at, port) = *r
            .found
            .iter()
            .find(prompt)
            .ok_or(BlockPlanRefusal::Shape("no kernel reads the prompt"))?;
        let mut allocs = self.on_device(&bytes, self.lasting())?;
        // After the buffers that last: the execution's inbox and the staging buffer.
        let [inbox, staging] = [0, 1].map(|i| BufferIxWire(allocs.len() as u64 + i));
        allocs.extend([alloc(HOST, bytes[n]), alloc(HOST, bytes[n])]);
        let frame = Frame {
            params: self.params(max_prompt_tokens, (0, 0))?,
            allocs,
        };
        let zero = || linear(0, vec![]);
        let host = Copier {
            device: HOST,
            peer: None,
            digest: &self.target.host_copy_digest,
        };
        let staged = || Ok(in_buffer(self.read(at, port)?, staging));
        let fill = self.copied(staged, (inbox, zero()), zero(), bytes[n], host)?;
        let there = || self.read(at, port);
        let up = self.copied(
            there,
            (staging, zero()),
            self.start(n),
            bytes[n],
            self.device_copy(HOST),
        )?;
        let plan = record_plan(
            vec![fill.unit, up.unit],
            1,
            (vec![fill.source_fact], vec![there()?]),
            frame,
        );
        Ok((plan, vec![fill.contract, up.contract]))
    }

    /// The plan of a round. It finds the prompt and, except in a request's first round, the block
    /// of the round before.
    fn one_round(
        &self,
        max_prompt_tokens: u64,
    ) -> Result<(PlanWire, Vec<ContractWire>, Vec<String>), BlockPlanRefusal> {
        let mut bytes = vec![0; self.graph.nodes.len()];
        let mut r = self.round(&mut bytes)?;
        let mut allocs = self.on_device(&bytes, bytes.len())?;
        // After the nodes' buffers: the block on the host.
        let outbox = BufferIxWire(allocs.len() as u64);
        let (mut entry, mut exit) = (vec![], vec![]);
        let (block, at, port) = r
            .block
            .ok_or(BlockPlanRefusal::Shape("no kernel makes the block"))?;
        allocs.push(alloc(READER, bytes[block]));
        let frame = Frame {
            params: self.params(max_prompt_tokens, (0, 1))?,
            allocs,
        };
        // The kernels are all of the round's units so far.
        for (unit, contract) in r.units.iter_mut().zip(&mut r.contracts) {
            if let (Some(event), Some(from)) =
                (contract.events.first_mut(), unit.int_srcs.first_mut())
            {
                event.int_pre = in_range(&frame.params);
                from.srcs = event.int_pre.iter().map(|_| SrcWire::Args).collect();
            }
        }
        let (from, there) = ((self.buffers[block], self.start(block)), || {
            Ok(in_buffer(self.made(at, port)?, outbox))
        });
        let back = self.copied(
            there,
            from,
            linear(0, vec![]),
            bytes[block],
            self.device_copy(READER),
        )?;
        // The host reads what the copy wrote, after the unit before it, which is the copy.
        let (mut read, contract) = host_read(&back.contract, READER, &self.target.host_read_digest);
        r.units.push(back.unit);
        r.contracts.push(back.contract);
        read.stream = StreamIxWire(1);
        read.waits.push(UnitIxWire(r.units.len() as u64 - 1));
        r.units.push(read);
        r.contracts.push(contract);
        for (n, at, port) in std::mem::take(&mut r.found) {
            entry.push(self.read(at, port)?);
            if matches!(
                self.kind(n),
                Some(OpKindWire::ClientInput | OpKindWire::Weight)
            ) {
                exit.push(self.read(at, port)?);
            }
        }
        // The block, where the next round reads it and where the host reads it.
        exit.push(self.made(at, port)?);
        exit.push(back.destination_fact);
        Ok((
            record_plan(r.units, 2, (entry, exit), frame),
            r.contracts,
            r.kernels,
        ))
    }

    /// The fact that `Walk::read` gives for a weight, in the form for the plan that loads it:
    /// that plan has no rows, and the weight is the value of one step.
    fn loaded(&self, at: usize, port: usize) -> Result<AssertWire, BlockPlanRefusal> {
        let mut fact = self.read(at, port)?;
        if let AssertWire::Stores { view, .. } = &mut fact {
            *view
                .bounds
                .first_mut()
                .ok_or(BlockPlanRefusal::Shape("a weight's view has no coordinate"))? =
                linear(1, vec![]);
        }
        Ok(fact)
    }

    /// The plan of a run's first execution. A weight is copied by two units: the host copies it
    /// from its host buffer to a staging slot, on the host's own stream, and the device, which
    /// waits for that, copies the slot.
    fn load(&self) -> Result<Load, BlockPlanRefusal> {
        let mut bytes = vec![0; self.graph.nodes.len()];
        let r = self.round(&mut bytes)?;
        let (mut units, mut contracts, mut weights) = (vec![], vec![], vec![]);
        let mut allocs = self.on_device(&bytes, self.lasting())?;
        let (mut entry, mut exit) = (vec![], vec![]);
        for (n, at, port) in r.found {
            if !matches!(self.kind(n), Some(OpKindWire::Weight)) {
                continue;
            }
            // Each weight's host buffer and its slot, after the buffers that last.
            let device = self.buffers[n];
            let [host, slot] = [0, 1].map(|i| BufferIxWire(allocs.len() as u64 + i));
            let zero = || linear(0, vec![]);
            let own = Copier {
                device: HOST,
                peer: None,
                digest: &self.target.host_copy_digest,
            };
            let staged = || Ok(in_buffer(self.loaded(at, port)?, slot));
            let mut fill = self.copied(staged, (host, zero()), zero(), bytes[n], own)?;
            let there = || self.loaded(at, port);
            let mut up = self.copied(
                there,
                (slot, zero()),
                zero(),
                bytes[n],
                self.device_copy(HOST),
            )?;
            fill.unit.stream = StreamIxWire(1);
            up.unit.waits.push(UnitIxWire(units.len() as u64));
            units.extend([fill.unit, up.unit]);
            contracts.extend([fill.contract, up.contract]);
            entry.push(fill.source_fact);
            exit.push(self.loaded(at, port)?);
            weights.push((NodeIxWire(n as u64), device, host));
            allocs.extend([alloc(HOST, bytes[n]), alloc(HOST, bytes[n])]);
        }
        // One row, as in every plan: a round's facts about the weights have this count as a bound.
        let frame = Frame {
            params: vec![(1, 1)],
            allocs,
        };
        Ok(Load {
            plan: record_plan(units, 2, (entry, exit), frame),
            contracts,
            weights,
        })
    }
}

/// `fact`, about the same value at the start of `buffer`, which is not divided into units.
fn in_buffer(mut fact: AssertWire, buffer: BufferIxWire) -> AssertWire {
    if let AssertWire::Stores { view, .. } = &mut fact {
        for c in view.cells.iter_mut().chain(&mut view.write_units) {
            c.buffer = buffer;
            c.offset
                .linear
                .terms
                .retain(|(_, v)| !matches!(v, VarWire::Param(p) if *p == UNIT));
        }
    }
    fact
}

/// A plan on `streams` streams, with one buffer in each allocation, from its `entry` facts to its
/// `exit` facts. No exit fact is an integer fact.
fn record_plan(
    units: Vec<UnitWire>,
    streams: u64,
    (entry, exit): (Vec<AssertWire>, Vec<AssertWire>),
    Frame { params, allocs }: Frame,
) -> PlanWire {
    let buffers = (0..allocs.len() as u64)
        .map(|alloc| BufferWire {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    PlanWire {
        units,
        streams,
        // The source of an exit fact is read only for integer facts.
        exit_srcs: exit.iter().map(|_| SrcWire::Entry(0)).collect(),
        entry,
        exit,
        frame: FrameWire {
            params,
            allocs,
            buffers,
        },
        captured: None,
        hints: vec![],
    }
}

/// Refuses a graph that does not have the form that [`build`] asks for, and says what is wrong with
/// it. The walk relies on that whole form, and would silently leave out a second value of a kind.
fn of_the_form(g: &GraphWire) -> Result<(), BlockPlanRefusal> {
    let no = |why| Err(BlockPlanRefusal::Shape(why));
    if g.lens.len() != g.nodes.len() {
        return no("the graph has not one length for each node");
    }
    let Some(kinds) = g
        .nodes
        .iter()
        .map(|n| g.kinds.get(n.op as usize))
        .collect::<Option<Vec<_>>>()
    else {
        return no("a node names no row of the operators");
    };
    if kinds
        .iter()
        .filter(|k| matches!(k, OpKindWire::ClientInput))
        .count()
        != 1
    {
        return no("the graph has not one input of the client");
    }
    let mut given = g.stages.iter().flat_map(|s| &s.outputs);
    let (Some(block), None) = (given.next(), given.next()) else {
        return no("the graph gives out not one value");
    };
    for (at, i) in g
        .nodes
        .iter()
        .enumerate()
        .flat_map(|(at, n)| n.inputs.iter().map(move |i| (at, i)))
    {
        let from = i.source.base.0;
        let Some(kind) = kinds.get(from as usize) else {
            return no("a node reads one that is not there");
        };
        match kind {
            OpKindWire::Weight if i.lo == 0 => return no("a weight is not on a load step"),
            OpKindWire::Weight | OpKindWire::ClientInput => {}
            _ if i.lo > 0 && from != *block => {
                return no("a later record reads a value that is neither the prompt nor the block")
            }
            _ if i.lo == 0 && from as usize >= at => {
                return no("a node reads one of its step that does not come before it")
            }
            _ => {}
        }
    }
    Ok(())
}

/// **The plans of a model given by its own graph** on `t`, with kernels from `catalog`.
/// `max_prompt_tokens` is the largest number of prompt tokens.
///
/// The graph has its weights on a load step (`coral_plan_schema::load::with_load_step`), one client
/// input, the prompt token, and one value that a stage emits, the block. A request keeps these two
/// in a unit of its own and nothing else, so no other value may be read from an earlier step. A
/// node comes after the nodes of its own step that it reads. No kernel may ask for an integer fact.
/// This builder is untrusted: the plan verifier checks the plans.
///
/// # Errors
/// The graph has another form, `max_prompt_tokens` or the target's number of requests is 0, the
/// catalog has no kernel for a node or one that this builder cannot place, or a value is too large.
pub fn build(
    reference: ReferenceModelWire,
    catalog: &KernelCatalogWire,
    t: &BlockTarget,
    max_prompt_tokens: u64,
) -> Result<BlockPlan, BlockPlanRefusal> {
    let ReferenceModelWire {
        data:
            ModelWire {
                graph,
                ops,
                decode,
                leaves,
                ..
            },
        codecs,
    } = reference;
    let policy = PolicyWire {
        ops,
        codecs,
        decode,
        laws: vec![],
        parts: vec![],
    };
    let leaf = |n: &NodeWire| {
        matches!(
            graph.kinds.get(n.op as usize),
            Some(OpKindWire::ClientInput | OpKindWire::Weight) | None
        )
    };
    let order = (0..graph.nodes.len())
        .filter(|n| !leaf(&graph.nodes[*n]))
        .collect();
    if t.requests < 1 {
        return Err(BlockPlanRefusal::Shape("no request may be under way"));
    }
    if max_prompt_tokens < 1 {
        return Err(BlockPlanRefusal::Shape("a prompt may have no token"));
    }
    of_the_form(&graph)?;
    let mut walk = Walk {
        graph: &graph,
        policy: &policy,
        leaves: &leaves,
        catalog,
        target: t,
        order,
        buffers: vec![],
        strides: vec![],
    };
    walk.buffers = walk.number();
    let mut bytes = vec![0; graph.nodes.len()];
    walk.round(&mut bytes)?;
    let stride = |(n, b): (usize, &u64)| {
        if walk.stays(n) {
            b.checked_next_multiple_of(UNIT_ALIGN)
        } else {
            Some(0)
        }
    };
    let strides: Option<Vec<u64>> = bytes.iter().enumerate().map(stride).collect();
    let strides = strides
        .filter(|all| all.iter().all(|s| i64::try_from(*s).is_ok()))
        .ok_or(LARGE)?;
    walk.strides = strides.clone();
    let (buffers, lasting) = (walk.buffers.clone(), walk.lasting());
    let (input, mut contracts) = walk.input(max_prompt_tokens)?;
    let (round, mut more, kernels) = walk.one_round(max_prompt_tokens)?;
    let Load {
        plan: load,
        contracts: mut copies,
        weights,
    } = walk.load()?;
    contracts.append(&mut more);
    contracts.append(&mut copies);
    let mut plans = vec![input, round, load];
    for (i, u) in plans.iter_mut().flat_map(|p| &mut p.units).enumerate() {
        u.contract = ContractIxWire(i as u64);
    }
    number_kernels(&mut contracts);
    let device = |kind, ordinal| DeviceWire {
        node: 0,
        kind,
        ordinal,
    };
    let gpu = DeviceKindWire::Device {
        backend: t.backend.clone(),
    };
    let devices = vec![
        device(DeviceKindWire::Host, 0),
        device(gpu, 0),
        device(DeviceKindWire::Host, 1),
    ];
    let cert = graph.nodes.iter().map(|_| RewriteWire::Identity).collect();
    // Each is the first buffer after those that the plan shares: a round's block on the host, and
    // the inbox of the input plan.
    let [block, prompt] = [graph.nodes.len(), lasting].map(|n| BufferIxWire(n as u64));
    let data = DeploymentWire {
        policy,
        devices,
        reference_graph: graph,
        cert,
        contracts,
        plans,
    };
    Ok(BlockPlan {
        data,
        kernels,
        buffers,
        lasting,
        strides,
        block,
        prompt,
        weights,
        max_prompt_tokens,
    })
}

/// Gives launches of the same code object the same kernel number.
fn number_kernels(contracts: &mut [ContractWire]) {
    let mut seen: Vec<Vec<u8>> = vec![];
    for l in contracts
        .iter_mut()
        .flat_map(|k| &mut k.events)
        .flat_map(|e| &mut e.launches)
    {
        let at = seen
            .iter()
            .position(|d| *d == l.digest)
            .unwrap_or(seen.len());
        if at == seen.len() {
            seen.push(l.digest.clone());
        }
        l.kernel = at as u64;
    }
}
