//! The plans of a model whose steps read no earlier step, on one device: a plan for one token of
//! each of a few requests a record (one, unless the caller asks for more), and one that loads the
//! weights.
//!
//! The builder walks the graph in order and asks the catalog for the kernel of what comes next.
//! Every value has a buffer of its own. The record's inputs come first: the host fills a slot from
//! the inbox, and the device copies the slot, one input after another. Last, what the record gives
//! goes back to the host, and the host reads it.
use coral_plan_schema::declared::OpModeWire;
use crate::read::checked;
use crate::tiny::copy::{copy, fill, host_read, read_back};
use coral_cpu_kernels::{catalog, TARGET};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::model::{LeafCodecWire, ModelWire, ReferenceModelWire};
use coral_plan_schema::kernel::{
    ItemFormWire, NeedOpWire, NeedWire, PartNeedWire, BatchBucketWire, StepsWire,
};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::select::{ChosenKernel, SelectError};
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::place::{place, PlaceError, Placed};

/// The frame parameter with the record's rows: at least one, one a request.
const ROWS: ParamIxWire = ParamIxWire(0);
/// The device the kernels run on.
pub const DEVICE: u64 = 1;
/// The host.
pub const HOST: u64 = 0;
/// The host again, as the one that reads what a record gives.
pub const READER: u64 = 2;

/// The deployment, with what a run needs to know of it.
pub struct Tiny {
    /// What `verify_plan` checks: the plan that serves, then the one that runs once at the start
    /// and loads the weights.
    pub data: DeploymentData,
    /// The reading host's buffer for the graph's output, in the plan that serves.
    pub outbox: BufferIx,
    /// The host's buffer for each client input node, in the plan that serves: the record's block of
    /// the inbox, which holds what the client and the engine give it.
    pub inputs: Vec<(u64, BufferIx)>,
    /// The nodes of the weights, in the order in which the load plan copies them: its units `2 * i`
    /// and `2 * i + 1` bring weight `i` from the host's buffer `nodes + i` (`nodes`: how many the
    /// graph has), through a staging slot, to the buffer numbered as its node, where both plans
    /// hold it.
    pub weights: Vec<u64>,
}

/// Why there is no plan.
#[derive(Debug)]
pub enum NoPlan {
    /// The catalog has no kernel for a node.
    Select(SelectError),
    /// A contract's buffers were not placed.
    Place(PlaceError),
    /// The builder does not handle this graph, for this cause.
    Shape(&'static str),
}

impl From<PlaceError> for NoPlan {
    fn from(e: PlaceError) -> NoPlan {
        NoPlan::Place(e)
    }
}

fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// What the builder reads of the graph.
struct Walk<'a> {
    graph: &'a GraphWire,
    policy: &'a PolicyWire,
    /// The number formats of the client's inputs and of the output.
    leaves: &'a [LeafCodecWire],
    /// The computed nodes, in graph order.
    order: Vec<usize>,
    /// The client's input nodes.
    inputs: Vec<usize>,
    output: usize,
    /// The most rows a record has.
    rows: u64,
}

impl<'a> Walk<'a> {
    fn new(
        graph: &'a GraphWire,
        policy: &'a PolicyWire,
        leaves: &'a [LeafCodecWire],
        rows: u64,
    ) -> Result<Walk<'a>, NoPlan> {
        // A weight is read from the step before, the load.
        if graph
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .any(|i| i.lo == 0 && i.hi != Some(1))
        {
            return Err(NoPlan::Shape("a step reads an earlier one"));
        }
        if graph
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .any(|i| i.pick != PickWire::Each)
        {
            return Err(NoPlan::Shape("a step reads the ends of blocks"));
        }
        let kind = |n: &usize| graph.kinds.get(graph.nodes[*n].op as usize);
        let of = |leaf: fn(&OpKindWire) -> bool| {
            (0..graph.nodes.len())
                .filter(|n| kind(n).is_some_and(leaf))
                .collect()
        };
        let order = of(|k| !matches!(k, OpKindWire::ClientInput | OpKindWire::Weight));
        let inputs = of(|k| matches!(k, OpKindWire::ClientInput));
        let mut outputs = graph.stages.iter().flat_map(|s| &s.outputs);
        let (Some(output), None) = (outputs.next(), outputs.next()) else {
            return Err(NoPlan::Shape(
                "the model has another number of outputs than one",
            ));
        };
        Ok(Walk {
            graph,
            policy,
            leaves,
            order,
            inputs,
            output: *output as usize,
            rows,
        })
    }

    fn is_weight(&self, n: usize) -> bool {
        matches!(
            self.graph.kinds[self.graph.nodes[n].op as usize],
            OpKindWire::Weight
        )
    }

    /// The host's two buffers for client input number `i`: the slot that the device copies from,
    /// and the block of the inbox that the host fills the slot from. They come after the nodes'
    /// buffers; the output's, at the reading host, is the last.
    fn on_host(&self, i: usize) -> (BufferIxWire, BufferIxWire) {
        let slot = (self.graph.nodes.len() + 2 * i) as u64;
        (BufferIxWire(slot), BufferIxWire(slot + 1))
    }

    fn outbox(&self) -> BufferIxWire {
        self.on_host(self.inputs.len()).0
    }

    /// The bytes of node `n`'s value, one a row, or one in all for a weight. A number has 4 bytes,
    /// or 8 where the model's row for a client's input or the output says so.
    fn bytes(&self, n: usize) -> u64 {
        let wide = self
            .leaves
            .iter()
            .any(|l| l.node.0 == n as u64 && l.codec.id == "coral/i64");
        let rows = if self.is_weight(n) { 1 } else { self.rows };
        rows * self.graph.lens[n] * if wide { 8 } else { 4 }
    }

    /// The kernel for walk position `at`, placed, and how many nodes of the walk it computes. The
    /// catalog builds the same contract each time it is asked.
    fn unit(&self, at: usize) -> Result<(ContractWire, BindingWire, usize), NoPlan> {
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
                .map(|i| i.source.clone())
                .collect(),
            op: self.graph.nodes[*n].op,
            len: self.graph.lens[*n],
        };
        let need = NeedWire {
            policy: self.policy,
            leaves: self.leaves,
            target: TARGET.to_string(),
            ops: self.order[at..].iter().map(op).collect(),
            bucket: BatchBucketWire {
                requests: self.rows,
                tokens: self.rows,
            },
            max_picked_tokens: self.rows,
            item: ItemFormWire::Row,
            part: PartNeedWire::Whole,
            second_state_layout: None,
            state_layout: None,
            params: vec![("rows".to_string(), ROWS)],
            rank: 0,
            device: DEVICE,
            ranks: vec![DEVICE],
        };
        let catalog = catalog();
        let pick = catalog.select(&need).map_err(NoPlan::Select)?;
        let (places, covered) = (places(&pick)?, pick.covered);
        let (contract, binding) = place(pick.built, &places)?;
        Ok((contract, binding, covered))
    }

    /// The frame: buffer `n` holds node `n`'s value.
    fn frame(&self) -> FrameWire {
        let alloc = |device, n| AllocWire {
            device,
            tiles: vec![linear(self.bytes(n) as i64, vec![])],
        };
        let mut allocs: Vec<AllocWire> = (0..self.graph.nodes.len())
            .map(|n| alloc(DEVICE, n))
            .collect();
        for n in &self.inputs {
            // The slot, then the inbox's block.
            allocs.extend([alloc(HOST, *n), alloc(HOST, *n)]);
        }
        allocs.push(alloc(READER, self.output));
        let buffers = (0..allocs.len() as u64)
            .map(|alloc| BufferWire {
                alloc,
                first: 0,
                count: 1,
            })
            .collect();
        FrameWire {
            params: vec![(1, self.rows as i64)],
            buffers,
            allocs,
        }
    }
}

/// Where each buffer of `pick`'s contract goes: the buffer of the value it holds.
fn places(pick: &ChosenKernel<'_>) -> Result<Vec<Placed>, NoPlan> {
    let (k, b) = (&pick.built.contract, &pick.built.binding);
    let views = k
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(k.outputs.iter().map(|o| &o.view));
    let mut out: Vec<Option<Placed>> = pick.built.buffers.iter().map(|_| None).collect();
    for (view, target) in views.zip(b.inputs.iter().chain(&b.outputs)) {
        let cell = view
            .cells
            .first()
            .ok_or(NoPlan::Shape("a view has no cell"))?;
        let slot = out
            .get_mut(cell.buffer.0 as usize)
            .ok_or(NoPlan::Shape("a view's buffer has no role"))?;
        *slot = Some(Placed::whole(BufferIxWire(target.node.base.0)));
    }
    out.into_iter().collect::<Option<_>>().ok_or(NoPlan::Shape(
        "a buffer of the contract holds no graph value",
    ))
}

/// The plan for one row of each request, with its contracts.
fn plan(w: &Walk<'_>) -> Result<(PlanWire, Vec<ContractWire>), NoPlan> {
    let codecs = &w.policy.codecs;
    let (mut copies, mut kernels) = (vec![], vec![]);
    let (mut entry, mut exit) = (vec![], vec![]);
    // What the kernels ask of the integers.
    let mut ints = vec![];
    let mut stated = vec![false; w.graph.nodes.len()];
    let mut at = 0;
    while at < w.order.len() {
        let (contract, binding, covered) = w.unit(at)?;
        // The facts at the plan's ends are the ports' own views and targets, so they are taken from
        // the same contract, built again.
        let (facts, names, _) = w.unit(at)?;
        for (port, target) in facts.inputs.into_iter().zip(names.inputs) {
            let n = target.node.base.0 as usize;
            if stated[n] || w.order.contains(&n) {
                continue;
            }
            stated[n] = true;
            let mut fact = AssertWire::Stores {
                view: port.view,
                target,
            };
            if w.is_weight(n) {
                // About the one step that loaded it, whatever the record's rows.
                if let AssertWire::Stores { view, .. } = &mut fact {
                    view.bounds[0] = linear(1, vec![]);
                }
                exit.push(fact.clone());
            }
            if let Some(i) = w.inputs.iter().position(|m| *m == n) {
                let (bytes, (slot, inbox)) = (w.bytes(n), w.on_host(i));
                let (upload, uploads, in_slot) = copy(&fact, slot, bytes, codecs)?;
                let (fills, filled, in_inbox) = fill(&in_slot, inbox, bytes, codecs)?;
                copies.extend([(fills, filled), (upload, uploads)]);
                fact = in_inbox;
            }
            entry.push(fact);
        }
        // The first copy to the device, unit 1, leaves every integer fact that a kernel asks for,
        // word for word.
        let mut int_srcs = vec![];
        for e in facts.events {
            let post = |index| SrcWire::Post {
                unit: 1,
                event: 0,
                index,
            };
            let from = ints.len() as u64;
            ints.extend(e.int_pre);
            int_srcs.push(EventSrcsWire {
                srcs: (from..ints.len() as u64).map(post).collect(),
            });
        }
        let unit = UnitWire {
            contract: ContractIxWire(0),
            int_srcs,
            binding,
            stream: StreamIxWire(0),
            waits: vec![],
        };
        kernels.push((unit, contract));
        for (out, target) in facts.outputs.into_iter().zip(names.outputs) {
            if target.node.base.0 as usize == w.output {
                exit.push(AssertWire::Stores {
                    view: out.view,
                    target,
                });
            }
        }
        at += covered;
    }
    if copies.len() != 2 * w.inputs.len() {
        return Err(NoPlan::Shape("no kernel reads one of the model's inputs"));
    }
    let (_, upload) = copies
        .get_mut(1)
        .ok_or(NoPlan::Shape("the model has no input"))?;
    upload.events[0].int_post = ints;
    let given = exit
        .pop()
        .ok_or(NoPlan::Shape("no kernel computes the model's output"))?;
    let (back, copied, on_host) = read_back(&given, w.outbox(), w.bytes(w.output), codecs)?;
    let (read, reads) = host_read(&copied, UnitIxWire((copies.len() + kernels.len()) as u64));
    exit.push(on_host);
    let filled = copies.len();
    let all = copies
        .into_iter()
        .chain(kernels)
        .chain([(back, copied), (read, reads)]);
    let (mut units, contracts): (Vec<UnitWire>, Vec<ContractWire>) = all.unzip();
    for (i, unit) in units.iter_mut().enumerate() {
        unit.contract = ContractIxWire(i as u64);
    }
    // Only an integer fact's source is read, and every exit fact here is a value.
    let exit_srcs = exit.iter().map(|_| SrcWire::Entry(0)).collect();
    for (i, unit) in units.iter_mut().enumerate().take(filled) {
        // The host fills a slot on its own stream, and the upload after it waits for that fill.
        if i % 2 == 0 {
            unit.stream = StreamIxWire(1);
        } else {
            unit.waits = vec![UnitIxWire(i as u64 - 1)];
        }
    }
    // The device's stream, the host's and the reading host's.
    let plan = PlanWire {
        units,
        streams: 3,
        entry,
        exit,
        exit_srcs,
        frame: w.frame(),
        captured: None,
        hints: vec![],
    };
    Ok((plan, contracts))
}

/// The bytes of a load plan's buffer that it does not use.
const UNUSED: i64 = 256;

/// The load plan, which runs once at the start. The host copies each weight from its host buffer to
/// a staging slot, and the device, which waits for that, copies the slot. Every later record finds
/// the weights where this plan left them, in buffers of the same number: the plan's first buffers
/// are one a graph node, as a serving plan's, though it uses the weights' only. `serving` is the
/// serving plan's entry facts, which say how each weight must lie; the contracts get numbers from
/// `first` on.
fn load_plan(
    w: &Walk<'_>,
    serving: &[AssertWire],
    first: usize,
) -> Result<(PlanWire, Vec<ContractWire>, Vec<u64>), NoPlan> {
    let (mut units, mut contracts, mut weights) = (vec![], vec![], vec![]);
    let (mut entry, mut exit) = (vec![], vec![]);
    let place = |device, bytes| AllocWire {
        device,
        tiles: vec![linear(bytes, vec![])],
    };
    let nodes = w.graph.nodes.len();
    let bytes_of = |n| {
        if w.is_weight(n) {
            w.bytes(n) as i64
        } else {
            UNUSED
        }
    };
    let mut allocs: Vec<AllocWire> = (0..nodes).map(|n| place(DEVICE, bytes_of(n))).collect();
    for fact in serving {
        let AssertWire::Stores { target, .. } = fact else {
            continue;
        };
        let n = target.node.base.0 as usize;
        if w.is_weight(n) {
            exit.push(fact.clone());
            weights.push(n as u64);
        }
    }
    // The weights' host buffers, then their slots.
    for _ in 0..2 {
        allocs.extend(
            weights
                .iter()
                .map(|n| place(HOST, w.bytes(*n as usize) as i64)),
        );
    }
    for (i, (fact, n)) in exit.iter().zip(&weights).enumerate() {
        let [host, slot] = [i, i + weights.len()].map(|b| BufferIxWire((nodes + b) as u64));
        let (bytes, codecs) = (w.bytes(*n as usize), &w.policy.codecs);
        let (mut upload, uploads, in_slot) = copy(fact, slot, bytes, codecs)?;
        let (mut fills, filled, before) = fill(&in_slot, host, bytes, codecs)?;
        // The host's units run on its own stream.
        fills.stream = StreamIxWire(1);
        upload.waits = vec![UnitIxWire(units.len() as u64)];
        units.extend([fills, upload]);
        contracts.extend([filled, uploads]);
        entry.push(before);
    }
    for (i, unit) in units.iter_mut().enumerate() {
        unit.contract = ContractIxWire((first + i) as u64);
    }
    let buffers = (0..allocs.len() as u64)
        .map(|alloc| BufferWire {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    let exit_srcs = exit.iter().map(|_| SrcWire::Entry(0)).collect();
    let frame = FrameWire {
        params: vec![],
        buffers,
        allocs,
    };
    Ok((
        PlanWire {
            units,
            streams: 2,
            entry,
            exit,
            exit_srcs,
            frame,
            captured: None,
            hints: vec![],
        },
        contracts,
        weights,
    ))
}

/// The deployment of `model` on the CPU, one row a record.
pub fn build(model: ReferenceModelWire) -> Result<Tiny, NoPlan> {
    build_rows(model, 1)
}

/// The deployment of `model` on the CPU, up to `rows` rows a record, each of its own request.
pub fn build_rows(model: ReferenceModelWire, rows: u64) -> Result<Tiny, NoPlan> {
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
    } = model;
    let policy = PolicyWire {
        ops,
        codecs,
        decode,
        laws: vec![],
        parts: vec![],
    };
    let w = Walk::new(&graph, &policy, &leaves, rows)?;
    let (serving, mut contracts) = plan(&w)?;
    let (load, loads, weights) = load_plan(&w, &serving.entry, contracts.len())?;
    contracts.extend(loads);
    number_kernels(&mut contracts);
    let mut plans = vec![serving, load];
    for p in &mut plans {
        p.hints = pieces(p, &contracts);
    }
    let outbox = w.outbox();
    let inputs = w
        .inputs
        .iter()
        .enumerate()
        .map(|(i, n)| (*n as u64, BufferIx(w.on_host(i).1 .0)))
        .collect();
    let cert = graph.nodes.iter().map(|_| RewriteWire::Identity).collect();
    let device = |kind, ordinal| DeviceWire {
        node: 0,
        kind,
        ordinal,
    };
    let devices = vec![
        device(DeviceKindWire::Host, 0),
        device(
            DeviceKindWire::Device {
                backend: TARGET.to_string(),
            },
            0,
        ),
        device(DeviceKindWire::Host, 1),
    ];
    let data = DeploymentWire {
        policy,
        devices,
        reference_graph: graph,
        cert,
        contracts,
        plans,
    };
    Ok(Tiny {
        data: checked(&data),
        outbox: BufferIx(outbox.0),
        inputs,
        weights,
    })
}

/// Launches of one code object get one kernel number.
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
