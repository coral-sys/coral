//! A schedule, written down as a deployment in Coral's plain data. Nothing is decided here: order,
//! streams, waits and slots are the schedule's.
//!
//! **The plan that serves.** For each of the client's inputs the host's code fills a buffer from
//! the record's inbox, on stream 1, and the device copies it, on stream 0. Then come the schedule's
//! launches. Last, the device copies the token to the reading host, whose code reads it on
//! stream 2.
//!
//! **The plan that loads** the weights runs once, before all others, and leaves each weight where
//! the other plan reads it.
use crate::contract::{copy, host_read, number, rows, Mover, Values, Work, DEVICE, HOST, READER};
use crate::schedule::{output, Schedule};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, StreamIxWire, UnitIxWire};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::pieces::pieces;
use std::collections::BTreeMap;

/// The stream on which the host's code fills buffers.
const FILLS: u64 = 1;
/// The stream on which the reading host's code reads.
const READS: u64 = 2;
/// The bytes of a buffer that a plan has and does not use.
const UNUSED: u64 = 256;

/// The number in the plan of the schedule's stream `s`: the first is 0, and the others come after
/// the hosts'.
fn device_stream(s: usize) -> u64 {
    if s == 0 {
        0
    } else {
        s as u64 + READS
    }
}

/// A frame without buffers.
fn frame(params: Vec<(i64, i64)>) -> FrameWire {
    FrameWire {
        params,
        allocs: vec![],
        buffers: vec![],
    }
}

/// One more buffer, an allocation of its own.
fn buffer(frame: &mut FrameWire, device: u64, bytes: u64) -> BufferIxWire {
    let alloc = frame.allocs.len() as u64;
    frame.allocs.push(AllocWire {
        device,
        tiles: vec![number(bytes)],
    });
    frame.buffers.push(BufferWire {
        alloc,
        first: 0,
        count: 1,
    });
    BufferIxWire(alloc)
}

/// The units of the plan that is being written, and the contracts of all plans.
#[derive(Default)]
struct Written {
    units: Vec<UnitWire>,
    contracts: Vec<ContractWire>,
}

impl Written {
    fn unit(
        &mut self,
        (contract, binding): Work,
        stream: u64,
        waits: Vec<UnitIxWire>,
    ) -> UnitIxWire {
        let at = UnitIxWire(self.units.len() as u64);
        let number = ContractIxWire(self.contracts.len() as u64);
        let int_srcs = vec![EventSrcsWire { srcs: vec![] }];
        self.units.push(UnitWire {
            contract: number,
            binding,
            stream: StreamIxWire(stream),
            waits,
            int_srcs,
        });
        self.contracts.push(contract);
        at
    }

    /// The plan of the units so far. `pieces` is Coral's: it writes the hints by which the verifier
    /// follows a read whose source has other bounds than the read, here each weight's. It looks at
    /// the finished plan and changes nothing of it.
    fn plan(
        &mut self,
        streams: u64,
        frame: FrameWire,
        entry: Vec<AssertWire>,
        exit: Vec<AssertWire>,
    ) -> PlanWire {
        let units = std::mem::take(&mut self.units);
        // Only a fact about integers needs its source named, and these are about values.
        let exit_srcs = exit.iter().map(|_| SrcWire::Entry(0)).collect();
        let mut plan = PlanWire {
            units,
            streams,
            entry,
            exit,
            exit_srcs,
            frame,
            captured: None,
            hints: vec![],
        };
        plan.hints = pieces(&plan, &self.contracts);
        plan
    }
}

/// **The deployment of `model` by `schedule`**: the plan that serves, then the plan that loads.
///
/// # Errors
/// The schedule is not one of this model, or the graph has a form that this planner does not know.
pub fn write(model: &ReferenceModelWire, schedule: &Schedule) -> Result<DeploymentWire, String> {
    let (values, graph) = (Values(model), &model.data.graph);
    let weights: Vec<u64> = model.data.weights.iter().map(|w| w.node.0).collect();
    let nodes = 0..graph.nodes.len() as u64;
    let inputs: Vec<u64> = nodes
        .filter(|n| values.is(*n, &OpKindWire::ClientInput))
        .collect();
    let token = output(graph)?;
    let mut w = Written::default();

    // The device's buffers: the weights, the client's inputs, the token, and the schedule's slots.
    let mut at = frame(vec![(1, 1)]);
    let mut place: BTreeMap<u64, BufferIxWire> = BTreeMap::new();
    for n in weights.iter().chain(&inputs).chain([&token]) {
        place.insert(*n, buffer(&mut at, DEVICE, values.bytes(*n)?));
    }
    let slots: Vec<BufferIxWire> = schedule
        .slots
        .iter()
        .map(|bytes| buffer(&mut at, DEVICE, *bytes))
        .collect();
    for (n, slot) in &schedule.place {
        place.insert(
            *n,
            *slots
                .get(*slot)
                .ok_or("the schedule names a slot that it does not have")?,
        );
    }
    let on_device = at.buffers.len();

    let mut kept = vec![];
    for n in &weights {
        kept.push(values.stored(*n, place[n], number(1))?);
    }
    let mut entry: Vec<AssertWire> = kept.iter().map(|value| value.clone().fact()).collect();
    let mut exit = entry.clone();
    let mut uploaded = None;
    for n in &inputs {
        let (value, bytes) = (values.stored(*n, place[n], rows())?, values.bytes(*n)?);
        let (staged, inbox) = (buffer(&mut at, HOST, bytes), buffer(&mut at, HOST, bytes));
        let filled = w.unit(
            copy(&value, inbox, staged, bytes, Mover::Fill)?,
            FILLS,
            vec![],
        );
        uploaded = Some(w.unit(
            copy(&value, staged, place[n], bytes, Mover::Upload)?,
            0,
            vec![filled],
        ));
        entry.push(value.at(inbox).fact());
    }

    let mut sent: BTreeMap<u64, UnitIxWire> = BTreeMap::new();
    let mut back_waits = vec![];
    for launch in &schedule.launches {
        let mut waits = vec![];
        for n in &launch.waits {
            waits.push(*sent.get(n).ok_or("a launch waits for a later one")?);
        }
        let work = values.kernel(launch.node, &place)?;
        // The uploads are on stream 0, so a launch elsewhere that reads one waits for the last.
        let from_client = graph.nodes[launch.node as usize]
            .inputs
            .iter()
            .any(|i| inputs.contains(&i.source.base.0));
        if launch.stream != 0 && from_client {
            waits.extend(uploaded);
        }
        let unit = w.unit(work, device_stream(launch.stream), waits);
        sent.insert(launch.node, unit);
        if launch.node == token && launch.stream != 0 {
            back_waits.push(unit);
        }
    }

    let (value, bytes) = (
        values.stored(token, place[&token], rows())?.written(),
        values.bytes(token)?,
    );
    let outbox = buffer(&mut at, READER, bytes);
    let back = w.unit(
        copy(&value, place[&token], outbox, bytes, Mover::ReadBack)?,
        0,
        back_waits,
    );
    w.unit(host_read(outbox, bytes)?, READS, vec![back]);
    exit.push(value.at(outbox).fact());
    let serving = w.plan(READS + schedule.streams as u64, at, entry, exit);

    // The plan that loads has the weights' buffers under the same numbers.
    let mut at = frame(vec![]);
    for n in &weights {
        buffer(&mut at, DEVICE, values.bytes(*n)?);
    }
    while at.buffers.len() < on_device {
        buffer(&mut at, DEVICE, UNUSED);
    }
    let mut entry = vec![];
    for (n, value) in weights.iter().zip(&kept) {
        let bytes = values.bytes(*n)?;
        let (staged, file) = (buffer(&mut at, HOST, bytes), buffer(&mut at, HOST, bytes));
        let filled = w.unit(
            copy(value, file, staged, bytes, Mover::Fill)?,
            FILLS,
            vec![],
        );
        w.unit(
            copy(value, staged, place[n], bytes, Mover::Upload)?,
            0,
            vec![filled],
        );
        entry.push(value.at(file).fact());
    }
    let exit = kept.into_iter().map(|value| value.fact()).collect();
    let loading = w.plan(READS, at, entry, exit);

    let device = |kind, ordinal| DeviceWire {
        node: 0,
        kind,
        ordinal,
    };
    Ok(DeploymentWire {
        policy: PolicyWire {
            ops: model.data.ops.clone(),
            codecs: model.codecs.clone(),
            decode: model.data.decode.clone(),
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindWire::Host, 0),
            device(
                DeviceKindWire::Device {
                    backend: "cpu".to_string(),
                },
                0,
            ),
            device(DeviceKindWire::Host, 1),
        ],
        reference_graph: graph.clone(),
        // The planner rewrites nothing: each node is computed as the model says.
        cert: graph.nodes.iter().map(|_| RewriteWire::Identity).collect(),
        contracts: w.contracts,
        plans: vec![serving, loading],
    })
}
