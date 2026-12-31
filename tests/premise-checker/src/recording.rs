//! What the recorder (a `Backend` that wraps another, in this crate's test support,
//! `tests/support/recorder.rs`) keeps of each call: what the call shows at run time (its stream,
//! its work, the tickets it waits on, the ticket it gives, how it ended). What is ghost in the
//! trait (the occurrence `at`, host evidence, replay edges) is not seen: the occurrence of each
//! submission is the one the driver named last ([`Recording::at`]). Only specifications of the
//! trait see what a captured graph holds, so what is kept of a graph is what it was given at its
//! capture.
use coral_runtime_plugin::plugin::backend::{DevRange, Drained, Fault, FaultKind};
use coral_collections::ragged::Ragged;
use std::sync::Arc;

/// An occurrence as the driver ordered it: record `k`, unit, event of the unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Occurrence {
    /// The record.
    pub k: u64,
    /// The unit, in plan order.
    pub unit: u32,
    /// The event of the unit.
    pub local: u32,
}

/// A device range as a call names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CallSpan {
    /// The device.
    pub device: u64,
    /// The first byte's address.
    pub base: u64,
    /// The bytes.
    pub len: u64,
}

/// The span of a device range.
pub fn span(r: &DevRange) -> CallSpan {
    CallSpan {
        device: r.device_id(),
        base: r.base_addr(),
        len: r.length(),
    }
}

/// How a call ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    /// It ran.
    Ok,
    /// A fault.
    Fault {
        /// The call may have handed work over (`MaybeEnqueued`): the device may or may not have it.
        maybe: bool,
        /// The handle is dead after it (`MaybeEnqueued` or a device fault): no call may use it
        /// again.
        dead: bool,
        /// What it says.
        reason: &'static str,
        /// The driver's code, if it is the driver's.
        code: Option<i32>,
    },
}

/// How a call that faulted ended.
pub fn ended(f: &Fault) -> Ended {
    let maybe = matches!(f.kind, FaultKind::MaybeEnqueued);
    Ended::Fault {
        maybe,
        dead: maybe || matches!(f.kind, FaultKind::Device),
        reason: f.reason,
        code: f.code(),
    }
}

/// What a submission hands the device.
#[derive(Clone, Debug)]
pub enum Work {
    /// An event's launches, as packed by pack call `packed` (an index into the recording's calls):
    /// a collective is this device's part, sent through the same launch call.
    Launch {
        /// The pack call.
        packed: usize,
    },
    /// An upload of a staging slot's bytes.
    Upload {
        /// The slot's range.
        slot: CallSpan,
        /// Its bytes at the call.
        bytes: Vec<u8>,
        /// The device range filled.
        dst: CallSpan,
    },
    /// A readback into a slot.
    Read {
        /// The device range read.
        src: CallSpan,
        /// The slot's range.
        slot: CallSpan,
    },
    /// A captured graph replayed.
    Replay {
        /// The graph's number, which its capture gave ([`BackendCall::Capture`]).
        graph: u64,
        /// The pack calls of the events the graph was given at its capture, in order, one for each
        /// event.
        packed: Arc<[usize]>,
    },
}

/// The parts of a record's frame that some launches name: what they receive is made from these
/// alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NamedParts {
    /// The buffers, each once.
    pub buffers: Vec<u64>,
    /// The parameters, each once.
    pub params: Vec<u64>,
}

/// One submission: where the driver said it belongs, its stream, its work, the tickets it waits on
/// (by number), whether it asked for a ticket, the ticket it got, and how it ended.
#[derive(Clone, Debug)]
pub struct SubmitCall {
    /// The occurrences the driver named last: one, or an event each of a replay's launches. Empty:
    /// it named none.
    pub at: Vec<Occurrence>,
    /// The stream.
    pub stream: u32,
    /// What it hands the device.
    pub work: Work,
    /// The tickets it waits on, by number.
    pub waits: Vec<u64>,
    /// It asked for a ticket.
    pub record: bool,
    /// The ticket it got, by number.
    pub ticket: Option<u64>,
    /// How it ended.
    pub ended: Ended,
}

impl SubmitCall {
    /// The pack calls of the events it hands over: a launch's one, a replay's in the graph's order,
    /// none of a copy.
    pub fn packs(&self) -> &[usize] {
        match &self.work {
            Work::Launch { packed } => std::slice::from_ref(packed),
            Work::Replay { packed, .. } => packed,
            _ => &[],
        }
    }
}

/// One call, in order.
#[derive(Clone, Debug)]
pub enum BackendCall {
    /// Device memory asked for; what was given.
    Alloc {
        /// The bytes asked for.
        len: u64,
        /// The range given.
        got: Option<CallSpan>,
    },
    /// A host staging slot asked for; its range.
    AllocSlot {
        /// The host row it is for.
        host: u64,
        /// The bytes asked for.
        len: u64,
        /// It is for one copy after each fill.
        one_copy: bool,
        /// The slot's range.
        got: Option<CallSpan>,
    },
    /// An event packed with the record's arguments: its bases (buffer, device, address) and
    /// parameters.
    Pack {
        /// The bases: buffer, device, address.
        bases: Vec<(u64, u64, u64)>,
        /// The parameters: number, value.
        params: Vec<(u64, i64)>,
        /// Each launch's kernel, device and print of its plan data (`print::launch_print`), in
        /// contract order.
        launches: Vec<(u64, u64, u64)>,
        /// What of the bases and the parameters the launches on this device name.
        names: NamedParts,
        /// It packed.
        ok: bool,
    },
    /// Packed events captured as one graph.
    Capture {
        /// The graph's number, one of its own in this recording. `None`: the capture gave a fault.
        graph: Option<u64>,
        /// The pack calls of its events, in order.
        packed: Arc<[usize]>,
    },
    /// A submission.
    Submit(SubmitCall),
    /// The host waited for a ticket; whether it got its completion.
    HostWait {
        /// The ticket.
        ticket: u64,
        /// It got the completion.
        done: bool,
    },
    /// The host asked whether a ticket's work finished.
    HostQuery {
        /// The ticket.
        ticket: u64,
        /// It had finished.
        done: bool,
    },
    /// A finished ticket given back.
    Recycle {
        /// The ticket.
        ticket: u64,
    },
    /// The host read a slot (the work of `HostSide::run_host_read`).
    HostRead {
        /// The slot's range.
        slot: CallSpan,
        /// The bytes the read returned.
        bytes: Vec<u8>,
    },
    /// A note of finished work.
    Saw,
    /// The abort of the handle's part of its group's collectives begun.
    AbortComm {
        /// It began.
        ok: bool,
    },
    /// Everything handed over awaited.
    Drain {
        /// How it found the group; `None` when it gave a fault.
        got: Option<Drained>,
    },
    /// The handle given up, its memory kept.
    Abandon,
    /// The handle, at rest, was closed; whether its last wait was good.
    Close {
        /// It was.
        ok: bool,
    },
}

/// A packed frame: its bases (buffer, device, address) and its parameters (number, value).
pub type FrameParts<'r> = (&'r [(u64, u64, u64)], &'r [(u64, i64)]);

/// The bytes that the session laid out for one record, before anything of it was handed over.
#[derive(Clone, Debug)]
pub struct LaidOut {
    /// The record's plan.
    pub plan: usize,
    /// The values of its frame's parameters, by their numbers. `None`: they were not kept.
    pub params: Option<Vec<i64>>,
    /// The bytes of each of its host buffers. None: they were not kept (the weights of the load).
    pub parts: Option<Ragged<u8>>,
}

/// What the recorder kept, shared with the driver (the runner never gives its backend back).
#[derive(Clone, Default, Debug)]
pub struct Recording {
    /// Every call, in order.
    pub calls: Vec<BackendCall>,
    /// What the session laid out, record by record in the order it submitted them, if the session's
    /// owner keeps it here: no call says which record its bytes are for.
    pub laid: Vec<LaidOut>,
    /// The occurrences the next submissions belong to.
    pub at: Vec<Occurrence>,
    next: u64,
    graphs: u64,
}

impl Recording {
    /// The driver names the occurrence of the submissions that follow.
    pub fn mark(&mut self, k: u64, unit: u32, local: u32) {
        self.at = vec![Occurrence { k, unit, local }];
    }

    /// The frame of pack call `packed`: bases and parameters. `None`: it packed nothing.
    pub fn frame(&self, packed: usize) -> Option<FrameParts<'_>> {
        match self.calls.get(packed) {
            Some(BackendCall::Pack {
                bases,
                params,
                ok: true,
                ..
            }) => Some((bases, params)),
            _ => None,
        }
    }

    /// The next ticket number.
    pub fn ticket(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// The next graph number.
    pub fn graph(&mut self) -> u64 {
        self.graphs += 1;
        self.graphs
    }
}
