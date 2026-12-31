//! The run rebuilt from recordings: one log per device, its entries in submission order, each with
//! the occurrence the driver named, its stream and the parts it waits on (a ticket's submission's
//! occurrence and device). A call that faulted after it may have handed work over (`MaybeEnqueued`)
//! is an entry too, marked: the log may show it or not.
use crate::recording::{BackendCall, Ended, Occurrence, Recording, Work};
use std::collections::BTreeMap;

/// One entry of a device's log.
#[derive(Clone, Debug)]
pub struct LogEntry {
    /// The occurrences it hands over, as the driver ordered them: one, or an event each of a
    /// replay's launches.
    pub at: Vec<Occurrence>,
    /// Its stream.
    pub stream: u32,
    /// The parts it waits on through tickets: occurrence and device.
    pub waits: Vec<(Occurrence, u64)>,
    /// It faulted after it may have handed work over.
    pub maybe: bool,
    /// The call's index in its recording.
    pub call: usize,
    /// It is an upload; its staged bytes.
    pub staged: Option<Vec<u8>>,
}

/// Where the occurrences of the entries come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LaneOrder {
    /// The driver named each one (`Recording::mark`).
    #[default]
    Driver,
    /// The driver named none (a plain build erases them: they are ghost), so entry `n` of a
    /// device's log is given record `n`. A premise about the occurrences' order is not evaluated
    /// then: there is no occurrence to judge.
    Calls,
}

/// Every device's log.
#[derive(Clone, Debug, Default)]
pub struct Logs {
    /// Per device, its entries in order.
    pub logs: BTreeMap<u64, Vec<LogEntry>>,
    /// Where the occurrences come from.
    pub order: LaneOrder,
}

/// Rebuilds the logs from one recording per device. Refuses a submission the driver named no
/// occurrence for when it named some (with none named, the order is the calls',
/// [`LaneOrder::Calls`]), or one that waits on a ticket no earlier submission of its device gave.
pub fn logs(recordings: &[(u64, &Recording)]) -> Result<Logs, String> {
    let submits = recordings
        .iter()
        .flat_map(|(_, r)| r.calls.iter())
        .filter_map(|c| match c {
            BackendCall::Submit(s) => Some(!s.at.is_empty()),
            _ => None,
        });
    let named: Vec<bool> = submits.collect();
    let order = if !named.is_empty() && named.iter().all(|n| !n) {
        LaneOrder::Calls
    } else {
        LaneOrder::Driver
    };
    let mut out = Logs {
        order,
        ..Logs::default()
    };
    for (dev, rec) in recordings {
        let mut tickets: BTreeMap<u64, Vec<Occurrence>> = BTreeMap::new();
        let mut log = vec![];
        for (i, c) in rec.calls.iter().enumerate() {
            let BackendCall::Submit(s) = c else { continue };
            let handed = match s.ended {
                Ended::Ok => false,
                Ended::Fault { maybe, .. } => maybe,
            };
            if s.ended != Ended::Ok && !handed {
                continue;
            }
            let at = match order {
                LaneOrder::Driver if s.at.is_empty() => {
                    return Err(format!(
                        "device {dev} call {i}: a submission with no occurrence named"
                    ));
                }
                LaneOrder::Driver => s.at.clone(),
                LaneOrder::Calls => vec![Occurrence {
                    k: log.len() as u64,
                    unit: 0,
                    local: 0,
                }],
            };
            let mut waits = vec![];
            for t in &s.waits {
                let w = tickets.get(t).ok_or(format!(
                    "device {dev} call {i}: a wait on ticket {t}, which no earlier call gave"
                ))?;
                waits.extend(w.iter().map(|w| (*w, *dev)));
            }
            if let Some(t) = s.ticket {
                tickets.insert(t, at.clone());
            }
            let staged = match &s.work {
                Work::Upload { bytes, .. } => Some(bytes.clone()),
                _ => None,
            };
            log.push(LogEntry {
                at,
                stream: s.stream,
                waits,
                maybe: handed,
                call: i,
                staged,
            });
        }
        out.logs.insert(*dev, log);
    }
    Ok(out)
}
