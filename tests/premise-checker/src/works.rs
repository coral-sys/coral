//! The premises about a record's work list that a plan alone decides. The runner makes the list
//! from `events_of`, one item an event, so each clause is asked of what `events_of` gives for the
//! plan and of the plan's own units. Plain-Rust copies, as in `mirrors`: they find a false premise
//! on a real plan and prove nothing. Which records of a run they speak of is the caller's to say
//! (`judge` gives each record's plan).
use crate::mirrors::Digest;
use coral_runtime_runner::host_units::PlanRead;
use coral_runtime_runner::runner::plan_events::work::{plan_work, WorkRefused};
use coral_runtime_runner::runner::plan_events::{Doing, PlanEvent, PlanEvents, PlanOwner};
use coral_plan_ir::data::{DeploymentData, DeviceKindData, EventData, ViewData};
use std::collections::HashSet;

/// One plan's work: its events as the engine lists them, and the host's reads, each with what it
/// reads.
pub struct PlanWork {
    /// The plan's index.
    pub plan: usize,
    /// What `events_of` gives.
    pub list: PlanEvents,
    /// The host's reads.
    pub reads: Vec<PlanRead>,
}

/// A copy of one premise about a plan's work.
pub struct WorkMirror {
    /// The definition's name.
    pub name: &'static str,
    /// Its file, from the workspace root.
    pub file: &'static str,
    /// Its text when it was copied.
    pub digest: Digest,
    /// What of it the copy does not evaluate.
    pub not_evaluated: &'static str,
    /// The copy: `Err` names the first counterexample.
    pub check: fn(&DeploymentData, &PlanWork) -> Result<(), String>,
}

/// The work of plan `q`: its events and the host's reads, from the engine's own checks
/// (`plan_work`).
pub fn work_of_plan(d: &DeploymentData, q: usize) -> Result<PlanWork, WorkRefused> {
    let (reads, list) = plan_work(d, q)?;
    Ok(PlanWork {
        plan: q,
        list,
        reads,
    })
}

fn is_host(d: &DeploymentData, x: u64) -> bool {
    d.devices
        .get(x as usize)
        .is_some_and(|r| matches!(r.kind, DeviceKindData::Host))
}

/// The events of unit `u`.
fn unit_events(d: &DeploymentData, q: usize, u: usize) -> &[EventData] {
    &d.contracts[d.plans[q].units[u].contract.0 as usize].events
}

/// The devices that event `e` has launches on.
fn rows(e: &EventData) -> HashSet<u64> {
    e.launches.iter().map(|l| l.device).collect()
}

fn row(e: &PlanEvent) -> u64 {
    match e.owner {
        PlanOwner::Device(x) | PlanOwner::Host(x) => x,
    }
}

fn is_read(w: &PlanWork, u: usize) -> bool {
    w.reads.iter().any(|r| r.0 == u)
}

/// `covers_parts` (and `works_cover_all`, the same of every record): every part of every event has
/// an item on its row, but for the host reads of exit facts.
fn covers(d: &DeploymentData, w: &PlanWork) -> Result<(), String> {
    let items: HashSet<(usize, usize, u64)> = w
        .list
        .events
        .iter()
        .map(|e| (e.unit, e.local, row(e)))
        .collect();
    for u in (0..d.plans[w.plan].units.len()).filter(|u| !is_read(w, *u)) {
        for (j, e) in unit_events(d, w.plan, u).iter().enumerate() {
            if let Some(x) = rows(e).into_iter().find(|x| !items.contains(&(u, j, *x))) {
                return Err(format!(
                    "plan {}: unit {u} event {j} has no item on row {x}",
                    w.plan
                ));
            }
        }
    }
    Ok(())
}

/// `recs_in_order`: on each row the items go forward in the plan's order, and a host row's against
/// every other; between two GPUs no order is asked.
fn items_forward(_: &DeploymentData, w: &PlanWork) -> Result<(), String> {
    let mut on_row: std::collections::HashMap<u64, (usize, usize)> =
        std::collections::HashMap::new();
    let (mut any, mut host) = (None, None);
    for (i, e) in w.list.events.iter().enumerate() {
        let at = (e.unit, e.local);
        let is_host = matches!(e.owner, PlanOwner::Host(_));
        let after = if is_host {
            any
        } else {
            host.max(on_row.get(&row(e)).copied())
        };
        if after.is_some_and(|a| at <= a) {
            return Err(format!(
                "plan {}: item {i} (unit {} event {}) is out of order",
                w.plan, e.unit, e.local
            ));
        }
        on_row.insert(row(e), at);
        any = any.max(Some(at));
        if is_host {
            host = host.max(Some(at));
        }
    }
    Ok(())
}

/// `dones_single`: every item that is no launch, and every host read, is of an event that runs on
/// its own row only.
fn single(d: &DeploymentData, w: &PlanWork) -> Result<(), String> {
    for e in w
        .list
        .events
        .iter()
        .filter(|e| !matches!(e.doing, Doing::Launch { .. }))
    {
        if rows(&unit_events(d, w.plan, e.unit)[e.local]) != HashSet::from([row(e)]) {
            return Err(format!(
                "plan {}: unit {} event {} is no launch and runs on another row than {}",
                w.plan,
                e.unit,
                e.local,
                row(e)
            ));
        }
    }
    for r in &w.list.reads {
        if unit_events(d, w.plan, r.unit)
            .iter()
            .any(|e| rows(e) != HashSet::from([r.owner]))
        {
            return Err(format!(
                "plan {}: the host read of unit {} runs on another row than {}",
                w.plan, r.unit, r.owner
            ));
        }
    }
    Ok(())
}

/// `reads_own_owner`: a host read's unit has one event, on one host row, and no other unit has an
/// event on that row.
fn own_row(d: &DeploymentData, w: &PlanWork) -> Result<(), String> {
    for &(u, _) in &w.reads {
        let [e] = unit_events(d, w.plan, u) else {
            return Err(format!(
                "plan {}: the host read of unit {u} has not one event",
                w.plan
            ));
        };
        let on: Vec<u64> = rows(e).into_iter().collect();
        let [h] = on[..] else {
            return Err(format!(
                "plan {}: the host read of unit {u} is on rows {on:?}",
                w.plan
            ));
        };
        if !is_host(d, h) {
            return Err(format!(
                "plan {}: the host read of unit {u} is on row {h}, no host",
                w.plan
            ));
        }
        let other = |v: &usize| {
            *v != u
                && unit_events(d, w.plan, *v)
                    .iter()
                    .any(|e| rows(e).contains(&h))
        };
        if let Some(v) = (0..d.plans[w.plan].units.len()).find(other) {
            return Err(format!(
                "plan {}: units {u} (a host read) and {v} are both on row {h}",
                w.plan
            ));
        }
    }
    Ok(())
}

fn buffers(vs: &[ViewData]) -> HashSet<u64> {
    vs.iter()
        .flat_map(|v| v.cells.iter().map(|c| c.buffer.0))
        .collect()
}

/// `reads_wait_named`: every readback that a host read must come after (one copy off a device to
/// the read's host row, writing a buffer it reads, by a unit it waits on) is the one the engine
/// lists for that read.
fn waits_on_its_readback(d: &DeploymentData, w: &PlanWork) -> Result<(), String> {
    for &(u, _) in &w.reads {
        if !w.list.reads.iter().any(|r| r.unit == u) {
            return Err(format!(
                "plan {}: the host read of unit {u} is not listed",
                w.plan
            ));
        }
    }
    for r in &w.list.reads {
        let named = w.list.events.get(r.readback).map(|e| (e.unit, e.local));
        let mut found = false;
        for v in d.plans[w.plan].units[r.unit]
            .waits
            .iter()
            .map(|v| v.0 as usize)
        {
            for (a, ea) in unit_events(d, w.plan, v).iter().enumerate() {
                let copy = matches!(&ea.launches[..], [l] if !is_host(d, l.device) && l.peer == Some(r.owner));
                let lands = unit_events(d, w.plan, r.unit)
                    .iter()
                    .any(|ec| !buffers(&ea.writes).is_disjoint(&buffers(&ec.reads)));
                if copy && lands {
                    if named != Some((v, a)) {
                        return Err(format!(
                            "plan {}: the host read of unit {} must come after the readback (unit {v} event {a}), and waits on {named:?}",
                            w.plan, r.unit
                        ));
                    }
                    found = true;
                }
            }
        }
        if !found {
            return Err(format!(
                "plan {}: the host read of unit {} waits on no readback of its bytes",
                w.plan, r.unit
            ));
        }
    }
    Ok(())
}

/// The mirrors of the plan's part.
pub const WORK_MIRRORS: &[WorkMirror] = &[
    WorkMirror {
        name: "covers_parts",
        file: "runtime/runner/src/runner/record/logged_all.rs",
        digest: Digest::Main(0xa8c5_0ca8_9e1b_370f),
        not_evaluated: "",
        check: covers,
    },
    WorkMirror {
        name: "works_cover_all",
        file: "runtime/runner/src/runner/record/edges_logged.rs",
        digest: Digest::Main(0xe30d_0f5f_c1ec_806c),
        not_evaluated: "that a record's items are its plan's events (`built`, ghost)",
        check: covers,
    },
    WorkMirror {
        name: "recs_in_order",
        file: "runtime/runner/src/runner/record/edges_logged.rs",
        digest: Digest::Main(0x340a_9cd5_0c7d_7a1a),
        not_evaluated: "that a record's items are its plan's events (`built`, ghost)",
        check: items_forward,
    },
    WorkMirror {
        name: "dones_single",
        file: "runtime/runner/src/runner/record/listed/one_owner.rs",
        digest: Digest::Main(0x3612_b9e8_1c59_3ba8),
        not_evaluated: "that a record's items are its plan's events (`built`, ghost)",
        check: single,
    },
    WorkMirror {
        name: "reads_own_owner",
        file: "runtime/runner/src/runner/record/edges_logged.rs",
        digest: Digest::Main(0x20ba_925c_5cd3_45b8),
        not_evaluated: "",
        check: own_row,
    },
    WorkMirror {
        name: "reads_wait_named",
        file: "runtime/runner/src/runner/record/edges_logged.rs",
        digest: Digest::Main(0xc61e_316f_c4ab_3b1d),
        not_evaluated:
            "that a session's host read holds that readback's completion (ghost): the plan's own pairing is read",
        check: waits_on_its_readback,
    },
];

/// The clauses of `edges_ctx` that neither a plan nor a backend call shows, each with why.
pub const NOT_SHOWN: &[(&str, &str)] = &[
    (
        "held_nonempty",
        "the completions a call holds are ghost evidence: a plain build has none of them",
    ),
    (
        "host_ops",
        "the host rows' logs: no backend call shows an entry of one",
    ),
];

/// Every work mirror on plan `w`: each one's name and verdict.
pub fn evaluate_work(d: &DeploymentData, w: &PlanWork) -> Vec<(&'static str, Result<(), String>)> {
    WORK_MIRRORS
        .iter()
        .map(|m| (m.name, (m.check)(d, w)))
        .collect()
}
