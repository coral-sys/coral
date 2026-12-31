//! The engine's `events_of` over every plan of each builder: the real Llama 3.1 8B plans on one and
//! two GPUs, the tiny plans and the block-diffusion plans. Each plan's events are compared with the
//! plan's own units: every event of every unit is listed once on each row it has a launch on, with
//! exactly that row's launches; each host fill feeds an upload that names it back; each upload is
//! filled; each read of an exit fact has its readback.
use crate::plans;
use coral_runtime_runner::host_units::{PlanRead, HostReadContent};
use coral_runtime_runner::runner::plan_events::{
    events_of, Doing, EventsRefused, PlanEvent, PlanEvents, PlanOwner, UploadFrom,
};
use coral_runtime_runner::runner::plan_meet::{check_meet_cases, check_preds_share, MeetRefused};
use coral_runtime_execution::session::opened_plans::{check_orders, OpenRefusal};
use coral_plan_ir::data::{AssertData, DeploymentData, DeviceKindData, LaunchData};
use coral_plan_devices::host_reads::read_unit_of;
use coral_plan_analysis::events::check_predecessors_closed;
use coral_test_plans::tiny::paged::build_paged;
use coral_test_plans::block;
use crate::names::names_above;

fn llama(gpus: u64) -> Result<DeploymentData, String> {
    Ok(plans(gpus)?.deployment.clone())
}

fn is_host(d: &DeploymentData, x: u64) -> bool {
    matches!(d.devices[x as usize].kind, DeviceKindData::Host)
}

/// The host units of plan `q` that read an exit fact, as the host read check finds them:
/// `(unit, fact)`.
pub(crate) fn host_reads(d: &DeploymentData, q: usize) -> Vec<PlanRead> {
    let p = &d.plans[q];
    let mut out = Vec::new();
    for (x, a) in p.exit.iter().enumerate() {
        if let AssertData::Stores { view, .. } = a {
            if let Some((u, _)) = read_unit_of(d, q, view, &mut 0) {
                out.push((u, HostReadContent::Fact(x)));
            }
        }
    }
    out
}

/// What the plan's own units say, against the events: returns (events, collective parts, uploads,
/// reads).
fn compare(
    d: &DeploymentData,
    q: usize,
    reads: &[PlanRead],
    pe: &PlanEvents,
) -> (usize, usize, usize, usize) {
    let p = &d.plans[q];
    let mut k = 0;
    let mut parts = 0;
    for (u, unit) in p.units.iter().enumerate() {
        let c = &d.contracts[unit.contract.0 as usize];
        for (j, e) in c.events.iter().enumerate() {
            if reads.iter().any(|r| r.0 == u) {
                continue;
            }
            // The rows this event has launches on, in launch order.
            let mut rows: Vec<u64> = Vec::new();
            for l in &e.launches {
                if !rows.contains(&l.device) {
                    rows.push(l.device);
                }
            }
            if rows.len() > 1 {
                parts += rows.len();
            }
            for x in rows {
                let ev = &pe.events[k];
                assert_eq!((ev.unit, ev.local), (u, j), "plan {q}: entry {k}");
                match ev.owner {
                    PlanOwner::Device(y) => {
                        assert!(y == x && !is_host(d, x), "plan {q}: entry {k} row")
                    }
                    PlanOwner::Host(y) => {
                        assert!(y == x && is_host(d, x), "plan {q}: entry {k} row")
                    }
                }
                if let Doing::Launch { lo, hi } = ev.doing {
                    let on: Vec<usize> = (0..e.launches.len())
                        .filter(|i| e.launches[*i].device == x)
                        .collect();
                    assert_eq!(
                        on,
                        (lo..hi).collect::<Vec<_>>(),
                        "plan {q}: entry {k} launches"
                    );
                }
                k += 1;
            }
        }
    }
    assert_eq!(k, pe.events.len(), "plan {q}: entries past the units");
    let mut uploads = 0;
    for (i, ev) in pe.events.iter().enumerate() {
        match ev.doing {
            Doing::Host { buffer, feeds } => {
                let up = &pe.events[feeds];
                assert_eq!(
                    up.doing,
                    Doing::Upload {
                        buffer,
                        from: UploadFrom::Unit { event: i }
                    },
                    "plan {q}: fill {i}"
                );
                assert!(feeds > i, "plan {q}: fill {i} feeds an earlier upload");
            }
            Doing::Upload { from, .. } => match from {
                UploadFrom::Unit { event } => {
                    uploads += 1;
                    assert!(event < i, "plan {q}: upload {i}");
                }
                UploadFrom::Nothing => {
                    assert_ne!(from, UploadFrom::Nothing, "plan {q}: upload {i} unpaired")
                }
            },
            _ => {}
        }
    }
    assert_eq!(pe.reads.len(), reads.len(), "plan {q}: reads");
    for r in &pe.reads {
        let rb = &pe.events[r.readback];
        assert!(
            matches!(rb.doing, Doing::Read { .. }) && rb.unit < r.unit,
            "plan {q}: read of unit {}",
            r.unit
        );
    }
    (pe.events.len(), parts, uploads, pe.reads.len())
}

/// Every plan of `d` through `events_of`, compared with its units; returns the totals.
fn all_plans(name: &str, d: &DeploymentData) -> Result<(usize, usize, usize, usize), String> {
    let mut t = (0, 0, 0, 0);
    for q in 0..d.plans.len() {
        let reads = host_reads(d, q);
        let pe = events_of(d, q, &reads).map_err(|e| format!("{name} plan {q}: {e:?}"))?;
        let c = compare(d, q, &reads, &pe);
        t = (t.0 + c.0, t.1 + c.1, t.2 + c.2, t.3 + c.3);
    }
    eprintln!(
        "{name}: {} plans, {} events, {} collective parts, {} uploads of a fill, {} reads",
        d.plans.len(),
        t.0,
        t.1,
        t.2,
        t.3
    );
    Ok(t)
}

#[test]
fn llama_on_one_gpu() -> Result<(), String> {
    let t = all_plans("llama tp1", &llama(1)?)?;
    assert_eq!(t.1, 0, "no collective on one GPU");
    Ok(())
}

#[test]
fn llama_on_two_gpus() -> Result<(), String> {
    let t = all_plans("llama tp2", &llama(2)?)?;
    assert!(t.1 > 0, "the all-reduces are collectives");
    Ok(())
}

#[test]
fn tiny_and_block_plans() -> Result<(), String> {
    let small = coral_test_plans::tiny::embed::deployment()?.data;
    let block = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    all_plans("tiny", &small)?;
    all_plans("tiny paged", &build_paged()?.deployment)?;
    all_plans("block", &block)?;
    Ok(())
}

/// `build_record_event` over every event of every plan of a deployment, at a frame that places each
/// buffer at its own 1 MiB-aligned base on its device and each parameter at its least value: every
/// event gives its work, of the kind the plan's entry says, with the plan's fill for an upload and
/// the plan's launches for a launch.
fn works(name: &str, d: &DeploymentData) -> Result<usize, String> {
    use coral_runtime_runner::runner::event_work::{build_record_event, SessionInput, WorkRefused};
    use coral_runtime_runner::runner::record::Doing as Work;
    use coral_runtime_runner::runner::side_indices::side_indices;
    use coral_runtime_runner::runner::copy_ranges::copy_ranges;
    use coral_runtime_plugin::plugin::backend::{DevRange, PackIn, InvocationFrame};
    let mut n = 0;
    // The sides: every device and every host row, in table order.
    let ids: Vec<u64> = (0..d.devices.len() as u64).collect();
    let m = side_indices(ids.len(), &ids, &ids).expect("each id once");
    let bytes = [0u8; 8];
    let (_, mut names) = names_above(0).expect("names");
    let from = names.name(0, &bytes, 8).expect("a name");
    for q in 0..d.plans.len() {
        let p = &d.plans[q];
        let frame = InvocationFrame {
            bases: (0..p.frame.buffers.len() as u64)
                .map(|b| {
                    (
                        b,
                        p.frame.allocs[p.frame.buffers[b as usize].alloc as usize].device,
                        (b + 1) << 20,
                    )
                })
                .collect(),
            params: p
                .frame
                .params
                .iter()
                .enumerate()
                .map(|(i, r)| (i as u64, r.0))
                .collect(),
        };
        let reads = host_reads(d, q);
        let pe = events_of(d, q, &reads).map_err(|e| format!("{name} plan {q}: {e:?}"))?;
        for i in 0..pe.events.len() {
            let extra = match pe.events[i].doing {
                Doing::Host { .. } => SessionInput::Host {
                    unit: 0,
                    from,
                    dst: DevRange::new(0, 0, 8),
                },
                Doing::Upload {
                    from: UploadFrom::Unit { .. },
                    ..
                } => {
                    let e = &d.contracts[p.units[pe.events[i].unit].contract.0 as usize].events
                        [pe.events[i].local];
                    let PlanOwner::Device(on) = pe.events[i].owner else {
                        panic!("an upload on a host")
                    };
                    let (src, _) = copy_ranges(
                        &PackIn {
                            launches: &e.launches,
                            frame: &frame,
                        },
                        on,
                    )
                    .expect("a copy");
                    SessionInput::Slot { from: src }
                }
                _ => SessionInput::Nothing,
            };
            if let SessionInput::Slot { from } = extra {
                // A slot one byte on is not the one that the copy reads.
                let on = DevRange::new(from.device_id(), from.base_addr() + 1, from.length());
                let other =
                    build_record_event(d, q, &pe, i, (&frame, &m, SessionInput::Slot { from: on }));
                assert_eq!(
                    other.err(),
                    Some(WorkRefused::OtherSlot),
                    "{name} plan {q}: event {i}"
                );
            }
            let w = build_record_event(d, q, &pe, i, (&frame, &m, extra))
                .map_err(|e| format!("{name} plan {q}: event {i}: {e:?}"))?;
            let ok = match (pe.events[i].doing, &w.work) {
                (Doing::Launch { lo, hi }, Work::Launch(ls)) => {
                    // The whole launch list on every device the event runs on, this device's own at
                    // lo..hi.
                    let e = &d.contracts[d.plans[q].units[pe.events[i].unit].contract.0 as usize]
                        .events[pe.events[i].local];
                    ls.len() == e.launches.len() && lo < hi && hi <= ls.len()
                }
                (
                    Doing::Upload {
                        from: UploadFrom::Unit { event },
                        ..
                    },
                    Work::Upload { fill, .. },
                ) => *fill == event,
                (Doing::Read { .. }, Work::Read { .. }) => true,
                (Doing::Host { .. }, Work::Host { .. }) => true,
                _ => false,
            };
            assert!(ok, "{name} plan {q}: event {i} of the wrong kind");
            n += 1;
        }
    }
    eprintln!("{name}: work_of gave {n} events");
    Ok(n)
}

#[test]
fn work_of_every_event() -> Result<(), String> {
    let small = coral_test_plans::tiny::embed::deployment()?.data;
    let block = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    works("llama tp1", &llama(1)?)?;
    works("llama tp2", &llama(2)?)?;
    works("tiny", &small)?;
    works("tiny paged", &build_paged()?.deployment)?;
    works("block", &block)?;
    Ok(())
}

/// The time that a session's startup spends on `check_orders`, over every plan of the real Llama
/// 3.1 8B (32 layers).
#[test]
fn the_time_of_the_order_checks_at_open() -> Result<(), String> {
    for gpus in [1, 2] {
        let d = llama(gpus)?;
        let mut worst = (0, core::time::Duration::ZERO);
        let mut all = core::time::Duration::ZERO;
        for q in 0..d.plans.len() {
            let reads = host_reads(&d, q);
            let start = std::time::Instant::now();
            check_orders(&d, q, &reads).map_err(|e| format!("llama tp{gpus} plan {q}: {e:?}"))?;
            let took = start.elapsed();
            all += took;
            if took > worst.1 {
                worst = (q, took);
            }
        }
        eprintln!(
            "llama tp{gpus}: check_orders over {} plans took {all:?}; the slowest, plan {} of {} units, {:?}",
            d.plans.len(),
            worst.0,
            d.plans[worst.0].units.len(),
            worst.1
        );
    }
    Ok(())
}

/// Every plan's ordered pairs that meet are one of the three cases the runner orders.
fn meets(name: &str, d: &DeploymentData) -> Result<(), String> {
    for q in 0..d.plans.len() {
        check_meet_cases(d, q, &host_reads(d, q)).map_err(|e| format!("{name} plan {q}: {e:?}"))?;
    }
    Ok(())
}

#[test]
fn every_meeting_pair_is_ordered_by_the_runner() -> Result<(), String> {
    let block = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    meets("tiny", &coral_test_plans::tiny::embed::deployment()?.data)?;
    meets("llama tp1", &llama(1)?)?;
    meets("llama tp2", &llama(2)?)?;
    meets("tiny paged", &build_paged()?.deployment)?;
    meets("block", &block)?;
    Ok(())
}

/// Control: a host fill made to wait for an earlier upload of its row (upload, then a host unit
/// there) is refused by name.
#[test]
fn an_upload_before_a_later_fill_of_its_row_is_refused() -> Result<(), String> {
    use coral_runtime_runner::runner::plan_meet::MeetRefused;
    use coral_plan_ir::ids::UnitIx;
    let mut d = build_paged()?.deployment;
    let is_host =
        |d: &DeploymentData, x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
    for q in 0..d.plans.len() {
        let p = &d.plans[q];
        let ev = |u: usize| &d.contracts[p.units[u].contract.0 as usize].events[0];
        // An upload (one launch off the host rows, peer h), and a later host unit on h that no read
        // of an exit fact is.
        let reads = host_reads(&d, q);
        let found = (0..p.units.len()).find_map(|uu| {
            let e = ev(uu);
            let h = match (e.launches.len(), e.launches.first().and_then(|l| l.peer)) {
                (1, Some(h))
                    if !is_host(&d, e.launches[0].device)
                        && is_host(&d, h)
                        && e.reads.iter().any(|_| true) =>
                {
                    h
                }
                _ => return None,
            };
            (uu + 1..p.units.len())
                .find(|hu| {
                    let f = ev(*hu);
                    !f.launches.is_empty()
                        && f.launches.iter().all(|l| l.device == h)
                        && !reads.iter().any(|r| r.0 == *hu)
                })
                .map(|hu| (uu, hu))
        });
        if let Some((uu, hu)) = found {
            assert_eq!(
                check_meet_cases(&d, q, &reads),
                Ok(()),
                "plan {q} before the change"
            );
            d.plans[q].units[hu].waits.push(UnitIx(uu as u64));
            let r = check_meet_cases(&d, q, &reads);
            assert_eq!(
                check_orders(&d, q, &reads),
                r.map_err(|why| OpenRefusal::Meet { plan: q, why })
            );
            assert!(
                matches!(r, Err(MeetRefused::Unordered { unit, later, .. }) if unit == uu && later == hu),
                "plan {q}: {r:?}"
            );
            return Ok(());
        }
    }
    Err("no upload with a later fill of its row in the tiny paged plans".into())
}

/// The first host fill of the tiny paged plans: its plan, unit, event and the host buffer that it
/// fills.
fn first_fill(d: &DeploymentData) -> Option<(usize, usize, usize, u64)> {
    (0..d.plans.len()).find_map(|q| {
        let pe = events_of(d, q, &host_reads(d, q)).ok()?;
        pe.events.iter().find_map(|e| match e.doing {
            Doing::Host { buffer, .. } => Some((q, e.unit, e.local, buffer)),
            _ => None,
        })
    })
}

/// Control: a host fill whose write views name the slot but store nothing in it is refused by name.
/// Its upload would read bytes that no unit of the plan wrote.
#[test]
fn a_fill_that_stores_nothing_is_refused() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let (q, unit, local, _) = first_fill(&d).ok_or("no host fill in the tiny paged plans")?;
    let c = d.plans[q].units[unit].contract.0 as usize;
    for v in &mut d.contracts[c].events[local].writes {
        v.write_units.clear();
    }
    let r = events_of(&d, q, &host_reads(&d, q)).map(|_| ());
    assert_eq!(r, Err(EventsRefused::FillStoresNothing { unit, local }));
    Ok(())
}

/// Control: a host fill that also stores in a second host buffer, which none of its views' cells
/// names, is refused by name.
#[test]
fn a_fill_that_stores_in_a_second_buffer_is_refused() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let (q, unit, local, b) = first_fill(&d).ok_or("no host fill in the tiny paged plans")?;
    let f = &d.plans[q].frame;
    let second = (0..f.buffers.len() as u64)
        .find(|x| *x != b && is_host(&d, f.allocs[f.buffers[*x as usize].alloc as usize].device))
        .ok_or("one host buffer only")?;
    let c = d.plans[q].units[unit].contract.0 as usize;
    let units = &mut d.contracts[c].events[local].writes[0].write_units;
    let mut more = units[0].clone();
    more.buffer.0 = second;
    units.push(more);
    let r = events_of(&d, q, &host_reads(&d, q)).map(|_| ());
    assert_eq!(r, Err(EventsRefused::FillStoresElsewhere { unit, local }));
    Ok(())
}

/// Control: a plan with a second unit that reads the outputs, after the first, is refused by name,
/// though the runner orders the two on their row.
#[test]
fn a_second_read_of_the_outputs_is_refused() -> Result<(), String> {
    let mut d = llama(1)?;
    for q in 0..d.plans.len() {
        let mut reads = host_reads(&d, q);
        let Some((unit, fact)) = reads.first().copied() else {
            continue;
        };
        assert_eq!(
            check_orders(&d, q, &reads),
            Ok(()),
            "plan {q} before the change"
        );
        let (again, second) = (d.plans[q].units[unit].clone(), d.plans[q].units.len());
        d.plans[q].units.push(again);
        reads.push((second, fact));
        assert_eq!(check_meet_cases(&d, q, &reads), Ok(()), "plan {q}");
        assert_eq!(
            check_orders(&d, q, &reads),
            Err(OpenRefusal::Reads {
                plan: q,
                unit: second
            })
        );
        return Ok(());
    }
    Err("no plan whose outputs the host reads".into())
}

/// Control: a host unit, moved to the row where the outputs are read, is refused by name with the
/// read.
#[test]
fn other_work_on_the_reads_row_is_refused() -> Result<(), String> {
    let mut d = llama(1)?;
    for q in 0..d.plans.len() {
        let reads = host_reads(&d, q);
        let Some((read, _)) = reads.first().copied() else {
            continue;
        };
        let contract = |u: usize| d.plans[q].units[u].contract.0 as usize;
        let row = d.contracts[contract(read)].events[0].launches[0].device;
        let on_host = |u: usize| {
            d.contracts[contract(u)]
                .events
                .iter()
                .all(|e| e.launches.iter().all(|l| is_host(&d, l.device)))
        };
        let Some(other) = (0..d.plans[q].units.len()).find(|u| *u != read && on_host(*u)) else {
            continue;
        };
        assert_eq!(
            check_orders(&d, q, &reads),
            Ok(()),
            "plan {q} before the change"
        );
        // A contract of its own, so that only this unit moves.
        let mut moved = d.contracts[contract(other)].clone();
        moved
            .events
            .iter_mut()
            .flat_map(|e| e.launches.iter_mut())
            .for_each(|l| l.device = row);
        d.plans[q].units[other].contract.0 = d.contracts.len() as u64;
        d.contracts.push(moved);
        assert_eq!(
            check_orders(&d, q, &reads),
            Err(OpenRefusal::ReadRow {
                plan: q,
                read,
                other
            })
        );
        return Ok(());
    }
    Err("no plan with a read and another host unit".into())
}

/// Every declared predecessor in a plan that its event meets runs on a row the event runs on (the
/// runner orders two events of one unit only through one row's log).
fn preds(name: &str, d: &DeploymentData) -> Result<(), String> {
    for q in 0..d.plans.len() {
        check_preds_share(d, q).map_err(|e| format!("{name} plan {q}: {e:?}"))?;
    }
    Ok(())
}

#[test]
fn every_declared_predecessor_shares_a_row() -> Result<(), String> {
    let block = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    preds("llama tp1", &llama(1)?)?;
    preds("llama tp2", &llama(2)?)?;
    preds("tiny", &coral_test_plans::tiny::embed::deployment()?.data)?;
    preds("tiny paged", &build_paged()?.deployment)?;
    preds("block", &block)?;
    Ok(())
}

/// Control: an event whose declared predecessor is moved to another device, which the event touches
/// as a copy's peer, is refused by name: the two meet, and no row's log orders them.
#[test]
fn a_predecessor_on_another_row_is_refused() -> Result<(), String> {
    let mut d = llama(2)?;
    // The first event of a used contract with a predecessor; its predecessor's launches move to a
    // device that nothing else is on, so that every two events that meet still do so as the runner
    // orders them.
    let other = d.devices.len() as u64;
    let gpu = d
        .devices
        .iter()
        .find(|x| !matches!(x.kind, DeviceKindData::Host))
        .expect("a GPU")
        .clone();
    d.devices.push(gpu);
    for q in 0..d.plans.len() {
        let reads = host_reads(&d, q);
        for u in 0..d.plans[q].units.len() {
            let k = d.plans[q].units[u].contract.0 as usize;
            let found = d.contracts[k].events.iter().enumerate().find_map(|(c, e)| {
                let one = e.launches.len() == 1 && e.launches[0].peer.is_none();
                e.preds.first().filter(|_| one).map(|a| (c, *a as usize))
            });
            if let Some((c, a)) = found {
                for l in d.contracts[k].events[a].launches.iter_mut() {
                    l.device = other;
                }
                assert_eq!(
                    check_preds_share(&d, q),
                    Ok(()),
                    "plan {q}: the two share no device, so nothing is to order"
                );
                d.contracts[k].events[c].launches[0].peer = Some(other);
                let r = check_preds_share(&d, q);
                assert_eq!(
                    check_orders(&d, q, &reads),
                    r.map_err(|why| OpenRefusal::Meet { plan: q, why })
                );
                assert!(
                    matches!(r, Err(MeetRefused::PredecessorOnOtherDevice { local, predecessor: pred, .. }) if local == c && pred == a),
                    "plan {q}: {r:?}"
                );
                return Ok(());
            }
        }
    }
    Err("no event with a declared predecessor in the two-GPU Llama plans".into())
}

/// One event of a unit, for two rules at once: the GPUs that it runs on, and the events that it
/// waits for.
type Waits<'a> = (&'a [u64], &'a [u64]);

/// What the plan verifier's `preds_closed` and the runner's `check_preds_share` say of a unit with
/// the events `of`. `copy`: the event that is a copy from its GPU to that other one, so it touches
/// both; every other event touches the GPUs alone that it runs on.
fn both_rules(
    of: &[Waits<'_>],
    copy: Option<(usize, u64)>,
) -> Result<(bool, Result<(), MeetRefused>), String> {
    let mut d = coral_test_plans::tiny::embed::deployment()?.data;
    let k = d.plans[0]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .find(|k| !d.contracts[*k].events[0].launches.is_empty());
    let k = k.ok_or("no launch")?;
    d.plans[0].units.retain(|u| u.contract.0 as usize == k);
    let first = d.contracts[k].events[0].clone();
    let event = |(gpus, waits): &Waits<'_>| {
        let mut e = first.clone();
        e.launches = gpus
            .iter()
            .map(|g| LaunchData {
                device: *g,
                peer: None,
                ..first.launches[0].clone()
            })
            .collect();
        e.preds = waits.to_vec();
        e
    };
    d.contracts[k].events = of.iter().map(event).collect();
    if let Some((e, to)) = copy {
        d.contracts[k].events[e].launches[0].peer = Some(to);
    }
    let mut steps = 0;
    Ok((
        check_predecessors_closed(&d.contracts[k].events, &mut steps),
        check_preds_share(&d, 0),
    ))
}

/// **A unit that runs on each GPU, then on both, then on each again**, as Qwen3.6's experts over
/// two GPUs do. The plan verifier asks that an event names all that the events before it wait for,
/// so after the call of both GPUs it names the other GPU's event too. The runner takes such a name:
/// the two events share no GPU, so there is nothing to order.
#[test]
fn after_a_call_of_both_gpus_an_event_names_the_other_gpus() -> Result<(), String> {
    let apart = |local, pred| {
        Err(MeetRefused::PredecessorOnOtherDevice {
            unit: 0,
            local,
            predecessor: pred,
        })
    };
    let (one, two, both): (&[u64], &[u64], &[u64]) = (&[0], &[1], &[0, 1]);
    let shape = both_rules(
        &[
            (one, &[]),
            (two, &[]),
            (both, &[0, 1]),
            (one, &[0, 1, 2]),
            (two, &[0, 1, 2]),
        ],
        None,
    )?;
    assert_eq!(shape, (true, Ok(())));
    // Named by its own GPU's events and the call alone: the runner takes it, and the plan verifier
    // does not.
    let short = both_rules(
        &[
            (one, &[]),
            (two, &[]),
            (both, &[0, 1]),
            (one, &[0, 2]),
            (two, &[1, 2]),
        ],
        None,
    )?;
    assert_eq!(short, (false, Ok(())));
    // A copy from GPU 0 to GPU 1 touches GPU 1, so an event there meets it, and no row's log orders
    // the two: refused.
    assert_eq!(
        both_rules(&[(one, &[]), (two, &[0])], Some((0, 1)))?,
        (true, apart(1, 0))
    );
    // Two events on two GPUs with no call of both: neither touches a byte of the other's GPU, so
    // either may run first.
    assert_eq!(
        both_rules(&[(one, &[]), (two, &[0])], None)?,
        (true, Ok(()))
    );
    // Both stand after the call, each through its own GPU's log; between the two of them nothing is
    // shared.
    assert_eq!(
        both_rules(&[(both, &[]), (two, &[0]), (one, &[0, 1])], None)?,
        (true, Ok(()))
    );
    // The call stands after both, on each GPU through that GPU's log; the first of the two need not
    // end before the second.
    assert_eq!(
        both_rules(&[(one, &[]), (two, &[0]), (both, &[0, 1])], None)?,
        (true, Ok(()))
    );
    // Control: events on one GPU each, and the call of both after them.
    assert_eq!(
        both_rules(&[(one, &[]), (two, &[]), (both, &[0, 1])], None)?,
        (true, Ok(()))
    );
    Ok(())
}

/// The runs of launches the engine captures when it opens a plan: `runs_on` over the plan's list
/// with each GPU's launches together (`by_gpu`), over every plan and each of its GPUs. Every launch
/// event is in exactly one run, and the grouping moved launches alone. Returns per plan and GPU:
/// (launch events, runs, longest run).
fn runs(d: &DeploymentData) -> Result<Vec<(usize, usize, usize)>, String> {
    use coral_runtime_runner::runner::plan_events::grouped::by_gpu;
    use coral_runtime_runner::runner::runs::runs_on;
    use vstd::prelude::Ghost;
    let mut out = Vec::new();
    for q in 0..d.plans.len() {
        let own = events_of(d, q, &host_reads(d, q)).map_err(|e| format!("plan {q}: {e:?}"))?;
        let key = |e: &PlanEvent| (e.unit, e.local, format!("{:?} {:?}", e.owner, e.doing));
        let before: Vec<_> = own.events.iter().map(key).collect();
        let is_launch = |e: &PlanEvent| matches!(e.doing, Doing::Launch { .. });
        let fixed: Vec<usize> = (0..own.events.len())
            .filter(|i| !is_launch(&own.events[*i]))
            .collect();
        let on_row = |pe: &[PlanEvent], x: u64| {
            pe.iter()
                .filter(|e| e.owner == PlanOwner::Device(x))
                .map(key)
                .collect::<Vec<_>>()
        };
        let rows: Vec<_> = (0..d.devices.len() as u64)
            .map(|x| on_row(&own.events, x))
            .collect();
        let pe = by_gpu(d, q, Ghost::assume_new(), own).events;
        assert_eq!(pe.len(), before.len());
        for i in fixed {
            assert_eq!(
                key(&pe[i]),
                before[i],
                "plan {q}, event {i}: no launch, so it stays"
            );
        }
        for x in (0..d.devices.len() as u64).filter(|x| !is_host(d, *x)) {
            assert_eq!(
                on_row(&pe, x),
                rows[x as usize],
                "plan {q}, GPU {x}: its own order"
            );
            let launches: Vec<usize> = (0..pe.len())
                .filter(|i| pe[*i].owner == PlanOwner::Device(x) && is_launch(&pe[*i]))
                .collect();
            let rs = runs_on(&pe, x, &vec![true; pe.len()]);
            let all: Vec<usize> = rs.iter().flat_map(|r| r.lo..r.hi).collect();
            assert_eq!(all, launches, "plan {q}, GPU {x}: each launch in one run");
            if !launches.is_empty() {
                out.push((
                    launches.len(),
                    rs.len(),
                    rs.iter().map(|r| r.hi - r.lo).max().unwrap_or(0),
                ));
            }
        }
    }
    Ok(out)
}

/// On one GPU and on two, a serving record's launches on a GPU are one unbroken run: replay is one
/// call for hundreds of launches.
#[test]
fn a_serving_plans_launches_are_one_run() -> Result<(), String> {
    for gpus in [1, 2] {
        let r = runs(&llama(gpus)?)?;
        let served: Vec<_> = r.iter().filter(|p| p.0 > 100).collect();
        eprintln!(
            "{gpus} GPU(s): {} plan parts with over 100 launches: {served:?}",
            served.len()
        );
        assert!(!served.is_empty());
        for (launches, runs, longest) in served {
            assert_eq!((*runs, *longest), (1, *launches), "{gpus} GPU(s)");
        }
    }
    Ok(())
}

/// What ends a run: every event that does not join it, whichever row it is on: an upload or a
/// readback, of that GPU or another, a host unit, another GPU's launch, and a launch that is not
/// packed once.
#[test]
fn what_ends_a_run() {
    use coral_runtime_runner::runner::runs::{owner_ends, runs_on};
    let e = |owner, doing| PlanEvent {
        unit: 0,
        local: 0,
        owner,
        doing,
    };
    let launch = |x| e(PlanOwner::Device(x), Doing::Launch { lo: 0, hi: 1 });
    let read = |x| e(PlanOwner::Device(x), Doing::Read { buffer: 0 });
    let on = |pe: &[PlanEvent], packed: &[bool]| -> Vec<(usize, usize)> {
        runs_on(pe, 1, packed)
            .into_iter()
            .map(|r| (r.lo, r.hi))
            .collect()
    };
    let host = || {
        e(
            PlanOwner::Host(0),
            Doing::Host {
                buffer: 0,
                feeds: 0,
            },
        )
    };
    assert_eq!(
        on(&[launch(1), launch(1), launch(2), launch(2)], &[true; 4]),
        [(0, 2)]
    );
    for (name, end) in [
        ("GPU 2's launch", launch(2)),
        ("GPU 2's readback", read(2)),
        ("its readback", read(1)),
        ("a host unit", host()),
    ] {
        assert_eq!(
            on(&[launch(1), end, launch(1)], &[true; 3]),
            [(0, 1), (2, 3)],
            "{name}"
        );
    }
    assert_eq!(
        on(&[launch(1), launch(1), launch(1)], &[true, false, true]),
        [(0, 1), (2, 3)]
    );
    assert_eq!(on(&[read(1), host()], &[true; 2]), []);
    // A run is the last on its row when no event of that GPU follows, whatever the other rows still
    // do.
    assert!(owner_ends(&[launch(1), launch(2), host()], 1, 1));
    assert!(!owner_ends(&[launch(1), launch(2), read(1)], 1, 1));
}
