//! The plans of the model builder against the rules on host memory: the device table
//! (`check_device_table`), the read of each exit fact in host memory by one host unit
//! (`check_host_reads`), the static facts about host memory (`check_host_static`), the one use each
//! host buffer has (`check_host_uses`) and its one writer in a plan (`check_host_one_writer`), and
//! where each plan hands its token over (`output_fact`). A plan whose integer entry fact reads a
//! word of host memory is refused.
use crate::plans;
use coral_plan_ir::bounds::check_input_bounds;
use coral_plan_ir::data::{
    ArgData, AssertData, DeploymentData, DeviceKindData, FrameData, LinearData, PlanData, VarData,
    ViewData,
};
use coral_plan_devices::device_table::check_device_table;
use coral_plan_devices::host_reads::check_host_reads;
use coral_plan_devices::host_static::{check_host_static, ENTRY_HOST_FACT};
use coral_plan_devices::host_static::uses::check_host_uses;
use coral_plan_devices::host_static::uses::one_writer::check_host_one_writer;
use coral_plan_verifier::output_fact::{output_fact, OutputFact};
use coral_plan_ir::refusal::Refusal;
use coral_test_plans::tiny::paged::build_paged;
use coral_test_plans::block;

fn llama(gpus: u64) -> Result<DeploymentData, String> {
    Ok(plans(gpus)?.deployment.clone())
}

/// The exit facts in host memory, over all plans.
fn host_facts(d: &DeploymentData) -> usize {
    let on_host = |f: &FrameData, b: u64| {
        let device = f.allocs[f.buffers[b as usize].alloc as usize].device;
        matches!(d.devices[device as usize].kind, DeviceKindData::Host)
    };
    let facts = |p: &PlanData| {
        let host = |a: &AssertData| match a {
            AssertData::Stores { view, .. } => {
                view.cells.iter().any(|c| on_host(&p.frame, c.buffer.0))
            }
            _ => false,
        };
        p.exit.iter().filter(|a| host(a)).count()
    };
    d.plans.iter().map(facts).sum()
}

/// The input bounds, device table, host memory and host read rules over the deployment; the work of
/// the last is returned.
fn check(d: &DeploymentData) -> Result<u64, String> {
    let named = |rule: &str, r: Result<(), Refusal>| r.map_err(|e| format!("{rule}: {e:?}"));
    named("bounds", check_input_bounds(d, &mut 0))?;
    named("device table", check_device_table(d, &mut 0))?;
    named("host memory", check_host_static(d, &mut 0))?;
    let mut steps = 0;
    named(
        "host reads",
        check_host_reads(d, &vec![false; d.plans.len()], &mut steps),
    )?;
    Ok(steps)
}

/// The plans that hand `node` to the host, by `output_fact`, each with its fact.
fn handed(d: &DeploymentData, node: u64) -> Vec<(usize, OutputFact)> {
    (0..d.plans.len())
        .filter_map(|q| output_fact(d, q, node, &mut 0).map(|f| (q, f)))
        .collect()
}

/// The output node of the graph's stages.
fn output(d: &DeploymentData) -> Result<u64, String> {
    d.reference_graph
        .stages
        .iter()
        .find_map(|s| s.outputs.first().copied())
        .ok_or_else(|| "no stage emits".to_string())
}

/// Each host fact of these plans is the output's, on packed rows of one 8-byte token, and
/// `output_fact` finds it.
fn every_token_is_handed_over(d: &DeploymentData, facts: usize) -> Result<(), String> {
    check(d)?;
    assert_eq!(host_facts(d), facts);
    let found = handed(d, output(d)?);
    assert_eq!(found.len(), facts);
    for (q, f) in &found {
        assert_eq!((f.n, f.width, f.at), (1, 8, 0), "plan {q}");
        let unit = &d.plans[*q].units[f.unit as usize];
        let read = &d.contracts[unit.contract.0 as usize].events[0];
        assert_eq!(
            (read.launches[0].device, read.reads.len(), read.writes.len()),
            (f.host, 1, 0),
            "plan {q}"
        );
    }
    // A node no plan hands over.
    assert_eq!(handed(d, 0), vec![]);
    Ok(())
}

/// **`output_fact` finds the output in every plan that states it on a host**: the session emits
/// from each such plan. Gives how many there are. The load plan and the plans that take in a prompt
/// state no output.
fn every_output_is_found(d: &DeploymentData) -> Result<usize, String> {
    let node = output(d)?;
    let found: Vec<usize> = handed(d, node).iter().map(|(q, _)| *q).collect();
    let mut stated = 0;
    for (q, p) in d.plans.iter().enumerate() {
        for a in &p.exit {
            let AssertData::Stores { view, target } = a else {
                continue;
            };
            let device =
                |c: u64| p.frame.allocs[p.frame.buffers[c as usize].alloc as usize].device as usize;
            let on_host = view
                .cells
                .iter()
                .any(|c| matches!(d.devices[device(c.buffer.0)].kind, DeviceKindData::Host));
            if target.node.base.0 != node || !on_host {
                continue;
            }
            stated += 1;
            if !found.contains(&q) {
                let term = |l: &LinearData| {
                    let v = |v: &VarData| match v {
                        VarData::Dim(k) => format!("dim {k}"),
                        VarData::Param(p) => format!("param {}", p.0),
                        _ => "an item's".into(),
                    };
                    let ts: Vec<String> = l
                        .terms
                        .iter()
                        .map(|(c, x)| format!("{c} * {}", v(x)))
                        .collect();
                    format!("{} + {ts:?}", l.constant)
                };
                let bounds: Vec<String> = view.bounds.iter().map(term).collect();
                let cells: Vec<String> = view
                    .cells
                    .iter()
                    .map(|c| format!("{} wide at {}", c.width, term(&c.offset.linear)))
                    .collect();
                return Err(format!(
                    "plan {q} hands its output over, and output_fact finds none: rank {}, bounds {bounds:?}, cells {cells:?}, \
                     lane {}, group {}, pinned {}",
                    view.rank,
                    term(&view.lane),
                    term(&target.group.linear),
                    target.pin.is_some()
                ));
            }
        }
    }
    Ok(stated)
}

/// The served deployments: Llama on one and on two GPUs, the tiny paged model, and block diffusion,
/// where a round gives a block of its request's buffer part, from the first round on.
#[test]
fn every_plan_that_states_an_output_on_the_host_has_its_output_fact() -> Result<(), String> {
    assert_eq!(every_output_is_found(&llama(1)?)?, 31);
    assert_eq!(every_output_is_found(&llama(2)?)?, 33);
    assert_eq!(every_output_is_found(&build_paged()?.deployment)?, 3);
    let blocks = [
        block::plans(block::config(6))?.data,
        block::plans(block::smallest())?.data,
    ];
    for d in blocks {
        assert_eq!(every_output_is_found(&d)?, 1);
    }
    Ok(())
}

#[test]
fn llama_on_one_gpu_hands_every_token_over() -> Result<(), String> {
    every_token_is_handed_over(&llama(1)?, 31)
}

/// Each host buffer is a staging slot, an outbox or an inbox, and one event at most writes it, in
/// every plan of each builder. A weight's bytes in the load plan are an inbox: host code alone
/// reads them.
#[test]
fn every_host_buffer_has_one_use() -> Result<(), String> {
    let small = coral_test_plans::tiny::embed::deployment()?.data;
    let block = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    for d in [
        llama(1)?,
        llama(2)?,
        build_paged()?.deployment,
        small,
        block,
    ] {
        check(&d)?;
        check_host_uses(&d, &mut 0).map_err(|e| format!("{e:?}"))?;
        check_host_one_writer(&d, &mut 0).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

#[test]
fn llama_on_two_gpus_hands_every_token_over() -> Result<(), String> {
    every_token_is_handed_over(&llama(2)?, 33)
}

#[test]
fn the_tiny_paged_plans_hand_every_token_over() -> Result<(), String> {
    every_token_is_handed_over(&build_paged()?.deployment, 3)
}

/// `l` at the parameters `ps` and the coordinates that `dim` gives.
fn value(l: &LinearData, ps: &[i64], dim: &dyn Fn(usize) -> i64) -> i64 {
    assert!(l.stride_terms.is_empty());
    let term = |(c, v): &(i64, VarData)| match v {
        VarData::Param(p) => c * ps[p.0 as usize],
        VarData::Dim(k) => c * dim(*k as usize),
        _ => panic!("a term of an item"),
    };
    l.constant + l.terms.iter().map(term).sum::<i64>()
}

/// The bytes of its buffer that a view with one cell reaches at the parameters `ps`, from the first
/// to past the last.
fn reach(v: &ViewData, ps: &[i64]) -> (i64, i64) {
    let [c] = &v.cells[..] else {
        panic!("a view of one cell")
    };
    assert!(
        v.guards.is_empty()
            && c.offset.words.is_empty()
            && c.offset
                .linear
                .terms
                .iter()
                .all(|t| t.0 >= 0 || matches!(t.1, VarData::Param(_)))
    );
    let last = |k: usize| value(&v.bounds[k], ps, &|_| panic!("a bound of a coordinate")) - 1;
    let at = |dim: &dyn Fn(usize) -> i64| value(&c.offset.linear, ps, dim);
    (at(&|_| 0), at(&last) + c.width as i64)
}

/// **A record with fewer live picks than its plan has places**: the read-back's call names the
/// whole outbox, and that is the slot the host reads. So the slot must lie in what the read unit's
/// contract reads (`works_fit` asks it of every record). The live rows alone, which are what the
/// exit fact names, do not hold it. Each plan at its fewest and its most live rows. Gives the plans
/// that have four places or more and at their fewest live rows one pick.
fn every_slot_is_read_whole(d: &DeploymentData) -> usize {
    let mut few = 0;
    for (q, f) in handed(d, output(d).expect("an output")) {
        let p = &d.plans[q];
        let event = |u: u64| &d.contracts[p.units[u as usize].contract.0 as usize].events[0];
        let AssertData::Stores { view, .. } = &p.exit[f.exit as usize] else {
            panic!("plan {q}: a stored fact")
        };
        let (read, copy) = (&event(f.unit).reads[0], event(f.writer));
        let [_, ArgData::Ptr { buffer, offset }, ArgData::Scalar { value: bytes, .. }] =
            &copy.launches[0].args[..]
        else {
            panic!("plan {q}: a copy's arguments")
        };
        assert_eq!(
            (buffer.0, read.cells[0].buffer.0),
            (f.buffer, f.buffer),
            "plan {q}"
        );
        for least in [true, false] {
            let ps: Vec<i64> = p
                .frame
                .params
                .iter()
                .map(|x| if least { x.0 } else { x.1 })
                .collect();
            let word = |l: &LinearData| value(l, &ps, &|_| panic!("an argument of a coordinate"));
            let slot = (
                word(&offset.linear),
                word(&offset.linear) + word(&bytes.linear),
            );
            let (block, live) = (reach(read, &ps), reach(view, &ps));
            assert_eq!(
                block, slot,
                "plan {q}: what the unit reads and the slot, at {ps:?}"
            );
            assert_eq!(
                reach(&copy.writes[0], &ps),
                slot,
                "plan {q}: what the copy writes, at {ps:?}"
            );
            assert!(
                slot.0 <= live.0 && live.1 <= slot.1,
                "plan {q}: {live:?} sticks out of {slot:?}"
            );
            if least && slot.1 >= 32 && live == (0, 8) {
                few += 1;
            }
        }
    }
    few
}

#[test]
fn the_host_reads_the_whole_slot_of_a_record_with_fewer_picks_than_places() -> Result<(), String> {
    for gpus in [1, 2] {
        let few = every_slot_is_read_whole(&llama(gpus)?);
        assert!(
            few > 0,
            "{gpus} GPUs: no plan with four places and one live pick"
        );
        println!("{gpus} GPUs: {few} plans have four places or more and take a record of one pick");
    }
    every_slot_is_read_whole(&build_paged()?.deployment);
    let block = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    // The block's round: one place of a whole block, found and read whole.
    assert_eq!(handed(&block, output(&block)?).len(), 1);
    every_slot_is_read_whole(&block);
    Ok(())
}

/// The first integer entry fact of plan `q` with its word in buffer `b` instead.
fn entry_word_in(d: &DeploymentData, q: usize, b: u64) -> Result<(DeploymentData, usize), String> {
    let mut d = d.clone();
    let entry = &mut d.plans[q].entry;
    let x = entry
        .iter()
        .position(|a| !matches!(a, AssertData::Stores { .. }))
        .ok_or("an integer entry fact")?;
    let term = match &mut entry[x] {
        AssertData::AllHold { conclusion, .. } => conclusion,
        AssertData::Distinct { value, .. } => value,
        AssertData::Apart { left, .. } => &mut left.value,
        AssertData::Stores { .. } => return Err("a stored fact".into()),
    };
    term.words
        .first_mut()
        .ok_or("the fact's term reads a word")?
        .1
        .buffer
        .0 = b;
    Ok((d, x))
}

/// An integer entry fact is carried from record to record, so the word it reads must keep its
/// address. An inbox has a new name in every record, and a staging slot is another one: the fact is
/// refused over either.
#[test]
fn an_integer_entry_fact_over_an_inbox_or_a_slot_is_refused() -> Result<(), String> {
    let d = llama(1)?;
    let p = &d.plans[0];
    let events = || {
        p.units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events)
    };
    // A host unit's fill: it reads the inbox and writes the slot.
    let is_host = |r: u64| matches!(d.devices[r as usize].kind, DeviceKindData::Host);
    let fill = events()
        .find(|e| is_host(e.launches[0].device) && !e.reads.is_empty() && !e.writes.is_empty())
        .ok_or("a unit fills a slot")?;
    for b in [
        fill.reads[0].cells[0].buffer.0,
        fill.writes[0].write_units[0].buffer.0,
    ] {
        let (bad, x) = entry_word_in(&d, 0, b)?;
        match check_host_static(&bad, &mut 0) {
            Err(Refusal::Failed { cause, values, .. }) => {
                assert_eq!((cause, values), (ENTRY_HOST_FACT, vec![x as i64]))
            }
            r => return Err(format!("an entry fact over host buffer {b}: {r:?}")),
        }
    }
    Ok(())
}

/// The work of the host read check on the largest plans: a few steps a unit and exit fact.
#[test]
fn the_work_stays_near_the_units() -> Result<(), String> {
    let d = llama(2)?;
    let size: usize = d.plans.iter().map(|p| p.units.len() + p.exit.len()).sum();
    let steps = check(&d)?;
    assert!(
        steps <= 16 * size as u64,
        "{steps} steps for {size} units and exit facts"
    );
    Ok(())
}
