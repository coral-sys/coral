//! What the plan data says, and that `verify_plan` accepts it and refuses it changed.
use coral_plan_ir::each_part::Sequential;
use coral_cpu_kernels::catalog;
use coral_model_diffusion::graph::{nodes, BlockDiffusion, STAGE_LOAD};
use coral_planner_block_diffusion::plan::{
    build, BlockPlan, BlockPlanRefusal, BEFORE, DEVICE, INPUT_PLAN, HOST, LOAD_PLAN, ROUND_PLAN,
    READER, UNIT,
};
use coral_plan_ir::data::{ArgData, AssertData, DeploymentData, PortData, VarData, ViewData};
use coral_plan_ir::refusal::{Refusal, Rule, Site};
use coral_graph_ir::ids::NodeIx;
use coral_plan_analysis::contract_check::check_contract;
use coral_plan_devices::launch_args::check_args;
use coral_plan_ir::ids::{BufferIx, PlanIx, UnitIx};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::config::reference_of;
use coral_plan_schema::data::{GraphWire, InputWire};
use coral_test_plans::listed::lists_of;
use coral_test_plans::block::{plan, plans as block_plans, config, smallest, target, REQUESTS};
pub use coral_test_plans::block::{BlockLibrary, Rounds};
use coral_test_plans::loads::{wrong_loads, LOAD_REFUSALS};
use coral_test_plans::read::{model, node, param, ReadBlockPlan};

fn built() -> ReadBlockPlan {
    block_plans(config(6)).expect("a plan")
}

/// Why `verify_plan` refuses the plans after `change`: `None` when it accepts them.
fn refused(change: impl Fn(&mut DeploymentData)) -> Option<Refusal> {
    let model = model(&BlockDiffusion, config(6)).expect("a model");
    let mut d = built().data;
    change(&mut d);
    verify_plan::<BlockLibrary>(&model, &d).err()
}

#[test]
fn verify_plan_accepts_the_three_plans() {
    if let Some(why) = refused(|_| {}) {
        panic!("{why:?}");
    }
}

/// The plans of this model's graph as `change` leaves it, by the function that a model crate from
/// outside calls.
fn from_outside(
    change: impl Fn(&mut GraphWire),
    max_prompt_tokens: u64,
) -> Result<BlockPlan, BlockPlanRefusal> {
    let mut m = reference_of(&BlockDiffusion, &mut config(6)).expect("a model");
    change(&mut m.data.graph);
    build(m, &catalog(), &target(), max_prompt_tokens)
}

/// **A model crate gets the plans of its own graph** ([`build`]): over this model's graph they are
/// [`plan`]'s.
#[test]
fn the_builder_takes_a_graph_from_outside() {
    let own = plan(&mut config(6), &catalog(), &target()).expect("plans");
    assert_eq!(from_outside(|_| (), 6).expect("plans").data, own.data);
}

/// **A graph of another form is refused by what is wrong with it**, before a kernel is asked for:
/// none of these comes back as a plan that lacks something.
#[test]
fn the_builder_refuses_a_graph_of_another_form() {
    let n = nodes(&mut config(6)).expect("nodes");
    let (prompt, weight, ids, logits, block) =
        (n.prompt.0, n.weights.0, n.ids.0, n.logits.0, n.unmask.0);
    let given = |g: &mut GraphWire, all: Vec<u64>| {
        g.stages
            .iter_mut()
            .filter(|s| s.outputs == [block])
            .for_each(|s| s.outputs.clone_from(&all));
    };
    // The block reads the logits of its own step, and the ids the block of the step before.
    let of_the_block = |g: &mut GraphWire, change: &dyn Fn(&mut InputWire)| {
        let i = g.nodes[block as usize]
            .inputs
            .iter_mut()
            .find(|i| i.source.base.0 == logits);
        change(i.expect("the logits"));
    };
    let client = |g: &mut GraphWire, at: u64| g.nodes[at as usize].op = g.nodes[prompt as usize].op;
    let why = |change: &dyn Fn(&mut GraphWire)| match from_outside(change, 6) {
        Err(BlockPlanRefusal::Shape(why)) => why,
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("there are plans"),
    };
    assert_eq!(
        why(&|g| g.lens.truncate(1)),
        "the graph has not one length for each node"
    );
    assert_eq!(
        why(&|g| g.nodes[ids as usize].op = 999),
        "a node names no row of the operators"
    );
    assert_eq!(
        why(&|g| client(g, weight)),
        "the graph has not one input of the client"
    );
    assert_eq!(
        why(&|g| given(g, vec![])),
        "the graph gives out not one value"
    );
    assert_eq!(
        why(&|g| given(g, vec![block, logits])),
        "the graph gives out not one value"
    );
    assert_eq!(
        why(&|g| of_the_block(g, &|i| i.source.base.0 = 9999)),
        "a node reads one that is not there"
    );
    let kept = "a later record reads a value that is neither the prompt nor the block";
    assert_eq!(why(&|g| of_the_block(g, &|i| i.lo = 1)), kept);
    let after = "a node reads one of its step that does not come before it";
    assert_eq!(
        why(&|g| of_the_block(g, &|i| i.source.base.0 = block)),
        after
    );
    let own_step = |g: &mut GraphWire| {
        let all = g.nodes.iter_mut().flat_map(|n| &mut n.inputs);
        all.filter(|i| i.source.base.0 == weight)
            .for_each(|i| i.lo = 0);
    };
    assert_eq!(why(&own_step), "a weight is not on a load step");
    assert!(matches!(
        from_outside(|_| (), 0),
        Err(BlockPlanRefusal::Shape("a prompt may have no token"))
    ));
}

#[test]
fn verify_plan_accepts_the_smallest_models_plans() {
    let model = model(&BlockDiffusion, smallest()).expect("a model");
    let b = block_plans(smallest()).expect("a plan");
    // The input record, a round, and two units for each of the four weights.
    assert_eq!(
        b.data
            .plans
            .iter()
            .map(|p| p.units.len())
            .collect::<Vec<_>>(),
        [2, 12, 8]
    );
    assert_eq!(verify_plan::<BlockLibrary>(&model, &b.data).err(), None);
}

/// The rule that refuses the plans after `change`.
fn rule_against(change: impl Fn(&mut DeploymentData)) -> Option<Rule> {
    match refused(change)? {
        Refusal::Failed { rule, .. } => Some(rule),
        other => panic!("{other:?}"),
    }
}

/// The controls: each plan lost one thing that makes it right.
#[test]
fn verify_plan_refuses_a_changed_plan() {
    let n = nodes(&mut config(6)).expect("nodes");
    let forget = |d: &mut DeploymentData, plan: usize, node: NodeIx| {
        d.plans[plan].entry.retain(
            |a| !matches!(a, AssertData::Stores { target, .. } if target.node.base == node),
        );
    };
    // A round that does not say where it finds the block of the round before, or the prompt; an
    // input record without its tokens.
    assert_eq!(
        rule_against(|d| forget(d, ROUND_PLAN, node(n.unmask))),
        Some(Rule::ReachingDefs)
    );
    assert_eq!(
        rule_against(|d| forget(d, ROUND_PLAN, node(n.prompt))),
        Some(Rule::ReachingDefs)
    );
    assert_eq!(
        rule_against(|d| forget(d, INPUT_PLAN, node(n.prompt))),
        Some(Rule::ReachingDefs)
    );
    // The prompt's copy to the device does not say which bytes it writes.
    let silent = |d: &mut DeploymentData| {
        let upload = d.plans[INPUT_PLAN].units[1].contract.0 as usize;
        d.contracts[upload].events[0].writes[0].write_units.clear();
    };
    assert_eq!(rule_against(silent), Some(Rule::Contract));
    // The host reads a block while the device may still be copying it: the check of the host reads
    // refuses it first.
    let hasty = |d: &mut DeploymentData| {
        d.plans[ROUND_PLAN]
            .units
            .last_mut()
            .expect("a unit")
            .waits
            .clear()
    };
    assert_eq!(rule_against(hasty), Some(Rule::Devices));
}

/// The load plan is refused when an upload may start before its host unit has filled the slot, when
/// two host units fill one slot, and when a host unit reads another weight than its slot is said to
/// hold.
#[test]
fn verify_plan_refuses_a_changed_load_plan() {
    let wrong = wrong_loads(&built().data, LOAD_PLAN).expect("two weights of one size");
    for (w, (rule, cause)) in wrong.iter().zip(LOAD_REFUSALS) {
        let refused = refused(|d| *d = w.clone());
        assert!(
            matches!(&refused, Some(Refusal::Failed { rule: r, cause: c, .. }) if *r == rule && *c == cause),
            "{cause}: {refused:?}"
        );
    }
}

/// The check of one contract alone, for every unit: its views are defined and every access is
/// inside its buffer.
#[test]
fn every_contract_is_checked() {
    let d = built().data;
    for (p, plan) in d.plans.iter().enumerate() {
        for u in 0..plan.units.len() {
            let mut steps: u64 = 0;
            if let Err(e) = check_contract(&d, PlanIx(p as u64), UnitIx(u as u64), &mut steps) {
                panic!("plan {p} unit {u}: {e:?}");
            }
            let c = plan.units[u].contract;
            let site = Site {
                plan: Some(p as u64),
                unit: Some(UnitIx(u as u64)),
                contract: Some(c),
                ..Site::none()
            };
            if let Err(e) = check_args(
                &d.devices,
                &plan.frame,
                &d.contracts[c.0 as usize],
                site,
                &mut steps,
            ) {
                panic!("plan {p} unit {u}: {e:?}");
            }
        }
    }
}

/// The block plans load no word in any name, so no staged table needs a single writer: the check
/// passes on an empty set.
#[test]
fn the_staged_table_check_passes_with_no_table() {
    use coral_plan_verifier::only_upload::{check_staged_tables, name_tables};
    let d = built().data;
    assert!((0..d.plans.len()).all(|q| name_tables(&d, q).is_empty()));
    assert_eq!(
        check_staged_tables(&d, &lists_of(&d), &Sequential, &mut 0),
        Ok(())
    );
}

/// Every copy names its source, its goal and its bytes, and has the copy digest of the row that it
/// runs on.
#[test]
fn every_copy_says_where_from_and_where_to() {
    let b = built();
    let copies = |plan: usize| -> Vec<(u64, Option<u64>, u64, u64)> {
        let frame = &b.data.plans[plan].frame;
        let device = |b: BufferIx| frame.allocs[frame.buffers[b.0 as usize].alloc as usize].device;
        let units = b.data.plans[plan]
            .units
            .iter()
            .map(|u| &b.data.contracts[u.contract.0 as usize]);
        units
            .filter(|c| c.body.is_empty() && !c.outputs.is_empty())
            .map(|c| {
                let l = &c.events[0].launches[0];
                let [ArgData::Ptr { buffer: from, .. }, ArgData::Ptr { buffer: to, .. }, ArgData::Scalar { width: 8, .. }] =
                    l.args[..]
                else {
                    panic!("a copy of another form");
                };
                let digest = if l.device == HOST { target().host_copy_digest } else { target().copy_digest };
                assert_eq!(l.digest, digest);
                (l.device, l.peer, device(from), device(to))
            })
            .collect()
    };
    let (fill, up) = ((HOST, None, HOST, HOST), (DEVICE, Some(HOST), HOST, DEVICE));
    let back = (DEVICE, Some(READER), DEVICE, READER);
    assert_eq!(copies(INPUT_PLAN), [fill, up]);
    assert_eq!(copies(ROUND_PLAN), [back]);
    assert_eq!(copies(LOAD_PLAN), [fill, up].repeat(b.weights.len()));
}

/// A round's last unit is the host's reading of the block: of all that the copy before it wrote,
/// where the last exit fact lies, on a stream of its own, after that copy.
#[test]
fn the_host_reads_each_block_after_its_copy() {
    let b = built();
    let d = &b.data;
    let form = |v: &ViewData| {
        let sizes: Vec<_> = v
            .bounds
            .iter()
            .map(|l| (l.constant, l.terms.len()))
            .collect();
        let cells = v
            .cells
            .iter()
            .map(|c| (c.buffer, c.offset.linear.constant, c.width));
        (v.rank, sizes, cells.collect::<Vec<_>>(), v.codec)
    };
    let plan = &d.plans[ROUND_PLAN];
    let n = plan.units.len();
    let contract = |u: usize| &d.contracts[plan.units[u].contract.0 as usize];
    let (copy, read) = (&contract(n - 2).events[0], &contract(n - 1).events[0]);
    let l = &read.launches[0];
    assert_eq!(
        (l.device, l.peer, &l.digest),
        (READER, None, &target().host_read_digest)
    );
    assert!(read.writes.is_empty() && contract(n - 1).outputs.is_empty());
    let Some(AssertData::Stores { view, .. }) = plan.exit.last() else {
        panic!("the last fact is about the block");
    };
    assert_eq!(
        (read.reads.len(), form(&read.reads[0])),
        (1, form(&copy.writes[0]))
    );
    assert_eq!(
        (read.reads[0].cells[0].buffer, view.cells[0].buffer),
        (b.block, b.block)
    );
    assert_eq!(
        (
            plan.streams,
            plan.units[n - 1].stream.0,
            &plan.units[n - 1].waits
        ),
        (2, 1, &vec![UnitIx(n as u64 - 2)])
    );
}

/// The prompt's tokens and the block, and no other value, lie in the request's own buffer part:
/// every access of the input's and the round's plans and every fact about them is shifted by it,
/// and the parts fill the buffer.
#[test]
fn what_stays_of_a_request_lies_in_its_own_unit() {
    let b = built();
    let d = &b.data;
    let n = nodes(&mut config(6)).expect("nodes");
    let kept: Vec<usize> = (0..b.strides.len()).filter(|i| b.strides[*i] > 0).collect();
    let mut both = vec![n.prompt.0 as usize, n.unmask.0 as usize];
    both.sort_unstable();
    assert_eq!(kept, both);
    for plan in [INPUT_PLAN, ROUND_PLAN].map(|p| &d.plans[p]) {
        assert_eq!(plan.frame.params[UNIT.0 as usize], (0, REQUESTS as i64 - 1));
        let events = plan
            .units
            .iter()
            .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
        let accesses = events.flat_map(|e| e.reads.iter().chain(&e.writes));
        let stated = plan.entry.iter().chain(&plan.exit).filter_map(|a| match a {
            AssertData::Stores { view, .. } => Some(view),
            _ => None,
        });
        for c in accesses
            .chain(stated)
            .flat_map(|v| v.cells.iter().chain(&v.write_units))
        {
            let unit =
                |(_, v): &&(i64, VarData)| matches!(v, VarData::Param(p) if *p == param(UNIT));
            let shift: i64 = c.offset.linear.terms.iter().filter(unit).map(|t| t.0).sum();
            let stride = b
                .buffers
                .iter()
                .position(|x| *x == c.buffer)
                .map_or(0, |i| b.strides[i]);
            assert_eq!(shift, stride as i64);
        }
        for i in &kept {
            let alloc =
                &plan.frame.allocs[plan.frame.buffers[b.buffers[*i].0 as usize].alloc as usize];
            assert_eq!(alloc.tiles[0].constant as u64, b.strides[*i] * REQUESTS);
        }
    }
}

/// The buffers of what outlives a record come first in every plan, alike: weights in node order,
/// then the prompt and the block.
#[test]
fn what_lasts_has_one_number_and_one_size_in_every_plan() {
    let b = built();
    let n = nodes(&mut config(6)).expect("nodes");
    let mut order: Vec<u64> = b.weights.iter().map(|(n, ..)| n.0).collect();
    order.sort_unstable();
    order.extend([n.prompt.0, n.unmask.0]);
    assert_eq!(b.lasting, order.len());
    for (at, node) in order.iter().enumerate() {
        assert_eq!(b.buffers[*node as usize].0, at as u64);
    }
    let first = |p: usize| -> Vec<(u64, i64)> {
        let frame = &b.data.plans[p].frame;
        let alloc = |i: usize| &frame.allocs[frame.buffers[i].alloc as usize];
        (0..b.lasting)
            .map(|i| (alloc(i).device, alloc(i).tiles[0].constant))
            .collect()
    };
    assert!(first(LOAD_PLAN)
        .iter()
        .all(|(d, bytes)| *d == DEVICE && *bytes > 0));
    assert_eq!(
        [first(INPUT_PLAN), first(ROUND_PLAN)],
        [first(LOAD_PLAN), first(LOAD_PLAN)]
    );
    // The load brings each weight to its own.
    for (node, device, _) in &b.weights {
        assert_eq!(b.buffers[node.0 as usize], *device);
    }
}

#[test]
fn a_deployment_for_no_request_has_no_plan() {
    let none = coral_planner_block_diffusion::plan::BlockTarget {
        requests: 0,
        ..target()
    };
    assert!(plan(&mut config(6), &catalog(), &none).is_err());
}

/// Every write of every unit names the bytes it writes: a write without them would be seen by no
/// check of what may overlap.
#[test]
fn every_write_names_its_bytes() {
    let d = built().data;
    let writes = d
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.writes);
    assert!(writes.into_iter().all(|v| !v.write_units.is_empty()));
}

/// Each request's rows lie in its request slot's part of a buffer (`+ size * slot`), and every plan
/// writes such a buffer in the record's own part only: a store moved by one request slot is
/// refused.
#[test]
fn a_record_writes_its_own_buffer_part_only() {
    use coral_plan_dataflow::param_parts::{check_param_parts, part_of_x, CAUSE_PART_WRITE};
    let mut d = built().data;
    assert_eq!(check_param_parts(&d, &mut 0), Ok(()));
    let parts = |a: &AssertData| match a {
        AssertData::Stores { view, .. } => view
            .cells
            .iter()
            .find_map(|c| Some((c.buffer.0, part_of_x(&c.offset.linear.terms)?.size))),
        _ => None,
    };
    let buffer_parts: Vec<(u64, i64)> =
        d.plans[ROUND_PLAN].entry.iter().filter_map(parts).collect();
    assert_eq!(
        buffer_parts.len(),
        2,
        "the input's rows and the block before"
    );
    let (buffer, size) = buffer_parts[1];
    let of_round: Vec<usize> = d.plans[ROUND_PLAN]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .collect();
    let mut stores = 0;
    for k in of_round {
        for c in d.contracts[k]
            .events
            .iter_mut()
            .flat_map(|e| &mut e.writes)
            .flat_map(|v| &mut v.write_units)
        {
            if c.buffer.0 == buffer {
                c.offset.linear.constant += size;
                stores += 1;
            }
        }
    }
    assert!(stores > 0);
    let refused = check_param_parts(&d, &mut 0);
    assert!(
        matches!(
            refused,
            Err(Refusal::Failed {
                cause: CAUSE_PART_WRITE,
                ..
            })
        ),
        "{refused:?}"
    );
}

/// A round's fact about a weight has the record's count of requests as its first bound, a parameter
/// that is 1 in every plan, where the load plan's has 1: the two say the same.
#[test]
fn the_weights_are_stated_whole() {
    use coral_plan_dataflow::kept_whole::{check_kept_whole, check_load_states};
    let d = built().data;
    let n = coral_test_plans::lasting::count(&d, LOAD_PLAN);
    println!("block: {} plans, {n:?}", d.plans.len());
    assert!(n.all_judged());
    assert_eq!(
        (
            check_kept_whole(&d, &Sequential, &mut 0),
            check_load_states(&d, LOAD_PLAN, &mut 0)
        ),
        (Ok(()), Ok(()))
    );
}

#[test]
fn a_round_computes_every_node_once_and_the_others_none() {
    let d = built().data;
    let made = |plan: usize| {
        let mut m: Vec<u64> = d.plans[plan]
            .units
            .iter()
            .flat_map(|u| &u.binding.body_nodes)
            .map(|n| n.base.0)
            .collect();
        m.sort_unstable();
        m
    };
    assert!(made(INPUT_PLAN).is_empty());
    assert_eq!(made(ROUND_PLAN), d.reference_graph.stages[1].nodes);
    assert!(made(LOAD_PLAN).is_empty());
}

/// What a record needs from other steps is a fact at both ends, under names that say which step it
/// is.
#[test]
fn what_the_next_record_reads_is_stated_at_both_ends() {
    let b = built();
    let d = &b.data;
    let n = nodes(&mut config(6)).expect("nodes");
    // The steps node `node` has a fact for: the key group, and the device that has the value.
    let named = |plan: usize, facts: &[AssertData], node: u64| -> Vec<(i64, u64)> {
        let frame = &d.plans[plan].frame;
        let device = |v: &ViewData| {
            frame.allocs[frame.buffers[v.cells[0].buffer.0 as usize].alloc as usize].device
        };
        facts
            .iter()
            .filter_map(|a| match a {
                AssertData::Stores { view, target } if target.node.base.0 == node => {
                    Some((target.group.linear.constant, device(view)))
                }
                _ => None,
            })
            .collect()
    };
    let ends = |plan: usize, node: u64| {
        let p = &d.plans[plan];
        (named(plan, &p.entry, node), named(plan, &p.exit, node))
    };
    // The prompt's tokens are the request's (group 0): the host has them at first, the device from
    // then on.
    assert_eq!(
        ends(INPUT_PLAN, n.prompt.0),
        (vec![(0, HOST)], vec![(0, DEVICE)])
    );
    assert_eq!(
        ends(ROUND_PLAN, n.prompt.0),
        (vec![(0, DEVICE)], vec![(0, DEVICE)])
    );
    // The weights are the load step's (-1).
    for w in &d.reference_graph.stages[STAGE_LOAD as usize].nodes {
        assert_eq!(ends(LOAD_PLAN, *w), (vec![(-1, HOST)], vec![(-1, DEVICE)]));
        assert_eq!(ends(INPUT_PLAN, *w), (vec![], vec![]));
        assert_eq!(
            ends(ROUND_PLAN, *w),
            (vec![(-1, DEVICE)], vec![(-1, DEVICE)])
        );
    }
    // A round finds the block of the round before (-3), if there is one, and leaves its own (-2),
    // for the next one and for the host.
    let own = vec![(-2, DEVICE), (-2, READER)];
    assert_eq!(ends(INPUT_PLAN, n.unmask.0), (vec![], vec![]));
    assert_eq!(ends(ROUND_PLAN, n.unmask.0), (vec![(-3, DEVICE)], own));
    // No fact at an end is about an integer.
    let all = d.plans.iter().flat_map(|p| p.entry.iter().chain(&p.exit));
    assert!(all
        .into_iter()
        .all(|a| matches!(a, AssertData::Stores { .. })));
}

/// A request's first round follows no round: the port for the block before has no member then, and
/// no port takes zeros.
#[test]
fn a_round_reads_at_most_one_block_before_it() {
    let d = built().data;
    let ports: Vec<_> = d.contracts.iter().flat_map(|c| &c.inputs).collect();
    assert!(ports.iter().all(|p| p.zero.is_empty()));
    let by_before = |p: &&&PortData| matches!(&p.members.linear.terms[..], [(1, VarData::Param(p))] if p.0 == 2);
    assert_eq!(ports.iter().filter(by_before).count(), 1);
    let before = [INPUT_PLAN, ROUND_PLAN].map(|p| d.plans[p].frame.params[BEFORE.0 as usize]);
    assert_eq!(before, [(0, 0), (0, 1)]);
    assert!(d.reference_graph.padding.pad.is_none());
}

/// The buffers with a part for each request and the weights have one home each across the three
/// plans (the session's check at open).
#[test]
fn the_kept_and_weight_allocations_take_one_home_each() {
    use coral_runtime_execution::session::homes::kept::check_kept_allocation_ranges;
    use crate::names::ranges_at_open;
    use coral_test_plans::homes::{homes_named, shared_allocation_ranges};
    let d = built().data;
    let of = shared_allocation_ranges(&d);
    assert_eq!(
        check_kept_allocation_ranges(&d, &of, homes_named(&of)),
        Ok(())
    );
    assert_eq!(ranges_at_open(&d).err(), None);
}
