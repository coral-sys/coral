//! **The check that a captured graph's calls are the plan's launches, tested by itself**: it is
//! `graph_order`'s (tests/graph_order/guard.rs), and that program needs `--cfg coral_graph_probe`,
//! on a card or on the fake one.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/guard.rs"]
mod guard;

use coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_device_mi210::constants;
use coral_plan_schema::data::{ArgWire, ViewWire};
use coral_llama31_mi210::{MI210, MI210_TWO};
use coral_test_plans::{config, llama::EIGHT_B};
use guard::{fixed, from_nowhere, is_plan, kept_regions, kernels, pool_of_buffer, Asked, Nobodys};
use std::collections::BTreeSet;

fn served(gpus: u64) -> Plans {
    let f = constants();
    let world = if gpus > 1 { MI210_TWO } else { MI210 }.config.world;
    let at = Placement {
        device_kind: f.device_kind,
        backend: f.backend,
        devices: (f.first_gpu..)
            .take(usize::try_from(gpus).unwrap())
            .collect(),
        rows_per_page: world.page_rows,
        pages: vec![world.max_pages.unwrap_or(0) * gpus],
        slots: f.max_requests,
        recurrent_states: None,
        copy_digest: f.copy_digest,
        host_copy_digest: f.host_copy_digest.to_vec(),
        host_read_digest: f.host_read_digest.to_vec(),
        host_slice_digest: f.host_slice_digest.to_vec(),
    };
    let source = config(EIGHT_B).unwrap();
    let model = MI210.model.read(source.clone()).unwrap();
    coral_llama31_mi210::plans(source, &model, &(MI210.catalog)(), &at).unwrap()
}

/// **Every region of Llama's pool lasts on each GPU**, by the plans' entry facts: each step reads
/// the pages that others wrote.
#[test]
fn each_region_of_a_store_that_is_read_lasts() {
    for gpus in [1, 2] {
        let p = served(gpus);
        let d = coral_plan_verifier::from_wire::deployment_of(p.deployment.clone());
        for rank in 0..gpus {
            let of = |x: &(
                u64,
                coral_planner_lm::plan::frame::Home,
                coral_plan_schema::ids::BufferIxWire,
            )| (x.0, x.2 .0);
            let homes = p
                .plans
                .iter()
                .flat_map(|q| q.homes.iter().map(move |x| (&q.homes, of(x))));
            let all: BTreeSet<usize> = homes
                .filter(|x| x.1 .0 == rank)
                .filter_map(|(homes, (_, b))| pool_of_buffer(homes, rank, b))
                .collect();
            assert!(!all.is_empty(), "GPU {rank} of {gpus}");
            assert_eq!(kept_regions(&d, &p, rank), all, "GPU {rank} of {gpus}");
        }
    }
}

/// **A word that kernels only set a bit in is no value that a plan reads from nowhere**, and one
/// that somebody reads is. Llama's error word, with every other buffer there from the start.
/// Planted: the kernels that set the word only read it.
#[test]
fn an_error_word_is_read_by_nobody() {
    let p = served(1);
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .unwrap();
    let is_word = |h: &Home| *h == Home::Shared("err".into());
    let word = p.plans[q]
        .homes
        .iter()
        .find(|x| is_word(&x.1))
        .expect("an error word")
        .2
         .0;
    let at = |b: u64| Some((0x1000 * (b + 1), 0x1000 * (b + 1) + 4));
    let buffers = 0..p.deployment.plans[q].frame.buffers.len() as u64;
    let there: Vec<(u64, u64)> = buffers.filter(|b| *b != word).filter_map(at).collect();
    let mut d = p.deployment;
    let found = from_nowhere(&d, q, constants().first_gpu, &there, at);
    assert_eq!(
        (found.read, found.changed),
        (BTreeSet::new(), [word].into())
    );
    let mut unset = 0;
    for v in d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.writes)
    {
        for cells in [&mut v.cells, &mut v.write_units] {
            let all = cells.len();
            cells.retain(|c| c.buffer.0 != word);
            unset += all - cells.len();
        }
    }
    assert!(unset > 0);
    assert_eq!(
        from_nowhere(&d, q, constants().first_gpu, &there, at).read,
        [word].into()
    );
}

/// **A kernel that adds into a buffer which nobody made is told**, though nobody reads the buffer
/// behind it: an older record's bytes stay in what it leaves. Planted in the last kernel of Llama's
/// step.
#[test]
fn a_buffer_that_is_only_changed_is_told() {
    let p = served(1);
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .unwrap();
    let mut d = p.deployment;
    let of = |v: &[ViewWire]| -> BTreeSet<u64> {
        v.iter()
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer.0)
            .collect()
    };
    let row = constants().first_gpu;
    let units: Vec<usize> = d.plans[q]
        .units
        .iter()
        .map(|u| usize::try_from(u.contract.0).unwrap())
        .collect();
    let runs = |k: &&usize| {
        let of = d.contracts[**k]
            .events
            .last()
            .filter(|e| !e.writes.is_empty());
        of.is_some_and(|e| {
            e.launches
                .iter()
                .all(|l| l.device == row && l.peer.is_none())
        })
    };
    let last = *units.iter().rev().find(runs).expect("a kernel");
    let changed = d.contracts[last].events.last_mut().unwrap();
    let news: Vec<ViewWire> = changed.writes.clone();
    let left = of(&news)
        .difference(&of(&changed.reads))
        .copied()
        .next()
        .expect("a buffer that it only writes");
    let at = |b: u64| Some((0x1000 * (b + 1), 0x1000 * (b + 1) + 4));
    changed.reads.extend(news);
    let there: Vec<(u64, u64)> = (0..d.plans[q].frame.buffers.len() as u64)
        .filter(|b| *b != left)
        .filter_map(at)
        .collect();
    // Nobody but that kernel writes it, and what reads it then is not a kernel of the plan.
    for k in units.iter().filter(|k| **k != last) {
        for e in &mut d.contracts[*k].events {
            for v in e.writes.iter_mut().chain(&mut e.reads) {
                v.cells.retain(|c| c.buffer.0 != left);
                v.write_units.retain(|c| c.buffer.0 != left);
            }
        }
    }
    assert_eq!(
        from_nowhere(&d, q, row, &there, at),
        Nobodys {
            changed: [left].into(),
            ..Nobodys::default()
        }
    );
}

/// **What a GPU sends by a call that takes another GPU's part alone is no value either.** Llama's
/// shard of the last row on the second GPU, which nobody makes: it is named, for the contract has a
/// port in it. Planted: a contract without that port. A plan that runs a contract with no value
/// goes by the whole one, which stands in the list beside it.
#[test]
fn what_a_gpu_sends_for_nothing_is_no_value() {
    let p = served(2);
    let (q, row) = (
        p.plans
            .iter()
            .position(|o| matches!(o.role, PlanRole::Serving(_)))
            .unwrap(),
        constants().first_gpu + 1,
    );
    let mut d = p.deployment;
    let frame = &d.plans[q].frame;
    let on_second = |b: &u64| {
        frame.allocs[usize::try_from(frame.buffers[usize::try_from(*b).unwrap()].alloc).unwrap()]
            .device
            == row
    };
    let of = |v: &[ViewWire]| -> Vec<u64> {
        v.iter()
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer.0)
            .collect()
    };
    let units: Vec<usize> = d.plans[q]
        .units
        .iter()
        .map(|u| usize::try_from(u.contract.0).unwrap())
        .collect();
    let sent = units.iter().find_map(|k| {
        let joint = d.contracts[*k]
            .events
            .iter()
            .filter(|e| e.launches.iter().any(|l| l.comm.is_some()));
        let sent = joint.flat_map(|e| {
            of(&e.reads)
                .into_iter()
                .filter(|b| on_second(b) && !of(&e.writes).contains(b))
        });
        sent.map(|b| (*k, b)).next()
    });
    let (contract, sent) = sent.expect("a call that sends a buffer of its own");
    let at = |b: u64| Some((0x1000 * (b + 1), 0x1000 * (b + 1) + 4));
    let there: Vec<(u64, u64)> = (0..frame.buffers.len() as u64)
        .filter(|b| *b != sent)
        .filter_map(at)
        .collect();
    for e in units
        .iter()
        .flat_map(|k| {
            d.contracts[*k]
                .events
                .clone()
                .into_iter()
                .enumerate()
                .map(|(i, _)| (*k, i))
        })
        .collect::<Vec<_>>()
    {
        for v in &mut d.contracts[e.0].events[e.1].writes {
            v.cells.retain(|c| c.buffer.0 != sent);
            v.write_units.retain(|c| c.buffer.0 != sent);
        }
    }
    assert_eq!(
        from_nowhere(&d, q, row, &there, at),
        Nobodys {
            read: [sent].into(),
            ..Nobodys::default()
        }
    );
    let whole = d.contracts.len();
    let twin = d.contracts[contract].clone();
    d.contracts.push(twin);
    d.contracts[contract].inputs.clear();
    assert_eq!(
        from_nowhere(&d, q, row, &there, at),
        Nobodys {
            read: [sent].into(),
            ..Nobodys::default()
        }
    );
    let ports = d.contracts[whole].inputs.len();
    d.contracts[whole]
        .inputs
        .retain(|p| !p.view.cells.iter().any(|c| c.buffer.0 == sent));
    assert!((1..ports).contains(&d.contracts[whole].inputs.len()));
    assert_eq!(
        from_nowhere(&d, q, row, &there, at),
        Nobodys {
            sent: [sent].into(),
            ..Nobodys::default()
        }
    );
}

#[test]
fn a_graph_that_is_not_the_plans_is_told() {
    let at = |b: u64| Some(0x1000_0000 * (b + 1));
    let (one, two) = (served(1), served(2));
    // Some sizes on one GPU, and every one on two.
    let of_two = two
        .plans
        .iter()
        .filter(|p| matches!(p.role, PlanRole::Serving(_)))
        .count();
    let steps = [0, 1, 2, 3, 7, 11]
        .map(|q| (&one, q, 1))
        .into_iter()
        .chain((0..of_two).map(|q| (&two, q, 1 + q as u64 % 2)));
    for (p, q, row) in steps {
        let params = &p.deployment.plans[q].frame.params;
        let calls: Vec<Asked> = kernels(&p.deployment, q, row)
            .map(|l| {
                let code: String = l.digest.iter().map(|b| format!("{b:02x}")).collect();
                let product = LAUNCH_DIGESTS
                    .iter()
                    .any(|(n, d)| *d == code && n.starts_with("lt_"));
                let arg = |a: &ArgWire| match a {
                    ArgWire::Ptr { buffer, offset } => (
                        at(buffer.0)
                            .unwrap()
                            .checked_add_signed(fixed(offset, params).unwrap())
                            .unwrap(),
                        8,
                    ),
                    ArgWire::Scalar { value, width } => {
                        let v = fixed(value, params).unwrap().cast_unsigned();
                        (
                            if *width == 4 {
                                v & u64::from(u32::MAX)
                            } else {
                                v
                            },
                            *width,
                        )
                    }
                    _ => (0, 8),
                };
                let grid = [0, 1, 2].map(|i| {
                    l.grid
                        .get(i)
                        .map_or(1, |g| u32::try_from(g.linear.constant).unwrap())
                });
                let mut args: Vec<(u64, u64)> = l.args.iter().map(arg).collect();
                let collective = l.comm.is_some();
                if collective && args.len() == 2 {
                    args.insert(0, args[0]);
                }
                Asked {
                    code: l.digest.clone(),
                    product,
                    collective,
                    args,
                    grid,
                }
            })
            .collect();
        println!(
            "PLANS of row {row}, {q}: {}",
            is_plan(p, q, row, &calls, at).unwrap()
        );
        let k = (calls.len() / 2..)
            .find(|i| !calls[*i].product && !calls[*i].collective && calls[*i].args.len() > 2)
            .unwrap();
        let told = |f: &dyn Fn(&mut Vec<Asked>)| {
            let mut c = calls.clone();
            f(&mut c);
            let r = is_plan(p, q, row, &c, at);
            assert!(r.is_err(), "plan {q}, row {row}: {r:?}");
        };
        // Every slot of the call, a number as a pointer, and two in each other's place.
        for s in 0..calls[k].args.len() {
            told(&|c| c[k].args[s].0 ^= 1);
        }
        let unlike = (1..calls[k].args.len())
            .find(|s| calls[k].args[*s] != calls[k].args[0])
            .unwrap();
        told(&|c| c[k].args.swap(0, unlike));
        told(&|c| c[k].args.truncate(1));
        told(&|c| c[k].grid[0] += 1);
        told(&|c| c[k].code[31] ^= 1);
        told(&|c| drop(c.remove(k)));
        if let Some(x) = calls.iter().position(|c| c.product) {
            for s in 0..6 {
                told(&|c| c[x].args[s].0 += 8192);
            }
            told(&|c| c[x].args.swap(1, 2));
        }
        // Of each kind of collective every slot; its two buffers in each other's place; another
        // collective; none.
        let kinds: std::collections::BTreeMap<&[u8], usize> = calls
            .iter()
            .enumerate()
            .filter(|c| c.1.collective)
            .map(|(i, c)| (&c.code[..], i))
            .collect();
        assert_eq!(kinds.len(), if std::ptr::eq(p, &two) { 2 } else { 0 });
        for i in kinds.values().copied() {
            for s in 0..3 {
                told(&|c| c[i].args[s].0 += 256);
            }
            if calls[i].args[0] != calls[i].args[1] {
                told(&|c| c[i].args.swap(0, 1));
            }
            told(&|c| c[i].collective = false);
            told(&|c| {
                c[i].code = kinds
                    .keys()
                    .find(|k| **k != &calls[i].code[..])
                    .unwrap()
                    .to_vec()
            });
            told(&|c| drop(c.remove(i)));
        }
        if kinds.len() == 2 {
            // The other GPU's launches are not this one's.
            assert!(is_plan(p, q, 3 - row, &calls, |b| Some(0x1000_0000 * (b + 1))).is_err());
        }
        let other = (k + 1..calls.len())
            .find(|i| calls[*i].code != calls[k].code)
            .unwrap();
        told(&|c| c.swap(k, other));
    }
}

/// A step may be cut once more behind a collective, and nowhere else.
#[test]
fn a_cut_that_the_plan_does_not_say_is_refused() {
    use guard::cut_as_due;
    assert!(
        cut_as_due(1, 1, false)
            && cut_as_due(2, 2, true)
            && cut_as_due(2, 1, true)
            && cut_as_due(3, 2, true)
    );
    assert!(!cut_as_due(2, 1, false), "a cut between two kernels");
    assert!(!cut_as_due(3, 1, true), "two cuts more");
    assert!(!cut_as_due(1, 2, true), "a graph less");
    assert!(
        !cut_as_due(0, 0, false) && !cut_as_due(1, 0, true),
        "a plan without a graph"
    );
}
