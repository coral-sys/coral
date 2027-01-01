//! **No long copy of a weight has to stay on the host, by the real plans.** The device sends each
//! weight to the chips early and gives its copy back once they have it, but for a copy that two
//! programs take as different arrays, of which one takes a part, or that one takes for good
//! (`StayedCopy` of coral-backend-compiled). The start's sum of the host's memory leaves such
//! copies out (`HOST_HOLDS`), so there may be none of 4 MiB or more. A server's log names each at
//! its start; here every launch of every plan is asked beforehand.
use crate::merged::JOINED;
use coral_device_tpu::ProgramVendor;
use coral_plan_schema::data::*;
use coral_plan_schema::program::ProgramArrayWire;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::Plans;
use coral_device_tpu::{ChipKind, V5e};
use coral_device_tpu_vendor::{TpuVendor, HOST_HOLDS};
use std::collections::{BTreeMap, BTreeSet};

/// What a launch takes of a weight.
#[derive(Clone)]
struct Take {
    /// The plan and the piece of its memory in which the weight lies.
    piece: (usize, u64),
    /// Its bytes there, from and to.
    span: (u64, u64),
    /// The weight, by its rank and its place in the model's graph: the same in every plan.
    weight: (u64, String),
    /// The array.
    array: ProgramArrayWire,
    /// Whether the program takes it for good.
    for_good: bool,
}

/// The bytes of `tiles`, each parameter of the plan at its largest.
fn bytes(tiles: &[LinearWire], frame: &FrameWire) -> u64 {
    let term = |(n, v): &(i64, VarWire)| match v {
        VarWire::Param(p) => n * frame.params[p.0 as usize].1,
        other => panic!("{other:?}"),
    };
    let one = |t: &LinearWire| t.constant + t.terms.iter().map(term).sum::<i64>();
    tiles.iter().map(one).sum::<i64>().unsigned_abs()
}

/// What the programs of `p` take of the weights `nodes`, and how many launches they are. A launch
/// on the device without a program of the mesh's table is a fault of the test's plans.
fn takes<K: ChipKind>(p: &Plans, nodes: &BTreeSet<u64>) -> (Vec<Take>, usize) {
    let (mut all, mut launches) = (vec![], 0);
    let d = &p.deployment;
    for (q, plan) in d.plans.iter().enumerate() {
        let frame = &plan.frame;
        let weights: BTreeMap<u64, (u64, String)> = p.plans[q]
            .homes
            .iter()
            .filter(|(_, h, _)| matches!(h, Home::Value(n, _) | Home::ByInput(n, _) if nodes.contains(n)))
            .map(|(rank, h, b)| (b.0, (*rank, format!("{h:?}"))))
            .collect();
        let units = plan
            .units
            .iter()
            .map(|u| &d.contracts[u.contract.0 as usize]);
        for l in units.flat_map(|c| &c.events).flat_map(|e| &e.launches) {
            let kind = &d.devices[l.device as usize].kind;
            if l.peer.is_some() || !matches!(kind, DeviceKindWire::Device { .. }) {
                continue;
            }
            let digest = <[u8; 32]>::try_from(&l.digest[..]).expect("a digest has 32 bytes");
            let program = TpuVendor::<K>::wire_of(&[], &digest).expect("the table has the program");
            launches += 1;
            for t in &program.takes {
                let ArgWire::Ptr { buffer, offset } = &l.args[t.slot as usize] else {
                    panic!("a program takes a number at {}", t.slot);
                };
                let Some(weight) = weights.get(&buffer.0) else {
                    continue;
                };
                let (fixed, words) = (&offset.linear, &offset.words);
                assert!(
                    fixed.terms.is_empty() && fixed.constant == 0 && words.is_empty(),
                    "{offset:?}"
                );
                let b = &frame.buffers[buffer.0 as usize];
                let tiles = &frame.allocs[b.alloc as usize].tiles;
                let (first, last) = (b.first as usize, (b.first + b.count) as usize);
                let from = bytes(&tiles[..first], frame);
                all.push(Take {
                    piece: (q, b.alloc),
                    span: (from, from + bytes(&tiles[first..last], frame)),
                    weight: weight.clone(),
                    array: t.array.clone(),
                    for_good: t.donated,
                });
            }
        }
    }
    (all, launches)
}

/// How many weights of `HOST_HOLDS.keeps_below` bytes or more the programs take, and those of which
/// a copy has to stay, with the reason.
fn stayed(all: &[Take]) -> (usize, Vec<String>) {
    let long = |t: &&Take| t.span.1 - t.span.0 >= HOST_HOLDS.keeps_below;
    let mut of: BTreeMap<&(u64, String), &Take> = BTreeMap::new();
    let mut pieces: BTreeMap<(usize, u64), Vec<&Take>> = BTreeMap::new();
    let mut stay = BTreeSet::new();
    for t in all {
        pieces.entry(t.piece).or_default().push(t);
    }
    for t in all.iter().filter(long) {
        let first = *of.entry(&t.weight).or_insert(t);
        let length = |t: &Take| t.span.1 - t.span.0;
        if first.array != t.array || length(first) != length(t) {
            stay.insert(format!("{:?}: two arrays", t.weight));
        }
        if t.for_good {
            stay.insert(format!("{:?}: taken for good", t.weight));
        }
        let shares = |o: &&&Take| o.span.0 < t.span.1 && t.span.0 < o.span.1;
        if pieces[&t.piece]
            .iter()
            .filter(shares)
            .any(|o| o.span != t.span)
        {
            stay.insert(format!("{:?}: a part is taken", t.weight));
        }
    }
    (of.len(), stay.into_iter().collect())
}

/// `name`'s programs leave no long copy behind; and each of the three reasons is found where it is
/// planted into what one launch takes.
fn none_stays<K: ChipKind>(name: &str, p: &Plans, nodes: &BTreeSet<u64>) {
    let (all, launches) = takes::<K>(p, nodes);
    let (weights, stay) = stayed(&all);
    eprintln!(
        "COPIES {name}: {} of {weights} weights of {} bytes or more have to stay on the host; {launches} launches take {} arrays of weights",
        stay.len(),
        HOST_HOLDS.keeps_below,
        all.len()
    );
    assert!(weights > 100, "{weights} long weights were looked at");
    assert_eq!(stay, Vec::<String>::new());
    let long = |t: &Take| t.span.1 - t.span.0 >= HOST_HOLDS.keeps_below;
    let at = all.iter().rposition(long).expect("a long one");
    for (why, plant) in [
        ("two arrays", (|t| t.array.shape.push(1)) as fn(&mut Take)),
        ("taken for good", |t| t.for_good = true),
        ("a part is taken", |t| t.span.1 -= 64),
    ] {
        let mut wrong = all.clone();
        if why == "a part is taken" {
            wrong.push(all[at].clone());
        }
        plant(&mut wrong[at]);
        let (_, stay) = stayed(&wrong);
        assert!(stay.iter().any(|s| s.ends_with(why)), "{why}: {stay:?}");
    }
}

#[test]
fn llamas_programs_leave_no_long_copy_on_the_host() {
    let m = crate::plans::model();
    let nodes = m.reference.data.weights.iter().map(|w| w.node.0).collect();
    none_stays::<V5e>("Llama 3.1 8B", &JOINED, &nodes);
}
