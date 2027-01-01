//! The small Llama of two layers on one device, its keys and values in pages.
use crate::session::words;
use crate::stand_in::{all_are_joins, merged, refused, runs, told};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::declared::not_as_declared;
use coral_plan_schema::data::{
    AffineWire, AllocWire, ArgWire, BodyNodeWire, BufferWire, ContractWire, DeploymentWire,
    LinearWire, OperandWire, OwnItemsWire, ViewWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::plan::Plans;
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::merge::{Merged, NotMerged};
use coral_test_plans::made_up::{origins, undeclared};
use coral_test_plans::read::{checked, ReadPlans};
use coral_test_plans::tiny::paged::{build_paged, state_ranges, Linked};
use coral_test_plans::tiny::{model, weights, CLIENTS};

/// The plans, and the same merged.
fn both() -> (ReadPlans, Merged) {
    let old = build_paged().expect("plans");
    let again = build_paged().expect("plans").built;
    (old, merged(again))
}

#[test]
fn the_verifier_takes_them() {
    let (old, m) = both();
    let units = told("small Llama", &old.built.deployment, &m);
    // The units that are left: the copies and the host's work, and the three stretches between two
    // stores, with one more where fewer rows give a token than the step has.
    assert_eq!(units, [(46, 10), (43, 7), (43, 7)]);
    assert_eq!(refused(&m.plans.deployment), None);
    all_are_joins("small Llama", &old.built.deployment, &m);
}

/// **A unit that has an extended operand already is left as it is**, by that name: it goes into no
/// other unit, and none goes into it. The others are merged as before.
#[test]
fn a_unit_with_an_extended_operand_stays_alone() {
    let (old, m) = both();
    let now_in = &m.how[0].now_in;
    let units = &old.built.deployment.plans[0].units;
    let contracts = &old.built.deployment.contracts;
    let with = |r: usize| now_in.iter().filter(|x| **x == r).count();
    // A unit with one on each side in the merged one, whose operator reads a port.
    let at = (1..units.len() - 1).find(|u| {
        let body = &contracts[units[*u].contract.0 as usize].body;
        let reads = |n: &BodyNodeWire| matches!(n.args.first(), Some(OperandWire::Input(_)));
        now_in[u - 1] == now_in[*u]
            && now_in[u + 1] == now_in[*u]
            && body.first().is_some_and(reads)
    });
    let at = at.expect("a unit inside a merged one");
    assert!(with(now_in[at]) >= 3);
    let mut plans = build_paged().expect("plans").built;
    let of = units[at].contract;
    let arg = &mut plans.deployment.contracts[of.0 as usize].body[0].args[0];
    let OperandWire::Input(init) = *arg else {
        panic!("a port")
    };
    let count = AffineWire {
        linear: LinearWire {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    *arg = OperandWire::Extended {
        init,
        body: 0,
        count,
        own: OwnItemsWire::up_to_reader(),
    };
    let body = plans.deployment.contracts[of.0 as usize].body.clone();
    let m = merged(plans);
    let how = &m.how[0];
    let alone = |u: usize| how.now_in.iter().filter(|x| **x == how.now_in[u]).count() == 1;
    let has: Vec<usize> = (0..units.len())
        .filter(|u| units[*u].contract == of)
        .collect();
    assert!(has.iter().all(|u| alone(*u)), "{has:?}: {:?}", how.now_in);
    assert!(!(0..units.len()).all(alone), "nothing is merged any more");
    assert!(
        how.cuts.contains(&(at, NotMerged::Extended)),
        "{:?}",
        how.cuts
    );
    let new = &m.plans.deployment;
    let unit = &new.plans[0].units[how.now_in[at]];
    assert_eq!(new.contracts[unit.contract.0 as usize].body, body);
}

/// What a session gives that serves these plans, with one weight's sign turned if `wrong`.
pub(crate) fn heard(plans: Plans, wrong: bool) -> Vec<(Vec<u32>, bool)> {
    let mut stored = weights().expect("weights");
    if wrong {
        let o = stored.iter_mut();
        let mut o = o.filter(|w| w.name == "model.layers.1.self_attn.o_proj.weight");
        let o = &mut o.next().expect("a weight").values;
        o.iter_mut().for_each(|x| *x = -*x);
    }
    let numbers = |name: &str| {
        let of = stored.iter().find(|w| w.name == name);
        of.expect("a weight").values.clone()
    };
    words(plans, model_of(model().expect("a model").data), &numbers)
}

/// **Merged plans give the same words**, in a session of the engine; those of a model with a
/// changed weight are others.
#[test]
fn they_give_the_same_words() {
    let (old, m) = both();
    let m = runs(&old.built.deployment, m);
    let right = heard(old.built, false);
    assert!(right.iter().all(|(words, over)| words.len() == 20 && *over));
    assert_eq!(&right[0].0[..12], &CLIENTS[0].tokens);
    let again = || Plans {
        deployment: m.plans.deployment.clone(),
        origins: m.plans.origins.clone(),
        plans: m.plans.plans.clone(),
        stores: m.plans.stores.clone(),
        store_of: m.plans.store_of.clone(),
        regions: m.plans.regions.clone(),
        unstated: m.plans.unstated.clone(),
        work: 0,
    };
    assert_eq!(heard(again(), false), right);
    assert_ne!(heard(again(), true), right, "the words tell no fault");
}

/// The pool's buffers that contract `k` attends to: those that it reads by a port with a pinned
/// coordinate.
fn attends_to(k: &ContractWire) -> Vec<BufferIxWire> {
    let ports = k.inputs.iter().filter(|p| p.pin.is_some());
    let mut all: Vec<_> = ports.map(|p| p.view.cells[0].buffer).collect();
    all.dedup();
    all
}

/// Every cell and pointer of `k` in buffer `from` lies in `to` instead.
fn read_elsewhere(k: &mut ContractWire, from: BufferIxWire, to: BufferIxWire) {
    let there = |b: &mut BufferIxWire| {
        if *b == from {
            *b = to;
        }
    };
    let view = |v: &mut ViewWire| {
        let cells = v.cells.iter_mut().chain(&mut v.write_units);
        cells.for_each(|c| there(&mut c.buffer));
    };
    k.inputs.iter_mut().for_each(|p| view(&mut p.view));
    for e in &mut k.events {
        e.reads.iter_mut().for_each(view);
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgWire::Ptr { buffer, .. } = a {
                there(buffer);
            }
        }
    }
}

/// The merged plans, and in them the contract of the first unit that attends, with the pool that it
/// reads.
fn attending() -> (DeploymentWire, usize, BufferIxWire) {
    let d = both().1.plans.deployment;
    let of = d.plans[0].units.iter().map(|u| u.contract.0 as usize);
    let mut at = of.filter(|k| !attends_to(&d.contracts[*k]).is_empty());
    let at = at.next().expect("a unit that attends");
    let pool = attends_to(&d.contracts[at])[0];
    (d, at, pool)
}

/// **Planted: a merged unit that reads the kept keys and does not say so** is refused by the plan
/// verifier, whatever its kernels are declared to be.
#[test]
fn a_dropped_buffer_is_refused() {
    let (mut d, at, pool) = attending();
    let reads = &mut d.contracts[at].events[0].reads;
    reads.retain(|v| v.cells[0].buffer != pool);
    let said = refused(&d);
    println!("a dropped buffer: {said:?}");
    let why = said.and_then(|r| match r {
        Refusal::Failed { rule, cause, .. } => Some((rule, cause)),
        _ => None,
    });
    let unread = "the contract cites a buffer no event reads";
    assert_eq!(why, Some((Rule::Devices, unread)));
}

/// **Planted: one read left out of several of the same buffer.** The plan verifier asks for
/// buffers, so by itself it takes the plan; the contract is not the declared one, and that refuses
/// it.
#[test]
fn a_dropped_read_is_not_the_declared_contract() {
    let (mut d, at, pool) = attending();
    let ranged = |d: &DeploymentWire| {
        let mut d = checked(d);
        state_ranges(&mut d);
        d
    };
    let declared = origins(&ranged(&d)).expect("made-up kernels");
    assert_eq!(undeclared::<Linked>(&ranged(&d), declared.clone()), None);
    let reads = &mut d.contracts[at].events[0].reads;
    let one = reads.iter().position(|v| v.cells[0].buffer == pool);
    reads.remove(one.expect("a read of the pool"));
    assert_eq!(
        undeclared::<Linked>(&ranged(&d), declared),
        Some(not_as_declared())
    );
}

/// Llama's plans in which every attention names the pool by another number than the store before
/// it, so that the pass cannot see that the two are of one buffer; merged, and the number put right
/// again.
fn merged_across_the_store() -> DeploymentWire {
    let mut plans: Plans = build_paged().expect("plans").built;
    let d = &mut plans.deployment;
    // By plan: each of the pool's buffers, and its other number.
    let mut hidden = vec![];
    for p in &mut d.plans {
        let mut other = vec![];
        for u in &p.units {
            let k = &mut d.contracts[u.contract.0 as usize];
            for pool in attends_to(k) {
                let to = BufferIxWire(p.frame.buffers.len() as u64);
                let of = &p.frame.buffers[pool.0 as usize];
                let alloc: AllocWire = p.frame.allocs[of.alloc as usize].clone();
                p.frame.allocs.push(alloc);
                p.frame.buffers.push(BufferWire {
                    alloc: p.frame.allocs.len() as u64 - 1,
                    first: 0,
                    count: 1,
                });
                read_elsewhere(k, pool, to);
                other.push((pool, to));
            }
        }
        hidden.push(other);
    }
    let m = merged(plans);
    let mut d = m.plans.deployment;
    for ((p, other), how) in d.plans.iter_mut().zip(&hidden).zip(&m.how) {
        for (pool, to) in other {
            let to = how.buffers[to.0 as usize].expect("a buffer that is read alone stays");
            for u in &p.units {
                read_elsewhere(&mut d.contracts[u.contract.0 as usize], to, *pool);
            }
        }
        p.hints = coral_plan_schema::pieces::pieces(p, &d.contracts);
    }
    println!("across the store: {:?}", d.plans[0].units.len());
    d
}

/// **Planted: one unit that stores the keys of a layer and attends to them** is refused, since it
/// reads its ports as memory was before it.
#[test]
fn a_merge_across_the_store_is_refused() {
    let said = refused(&merged_across_the_store());
    println!("a merge across the store: {said:?}");
    assert!(
        matches!(
            said,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                ..
            })
        ),
        "{said:?}"
    );
}
