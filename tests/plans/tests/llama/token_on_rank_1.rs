//! The sampled token on two GPUs, on the plans of the real Llama 3.1 8B: the sampler runs on rank 0
//! and its contract gives the token there alone. A plan that reads the token on rank 1 is refused,
//! because no unit gives it there: with a unit that copies it to rank 1, or with a sampler that
//! also claims rank 1's token, the same read has its source.
use std::sync::Arc;
use coral_plan_ir::each_part::Sequential;
use crate::plans;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_ir::data::{ContractData, DeploymentData, PlanData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::ids::{PlanIx, UnitIx};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::{check_value_sources, CAUSE_NO_SOURCE};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::{AllocWire, ArgWire, BufferWire, ContractWire, DeploymentWire, ViewWire};
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, StreamIxWire, UnitIxWire};
use coral_plan_schema::pieces::pieces;
use coral_test_plans::config;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read;
use std::collections::BTreeSet;

/// The unit of `p` whose contract samples, and that contract.
fn sampler<'a>(d: &'a DeploymentData, p: &PlanData) -> (usize, &'a ContractData) {
    let samples = |k: &ContractData| {
        k.body
            .iter()
            .any(|n| d.policy.ops[n.op as usize].id == "coral/sample")
    };
    let of = |u: usize| &d.contracts[p.units[u].contract.0 as usize];
    let all: Vec<usize> = (0..p.units.len()).filter(|&u| samples(of(u))).collect();
    assert_eq!(all.len(), 1, "one unit samples");
    (all[0], of(all[0]))
}

/// A serving plan's class (requests, token rows) and the key bytes of its sampler's contract.
type ClassKey = ((u64, u64), Vec<u8>);

/// The key bytes of the sampler's contracts, one for each serving plan.
fn sampler_keys(gpus: u64) -> Result<Vec<ClassKey>, String> {
    let all = plans(gpus)?;
    let d = &all.deployment;
    let mut keys = vec![];
    for (q, (p, out)) in d.plans.iter().zip(&all.plans).enumerate() {
        let PlanRole::Serving(class) = out.role else {
            continue;
        };
        let (u, k) = sampler(d, p);
        // The token has a buffer on rank 0 and none on another rank.
        let word = Home::Value(p.units[u].binding.body_nodes[0].base.0, 0);
        assert_eq!(
            out.homes
                .iter()
                .filter(|h| h.1 == word)
                .map(|h| h.0)
                .collect::<Vec<_>>(),
            [0],
            "{class:?}"
        );
        assert!(
            k.events
                .iter()
                .flat_map(|e| &e.launches)
                .all(|l| (l.rank, l.device) == (0, 1)),
            "{class:?}"
        );
        assert_eq!((k.events.len(), k.outputs.len()), (1, 1), "{class:?}");
        keys.push((
            (class.requests, class.tokens),
            key_bytes(d, PlanIx(q as u64), k).ok_or("no key")?,
        ));
    }
    Ok(keys)
}

/// The sampler's contracts of the two-GPU plans against those of the one-GPU plans, key for key: at
/// each class that both have they are the same. Of the classes that one GPU lacks, those of 2,432
/// and 4,864 rows sample as the one of 2,048 does, and those of one request's prompt all share one
/// contract.
#[test]
fn two_gpus_sample_by_the_one_gpu_contracts() -> Result<(), String> {
    let (one, two) = (sampler_keys(1)?, sampler_keys(2)?);
    assert_eq!((one.len(), two.len()), (31, 33));
    let mut alone = BTreeSet::new();
    for (class, key) in &two {
        match one.iter().find(|(c, _)| c == class) {
            Some((_, k)) => assert_eq!(k, key, "{class:?}"),
            None if [(32, 2432), (32, 4864)].contains(class) => {
                assert_eq!(
                    one.iter().find(|(c, _)| *c == (32, 2048)).map(|(_, k)| k),
                    Some(key)
                );
            }
            None => {
                assert!(class.0 == 1 && class.1 > 1, "{class:?}");
                alone.insert(key);
            }
        }
    }
    let distinct = |keys: &[ClassKey]| {
        keys.iter()
            .map(|(_, k)| k.clone())
            .collect::<BTreeSet<_>>()
            .len()
    };
    assert_eq!((alone.len(), distinct(&one), distinct(&two)), (1, 14, 14));
    Ok(())
}

/// How rank 1 comes to hold the token.
#[derive(Clone, Copy, PartialEq)]
enum TokenOnRank1 {
    /// It does not: the read finds a buffer that no unit writes.
    Unsent,
    /// A unit copies rank 0's token there.
    Sent,
    /// The sampler's contract claims it there too, by a second output.
    Claimed,
}

/// `v` with `to` in place of buffer `from`.
fn moved(v: &mut ViewWire, from: BufferIxWire, to: BufferIxWire) {
    v.cells
        .iter_mut()
        .chain(&mut v.write_units)
        .filter(|c| c.buffer == from)
        .for_each(|c| c.buffer = to);
}

/// The copy contract `k` run on device 2 (rank 1), with argument `arg` (0 the source, 1 the
/// destination) in buffer `to`.
fn copy_on_rank_1(
    k: &ContractWire,
    arg: usize,
    to: BufferIxWire,
    peer: Option<u64>,
) -> ContractWire {
    let mut k = k.clone();
    let e = &mut k.events[0];
    let l = &mut e.launches[0];
    (l.rank, l.device) = (1, 2);
    l.peer = peer.or(l.peer);
    let ArgWire::Ptr { buffer, .. } = &mut l.args[arg] else {
        panic!("a copy's argument {arg} is a pointer")
    };
    let from = std::mem::replace(buffer, to);
    let ends = if arg == 0 {
        &mut e.reads
    } else {
        &mut e.writes
    };
    ends.iter_mut().for_each(|v| moved(v, from, to));
    if arg == 0 {
        k.inputs
            .iter_mut()
            .for_each(|p| moved(&mut p.view, from, to));
    } else {
        k.outputs
            .iter_mut()
            .for_each(|o| moved(&mut o.view, from, to));
    }
    k
}

/// The two-GPU plans whose plan 0 (one request, one row) reads the token back from rank 1's GPU
/// instead of rank 0's: a buffer of the word's size on device 2, read by the readback, which now
/// runs there.
fn read_on_rank_1(word: TokenOnRank1) -> Result<DeploymentWire, String> {
    let mut d = plans(2)?.built.deployment.clone();
    let p = &mut d.plans[0];
    let sample = p.units.len() - 3;
    let of = |u: usize| p.units[u].contract.0 as usize;
    let (made, back) = (of(sample), of(sample + 1));
    let k = d.contracts[made].clone();
    assert_eq!(d.policy.ops[k.body[0].op as usize].id, "coral/sample");
    let ArgWire::Ptr { buffer: picks, .. } = d.contracts[back].events[0].launches[0].args[0] else {
        return Err("the readback's source is a pointer".to_string());
    };
    let here = BufferIxWire(p.frame.buffers.len() as u64);
    let from = p.frame.buffers[picks.0 as usize].clone();
    let tiles = p.frame.allocs[from.alloc as usize].tiles[from.first as usize..]
        [..from.count as usize]
        .to_vec();
    p.frame.buffers.push(BufferWire {
        alloc: p.frame.allocs.len() as u64,
        first: 0,
        count: from.count,
    });
    p.frame.allocs.push(AllocWire { device: 2, tiles });

    // The readback reads rank 1's buffer, on rank 1's stream.
    let next = d.contracts.len() as u64;
    d.contracts
        .push(copy_on_rank_1(&d.contracts[back], 0, here, None));
    p.units[sample + 1].contract = ContractIxWire(next);
    (p.units[sample + 1].stream, p.units[sample + 1].waits) =
        (StreamIxWire(1), vec![UnitIxWire(sample as u64)]);
    match word {
        TokenOnRank1::Unsent => {}
        TokenOnRank1::Sent => {
            let mut send = p.units[sample + 1].clone();
            send.contract = ContractIxWire(next + 1);
            d.contracts
                .push(copy_on_rank_1(&d.contracts[back], 1, here, Some(1)));
            p.units.insert(sample + 1, send);
            // The readback and the host's read stand one place later, each after the unit before
            // it.
            p.units[sample + 2].waits = vec![UnitIxWire(sample as u64 + 1)];
            p.units[sample + 3].waits = vec![UnitIxWire(sample as u64 + 2)];
        }
        TokenOnRank1::Claimed => {
            let mut wide = k;
            let mut second = wide.outputs[0].clone();
            moved(&mut second.view, picks, here);
            wide.outputs.push(second);
            d.contracts.push(wide);
            p.units[sample].contract = ContractIxWire(next + 1);
            let name = p.units[sample].binding.outputs[0].clone();
            p.units[sample].binding.outputs.push(name);
        }
    }
    p.hints = pieces(p, &d.contracts);
    Ok(d)
}

/// What the value check says of plan 0 alone.
fn sources(d: &DeploymentWire) -> Result<(), Box<Refusal>> {
    let mut d = d.clone();
    d.plans.truncate(1);
    let d = read::checked(&d);
    let (nodes, _) = derive_expansions(&d.reference_graph, &d.cert, &mut 0)
        .map_err(|e| Box::new(Refusal::of_graph(e)))?;
    check_value_sources(&d, &Arc::new(nodes), &Sequential, &mut 0).map_err(Box::new)
}

/// The refusal of the readback of plan 0 for having no source.
fn no_source(r: &Refusal, d: &DeploymentWire) -> bool {
    let reader = UnitIx(d.plans[0].units.len() as u64 - 2);
    matches!(r, Refusal::Failed { rule: Rule::ReachingDefs, cause, site, .. }
        if *cause == CAUSE_NO_SOURCE && (site.plan, site.unit) == (Some(0), Some(reader)))
}

/// Control: the plans are refused when a unit reads the token on rank 1 and nothing sends it there,
/// by the whole check of a plan and by the rule that every read has a source.
#[test]
fn a_read_of_rank_1s_token_that_nobody_sent_is_refused() -> Result<(), String> {
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let d = read_on_rank_1(TokenOnRank1::Unsent)?;
    let whole = verify_plan::<LmLibrary>(&model, &read::checked(&d))
        .err()
        .ok_or("the plans were accepted")?;
    assert!(no_source(&whole, &d), "{whole:?}");
    assert_eq!(sources(&d), Err(Box::new(whole)));
    Ok(())
}

/// The refusal is for the missing token and nothing else: the same read has its source once a unit
/// copies the token to rank 1. It also has one under a sampler that claims rank 1's token, which is
/// why the sampler's contract may not.
#[test]
fn the_same_read_has_its_source_once_the_token_is_there() -> Result<(), String> {
    assert_eq!(
        sources(&plans(2)?.built.deployment),
        Ok(()),
        "the plans as built"
    );
    for word in [TokenOnRank1::Sent, TokenOnRank1::Claimed] {
        assert_eq!(sources(&read_on_rank_1(word)?), Ok(()));
    }
    Ok(())
}
