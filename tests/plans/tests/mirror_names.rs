//! **Which node of the optimized graph a port of DeepSeek-V4's mixing names, where a result does
//! not rest on it**, or, of a mirror, not on the port that it copies. The core lets such a port be
//! mirrored on another card only if that node is a leaf, a weight or a client's input
//! (`names_leaf`, `core/spec/src/execution/kernel_contract.rs`), and it asks the graph that the
//! plans compute: there a card's slice of a weight is a node of its own and no weight. Read off the
//! plans of both V4 servers.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_graph_ir::data::OpKindData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::data::{ContractData, OperandData};
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_test_plans::v4_slice::one_of_each_make;
use std::collections::{BTreeMap, BTreeSet};

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "this file asks two targets")]
mod as_started;
use as_started::started;

/// The ports that body node `bi` rests on, by itself or by an earlier node: `body_reads` of the
/// core.
fn rests(k: &ContractData, bi: usize) -> BTreeSet<u64> {
    let of = |a: &OperandData| match a {
        OperandData::Input(p) => BTreeSet::from([*p]),
        OperandData::Body(b) => rests(k, *b as usize),
        OperandData::Carry { .. } => BTreeSet::new(),
        OperandData::Extended { init, .. } => BTreeSet::from([*init]),
    };
    k.body[bi].args.iter().flat_map(of).collect()
}

#[test]
fn a_port_of_the_mixing_that_a_result_does_not_rest_on_names_a_weight() {
    let text = one_of_each_make().expect("the cut");
    for target in [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS] {
        let plans = started(target, &text).expect("the plans").plans;
        let names: Vec<String> = origins_of(plans.origins)
            .into_iter()
            .map(|o| o.map_or(String::new(), |o| o.name))
            .collect();
        let d = deployment_of(plans.deployment);
        let (nodes, _) =
            derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the optimized graph");
        // By contract, port, part of the node, operator and kind: how many ports, and the bases
        // that they name.
        let mut seen: BTreeMap<String, (usize, BTreeSet<u64>)> = BTreeMap::new();
        let (mut asked, mut others) = (0, vec![]);
        for u in d.plans.iter().flat_map(|p| &p.units) {
            let (c, k) = (u.contract.0 as usize, &d.contracts[u.contract.0 as usize]);
            if !names[c].starts_with("hyper") {
                continue;
            }
            let all: Vec<_> = (0..k.body.len()).map(|bi| rests(k, bi)).collect();
            // A mirror is read by no operation: the core asks of the port that it copies.
            let copied = |p: u64| k.inputs[p as usize].mirror.unwrap_or(p);
            for p in (0..k.inputs.len() as u64)
                .filter(|p| all.iter().any(|on| !on.contains(&copied(*p))))
            {
                let at = &u.binding.inputs[p as usize].node;
                let node = nodes.expansions[at.base.0 as usize]
                    .subs
                    .get(at.sub)
                    .and_then(Option::as_ref)
                    .expect("a node of the graph");
                let kind = match d.reference_graph.kinds[node.op as usize] {
                    OpKindData::Weight => "a weight",
                    OpKindData::ClientInput => "an input",
                    OpKindData::Continuous => "computed",
                    OpKindData::Discrete => "a choice",
                };
                let line = format!(
                    "{} port {p}: part {}, {} {kind}",
                    names[c], at.sub, d.policy.ops[node.op as usize].id
                );
                let of = seen.entry(line.clone()).or_default();
                of.0 += 1;
                of.1.insert(at.base.0);
                asked += 1;
                if kind != "a weight" {
                    others.push(line);
                }
            }
        }
        for (line, (n, bases)) in &seen {
            println!(
                "NAMES {} {line}: {n} ports, {} nodes",
                target.name,
                bases.len()
            );
        }
        println!(
            "ASKED {} {asked} ports, {} name no weight of the optimized graph",
            target.name,
            others.len()
        );
        assert!(
            asked > 0,
            "{}: every result rests on every port",
            target.name
        );
        assert!(others.is_empty(), "{others:#?}");
    }
}
