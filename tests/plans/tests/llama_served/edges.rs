//! The keys of every plan stand for the edges of its own decode rule
//! (`coral_runtime_execution::session::names::edges`). Then each edge a key can stand for, changed
//! in the rule's links or in a port's key, is refused at the first port that uses it, by its own
//! name.
use super::names_kind::{blocks, llama_8b_deployment};
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::names::edges::{check_edges, EdgeFault, EdgeRefused};
use coral_block_diffusion_plugins::{BlockLibrary, Rounds};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::run_lengths;
use coral_plan_ir::data::{AffineData, DeploymentData, LinearData, VarData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::plugin::links::{AuxInputKindData, FeedLink, Links};
use coral_test_plans::tiny::{embed, paged::build_paged};
use coral_spec::model::value::{TensorCodec, WordKindData};

/// The load plan of the tiny paged plans.
const TINY_LOAD: usize = 3;

fn parts(d: &DeploymentData) -> KeyParts {
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
    check_key_forms(d, &ns, &t, &mut 0)
        .expect("known keys")
        .parts
}

fn token_links(d: &DeploymentData) -> Links {
    token_links_exec(&d.policy.decode[0].attributes)
}

fn block_links(d: &DeploymentData) -> Links {
    <Rounds as DecodeSpec<<BlockLibrary as Library>::Ops>>::links_exec(
        &d.policy.decode[0].attributes,
    )
}

fn paged() -> DeploymentData {
    build_paged().expect("plans").deployment
}

/// How many ports of the units that compute, in the plans but the load plan, have a key of the load
/// step, a request's chain, the step before, and the input before the record.
fn compared(d: &DeploymentData, load: usize) -> [usize; 4] {
    let mut n = [0; 4];
    for (_, p) in d.plans.iter().enumerate().filter(|(q, _)| *q != load) {
        for u in p
            .units
            .iter()
            .filter(|u| !d.contracts[u.contract.0 as usize].body.is_empty())
        {
            for t in &u.binding.inputs {
                match (t.group.linear.constant, t.group.linear.terms.is_empty()) {
                    (-1, true) => n[0] += 1,
                    (0, false) => n[1] += 1,
                    (-3, true) => n[2] += 1,
                    (0, true) => n[3] += 1,
                    _ => {}
                }
            }
        }
    }
    n
}

#[test]
fn every_plan_reads_over_its_rules_edges() {
    let small = embed::deployment().expect("plans").data;
    // An update plan for each length of a run of the block table's 32 rows.
    let runs = run_lengths(32).len();
    for (d, updates) in [
        (llama_8b_deployment(false).expect("one GPU"), runs),
        (llama_8b_deployment(true).expect("two GPUs"), runs),
        (paged(), runs),
        (small, 0),
    ] {
        let load = d.plans.len() - 1 - updates;
        assert_eq!(check_edges(&d, &parts(&d), &token_links(&d), load), Ok(()));
        let [weights, _, back, past] = compared(&d, load);
        assert!(weights > 0 && back == 0 && past == 0);
    }
    // The paged plans read a request's chain, the block plans the step before and the input before
    // the record.
    assert!(compared(&paged(), TINY_LOAD)[1] > 0);
    let d = blocks().expect("plans");
    assert_eq!(
        check_edges(&d, &parts(&d), &block_links(&d), LOAD_PLAN),
        Ok(())
    );
    let [weights, chain, back, past] = compared(&d, LOAD_PLAN);
    assert!(weights > 0 && chain == 0 && back > 0 && past > 0);
}

/// The first port whose group is `group`, among the units that compute in the plans but the load
/// plan.
fn first(
    d: &DeploymentData,
    load: usize,
    why: EdgeFault,
    group: impl Fn(&AffineData) -> bool,
) -> EdgeRefused {
    let plans = d.plans.iter().enumerate().filter(|(q, _)| *q != load);
    plans
        .flat_map(|(plan, p)| {
            p.units
                .iter()
                .enumerate()
                .map(move |(unit, u)| (plan, unit, u))
        })
        .filter(|(_, _, u)| !d.contracts[u.contract.0 as usize].body.is_empty())
        .find_map(|(plan, unit, u)| {
            let port = u.binding.inputs.iter().position(|t| group(&t.group))?;
            Some(EdgeRefused {
                plan,
                unit,
                port,
                why,
            })
        })
        .expect("such a port")
}

/// The group is the number `c`.
fn number(c: i64) -> impl Fn(&AffineData) -> bool {
    move |g| g.linear.constant == c && g.linear.terms.is_empty()
}

/// The group is a port's pin.
fn pin(g: &AffineData) -> bool {
    matches!(&g.linear.terms[..], [(1, VarData::Dim(3))])
}

/// The plans pass; with the rule's links changed by `change`, the first port with a key of group
/// `group` is refused for `why`.
fn refused(
    d: &DeploymentData,
    l: Links,
    load: usize,
    why: EdgeFault,
    group: impl Fn(&AffineData) -> bool,
    change: impl Fn(&mut Links),
) {
    let (n, mut l) = (parts(d), l);
    assert_eq!(check_edges(d, &n, &l, load), Ok(()));
    change(&mut l);
    assert_eq!(
        check_edges(d, &n, &l, load),
        Err(first(d, load, why, group))
    );
}

#[test]
fn a_key_that_stands_for_another_edge_than_the_rules_is_refused() {
    let d = paged();
    refused(
        &d,
        token_links(&d),
        TINY_LOAD,
        EdgeFault::Load,
        number(-1),
        |l| l.load_edge = 7,
    );
    refused(&d, token_links(&d), TINY_LOAD, EdgeFault::Chain, pin, |l| {
        l.input_edge = 7
    });
    let d = blocks().expect("plans");
    refused(
        &d,
        block_links(&d),
        LOAD_PLAN,
        EdgeFault::Load,
        number(-1),
        |l| l.load_edge = 7,
    );
    refused(
        &d,
        block_links(&d),
        LOAD_PLAN,
        EdgeFault::Back,
        number(-3),
        |l| l.across = 7,
    );
    refused(
        &d,
        block_links(&d),
        LOAD_PLAN,
        EdgeFault::Past,
        number(0),
        |l| l.input_edge = 7,
    );
}

/// A port that reads an output kept on the GPU, over the rule's feed edge, over another edge, and
/// under a rule that has none.
#[test]
fn a_kept_output_read_over_another_edge_than_the_rules_feed_edge_is_refused() {
    let mut d = paged();
    let (mut n, mut l) = (parts(&d), token_links(&d));
    let at = first(&d, TINY_LOAD, EdgeFault::Feed, pin);
    d.plans[at.plan].units[at.unit].binding.inputs[at.port].group = AffineData {
        linear: LinearData {
            constant: -4,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    n.feed = 5;
    let feed = |edge| {
        Some(FeedLink {
            edge,
            join: l.output,
            from: l.output,
        })
    };
    let cases = [
        (feed(5), Ok(())),
        (feed(l.across), Err(at)),
        (None, Err(at)),
    ];
    for (feed, answer) in cases {
        l.feed = feed;
        assert_eq!(check_edges(&d, &n, &l, TINY_LOAD), answer);
    }
}

/// A port that reads an auxiliary input of a request, over the edge of its kind, over another, and
/// under a rule without that kind. It is compared too where the unit computes nothing, so that no
/// operand reads it.
#[test]
fn a_value_read_over_another_edge_than_its_kinds_is_refused() {
    for computes in [true, false] {
        let mut d = paged();
        let (mut n, mut l) = (parts(&d), token_links(&d));
        let at = first(&d, TINY_LOAD, EdgeFault::Value, pin);
        let unit = &mut d.plans[at.plan].units[at.unit];
        unit.binding.inputs[at.port].group = AffineData {
            linear: LinearData {
                constant: -6,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        if !computes {
            // The same contract without its body, for this unit alone.
            let mut k = d.contracts[unit.contract.0 as usize].clone();
            k.body.clear();
            unit.contract.0 = d.contracts.len() as u64;
            d.contracts.push(k);
        }
        n.value = 20;
        let (codec, leaf) = (TensorCodec::Int(WordKindData::U32), l.output);
        let kind = |edge| AuxInputKindData {
            name: String::new(),
            codec,
            shape: vec![],
            edge,
            stage: 9,
            leaf,
            places: None,
        };
        let cases = [
            (vec![kind(20), kind(21)], Ok(())),
            (vec![kind(20), kind(22)], Err(at)),
            (vec![kind(20)], Err(at)),
            (vec![], Err(at)),
        ];
        for (aux_kinds, answer) in cases {
            l.aux_input_kinds = aux_kinds;
            assert_eq!(
                check_edges(&d, &n, &l, TINY_LOAD),
                answer,
                "computes: {computes}"
            );
        }
    }
}

/// The step before and the input before the record exchanged: each key is of a known form, and
/// reads the other's steps.
#[test]
fn a_rule_with_its_two_edges_exchanged_is_refused() {
    let d = blocks().expect("plans");
    let mut l = block_links(&d);
    std::mem::swap(&mut l.across, &mut l.input_edge);
    let r = check_edges(&d, &parts(&d), &l, LOAD_PLAN).expect_err("exchanged edges");
    assert!(
        matches!(r.why, EdgeFault::Back | EdgeFault::Past) && r.plan == ROUND_PLAN,
        "{r:?}"
    );
}

/// An edge that no key uses is not compared: the block plans read no whole chain, and the tiny ones
/// no step before.
#[test]
fn an_edge_that_no_key_uses_is_not_compared() {
    let d = blocks().expect("plans");
    let mut n = parts(&d);
    n.chain = 7;
    assert_eq!(check_edges(&d, &n, &block_links(&d), LOAD_PLAN), Ok(()));
    let d = paged();
    let mut n = parts(&d);
    (n.back.edge, n.past.edge) = (7, 8);
    assert_eq!(check_edges(&d, &n, &token_links(&d), TINY_LOAD), Ok(()));
}

#[test]
fn a_unit_of_no_listed_contract_is_refused() {
    let mut d = blocks().expect("plans");
    let (n, l) = (parts(&d), block_links(&d));
    d.plans[INPUT_PLAN].units[0].contract.0 = d.contracts.len() as u64;
    let at = EdgeRefused {
        plan: INPUT_PLAN,
        unit: 0,
        port: 0,
        why: EdgeFault::Contract,
    };
    assert_eq!(check_edges(&d, &n, &l, LOAD_PLAN), Err(at));
}
