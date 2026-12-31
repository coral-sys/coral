//! **The query of a row of a picture is the row's own**, asked of the plans that the server's
//! builder makes from the kernels' own contracts, and of no fact written here. Attention over a
//! whole group names its query by the request and the position that two tables hold for the row;
//! the unit before stores it for the token row, `(-2, t)`. The rule on values takes the one for the
//! other. Each planted fault makes one unit read, or be given, what is another row's.
use std::sync::Arc;
use coral_plan_ir::each_part::Sequential;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, ProofHint, PinData, TargetData, ViewData, WordData,
};
use coral_plan_ir::ids::{ContractIx, UnitIx};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_dataflow::values::check_values;
use coral_plan_dataflow::values_src::{CAUSE_WRITER_BETWEEN, CAUSE_NO_SOURCE};
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside, WITH_PICTURES};

/// A query that is named by its row's place, and the output that stores it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Query {
    pub plan: usize,
    pub unit: usize,
    pub port: usize,
    /// The unit before and its output.
    pub from: (usize, usize),
}

/// The one word that the term is, if it is one.
fn one_word(a: &AffineData) -> Option<&WordData> {
    match &a.words[..] {
        [(1, w)] if a.linear.constant == 0 && a.linear.terms.is_empty() => Some(w),
        _ => None,
    }
}

/// The term is the number `n`.
fn number(a: &AffineData, n: i64) -> bool {
    a.linear.constant == n && a.linear.terms.is_empty() && a.words.is_empty()
}

/// Every query with a place for its name, in the order in which the rule on values asks for them.
fn queries(d: &DeploymentData) -> Result<Vec<Query>, String> {
    let mut all = vec![];
    for (plan, p) in d.plans.iter().enumerate() {
        for (unit, u) in p.units.iter().enumerate() {
            for (port, t) in u.binding.inputs.iter().enumerate() {
                if t.pin.is_some() || one_word(&t.group).is_none() || one_word(&t.index).is_none() {
                    continue;
                }
                let stores = |o: &TargetData| {
                    (o.node.base.0, o.node.sub) == (t.node.base.0, t.node.sub)
                        && number(&o.group, -2)
                };
                let of = |w: usize| {
                    p.units[w]
                        .binding
                        .outputs
                        .iter()
                        .position(stores)
                        .map(|o| (w, o))
                };
                let from = (0..unit)
                    .rev()
                    .find_map(of)
                    .ok_or(format!("plan {plan} unit {unit}: nobody stores it"))?;
                all.push(Query {
                    plan,
                    unit,
                    port,
                    from,
                });
            }
        }
    }
    Ok(all)
}

/// What the rule on values says of `d`.
#[allow(
    clippy::result_large_err,
    reason = "a test: the check returns the crate's Refusal"
)]
pub fn values(d: &DeploymentData) -> Result<(), Refusal> {
    let mut steps = 0;
    let (nodes, _) =
        derive_expansions(&d.reference_graph, &d.cert, &mut steps).map_err(Refusal::of_graph)?;
    check_values(d, &Arc::new(nodes), &Sequential, &mut steps)
}

/// The key of the query.
fn key(d: &mut DeploymentData, q: Query) -> &mut TargetData {
    &mut d.plans[q.plan].units[q.unit].binding.inputs[q.port]
}

/// The key under which the unit before stores it.
fn stored(d: &mut DeploymentData, q: Query) -> &mut TargetData {
    &mut d.plans[q.plan].units[q.from.0].binding.outputs[q.from.1]
}

/// The first position that the row reads: a third table with a word for each row, which the unit's
/// other ports go by.
fn low(d: &DeploymentData, q: Query) -> WordData {
    let ports = &d.plans[q.plan].units[q.unit].binding.inputs;
    let of = |t: &TargetData| match &t.index.words[..] {
        [(1, w)] if t.pin.is_some() => Some(w.clone()),
        _ => None,
    };
    ports
        .iter()
        .find_map(of)
        .expect("the keys of a group are named from the row's first position")
}

fn same_word(a: &WordData, b: &WordData) -> bool {
    a.buffer == b.buffer && a.index.constant == b.index.constant
}

/// The contract of unit `u` of the query's plan, a copy that no other unit has.
pub fn own_contract(d: &mut DeploymentData, q: Query, u: usize) -> usize {
    let k = d.contracts[d.plans[q.plan].units[u].contract.0 as usize].clone();
    d.contracts.push(k);
    let at = d.contracts.len() - 1;
    d.plans[q.plan].units[u].contract = ContractIx(at as u64);
    at
}

/// The pin of the unit's pages: the request that holds the row.
fn pages_pin(d: &DeploymentData, q: Query) -> Option<PinData> {
    d.plans[q.plan].units[q.unit]
        .binding
        .inputs
        .iter()
        .find_map(|t| t.pin.clone())
}

/// The two facts about the row's word `word`, each with `words` words, changed by `more`, or taken
/// away in favour of a fact that says nothing.
fn word_facts(
    d: &mut DeploymentData,
    q: Query,
    (word, words): (WordData, usize),
    more: Option<i64>,
) {
    let k = d.plans[q.plan].units[q.unit].contract.0 as usize;
    let mut changed = 0;
    for a in &mut d.contracts[k].events[0].int_pre {
        if let AssertData::AllHold {
            rank: 2,
            conclusion,
            ..
        } = a
        {
            if conclusion.words.len() == words
                && conclusion.words.iter().any(|(_, w)| same_word(w, &word))
            {
                match more {
                    Some(n) => conclusion.linear.constant += n,
                    None => {
                        *conclusion = AffineData {
                            words: vec![],
                            ..conclusion.clone()
                        }
                    }
                }
                changed += 1;
            }
        }
    }
    assert_eq!(
        changed, 2,
        "the contract says what the word is by two facts"
    );
}

/// The facts that the row's request word is its request, changed by `more`, or taken away where it
/// is `None`.
fn request_facts(d: &mut DeploymentData, q: Query, more: Option<i64>) {
    let word = one_word(&key(d, q).group).expect("a word").clone();
    word_facts(d, q, (word, 1), more);
}

/// The same facts of the row's position word: its position is its request's first one and the row's
/// place among that request's rows.
fn position_facts(d: &mut DeploymentData, q: Query, more: Option<i64>) {
    let word = one_word(&key(d, q).index).expect("a word").clone();
    word_facts(d, q, (word, 3), more);
}

/// The plans of the role that `of` takes, alone: the rule on values asks each plan by itself, and
/// what it says of the others is not asked here.
pub fn plans_of(of: fn(&PlanRole) -> bool) -> Result<DeploymentData, String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let p = plans(&m, PAGES)?;
    let mut d = p.deployment.clone();
    let mut taken = p.plans.iter().map(|o| of(&o.role));
    d.plans
        .retain(|_| taken.next().expect("a role for each plan"));
    Ok(d)
}

/// The plans of the records with a picture.
fn built() -> Result<DeploymentData, String> {
    let d = plans_of(|r| matches!(r, PlanRole::Using(_)))?;
    let found = queries(&d)?;
    println!(
        "{} plans that use a picture; queries by place {found:?}",
        d.plans.len()
    );
    assert_eq!(d.plans.len(), WITH_PICTURES.len());
    for plan in 0..d.plans.len() {
        let n = found.iter().filter(|q| q.plan == plan).count();
        assert_eq!(
            n, 4,
            "plan {plan}: the attention of two layers on two cards"
        );
    }
    Ok(d)
}

/// The plans as they are built: every query of a picture's plan has its value. (`main.rs` asks
/// every check of every plan; this asks the one that the planted faults below are for.)
#[test]
fn each_query_by_place_has_its_value() -> Result<(), String> {
    let said = values(&built()?);
    assert!(said.is_ok(), "{said:?}");
    Ok(())
}

/// Every port of plan `plan` that reads by an index word and that the plan has no hint for: the
/// unit and the port.
fn without_a_hint(d: &DeploymentData, plan: usize) -> Vec<(usize, usize)> {
    let p = &d.plans[plan];
    let hinted = |u: usize, i: usize| {
        p.hints.iter().any(|h| {
            let ProofHint::Pieces { unit, port, .. } = h;
            *unit == Some(UnitIx(u as u64)) && *port == i as u64
        })
    };
    let mut all = vec![];
    for (u, unit) in p.units.iter().enumerate() {
        for (i, port) in d.contracts[unit.contract.0 as usize]
            .inputs
            .iter()
            .enumerate()
        {
            if port.view.cells.iter().any(|c| !c.offset.words.is_empty()) && !hinted(u, i) {
                all.push((u, i));
            }
        }
    }
    all
}

/// **What the attention reads has its values without the ports that have no hint.** A port that has
/// no point needs no source, so each port that reads by an index word and has no hint is emptied,
/// and the rest is asked. All such ports are in units before the first query.
#[test]
fn the_rest_has_its_values_beside_the_ports_without_a_hint() -> Result<(), String> {
    let mut d = built()?;
    let all = queries(&d)?;
    for plan in 0..d.plans.len() {
        let lacks = without_a_hint(&d, plan);
        println!("plan {plan}: ports that read by an index word and have no hint: {lacks:?}");
        let q = *all.iter().find(|q| q.plan == plan).ok_or("no query")?;
        assert!(
            lacks.iter().all(|(u, _)| *u < q.unit),
            "the attention itself has no hint: {lacks:?}, {q:?}"
        );
        for (u, i) in lacks {
            let k = own_contract(&mut d, q, u);
            let b = &mut d.contracts[k].inputs[i].view.bounds[0];
            b.terms.clear();
            b.constant = 0;
        }
    }
    let said = values(&d);
    assert!(said.is_ok(), "{said:?}");
    Ok(())
}

pub type Fault = (&'static str, fn(&mut DeploymentData, Query));

/// The planted faults: each makes the first query, or what its name refers to, that of another row,
/// another request or another table.
const FAULTS: [Fault; 21] = [
    ("the request word is the table of positions", |d, q| {
        let t = key(d, q);
        t.group = t.index.clone();
    }),
    (
        "the request word is the table of first positions",
        |d, q| {
            let w = low(d, q);
            key(d, q).group.words[0].1 = w;
        },
    ),
    (
        "the position word is the table of first positions",
        |d, q| {
            let w = low(d, q);
            key(d, q).index.words[0].1 = w;
        },
    ),
    ("the request and the position for each other", |d, q| {
        let t = key(d, q);
        std::mem::swap(&mut t.group, &mut t.index);
    }),
    ("the request of the next row", |d, q| {
        key(d, q).group.words[0].1.index.constant += 1
    }),
    ("the position of the next row", |d, q| {
        key(d, q).index.words[0].1.index.constant += 1
    }),
    ("the next position of the request", |d, q| {
        key(d, q).index.linear.constant += 1
    }),
    ("the next request at the row's position", |d, q| {
        key(d, q).group.linear.constant += 1
    }),
    ("the unit before stores it for the next row", |d, q| {
        stored(d, q).index.linear.constant += 1
    }),
    (
        "the unit before stores it under other keys than the rows'",
        |d, q| stored(d, q).group.linear.constant -= 1,
    ),
    ("the unit's items are the next rows", |d, q| {
        d.plans[q.plan].units[q.unit]
            .binding
            .item_index
            .linear
            .constant += 1;
    }),
    ("the unit before stores the elements one on", |d, q| {
        stored(d, q).element.linear.constant += 1
    }),
    ("the query's key has the pin of the pages", |d, q| {
        key(d, q).pin = pages_pin(d, q)
    }),
    (
        "the unit before stores it with the pin of the pages",
        |d, q| stored(d, q).pin = pages_pin(d, q),
    ),
    (
        "coordinate 0 of the read and of its source is no row of the record",
        |d, q| {
            // Both views alike, so that the source is found and the form of the read alone can say
            // it.
            let (reads, stores) = (own_contract(d, q, q.unit), own_contract(d, q, q.from.0));
            let one_row = |v: &mut ViewData| {
                v.bounds[0].terms.clear();
                v.bounds[0].constant = 1;
            };
            one_row(&mut d.contracts[reads].inputs[q.port].view);
            one_row(&mut d.contracts[stores].outputs[q.from.1].view);
        },
    ),
    ("a unit between writes where it is stored", |d, q| {
        let (stores, between) = (
            d.plans[q.plan].units[q.from.0].contract.0 as usize,
            q.from.0 + 1,
        );
        assert!(between < q.unit, "no unit between: {q:?}");
        let v = d.contracts[stores].outputs[q.from.1].view.clone();
        let k = own_contract(d, q, between);
        d.contracts[k].events[0].writes.push(v);
    }),
    ("only the unit that reads it stores it", |d, q| {
        let stores = d.plans[q.plan].units[q.from.0].contract.0 as usize;
        let (port, name) = (
            d.contracts[stores].outputs[q.from.1].clone(),
            stored(d, q).clone(),
        );
        stored(d, q).node.sub += 1000;
        let k = own_contract(d, q, q.unit);
        d.contracts[k].outputs.push(port);
        d.plans[q.plan].units[q.unit].binding.outputs.push(name);
    }),
    (
        "the request word may be the request before or behind",
        |d, q| request_facts(d, q, Some(1)),
    ),
    ("nothing says whose request the word is", |d, q| {
        request_facts(d, q, None)
    }),
    (
        "the position word may be the position before or behind",
        |d, q| position_facts(d, q, Some(1)),
    ),
    ("nothing says which position the word is", |d, q| {
        position_facts(d, q, None)
    }),
];

/// Each of `faults` is refused by the rule on values, at the unit and the port that `q` names and
/// for its cause: `cause`, but for those that `but` names with another. The plan as it is built
/// passes first: a fault that is refused for another reason would say nothing.
pub fn refused_there(
    honest: &DeploymentData,
    q: Query,
    faults: &[Fault],
    cause: &str,
    but: &[(&str, &str)],
) {
    assert!(
        but.iter()
            .all(|(what, _)| faults.iter().any(|f| f.0 == *what)),
        "a name of no fault: {but:?}"
    );
    let said = values(honest);
    assert!(said.is_ok(), "{said:?}");
    let judged = &|fault: &Fault| {
        let mut d = honest.clone();
        fault.1(&mut d, q);
        (fault.0, values(&d))
    };
    let mut wrong = vec![];
    for some in faults.chunks(4) {
        let said: Vec<_> = std::thread::scope(|s| {
            let runs: Vec<_> = some.iter().map(|f| s.spawn(move || judged(f))).collect();
            runs.into_iter()
                .map(|r| r.join().expect("a judge"))
                .collect()
        });
        for (what, said) in said {
            println!("{what}: {said:?}");
            let own = but
                .iter()
                .find(|(of, _)| *of == what)
                .map_or(cause, |(_, own)| *own);
            let here = matches!(&said, Err(Refusal::Failed { rule: Rule::ReachingDefs, cause, site, .. })
                if *cause == own
                    && site.plan == Some(q.plan as u64)
                    && site.unit == Some(UnitIx(q.unit as u64))
                    && site.port == Some(q.port as u64));
            if !here {
                wrong.push((what, said));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "not refused for their causes at plan {} unit {} port {}: {wrong:?}",
        q.plan,
        q.unit,
        q.port
    );
}

#[test]
fn a_query_of_another_row_is_refused() -> Result<(), String> {
    let mut honest = built()?;
    honest.plans.truncate(1);
    let q = queries(&honest)?[0];
    // A name that is shown to be no row's own is looked for as it stands, and nobody stores the
    // query under it.
    refused_there(
        &honest,
        q,
        &FAULTS,
        CAUSE_NO_SOURCE,
        &[(
            "a unit between writes where it is stored",
            CAUSE_WRITER_BETWEEN,
        )],
    );
    Ok(())
}
