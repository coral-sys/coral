//! Where a plan's feed table lies (`open_feed`), on the serving plans of Llama 3.1 8B on one MI210
//! and on two, to which each test adds what early feeding adds to a plan: on each GPU a port that
//! reads an output kept from an earlier record, and the entry fact of the kept outputs. The table
//! is found in the inbox, at the words that the device's copy has. Controls, each refused by its
//! own fault: a port with one of the two tables, a second GPU that reads another place, a port
//! before the upload, and a port without the entry fact or the reverse.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::names::edges::{check_edges, EdgeFault};
use coral_runtime_execution::session::opened_rule::{open_rule, RuleRefusal};
use coral_runtime_table_checks::staged_facts::apart_kv::{read_kv_ids, KvIds};
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_feed::FeedAt;
use coral_runtime_table_checks::staged_facts::record_open::{open_places, PlanPlacesFault};
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ContractIx, ParamIx};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_test_plans::llama::plans;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(constant: i64) -> AffineData {
    AffineData {
        linear: linear(constant, vec![]),
        words: vec![],
    }
}

/// Entry `d0` of the i32 table at word `at` of `buffer`.
fn row_word(buffer: u64, at: i64) -> AffineData {
    let w = WordData {
        buffer: BufferIx(buffer),
        index: linear(at, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AffineData {
        words: vec![(1, w)],
        ..plain(0)
    }
}

/// A unit that states a cache fact on each GPU: it stands after the upload of its block, and it
/// runs over the token rows.
fn readers(d: &DeploymentData, q: usize) -> Vec<(usize, KvIds)> {
    let mut out: Vec<(usize, KvIds)> = vec![];
    for (u, unit) in d.plans[q].units.iter().enumerate() {
        let events = &d.contracts[unit.contract.0 as usize].events;
        let ids = events.iter().flat_map(|e| &e.int_pre).find_map(read_kv_ids);
        if let Some(ids) = ids {
            if !out.iter().any(|(_, o)| o.slots == ids.slots) {
                out.push((u, ids));
            }
        }
    }
    out
}

/// Where the added tables start, in words of the block: any words of it serve, since `open_feed`
/// compares places, not what lies there.
const HAS: i64 = 0;
const SRC: i64 = 1;
/// The parameter that counts the kept outputs here.
const PREV: u64 = 0;

/// Unit `u` of plan `q`, with a port that reads the kept outputs by the tables at words `has` and
/// `src` of `block`.
fn add_port(
    d: &mut DeploymentData,
    (q, u): (usize, usize),
    (ids, block): (&KvIds, u64),
    has: AffineData,
    src: i64,
) {
    let mut k = d.contracts[d.plans[q].units[u].contract.0 as usize].clone();
    k.items = AffineData {
        linear: linear(0, vec![(1, VarData::Param(ids.token_count_param))]),
        words: vec![],
    };
    let unit = &mut d.plans[q].units[u];
    let (mut port, mut name) = (k.inputs[0].clone(), unit.binding.inputs[0].clone());
    (port.members, port.pin) = (has, None);
    (name.group, name.index, name.pin) = (plain(-4), row_word(block, src), None);
    k.inputs.insert(unit.binding.inputs.len(), port);
    unit.binding.inputs.push(name);
    unit.contract = ContractIx(d.contracts.len() as u64);
    d.contracts.push(k);
}

/// The entry fact of the kept outputs.
fn add_fact(d: &mut DeploymentData, q: usize) {
    let mut fact = d.plans[q]
        .entry
        .iter()
        .find(|a| matches!(a, AssertData::Stores { .. }))
        .expect("a stored value")
        .clone();
    if let AssertData::Stores { view, target } = &mut fact {
        target.group = plain(-4);
        view.bounds[0] = linear(0, vec![(1, VarData::Param(ParamIx(PREV)))]);
    }
    d.plans[q].entry.push(fact);
}

/// A deployment that a test edits, and the plan it edits now.
struct Edited<'a> {
    /// The deployment as it was built.
    built: &'a DeploymentData,
    /// The copy: one for all plans, since a copy costs far more than a startup.
    d: DeploymentData,
    /// The plan.
    q: usize,
    /// Its readers.
    units: Vec<(usize, KvIds)>,
}

impl Edited<'_> {
    /// The plan as it was built. The contracts that an edit added stay, and no plan names them.
    fn plain(&mut self) -> &mut DeploymentData {
        self.d.plans[self.q] = self.built.plans[self.q].clone();
        &mut self.d
    }

    /// The plan with the port on every GPU and the entry fact.
    fn fed(&mut self) -> &mut DeploymentData {
        let (q, units) = (self.q, self.units.clone());
        let d = self.plain();
        for (u, ids) in &units {
            let block = ids.slots.buf;
            add_port(d, (q, *u), (ids, block), row_word(block, HAS), SRC);
        }
        add_fact(d, q);
        d
    }

    fn opened(&self) -> Result<InvocationPlaces, PlanPlacesFault> {
        open_places(&self.d, self.q, &mut 0)
    }

    fn feed(&self) -> FeedAt {
        self.opened()
            .unwrap_or_else(|e| panic!("plan {}: {e:?}", self.q))
            .feed
            .expect("a feed table")
    }

    fn fault(&self) -> Option<PlanPlacesFault> {
        self.opened().err()
    }
}

/// Each serving plan of the deployment on `gpus` GPUs, with its readers.
fn each(gpus: u64, mut f: impl FnMut(&mut Edited<'_>)) -> Result<(), String> {
    let p = plans(gpus)?;
    let mut e = Edited {
        built: &p.deployment,
        d: p.deployment.clone(),
        q: 0,
        units: vec![],
    };
    for (q, _) in p
        .plans
        .iter()
        .enumerate()
        .filter(|(_, o)| matches!(o.role, PlanRole::Serving(_)))
    {
        (e.q, e.units) = (q, readers(&p.deployment, q));
        assert_eq!(
            e.units.len(),
            gpus as usize,
            "plan {q}: a cache write on each GPU"
        );
        f(&mut e);
        e.plain();
    }
    Ok(())
}

#[test]
fn a_plan_without_kept_outputs_has_no_feed_table() -> Result<(), String> {
    for gpus in [1, 2] {
        each(gpus, |e| assert!(e.opened().expect("opens").feed.is_none()))?;
    }
    Ok(())
}

#[test]
fn the_table_is_found_in_the_inbox() -> Result<(), String> {
    for gpus in [1, 2] {
        each(gpus, |e| {
            e.fed();
            let (f, places) = (e.feed(), e.opened().expect("opens"));
            let cells = &places.cells[0].at;
            assert_eq!((f.has.buf, f.has.at), (cells.slots.buf, HAS));
            assert_eq!((f.src.buf, f.src.at), (cells.slots.buf, SRC));
            assert_eq!(
                (f.tokens, f.prev),
                (cells.tokens, PREV),
                "every token row of the class"
            );
        })?;
    }
    Ok(())
}

/// A kernel whose facts speak of more rows than the frame's parameter admits reads more words, so
/// more rows are checked.
#[test]
fn the_rows_are_all_that_the_kernel_reads() -> Result<(), String> {
    each(1, |e| {
        e.fed();
        let (u, block) = (e.units[0].0, e.units[0].1.slots.buf);
        let rows = i64::from(e.feed().tokens) + 3;
        let k = e.d.plans[e.q].units[u].contract.0 as usize;
        e.d.contracts[k].events[0]
            .int_pre
            .push(AssertData::AllHold {
                rank: 1,
                bounds: vec![linear(rows, vec![])],
                guards: vec![],
                conclusion: row_word(block, SRC),
            });
        assert_eq!(i64::from(e.feed().tokens), rows);
    })
}

#[test]
fn half_a_table_is_refused() -> Result<(), String> {
    each(1, |e| {
        let (q, (u, ids)) = (e.q, e.units[0]);
        let d = e.plain();
        add_port(d, (q, u), (&ids, ids.slots.buf), plain(1), SRC);
        add_fact(d, q);
        assert_eq!(
            e.fault(),
            Some(PlanPlacesFault::FeedForm),
            "plan {q}: `src` without `has`"
        );
        e.fed().plans[q].units[u]
            .binding
            .inputs
            .last_mut()
            .expect("the port")
            .index = plain(0);
        assert_eq!(
            e.fault(),
            Some(PlanPlacesFault::FeedForm),
            "plan {q}: `has` without `src`"
        );
    })
}

#[test]
fn a_port_without_the_entry_fact_and_the_reverse_are_refused() -> Result<(), String> {
    each(1, |e| {
        let q = e.q;
        e.fed().plans[q].entry.pop();
        assert_eq!(
            e.fault(),
            Some(PlanPlacesFault::FeedKept),
            "plan {q}: no fact"
        );
        add_fact(e.plain(), q);
        assert_eq!(
            e.fault(),
            Some(PlanPlacesFault::FeedKept),
            "plan {q}: no port"
        );
    })
}

#[test]
fn a_gpu_that_reads_another_place_is_refused() -> Result<(), String> {
    each(2, |e| {
        let (q, u, block) = (e.q, e.units[1].0, e.units[1].1.slots.buf);
        e.fed().plans[q].units[u]
            .binding
            .inputs
            .last_mut()
            .expect("the port")
            .index = row_word(block, SRC + 1);
        assert_eq!(e.fault(), Some(PlanPlacesFault::FeedPlace), "plan {q}");
    })
}

/// The unit that fills the staging slot stands before the upload: at its start the device's block
/// still has the last record's words.
#[test]
fn a_port_before_the_upload_is_refused() -> Result<(), String> {
    each(1, |e| {
        let (q, (u, ids)) = (e.q, e.units[0]);
        let d = e.plain();
        let early = d.plans[q].units[..u]
            .iter()
            .position(|u| {
                !u.binding.inputs.is_empty()
                    && !d.contracts[u.contract.0 as usize].inputs.is_empty()
            })
            .expect("a unit with a port before the cache write");
        add_port(
            d,
            (q, early),
            (&ids, ids.slots.buf),
            row_word(ids.slots.buf, HAS),
            SRC,
        );
        add_fact(d, q);
        assert_eq!(
            e.fault(),
            Some(PlanPlacesFault::FeedPlace),
            "plan {q}, unit {early}"
        );
    })
}

/// **The served rule has no feed edge, and under it verified startup refuses every plan that reads
/// a kept output**: by its entry fact (`open_rule`), by the port of a unit that computes
/// (`check_edges`), and by a port without a fact (`open_places`), also of a unit that only copies.
/// The test calls these checks, in verified startup's order, and not `VerifiedStartup::open`: that
/// takes a deployment that the plan verifier passed, and may refuse such a plan before.
#[test]
fn a_rule_without_a_feed_edge_opens_no_plan_that_reads_a_kept_output() -> Result<(), String> {
    let p = plans(1)?;
    let (d, load) = (
        &p.deployment,
        p.plans
            .iter()
            .position(|o| o.role == PlanRole::Load)
            .ok_or("no load plan")?,
    );
    let (ns, t) = derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's graph");
    let (n, l) = (
        check_key_forms(d, &ns, &t, &mut 0)
            .expect("known keys")
            .parts,
        token_links_exec(&d.policy.decode[0].attributes),
    );
    assert!(l.feed.is_none());
    let computes = |u: usize| {
        !d.contracts[d.plans[0].units[u].contract.0 as usize]
            .body
            .is_empty()
    };
    let (writer, ids) = readers(d, 0).remove(0);
    let reader = (writer..d.plans[0].units.len())
        .find(|u| computes(*u))
        .ok_or("no unit that computes")?;
    assert!(!computes(writer), "the cache write only copies");
    for (fact, u) in [
        (false, writer),
        (true, writer),
        (false, reader),
        (true, reader),
    ] {
        let mut d = d.clone();
        add_port(
            &mut d,
            (0, u),
            (&ids, ids.slots.buf),
            row_word(ids.slots.buf, HAS),
            SRC,
        );
        if fact {
            add_fact(&mut d, 0);
        }
        let by_fact = matches!(
            open_rule::<LmLibrary, LmRule, _>(&d),
            Err(RuleRefusal::LastPick(_))
        );
        let by_edge = check_edges(&d, &n, &l, load)
            .err()
            .map(|e| (e.plan, e.unit, e.why));
        assert_eq!(
            (by_fact, by_edge),
            (fact, (u == reader).then_some((0, u, EdgeFault::Feed)))
        );
        assert!(fact || open_places(&d, 0, &mut 0).err() == Some(PlanPlacesFault::FeedKept));
    }
    Ok(())
}
