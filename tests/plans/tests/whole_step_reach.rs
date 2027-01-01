//! **A step's units joined into one, asked where each value that it reads was stored**
//! (Rule::ReachingDefs, value half). The joined unit reads the page pool only up to the length that
//! a request had before the step, and writes this step's rows into the same pool. The plans are the
//! real ones of Llama 3.1 8B (one and two GPUs) and of Qwen 3.6 35B-A3B, at the largest step that
//! several requests share. The pool's entry fact alone covers each such read, and no later store of
//! the same node stands against it (`nodes_order`). Each planted fault is refused, but one: a port
//! that stops one row too early reads stored rows alone, so this rule takes it, and the key rule
//! refuses it: it ties the member count to the pin's first guard exactly.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_graph_rewrites::derived::{derive_expansions, NodesData};
use coral_plan_analysis::storage::check_storage;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::kept_cache_writes::{
    caches_of, check_cache_writes, PagedCacheLayoutData, CAUSE_CACHE_WRITE,
};
use coral_plan_dataflow::nodes_order::{check_nodes_ordered, CAUSE_NODE_LATER};
use coral_plan_dataflow::reach_reindex::{CAUSE_REINDEX_NEEDS, CAUSE_REINDEX_TARGET};
use coral_plan_dataflow::values_pieces::CAUSE_LINK_UNSHOWN;
use coral_plan_dataflow::values_src::{
    check_value_sources, CAUSE_BETWEEN_GIVEN_UP, CAUSE_WORD_READ, CAUSE_WRITER_BETWEEN,
};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::planned::fact_buffers;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_runtime_table_checks::staged_facts::record_open::{open_places, PlanPlacesFault};
use coral_runtime_table_checks::staged_facts::table_of::{check_caches_on, CacheFault};
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_test_plans::listed::lists_of;
use coral_test_plans::planted::{says_slots_are_free, wrong_slots, SlotFault};
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

// ---------------------------------------------------------------- Terms
/// `a + k * b + c`, each variable and word once.
fn plus(a: &AffineWire, k: i64, b: &AffineWire, c: i64) -> AffineWire {
    let mut vars: BTreeMap<VarWire, i64> = BTreeMap::new();
    let mut words: BTreeMap<WordWire, i64> = BTreeMap::new();
    for (k, x) in [(1, a), (k, b)] {
        assert!(x.linear.stride_terms.is_empty(), "a stride in a guard");
        for (c, v) in &x.linear.terms {
            *vars.entry(v.clone()).or_default() += k * c;
        }
        for (c, w) in &x.words {
            *words.entry(w.clone()).or_default() += k * c;
        }
    }
    AffineWire {
        linear: LinearWire {
            constant: a.linear.constant + k * b.linear.constant + c,
            terms: vars
                .into_iter()
                .filter(|(_, c)| *c != 0)
                .map(|(v, c)| (c, v))
                .collect(),
            stride_terms: vec![],
        },
        words: words
            .into_iter()
            .filter(|(_, c)| *c != 0)
            .map(|(w, c)| (c, w))
            .collect(),
    }
}

fn dim(d: u64) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(d))],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn norm(a: &AffineWire) -> AffineWire {
    plus(a, 0, a, 0)
}

fn cells(v: &ViewWire) -> BTreeSet<u64> {
    v.cells
        .iter()
        .chain(&v.write_units)
        .map(|c| c.buffer.0)
        .collect()
}

// ---------------------------------------------------------------- One unit of a step
/// The number of the guard that ends the port's members: `members - 1 - j`.
fn last_guard(p: &PortWire) -> usize {
    let last = plus(&p.members, -1, &dim(1), -1);
    p.view
        .guards
        .iter()
        .position(|g| norm(g) == last)
        .expect("a guard ends the members")
}

/// The port with `by` members fewer (more, where negative).
fn shorter(p: &PortWire, by: &AffineWire) -> PortWire {
    let at = last_guard(p);
    let mut q = p.clone();
    q.members = plus(&p.members, -1, by, 0);
    q.view.guards[at] = plus(&q.members, -1, &dim(1), -1);
    q
}

/// The port with the members that the request had before the step, `members - 1 - (t - first[r])`
/// by the pin's first guard: the count's words, then the guard's.
fn old_rows(p: &PortWire) -> PortWire {
    let first = &p.pin.as_ref().expect("a pin says whose row it is").guards[0];
    let own = plus(first, 0, first, 1);
    let mut q = shorter(p, &own);
    let [(-1, start)] = &first.words[..] else {
        panic!("the pin's first guard has one word: {first:?}")
    };
    // The pin's word stands third; behind it `low[t]`, where the read has a window.
    let mut words = p.members.words.clone();
    words.insert(2, (1, start.clone()));
    assert_eq!(q.members.words.len(), words.len());
    let at = last_guard(&q);
    q.view.guards[at].words = words.clone();
    q.members.words = words;
    q
}

fn constant(k: i64) -> AffineWire {
    plus(&dim(0), -1, &dim(0), k)
}

/// A step with one unit for all its rows' work.
struct Joined {
    d: DeploymentWire,
    /// The joined unit, and its ports that stop at the old length.
    unit: usize,
    old: Vec<usize>,
}

/// The units of plan `q` that work on the step's rows joined into one: a value that one of them
/// hands to another is no port any more, and a read of the pool that finds this step's rows stops
/// before them.
fn joined(d: &DeploymentWire, q: usize) -> Joined {
    let p = &d.plans[q];
    let k = |u: &UnitWire| &d.contracts[u.contract.0 as usize];
    let key = |u: &UnitWire| {
        (
            norm(&k(u).items),
            norm(&u.binding.item_group),
            norm(&u.binding.item_index),
        )
    };
    let reader = p
        .units
        .iter()
        .find(|u| k(u).inputs.iter().any(|x| x.pin.is_some()))
        .expect("a unit that reads the pool");
    // A copy of the step's rows into the pool computes no node and is of the step; a copy to or
    // from the host is not.
    let by_host = |u: &UnitWire| {
        let mut launches = k(u).events.iter().flat_map(|e| &e.launches);
        launches.any(|l| {
            l.peer.is_some() || matches!(d.devices[l.device as usize].kind, DeviceKindWire::Host)
        })
    };
    let of_step = |u: &UnitWire| {
        let copies = !k(u).outputs.is_empty() && !by_host(u);
        (!k(u).body.is_empty() || copies) && key(u) == key(reader)
    };
    let (mut one, mut event, mut bind) =
        (k(reader).clone(), None::<EventWire>, reader.binding.clone());
    (one.inputs, one.outputs, one.body) = (vec![], vec![], vec![]);
    (bind.inputs, bind.outputs, bind.body_nodes) = (vec![], vec![], vec![]);
    // What the rest of the plan reads.
    let mut outside: BTreeSet<u64> = BTreeSet::new();
    let mut wanted: BTreeSet<NodeIdWire> = BTreeSet::new();
    for u in p.units.iter().filter(|u| !of_step(u)) {
        let e = k(u).events.iter();
        outside.extend(e.clone().flat_map(|e| &e.reads).flat_map(cells));
        let asked = e.flat_map(|e| &e.int_pre).flat_map(fact_buffers);
        outside.extend(asked.map(|b| b.0));
        wanted.extend(u.binding.inputs.iter().map(|t| t.node.clone()));
    }
    for a in &p.exit {
        if let AssertWire::Stores { view, target } = a {
            outside.extend(cells(view));
            wanted.insert(target.node.clone());
        }
    }
    // The body node that stored a node in a buffer.
    let mut made: BTreeMap<(NodeIdWire, u64), u64> = BTreeMap::new();
    let mut old = vec![];
    let (mut before, mut after) = (vec![], vec![]);
    // Each fact that the step asks for, with its source, and the new numbers of the units that stay
    // ahead of it, which are the only ones that leave a fact for it.
    let mut asked: Vec<(AssertWire, SrcWire)> = vec![];
    let mut now: BTreeMap<u64, u64> = BTreeMap::new();
    let last = p.units.iter().rposition(of_step).expect("one");
    // What the step's units store, and those that wait for them.
    let (mut by_step, mut behind) = (BTreeSet::new(), BTreeSet::new());
    for (i, u) in p.units.iter().enumerate() {
        let views = |of: fn(&EventWire) -> &Vec<ViewWire>| {
            let all = k(u).events.iter().flat_map(of);
            all.flat_map(cells).collect::<BTreeSet<u64>>()
        };
        let (reads, writes) = (views(|e| &e.reads), views(|e| &e.writes));
        if of_step(u) {
            assert!(
                reads.is_disjoint(&behind),
                "unit {i} of the step waits for one outside it"
            );
            by_step.extend(writes);
        } else {
            if i < last && reads.is_disjoint(&by_step) && reads.is_disjoint(&behind) {
                now.insert(i as u64, before.len() as u64);
                before.push(u.clone());
            } else {
                behind.extend(writes);
                after.push(u.clone());
            }
            continue;
        }
        let mut takes = vec![];
        for (port, t) in k(u).inputs.iter().zip(&u.binding.inputs) {
            let here = cells(&port.view)
                .iter()
                .filter_map(|b| made.get(&(t.node.clone(), *b)))
                .copied()
                .max();
            if let (Some(body), None) = (here, &port.pin) {
                takes.push(OperandWire::Body(body));
                continue;
            }
            let kept = here.map_or_else(|| port.clone(), |_| old_rows(port));
            let known = one
                .inputs
                .iter()
                .zip(&bind.inputs)
                .position(|(a, b)| (a, b) == (&kept, t));
            let init = known.unwrap_or(one.inputs.len());
            if known.is_none() {
                if here.is_some() {
                    old.push(init);
                }
                one.inputs.push(kept);
                bind.inputs.push(t.clone());
            }
            let init = init as u64;
            takes.push(match here {
                Some(body) => OperandWire::Extended {
                    init,
                    body,
                    count: port.members.clone(),
                    own: OwnItemsWire::up_to_reader(),
                },
                None => OperandWire::Input(init),
            });
        }
        let base = one.body.len() as u64;
        let taken = |a: &OperandWire| match a {
            OperandWire::Input(p) => takes[*p as usize].clone(),
            OperandWire::Body(b) => OperandWire::Body(base + b),
            OperandWire::Carry { init, body, cont } => match &takes[*init as usize] {
                OperandWire::Input(p) => OperandWire::Carry {
                    init: *p,
                    body: base + body,
                    cont: cont.clone(),
                },
                other => panic!("a carry from {other:?}"),
            },
            OperandWire::Extended { .. } => panic!("a unit of today extends nothing"),
        };
        one.body.extend(k(u).body.iter().map(|n| BodyNodeWire {
            args: n.args.iter().map(taken).collect(),
            ..n.clone()
        }));
        bind.body_nodes.extend(u.binding.body_nodes.clone());
        for (o, t) in k(u).outputs.iter().zip(&u.binding.outputs) {
            let source = taken(&o.source);
            if let OperandWire::Body(b) = source {
                made.extend(cells(&o.view).into_iter().map(|x| ((t.node.clone(), x), b)));
            }
            // A buffer of the step is used again, so a value that nobody else reads may be gone at
            // the unit's end.
            if wanted.contains(&t.node) && !cells(&o.view).is_disjoint(&outside) {
                one.outputs.push(OutputWire {
                    source,
                    ..o.clone()
                });
                bind.outputs.push(t.clone());
            }
        }
        for (e, from) in k(u).events.iter().zip(&u.int_srcs) {
            for (fact, src) in e.int_pre.iter().zip(&from.srcs) {
                if !asked.iter().any(|(a, _)| a == fact) {
                    asked.push((fact.clone(), src.clone()));
                }
            }
            let all = event.get_or_insert_with(|| EventWire {
                launches: vec![],
                preds: vec![],
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            });
            all.reads.extend(e.reads.clone());
            all.writes.extend(e.writes.clone());
            for a in &e.int_post {
                if !all.int_post.contains(a) {
                    all.int_post.push(a.clone());
                }
            }
        }
    }
    // What the joined unit hands on inside itself is no buffer of its contract.
    let mut event = event.expect("an event");
    let stored: BTreeSet<u64> = event.writes.iter().flat_map(cells).collect();
    let inner = |v: &ViewWire| {
        let own = cells(v);
        own.is_subset(&stored) && own.is_disjoint(&outside)
    };
    event.reads.retain(|v| !inner(v));
    event.writes.retain(|v| !inner(v));
    let left_inside = |a: &AssertWire| {
        let mut words = fact_buffers(a).into_iter();
        words.any(|b| stored.contains(&b.0) && !outside.contains(&b.0))
    };
    asked.retain(|(a, _)| !left_inside(a));
    let mut srcs = vec![];
    for (fact, mut src) in asked {
        if let SrcWire::Post { unit, .. } = &mut src {
            *unit = *now.get(unit).expect("a unit ahead of the step");
        }
        event.int_pre.push(fact);
        srcs.push(src);
    }
    event.int_post.retain(|a| !left_inside(a));
    one.events = vec![event];
    let mut d = DeploymentWire {
        plans: vec![p.clone()],
        ..d.clone()
    };
    d.contracts.push(one);
    let unit = before.len();
    let plan = &mut d.plans[0];
    let mut whole = UnitWire {
        contract: ContractIxWire(d.contracts.len() as u64 - 1),
        binding: bind,
        ..reader.clone()
    };
    whole.int_srcs.truncate(1);
    whole.int_srcs[0].srcs = srcs;
    before.push(whole);
    before.extend(after);
    plan.units = before;
    plan.hints = pieces(plan, &d.contracts);
    Joined { d, unit, old }
}

// ---------------------------------------------------------------- The two checks
fn cause(r: Result<(), Refusal>) -> Option<&'static str> {
    match r {
        Ok(()) => None,
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values,
        }) => {
            println!(
                "      refused: {cause} at unit {:?}, port {:?}, {values:?}",
                site.unit, site.port
            );
            Some(cause)
        }
        Err(other) => panic!("{other:?}"),
    }
}

/// What the order check and the source check say of the units' reads: the plan's end is another
/// question.
fn ask(d: &DeploymentWire, ns: &Arc<NodesData>) -> (Option<&'static str>, Option<&'static str>) {
    let mut d = d.clone();
    let p = &mut d.plans[0];
    p.exit.clear();
    p.exit_srcs.clear();
    p.hints
        .retain(|ProofHintWire::Pieces { unit, .. }| unit.is_some());
    let d = checked(&d);
    (
        cause(check_nodes_ordered(&d, ns, &Sequential, &mut 0)),
        cause(check_value_sources(&d, ns, &Sequential, &mut 0)),
    )
}

fn one_unit_reads_and_stores(name: &str, p: &Plans, reads: usize) {
    // The largest step that many requests share: in a step of one request alone, a fact about the
    // first request is a fact about all.
    let ((requests, _), q) = p
        .plans
        .iter()
        .enumerate()
        .filter_map(|(i, o)| match &o.role {
            PlanRole::Serving(c) => Some(((c.requests, c.tokens), i)),
            _ => None,
        })
        .max()
        .expect("a plan that serves");
    assert!(requests > 1, "a step of several requests");
    let j = joined(&p.deployment, q);
    let (u, c) = (j.unit, j.d.contracts.len() - 1);
    println!(
        "== {name}: {} units left, {} ports, {} of them old rows",
        j.d.plans[0].units.len(),
        j.d.contracts[c].inputs.len(),
        j.old.len()
    );
    assert_eq!(j.old.len(), reads, "reads of the pool");
    let graph = checked(&j.d);
    let ns = Arc::new(
        derive_expansions(&graph.reference_graph, &graph.cert, &mut 0)
            .expect("the derived graph")
            .0,
    );
    // Each such port has one piece, from an entry fact, and no guard cuts it.
    let row = |d: &DeploymentWire, port: usize| {
        d.plans[0]
            .hints
            .iter()
            .position(|ProofHintWire::Pieces { unit, port: x, .. }| {
                *unit == Some(UnitIxWire(u as u64)) && *x == port as u64
            })
    };
    let mut alone = 0;
    for port in &j.old {
        let Some(at) = row(&j.d, *port) else { continue };
        let ProofHintWire::Pieces { guards, pieces, .. } = &j.d.plans[0].hints[at];
        alone += usize::from(
            guards.is_empty()
                && matches!(
                    &pieces[..],
                    [PieceWire {
                        src: ValSrcWire::Entry(_),
                        ..
                    }]
                ),
        );
    }
    println!("   one piece, the entry fact: {alone} of {}", j.old.len());
    let port = j.old[0];
    let show = &j.d.contracts[c].inputs[port];
    println!(
        "   the port ends at {:?}",
        show.view.guards[last_guard(show)]
    );
    if let Some(ProofHintWire::Pieces { pieces, .. }) =
        row(&j.d, port).map(|r| &j.d.plans[0].hints[r])
    {
        if let ValSrcWire::Entry(x) = pieces[0].src {
            println!("   the entry fact {:?}", j.d.plans[0].entry[x as usize]);
        }
    }
    let good = ask(&j.d, &ns);
    println!("   as joined: {good:?}");
    let end = cause(check_value_sources(&graph, &ns, &Sequential, &mut 0));
    println!("   with the plan's end: {end:?}");
    // The pool's fact at the plan's end names a new row by its position. That this is the row is
    // said by the last member of an operand that goes on up to the row itself, and by no other.
    let mut d = j.d.clone();
    for a in d.contracts[c].body.iter_mut().flat_map(|n| &mut n.args) {
        if let OperandWire::Extended { count, .. } = a {
            count.linear.constant -= 1;
        }
    }
    let short = cause(check_value_sources(&checked(&d), &ns, &Sequential, &mut 0));
    println!("   with the plan's end, each operand one member short: {short:?}");
    // The one buffer that the unit both reads and stores into has one name in it, so no two names
    // of the unit share its bytes.
    let storage = check_storage(&graph.plans[0].frame, &graph.contracts[c], &mut 0);
    println!("   storage: {storage:?}");
    let slots = cause(check_cache_writes(
        &graph,
        &lists_of(&graph),
        &Sequential,
        &mut 0,
    ));
    println!("   stores into the pool row by row at its slots: {slots:?}");
    // The store in the unit asks that no slot it writes holds an old row of the step's requests.
    // Without that fact, or with a wrong one, taken here as given: what the reads, the plan's end
    // and the pool's own check say.
    let mut slots_said = vec![];
    let whole = |d: &DeploymentData| {
        [
            cause(check_nodes_ordered(d, &ns, &Sequential, &mut 0)),
            cause(check_value_sources(d, &ns, &Sequential, &mut 0)),
            cause(check_cache_writes(d, &lists_of(d), &Sequential, &mut 0)),
        ]
    };
    for fault in [
        None,
        Some(SlotFault::OtherTable),
        Some(SlotFault::OtherPages),
        Some(SlotFault::FirstRequest),
    ] {
        let mut d = graph.clone();
        let facts = &mut d.contracts[c].events[0].int_pre;
        assert!(facts.iter().any(says_slots_are_free), "the store asks it");
        match fault {
            None => facts.retain(|a| !says_slots_are_free(a)),
            Some(f) => assert!(
                facts
                    .iter_mut()
                    .filter_map(|a| wrong_slots(a, f).then_some(()))
                    .count()
                    > 0
            ),
        }
        let said = whole(&d);
        println!("   the fact on free slots {fault:?}: {said:?}");
        slots_said.push(said);
    }
    let mut found = vec![];
    // A fault, with the certificate of the good plan and with the one that the builder finds for
    // the faulty plan.
    let mut plant = |what: &'static str, change: &dyn Fn(&mut DeploymentWire)| {
        let mut d = j.d.clone();
        change(&mut d);
        let kept = ask(&d, &ns);
        let had = row(&d, port).is_some();
        d.plans[0].hints = pieces(&d.plans[0], &d.contracts);
        let anew = ask(&d, &ns);
        println!(
            "   {what}: {kept:?}; its hint found anew {} (was {had}): {anew:?}",
            row(&d, port).is_some()
        );
        found.push((what, kept, anew));
    };
    plant("one member more", &|d| {
        let x = &mut d.contracts[c].inputs[port];
        *x = shorter(x, &constant(-1));
    });
    plant("one member less", &|d| {
        let x = &mut d.contracts[c].inputs[port];
        *x = shorter(x, &constant(1));
    });
    plant("the whole length of today", &|d| {
        let x = &mut d.contracts[c].inputs[port];
        let first = x.pin.as_ref().expect("a pin").guards[0].clone();
        *x = shorter(x, &plus(&constant(-1), -1, &first, 0));
    });
    plant("the entry fact names the next request", &|d| {
        let node = d.plans[0].units[u].binding.inputs[port].node.clone();
        let mut n = 0;
        for a in &mut d.plans[0].entry {
            if let AssertWire::Stores { target, .. } = a {
                if target.node == node {
                    target.group.linear.constant += 1;
                    n += 1;
                }
            }
        }
        assert!(n > 0, "an entry fact of the pool");
    });
    // A unit before the joined one that writes the pool and says of no row that it is new.
    let pool = cells(&j.d.contracts[c].inputs[port].view);
    let write = j.d.contracts[c].events[0]
        .writes
        .iter()
        .find(|v| !cells(v).is_disjoint(&pool))
        .expect("the step writes the pool")
        .clone();
    plant("a write of the pool before the unit", &|d| {
        let mut k = d.contracts[c].clone();
        (k.inputs, k.outputs, k.body) = (vec![], vec![], vec![]);
        k.events[0].reads = vec![];
        k.events[0].writes = vec![ViewWire {
            guards: vec![],
            ..write.clone()
        }];
        (k.events[0].int_pre, k.events[0].int_post) = (vec![], vec![]);
        d.contracts.push(k);
        // In the place of the unit before, so that every number stays.
        let own = d.contracts.len() as u64 - 1;
        let x = &mut d.plans[0].units[u];
        let mut w = x.clone();
        w.contract = ContractIxWire(own);
        (w.binding.inputs, w.binding.outputs, w.binding.body_nodes) = (vec![], vec![], vec![]);
        d.plans[0].units.insert(u, w);
        for ProofHintWire::Pieces { unit, pieces, .. } in &mut d.plans[0].hints {
            if let Some(x) = unit {
                x.0 += u64::from(x.0 >= u as u64);
            }
            for p in pieces {
                if let ValSrcWire::Out { unit, .. } = &mut p.src {
                    unit.0 += u64::from(unit.0 >= u as u64);
                }
                for s in &mut p.facts {
                    if let SrcWire::Post { unit, .. } = s {
                        *unit += u64::from(*unit >= u as u64);
                    }
                }
            }
        }
    });
    assert_eq!(alone, reads, "each has one piece from the entry");
    assert_eq!(good, (None, None), "as joined");
    assert_eq!(end, None, "the plan's end");
    // Without the fact that the written slots are free nothing keeps the store from an old row, and
    // the check looks for a reason among the other facts until it reaches its limit.
    let kept = slots_said.iter().map(|x| x[1]);
    assert!(kept.eq([Some(CAUSE_BETWEEN_GIVEN_UP); 4]), "{slots_said:?}");
    assert_eq!(short, Some(CAUSE_LINK_UNSHOWN), "one member short");
    assert_eq!(storage, Ok(()), "one name for the pool");
    assert_eq!(
        slots, None,
        "every store into the pool goes to a row's slot"
    );
    // Refused by the one piece that the good plan has, or, where the builder finds none for the
    // faulty plan, for want of it: then the order check says that the unit computes the node it
    // reads.
    let both = |cause| (Some(cause), Some(cause));
    let no_piece = (Some(CAUSE_NODE_LATER), Some(CAUSE_WORD_READ));
    let wanted = [
        ("one member more", both(CAUSE_REINDEX_NEEDS), no_piece),
        ("one member less", (None, None), (None, None)),
        (
            "the whole length of today",
            both(CAUSE_REINDEX_NEEDS),
            no_piece,
        ),
        (
            "the entry fact names the next request",
            both(CAUSE_REINDEX_TARGET),
            no_piece,
        ),
        (
            "a write of the pool before the unit",
            both(CAUSE_WRITER_BETWEEN),
            both(CAUSE_WRITER_BETWEEN),
        ),
    ];
    assert_eq!(found, wanted);
}

#[test]
fn llama_on_one_gpu() {
    let p = &coral_test_plans::llama::plans(1).expect("plans").built;
    one_unit_reads_and_stores("Llama, one MI210", p, 64);
}

#[test]
fn llama_on_two_gpus() {
    let p = &coral_test_plans::llama::plans(2).expect("plans").built;
    one_unit_reads_and_stores("Llama, two MI210", p, 128);
}

#[test]
fn qwen() {
    use coral_test_plans::qwen36_h100::{plans_of, PAGES, PUBLISHED};
    let p = plans_of(
        PUBLISHED,
        &(coral_qwen36_h100::H100_QWEN36.catalog)(),
        PAGES,
    )
    .expect("plans");
    one_unit_reads_and_stores("Qwen 3.6, one H100", &p.built, 20);
}

/// The plans of the small Gemma with a window of 8 over pages of 4, a step of up to 8 rows, and the
/// number of one that serves.
fn small_gemma() -> (Plans, usize) {
    use coral_model_gemma3::graph::Gemma3Window;
    use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};
    use coral_plan_schema::token_step::TokenFamily as _;
    use coral_test_plans::{authors::gemma3::CONFIG, config, gemma3};
    let text = CONFIG.replace("\"sliding_window\":3,", "\"sliding_window\":8,");
    assert_ne!(text, CONFIG);
    let model = Gemma3Window
        .read(config(&text).expect("a config"))
        .expect("a model");
    let sizes = vec![BatchBucketWire {
        requests: 8,
        tokens: 8,
    }];
    let plans = gemma3::build_model(&model, &[97, 61], |kernels| {
        kernels.batch_buckets = vec![BatchBucketListWire {
            devices: 1,
            buckets: sizes.clone(),
        }];
        for e in &mut kernels.entries {
            e.covers.buckets.clone_from(&sizes);
        }
    });
    let p = plans.expect("plans").built;
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)))
        .expect("a plan that serves");
    (p, q)
}

/// **A layer with a window in a joined step**: the small Gemma with a window of 8 over pages of 4,
/// a step of up to 8 rows. Each read of either store has one piece, the entry fact, and the two
/// checks take the step. A window's port with one thing wrong is refused by both, with the hint
/// of the good plan and with the one that the builder finds for the wrong one. A port that stops
/// one row too early is among them, other than with the whole text: behind a window the form is
/// compared whole.
/// The plan's end is taken too: a new row's position is the row, also for an operand behind a
/// window (`own_name_extended`).
#[test]
fn small_gemma_with_a_window() {
    let (p, q) = small_gemma();
    let j = joined(&p.deployment, q);
    let (u, c) = (j.unit, j.d.contracts.len() - 1);
    let graph = checked(&j.d);
    let ns = Arc::new(
        derive_expansions(&graph.reference_graph, &graph.cert, &mut 0)
            .expect("the derived graph")
            .0,
    );
    let one_piece = |port: usize| {
        j.d.plans[0].hints.iter().any(|h| {
            let ProofHintWire::Pieces {
                unit,
                port: x,
                guards,
                pieces,
            } = h;
            *unit == Some(UnitIxWire(u as u64))
                && *x == port as u64
                && guards.is_empty()
                && matches!(&pieces[..], [p] if matches!(p.src, ValSrcWire::Entry(_)))
        })
    };
    let slid = |port: &usize| j.d.contracts[c].inputs[*port].members.words.len() == 4;
    let (windows, others): (Vec<usize>, Vec<usize>) = j.old.iter().partition(|p| slid(p));
    let found = |of: &[usize]| of.iter().filter(|p| one_piece(**p)).count();
    println!(
        "WINDOW reach: with a window {} of {} have one piece, without {} of {}",
        found(&windows),
        windows.len(),
        found(&others),
        others.len()
    );
    let good = ask(&j.d, &ns);
    println!("WINDOW reach: the joined step: {good:?}");
    let end = cause(check_value_sources(&graph, &ns, &Sequential, &mut 0));
    println!("WINDOW reach: with the plan's end: {end:?}");
    let port = windows[0];
    let input = |d: &mut DeploymentWire, f: &dyn Fn(&PortWire) -> PortWire| {
        let x = &mut d.contracts[c].inputs[port];
        *x = f(x);
    };
    // The words of each guard and of the count, without those that `is` says.
    let without = |p: &PortWire, is: &dyn Fn(&WordWire) -> bool| {
        let mut p = p.clone();
        let guards = p.view.guards.iter_mut();
        for a in guards.chain([&mut p.members]) {
            a.words.retain(|(_, w)| !is(w));
        }
        p
    };
    let good_port = j.d.contracts[c].inputs[port].clone();
    let low = good_port.members.words[3].1.clone();
    let mut split = good_port.view.guards.iter();
    let split = split
        .find(|g| g.words.len() == 2 && g.words.iter().any(|(_, w)| *w == low))
        .expect("the guard on the page");
    let mut words = split.words.iter();
    let first = words
        .find(|(_, w)| *w != low)
        .expect("the first page")
        .1
        .clone();
    type Change<'a> = &'a dyn Fn(&mut DeploymentWire);
    let node = j.d.plans[0].units[u].binding.inputs[port].node.clone();
    let wrong: [(&str, Change<'_>); 8] = [
        ("one member less", &|d| {
            input(d, &|p| shorter(p, &constant(1)));
        }),
        ("one member more", &|d| {
            input(d, &|p| shorter(p, &constant(-1)));
        }),
        ("the whole length of today", &|d| {
            input(d, &|p| {
                let first = p.pin.as_ref().expect("a pin").guards[0].clone();
                shorter(p, &plus(&constant(-1), -1, &first, 0))
            });
        }),
        ("the entry fact names the next request", &|d| {
            for a in &mut d.plans[0].entry {
                if let AssertWire::Stores { target, .. } = a {
                    if target.node == node {
                        target.group.linear.constant += 1;
                    }
                }
            }
        }),
        ("the first page is left out", &|d| {
            input(d, &|p| without(p, &|w| *w == first));
        }),
        ("the window's start is left out of the count", &|d| {
            input(d, &|p| {
                let mut q = p.clone();
                let at = last_guard(p);
                q.view.guards[at].words.retain(|(_, w)| *w != low);
                q.members.words.retain(|(_, w)| *w != low);
                q
            });
        }),
        ("the name says no start of the window", &|d| {
            d.plans[0].units[u].binding.inputs[port].index.words.clear();
        }),
        ("the start of the row before", &|d| {
            input(d, &|p| {
                let mut p = p.clone();
                let guards = p.view.guards.iter_mut();
                let all = guards.chain([&mut p.members]).flat_map(|g| &mut g.words);
                all.filter(|(_, w)| *w == low)
                    .for_each(|(_, w)| w.index.constant -= 1);
                p
            });
        }),
    ];
    let mut taken = vec![];
    for (what, change) in wrong {
        let mut d = j.d.clone();
        change(&mut d);
        assert!(d != j.d, "{what}: nothing is planted");
        let kept = ask(&d, &ns);
        d.plans[0].hints = pieces(&d.plans[0], &d.contracts);
        let anew = ask(&d, &ns);
        println!("WINDOW planted, {what}: {kept:?}; its hint found anew: {anew:?}");
        if [kept, anew].iter().any(|(a, b)| a.is_none() || b.is_none()) {
            taken.push(what);
        }
    }
    assert!(
        !windows.is_empty() && !others.is_empty(),
        "both kinds of layer"
    );
    assert_eq!(found(&windows), windows.len(), "one piece each");
    assert_eq!(good, (None, None), "as joined");
    assert_eq!(taken, Vec::<&str>::new(), "planted and taken");
    assert_eq!(end, None, "the plan's end");
}

// ---------------------------------------------------------------- Two stores in one step
/// The page table of store `s` of the plans, as a session opens it.
fn table(p: &Plans, q: usize, s: usize) -> TableShape {
    let store = &p.stores[s];
    let rows = |o: &PlanOut| match &o.role {
        PlanRole::Update { table, rows } if *table == store.table => Some(*rows),
        _ => None,
    };
    let rows = p.plans.iter().filter_map(rows).max().expect("a writer");
    let home = Home::Shared(store.table.clone());
    let mut homes = p.plans[q].homes.iter();
    let at = homes.find(|h| h.1 == home).expect("a table").2;
    TableShape {
        buffers: vec![BufferIx(at.0)],
        rows: rows as usize,
        width: (store.table_bytes / (4 * rows)) as usize,
    }
}

/// The store whose pages lie in buffer `b` of plan `q`. `None`: it is no pool.
fn store_of(p: &Plans, q: usize, b: u64) -> Option<usize> {
    let mut homes = p.plans[q].homes.iter();
    homes.find_map(|(_, home, at)| match home {
        Home::Pool(region) if at.0 == b => {
            let of = p.regions[*region as usize].store;
            p.stores.iter().position(|s| s.store == of)
        }
        _ => None,
    })
}

/// The word by which a write finds its slots.
fn slot(v: &ViewWire) -> WordWire {
    v.guards[0].words[0].1.clone()
}

/// The write by the slot word `w`.
fn by_slot(v: &mut ViewWire, w: &WordWire) {
    let words = v.guards.iter_mut().flat_map(|g| &mut g.words);
    words.for_each(|(_, x)| x.clone_from(w));
}

/// The slot word that a cache fact names; `None` for another fact.
fn fact_slot(a: &AssertWire) -> Option<WordWire> {
    match a {
        AssertWire::Apart { left, .. } if left.guards == [left.value.clone()] => {
            Some(left.value.words[0].1.clone())
        }
        _ => None,
    }
}

/// **One launch that stores into two stores goes by each one's own page table.** The whole step of
/// the small Gemma keeps rows of layers that see all words and of layers with a window. Two checks
/// of a start say it together: the plan verifier, that each write has a fact of its own
/// (`check_cache_writes`), and the check of the tables, that this fact is over the table of the
/// cache's store (`check_caches_on`). The right step passes both. Of each planted fault stands
/// here which of the two refuses it.
#[test]
fn a_step_into_two_stores_goes_by_each_ones_table() {
    let (p, q) = small_gemma();
    let j = joined(&p.deployment, q);
    let c = j.d.contracts.len() - 1;
    let tables = [table(&p, q, 0), table(&p, q, 1)];
    assert_ne!(tables[0].buffers, tables[1].buffers);
    let stores = |caches: &Vec<PagedCacheLayoutData>| -> Vec<usize> {
        caches
            .iter()
            .map(|c| store_of(&p, q, c.layout.pool.0).expect("a cache lies in a pool"))
            .collect()
    };
    let said = |d: &DeploymentWire| {
        let d = checked(d);
        let caches = caches_of(&d, &mut 0).expect("paged facts");
        let of = stores(&caches);
        assert!(of.contains(&0) && of.contains(&1), "both stores: {of:?}");
        let lists = lists_of(&d);
        let own = cause(check_cache_writes(&d, &lists, &Sequential, &mut 0));
        let table = check_caches_on(&d, &caches, &of, &tables, &lists, &mut 0);
        (own, table)
    };
    // The builder says the same store of each cache.
    let all = caches_of(&checked(&p.deployment), &mut 0).expect("paged facts");
    let built: Vec<usize> = p.store_of.iter().map(|s| *s as usize).collect();
    assert_eq!(stores(&all), built);
    let right = said(&j.d);
    println!("TWO STORES, right: {right:?}");

    let e = &j.d.contracts[c].events[0];
    let into = |s: usize| {
        let of = |v: &ViewWire| store_of(&p, q, v.cells[0].buffer.0) == Some(s);
        let all: Vec<usize> = (0..e.writes.len()).filter(|k| of(&e.writes[*k])).collect();
        assert!(!all.is_empty(), "store {s}");
        all
    };
    let kept = [into(0), into(1)];
    let slots = [0, 1].map(|s| slot(&e.writes[kept[s][0]]));
    assert_ne!(slots[0], slots[1], "each store has slots of its own");
    // The facts of each store: the same one stands once for each source.
    let facts = [0, 1].map(|s| {
        let of = |i: &usize| fact_slot(&e.int_pre[*i]).as_ref() == Some(&slots[s]);
        let all: Vec<usize> = (0..e.int_pre.len()).filter(of).collect();
        assert!(!all.is_empty(), "store {s}");
        all
    });
    let blocks = [0, 1].map(|s| BufferIxWire(tables[s].buffers[0].0));
    // The window's store is the one whose tables have fewer places.
    let (whole, slid) = if tables[0].width > tables[1].width {
        (0, 1)
    } else {
        (1, 0)
    };
    let over = |a: &mut AssertWire, from: BufferIxWire, to: BufferIxWire| {
        let AssertWire::Apart { right, .. } = a else {
            panic!("a cache fact")
        };
        let words = right.value.words.iter_mut();
        let mut moved = 0;
        for (_, w) in words.filter(|(_, w)| w.buffer == from) {
            w.buffer = to;
            moved += 1;
        }
        assert!(moved > 0, "nothing is planted");
    };
    // The right fact of one store over the slots of the other.
    let with_slots = |a: &AssertWire, w: &WordWire| {
        let mut a = a.clone();
        let AssertWire::Apart { left, .. } = &mut a else {
            panic!("a cache fact")
        };
        left.value.words[0].1.clone_from(w);
        left.guards = vec![left.value.clone()];
        a
    };
    type Change<'a> = &'a dyn Fn(&mut EventWire, &mut FrameWire);
    let mixed = with_slots(&e.int_pre[facts[slid][0]], &slots[whole]);
    let own = Some(CAUSE_CACHE_WRITE);
    // The fault, what the plan verifier says, and whether the tables' check refuses it.
    let faults: [(&str, Change<'_>, Option<&str>, bool); 9] = [
        (
            "the window's store by the other store's page table",
            &|e, _| {
                for i in &facts[slid] {
                    over(&mut e.int_pre[*i], blocks[slid], blocks[whole]);
                }
            },
            None,
            true,
        ),
        (
            "beside the right write one more into the pool by the other's slots",
            &|e, _| {
                let mut v = e.writes[kept[slid][0]].clone();
                by_slot(&mut v, &slots[whole]);
                e.writes.push(v);
            },
            own,
            true,
        ),
        (
            "one write by the other store's slots",
            &|e, _| by_slot(&mut e.writes[kept[slid][0]], &slots[whole]),
            own,
            true,
        ),
        (
            "every write of a store by the other store's slots",
            &|e, _| {
                for k in &kept[slid] {
                    by_slot(&mut e.writes[*k], &slots[whole]);
                }
            },
            None,
            true,
        ),
        (
            "a write whose guards name no slot",
            &|e, _| e.writes[kept[slid][0]].guards.clear(),
            own,
            false,
        ),
        (
            "a write by the same block's words one place on, where no fact's slots begin",
            &|e, _| {
                let mut w = slots[slid].clone();
                // Towards the other table, so inside the block.
                let on = slots[whole].index.constant - w.index.constant;
                w.index.constant += on.signum();
                by_slot(&mut e.writes[kept[slid][0]], &w);
            },
            own,
            false,
        ),
        (
            "the fact of the window's store taken out",
            &|e, _| {
                e.int_pre
                    .retain(|a| fact_slot(a).as_ref() != Some(&slots[slid]));
            },
            own,
            false,
        ),
        (
            "the window's fact over the right page table for the other's slots",
            &|e, _| {
                for i in &facts[slid] {
                    e.int_pre[*i] = mixed.clone();
                }
            },
            own,
            true,
        ),
        (
            "the pool under another buffer's number, by the other store's slots",
            &|e, f| {
                let mut v = e.writes[kept[slid][0]].clone();
                let pool = v.cells[0].buffer;
                let again = BufferIxWire(f.buffers.len() as u64);
                f.buffers.push(f.buffers[pool.0 as usize].clone());
                for x in v.cells.iter_mut().chain(&mut v.write_units) {
                    if x.buffer == pool {
                        x.buffer = again;
                    }
                }
                by_slot(&mut v, &slots[whole]);
                e.writes.push(v);
            },
            own,
            true,
        ),
    ];
    let mut wrong = vec![];
    for (what, change, own, table) in faults {
        let mut d = j.d.clone();
        let (k, f) = (&mut d.contracts[c], &mut d.plans[0].frame);
        change(&mut k.events[0], f);
        assert!(d != j.d, "{what}: nothing is planted");
        let got = said(&d);
        println!("TWO STORES planted, {what}: {got:?}");
        let refused =
            matches!(got.1, Err(CacheFault::Writes { plan: 0, unit, .. }) if unit == j.unit);
        if got.0 != own || refused != table || refused != got.1.is_err() {
            wrong.push(what);
        }
    }
    // Two facts of one store's page table with two tables of slots: no list of the engine's fits.
    let places = |d: &DeploymentWire| open_places(&checked(d), 0, &mut 0).err();
    let good = places(&j.d);
    let mut d = j.d.clone();
    d.contracts[c].events[0].int_pre.push(mixed);
    let srcs = &mut d.plans[0].units[j.unit].int_srcs[0].srcs;
    let one = srcs[facts[slid][0]].clone();
    srcs.push(one);
    let two = places(&d);
    println!("TWO STORES, the places: right {good:?}, with a second fact: {two:?}");
    assert_eq!(right, (None, Ok(())), "the right step");
    assert_eq!(
        wrong,
        Vec::<&str>::new(),
        "refused by another check, or by none"
    );
    assert!(good.is_none(), "{good:?}");
    assert!(matches!(two, Some(PlanPlacesFault::CellsDiffer)), "{two:?}");
}
