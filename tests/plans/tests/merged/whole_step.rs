//! **A whole step as one program** (`Merging::WholeStep`): two where some rows give no token. What
//! the merged contract is made of, what each of its attentions hands a row ([`crate::members`]),
//! and which reads keep the cut, by their names.
use crate::members::{compared, store_facts};
use crate::published::{published_llama, published_qwen36};
use crate::small_llama::heard;
use crate::stand_in::{merged, refused, merged_as, runs, told};
use coral_plan_analysis::storage::check_storage;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::fact_buffers;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::merge::{merge, Merged, Merging, NotExtended, NotMerged};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::read::checked;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::made_up::refusal;
use coral_test_plans::tiny::paged::{build_paged, state_ranges, Linked};
use coral_test_plans::{deepseek, gemma3, qwen36};
use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::time::Instant;

/// The merged units of a plan, each with its contract.
fn programs(d: &DeploymentWire, plan: usize) -> Vec<(&UnitWire, &ContractWire)> {
    let on_device = |k: &&ContractWire| {
        let mut all = k.events.iter().flat_map(|e| &e.launches);
        all.any(|l| {
            let kind = &d.devices[l.device as usize].kind;
            l.peer.is_none() && !l.grid.is_empty() && matches!(kind, DeviceKindWire::Device { .. })
        })
    };
    let all = d.plans[plan].units.iter();
    let all = all.map(|u| (u, &d.contracts[u.contract.0 as usize]));
    all.filter(|(_, k)| on_device(k)).collect()
}

fn extended(k: &ContractWire) -> Vec<(u64, u64, &AffineWire)> {
    let args = k.body.iter().flat_map(|n| &n.args);
    args.filter_map(|a| match a {
        OperandWire::Extended {
            init, body, count, ..
        } => Some((*init, *body, count)),
        _ => None,
    })
    .collect()
}

/// `w`, an entry a request, as a fact counts requests.
fn in_a_fact(w: &WordWire) -> WordWire {
    let mut w = w.clone();
    w.index.terms = vec![(1, VarWire::Dim(0))];
    w
}

/// `event` asks that the sum of `words` is at least 0 for each request.
fn asks(event: &EventWire, words: &[(i64, &WordWire)]) -> bool {
    let want: BTreeSet<(i64, WordWire)> = words.iter().map(|(k, w)| (*k, in_a_fact(w))).collect();
    let is = |a: &&AssertWire| {
        matches!(a, AssertWire::AllHold { rank: 1, guards, conclusion, .. }
            if guards.is_empty()
                && conclusion.linear == LinearWire { constant: 0, terms: vec![], stride_terms: vec![] }
                && conclusion.words.iter().cloned().collect::<BTreeSet<_>>() == want)
    };
    event.int_pre.iter().any(|x| is(&x))
}

/// **What holds of each program of a merged plan**, but for its members; panics where it does not.
/// How many operands go on with the unit's own rows.
fn made_well(d: &DeploymentWire, plan: usize) -> usize {
    let read = checked(d);
    let mut n = 0;
    for (u, k) in programs(d, plan) {
        let (b, event) = (&u.binding, &k.events[0]);
        assert_eq!((k.events.len(), event.launches.len()), (1, 1));
        // No two names of the unit lie on the same bytes.
        let (frame, contract) = (
            &read.plans[plan].frame,
            &read.contracts[u.contract.0 as usize],
        );
        assert_eq!(check_storage(frame, contract, &mut 0), Ok(()));
        // An output has the name of the body node that it stores.
        for (o, t) in k.outputs.iter().zip(&b.outputs) {
            let OperandWire::Body(body) = o.source else {
                panic!("an output of {:?}", o.source)
            };
            assert_eq!(b.body_nodes[body as usize], t.node);
            assert_eq!((&t.group, &t.index), (&b.item_group, &b.item_index));
        }
        // No place holds two of them.
        for (at, o) in k.outputs.iter().enumerate() {
            assert!(
                k.outputs[..at].iter().all(|x| x.view != o.view),
                "one place for two values"
            );
        }
        // It asks for no fact about what it writes, and its call points at nothing that it does not
        // name.
        let written: BTreeSet<_> = event
            .writes
            .iter()
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer)
            .collect();
        for fact in &event.int_pre {
            assert!(
                fact_buffers(fact).iter().all(|b| !written.contains(b)),
                "of its own: {fact:?}"
            );
        }
        let views = event.reads.iter().chain(&event.writes);
        let named: BTreeSet<_> = views.flat_map(|v| &v.cells).map(|c| c.buffer).collect();
        for a in &event.launches[0].args {
            assert!(
                !matches!(a, ArgWire::Ptr { buffer, .. } if !named.contains(buffer)),
                "{a:?}"
            );
        }
        // Each choice stands in an output.
        for (at, node) in (0..).zip(&k.body) {
            let discrete = matches!(
                d.reference_graph.kinds[node.op as usize],
                OpKindWire::Discrete
            );
            let mut shown = k.outputs.iter();
            assert!(!discrete || shown.any(|o| o.source == OperandWire::Body(at)));
        }
        assert_eq!(event.int_pre.len(), u.int_srcs[0].srcs.len());
        for (at, node) in (0..).zip(&k.body) {
            for a in &node.args {
                if let OperandWire::Extended {
                    init,
                    body,
                    count,
                    own,
                } = a
                {
                    assert_eq!(*own, OwnItemsWire::up_to_reader());
                    let [(1, len), (-1, end), (1, first), low @ ..] =
                        &k.inputs[*init as usize].members.words[..]
                    else {
                        panic!("the words of the port's count")
                    };
                    assert!(matches!(low, [] | [(-1, _)]), "{low:?}");
                    let ends = [&[(1, len.clone()), (-1, end.clone())][..], low].concat();
                    assert!(*body < at && count.words == ends);
                    assert!(asks(event, &[(1, end), (-1, first)]), "rising");
                    assert!(asks(event, &[(1, first)]), "from 0");
                    assert!(
                        asks(event, &[(1, len), (-1, end), (1, first)]),
                        "had before"
                    );
                    n += 1;
                }
            }
        }
    }
    n
}

/// The tables by which the ports of `k` find the request of a row.
fn row_tables(k: &ContractWire) -> usize {
    let pins = k.inputs.iter().filter_map(|p| p.pin.as_ref());
    let by: BTreeSet<_> = pins.map(|p| &p.guards[0].words[0].1).collect();
    by.len()
}

/// Merges each step of `plans` whole. For each serving plan: its programs, and the operands that go
/// on with their own rows, each held member by member against the port that it was.
fn whole(name: &str, plans: Plans) -> (Merged, Vec<(usize, usize)>) {
    let old = plans.deployment.clone();
    let began = Instant::now();
    let m = merged_as(plans, Merging::WholeStep);
    println!("{name}: merged in {:?}", began.elapsed());
    told(name, &old, &m);
    let mut all = vec![];
    for (p, role) in m.plans.plans.iter().map(|p| &p.role).enumerate() {
        if !matches!(role, PlanRole::Serving(_)) {
            continue;
        }
        let d = &m.plans.deployment;
        let n = made_well(d, p);
        assert_eq!(compared(&old, &m, p), Ok(n), "{name}");
        let of: Vec<_> = programs(d, p);
        if let Some((_, k)) = of.iter().find(|(_, k)| !extended(k).is_empty()) {
            assert_eq!(store_facts(k), Ok(()), "{name}");
        }
        let outputs: Vec<_> = of.iter().map(|(_, k)| k.outputs.len()).collect();
        println!(
            "{name}: {} programs, {n} go on, outputs {outputs:?}, rows by {} tables",
            of.len(),
            of.iter().map(|(_, k)| row_tables(k)).max().unwrap_or(0)
        );
        for (_, k) in &of {
            let (e, mut once) = (&k.events[0], k.events[0].int_pre.clone());
            once.sort_by_key(|a| format!("{a:?}"));
            once.dedup();
            println!(
                "COUNTED {name}, plan {p}: {} ports, {} body nodes, {} facts asked, {} of them different, {} reads, {} writes",
                k.inputs.len(),
                k.body.len(),
                e.int_pre.len(),
                once.len(),
                e.reads.len(),
                e.writes.len()
            );
        }
        all.push((of.len(), n));
    }
    (m, all)
}

#[test]
fn small_llama() {
    let (m, all) = whole("small Llama", build_paged().expect("plans").built);
    // The first size has rows that give no token.
    assert_eq!(all, [(2, 4), (1, 4), (1, 4)]);
    assert_eq!(refused(&m.plans.deployment), None);
}

#[test]
fn small_qwen36() {
    let m = qwen36::model(qwen36::TinyPart::Whole).expect("a model");
    let plans = qwen36::build_plans(&m, &qwen36::classes(8)).expect("plans");
    let (_, all) = whole("small Qwen3.6", plans.built);
    assert_eq!(all, [(2, 4); 3]);
}

#[test]
fn small_deepseek() {
    let plans = deepseek::plans(1, &deepseek::CLASSES).expect("plans");
    let (_, all) = whole("small DeepSeek-V2", plans.built);
    assert!(all.iter().all(|x| x.0 == 2 && x.1 > 0), "{all:?}");
}

/// **One program for a step in which every row gives a token, two where some do not.** The first
/// has the 20 stored rows of the ten attention layers, and the choice of each of the 40 layers'
/// experts as an output.
#[test]
fn published_sizes_of_qwen36() {
    let (model, plans) = published_qwen36();
    let (m, all) = whole("Qwen3.6-35B-A3B", plans);
    assert_eq!(all, [(1, 20), (2, 20)]);
    checked_by_all("Qwen3.6-35B-A3B", &model, &m);
}

fn llama_on(ranks: u64) {
    let (model, plans) = published_llama(ranks);
    let name = format!("Llama 3.1 8B, {ranks} ranks");
    let (m, all) = whole(&name, plans);
    let n = 64 * ranks as usize;
    assert_eq!(all, [(1, n), (2, n)]);
    checked_by_all(&name, &model, &m);
}

/// The plan verifier takes every plan of a merged model. Its kernels are declared to be what the
/// plans say, so nothing is shown of them.
fn checked_by_all(name: &str, model: &TokenModel, m: &Merged) {
    let mut d = checked(&m.plans.deployment);
    state_ranges(&mut d);
    let began = Instant::now();
    let said = refusal::<Linked>(&model_of(model.reference.data.clone()), &d);
    println!(
        "{name}, whole, {} plans of {} contracts checked in {:?}: {said:?}",
        d.plans.len(),
        d.contracts.len(),
        began.elapsed()
    );
    assert_eq!(said, Ok(None), "{name}");
}

#[test]
fn published_sizes_of_llama_on_two_ranks() {
    llama_on(2);
}

#[test]
fn published_sizes_of_llama_on_eight_ranks() {
    llama_on(8);
}

/// With nothing merged each unit has the contract that it had.
#[test]
fn not_at_all() {
    let old = build_paged().expect("plans").built.deployment;
    let join = |_: &[LaunchWire], _: &BTreeSet<_>| panic!("a join");
    let plans = build_paged().expect("plans").built;
    let now = merge(plans, &|_| Merging::Off, &join).expect("plans");
    assert!(now.how.iter().all(|h| h.cuts.is_empty()));
    let new = now.plans.deployment;
    for (a, b) in old.plans.iter().zip(&new.plans) {
        assert_eq!((&a.frame, &a.entry, &a.exit), (&b.frame, &b.entry, &b.exit));
        assert_eq!(a.units.len(), b.units.len());
        for (u, v) in a.units.iter().zip(&b.units) {
            let of = |d: &DeploymentWire, u: &UnitWire| d.contracts[u.contract.0 as usize].clone();
            assert_eq!((of(&old, u), &u.binding), (of(&new, v), &v.binding));
        }
    }
    assert_eq!(refused(&new), None);
}

/// Two ranks of one device count each layer once.
#[test]
fn ranks_count_a_layer_once() {
    let (_, plans) = published_llama(2);
    let old = plans.deployment.clone();
    let layers = NonZeroU32::new(8).expect("some");
    let m = merged_as(plans, Merging::Layers(layers));
    for (p, programs_of) in [(0, 5), (1, 6)] {
        assert_eq!(programs(&m.plans.deployment, p).len(), programs_of);
        // Of the 128 reads of two ranks' 32 layers, four layers' begin a unit.
        assert_eq!(compared(&old, &m, p), Ok(112));
    }
}

/// What a planted fault changes in each port that goes on.
type Fault = fn(&mut PortWire, &mut AffineWire);

/// Whole steps of the small Llama with `fault` in each of their attentions.
fn planted(fault: Fault) -> (DeploymentWire, Merged) {
    let old = build_paged().expect("plans").built;
    let mut m = merged_as(build_paged().expect("plans").built, Merging::WholeStep);
    let mut n = 0;
    for k in &mut m.plans.deployment.contracts {
        let (body, inputs) = (&mut k.body, &mut k.inputs);
        for a in body.iter_mut().flat_map(|b| &mut b.args) {
            if let OperandWire::Extended { init, count, .. } = a {
                fault(&mut inputs[*init as usize], count);
                n += 1;
            }
        }
    }
    assert!(n > 0);
    (old.deployment, m)
}

/// The guard of a page port on the member.
fn last_member(p: &mut PortWire) -> &mut AffineWire {
    let mut all = p.view.guards.iter_mut();
    let member = (-1, VarWire::Dim(1));
    let at = all.find(|g| g.words.len() == 3 && g.linear.terms.contains(&member));
    at.expect("a guard on the member")
}

/// **Planted: the row's own position left out of the count of the rows before the step.** The port
/// then shows a row that the step itself makes. No number of anything changes, and what
/// [`made_well`] asks holds; the members alone tell.
#[test]
fn a_port_with_one_row_too_many_is_seen_by_its_members_alone() {
    let (old, right) = planted(|_, _| {});
    let (_, wrong) = planted(|p, _| {
        p.members.linear.constant += 1;
        last_member(p).linear.constant += 1;
    });
    assert_ne!(wrong.plans.deployment, right.plans.deployment);
    let numbers = |m: &Merged| -> Vec<_> {
        let d = &m.plans.deployment;
        let of = |p| {
            let all = programs(d, p).into_iter().map(|(_, k)| {
                let e = &k.events[0];
                let own = (k.inputs.len(), k.body.len(), k.outputs.len());
                let facts = (e.int_pre.len(), e.int_post.len());
                (own, facts, e.reads.len(), e.writes.len(), extended(k).len())
            });
            (d.plans[p].units.len(), all.collect::<Vec<_>>())
        };
        (0..d.plans.len()).map(of).collect()
    };
    assert_eq!(numbers(&wrong), numbers(&right));
    assert_eq!(made_well(&wrong.plans.deployment, 0), 4);
    assert_eq!(compared(&old, &right, 0), Ok(4));
    let said = compared(&old, &wrong, 0);
    println!("one row too many: {said:?}");
    let verdict = refused(&wrong.plans.deployment);
    println!("one row too many, by the plan verifier: {verdict:?}");
    assert!(verdict.is_some() && refused(&right.plans.deployment).is_none());
    assert!(
        matches!(&said, Err(why) if why.ends_with("is Some(None), not Some(Some((0, 6, 1)))")),
        "{said:?}"
    );
}

/// **Planted: an operand that ends one row later or earlier.** A row of request 1 then has another
/// request's.
#[test]
fn a_count_that_is_not_the_rows_own_is_seen() {
    for more in [1, -1] {
        let faults: [Fault; 2] = [|_, n| n.linear.constant += 1, |_, n| n.linear.constant -= 1];
        let (old, m) = planted(faults[usize::from(more < 0)]);
        let said = compared(&old, &m, 0);
        println!("{more} rows more: {said:?}");
        assert!(said.is_err());
        let verdict = refused(&m.plans.deployment);
        println!("{more} rows more, by the plan verifier: {verdict:?}");
        assert!(verdict.is_some());
    }
}

/// The small Llama's first plan as `edit` leaves each of its reads of the pages, merged whole: the
/// units that it has, and why an attention stayed outside.
fn cut_by(
    edit: fn(&mut PortWire, &mut TargetWire),
    of_unit: fn(&mut BindingWire),
) -> (usize, Vec<NotExtended>) {
    let mut plans = build_paged().expect("plans").built;
    let d = &mut plans.deployment;
    for u in &mut d.plans[0].units {
        of_unit(&mut u.binding);
        let k = &mut d.contracts[u.contract.0 as usize];
        for (p, t) in k.inputs.iter_mut().zip(&mut u.binding.inputs) {
            if t.pin.is_some() {
                edit(p, t);
            }
        }
    }
    let m = merged_as(plans, Merging::WholeStep);
    let why = m.how[0].cuts.iter().filter_map(|(_, c)| match c {
        NotMerged::NotExtended(_, why) => Some(*why),
        _ => None,
    });
    (m.plans.deployment.plans[0].units.len(), why.collect())
}

/// **A read of another form keeps the cut in front of its layer**, by its own name.
#[test]
fn other_reads_keep_the_cut() {
    let one_layer = merged(build_paged().expect("plans").built);
    let one_layer = one_layer.plans.deployment.plans[0].units.len();
    let same: fn(&mut BindingWire) = |_| {};
    let (whole, none) = cut_by(|_, _| {}, same);
    assert_eq!((none, one_layer - whole), (vec![], 2));
    let kept = |why| (one_layer, vec![why; 2]);
    let no_pin = cut_by(|p, t| (p.pin, t.pin) = (None, None), same);
    assert_eq!(no_pin, kept(NotExtended::NoPin));
    // The rows of an image read the later ones too.
    let group = cut_by(|p, _| p.members.linear.terms.clear(), same);
    assert_eq!(group, kept(NotExtended::Members));
    // One stored row for the last of four positions.
    let blocks = cut_by(
        |_, t| {
            t.index.linear.constant = 3;
            t.index.linear.terms[0].0 = 4;
        },
        same,
    );
    assert_eq!(blocks, kept(NotExtended::Members));
    let other = cut_by(|_, t| t.node.sub += 7, same);
    assert_eq!(other, kept(NotExtended::Store));
    let mirror = cut_by(|p, _| p.mirror = Some(0), same);
    assert_eq!(mirror, kept(NotExtended::Mirror));
    // The step's rows from the second one on.
    let later = cut_by(
        |_, _| {},
        |b| {
            let own = b.item_index.clone();
            let all = b.inputs.iter_mut().chain(&mut b.outputs);
            for t in all.filter(|t| t.index == own && t.pin.is_none()) {
                t.index.linear.constant += 1;
            }
            b.item_index.linear.constant += 1;
        },
    );
    assert_eq!(later, kept(NotExtended::Items));
}

/// The buffers that a contract writes.
fn written(k: &ContractWire) -> Vec<BufferIxWire> {
    let writes = k.events.iter().flat_map(|e| &e.writes);
    writes.flat_map(|v| &v.cells).map(|c| c.buffer).collect()
}

/// The buffers of which the outputs of a contract say by a word where they lie.
fn placed_by(k: &ContractWire) -> Vec<BufferIxWire> {
    let guards = k.outputs.iter().flat_map(|o| &o.view.guards);
    let words = guards.flat_map(|g| &g.words);
    words.map(|(_, w)| w.buffer).collect()
}

/// The small Llama's first plan, where a unit stores its value into a buffer that `of` names of a
/// unit before it in the same merged one. Gives that buffer, the later unit and the cuts, those of
/// the plan as it was behind them.
fn stores_into(
    of: fn(&ContractWire) -> Vec<BufferIxWire>,
) -> (BufferIxWire, usize, [Vec<(usize, NotMerged)>; 2]) {
    let mut plans = build_paged().expect("plans").built;
    let mut honest = merged_as(build_paged().expect("plans").built, Merging::WholeStep);
    let now_in = &honest.how[0].now_in;
    let d = &mut plans.deployment;
    let units: Vec<usize> = d.plans[0]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .collect();
    let k = |u: usize| &d.contracts[units[u]];
    let alone = |u: usize| units.iter().filter(|c| **c == units[u]).count() == 1;
    // The later unit stores one value, and no other unit has its contract.
    let pair = (1..now_in.len()).find_map(|v| {
        let before = (0..v).filter(|u| now_in[*u] == now_in[v]);
        let b = before.flat_map(|u| of(k(u))).next()?;
        (alone(v) && written(k(v)).len() == 1).then_some((b, v))
    });
    let (b, v) = pair.expect("two units that are one");
    let own = written(k(v))[0];
    assert_ne!(b, own);
    let k = &mut d.contracts[units[v]];
    let views = k.events.iter_mut().flat_map(|e| &mut e.writes);
    let views = views.chain(k.outputs.iter_mut().map(|o| &mut o.view));
    let cells = views.flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units));
    cells.filter(|c| c.buffer == own).for_each(|c| c.buffer = b);
    let mut m = merged_as(plans, Merging::WholeStep);
    let cuts = [&mut m, &mut honest].map(|m| std::mem::take(&mut m.how[0].cuts));
    println!("unit {v} stores into {b:?}: {:?}", cuts[0]);
    (b, v, cuts)
}

/// **A unit that stores where a unit before it did stays out**, by that name, though nobody reads
/// what the first one left there: a start would refuse the merged unit.
#[test]
fn a_second_store_into_one_buffer_keeps_the_cut() {
    let (b, v, [cuts, honest]) = stores_into(written);
    assert!(cuts.contains(&(v, NotMerged::StoredTwice(b))));
    let twice = |c: &(usize, NotMerged)| matches!(c.1, NotMerged::StoredTwice(_));
    assert!(!honest.iter().any(twice));
}

/// **A unit that stores into a table by which a unit before it found its place stays out**, by that
/// name.
#[test]
fn a_store_into_a_table_gone_by_keeps_the_cut() {
    let (b, v, [cuts, honest]) = stores_into(placed_by);
    assert!(cuts.contains(&(v, NotMerged::StoresNumber(b))));
    let number = |c: &(usize, NotMerged)| matches!(c.1, NotMerged::StoresNumber(_));
    assert!(!honest.iter().any(number));
}

/// **A value that is stored once a block is no row of an attention**: with a pin at the place where
/// it is stored, an attention over all positions keeps its cut.
#[test]
fn a_store_by_blocks_is_no_row_of_a_text() {
    let mut plans = build_paged().expect("plans").built;
    let one_layer = merged(build_paged().expect("plans").built);
    let one_layer = one_layer.plans.deployment.plans[0].units.len();
    let d = &mut plans.deployment;
    let of: BTreeSet<usize> = d.plans[0]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .collect();
    let pins = of.iter().flat_map(|c| &d.contracts[*c].inputs);
    let pin = pins.filter_map(|p| p.pin.clone()).next().expect("a pin");
    let mut pinned = 0;
    for c in of {
        // The rows' keys and values, whose places are words of the step's tables.
        let by_word = |v: &ViewWire| v.guards.iter().any(|g| !g.words.is_empty());
        let outputs = d.contracts[c].outputs.iter_mut();
        for o in outputs.filter(|o| by_word(&o.view)) {
            o.pin = Some(pin.clone());
            pinned += 1;
        }
    }
    // The name has the pin of the place, as an entry's has.
    let DeploymentWire {
        plans: all,
        contracts,
        ..
    } = d;
    for u in &mut all[0].units {
        let outputs = &contracts[u.contract.0 as usize].outputs;
        for (o, t) in outputs.iter().zip(&mut u.binding.outputs) {
            t.pin.clone_from(&o.pin);
        }
    }
    assert!(pinned >= 2, "{pinned} stores");
    let m = merged_as(plans, Merging::WholeStep);
    let why: Vec<_> = m.how[0].cuts.iter().map(|c| c.1).collect();
    println!("{pinned} stores with a pin: {why:?}");
    let store = |c: &&NotMerged| matches!(c, NotMerged::NotExtended(_, NotExtended::Store));
    assert_eq!(why.iter().filter(store).count(), 2);
    assert_eq!(m.plans.deployment.plans[0].units.len(), one_layer);
}

/// The attentions of layers with a window go on as those of the whole text do; only a step that may
/// have more rows than the window is cut there, and says so. What each member is, `whole_step`
/// holds against the port of today (`window_cells`).
#[test]
fn a_window_goes_on() {
    let old = gemma3::build_paged().expect("plans").built;
    let before = old.deployment.clone();
    let m = merged_as(old, Merging::WholeStep);
    told("small Gemma 3, whole", &before, &m);
    let mut all = 0;
    for (p, how) in m.how.iter().enumerate() {
        let of = |c: &(usize, NotMerged)| matches!(c.1, NotMerged::NotExtended(..));
        let cut: Vec<_> = how.cuts.iter().filter(|c| of(c)).map(|c| c.1).collect();
        let n = made_well(&m.plans.deployment, p);
        println!("small Gemma 3, plan {p}: {n} go on, {cut:?}");
        let past = |c: &NotMerged| matches!(c, NotMerged::NotExtended(_, NotExtended::PastWindow));
        assert!(cut.iter().all(past), "{cut:?}");
        if matches!(m.plans.plans[p].role, PlanRole::Serving(_)) {
            assert!(n > 0 || !cut.is_empty());
        }
        all += n;
    }
    assert!(all > 0, "no attention goes on");
}

/// **A session that serves whole steps gives the words of the plans that they were made of**; those
/// of a model with a changed weight are others.
#[test]
fn they_give_the_same_words() {
    let old = build_paged().expect("plans").built;
    let whole = || {
        let m = merged_as(build_paged().expect("plans").built, Merging::WholeStep);
        runs(&old.deployment, m).plans
    };
    let right = heard(build_paged().expect("plans").built, false);
    assert!(right.iter().all(|(words, over)| words.len() == 20 && *over));
    assert_eq!(heard(whole(), false), right);
    assert_ne!(heard(whole(), true), right, "the words tell no fault");
}
