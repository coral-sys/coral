//! **The plans of the claim with their units merged** (`coral_planner_lm::merge`): how many
//! programs a step is, why a unit begins where it does, what the plan verifier says, and what the
//! check of declarations says of each merged unit, whose parts are the mesh's declared contracts
//! over all ranks.
use crate::{Of, BUILT};
use crate::facts::{place, runs, written, Read, Runs};
use crate::plans::{model, ClonePlans, Kind, CLASSES, PLANS};
use coral_kernel_tpu::declared::declared;
use coral_kernel_tpu::programs::{digest_for, question_of};
use coral_kernel_tpu_declarations::{ChipKind, TpuKernels};
use coral_llama31_tpu::Form;
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_dataflow::kept_stated::same_buffer_x;
use coral_plan_devices::declared::{no_program, DeclarationCheck, DeclaredVerdict};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::origin::{JoinOriginWire, UnitPartWire};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_planner_lm::merge::{in_programs, merge, Merging};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_tcb::digest::sha256;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::LazyLock;

type Mesh = LmLibrary<TpuKernels<Kind>>;

/// The plans with their units merged, each with the program that the table of the target's chips
/// has for it. Of a target whose programs nobody has built, one that has none goes by the digest of
/// the question that a start asks.
fn joined(p: Plans) -> Plans {
    let digest = |join: &JoinOriginWire, buffers| {
        let asked = question_of(join, buffers)?;
        digest_for(Kind::target(), &asked).or_else(|| (!BUILT).then(|| sha256(asked.as_bytes())))
    };
    in_programs(p, &Of::merging, &digest).unwrap_or_else(|e| panic!("{e:?}"))
}

/// The merged plans of the claim, which the tests of this program share.
pub static JOINED: LazyLock<Plans> = LazyLock::new(|| joined(PLANS.clone_plans()));

/// How many programs each serving plan becomes, and by which causes a unit begins anew.
fn told_cuts(p: Plans) {
    let old = p.deployment.clone();
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let m = merge(p, &Of::merging, &one).unwrap_or_else(|e| panic!("{e:?}"));
    for (at, how) in m.how.iter().enumerate() {
        if !matches!(m.plans.plans[at].role, PlanRole::Serving(_)) {
            continue;
        }
        let mut why: BTreeMap<String, usize> = BTreeMap::new();
        for (u, cut) in &how.cuts {
            let c = &old.contracts[old.plans[at].units[*u].contract.0 as usize];
            let ops: BTreeSet<&str> = c
                .body
                .iter()
                .map(|b| &old.policy.ops[b.op as usize].id[..])
                .collect();
            let cause = format!("{cut:?}");
            let cause = cause.split('(').next().expect("a cause");
            *why.entry(format!("{cause} at {ops:?}")).or_insert(0) += 1;
        }
        let units = (
            old.plans[at].units.len(),
            m.plans.deployment.plans[at].units.len(),
        );
        eprintln!(
            "MERGED {:?}: units {units:?}, cuts {why:?}",
            m.plans.plans[at].role
        );
    }
}

/// One merged unit as its emitter has it: its parts, the launch's arguments, its ports, nodes and
/// results.
fn unit_in_words(p: &Plans, at: usize, u: usize) -> String {
    let (d, r) = (&p.deployment, Read::of(p, at));
    let (c, b) = (r.contract(u), &r.plan.units[u].binding);
    let o = p.origins[r.plan.units[u].contract.0 as usize]
        .as_ref()
        .expect("an origin");
    let mut names: BTreeMap<BufferIxWire, BTreeSet<String>> = BTreeMap::new();
    let mut out = format!("plan {at} {:?}, unit {u}\n", p.plans[at].role);
    for (n, part) in o.join.iter().flat_map(|j| &j.parts).enumerate() {
        let o = &part.origin;
        let k = declared(&o.name, o.variant, &o.sizes).expect("a declared kernel");
        writeln!(out, "part {n}: {} {} {:?}", o.name, o.variant, o.sizes).expect("words");
        for (place, buffer) in o.places.iter().zip(&k.buffers) {
            names
                .entry(place.buffer)
                .or_default()
                .insert(format!("{n}.{}", buffer.name));
        }
    }
    let known = |v: &ViewWire| v.cells.first().map(|c| (c.buffer, names.get(&c.buffer)));
    let l = &c.events[0].launches[0];
    for (n, a) in l.args.iter().enumerate() {
        let (buffer, from) = place(a).expect("an address");
        let same = l.args[..n].iter().position(|x| x == a);
        writeln!(
            out,
            "arg {n}: buffer {} byte {from}, {}, {:?}, as arg {same:?}",
            buffer.0,
            r.home(buffer),
            names.get(&buffer)
        )
        .expect("words");
    }
    for (n, (port, t)) in c.inputs.iter().zip(&b.inputs).enumerate() {
        writeln!(
            out,
            "port {n}: node {}.{} from {:?}, mirror {:?}",
            t.node.base.0,
            t.node.sub,
            known(&port.view),
            port.mirror
        )
        .expect("words");
    }
    for (n, (body, node)) in c.body.iter().zip(&b.body_nodes).enumerate() {
        let op = &d.policy.ops[body.op as usize];
        writeln!(
            out,
            "node {n}: {}.{} = {} {:?} of {:?}",
            node.base.0, node.sub, op.id, op.attributes, body.args
        )
        .expect("words");
    }
    for (n, (o, t)) in c.outputs.iter().zip(&b.outputs).enumerate() {
        writeln!(
            out,
            "result {n}: node {}.{} from {:?} to {:?}",
            t.node.base.0,
            t.node.sub,
            o.source,
            known(&o.view)
        )
        .expect("words");
    }
    out
}

/// Every merged unit once for each program, in words, and its contract as data. With `OUT` set to a
/// folder each goes to a file there; else the first of a layer is printed.
fn units_in_words(p: &Plans) {
    let mut seen: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    let folder = std::env::var_os("OUT").map(std::path::PathBuf::from);
    for (at, plan) in p.deployment.plans.iter().enumerate() {
        for (u, unit) in plan.units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            if p.origins[c].as_ref().is_none_or(|o| o.join.is_none()) {
                continue;
            }
            let contract = &p.deployment.contracts[c];
            let digest = contract.events[0].launches[0].digest.clone();
            let n = seen.entry(digest).or_insert(0);
            *n += 1;
            if *n > 1 {
                continue;
            }
            let words = unit_in_words(p, at, u);
            let count = |w: &str| words.lines().filter(|l| l.starts_with(w)).count();
            eprintln!(
                "PROGRAM plan {at} unit {u}: {} parts, {} arguments, {} ports, {} nodes, {} results",
                count("part "), count("arg "), count("port "), count("node "), count("result ")
            );
            if let Some(folder) = &folder {
                let to = |end: &str| folder.join(format!("merged-ranks-{at}-{u}{end}"));
                std::fs::write(to(".txt"), &words).expect("a file");
                std::fs::write(to(".contract.txt"), format!("{contract:#?}")).expect("a file");
            }
        }
    }
    eprintln!(
        "PROGRAMS of merged units: {} different, launched {:?} times",
        seen.len(),
        seen.values().collect::<Vec<_>>()
    );
}

#[test]
fn the_merged_plans_of_the_claim() {
    let m = model();
    told_cuts(PLANS.clone_plans());
    let p = &*JOINED;
    units_in_words(p);
    let d = checked(&p.deployment);
    let said = verify_plan::<Mesh>(&model_of(m.reference.data.clone()), &d).err();
    eprintln!("MERGED plan verifier: {said:?}");
    let origins = origins_of(p.origins.clone());
    let check = DeclarationCheck::<Mesh>::of(&d, &origins);
    let mut verdicts: BTreeMap<(bool, String), (usize, String)> = BTreeMap::new();
    let mut asked = BTreeSet::new();
    for (at, plan) in p.deployment.plans.iter().enumerate() {
        for u in &plan.units {
            let c = u.contract.0 as usize;
            if !asked.insert(c) {
                continue;
            }
            let join = p.origins[c].as_ref().and_then(|o| o.join.as_ref());
            let parts = || {
                let all = join
                    .iter()
                    .flat_map(|j| &j.parts)
                    .map(|x| x.origin.name.clone());
                format!("plan {at}, contract {c}: {:?}", all.collect::<Vec<_>>())
            };
            let said = check.contract_verdict(PlanIx(at as u64), ContractIx(c as u64));
            let one = verdicts.entry((join.is_some(), format!("{said:?}")));
            one.or_insert_with(|| (0, parts())).0 += 1;
        }
    }
    for ((merged, said), (n, first)) in &verdicts {
        eprintln!("MERGED unit of several {merged}: {n} times {said}; first {first}");
    }
    assert_eq!(said, None);
    // A merged unit is the join of its parts, each a declared kernel, and runs the program that the
    // table has for them.
    let merged = verdicts.iter().filter(|((merged, _), _)| *merged);
    let merged: Vec<_> = merged.map(|((_, said), (n, _))| (&said[..], *n)).collect();
    let units: usize = CLASSES.iter().map(merged_units).sum();
    let declared = match BUILT {
        true => DeclaredVerdict::Declared,
        false => DeclaredVerdict::Lacks(no_program()),
    };
    assert_eq!(merged, [(&format!("{declared:?}")[..], units)]);
    let single = verdicts.keys().filter(|(merged, _)| !merged);
    let right = |said: &str| said == "Declared" || said == "NeedsNone";
    assert!(single.clone().count() > 0 && single.clone().all(|(_, said)| right(said)));
}

/// **The picks, and the array beside them on each other chip, are one place for every step**: each
/// plan, load and updates too, has them under one number, each in an allocation of its own. The
/// path gives a home that lasts to what every plan has alike, and to nothing else by itself.
/// Programs alone write there, once a step: a program takes these places for good, and the backend
/// refuses that of bytes which a copy brought.
#[test]
fn the_picks_and_the_arrays_beside_them_are_one_place_in_every_plan() {
    if !Of::FED {
        return;
    }
    let d = checked(&JOINED.deployment);
    let of = |p: &coral_planner_lm::plan::PlanOut| -> BTreeMap<String, u64> {
        let named = p.homes.iter().filter_map(|(rank, h, b)| match h {
            Home::Shared(n) if beside_or_picks(h) => Some((format!("{n} of rank {rank}"), b.0)),
            _ => None,
        });
        named.collect()
    };
    let first = of(&JOINED.plans[0]);
    println!("LASTING {first:?} in {} plans", d.plans.len());
    assert_eq!(first.len(), 8, "{first:?}");
    let allocs: BTreeSet<u64> = (first.values())
        .map(|b| d.plans[0].frame.buffers[*b as usize].alloc)
        .collect();
    assert_eq!(allocs.len(), 8, "an allocation of its own for each chip");
    for (q, p) in JOINED.plans.iter().enumerate() {
        assert_eq!(of(p), first, "plan {q}, {:?}", p.role);
        let r = Read::of(&JOINED, q);
        // Chip 0's picks are read at a port. The seven others are no value anywhere, and so no page
        // and no state: a contract hands them out as taken for nothing.
        let shown = (0..r.plan.units.len()).flat_map(|u| &r.contract(u).inputs);
        let shown: BTreeSet<u64> = shown
            .flat_map(|i| &i.view.cells)
            .map(|c| c.buffer.0)
            .collect();
        let at_a_port: Vec<_> = first.iter().filter(|(_, b)| shown.contains(b)).collect();
        let picks_alone = at_a_port.iter().all(|(n, _)| n.starts_with("last_picks"));
        assert!(picks_alone, "plan {q}: {at_a_port:?}");
        let mut writes = 0;
        for u in 0..r.plan.units.len() {
            for e in &r.contract(u).events {
                let into = written(e)
                    .iter()
                    .filter(|b| first.values().any(|f| *f == b.0))
                    .count();
                let by_program = e
                    .launches
                    .iter()
                    .all(|l| runs(&JOINED.deployment, l) == Runs::Program);
                assert!(
                    into == 0 || by_program,
                    "plan {q}, unit {u} copies into {into} of them"
                );
                writes += into;
            }
        }
        let steps = matches!(p.role, PlanRole::Serving(_));
        assert_eq!(writes, if steps { 8 } else { 0 }, "plan {q}, {:?}", p.role);
        for (name, b) in &first {
            assert!(
                same_buffer_x(&d, 0, q, *b),
                "{name} in plan {q}, {:?}",
                p.role
            );
        }
    }
}

/// Whether `h` is the home of the picks, or of the array beside them on another chip.
fn beside_or_picks(h: &Home) -> bool {
    matches!(h, Home::Shared(n) if n == "last_picks" || n.starts_with("beside"))
}

/// **Each launch that takes the picks takes chip 0's at its second pointer and, for each other
/// chip in turn, the array beside them that is that chip's**, whole and nothing else: how many
/// launches do. The contract names these seven as taken for nothing and says no word of what lies
/// there, so no check of a contract sees another buffer in the place of one, such as a pool. In a
/// merged unit it is the part's own launch, whose buffers have the numbers of the merged plan.
pub fn takes_the_arrays_beside(p: &Plans) -> Result<usize, String> {
    let mut asked = 0;
    for (q, plan) in p.deployment.plans.iter().enumerate() {
        let homes = p.plans[q].homes.iter();
        let lasting: BTreeMap<u64, BufferIxWire> = homes
            .filter(|(_, h, _)| beside_or_picks(h))
            .map(|(rank, _, b)| (*rank, *b))
            .collect();
        for (u, unit) in plan.units.iter().enumerate() {
            let c = unit.contract.0 as usize;
            let Some(origin) = &p.origins[c] else {
                continue;
            };
            let parts: Vec<_> = match &origin.join {
                Some(j) => j
                    .parts
                    .iter()
                    .map(|x| (&x.origin.name, &x.contract))
                    .collect(),
                None => vec![(&origin.name, &p.deployment.contracts[c])],
            };
            for (_, c) in parts.iter().filter(|(name, _)| *name == "all_feeds_once") {
                let args = &c.events[0].launches[0].args;
                for rank in 0..8 {
                    let takes = place(&args[1 + rank as usize]);
                    if takes.is_none() || takes != lasting.get(&rank).map(|b| (*b, 0)) {
                        return Err(format!("plan {q}, unit {u}, chip {rank}: {takes:?}"));
                    }
                }
                asked += 1;
            }
        }
    }
    Ok(asked)
}

/// **The merged plan takes a row's token from the picks by the key (kept, `src[t]`)**: in each
/// serving plan one node of one unit is `coral/feed-word`, over the host's token and the picks. The
/// port of the picks names the kept outputs' group, -4, and in it the entry that the word `t` of
/// `src` says, the table under the last pointer of the feed's own launch. No other node reads one
/// of the two ports. How many plans it was found in.
pub fn reads_the_fed_token_by_its_key(p: &Plans) -> Result<usize, String> {
    let d = &p.deployment;
    let mut found = 0;
    for (q, plan) in d.plans.iter().enumerate() {
        if !matches!(p.plans[q].role, PlanRole::Serving(_)) {
            continue;
        }
        let mut nodes = vec![];
        for (u, unit) in plan.units.iter().enumerate() {
            let c = &d.contracts[unit.contract.0 as usize];
            let is = |n: &BodyNodeWire| d.policy.ops[n.op as usize].id == "coral/feed-word";
            nodes.extend(
                c.body
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| is(n))
                    .map(|(b, _)| (u, b)),
            );
        }
        let [(u, b)] = nodes[..] else {
            return Err(format!("plan {q}: the nodes {nodes:?}"));
        };
        let unit = &plan.units[u];
        let c = &d.contracts[unit.contract.0 as usize];
        let [OperandWire::Input(leaf), OperandWire::Input(fed)] = c.body[b].args[..] else {
            return Err(format!("plan {q}, unit {u}: {:?}", c.body[b].args));
        };
        let from = |x: &OperandWire| match x {
            OperandWire::Input(p) | OperandWire::Carry { init: p, .. } => Some(*p),
            OperandWire::Extended { init, .. } => Some(*init),
            OperandWire::Body(_) => None,
        };
        let others = c.body.iter().enumerate().filter(|(n, _)| *n != b);
        let mut others = others.flat_map(|(_, n)| &n.args).filter_map(from);
        if others.any(|p| p == leaf || p == fed) {
            return Err(format!(
                "plan {q}, unit {u}: another node reads one of the two ports"
            ));
        }
        let key = &unit.binding.inputs[fed as usize];
        let kept = key.group.words.is_empty()
            && key.group.linear.terms.is_empty()
            && key.group.linear.constant == -4;
        let origin = p.origins[unit.contract.0 as usize]
            .as_ref()
            .ok_or("no origin")?;
        let parts = origin.join.iter().flat_map(|j| &j.parts);
        let feeds: Vec<_> = parts
            .filter(|x| x.origin.name == "all_feeds_once")
            .collect();
        let [feed] = feeds[..] else {
            return Err(format!(
                "plan {q}, unit {u}: {} parts that feed",
                feeds.len()
            ));
        };
        let src = place(&feed.contract.events[0].launches[0].args[10]).ok_or("no place of src")?;
        let [(1, word)] = &key.index.words[..] else {
            return Err(format!("plan {q}, unit {u}: the entry is {:?}", key.index));
        };
        let of_row = word.index.terms == [(1, VarWire::Dim(0))]
            && u64::try_from(4 * word.index.constant).is_ok_and(|from| from == src.1);
        let plain = key.index.linear.constant == 0 && key.index.linear.terms.is_empty();
        if !kept || !plain || !of_row || word.buffer != src.0 {
            return Err(format!("plan {q}, unit {u}: {key:?}, and src at {src:?}"));
        }
        found += 1;
    }
    Ok(found)
}

/// Planted: the entry of the row before.
#[test]
fn the_fed_token_is_read_by_its_key() {
    if !Of::FED {
        return;
    }
    assert_eq!(reads_the_fed_token_by_its_key(&JOINED), Ok(CLASSES.len()));
    let mut lies = JOINED.clone_plans();
    let q = lies
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Serving(_)));
    let units = lies.deployment.plans[q.expect("a step")].units.iter_mut();
    let mut keys = units.flat_map(|u| &mut u.binding.inputs);
    let is = |k: &&mut TargetWire| k.group.linear.constant == -4 && k.group.words.is_empty();
    let key = keys.find(is).expect("the port of the picks");
    key.index.words[0].1.index.constant -= 1;
    let said = reads_the_fed_token_by_its_key(&lies).expect_err("the row before");
    println!("REFUSED {said}");
}

/// Every step of the target feeds, so each serving plan has one such launch, before its units are
/// merged and after. Planted: a pool of chip 2 in the place of the array beside the picks there.
#[test]
fn a_launch_takes_nothing_else_beside_the_picks() {
    if !Of::FED {
        return;
    }
    let steps = PLANS.plans.iter();
    let steps = steps
        .filter(|p| matches!(p.role, PlanRole::Serving(_)))
        .count();
    assert!(steps > 0);
    assert_eq!(takes_the_arrays_beside(&PLANS), Ok(steps));
    assert_eq!(takes_the_arrays_beside(&JOINED), Ok(steps));
    let mut lies = JOINED.clone_plans();
    let (q, _) = (lies.plans.iter().enumerate())
        .find(|(_, p)| matches!(p.role, PlanRole::Serving(_)))
        .expect("a step");
    let pool = lies.plans[q].homes.iter();
    let pool = pool.filter(|(rank, h, _)| *rank == 2 && matches!(h, Home::Pool(_)));
    let pool = pool.map(|(_, _, b)| *b).next().expect("a pool of chip 2");
    let c = lies.deployment.plans[q]
        .units
        .iter()
        .map(|u| u.contract.0 as usize);
    let feeds = |o: &UnitPartWire| o.origin.name == "all_feeds_once";
    let c = c
        .clone()
        .find(|c| {
            let join = lies.origins[*c].as_ref().and_then(|o| o.join.as_ref());
            join.is_some_and(|j| j.parts.iter().any(feeds))
        })
        .expect("a merged unit that feeds");
    let join = lies.origins[c].as_mut().and_then(|o| o.join.as_mut());
    let parts = &mut join.expect("its parts").parts;
    let part = parts.iter_mut().find(|x| feeds(x)).expect("the feed");
    let ArgWire::Ptr { buffer, .. } = &mut part.contract.events[0].launches[0].args[3] else {
        panic!("no pointer");
    };
    *buffer = pool;
    let said = takes_the_arrays_beside(&lies).expect_err("a pool beside the picks");
    println!("REFUSED {said}");
    assert!(
        said.contains("chip 2") && said.contains(&format!("{pool:?}")),
        "{said}"
    );
}

/// How far the target merges the units of its step of this size.
fn far(size: BatchBucketWire) -> Merging {
    Of::merging(&PlanRole::Serving(size))
}

/// The merged units of a step: one, or one a layer and the embedding with the first store.
fn merged_units(size: &BatchBucketWire) -> usize {
    match far(*size) {
        Merging::WholeStep => 1,
        _ => 33,
    }
}

/// The programs of a step: one, or the first, a layer's, and the last. Where a step has more rows
/// than requests the head stands behind it as a program of its own.
pub fn programs_of(size: &BatchBucketWire) -> usize {
    let head = usize::from(size.tokens > size.requests);
    match far(*size) {
        Merging::WholeStep => 1 + head,
        _ => 3 + head,
    }
}
