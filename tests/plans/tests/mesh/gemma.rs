//! **Gemma 3 27B, text alone, cut over eight chips that are one device**: the plan of the published
//! model, all 62 layers, with a store of pages for the layers that see the whole text and one for
//! those with a window. Asked are the cut and the stores: whether a start's check of the deployment
//! takes them in eight parts, what each chip has to hold, and what is said of plans in which two
//! things have each other's place.
use crate::planted::{joined, own, renamed, words_renamed, NOT_LEFT, NOT_THERE, READS_OTHER_PAGES};
use crate::plans::ClonePlans;
use coral_gemma3_tpu::{tpu_gemma3, PAGES, PARTS as RANKS, REQUESTS, STEP_SIZES};
use coral_kernel_tpu::catalog::faults_ranks_5376_fed;
use coral_kernel_tpu::programs::V6E;
use coral_kernel_tpu_declarations::{TpuKernels, V6e};
use coral_model_gemma3::graph::{gemma_ops, WHOLE_ANGLES, WINDOW_ANGLES};
use coral_plan_devices::declared::no_program;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::token_step::{ops, TokenModel};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::merge::Merging;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::Options;
use coral_test_plans::gemma3_27b::TWENTY_SEVEN_B;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::made_up::undeclared;
use coral_test_plans::read::checked;
use coral_test_plans::{config, moved};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// The one device of the plan.
const DEVICE: u64 = 1;
const EMBED: &str = "language_model.model.embed_tokens.weight";

static MODEL: LazyLock<TokenModel> = LazyLock::new(|| {
    let read = config(TWENTY_SEVEN_B).expect("a config");
    tpu_gemma3()
        .model
        .read(read)
        .unwrap_or_else(|e| panic!("{e:?}"))
});

/// The plans of the target `tpu-gemma3`, a unit an operator.
static PLANS: LazyLock<Plans> = LazyLock::new(|| {
    // Where a start puts them: its requests, its pages of both stores.
    let options = Options::default();
    let target = tpu_gemma3();
    let sizing = target.sizing(TWENTY_SEVEN_B.as_bytes(), &options, None);
    let sizing = sizing.unwrap_or_else(|e| panic!("no start: {e}"));
    let at = sizing.placement(PAGES[0], false);
    let at = at.unwrap_or_else(|e| panic!("no place: {e}"));
    assert_eq!(
        (&at.devices[..], at.slots),
        (&[DEVICE; RANKS][..], REQUESTS)
    );
    coral_gemma3_tpu::plans(&MODEL, &sizing.catalog, &at)
        .unwrap_or_else(|e| panic!("no plans: {e}"))
});

static CHECKED: LazyLock<DeploymentData> = LazyLock::new(|| checked(&PLANS.deployment));
static DATA: LazyLock<ModelData> = LazyLock::new(|| model_of(MODEL.reference.data.clone()));

/// What a start's check of a whole deployment says of `p`, the plan verifier and the mesh's table
/// of its kernels: `None`, or the rule and its words, and the whole refusal.
fn refused(p: &Plans) -> Option<(String, Refusal)> {
    let (d, origins) = (checked(&p.deployment), origins_of(p.origins.clone()));
    let why = verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&DATA, &d, &origins).err()?;
    let said = match &why {
        Refusal::Failed { rule, cause, .. } => format!("{rule:?}: {cause}"),
        other => format!("{other:?}"),
    };
    Some((said, why))
}

/// The serving plans, by their numbers.
fn serving() -> Vec<usize> {
    let all = PLANS.plans.iter().enumerate();
    all.filter(|(_, p)| matches!(p.role, PlanRole::Serving(_)))
        .map(|(q, _)| q)
        .collect()
}

fn load() -> usize {
    let all = &PLANS.plans;
    let at = all.iter().position(|p| p.role == PlanRole::Load);
    at.expect("a load plan")
}

/// The graph's node of the weight that the files name `name`.
fn weight(name: &str) -> u64 {
    let all = &MODEL.reference.data.weights;
    let of = all.iter().find(|w| w.tensors[0].name == name);
    of.unwrap_or_else(|| panic!("no weight {name}")).node.0
}

fn op_of(op: u64) -> &'static RegisteredSpecWire {
    &PLANS.deployment.policy.ops[op as usize]
}

/// The first unit of plan `q` whose contract computes `op` with words that `is` takes and reads
/// `node`, if one is asked for.
fn unit(q: usize, op: &str, is: impl Fn(&[u64]) -> bool, node: Option<u64>) -> usize {
    let d = &PLANS.deployment;
    let mut units = d.plans[q].units.iter();
    let at = units.position(|u| {
        let c = &d.contracts[u.contract.0 as usize];
        let computes = |b: &BodyNodeWire| {
            let of = op_of(b.op);
            of.id == op && is(&of.attributes)
        };
        let reads = |n: u64| u.binding.inputs.iter().any(|t| t.node.base.0 == n);
        c.body.iter().any(computes) && node.is_none_or(reads)
    });
    at.unwrap_or_else(|| panic!("no unit of {op}"))
}

/// Rank `rank`'s buffer of `home` in plan `q`.
fn buffer(q: usize, rank: usize, home: &Home) -> BufferIxWire {
    let mut all = PLANS.plans[q].homes.iter();
    let of = all.find(|(r, h, _)| *r == rank as u64 && h == home);
    of.unwrap_or_else(|| panic!("rank {rank} has no {home:?}"))
        .2
}

/// The table `name` of plan `q`, which all ranks have once.
fn table(q: usize, name: &str) -> BufferIxWire {
    buffer(q, 0, &Home::Shared(name.into()))
}

/// Rank `rank`'s buffer of the weight `name`, whole or its part.
fn weight_of(q: usize, rank: usize, name: &str) -> BufferIxWire {
    let node = weight(name);
    let on_device = |b: &BufferIxWire| {
        let f = &PLANS.deployment.plans[q].frame;
        f.allocs[f.buffers[b.0 as usize].alloc as usize].device == DEVICE
    };
    let mut all = PLANS.plans[q].homes.iter();
    let of = all.find(|(r, h, b)| {
        *r == rank as u64 && matches!(h, Home::Value(n, _) if *n == node) && on_device(b)
    });
    of.unwrap_or_else(|| panic!("rank {rank} has no {name}")).2
}

/// **A start takes the plans of all 62 layers in eight parts**, every step size, the load and the
/// updates of both tables, each kernel by the name that the mesh's table declares.
#[test]
fn the_plan_verifier_takes_the_plan_in_eight_parts() {
    let faults = faults_ranks_5376_fed::<{ PAGES[0] as usize }, { PAGES[1] as usize }>(STEP_SIZES);
    assert_eq!(faults, Vec::<String>::new());
    let named = PLANS.plans.iter().map(|p| format!("{:?}", p.role));
    let named: Vec<_> = named.collect();
    let mut kernels: BTreeMap<&str, usize> = BTreeMap::new();
    for o in PLANS.origins.iter().flatten() {
        *kernels.entry(&o.name).or_default() += 1;
    }
    let said = refused(&PLANS);
    let count = named.len();
    eprintln!("GEMMA {count} plans {named:?}, contracts {kernels:?}: {said:?}");
    let part = |p: &PlanWire| p.captured.is_none();
    assert!(PLANS.deployment.plans.iter().all(part));
    assert_eq!(said, None);
}

/// **It takes the merged plans too**: each step is one program, or the layers and the head where a
/// table names the rows that give a token, and the mesh's table has each program. Planted: one unit
/// of the last plan launches another text, and the second half of a start's check, that of the
/// declarations, refuses it. That half is asked of this unit alone: the first half reads no text.
#[test]
fn the_plan_verifier_takes_the_merged_plans() {
    let mut p = joined(PLANS.clone_plans(), (V6E, |_| Merging::WholeStep));
    let joins = |p: &Plans, u: &UnitWire| {
        let origin = p.origins[u.contract.0 as usize].as_ref();
        origin.is_some_and(|o| o.join.is_some())
    };
    // The rest are the host's: tables brought, words read.
    let on_chips = |d: &DeploymentWire, u: &UnitWire| {
        let events = &d.contracts[u.contract.0 as usize].events;
        events.iter().flat_map(|e| &e.launches).any(|l| {
            let kind = &d.devices[l.device as usize].kind;
            l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
        })
    };
    let mut programs = vec![];
    for q in serving() {
        let PlanRole::Serving(size) = &p.plans[q].role else {
            panic!("plan {q} serves")
        };
        let units = &p.deployment.plans[q].units;
        let merged = units.iter().filter(|u| joins(&p, u)).count();
        let run = units.iter().filter(|u| on_chips(&p.deployment, u)).count();
        let was = PLANS.deployment.plans[q].units.len();
        eprintln!(
            "MERGED {size:?}: {was} units, now {}, {run} programs on the chips, {merged} units merged",
            units.len()
        );
        programs.push((size.requests == size.tokens, run));
    }
    let said = refused(&p);
    eprintln!("MERGED {} plans: {said:?}", p.plans.len());
    assert!(said.is_none(), "{said:?}");
    let last = serving().into_iter().last().expect("a plan that serves");
    let mut merged = p.deployment.plans[last].units.iter();
    let unit = merged
        .find(|u| joins(&p, u))
        .expect("a merged unit")
        .clone();
    let of = unit.contract.0 as usize;
    let all: Vec<Vec<UnitWire>> = (p.deployment.plans.iter_mut())
        .map(|q| std::mem::take(&mut q.units))
        .collect();
    p.deployment.plans[last].units.push(unit);
    let says = |p: &Plans| {
        undeclared::<LmLibrary<TpuKernels<V6e>>>(&checked(&p.deployment), p.origins.clone())
    };
    let right = says(&p);
    p.deployment.contracts[of].events[0].launches[0].digest[0] ^= 1;
    let other = says(&p);
    eprintln!("MERGED unit of plan {last}: {right:?}, with another text: {other:?}");
    assert_eq!((right, other), (None, Some(no_program())));
    p.deployment.contracts[of].events[0].launches[0].digest[0] ^= 1;
    for (plan, units) in p.deployment.plans.iter_mut().zip(all) {
        plan.units = units;
    }
    // Each size with the sampler and with its greedy twin.
    assert_eq!(programs.len(), 2 * STEP_SIZES.len());
    for (each_answers, run) in programs {
        assert_eq!(run, if each_answers { 1 } else { 2 });
    }
    for q in 0..p.deployment.plans.len() {
        let mut units = std::mem::take(&mut p.deployment.plans[q].units);
        units.retain(|u| !joins(&p, u));
        p.deployment.plans[q].units = units;
    }
    assert_eq!(says(&p), None, "without the merged units");
}

/// **The embedding is cut by its rows and the parts are added**, and the head reads the very array
/// that the look-up reads, on each rank.
#[test]
fn the_embedding_is_cut_by_rows_and_the_head_reads_the_same_array() {
    let node = weight(EMBED);
    for q in serving() {
        let d = &PLANS.deployment;
        let looks = unit(q, ops::LOOKUP_ROWS, |_| true, Some(node));
        let body = |u: usize| &d.contracts[d.plans[q].units[u].contract.0 as usize].body;
        let words: Vec<_> = body(looks)
            .iter()
            .map(|b| (&op_of(b.op).id[..], op_of(b.op).attributes.clone()))
            .collect();
        let mut right: Vec<_> = (0..RANKS as u64)
            .map(|r| (ops::LOOKUP_ROWS, vec![1, 32_776, 5_376, r * 32_776]))
            .collect();
        right.push((ops::ADD, vec![5_376, 8, 0]));
        assert_eq!(words, right);
        let head = unit(q, ops::MATMUL, |w| w[1] == 32_776, Some(node));
        let reads = |u: usize| -> Vec<(u64, u64)> {
            let unit = &d.plans[q].units[u];
            let ports = d.contracts[unit.contract.0 as usize].inputs.iter();
            let named = ports.zip(&unit.binding.inputs);
            named
                .filter(|(_, t)| t.node.base.0 == node)
                .map(|(p, t)| (t.node.sub, p.view.cells[0].buffer.0))
                .collect()
        };
        let (a, b) = (reads(looks), reads(head));
        eprintln!("EMBED plan {q}: look-up {a:?}, head {b:?}");
        let arrays: BTreeSet<_> = a.iter().map(|x| x.1).collect();
        assert_eq!((a.len(), arrays.len()), (RANKS, RANKS));
        assert_eq!(a, b);
    }
}

/// The bytes of buffer `b` at the largest parameters.
fn bytes(f: &FrameWire, b: BufferIxWire) -> u64 {
    let of = &f.buffers[b.0 as usize];
    let tiles = f.allocs[of.alloc as usize].tiles.iter();
    let tile = |t: &LinearWire| {
        let terms = t.terms.iter().map(|(k, v)| match v {
            VarWire::Param(p) => k * f.params[p.0 as usize].1,
            other => panic!("a size by {other:?}"),
        });
        t.constant + terms.sum::<i64>()
    };
    let own = tiles.skip(of.first as usize).take(of.count as usize);
    own.map(tile).sum::<i64>() as u64
}

/// What rank `rank` holds on the device in plan `q`, by kind, each buffer once.
fn held(q: usize, rank: usize) -> BTreeMap<&'static str, (usize, u64)> {
    let f = &PLANS.deployment.plans[q].frame;
    let weights: BTreeSet<u64> = MODEL
        .reference
        .data
        .weights
        .iter()
        .map(|w| w.node.0)
        .collect();
    let mut seen = BTreeSet::new();
    let mut all: BTreeMap<_, (usize, u64)> = BTreeMap::new();
    for (r, home, b) in &PLANS.plans[q].homes {
        let on = f.allocs[f.buffers[b.0 as usize].alloc as usize].device;
        if *r != rank as u64 || on != DEVICE || !seen.insert(*b) {
            continue;
        }
        let kind = match home {
            Home::Value(n, 0) if weights.contains(n) => "weights, whole",
            Home::Value(n, _) if weights.contains(n) => "weights, a part",
            Home::Pool(region) => match MODEL.regions[*region as usize].store {
                0 => "pages, whole text",
                _ => "pages, window",
            },
            Home::Shared(name) if name.starts_with("table") => "tables of pages",
            Home::Value(..) => "values of a step",
            _ => "other arrays of a step",
        };
        let of = all.entry(kind).or_default();
        *of = (of.0 + 1, of.1 + bytes(f, *b));
    }
    all
}

/// **What each chip holds and what a step does**, counted from the plan that the verifier takes.
#[test]
fn what_a_chip_holds_and_what_a_step_does() {
    let d = &PLANS.deployment;
    let tables = MODEL.reference.data.weights.iter().map(|w| &w.tensors[0]);
    let products = tables.filter(|t| t.shape.len() == 2 && !t.name.starts_with("rope."));
    let cut: u64 = products.map(|t| t.shape.iter().product::<u64>()).sum();
    for q in serving() {
        let role = &PLANS.plans[q].role;
        for rank in 0..RANKS {
            let held = held(q, rank);
            if rank < 2 {
                eprintln!("HELD {role:?} rank {rank}: {held:?}");
            }
            // Every product, and the embedding once, in eight parts of 16-bit numbers.
            assert_eq!(held["weights, a part"].1, cut * 2 / 8, "rank {rank}");
            assert_eq!(held["pages, whole text"], (10, 10 * PAGES[0] * 131_072));
            assert_eq!(held["pages, window"], (52, 52 * PAGES[1] * 131_072));
        }
        let plan = &d.plans[q];
        let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
        let mut units: BTreeMap<String, usize> = BTreeMap::new();
        for u in &plan.units {
            let c = &d.contracts[u.contract.0 as usize];
            let ids: BTreeSet<_> = c.body.iter().map(|b| &op_of(b.op).id[..]).collect();
            let stored = if c.outputs.is_empty() {
                "reads"
            } else {
                "copies or keeps"
            };
            let name = match ids.len() {
                0 => stored.to_string(),
                _ => format!("{ids:?}"),
            };
            *units.entry(name).or_default() += 1;
            for n in &u.binding.body_nodes {
                let kind = match (&d.cert[n.base.0 as usize], n.sub) {
                    (RewriteWire::Partition { .. }, 0) => "a join of parts",
                    (RewriteWire::Partition { .. }, _) => "a part",
                    (RewriteWire::Replicate { copies, .. }, _) if *copies as usize == RANKS => {
                        "a copy, one of eight"
                    }
                    (RewriteWire::Replicate { .. }, _) => "a copy, one of another number",
                    _ => "once",
                };
                *kinds.entry(kind.into()).or_default() += 1;
            }
        }
        let nodes: usize = kinds.values().sum();
        eprintln!("STEP {role:?}: {} units {units:?}", plan.units.len());
        eprintln!("STEP {role:?}: {nodes} nodes {kinds:?}");
    }
    let computed = MODEL.graph.computed().len();
    eprintln!(
        "GRAPH {} nodes, {computed} computed",
        MODEL.graph.nodes.len()
    );
}

type Pairs = Vec<(BufferIxWire, BufferIxWire)>;

/// **`p` with the buffers of each pair in each other's place in the units `of` of plan `q`**: in
/// all that these units say, their declarations too, and where `said` is true in what the plan
/// leaves. The plan's hints and the sources of its integer facts are found anew, as a planner would
/// that means the fault: a stale one would be refused, and not the fault.
fn exchange(p: &mut Plans, (q, of): (usize, Vec<usize>), pairs: &Pairs, said: bool) {
    let to = |b: BufferIxWire| {
        let one = pairs.iter().find(|(x, y)| *x == b || *y == b);
        one.map_or(b, |(x, y)| if *x == b { *y } else { *x })
    };
    for u in of {
        let c = own(p, q, u);
        renamed(c, &to);
        words_renamed(c, &to);
        let asked: Vec<_> = c.events.iter().map(|e| e.int_pre.clone()).collect();
        let origin = p.origins.last_mut().expect("the unit's own");
        for x in origin.iter_mut().flat_map(|o| &mut o.places) {
            x.buffer = to(x.buffer);
        }
        let plan = &mut p.deployment.plans[q];
        for (facts, event) in asked.iter().zip(&mut plan.units[u].int_srcs) {
            for (fact, src) in facts.iter().zip(&mut event.srcs) {
                if let Some(at) = plan.entry.iter().position(|e| e == fact) {
                    *src = SrcWire::Entry(at as u64);
                }
            }
        }
    }
    let d = &mut p.deployment;
    for fact in d.plans[q].exit.iter_mut().filter(|_| said) {
        if let AssertWire::Stores { view, .. } = fact {
            let cells = view.cells.iter_mut().chain(&mut view.write_units);
            cells.for_each(|c| c.buffer = to(c.buffer));
        }
    }
    d.plans[q].hints = pieces(&d.plans[q], &d.contracts);
}

/// The units of plan `q` that name one of the buffers of `pairs`.
fn naming(q: usize, pairs: &Pairs) -> Vec<usize> {
    let d = &*CHECKED;
    let names = |u: &usize| {
        let c = &d.contracts[d.plans[q].units[*u].contract.0 as usize];
        let named = moved::buffers_of(c);
        let mut all = pairs.iter().flat_map(|(a, b)| [a.0, b.0]);
        all.any(|b| named.contains(&b))
    };
    (0..d.plans[q].units.len()).filter(names).collect()
}

const Q: &str = "language_model.model.layers.3.self_attn.q_proj.weight";
/// The table of the other store has no fact that says what the unit asks of its own.
const NO_SUCH_FACT: &str = "ReachingDefs: the fact's entry source is not this fact";

/// What a fault is, why it has to be refused, the plan and its units, what they exchange, and
/// whether the plan says that it leaves it so.
type Fault = (&'static str, &'static str, (usize, Vec<usize>), Pairs, bool);

/// **Planted**: a wrong cut of a weight, a layer with a window at the other store, the two tables
/// of angles exchanged. Each is refused, and for its own reason; the right plans are not.
#[test]
fn what_is_exchanged_is_refused() {
    let (q, l) = (serving()[0], load());
    let every = |of: &dyn Fn(usize) -> (BufferIxWire, BufferIxWire)| -> Pairs {
        (0..RANKS).map(of).collect()
    };
    let attends = unit(q, gemma_ops::ATTENTION_SCALED, |w| w[5] > 0, None);
    let pools = |rank| {
        // Layer 0 has a window, layer 5 is the first that sees the whole text.
        let of = |region| buffer(q, rank, &Home::Pool(region));
        (of(0), of(5))
    };
    let tables: Vec<_> = PLANS.stores.iter().map(|s| table(q, &s.table)).collect();
    let [first, second] = tables[..] else {
        panic!("two stores: {:?}", PLANS.stores)
    };
    let slices = vec![(weight_of(q, 2, Q), weight_of(q, 3, Q))];
    let angles = |rank| {
        let of = |name| weight_of(q, rank, name);
        (of(WINDOW_ANGLES), of(WHOLE_ANGLES))
    };
    let turns = unit(q, ops::LOOKUP, |_| true, Some(weight(WINDOW_ANGLES)));
    let product = unit(q, ops::MATMUL, |_| true, Some(weight(Q)));
    let (all_angles, mut other_store) = (every(&angles), every(&pools));
    other_store.push((first, second));
    let brings = |pairs: &Pairs| (l, naming(l, pairs));
    let (slices_come, angles_come) = (brings(&slices), brings(&all_angles));
    let faults: [Fault; 10] = [
        (
            "a product reads two ranks' slices exchanged",
            NOT_THERE,
            (q, vec![product]),
            slices.clone(),
            false,
        ),
        (
            "the load brings two ranks' slices exchanged",
            NOT_THERE,
            slices_come.clone(),
            slices.clone(),
            false,
        ),
        (
            "the load brings two ranks' slices exchanged, and says so",
            NOT_LEFT,
            slices_come,
            slices,
            true,
        ),
        (
            "a window layer finds its pages by the other store's table",
            NO_SUCH_FACT,
            (q, vec![attends]),
            vec![(first, second)],
            false,
        ),
        (
            "a window layer reads the pool of a layer that sees the whole text, on one rank",
            READS_OTHER_PAGES,
            (q, vec![attends]),
            vec![pools(2)],
            false,
        ),
        (
            "a window layer reads the pools and the table of the other store, on every rank",
            NO_SUCH_FACT,
            (q, vec![attends]),
            other_store,
            false,
        ),
        (
            "a layer turns by the other table of angles, on one rank",
            NOT_THERE,
            (q, vec![turns]),
            vec![angles(2)],
            false,
        ),
        (
            "a layer turns by the other table of angles, on every rank",
            NOT_THERE,
            (q, vec![turns]),
            all_angles.clone(),
            false,
        ),
        (
            "the load brings the two tables of angles exchanged",
            NOT_THERE,
            angles_come.clone(),
            all_angles.clone(),
            false,
        ),
        (
            "the load brings the two tables of angles exchanged, and says so",
            NOT_LEFT,
            angles_come,
            all_angles,
            true,
        ),
    ];
    assert_eq!(refused(&PLANS), None, "the right plans");
    let missed_of = |some: &[Fault]| -> Vec<&'static str> {
        let misses = |(what, why, at, pairs, said): &&Fault| {
            let mut wrong = PLANS.clone_plans();
            exchange(&mut wrong, at.clone(), pairs, *said);
            let found = refused(&wrong);
            eprintln!("PLANTED {what}: {found:?}");
            found.is_none_or(|(cause, _)| cause != *why)
        };
        some.iter().filter(misses).map(|f| f.0).collect()
    };
    // Four at a time: no case asks anything of another.
    let missed: Vec<&str> = std::thread::scope(|s| {
        let missed_of = &missed_of;
        let hands: Vec<_> = faults
            .chunks(3)
            .map(|c| s.spawn(move || missed_of(c)))
            .collect();
        let done = hands.into_iter().map(|h| h.join().expect("a hand"));
        done.flatten().collect()
    });
    let (right, all) = (faults.len() - missed.len(), faults.len());
    eprintln!("PLANTED {right} of {all} refused, each for its own reason");
    assert_eq!(missed, Vec::<&str>::new());
}

/// **What the check of the plans cannot see**: two ranks' slices exchanged in every plan alike, in
/// the load and in all that reads them. Each rank's product then reads its own slice, which lies on
/// the chip of the other: to the plan verifier the mesh is one device. The backend holds an array
/// to its chip as it fits a program to a plan, once there are programs.
#[test]
fn a_slice_on_another_ranks_chip_is_no_fault_of_the_plan() {
    let q = serving()[0];
    let [a, b] = [2, 3].map(|rank| BufferIx(weight_of(q, rank, Q).0));
    let to = moved::exchanged(a, b);
    let d = moved::every_unit(&CHECKED, &to);
    let origins = PLANS.origins.iter();
    let origins = origins.map(|o| o.as_ref().map(|o| moved::origin(o, &to)));
    let origins = origins_of(origins.collect());
    let said = verify_deployment::<LmLibrary<TpuKernels<V6e>>>(&DATA, &d, &origins).err();
    eprintln!("PLANTED two ranks' slices exchanged in all plans alike: {said:?}");
    assert_eq!(said, None);
}

/// **What the load brings to each chip**: of every tensor the part that each rank has, by the
/// operator that cuts it (`coral/slice`: rows, columns, the first column of the part, its columns),
/// and the device's buffer. The eight parts of a tensor that is cut are side by side the whole, and
/// the other tensors are whole on each. With `OUT` set to a folder the list goes to
/// `gemma-load.tsv` there, for whoever lays the weights without a server.
#[test]
fn the_parts_of_a_tensor_are_the_whole() {
    let (q, l) = (serving()[0], load());
    let mut list =
        String::from("tensor\tshape\tdtype\trank\trows\tcolumns\tfirst\tcount\tbuffer\n");
    let (mut cut, mut whole) = (0, 0);
    for w in &MODEL.reference.data.weights {
        let t = &w.tensors[0];
        let all: u64 = t.shape.iter().product();
        let mut covered = 0;
        let mut subs = BTreeSet::new();
        for rank in 0..RANKS {
            let homes = PLANS.plans[l].homes.iter().filter(|(r, h, b)| {
                let of = matches!(h, Home::Value(n, _) if *n == w.node.0);
                of && *r == rank as u64 && *b == weight_of(q, rank, &t.name)
            });
            let [(_, Home::Value(_, sub), b)] = homes.collect::<Vec<_>>()[..] else {
                panic!("{}: rank {rank} has no one part", t.name)
            };
            subs.insert(*sub);
            let [rows, columns, first, count] = match sub.checked_sub(1) {
                None => [1, all, 0, all],
                Some(op) => {
                    let op = op_of(op);
                    assert_eq!(op.id, "coral/slice", "{}", t.name);
                    op.attributes[..].try_into().expect("four words")
                }
            };
            assert_eq!(rows * columns, all, "{}", t.name);
            // One part follows the other in the ranks' order.
            let starts = if *sub == 0 { 0 } else { covered / rows };
            assert_eq!(first, starts, "{}", t.name);
            covered += rows * count;
            let size = bytes(&PLANS.deployment.plans[l].frame, *b);
            assert_eq!(size, rows * count * 2, "{}", t.name);
            list += &format!(
                "{}\t{:?}\t{}\t{rank}\t{rows}\t{columns}\t{first}\t{count}\t{}\n",
                t.name, t.shape, w.dtype, b.0
            );
        }
        let is_cut = !subs.contains(&0);
        let times = if is_cut { 1 } else { RANKS as u64 };
        assert_eq!(covered, times * all, "{}", t.name);
        *(if is_cut { &mut cut } else { &mut whole }) += 1;
    }
    let tensors = MODEL.reference.data.weights.len();
    eprintln!("LOAD {tensors} tensors: {cut} cut in eight, {whole} whole on each chip");
    // q, k, v, o, gate, up and down of each layer, and the embedding.
    assert_eq!((cut, cut + whole), (7 * 62 + 1, tensors));
    if let Some(folder) = std::env::var_os("OUT").map(std::path::PathBuf::from) {
        std::fs::write(folder.join("gemma-load.tsv"), &list).expect("a file");
    }
}
