//! **DeepSeek-V4 over eight chips, as its claimed form will have it, asked before a contract is
//! there**: which of the model's cuts have a law that takes eight parts, and what the three stores
//! of pages hold. No kernel, no plan.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek4_h100::LINES as OF_THE_H100S_KERNELS;
use coral_deepseek4_tpu::{whole_for_a_choice, LINES, MODEL, PAGES};
use coral_model_deepseek4::cards::lines_of_chips;
use coral_plan_schema::halves::DeviceOpSplit;
use coral_graph_ir::plugin::law::LawSpec;
use coral_model_deepseek4::graph::own;
use coral_plan_schema::data::{OpListWire, PartUseWire};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire, KernelCatalogWire, PartNeedWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::select::{SelectError, Uncovered};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, TokenFamily, TokenModel};
use coral_planner_lm::plan::halves::{
    split_on_one_device, uncovered, Parallelism, Split, CONCAT, SECTION_SLICE, SLICE,
};
use coral_planner_lm::walk::{order, Item};
use coral_rewrite_deepseek4::lists::{V4MeshHeld, V4MeshOperators, V4MeshSplit};
use coral_rewrite_quant::experts_and_product::PartitionExpertsAndProduct;
use coral_test_plans::config;
use coral_test_plans::read::{checked, nothing};
use coral_test_plans::v4_slice::{cut, SliceForm};
use std::collections::{BTreeMap, BTreeSet};

const CHIPS: u64 = 8;
/// The published configuration.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");
/// The positions of a page, one number for all stores: a block of 128 is one entry.
const PAGE: u64 = 128;
/// Requests at one time, and the most rows of a step.
const REQUESTS: u64 = 32;
const ROWS: u64 = 1_024;

fn model() -> TokenModel {
    MODEL
        .read(config(FLASH).expect("JSON"))
        .unwrap_or_else(|e| panic!("{e:?}"))
}

/// The split of `g` over the chips, as a plan has it.
fn on_the_chips(g: &mut ModelGraph) -> Split {
    let whole = whole_for_a_choice(g).into_iter().collect();
    split_on_one_device(g, LINES, &whole, CHIPS).unwrap_or_else(|e| panic!("no split: {e:?}"))
}

/// What the law `id` of the library says of the row `u` over the operators of `g`.
fn judged(g: &ModelGraph, id: &str, u: &PartUseWire) -> Result<(), &'static str> {
    let mut d = nothing();
    d.policy.ops = g.registered_specs();
    d.reference_graph.parts = vec![u.clone()];
    let d = checked(&d);
    let (ops, row) = (&d.policy.ops, &d.reference_graph.parts[0]);
    match id {
        "coral/partition-deepseek4" => {
            <V4MeshSplit as LawSpec<V4MeshOperators>>::check_part(ops, &[], row)
        }
        "coral/partition-experts-and-product" => {
            <PartitionExpertsAndProduct<V4MeshHeld> as LawSpec<V4MeshOperators>>::check_part(
                ops,
                &[],
                row,
            )
        }
        _ => Err("the library has no such law"),
    }
}

/// **Every operator that the model's lines cut has a law that takes eight parts of it**, and that
/// refuses it with two chips' runs of an input exchanged.
#[test]
fn each_cut_has_a_law_for_eight_parts() {
    let m = model();
    let mut g = m.graph.clone();
    let s = on_the_chips(&mut g);
    let (mut said, mut refused) = (BTreeMap::<String, usize>::new(), vec![]);
    for (u, law) in s.parts.iter().zip(&s.laws) {
        let op = &g.ops[u.op as usize];
        let answer = judged(&g, &law.id, u);
        let line = format!("{} {:?} by {}: {answer:?}", op.id, u.axis, law.id);
        *said.entry(line.clone()).or_default() += 1;
        if answer.is_err() {
            refused.push((line, op.attributes.clone()));
            continue;
        }
        for i in (0..u.in_slices.len()).filter(|i| u.in_slices[*i].is_some()) {
            let mut wrong = u.clone();
            wrong.in_slices[i].as_mut().expect("cut").ops.swap(1, 6);
            assert!(judged(&g, &law.id, &wrong).is_err(), "{line}: input {i}");
        }
    }
    said.iter()
        .for_each(|(line, n)| println!("LAW {n} x {line}"));
    println!("SHARED {:?}", s.shared.len());
    assert_eq!(refused, []);
}

/// **Each chip has an eighth of EACH half of the raw rows, and makes an eighth of an entry**: the
/// operators by which the product, the table of places, the sum and the entry are cut, with V4's
/// own numbers. All four name one cut of a row, so that a part reads the parts before it as they
/// are.
#[test]
fn the_raw_rows_are_cut_by_eighths_of_each_half() {
    let m = model();
    let mut g = m.graph.clone();
    let s = on_the_chips(&mut g);
    let op = |at: u64| {
        (
            g.ops[at as usize].id.as_str(),
            &g.ops[at as usize].attributes,
        )
    };
    let mut seen: BTreeMap<(String, Vec<u64>), usize> = BTreeMap::new();
    for (n, _) in &s.nodes {
        let node = &g.nodes[n.0 as usize];
        *seen
            .entry((op(node.op as u64).0.into(), op(node.op as u64).1.clone()))
            .or_default() += 1;
    }
    let mut kinds = BTreeMap::<&str, usize>::new();
    for (u, law) in s.parts.iter().zip(&s.laws) {
        let (id, words) = op(u.op);
        let out = u.out_slices.as_ref().map(|o| op(o.ops[1]));
        let by_sections = out.is_some_and(|(id, _)| id == SECTION_SLICE);
        if !by_sections && id != own::BLOCK_ENTRY {
            continue;
        }
        *kinds.entry(id).or_default() += 1;
        let of = seen.get(&(id.to_string(), words.clone()));
        println!(
            "CUT {id} {words:?}, {of:?} nodes, {:?} of {}, by {}",
            u.axis, u.extent, law.id
        );
        println!(
            "CUT   a part {:?}, joined by {:?}",
            op(u.ops[1]),
            op(u.combine)
        );
        for (i, x) in u.in_slices.iter().enumerate() {
            let cut = x.as_ref().map(|x| op(x.ops[1]));
            println!("CUT   input {i} of chip 1: {cut:?}");
        }
        println!("CUT   its result on chip 1: {out:?}");
        // The row's halves, one or two, and chip 1's run of each.
        let halves = |width: u64, rows: u64, each: u64| {
            let half = if width == 512 { 1 } else { 2 };
            let (w, run) = (each * width / half, each * width / half / CHIPS);
            let mut words = vec![rows, each * width];
            (0..half).for_each(|_| words.extend([w, run, run]));
            words
        };
        let same = |x: Option<&OpListWire>, words: Vec<u64>| {
            let (id, of) = op(x.expect("cut").ops[1]);
            assert_eq!((id, of), (SECTION_SLICE, &words));
        };
        let (out, ins) = (u.out_slices.as_ref(), &u.in_slices);
        match id {
            ops::MATMUL => {
                let (width, inner) = (words[1], words[2]);
                assert_eq!(op(u.ops[1]).1[1], width / CHIPS);
                assert!(ins[0].is_none());
                same(ins[1].as_ref(), halves(width, 1, inner));
                same(out, halves(width, 1, 1));
            }
            own::LOOKUP_IN_BLOCK => {
                let (block, width) = (words[0], words[1]);
                assert_eq!(*op(u.ops[1]).1, [block, width / CHIPS]);
                assert!(ins[0].is_none());
                same(ins[1].as_ref(), halves(width, block, 1));
                same(out, halves(width, 1, 1));
            }
            ops::ADD => {
                assert_eq!(op(u.ops[1]).1[0], words[0] / CHIPS);
                ins.iter()
                    .for_each(|x| same(x.as_ref(), halves(words[0], 1, 1)));
                same(out, halves(words[0], 1, 1));
            }
            own::BLOCK_ENTRY => {
                let (before, width) = (words[1], words[2]);
                assert_eq!(op(u.ops[1]).1[2], width / CHIPS);
                let run = [width, width / CHIPS, width / CHIPS];
                let row = [
                    vec![1, (1 + before) * width],
                    run.repeat(1 + before as usize),
                ]
                .concat();
                ins.iter().for_each(|x| same(x.as_ref(), row.clone()));
                assert_eq!(
                    op(out.expect("cut").ops[1]),
                    (SLICE, &vec![1, width, width / CHIPS, width / CHIPS])
                );
                assert_eq!(op(u.combine).0, CONCAT);
            }
            other => panic!("{other} is cut inside its row"),
        }
    }
    // The rows of blocks of 4, of the index and of blocks of 128, and no other.
    let four = [
        ops::ADD,
        own::BLOCK_ENTRY,
        own::LOOKUP_IN_BLOCK,
        ops::MATMUL,
    ];
    assert_eq!(kinds, four.map(|id| (id, 3)).into());
    // Nothing that is kept of them lies whole on a chip.
    let whole = s
        .whole
        .iter()
        .map(|n| g.ops[g.nodes[n.0 as usize].op].id.as_str());
    let whole: BTreeSet<&str> = whole.collect();
    println!("KEPT WHOLE {whole:?}");
    assert!(four.iter().all(|id| !whole.contains(id)), "{whole:?}");
}

/// **The three stores, one page length for all**: the entries, of which every page stays; the
/// window's rows with the raw rows of blocks of 128; and the raw rows of blocks of 4. The last two
/// give their pages back behind 128 steps.
#[test]
fn three_stores_and_what_a_page_of_each_costs() {
    let m = model();
    let back: Vec<_> = m.stores.iter().map(|s| s.steps_read).collect();
    assert_eq!(back, [None, Some(128), Some(128)]);
    // The farthest that a step reads in each store.
    let mut far: BTreeMap<u64, BTreeMap<String, usize>> = BTreeMap::new();
    for n in &m.graph.nodes {
        for (s, reach) in &n.inputs {
            let region = m.region_of[s.0 as usize].filter(|_| *reach != Reach::Now);
            if let Some(r) = region {
                let store = m.regions[r as usize].store;
                *far.entry(store)
                    .or_default()
                    .entry(format!("{reach:?}"))
                    .or_default() += 1;
            }
        }
    }
    let of = |store: u64| -> (usize, u64) {
        let all = m.regions.iter().filter(|r| r.store == store);
        (all.clone().count(), all.map(|r| r.cell_bytes).sum())
    };
    // What a running request lists of a store with a window: the pages of the last 128 steps and
    // one for its next step; and beside all requests the pages of the rows of one step.
    let listed = 128_u64.div_ceil(PAGE) + 1;
    let pages = REQUESTS * listed + ROWS / PAGE;
    for (store, reads) in &far {
        let (regions, bytes) = of(*store);
        println!(
            "STORE {store}: {regions} buffers, {bytes} bytes a token, {} a page; read by {reads:?}",
            bytes * PAGE
        );
    }
    let (entries, windows) = (of(0).1, of(1).1 + of(2).1);
    println!(
        "WINDOWS: {pages} pages a store, {} bytes; a page more or less a request: {}",
        pages * PAGE * windows,
        REQUESTS * PAGE * windows
    );
    println!("ENTRIES of 819,200 tokens: {} bytes", 819_200 * entries);
    assert_eq!(far.len(), 3);
}

/// What the plan builder finds no kernel for over eight chips that are one device, from the empty
/// catalog of [`asked_of`]: every need of a step, of the step's size.
fn asked(
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Vec<(BatchBucketWire, Uncovered)> {
    asked_by(LINES, m, catalog, at)
}

/// The same where the chips share the model by `lines`.
fn asked_by(
    lines: &[DeviceOpSplit],
    m: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Vec<(BatchBucketWire, Uncovered)> {
    let whole = whole_for_a_choice(&m.graph);
    let on = Parallelism::of(&[CHIPS as usize], lines)
        .on_whole_arrays()
        .on_one_device(&whole, &[]);
    let lacking = uncovered(m, &on, catalog, at).unwrap_or_else(|e| panic!("no walk: {e:?}"));
    let need = |(size, why)| match why {
        SelectError::Uncovered(u) => (size, *u),
        other => panic!("{other:?}"),
    };
    lacking.into_iter().map(need).collect()
}

/// A model with a layer of each kind, a catalog with no kernel at both step sizes, and eight chips
/// that are one device.
fn asked_of() -> (
    TokenModel,
    KernelCatalogWire,
    Placement,
    [BatchBucketWire; 2],
) {
    let text = cut(SliceForm::AsStored).expect("the published file");
    let m = MODEL
        .read(config(&text).expect("JSON"))
        .unwrap_or_else(|e| panic!("{e:?}"));
    let sizes = [32, ROWS].map(|tokens| BatchBucketWire {
        requests: REQUESTS,
        tokens,
    });
    let catalog = KernelCatalogWire {
        entries: vec![],
        weight_relayouts: vec![],
        images: vec![],
        batch_buckets: vec![BatchBucketListWire {
            devices: CHIPS,
            buckets: sizes.to_vec(),
        }],
    };
    let at = Placement {
        device_kind: "tpu:v6e:8".into(),
        backend: "tpu:v6e".into(),
        devices: vec![1; CHIPS as usize],
        rows_per_page: PAGE,
        pages: PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    (m, catalog, at, sizes)
}

/// The chip that computes node `n` alone: the one that the node names as its part, or whose values
/// it puts together.
fn own_chip(g: &ModelGraph, n: u64) -> Option<u64> {
    let node = &g.nodes[n as usize];
    let op = &g.ops[node.op];
    match op.id.as_str() {
        own::BLOCK_SCORES => Some(op.attributes[own::SCORES_PART_WORD]),
        own::ENTRIES_OF_PART => Some(op.attributes[own::ENTRIES_PART_WORD]),
        own::CONCAT => {
            let mut chips = node.inputs.iter().map(|(s, _)| own_chip(g, s.0));
            let first = chips.next()??;
            chips.all(|c| c == Some(first)).then_some(first)
        }
        _ => None,
    }
}

/// **What the plan builder asks for over eight chips that are one device**, a layer of each kind,
/// at both step sizes: every kernel's need, in the order of the walk, which a contract's nodes have
/// to have.
#[test]
fn what_is_asked_for_each_kind_of_layer() {
    let (m, catalog, at, sizes) = asked_of();
    let lacking = asked(&m, &catalog, &at);
    for size in sizes {
        // Each chip computes a stretch of its own up to the next join of all, and all ask alike: so
        // the first chip's stretches and the joins are the whole list.
        let (mut asked, mut joins) = (0, vec![]);
        let (mut computed, mut stored) = (BTreeSet::new(), BTreeSet::new());
        let mut searched = vec![];
        for (_, u) in lacking.iter().filter(|(s, _)| *s == size) {
            let part = match u.part {
                // Each chip searches another part of the entries, and says how many it has.
                PartNeedWire::Whole if own_chip(&m.graph, u.node.0).is_some() => {
                    let chip = own_chip(&m.graph, u.node.0).expect("asked just now");
                    searched.push((chip, u.op.clone()));
                    format!("chip {chip}")
                }
                PartNeedWire::Copy { rank: 0, .. } => "each whole".into(),
                PartNeedWire::Split { index: 0, axis, .. } => format!("a part of {axis:?}"),
                PartNeedWire::Copy { .. } | PartNeedWire::Split { .. } => continue,
                PartNeedWire::Whole => "one for all chips".into(),
                other => panic!("{} {other:?}", u.op),
            };
            asked += 1;
            // What a step reads stands before it: a value of this step where it is computed, and a
            // kept one where it is stored too. The token of the step before is there from the
            // start.
            let n = u.node.0;
            if u.mode == OpModeWire::Compute {
                let inputs = m.graph.nodes[n as usize].inputs.iter();
                for (s, reach) in inputs.filter(|(_, reach)| *reach != Reach::Fed) {
                    let before = *reach == Reach::Now || stored.contains(&s.0);
                    let there = !m.graph.computed().contains(s) || computed.contains(&s.0);
                    assert!(
                        before && there,
                        "{} {n} reads {s:?} {reach:?} too early",
                        u.op
                    );
                }
                computed.insert(n);
            } else {
                stored.insert(n);
            }
            let of_one = own_chip(&m.graph, n).is_some();
            if matches!(u.part, PartNeedWire::Whole) && !of_one {
                joins.push(u.op.clone());
            }
            println!(
                "ASK {} {asked}: {} {:?} {:?} {:?}, {part}",
                size.tokens, u.op, u.words, u.mode, u.steps
            );
        }
        // One value for all chips: two sums a layer, the head's parts and the token, the experts
        // that chip 0 chooses, the choice of the parts' best, and the three entries, of blocks of
        // 4, of the index and of blocks of 128. Nothing else is.
        let of = |id: &str| joins.iter().filter(|op| *op == id).count();
        let one = [
            ops::ADD,
            own::ROUTED_CHOICE,
            own::CHOICE_BY_SCORES,
            own::CONCAT,
            ops::SAMPLE,
        ];
        assert_eq!(one.map(of), [6, 2, 1, 4, 1], "{joins:?}");
        assert_eq!(joins.len(), 14, "{joins:?}");
        let of_a_chip = [own::BLOCK_SCORES, own::ENTRIES_OF_PART, own::CONCAT];
        let wanted = (0..CHIPS).flat_map(|chip| of_a_chip.map(|op| (chip, op.to_string())));
        assert_eq!(searched, wanted.collect::<Vec<_>>());
        // No step cuts a weight: a product reads a matrix that is a weight by itself.
        let cut = lacking.iter().find(|(_, u)| {
            let of = m.graph.nodes[u.node.0 as usize].inputs.first();
            u.op == own::SLICE && of.is_some_and(|(s, _)| m.graph.kind(*s) == Kind::Weight)
        });
        assert_eq!(cut.map(|(_, u)| &u.words), None);
    }
    assert!(!lacking.is_empty());
}

/// Whether the experts of a need are asked for by the bytes of the file, as the chips' kernel reads
/// them: word 12 of the operator is 0. In form 1 the H100's codes lie in tiles and each byte of a
/// scale has the shift taken off, so every expert would be another number.
fn reads_the_files_bytes(u: &Uncovered) -> Result<(), String> {
    match (u.op.as_str(), u.words.get(12)) {
        (own::EXPERTS_AND_PRODUCT, Some(0)) => Ok(()),
        (own::EXPERTS_AND_PRODUCT, form) => Err(format!(
            "the experts' weights are asked for in form {form:?}"
        )),
        _ => Ok(()),
    }
}

/// **The chips' plan asks for the experts by the bytes of the file**; planted, the H100's line for
/// them, which lays them in tiles, is refused.
#[test]
fn the_experts_weights_are_the_bytes_of_the_file() {
    let (m, catalog, at, _) = asked_of();
    let refused = |lines| {
        let all = asked_by(lines, &m, &catalog, &at);
        let experts = all.iter().filter(|(_, u)| u.op == own::EXPERTS_AND_PRODUCT);
        // Three layers, eight chips, two step sizes.
        assert_eq!(experts.count(), 3 * 8 * 2);
        all.iter().find_map(|(_, u)| reads_the_files_bytes(u).err())
    };
    assert_eq!(refused(LINES), None);
    let mut tiled = lines_of_chips();
    tiled[0] = OF_THE_H100S_KERNELS[0];
    assert_eq!(
        refused(&tiled).as_deref(),
        Some("the experts' weights are asked for in form Some(1)")
    );
}

/// What of the walk stands in one turn: whether it is computed or stored, its operator, and each
/// operand by the turn and the place there that made it, or by the length of its weight.
type InATurn = Vec<(String, usize, Vec<(usize, i64, u64, String)>)>;

/// **Layers 3 to 42 are twenty equal pairs**, a layer of blocks of 128 and one of 4, for a loop
/// over them: the walk has the same steps in the same order in each pair, and what a pair takes
/// from outside comes from the pair before, or from in front of the first and is one value for all.
#[test]
fn twenty_pairs_of_layers_are_equal() {
    let m = model();
    let g = &m.graph;
    let walk = order(g);
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let searches: Vec<_> = (0..walk.len())
        .filter(|i| matches!(walk[*i], Item::Compute(n) if id(n) == own::CHOICE_BY_SCORES))
        .collect();
    let turn = searches[2] - searches[1];
    println!("LOOP {} steps in the walk, {turn} in a pair", walk.len());
    let made: BTreeMap<u64, usize> = (0..walk.len())
        .filter(|i| matches!(walk[*i], Item::Compute(_)))
        .map(|i| (walk[i].node().0, i))
        .collect();
    // The pair of layers 3 and 4 begins with the first mixing of layer 3.
    let mixes: Vec<_> = (0..walk.len())
        .filter(|i| matches!(walk[*i], Item::Compute(n) if id(n) == own::HYPER_WEIGHTS))
        .collect();
    let first = mixes[6];
    let of = |t: usize| -> InATurn {
        let from = first + t * turn;
        (from..from + turn)
            .map(|i| {
                let (kind, n) = match walk[i] {
                    Item::Compute(n) => ("computes", n),
                    Item::Store(n) => ("stores", n),
                    Item::Gather(n) => ("gathers", n),
                };
                let node = &g.nodes[n.0 as usize];
                let read = node.inputs.iter().map(|(s, r)| match made.get(&s.0) {
                    Some(at) if *at >= first => (1, *at as i64 - from as i64, 0, format!("{r:?}")),
                    Some(at) => (2, *at as i64, 0, format!("{r:?}")),
                    None => (0, 0, g.nodes[s.0 as usize].len, format!("{r:?}")),
                });
                (format!("{kind} {}", node.op), node.op, read.collect())
            })
            .collect()
    };
    let one = of(1);
    for t in 2..20 {
        assert!(of(t) == one, "pair {t} is another one than pair 1");
    }
    // The first pair takes the rows of layer 2 where the others take those of the pair before.
    let zero = of(0);
    let other: Vec<_> = (0..turn).filter(|i| zero[*i] != one[*i]).collect();
    println!("LOOP pair 0 differs from pair 1 in {} steps", other.len());
    for i in &other {
        println!(
            "LOOP   {:?} | {:?} {}",
            zero[*i], one[*i], g.ops[one[*i].1].id
        );
    }
    println!(
        "LOOP behind the pairs: {} steps",
        walk.len() - first - 20 * turn
    );
    let mut stores: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
    for (r, x) in m.regions.iter().enumerate() {
        stores.entry((x.store, x.cell_bytes)).or_default().push(r);
    }
    for ((store, bytes), regions) in &stores {
        println!(
            "LOOP store {store}: {} arrays of {bytes} bytes a token: regions {regions:?}",
            regions.len()
        );
    }
}

/// **The plan for eight chips asks the same in each of the twenty pairs**, chip by chip and in the
/// same order, at both step sizes: every need of the walk of all 43 layers, its operator, its
/// words, whether it computes or stores, and who does it.
#[test]
fn the_plan_asks_the_same_in_each_pair() {
    let (_, catalog, at, sizes) = asked_of();
    let m = model();
    let lacking = asked(&m, &catalog, &at);
    for size in sizes {
        let asked: Vec<&Uncovered> = lacking
            .iter()
            .filter_map(|(s, u)| (*s == size).then_some(u))
            .collect();
        let searches: Vec<usize> = (0..asked.len())
            .filter(|i| asked[*i].op == own::CHOICE_BY_SCORES)
            .collect();
        assert_eq!(searches.len(), 21, "one a layer with an index");
        let turn = searches[2] - searches[1];
        let words = |i: usize| {
            let u = asked[i];
            (&u.op, &u.words, u.mode, u.part, u.len)
        };
        // From a search to the next one, over the border of two pairs.
        let of = |t: usize| -> Vec<_> { (searches[t]..searches[t] + turn).map(words).collect() };
        for t in 1..20 {
            assert!(
                of(t) == of(1),
                "{} rows: turn {t} asks otherwise",
                size.tokens
            );
        }
        println!(
            "LOOP {} rows on eight chips: {} needs, {turn} a pair, 19 turns from search to search the same",
            size.tokens,
            asked.len()
        );
    }
}

/// **What one unit of all 43 layers holds on eight chips, written out**: how many operators, and
/// how many ports for weights, for kept values and for what the host sends, each value counted once
/// a chip where a chip has its own.
#[test]
fn what_one_unit_of_all_layers_holds() {
    let (_, catalog, at, sizes) = asked_of();
    let m = model();
    let g = &m.graph;
    let id = |n: NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id.as_str();
    let lacking = asked(&m, &catalog, &at);
    for size in sizes {
        let (mut made, mut asked) = (BTreeSet::new(), 0);
        let (mut leaves, mut kept) = (BTreeSet::new(), BTreeSet::new());
        let mut stored = BTreeSet::new();
        for (_, u) in lacking.iter().filter(|(s, _)| *s == size) {
            asked += 1;
            let n = NodeIxWire(u.node.0);
            let (own, chips) = match u.part {
                PartNeedWire::Copy { rank, .. } => (rank, rank..rank + 1),
                PartNeedWire::Split { index, .. } => (index, index..index + 1),
                _ => {
                    let chip = own_chip(g, n.0).unwrap_or(0);
                    (chip, chip..chip + 1)
                }
            };
            made.insert((n, format!("{:?}", u.part)));
            if u.mode != OpModeWire::Compute {
                stored.insert((n, own));
            }
            for (s, reach) in &g.nodes[n.0 as usize].inputs {
                if !g.computed().contains(s) {
                    leaves.extend(chips.clone().map(|c| (*s, c)));
                } else if *reach != Reach::Now {
                    kept.extend(chips.clone().map(|c| (*s, c)));
                }
            }
        }
        println!(
            "UNIT {} rows: {asked} needs, {} operators; ports: {} of leaves, {} of kept values; {} values stored",
            size.tokens,
            made.len(),
            leaves.len(),
            kept.len(),
            stored.len()
        );
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        kept.iter()
            .for_each(|(s, _)| *by.entry(id(*s)).or_default() += 1);
        println!("UNIT kept, by operator: {by:?}");
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        leaves
            .iter()
            .for_each(|(s, _)| *by.entry(id(*s)).or_default() += 1);
        println!("UNIT leaves, by operator: {by:?}");
        assert!(made.len() <= asked && !leaves.is_empty() && !kept.is_empty());
    }
}
