//! **DeepSeek-V4's step of 32 rows over eight chips with the contracts that are written for it**
//! (`support/v4_eight_real.rs`), and stand-ins for the rest, named one by one. One layer of each
//! kind. The programs are named and none is written, so this asks what the contracts say and
//! nothing of a program.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_graph_rewrites::derived::{derive_expansions, G2_NODE_CAP};
use coral_kernel_host::scaled_unit::HostScaledKernel;
use coral_plan_schema::data::{AssertWire, ContractWire, OperandWire};
use coral_model_deepseek4::graph::own;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::origin::DeclarationOriginWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::{PlanOut, PlanRole, Plans};
use coral_rewrite_deepseek4::lists::V4MeshOperators;
use coral_runtime_plugin::plugin::backend::{HostKernel, HostKernelIn};
use coral_simulated_backend::backend::CpuBackend;
use coral_test_plans::contracts::contract_of;
use coral_test_plans::libraries::V4Codecs;
use coral_test_plans::read::checked;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;
use std::time::Instant;

#[path = "support/v4_eight_plan.rs"]
mod v4_eight_plan;
use v4_eight_plan::{model, read, placement, plans_of, refused, told, CHIPS, LONG, STEP};
#[path = "support/v4_eight_real.rs"]
mod v4_eight_real;
use v4_eight_real::{with_contracts, PAGES};
#[path = "support/v4_eight_stand_ins.rs"]
mod v4_eight_stand_ins;
use v4_eight_stand_ins::{catalog, whole_steps};

/// The plans of a step with a row a request, a unit an operator or as many as a contract computes.
fn plans(m: &TokenModel) -> Plans {
    plans_at(m, STEP)
}

/// The same for steps of `size`.
fn plans_at(m: &TokenModel, size: BatchBucketWire) -> Plans {
    let at = Placement {
        pages: PAGES.to_vec(),
        ..placement()
    };
    let entries = with_contracts(catalog(&at, &[size]), &at);
    plans_of(m, &at, &entries)
}

/// The units of the serving plan: the name of the contract, or none for a stand-in, and the
/// operators that it makes.
fn units(m: &TokenModel, p: &Plans) -> Vec<(Option<String>, BTreeSet<String>)> {
    let at = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Serving(_)));
    let plan = &p.deployment.plans[at.expect("a serving plan")];
    let of = |u: &coral_plan_schema::data::UnitWire| {
        let ops = u.binding.body_nodes.iter().map(|n| {
            let node = &m.graph.nodes.get(n.base.0 as usize);
            node.map_or("?".into(), |n| m.graph.ops[n.op].id.clone())
        });
        let origin = p
            .origins
            .get(u.contract.0 as usize)
            .and_then(Option::as_ref);
        (
            origin.map(|o| format!("{} {}", o.name, o.variant)),
            ops.collect(),
        )
    };
    plan.units.iter().map(of).collect()
}

/// **No table of the host means two things**: the count of closed blocks of 4 and that of 128 are
/// two tables, whatever unit asks for them. A table is told by its name in the plan; what it means,
/// by the facts on it that have the size of a block for a factor.
#[test]
fn a_table_of_the_host_counts_blocks_of_one_size() {
    let m = model();
    let p = plans(&m);
    let serving = |o: &PlanOut| matches!(o.role, PlanRole::Serving(_));
    let at = p.plans.iter().position(serving).expect("a serving plan");
    let plan = &p.deployment.plans[at];
    let mut sizes: BTreeMap<String, BTreeMap<i64, BTreeSet<String>>> = BTreeMap::new();
    for (_, home, buffer, byte) in &p.plans[at].staged {
        println!("TABLE {home:?} at {} of {buffer:?}", byte / 4);
    }
    for u in &plan.units {
        let of = u.contract.0 as usize;
        let Some(origin) = p.origins[of].as_ref() else {
            continue;
        };
        for fact in &p.deployment.contracts[of].events[0].int_pre {
            let AssertWire::AllHold { conclusion, .. } = fact else {
                continue;
            };
            for (k, w) in conclusion.words.iter().filter(|(k, _)| k.abs() > 1) {
                let place = format!("{:?} from {}", w.buffer, w.index.constant);
                let by = sizes.entry(place).or_default();
                by.entry(k.abs()).or_default().insert(origin.name.clone());
            }
        }
    }
    println!("FACTORS {sizes:#?}");
    // A table of pages has the rows of a page for a factor, 32 or 128, and never 4.
    let both = |by: &BTreeMap<i64, _>| by.contains_key(&4) && by.contains_key(&128);
    let two: Vec<_> = sizes.iter().filter(|(_, by)| both(by)).collect();
    assert!(two.is_empty(), "{two:#?}");
}

/// **What is still a stand-in**, by operators, and what a contract has; then the verifier's word on
/// the plan as the planner makes it.
fn asked(m: &TokenModel, name: &str, p: &Plans) {
    told(name, p);
    let mut left: BTreeMap<BTreeSet<String>, usize> = BTreeMap::new();
    let mut has = 0;
    for (origin, ops) in units(m, p) {
        match origin {
            Some(_) => has += 1,
            None => *left.entry(ops).or_default() += 1,
        }
    }
    println!("CONTRACT {name}: {has} units");
    left.iter()
        .for_each(|(ops, n)| println!("STAND-IN {name}: {n} units: {ops:?}"));
    let said = refused(m, p);
    println!("VERIFIER {name}: {said:?}");
    assert_eq!(said.map(|e| format!("{e:?}")), None);
    // What has no operator is a copy, or work of the host.
    assert!(left.keys().all(BTreeSet::is_empty), "{left:?}");
}

#[test]
fn the_plan_verifier_takes_the_contracts() {
    let m = model();
    asked(&m, "32 rows", &plans(&m));
}

#[test]
fn the_plan_verifier_takes_the_contracts_of_a_step_with_prompts() {
    let m = model();
    asked(&m, "1,024 rows", &plans_at(&m, LONG));
}

/// **Chip 1's codes with chip 0's scales are refused.** An FP8 matrix that the chips share out has
/// its codes and their scales in two arrays on each chip, which one port reads. Planted: the port
/// of chip 1 reads its own codes, and the scales that lie on chip 0.
#[test]
fn a_matrix_with_the_scales_of_another_chip_is_refused() {
    let m = model();
    for name in ["all_products_in_codes", "all_products_in_codes_summed"] {
        let mut p = plans(&m);
        let of = |o: &Option<DeclarationOriginWire>| {
            o.as_ref().is_some_and(|o| o.name == name && o.variant == 0)
        };
        let at = p.origins.iter().position(of).expect("the product");
        let inputs = &mut p.deployment.contracts[at].inputs;
        let coded: Vec<_> = (0..inputs.len())
            .filter(|i| inputs[*i].view.cells.len() == 2)
            .collect();
        assert_eq!(coded.len(), 8, "{name}: a matrix a chip");
        let scales = inputs[coded[0]].view.cells[1].buffer;
        assert_ne!(scales, inputs[coded[1]].view.cells[1].buffer);
        inputs[coded[1]].view.cells[1].buffer = scales;
        let said = refused(&m, &p);
        println!("PLANTED {name}, chip 1 with chip 0's scales: {said:?}");
        assert!(said.is_some(), "{name}");
    }
}

/// **The load gives no chip the scales of another.** The host cuts an FP8 matrix for each chip, its
/// codes and their scales in one unit, and another unit copies the part onto the chip. Planted in
/// the plan of the load, for a matrix that the chips share out. A cut with other scales than its
/// codes, or whose launch and operator name two parts, is refused at the start, by what the host's
/// kernel says of its units. A right unit for the wrong chip is refused by the plan verifier: chip
/// 0's cut in chip 1's place, chip 1's scales put into chip 0's array, and chip 0's slot copied to
/// chip 1.
#[test]
fn a_load_that_gives_a_chip_the_scales_of_another_is_refused() {
    let m = model();
    let p = plans(&m);
    let load = |o: &PlanOut| matches!(o.role, PlanRole::Load);
    let q = p.plans.iter().position(load).expect("the load");
    // The units that store an array of codes with their scales, by the weight that it is of: first
    // the host's, by chip, and then the copies.
    let coded = |cut: bool| {
        let mut of: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, u) in p.deployment.plans[q].units.iter().enumerate() {
            let k = &p.deployment.contracts[u.contract.0 as usize];
            let [o] = &k.outputs[..] else { continue };
            if o.view.cells.len() == 2 && k.body.is_empty() != cut {
                let weight = u.binding.outputs[0].node.base.0;
                of.entry(weight).or_default().push(i);
            }
        }
        of
    };
    let (cuts, copies) = (coded(true), coded(false));
    let shared = |(_, units): &(&u64, &Vec<usize>)| units.len() == 8;
    let weight = cuts.iter().find(shared).expect("a matrix that is cut").0;
    println!(
        "LOAD {} matrices are cut with their scales, {} copied; planted in weight {weight}",
        cuts.len(),
        copies.len()
    );
    let contract = |i: usize| p.deployment.plans[q].units[i].contract.0 as usize;
    let (cut, copy) = (&cuts[weight], &copies[weight]);
    assert_eq!(copy.len(), 8);
    let scales = |k: usize| p.deployment.contracts[k].outputs[0].view.cells[1].clone();
    let planted = |what: &str, plant: &dyn Fn(&mut Plans)| {
        let mut p = plans(&m);
        plant(&mut p);
        let said = refused(&m, &p);
        println!("PLANTED in the load, {what}: {said:?}");
        assert!(said.is_some(), "{what}");
    };
    // A contract of two units would change both.
    let once = |k: usize| {
        let units = p.deployment.plans.iter().flat_map(|p| &p.units);
        units.filter(|u| u.contract.0 as usize == k).count() == 1
    };
    assert!(once(contract(cut[1])) && once(contract(copy[1])));
    // What a start asks of the host's kernel for a cut, in its order (`host_units`): nothing, where
    // it takes the unit.
    let d = checked(&p.deployment);
    let refused_by_the_host = |k: &ContractWire| {
        let (k, kernel) = (contract_of(k.clone()), &HostScaledKernel);
        let of = <HostScaledKernel as HostKernel<CpuBackend>>::unit_of;
        let Some(unit) = of(kernel, &k, &d.plans[q].frame) else {
            return Some("no unit of the kernel");
        };
        if !HostKernel::<CpuBackend>::is_contract(kernel, &unit, &k) {
            return Some("another contract");
        }
        let (ops, codecs) = (&d.policy.ops, &d.policy.codecs);
        let means =
            <HostScaledKernel as HostKernelIn<CpuBackend, V4MeshOperators, V4Codecs, _>>::means_by;
        (!means(kernel, &unit, ops, codecs)).then_some("another operator")
    };
    let all: Vec<usize> = cuts.values().flatten().map(|i| contract(*i)).collect();
    let own = |k: &&usize| refused_by_the_host(&p.deployment.contracts[**k]).is_none();
    let right = all.iter().filter(own).count();
    println!(
        "LOAD {} of {} cuts are the host kernel's own",
        right,
        all.len()
    );
    assert_eq!(right, all.len());
    let of = |k: usize| p.deployment.contracts[k].clone();
    let (cut_0, cut_1) = (of(contract(cut[0])), of(contract(cut[1])));
    let (copy_0, copy_1) = (of(contract(copy[0])), of(contract(copy[1])));
    // The scales alone, a block further to the front, with the codes where they were.
    let mut other = cut_1.clone();
    other.inputs[0].view.cells[1].offset.linear.constant -= 4;
    assert_eq!(refused_by_the_host(&other), Some("another contract"));
    // The launch cuts chip 0's part, and the contract says chip 1's.
    let mut other = cut_1.clone();
    let words = &cut_0.events[0].launches[0].args[2..];
    assert_ne!(other.events[0].launches[0].args[2..], *words);
    other.events[0].launches[0].args[2..].clone_from_slice(words);
    assert_eq!(refused_by_the_host(&other), Some("another operator"));
    println!("PLANTED in the load: the host's kernel refuses 2 of 2 cuts for chip 1");
    // A whole unit of chip 0's in the place of chip 1's: the kernel takes it, and the plan does
    // not.
    let mut other = cut_1.clone();
    other.events[0].launches[0].args[2..].clone_from_slice(words);
    other.body[0].op = cut_0.body[0].op;
    assert_eq!(refused_by_the_host(&other), None);
    planted("the cut of chip 0's part for chip 1", &|p| {
        p.deployment.contracts[contract(cut[1])] = other.clone();
    });
    planted("the copy puts the scales into chip 0's array", &|p| {
        let out = &mut p.deployment.contracts[contract(copy[1])].outputs[0];
        out.view.cells[1] = scales(contract(copy[0]));
    });
    // The copy for chip 1 brings what lies in chip 0's slot, codes and scales.
    let from = copy_0.inputs[0].view.cells[0].buffer;
    let mut other = copy_1.clone();
    let k = &mut other.inputs[0].view;
    k.cells.iter_mut().for_each(|c| c.buffer = from);
    let event = &mut other.events[0];
    event.reads.clone_from(&copy_0.events[0].reads);
    event.launches[0].args[0] = copy_0.events[0].launches[0].args[0].clone();
    planted("the copy for chip 1 reads the slot of chip 0", &|p| {
        p.deployment.contracts[contract(copy[1])] = other.clone();
    });
}

/// Prints how long the process has run up to here, and the most memory that it had.
fn took(name: &str, what: &str) {
    static BEGAN: LazyLock<Instant> = LazyLock::new(Instant::now);
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let most = status.lines().find(|l| l.starts_with("VmHWM"));
    let seconds = BEGAN.elapsed().as_secs_f64();
    println!("TOOK {name}, {what}: at {seconds:.1} s, {most:?}");
}

/// Prints how many places the derived graph of `p` has, which the plan verifier bounds
/// ([`G2_NODE_CAP`]): what its own check builds, or why it builds nothing. Only places where a node
/// stands count.
fn places(name: &str, p: &Plans) {
    let d = checked(&p.deployment);
    let g = &d.reference_graph;
    let (nodes, ops) = (g.nodes.len(), d.policy.ops.len());
    match derive_expansions(g, &d.cert, &mut 0) {
        Ok((made, _)) => {
            let of = made.expansions.iter().map(|x| x.subs.kept_len());
            let (all, most) = (of.clone().sum::<u64>(), of.max());
            println!(
                "PLACES {name}: {all} of {G2_NODE_CAP}, {nodes} nodes, {ops} operators, {most:?} at \
                 the most for a node"
            );
        }
        Err(why) => println!("PLACES {name}: {nodes} nodes, {ops} operators, refused: {why:?}"),
    }
}

/// **The same as one unit, as far as the merge goes**, with every cut by its name, and the
/// verifier's word on it. Gives how many units compute something.
fn merged(m: &TokenModel, name: &str, one: Plans) -> usize {
    let names = units(m, &one);
    let serving = |o: &PlanOut| matches!(o.role, PlanRole::Serving(_));
    let at = one.plans.iter().position(serving).expect("a serving plan");
    took(name, "planned");
    let made = whole_steps(one);
    took(name, "merged");
    told(&format!("{name}, merged"), &made.plans);
    places(name, &made.plans);
    for (unit, why) in &made.how[at].cuts {
        println!("CUT at {unit} of {name}, {:?}: {why:?}", names.get(*unit));
    }
    let said = refused(m, &made.plans);
    println!("VERIFIER {name}, merged: {said:?}");
    took(name, "verified");
    assert_eq!(said.map(|e| format!("{e:?}")), None);
    let plan = &made.plans.deployment.plans[at];
    let computes = plan
        .units
        .iter()
        .filter(|u| !u.binding.body_nodes.is_empty());
    computes.count()
}

/// **A step with a row a request is one unit**: one program computes it.
#[test]
fn the_plan_verifier_takes_the_step_as_one_unit() {
    let m = model();
    assert_eq!(merged(&m, "32 rows", plans(&m)), 1);
}

/// **A chip's count is of the very entries that it has scores for**: those that are kept, and
/// behind them those that the step itself closes. Planted in the one unit, for each chip: the count
/// of the kept entries alone, as where a step closes a block and does not count it, and the count
/// of the next chip's entries.
#[test]
fn a_count_of_other_entries_than_the_scores_is_refused() {
    let m = model();
    let mut whole = whole_steps(plans(&m)).plans;
    let ops = whole.deployment.policy.ops.clone();
    let id = |op: u64| ops[op as usize].id.as_str();
    let of = |p: &Plans, op: &str| -> Vec<(usize, usize)> {
        let all = p.deployment.contracts.iter().enumerate();
        all.flat_map(|(k, c)| (0..c.body.len()).map(move |b| (k, b)))
            .filter(|(k, b)| id(p.deployment.contracts[*k].body[*b].op) == op)
            .collect()
    };
    let (scores, counts) = (
        of(&whole, own::BLOCK_SCORES),
        of(&whole, own::ENTRIES_OF_PART),
    );
    assert_eq!((scores.len() as u64, counts.len() as u64), (CHIPS, CHIPS));
    for (chip, (count, score)) in counts.iter().zip(&scores).enumerate() {
        let node = |(k, b): (usize, usize)| &whole.deployment.contracts[k].body[b];
        let right = node(*count).clone();
        let scales = &right.args[0];
        assert_eq!(*scales, node(*score).args[3], "chip {chip}");
        let OperandWire::Extended { init, .. } = scales else {
            panic!("chip {chip} counts {scales:?}")
        };
        let (mut kept, mut next) = (right.clone(), right.clone());
        kept.args[0] = OperandWire::Input(*init);
        next.op = node(counts[(chip + 1) % counts.len()]).op;
        for (what, planted) in [("the kept entries alone", kept), ("the next chip's", next)] {
            whole.deployment.contracts[count.0].body[count.1] = planted;
            let said = refused(&m, &whole);
            println!("PLANTED chip {chip} counts {what}: {said:?}");
            assert!(said.is_some(), "chip {chip}, {what}");
        }
        whole.deployment.contracts[count.0].body[count.1] = right;
    }
    assert!(refused(&m, &whole).is_none(), "the unit as it was");
}

/// **A step with prompts is two**: the head has the rows that give a token alone.
#[test]
fn the_plan_verifier_takes_a_step_with_prompts_as_two_units() {
    let m = model();
    assert_eq!(merged(&m, "1,024 rows", plans_at(&m, LONG)), 2);
}

/// The published configuration: 43 layers.
const FLASH: &str = include_str!("../../../std/models/configs/deepseek_v4_flash.config.json");

/// **All layers of the model are one unit too**, and with prompts two.
#[test]
fn the_plan_verifier_takes_all_layers_as_one_unit() {
    let m = read(FLASH);
    took("43 layers, 32 rows", "read");
    assert_eq!(merged(&m, "43 layers, 32 rows", plans(&m)), 1);
}

/// The same of a step with prompts.
#[test]
fn the_plan_verifier_takes_all_layers_of_a_step_with_prompts() {
    let m = read(FLASH);
    took("43 layers, 1,024 rows", "read");
    let one = plans_at(&m, LONG);
    assert_eq!(merged(&m, "43 layers, 1,024 rows", one), 2);
}

/// The published configuration with its first `layers` layers alone.
fn first_layers(layers: usize) -> String {
    let (front, rest) = FLASH
        .split_once("\"compress_ratios\": [")
        .expect("the layers");
    let (ratios, behind) = rest.split_once(']').expect("their end");
    let ratios: Vec<&str> = ratios.split(',').map(str::trim).take(layers).collect();
    let text = format!(
        "{front}\"compress_ratios\": [{}]{behind}",
        ratios.join(", ")
    );
    text.replace(
        "\"num_hidden_layers\": 43",
        &format!("\"num_hidden_layers\": {layers}"),
    )
}

/// **The same of as many layers as `V4_LAYERS` says**, for what three layers do not show and 43
/// do: a bound of a check, or a time that grows with the square.
#[test]
#[ignore = "asked by hand, with V4_LAYERS set"]
fn the_plan_verifier_takes_some_layers_as_one_unit() {
    let layers = std::env::var("V4_LAYERS").expect("V4_LAYERS, such as 12");
    let m = read(&first_layers(layers.parse().expect("a number")));
    let name = format!("{layers} layers, 32 rows");
    took(&name, "read");
    assert_eq!(merged(&m, &name, plans(&m)), 1);
}
