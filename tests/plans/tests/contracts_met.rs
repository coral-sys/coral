//! **Of how many contracts of the served targets is it proved that they can be met?** Each contract
//! of each target that a card runs is given to the checked function
//! `coral_witness_one_layer::check::check_contract`, whose yes has a proof behind it. The test
//! prints N of M and, for the others, every reason why the function does not know their form.
//!
//! A no is no fault of the contract, and turns no test red but for the targets in [`WHOLE`], of
//! which every contract had a yes. The test is red too where nothing was asked, or where no
//! contract at all is known. Of DeepSeek-V4 one layer of each make is asked (`as_started::quick`),
//! of each other model all layers. Where a start has plans that copy pages to the host's memory and
//! back, they are asked with the others; Llama on one MI210 is asked once more without them.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_graph_ir::plugin::list::{repeated_id, IdList};
use coral_graph_ir::{list, operators};
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::lookup_rows::LookupRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::rotate::Rotate;
use coral_op_dense::sample::Sample;
use coral_op_dense::scale::Scale;
use coral_plan_ir::data::{ContractData, DeploymentData, DeviceKindData};
use coral_plan_verifier::from_wire::deployment_of;
use coral_planner_lm::plan::PlanRole;
use coral_server_startup::{Application, OwnHostCache};
use coral_witness_one_layer::check::{check_contract, NotKnown};
use coral_witness_one_layer::copied_out::check_copied_out;
use std::collections::{BTreeMap, BTreeSet};

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "one program asks each part of it")]
mod as_started;

operators! {
    /// The operators that the crate knows.
    type Known = [
        Lookup, RepeatSlice, RmsNorm, Matmul, Rotate, Attend, Add, GatedSilu, Sample,
        RmsNormPlusOne, GatedGeluTanh, AttendScaled, FeedToken, LookupRows, Scale, Concat,
    ];
    /// Where the list holds each of them.
    struct KnownHeld;
}
/// The formats that the crate knows.
type Formats = list![F32, Bf16, I32, I64, U32];

/// Why the function does not know the form of `k`, which it answered with `why`: each operator and
/// each format that it does not know. If there is none, its own answer.
fn reasons(d: &DeploymentData, k: &ContractData, why: NotKnown) -> BTreeSet<String> {
    let views = k.inputs.iter().map(|p| p.view.codec);
    let formats = views
        .chain(k.outputs.iter().map(|o| o.view.codec))
        .map(|c| &d.policy.codecs[c as usize].id)
        .filter(|id| Formats::find(id).is_none());
    let ops = k.body.iter().map(|b| &d.policy.ops[b.op as usize].id);
    let mut all: BTreeSet<String> = formats
        .cloned()
        .chain(ops.filter(|id| Known::find(id).is_none()).cloned())
        .collect();
    if all.is_empty() {
        let ops: Vec<_> = k
            .body
            .iter()
            .map(|b| &d.policy.ops[b.op as usize].id)
            .collect();
        all.insert(format!("{why:?} of {ops:?}"));
    }
    all
}

/// The contracts that a card runs, each with the plans that have it and the units there. An upload
/// and the host's own units are left out.
fn of_a_card(d: &DeploymentData) -> BTreeMap<u64, BTreeMap<usize, usize>> {
    let host = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
    let mut all: BTreeMap<u64, BTreeMap<usize, usize>> = BTreeMap::new();
    for (q, p) in d.plans.iter().enumerate() {
        let f = &p.frame;
        for u in &p.units {
            let k = &d.contracts[u.contract.0 as usize];
            let l = &k.events[0].launches[0];
            let uploads = l.peer.is_some_and(host)
                && k.events[0]
                    .writes
                    .iter()
                    .flat_map(|w| &w.write_units)
                    .any(|c| !host(f.allocs[f.buffers[c.buffer.0 as usize].alloc as usize].device));
            if !host(l.device) && !uploads {
                *all.entry(u.contract.0).or_default().entry(q).or_default() += 1;
            }
        }
    }
    all
}

/// Whether each unit of contract `c` in plan `q` is a copy of a block that has a result, whatever
/// the block holds.
fn copied_out(d: &DeploymentData, q: usize, c: u64) -> bool {
    let units = d.plans[q].units.iter().enumerate();
    units
        .filter(|(_, u)| u.contract.0 == c)
        .all(|(u, _)| check_copied_out(d, q, u))
}

/// The targets of which each contract is known: Llama on one H100. On one MI210 it is so without
/// pages in the host's memory ([`llama_on_one_mi210_without_pages_in_the_hosts_memory`]).
const WHOLE: [&str; 1] = ["h100"];

/// The target `name`, with its model's published configuration.
fn named(name: &str) -> (&'static Application, &'static str) {
    let own = as_started::TARGETS.iter().find(|(t, _)| t.name == name);
    *own.unwrap_or_else(|| panic!("no target {name}"))
}

/// Asks each contract of the plans of `t` at the numbers of each plan that has it, and prints the
/// counts. All of them have to be known if `whole`.
fn ask(t: &Application, text: &str, whole: bool) {
    let name = t.name;
    let made = as_started::started(t, text).unwrap_or_else(|e| panic!("{name}: {e}"));
    let is = |r: &PlanRole| matches!(r, PlanRole::MovesPages { .. } | PlanRole::MovesState { .. });
    let copies = made.plans.plans.iter().filter(|p| is(&p.role)).count();
    let d = &deployment_of(made.plans.deployment);
    // What the function takes as given of the lists: no id stands twice.
    assert_eq!(
        repeated_id::<Known>(Known::len_exec().expect("a length")),
        None
    );
    assert_eq!(
        repeated_id::<Formats>(Formats::len_exec().expect("a length")),
        None
    );
    let all = of_a_card(d);
    let mut nos: BTreeMap<BTreeSet<String>, (usize, usize)> = BTreeMap::new();
    let (mut met, mut met_units, mut units) = (0, 0, 0);
    let (mut copied, mut facts) = (0, 0);
    for (c, qs) in &all {
        let k = &d.contracts[*c as usize];
        let here: usize = qs.values().sum();
        units += here;
        let no = qs.keys().find_map(|q| {
            check_contract::<Known, Formats, _, _>(
                k,
                &d.plans[*q].frame.params,
                (&d.policy.ops, &d.policy.codecs),
            )
            .err()
        });
        if let Some(why) = no {
            let n = nos.entry(reasons(d, k, why)).or_default();
            *n = (n.0 + 1, n.1 + here);
            if qs.keys().all(|q| copied_out(d, *q, *c)) {
                copied += 1;
            } else if k.events.iter().any(|e| !e.int_post.is_empty()) {
                facts += 1;
            }
        } else {
            met += 1;
            met_units += here;
        }
    }
    println!(
        "MET {name}, {copies} of its {} plans copy to the host's memory or back: {met} of {} contracts of a card, by proof; {met_units} of {units} units",
        d.plans.len(),
        all.len()
    );
    println!(
        "MET {name}: of the others {copied} copy a block, each with a result by proof (`check_copied_out`); {facts} leave integer facts; {} do neither",
        all.len() - met - copied - facts
    );
    for (why, (n, here)) in &nos {
        let why: Vec<_> = why.iter().map(String::as_str).collect();
        println!("MET {name}: {n} not known, {here} units: {}", why.join(" "));
    }
    assert!(met > 0, "{name}: no contract of {} is known", all.len());
    assert!(
        !whole || met == all.len(),
        "{name}: {met} of {} are known, and all were",
        all.len()
    );
}

/// The parts that the targets are asked in, side by side.
const PARTS: usize = 19;

/// Asks each target whose place in the list leaves `part` over [`PARTS`].
fn targets(part: usize) {
    let own = as_started::TARGETS.iter().skip(part).step_by(PARTS);
    for (t, text) in own {
        let x = as_started::quick(text).expect("its text");
        ask(t, &x, WHOLE.contains(&t.name));
    }
}

/// **Each contract of Llama on one MI210 is known where no page goes to the host's memory**, as in
/// a start whose host has no room for them.
#[test]
fn llama_on_one_mi210_without_pages_in_the_hosts_memory() {
    let (t, text) = named("mi210");
    assert!(
        !t.config.world.host_cache_pages.most.is_empty(),
        "Llama on one MI210 has a host cache of its own"
    );
    let mut alone = *t;
    alone.config.world.host_cache_pages = OwnHostCache::NONE;
    ask(&alone, text, true);
}

/// A test for each part. A target more is asked by one of them without a word here.
macro_rules! parts {
    ($($name:ident $n:expr,)*) => {
        $(#[test] fn $name() { targets($n); })*
        #[test]
        fn each_part_is_asked() {
            let all: Vec<usize> = (0..PARTS).collect();
            assert_eq!(vec![$($n),*], all);
            for name in WHOLE {
                named(name);
            }
        }
    };
}
parts! {
    t00 0, t01 1, t02 2, t03 3, t04 4, t05 5, t06 6, t07 7, t08 8, t09 9, t10 10, t11 11, t12 12, t13 13, t14 14, t15 15, t16 16, t17 17,
    t18 18,
}
