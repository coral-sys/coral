//! **Each card chooses DeepSeek-V4's experts itself**: the plans of its two servers, of one layer
//! of each kind, for every size of a step (two of them before a merge). One unit with a launch on
//! each card stands where the first card's choice, its copies and each card's weights stood. The
//! plan verifier takes them, the kernels' declarations among its rules, and refuses each fault that
//! is planted. At a step's end the cards' lists are compared, and the counts go home with the
//! words. No card runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_deepseek4_h100::{H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS};
use coral_device_h100::H100Kernels;
use coral_plan_ir::data::{
    AssertData, ContractData, DeploymentData, ProofHint, OperandData, UnitData, ViewData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::contract_bytes::placed::OriginData;
use coral_plan_dataflow::count_reaches_host::check_count_reaches_host;
use coral_plan_dataflow::lists_compared::{
    check_plan_compared, LibrarySaid, ListCount, ANOTHERS, NOWHERE,
};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_verifier::from_wire::{deployment_of, origins_of};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_planner_lm::plan::{PlanOut, PlanRole};
use coral_server_startup::Application;
use coral_test_plans::libraries::V4Library;
use coral_test_plans::v4_slice::one_of_each_kind;
use std::collections::BTreeSet;
use std::sync::LazyLock;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the list of targets")]
mod as_started;

/// The layers of the cut whose experts no table names.
const CHOOSING: usize = 5;
const CARDS: usize = 4;
/// The formats of whole numbers.
const WHOLE: [&str; 2] = ["coral/i32", "coral/i64"];

/// A server's plans, as its verified startup is given them.
struct Built {
    name: &'static str,
    m: ModelData,
    d: DeploymentData,
    origins: Vec<Option<OriginData>>,
    plans: Vec<PlanOut>,
    /// The sizes of a step that the server has.
    sizes: usize,
}

fn built(target: &'static Application) -> Built {
    let made = as_started::started(target, &one_of_each_kind().expect("the cut"));
    let made = made.expect("the plans");
    Built {
        name: target.name,
        m: model_of(made.model),
        d: deployment_of(made.plans.deployment),
        origins: origins_of(made.plans.origins),
        plans: made.plans.plans,
        sizes: (target.catalog)().batch_buckets[0].buckets.len(),
    }
}

/// The server without the drafter, with its two smallest steps: one row, and eight of eight
/// requests. It runs every contract by which each card chooses for itself and the lists are
/// compared; the other sizes are asked once a day.
const OF_TWO_SIZES: Application = Application {
    catalog: of_two_sizes,
    ..H100_DEEPSEEK4
};

fn of_two_sizes() -> KernelCatalogWire {
    let mut all = (H100_DEEPSEEK4.catalog)();
    all.batch_buckets[0].buckets.truncate(2);
    all
}

static TWO_SIZES: LazyLock<Built> = LazyLock::new(|| built(&OF_TWO_SIZES));

/// How many units of the plan `kernels` run a contract of this name.
fn units(kernels: &[String], name: &str) -> usize {
    kernels.iter().filter(|k| k.contains(name)).count()
}

/// Every plan of a server that serves has the one unit in each layer that chooses, and nothing of
/// what it replaces; the drafter's stay as they are; and a startup takes them all.
fn opens<L: ServedLibrary>(server: &Built) {
    let Built {
        name,
        m,
        d,
        origins,
        plans,
        sizes: classes,
    } = server;
    let mut sizes = 0;
    for p in plans {
        let of = |name| units(&p.kernels, name);
        // The gather has no name of a list, so it goes by its build.
        let old = [
            of("router_choice"),
            of("nccl_all_gather_w4_vh6_i32"),
            of("router_weights"),
        ];
        println!(
            "{} {:?}: on each {}, first card's, sent and weighed {old:?}",
            name,
            p.role,
            of("router_on_each")
        );
        match &p.role {
            PlanRole::Serving(_) => {
                sizes += 1;
                assert_eq!((of("router_on_each"), old), (CHOOSING, [0; 3]));
                // Fewer than eight layers, so each is compared by itself.
                let compared = p
                    .kernels
                    .iter()
                    .map(|k| k.contains("one_list_alike"))
                    .collect::<Vec<_>>();
                assert_eq!(
                    compared.iter().filter(|c| **c).count(),
                    CHOOSING,
                    "each choice is compared once"
                );
                assert!(
                    compared[compared.len() - CHOOSING..].iter().all(|c| *c),
                    "behind every other unit"
                );
            }
            _ => assert_eq!(
                [of("router_on_each"), of("list_alike"), of("lists_alike")],
                [0; 3]
            ),
        }
        // The drafter's three layers choose in its second pass, as before; a plan of the first pass
        // alone chooses nothing.
        if let PlanRole::Proposes { passes, .. } = &p.role {
            assert_eq!(
                old.map(|n| n > 0),
                [passes.len() > 1; 3],
                "the first card chooses, sends and each weighs"
            );
        }
    }
    assert_eq!(sizes, *classes, "a plan for each size");
    let refused = verify_deployment::<L>(m, d, origins).err();
    assert_eq!(refused, None, "{name}");
}

#[test]
fn two_sizes_of_a_step_open() {
    assert_eq!(TWO_SIZES.sizes, 2);
    opens::<V4Library<H100Kernels>>(&TWO_SIZES);
}

#[test]
#[ignore = "minutes: the bar asks two sizes of a step, coral-main-daily all"]
fn every_size_of_a_step_opens() {
    let all = built(&H100_DEEPSEEK4);
    assert!(all.sizes >= 7, "{}", all.sizes);
    opens::<V4Library<H100Kernels>>(&all);
}

#[test]
#[ignore = "minutes: the bar asks two sizes of a step, coral-main-daily all"]
fn every_size_of_a_step_opens_with_the_drafter() {
    let all = built(&H100_DEEPSEEK4_DRAFTS);
    assert!(all.sizes >= 7, "{}", all.sizes);
    opens::<V4Library<H100Kernels>>(&all);
}

/// **The counts come home with the words, and each says of its layer's lists that they are the
/// same.** The index's own list, one on all four cards too, has one right answer and is compared by
/// nobody.
#[test]
fn each_comparison_comes_home_with_the_words() {
    let s = small();
    let d = &s.d;
    let (mut counts, mut places) = (0, vec![]);
    for (u, unit) in d.plans[s.plan].units.iter().enumerate() {
        let k = &d.contracts[unit.contract.0 as usize];
        // It makes nothing and copies the lists of all cards: a launch on each, the gather, and a
        // count on each, the first card's with what a 0 says.
        if !(k.body.is_empty()
            && k.inputs.len() == CARDS
            && k.outputs.len() == CARDS
            && k.events.len() == 1 + 2 * CARDS)
        {
            continue;
        }
        counts += 1;
        let event = k
            .events
            .iter()
            .position(|e| e.int_post.len() > 1)
            .expect("the count of the first card");
        let word = k.events[event].int_post.iter().find_map(|f| match f {
            AssertData::AllHold {
                rank: 0,
                conclusion,
                ..
            } => conclusion.words.first().map(|(_, w)| w.clone()),
            _ => None,
        });
        let x = ListCount {
            unit: u as u64,
            event: event as u64,
            word: word.expect("the count's own fact"),
        };
        let home = check_count_reaches_host(d, s.plan, &x, &mut 0).expect("the count comes home");
        println!("COUNT unit {u}: word {} by unit {}", home.at, home.copy);
        places.push(home.at);
    }
    assert_eq!(counts, CHOOSING);
    assert!(
        places.windows(2).all(|w| w[1] == w[0] + 1),
        "one behind the other, in the layers' order: {places:?}"
    );
    // Of whole numbers alone every pattern is a number, and so a copy of any bytes is promised.
    let whole: Vec<bool> = d
        .policy
        .codecs
        .iter()
        .map(|c| WHOLE.contains(&c.id.as_str()))
        .collect();
    assert!(
        whole.contains(&true),
        "{:?}",
        d.policy.codecs.iter().map(|c| &c.id).collect::<Vec<_>>()
    );
    // The index's list has one right answer, which each card makes from the same numbers, so nobody
    // has to compare it. Were several right, it would be the first decision that is compared
    // nowhere.
    let choice = |id: &str| {
        d.policy
            .ops
            .iter()
            .position(|o| o.id == id)
            .expect("the operator") as u64
    };
    let index = choice("coral/choice-of-parts");
    let mut whole = LibrarySaid {
        whole,
        sure: vec![false; d.policy.ops.len()],
    };
    let said = check_plan_compared(d, s.plan, &whole, &mut 0).err();
    println!("COMPARED {said:?}");
    assert_eq!(why(&said).map(|(_, cause)| cause), Some(NOWHERE));
    let Some(Refusal::Failed { site, .. }) = &said else {
        panic!("a refusal with its place")
    };
    let at = site.unit.as_ref().expect("the unit").0 as usize;
    assert_eq!(
        d.contracts[d.plans[s.plan].units[at].contract.0 as usize].body[0].op, index,
        "the index's list"
    );
    whole.sure[index as usize] = true;
    // Every other one is compared: the experts of each layer, each by a unit of its own.
    let mut d = d.clone();
    let by = check_plan_compared(&d, s.plan, &whole, &mut 0)
        .expect("every choice of experts is compared");
    let units: BTreeSet<u64> = by.iter().map(|x| x.unit).collect();
    assert_eq!((by.len(), units.len()), (CHOOSING, CHOOSING));
    // Planted: a comparison is given card 1's list for card 2's too.
    let c = d.plans[s.plan].units[*units.first().expect("a comparison") as usize]
        .contract
        .0 as usize;
    d.contracts[c].inputs[2].view = d.contracts[c].inputs[1].view.clone();
    let wrong = check_plan_compared(&d, s.plan, &whole, &mut 0).err();
    println!("PLANTED card 1's list for card 2's {wrong:?}");
    assert_eq!(why(&wrong).map(|(_, cause)| cause), Some(ANOTHERS));
}

/// **All 43 layers**: 40 choose, and their lists are compared eight at once by five units, each of
/// whose counts comes home. The plans above have five such layers, so each list is compared by
/// itself there.
#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn the_whole_model_compares_eight_lists_at_once() {
    let mut all = as_started::TARGETS.iter();
    let (target, config) = all
        .find(|(t, _)| t.name == H100_DEEPSEEK4.name)
        .expect("the server");
    let made = as_started::started(target, config).expect("the plans");
    let kernels: Vec<_> = made
        .plans
        .plans
        .iter()
        .map(|p| (p.role.clone(), p.kernels.clone()))
        .collect();
    let d = deployment_of(made.plans.deployment);
    let whole = d
        .policy
        .codecs
        .iter()
        .map(|c| WHOLE.contains(&c.id.as_str()))
        .collect();
    let sure = d
        .policy
        .ops
        .iter()
        .map(|o| o.id == "coral/choice-of-parts")
        .collect();
    let library = LibrarySaid { whole, sure };
    let mut asked = 0;
    for (q, (role, kernels)) in kernels.iter().enumerate() {
        let PlanRole::Serving(_) = role else { continue };
        asked += 1;
        assert_eq!(
            [
                units(kernels, "one_list_alike"),
                units(kernels, "lists_alike")
            ],
            [0, 5],
            "{role:?}"
        );
        let counts = check_plan_compared(&d, q, &library, &mut 0)
            .unwrap_or_else(|why| panic!("{role:?}: {why:?}"));
        let mut home = vec![];
        for c in &counts {
            match check_count_reaches_host(&d, q, c, &mut 0) {
                Ok(seen) => home.push(seen.at),
                Err(why) => panic!("{role:?}: {why:?}"),
            }
        }
        println!("WHOLE {role:?}: counts at {home:?}");
        // A choice of each layer has its count, and eight layers share one: five places, one behind
        // the other.
        let first = *home.first().expect("a count");
        let wanted: Vec<u64> = (first..first + 5).flat_map(|at| [at; 8]).collect();
        assert_eq!(home, wanted, "{role:?}");
    }
    assert!(asked >= 7, "{asked} sizes");
}

/// The server with all 43 layers opens: verified startup takes its plans, of which each kernel is a
/// declared one.
fn opens_whole(name: &str) {
    let (target, config) = as_started::TARGETS
        .iter()
        .find(|(t, _)| t.name == name)
        .expect("the server");
    let made = as_started::started(target, config).expect("the plans");
    let (m, d) = (model_of(made.model), deployment_of(made.plans.deployment));
    let refused =
        verify_deployment::<V4Library<H100Kernels>>(&m, &d, &origins_of(made.plans.origins)).err();
    println!(
        "OPENED WHOLE {name}: {} contracts, refused: {refused:?}",
        d.contracts.len()
    );
    assert_eq!(refused, None, "{name}");
}

#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn the_whole_model_opens() {
    opens_whole(H100_DEEPSEEK4.name);
}

#[test]
#[ignore = "minutes: the bar asks one layer of each make, coral-main-daily all"]
fn the_whole_model_opens_with_the_drafter() {
    opens_whole(H100_DEEPSEEK4_DRAFTS.name);
}

/// Each choice of experts on all cards is compared and each count comes home, in every plan; a plan
/// without one is asked nothing. The index's list has one right answer and is not compared.
fn all_come_home(server: &Built) {
    let Built { name, d, plans, .. } = server;
    let whole = d
        .policy
        .codecs
        .iter()
        .map(|c| WHOLE.contains(&c.id.as_str()))
        .collect();
    let sure = d
        .policy
        .ops
        .iter()
        .map(|o| o.id == "coral/choice-of-parts")
        .collect();
    let library = LibrarySaid { whole, sure };
    for (q, p) in plans.iter().enumerate() {
        let role = format!("{:?}", p.role);
        let counts = check_plan_compared(d, q, &library, &mut 0)
            .unwrap_or_else(|why| panic!("{role}: {why:?}"));
        let home = counts
            .iter()
            .map(|c| match check_count_reaches_host(d, q, c, &mut 0) {
                Ok(seen) => seen.at,
                Err(why) => panic!("{role}: {why:?}"),
            });
        let home: Vec<u64> = home.collect();
        println!(
            "SIZE {name} {} counts at {home:?}",
            role.chars().take(90).collect::<String>()
        );
        assert_eq!(
            home.len(),
            if role.starts_with("Serving") {
                CHOOSING
            } else {
                0
            },
            "{role}"
        );
    }
}

#[test]
fn every_choice_of_two_sizes_is_compared() {
    all_come_home(&TWO_SIZES);
}

#[test]
#[ignore = "minutes: the bar asks two sizes of a step, coral-main-daily all"]
fn every_plan_of_both_servers_is_asked() {
    all_come_home(&built(&H100_DEEPSEEK4));
    all_come_home(&built(&H100_DEEPSEEK4_DRAFTS));
}

/// The load and the smallest step of a server, and where the first unit that chooses stands: of the
/// plan, of its units, of the contracts.
struct Small {
    m: &'static ModelData,
    d: DeploymentData,
    origins: &'static Vec<Option<OriginData>>,
    plan: usize,
    unit: usize,
    contract: usize,
}

fn small() -> Small {
    let Built {
        m,
        d,
        origins,
        plans,
        ..
    } = &*TWO_SIZES;
    let serving = |p: &PlanRole| matches!(p, PlanRole::Serving(c) if c.tokens == 1);
    let q = plans
        .iter()
        .position(|p| serving(&p.role))
        .expect("a step of one row");
    let load = plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("the load");
    let mut d = d.clone();
    let mut at = 0..;
    d.plans
        .retain(|_| [load, q].contains(&at.next().expect("a number")));
    let plan = usize::from(load < q);
    // By its contract: a plan has more units than its list of kernels has names.
    let of = |u: &UnitData| &d.contracts[u.contract.0 as usize];
    let is = |u: &UnitData| of(u).body.len() == 1 + CARDS && of(u).outputs.len() == 2 * CARDS;
    let there: Vec<usize> = (0..)
        .zip(&d.plans[plan].units)
        .filter(|(_, u)| is(u))
        .map(|(at, _)| at)
        .collect();
    assert_eq!(there.len(), CHOOSING, "the units that choose");
    let unit = there[0];
    let contract = d.plans[plan].units[unit].contract.0 as usize;
    assert_eq!(d.contracts[contract].events.len(), CARDS);
    Small {
        m,
        d,
        origins,
        plan,
        unit,
        contract,
    }
}

impl Small {
    /// Why a startup refuses the plans changed by `fault`, by its first check alone and with the
    /// kernels' declarations.
    fn refused(&self, fault: impl FnOnce(&mut DeploymentData)) -> [Option<Refusal>; 2] {
        let mut d = self.d.clone();
        fault(&mut d);
        [
            verify_plan::<V4Library<H100Kernels>>(self.m, &d).err(),
            verify_deployment::<V4Library<H100Kernels>>(self.m, &d, self.origins).err(),
        ]
    }
}

fn on(v: &ViewData) -> BufferIx {
    BufferIx(v.cells.first().expect("a cell").buffer.0)
}

/// The rule and the cause.
fn why(r: &Option<Refusal>) -> Option<(Rule, &'static str)> {
    match r {
        Some(Refusal::Failed { rule, cause, .. }) => Some((*rule, *cause)),
        Some(other) => panic!("{other:?}"),
        None => None,
    }
}

#[test]
fn each_planted_fault_is_refused_by_its_name() {
    let s = small();
    let (q, u, c) = (s.plan, s.unit, s.contract);
    assert_eq!(s.refused(|_| ()), [None, None], "nothing planted");
    let k = &s.d.contracts[c];
    // The ports of the bias: the one that the choice reads, and the mirrors of it on the other
    // cards.
    let bias = k
        .inputs
        .iter()
        .position(|p| p.mirror.is_some())
        .expect("a mirror")
        - 1;
    assert_eq!(
        k.inputs.iter().map(|p| p.mirror).collect::<Vec<_>>()[bias..],
        [
            None,
            Some(bias as u64),
            Some(bias as u64),
            Some(bias as u64)
        ]
    );
    let told = |what: &str, r: [Option<Refusal>; 2]| {
        println!("PLANTED {what}: {r:?}");
        r.map(|r| why(&r))
    };
    let list = told(
        "card 2's list is not said to be the choice",
        s.refused(|d| {
            let of = |o: &OperandData| matches!(o, OperandData::Body(0));
            let lists: Vec<usize> = (0..k.outputs.len())
                .filter(|o| of(&k.outputs[*o].source))
                .collect();
            assert_eq!(lists.len(), CARDS);
            d.contracts[c].outputs.remove(lists[2]);
            d.plans[q].units[u].binding.outputs.remove(lists[2]);
        }),
    );
    let late = told(
        "card 1's units do not wait for it",
        s.refused(|d| {
            d.plans[q]
                .units
                .iter_mut()
                .filter(|x| x.stream.0 == 1)
                .for_each(|x| x.waits.retain(|w| w.0 != u as u64));
        }),
    );
    let twice = told(
        "the unit twice",
        s.refused(|d| {
            let again = d.plans[q].units[u].clone();
            d.plans[q].units.push(again);
        }),
    );
    let no_port = told(
        "card 2's launch says nothing of its bias",
        s.refused(|d| {
            // Behind the logits and card 1's, so no operation counts by it.
            let gone = bias + 2;
            d.contracts[c].inputs.remove(gone);
            d.plans[q].units[u].binding.inputs.remove(gone);
            d.plans[q]
                .hints
                .retain_mut(|ProofHint::Pieces { unit, port, .. }| {
                    let here = unit.as_ref().is_some_and(|x| x.0 == u as u64);
                    let keep = !here || *port != gone as u64;
                    if here && *port > gone as u64 {
                        *port -= 1;
                    }
                    keep
                });
        }),
    );
    let no_mirror = told(
        "card 2's bias mirrors nothing",
        s.refused(|d| d.contracts[c].inputs[bias + 2].mirror = None),
    );
    let not_there = told(
        "card 2 was given no bias",
        s.refused(|d| {
            // Of the weights that the step finds, card 1's bias in the place of card 2's.
            let at = |card: usize| {
                let b = on(&k.inputs[bias + card].view);
                let is = |f: &AssertData| matches!(f, AssertData::Stores { view, .. } if on(view).0 == b.0);
                s.d.plans[q].entry.iter().position(is).expect("the bias at the entry")
            };
            d.plans[q].entry[at(2)] = s.d.plans[q].entry[at(1)].clone();
        }),
    );
    // The macro lets a contract leave its launches unordered; whether two of them meet is the plan
    // verifier's to say.
    let compares = |k: &ContractData| {
        k.body.is_empty() && k.inputs.len() == CARDS && k.events.len() == 1 + 2 * CARDS
    };
    let comparing =
        s.d.contracts
            .iter()
            .position(compares)
            .expect("a comparison");
    let early = told(
        "the gather does not wait for the lists that it sends",
        s.refused(|d| d.contracts[comparing].events[CARDS].preds.clear()),
    );
    let sources = Rule::ReachingDefs;
    let table = [
        (
            "list",
            list,
            sources,
            "no entry fact or earlier output stores the read verbatim",
        ),
        (
            "late",
            late,
            Rule::Conflicts,
            "two units the plan leaves unordered touch one tile, one of them writing it",
        ),
        (
            "twice",
            twice,
            sources,
            "a unit at or after the reader computes the node the input port reads",
        ),
        (
            "early",
            early,
            Rule::Conflicts,
            "two events of one kernel touch one tile, one of them writing it",
        ),
        (
            "no mirror",
            no_mirror,
            Rule::Bindings,
            "or a port feeds nothing",
        ),
        (
            "not there",
            not_there,
            sources,
            "a slice cell is not at its source cell's address",
        ),
    ];
    for (what, both, rule, cause) in table {
        for r in both {
            assert!(
                r.is_some_and(|(of, said)| of == rule && said.contains(cause)),
                "{what}: {both:?}"
            );
        }
    }
    // Of a launch that reads what its contract does not say, only the kernel's declaration knows.
    assert_eq!(no_port[0], None);
    assert!(
        no_port[1].is_some_and(|(rule, _)| rule == Rule::KernelDeclared),
        "{no_port:?}"
    );
}
