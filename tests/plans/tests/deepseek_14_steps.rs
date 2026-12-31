//! **DeepSeek-V2-Lite on one H100 at the 15 step sizes of `plain_sizes`**, some of them served, and
//! how they plan the attention: in each plan of up to 32 rows the launch that cuts the requests
//! into parts stands once, in a unit of its own in front of the first layer, and the attention of
//! every layer asks what it wrote. The plan check takes these plans. It refuses one whose schedule
//! says too little, one where a layer leaves its counter, and one where something in between writes
//! over the schedule. Nothing runs on a GPU.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_kernel_h100::declared::table_digest_of;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::*;
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_test_plans::deepseek::{reference_at, LITE};
use coral_test_plans::deepseek_h100::{at_every_step, plain_sizes, plans_in_halves, PAGES};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, made_up};

/// The most parts of a request, and the layers, of which the first has no experts.
const PARTS: i64 = 32;
const LAYERS: usize = 27;

const SCHEDULES: [&str; 2] = ["fa3_prepare_varlen_w1", "fa3_prepare_varlen_w2"];
const SPLIT: [&str; 2] = [
    "fa3_fwd_hd64_vd512_bf16_paged_split_full",
    "fa3_fwd_hd64_vd512_bf16_paged_split_causal",
];
const JOIN: [&str; 1] = ["fa3_combine_bf16_k128_s32"];

/// The events of a plan that launch one of the builds `named`: unit, event, and the number of the
/// unit's events.
fn launches(d: &DeploymentWire, q: usize, named: &[&str]) -> Vec<(usize, usize, usize)> {
    let digests: Vec<Vec<u8>> = named
        .iter()
        .filter_map(|n| table_digest_of(n))
        .map(|d| d.to_vec())
        .collect();
    assert_eq!(digests.len(), named.len());
    let mut out = vec![];
    for (u, unit) in d.plans[q].units.iter().enumerate() {
        let events = &d.contracts[unit.contract.0 as usize].events;
        for (e, event) in events.iter().enumerate() {
            if event.launches.iter().any(|l| digests.contains(&l.digest)) {
                out.push((u, e, events.len()));
            }
        }
    }
    out
}

/// The places among `p`'s plans of those that serve a step, with their sizes.
fn served(p: &ReadPlans) -> Vec<(usize, BatchBucketWire)> {
    let role = |(q, of): (usize, &coral_planner_lm::plan::PlanOut)| match &of.role {
        PlanRole::Serving(c) => Some((q, *c)),
        _ => None,
    };
    p.built.plans.iter().enumerate().filter_map(role).collect()
}

fn said(d: &DeploymentWire) -> Result<Option<Refusal>, String> {
    let model = model_of(
        reference_at(config(LITE)?)
            .map_err(|e| format!("{e:?}"))?
            .data,
    );
    Ok(verify_plan::<LmLibrary>(&model, &deployment_of(d.clone())).err())
}

/// The catalog with one size in its list.
fn alone(mut catalog: KernelCatalogWire, size: BatchBucketWire) -> KernelCatalogWire {
    catalog.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: vec![size],
    }];
    catalog
}

/// **Each of the 15 sizes has a plan with its kernels**: one unit of experts in each of the 26
/// layers that have them, with the live-rows launch, and no kernel of the whole shared experts; the
/// attention in parts in every one: in a step of up to 32 rows on one schedule; in a wider one a
/// schedule for each layer, and one more for the requests with more than 512 rows.
#[test]
fn each_of_the_14_sizes_has_a_plan_with_its_kernels() -> Result<(), String> {
    let p = plans_in_halves(&at_every_step(), PAGES)?;
    let (d, plans) = (&p.built.deployment, served(&p));
    assert_eq!(
        plans.iter().map(|(_, c)| *c).collect::<Vec<_>>(),
        plain_sizes()
    );
    for (q, class) in plans {
        let rows = class.tokens;
        let kernels = |what: &str| {
            p.built.plans[q]
                .kernels
                .iter()
                .filter(|k| k.contains(what))
                .count()
        };
        // From 2 to 96 rows the choice is in the experts' unit, and one launch of ours chooses and
        // orders.
        let routed = (2..=96).contains(&rows);
        let experts = if routed {
            "/routed_experts_live_"
        } else {
            "/halved_experts_live_"
        };
        assert_eq!(
            (kernels(experts), kernels("shared")),
            (LAYERS - 1, 0),
            "{rows} rows"
        );
        let choose: &[&str] = if routed {
            &["chosen_order_e64_k6_s2"]
        } else {
            &["moe_pick8_live_e64_k6"]
        };
        assert_eq!(
            launches(d, q, choose).len(),
            choose.len() * (LAYERS - 1),
            "{rows} rows"
        );
        // The latent's norm, the turn and the store are one launch of ours in each layer.
        // Up to 512 rows it reads the row that one product with both weights gives.
        let (one, apart) = if rows <= 512 {
            (LAYERS, "ds_latent_in_apart")
        } else {
            (0, "ds_latent_in")
        };
        let products = ["/lt_dsv2_q_kv_cat", "/lt_dsv2_q", "/lt_dsv2_kv_a"].map(|k| {
            let all = &p.built.plans[q].kernels;
            all.iter().filter(|x| x.ends_with(k)).count()
        });
        assert_eq!(products, [one, LAYERS - one, LAYERS - one], "{rows} rows");
        assert_eq!(launches(d, q, &[apart]).len(), LAYERS, "{rows} rows");
        let (made, taken, joined) = (
            launches(d, q, &SCHEDULES),
            launches(d, q, &SPLIT),
            launches(d, q, &JOIN),
        );
        println!(
            "{rows} rows: {} schedules, {} attentions in parts",
            made.len(),
            taken.len()
        );
        if rows > 32 {
            // One schedule for the packed requests and one for the unpacked.
            assert_eq!(
                (made.len(), taken.len(), joined.len()),
                (2 * LAYERS, LAYERS, LAYERS)
            );
            continue;
        }
        let [(unit, 0, 1)] = made[..] else {
            return Err(format!("{rows} rows: {made:?}"));
        };
        assert_eq!((taken.len(), joined.len()), (LAYERS, LAYERS));
        assert!(taken.iter().all(|(u, ..)| *u > unit), "{taken:?}");
        let c = &d.contracts[d.plans[q].units[unit].contract.0 as usize];
        assert!(
            c.inputs.is_empty() && c.body.is_empty() && c.outputs.is_empty(),
            "it has no value of the model"
        );
        // Everything that the schedule leaves is asked for by every layer.
        assert!(!c.events[0].int_post.is_empty());
        for (u, e, _) in taken {
            let asked = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[e].int_pre;
            assert!(
                c.events[0].int_post.iter().all(|f| asked.contains(f)),
                "unit {u}"
            );
        }
    }
    Ok(())
}

/// **What the policy says of the quick form for long prompts is what its launches are given**
/// (`SchedulingPolicy::long_prompts`): the launch that sends each request to one of the two forms
/// has the policy's `over` and `room` for its last two numbers in every layer of every step with
/// prompts, and its build has the policy's tile.
#[test]
fn the_policy_names_the_room_of_the_quick_form() -> Result<(), String> {
    const SIDES: &str = "latent_sides_t128";
    let p = plans_in_halves(&at_every_step(), PAGES)?;
    let d = &p.built.deployment;
    let quick = (coral_deepseek2_h100::H100_DEEPSEEK.policy)()
        .long_prompts()
        .ok_or("the policy names no room")?;
    assert!(SIDES.ends_with(&format!("_t{}", quick.tile)), "{quick:?}");
    let mut asked = 0;
    for (q, class) in served(&p) {
        for (u, e, _) in launches(d, q, &[SIDES]) {
            let event = &d.contracts[d.plans[q].units[u].contract.0 as usize].events[e];
            let numbers: Vec<i64> = event.launches[0]
                .args
                .iter()
                .filter_map(|a| match a {
                    ArgWire::Scalar { value, .. } => Some(value.linear.constant),
                    _ => None,
                })
                .collect();
            assert!(
                numbers.ends_with(&[i64::from(quick.over), i64::from(quick.room)]),
                "{} rows: {numbers:?} for {quick:?}",
                class.tokens
            );
            asked += 1;
        }
    }
    assert!(asked >= 2 * LAYERS, "{asked}");
    Ok(())
}

/// The plan check accepts these plans, and with each contract declared among the made-up kernels
/// the whole deployment is accepted.
#[test]
fn the_14_plans_are_accepted() -> Result<(), String> {
    let p = plans_in_halves(&at_every_step(), PAGES)?;
    let model = model_of(
        reference_at(config(LITE)?)
            .map_err(|e| format!("{e:?}"))?
            .data,
    );
    let d = &p.deployment;
    assert_eq!(verify_plan::<LmLibrary>(&model, d).err(), None);
    assert_eq!(
        made_up::refusal::<LmLibrary<made_up::Kernels>>(&model, d)?,
        None
    );
    Ok(())
}

/// What is planted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plant {
    /// The schedule says that a request has at most 33 parts.
    TooManyParts,
    /// The join of the first layer says that the counter is 1 at the most.
    ACounterLeft,
    /// The unit after the first layer's attention writes over the parts.
    WrittenOver,
}

impl Plant {
    /// What the plan check says of it.
    const fn cause(self) -> &'static str {
        match self {
            Self::TooManyParts | Self::ACounterLeft => {
                "the fact's post source int_post is not this fact"
            }
            Self::WrittenOver => "a unit not ordered before the source may write the fact's tiles",
        }
    }
}

/// The fact among `facts` whose constant is `c`, made weaker by one.
fn weaker(facts: &mut [AssertWire], c: i64) {
    let mut n = 0;
    for f in facts {
        if let AssertWire::AllHold { conclusion, .. } = f {
            if conclusion.linear.constant == c
                && conclusion.words.len() == 1
                && conclusion.words[0].0 == -1
            {
                conclusion.linear.constant += 1;
                n += 1;
            }
        }
    }
    assert_eq!(n, 1, "one fact is planted");
}

fn planted(d: &mut DeploymentWire, q: usize, plant: Plant) {
    let made = launches(d, q, &SCHEDULES)[0].0;
    let (first, join, _) = launches(d, q, &JOIN)[0];
    let of = |u: usize| d.plans[q].units[u].contract.0 as usize;
    let (schedule, layer) = (of(made), of(first));
    match plant {
        Plant::TooManyParts => weaker(&mut d.contracts[schedule].events[0].int_post, PARTS),
        Plant::ACounterLeft => weaker(&mut d.contracts[layer].events[join].int_post, 0),
        Plant::WrittenOver => {
            // The launch is given the buffers too: a write of what it does not have is refused
            // before anybody asks what it wrote over.
            let over = d.contracts[schedule].events[0].writes.clone();
            let event = &mut d.contracts[of(first + 1)].events[0];
            let zero = AffineWire {
                linear: LinearWire {
                    constant: 0,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            };
            for cell in over
                .iter()
                .flat_map(|v| v.cells.iter().chain(&v.write_units))
            {
                event.launches[0].args.push(ArgWire::Ptr {
                    buffer: cell.buffer,
                    offset: zero.clone(),
                });
            }
            event.writes.extend(over);
        }
    }
}

#[test]
fn the_plan_check_refuses_a_schedule_that_does_not_hold_for_every_layer() -> Result<(), String> {
    for size in [
        BatchBucketWire {
            requests: 3,
            tokens: 3,
        },
        BatchBucketWire {
            requests: 32,
            tokens: 32,
        },
    ] {
        let p = plans_in_halves(&alone(at_every_step(), size), PAGES)?;
        let (d, plans) = (&p.built.deployment, served(&p));
        let [(q, _)] = plans[..] else {
            return Err(format!("{size:?}: {plans:?}"));
        };
        assert_eq!(said(d)?, None);
        for plant in [Plant::TooManyParts, Plant::ACounterLeft, Plant::WrittenOver] {
            let mut wrong = d.clone();
            planted(&mut wrong, q, plant);
            let why = said(&wrong)?;
            let Some(Refusal::Failed { rule, cause, .. }) = why else {
                return Err(format!("{plant:?}, {size:?}: {why:?}"));
            };
            println!("{plant:?}, {size:?}: {cause}");
            assert_eq!(
                (rule, cause),
                (Rule::ReachingDefs, plant.cause()),
                "{plant:?}, {size:?}"
            );
        }
    }
    Ok(())
}
