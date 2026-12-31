//! **The two serving plans of Llama 3.1 8B on two H100s**, from the H100's own contracts: each GPU
//! computes half of the heads and of the columns, and NCCL joins the halves. The plan verifier
//! takes them, on a CPU: what they compute, the contracts that they run, and which of these one
//! H100 runs too. The classes are the target's own for two GPUs. No target serves two H100s.
//! Nothing runs on a GPU, and each kernel is declared to be what the plans say.
use super::*;
use coral_llama31_h100::H100_TWO;
use coral_model_llama31::tp2::HALVES;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_ir::data::{ArgData, ViewData};
use coral_plan_schema::token_step::{ops::ATTENTION, TokenFamily};
use coral_test_plans::h100::placement;

/// The pages of each GPU, as the target of two has them.
const A_GPU: u64 = 4_096;
/// The plans have one pool over both.
const POOL: u64 = 2 * A_GPU;

/// The plans on the first H100 and the one after it, with a pool of `pages` pages.
fn plans_with(pages: u64) -> Result<ReadPlans, String> {
    let model = Llama31
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let mut at = placement(pages);
    at.devices.push(at.devices[0] + 1);
    plans_on_gpus(
        &model,
        &Parallelism::of(&[2], &HALVES),
        &(H100_TWO.catalog)(),
        &at,
    )
    .map(ReadPlans::from)
    .map_err(|e| format!("plan builder: {e:?}"))
}

/// Built once: a control that needs a wrong plan changes a copy.
static TWO: LazyLock<Result<ReadPlans, String>> = LazyLock::new(|| plans_with(POOL));

fn two() -> Result<&'static ReadPlans, String> {
    TWO.as_ref().map_err(Clone::clone)
}

/// The contracts of one key that a plan runs: the sets of GPUs on which each of them runs, and for
/// people the rows and what the contract computes.
struct OnGpus {
    on: BTreeSet<Vec<u64>>,
    what: String,
}

/// The contracts that the plan of `class` runs, by their keys.
fn contracts_run(
    p: &ReadPlans,
    class: BatchBucketWire,
) -> Result<BTreeMap<Vec<u8>, OnGpus>, String> {
    let (d, q) = (&p.deployment, plan_of(p, class)?);
    let mut out: BTreeMap<Vec<u8>, OnGpus> = BTreeMap::new();
    for c in d.plans[q]
        .units
        .iter()
        .map(|u| &d.contracts[u.contract.0 as usize])
        .filter(|c| runs_kernel(d, c))
    {
        let key = key_bytes(d, PlanIx(q as u64), c).ok_or("no key")?;
        let ops: BTreeSet<&str> = c
            .body
            .iter()
            .map(|n| d.policy.ops[n.op as usize].id.as_str())
            .collect();
        let on: BTreeSet<u64> = c
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .map(|l| l.device)
            .collect();
        let what = format!("{} rows: {ops:?}", class.tokens);
        let one = out.entry(key).or_insert_with(|| OnGpus {
            on: BTreeSet::new(),
            what,
        });
        one.on.insert(on.into_iter().collect());
    }
    Ok(out)
}

/// The contracts of both plans.
fn in_both(p: &ReadPlans) -> Result<BTreeMap<Vec<u8>, OnGpus>, String> {
    let mut all = contracts_run(p, ROW)?;
    all.append(&mut contracts_run(p, PROMPT)?);
    Ok(all)
}

/// The plan verifier takes the plans, every kernel of them is the H100's, and each half of an
/// attention has a contract of its own. With no declaration they are refused for that alone, and
/// with each contract declared they are certified.
#[test]
fn the_plan_verifier_accepts_llama_on_two_h100s() -> Result<(), String> {
    let p = two()?;
    let d = p.deployment.clone();
    assert_eq!(refusal_of(EIGHT_B, &d)?, None);
    assert!(p
        .plans
        .iter()
        .flat_map(|x| &x.kernels)
        .all(|k| k.starts_with("coral.h100/")));
    let halves = d
        .contracts
        .iter()
        .filter(|c| computes(&d, c, ATTENTION))
        .count();
    assert_eq!(
        halves, 128,
        "one a layer on each GPU in each of the two plans"
    );
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    {
        let why = made_up::refusal_without_origins::<LmLibrary<made_up::Kernels>>(&model, &d);
        assert!(
            matches!(
                why,
                Some(Refusal::Failed {
                    rule: Rule::KernelDeclared,
                    ..
                })
            ),
            "{why:?}"
        );
    }
    assert_eq!(
        made_up::refusal::<LmLibrary<made_up::Kernels>>(&model, &d)?,
        None
    );
    Ok(())
}

/// Two GPUs run 33 contracts, 16 for one row and 17 for 512: 2 a plan are for the joins, which run
/// on both at once; the sampler runs on the first alone; and for every other contract the second
/// GPU runs the first one's. 11 of the 33 are among the 29 of one H100.
#[test]
fn two_h100s_run_33_contracts_and_share_11_with_one() -> Result<(), String> {
    for (class, both, first, each) in [(ROW, 2, 1, 13), (PROMPT, 2, 1, 14)] {
        let contracts_run = contracts_run(two()?, class)?;
        let runs = |on: &[&[u64]]| -> Vec<&str> {
            let on: BTreeSet<Vec<u64>> = on.iter().map(|x| x.to_vec()).collect();
            contracts_run
                .values()
                .filter(|o| o.on == on)
                .map(|o| o.what.as_str())
                .collect()
        };
        let (joins, sampler, halves) = (runs(&[&[1, 2]]), runs(&[&[1]]), runs(&[&[1], &[2]]));
        assert_eq!(
            [joins.len(), sampler.len(), halves.len()],
            [both, first, each],
            "{joins:?}, {sampler:?}, {halves:?}"
        );
        assert_eq!(contracts_run.len(), both + first + each, "{class:?}");
        assert!(sampler[0].contains("coral/sample"), "{sampler:?}");
    }
    let (one, two) = (in_both(plans()?)?, in_both(two()?)?);
    let shared: Vec<_> = two
        .iter()
        .filter(|(k, _)| one.contains_key(*k))
        .map(|(_, o)| &o.what)
        .collect();
    assert_eq!(
        (one.len(), two.len(), shared.len()),
        (29, 33, 11),
        "{shared:#?}"
    );
    Ok(())
}

/// No contract hangs on the pool: the plans with half of the pages run the same 33.
#[test]
fn the_contracts_of_two_h100s_do_not_hang_on_the_pages() -> Result<(), String> {
    let (all, half) = (in_both(two()?)?, in_both(&plans_with(A_GPU)?)?);
    let moved: Vec<_> = all
        .iter()
        .filter(|(k, _)| !half.contains_key(*k))
        .map(|(_, o)| &o.what)
        .collect();
    assert_eq!((moved, half.len()), (vec![], all.len()));
    Ok(())
}

/// The buffers of views.
fn buffers<'a>(views: impl IntoIterator<Item = &'a ViewData>) -> BTreeSet<u64> {
    views
        .into_iter()
        .flat_map(|v| v.cells.iter().chain(&v.write_units))
        .map(|x| x.buffer.0)
        .collect()
}

/// **A launch that is handed what the one before it wrote says so and waits.** Asked of every
/// contract of both plans whose two launches share nothing but scratch that the second reads, so
/// that only this read can tell. The contract as it stands does both and is taken: that is the
/// honest use of scratch by two launches. If the event keeps silent about the read, the pointer
/// that stays among its arguments is refused, with the wait and without. If it says the read and
/// does not wait, the check of conflicts refuses it.
#[test]
fn scratch_that_a_launch_is_handed_is_said_and_waited_for() -> Result<(), String> {
    const SILENT: &str =
        "a launch argument points into a buffer that its event neither reads nor writes nor states a fact about";
    const NO_WAIT: &str =
        "two events of one kernel touch one tile, one of them writing it, and neither lists the other";
    let p = two()?;
    let mut asked = BTreeSet::new();
    for c in p
        .deployment
        .plans
        .iter()
        .flat_map(|plan| &plan.units)
        .map(|u| u.contract.0 as usize)
    {
        let events = &p.deployment.contracts[c].events;
        if asked.iter().any(|(k, _)| *k == c) {
            continue;
        }
        for (launch, second) in events.iter().enumerate() {
            let [waits_for] = second.preds[..] else {
                continue;
            };
            let first = &events[waits_for as usize];
            let made = buffers(&first.writes);
            let read: BTreeSet<u64> = buffers(&second.reads)
                .intersection(&made)
                .copied()
                .collect();
            let touched: BTreeSet<u64> = buffers(&first.reads).union(&made).copied().collect();
            let given =
                |a: &ArgData| matches!(a, ArgData::Ptr { buffer, .. } if read.contains(&buffer.0));
            let handed = second.launches.iter().flat_map(|l| &l.args).any(given);
            let wire = &p.built.deployment.contracts[c].events[launch];
            let said = format!("{:?}{:?}", wire.int_pre, wire.int_post);
            let facts = made
                .iter()
                .any(|b| said.contains(&format!("BufferIxWire({b})")));
            if !handed || facts || !buffers(&second.writes).is_disjoint(&touched) {
                continue;
            }
            asked.insert((c, launch));
            for (hides, waits) in [(false, true), (true, true), (false, false), (true, false)] {
                let mut d = p.deployment.clone();
                let e = &mut d.contracts[c].events[launch];
                if hides {
                    e.reads.retain(|v| buffers([v]).is_disjoint(&read));
                }
                if !waits {
                    e.preds.clear();
                }
                let why = match refusal_of(EIGHT_B, &d)? {
                    Some(Refusal::Failed { cause, .. }) => Some(cause),
                    Some(other) => return Err(format!("{other:?}")),
                    None => None,
                };
                let expected = if hides {
                    Some(SILENT)
                } else {
                    (!waits).then_some(NO_WAIT)
                };
                assert_eq!(
                    why, expected,
                    "contract {c}, launch {launch}, hides {hides}, waits {waits}"
                );
            }
        }
    }
    println!("asked {asked:?}");
    assert_eq!(
        asked.len(),
        4,
        "two launches of a contract in each of the two plans: {asked:?}"
    );
    Ok(())
}
