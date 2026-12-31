//! **The most pages of a pool**, on the real Llama 3.1 8B plans: the plan verifier takes a pool as
//! large as the kernels' contracts allow and refuses one page more, by name. And a kernel whose
//! build keeps the distance from a pointer in 32 bits (an `S` on the pointer in its spec) has a
//! contract that allows no more pages than verified startup's own check of such pointers does
//! (`check_marked_pointers`).
use crate::marked_pointers::{check, codes, NEAR};
use crate::plans;
use coral_kernel_mi210::binaries::code;
use coral_kernel_mi210::contracts::paged::attention::{mixed_ck, mixed_kv};
use coral_test_plans::llama::catalog;
use coral_kernel_mi210::pools::{pages_in_range32, HEADS_16_4, HEADS_32_8, MOST_PAGES};
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData, SrcData, VarData};
use coral_plan_analysis::int_args::CAUSE_NOT_ARGS_FACT;
use coral_plan_devices::marked_pointers::ArgumentRefusal;
use coral_plan_devices::declared::past_its_range;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_plan_schema::binary::{Binary, BinaryParam};
use coral_test_plans::config;
use coral_test_plans::llama::{pages, EIGHT_B};
use coral_test_plans::{made_up, read};
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// The most pages of any pool.
pub(crate) const MAX_PAGES: i64 = MOST_PAGES as i64;

/// Whether `b` marks its pointers to K and to V in the pool, which its source gives one of three
/// names.
///
/// # Errors
/// One of the two alone is marked.
fn marks_the_pool(b: &Binary) -> Result<bool, String> {
    const KV: [[&str; 3]; 2] = [
        ["key_cache_ptr", "K_cache", "k_pool"],
        ["value_cache_ptr", "V_cache", "v_pool"],
    ];
    match KV.map(|names| {
        b.params
            .iter()
            .any(|p| p.range32 && names.contains(&p.name))
    }) {
        [k, v] if k == v => Ok(k),
        _ => Err(format!("{}: one of K and V is marked", b.entry)),
    }
}

/// The kernels that keep a byte's distance from K and from V in 32 bits, by the marks of their
/// build. Each is right only below 2^31 bytes, so its contract bounds the pages. A build that the
/// catalog does not list is of a model that nothing serves yet. An entry has the name of its first
/// launch: where a step's rows go apart, the others stand in its contract. Of the two rows of
/// `mixed_ck` Llama's is the first, six launches.
pub(crate) static KERNELS_UNDER_2G: LazyLock<BTreeSet<&'static str>> = LazyLock::new(|| {
    let listed: BTreeSet<String> = catalog().entries.into_iter().map(|e| e.id).collect();
    let entry = |b: &Binary| listed.contains(&format!("coral.mi210/{}", b.entry));
    let apart = [mixed_kv::LAUNCHES, &mixed_ck::LAUNCHES[..6]]
        .into_iter()
        .filter(|all| entry(all[0][0]));
    let inside: BTreeSet<&str> = apart.flatten().map(|builds| builds[0].entry).collect();
    let served = |b: &&&Binary| entry(b) || inside.contains(b.entry);
    code::ALL
        .iter()
        .filter(|b| marks_the_pool(b) != Ok(false))
        .filter(served)
        .map(|b| b.entry)
        .collect()
});

/// What is wrong with `listed` as the launched ones of `builds` that mark the pool. No launch at
/// all is wrong too.
fn misfits(
    builds: &[&Binary],
    launched: &BTreeSet<String>,
    listed: &BTreeSet<&str>,
) -> Vec<String> {
    if launched.is_empty() {
        return vec!["no launched kernel".into()];
    }
    let of = |b: &&Binary| match marks_the_pool(b) {
        Err(why) => Some(why),
        Ok(marked) if marked != listed.contains(b.entry) => Some(format!(
            "{}: K and V are {}marked, against the list",
            b.entry,
            if marked { "" } else { "not " }
        )),
        Ok(_) => None,
    };
    let unlaunched = listed
        .iter()
        .filter(|e| !launched.contains(**e))
        .map(|e| format!("{e}: no plan launches it"));
    builds
        .iter()
        .filter(|b| launched.contains(b.entry))
        .filter_map(of)
        .chain(unlaunched)
        .collect()
}

/// The pool's pages among a plan's parameters.
pub(crate) const PAGES: usize = 0;

/// The one parameter of a fact over nothing else, with its coefficient and the fact's constant.
pub(crate) fn over_one(f: &AssertData) -> Option<(usize, i64, i64)> {
    let AssertData::AllHold {
        rank: 0,
        bounds,
        guards,
        conclusion,
    } = f
    else {
        return None;
    };
    let l = &conclusion.linear;
    match l.terms[..] {
        [(k, VarData::Param(p))]
            if bounds.is_empty()
                && guards.is_empty()
                && conclusion.words.is_empty()
                && l.stride_terms.is_empty() =>
        {
            Some((p.0 as usize, k, l.constant))
        }
        _ => None,
    }
}

/// The plans with every plan's pool at `pages` pages, and every contract's most pages at `most`.
/// The number of contracts' facts met.
fn sized(gpus: u64, pages: i64, most: i64) -> Result<(DeploymentData, usize), String> {
    Ok(limited(plans(gpus)?.deployment.clone(), pages, most))
}

/// `d` with every plan's pool at `pages` pages, and every contract's most pages at `most`; and the
/// facts met.
fn limited(mut d: DeploymentData, pages: i64, most: i64) -> (DeploymentData, usize) {
    d.plans
        .iter_mut()
        .for_each(|p| p.frame.params[PAGES] = (pages, pages));
    let mut met = 0;
    for f in d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.int_pre)
    {
        if let (Some((PAGES, -1, _)), AssertData::AllHold { conclusion, .. }) =
            (over_one(f), &mut *f)
        {
            conclusion.linear.constant = most;
            met += 1;
        }
    }
    (d, met)
}

fn cause(d: &DeploymentData) -> Result<Option<String>, String> {
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    Ok(verify_plan::<LmLibrary>(&model, d).err().map(|e| match e {
        Refusal::Failed { cause, .. } => cause.to_string(),
        other => format!("{other:?}"),
    }))
}

/// Bytes from one page of a layer to the next, on one GPU and on each of two.
fn stride(gpus: u64) -> u64 {
    65_536 / gpus
}

/// The most pages of that pool for a kernel of [`KERNELS_UNDER_2G`].
fn pages_below_2g(gpus: u64) -> i64 {
    pages_in_range32(if gpus == 1 { &HEADS_32_8 } else { &HEADS_16_4 }) as i64
}

/// With every paged kernel under 2 GiB: as many pages as end below 2^31 bytes are taken, one more
/// is refused by the fact. Control: with the kernels' other limit in the contracts, that page more
/// is taken.
#[test]
fn one_page_more_than_a_kernel_takes_is_refused_by_name() -> Result<(), String> {
    for gpus in [1, 2] {
        // The compiled code reads nothing from byte 2^31 - 2 on. At these strides the two bounds
        // are the same pages.
        let (most, by_the_code) = (pages_below_2g(gpus), ((1 << 31) - 2) / stride(gpus) as i64);
        assert_eq!(
            (most, by_the_code),
            (32_768 * gpus as i64 - 1, most),
            "{gpus} GPU(s)"
        );
    }
    std::thread::scope(|s| {
        let runs: Vec<_> = [1, 2]
            .into_iter()
            .flat_map(|gpus| {
                let most = pages_below_2g(gpus);
                let refused = Some(CAUSE_NOT_ARGS_FACT);
                [
                    (gpus, most, most, None),
                    (gpus, most + 1, most, refused),
                    (gpus, most + 1, MAX_PAGES, None),
                    (gpus, MAX_PAGES + 1, MAX_PAGES, refused),
                ]
            })
            .map(|(gpus, pages, most, want)| {
                s.spawn(move || -> Result<(), String> {
                    let (d, met) = sized(gpus, pages, most)?;
                    assert!(met > 0, "no contract bounds the pages");
                    assert_eq!(
                        cause(&d)?.as_deref(),
                        want,
                        "{gpus} GPU(s), {pages} pages, at most {most}"
                    );
                    Ok(())
                })
            })
            .collect();
        runs.into_iter()
            .try_for_each(|r| r.join().map_err(|_| "a verdict panicked".to_string())?)
    })
}

/// A plan that takes the same fact from its upload, as another builder may, passes the plan
/// verifier with a page too many; the check against the kernels' declarations refuses it, since
/// they do not reach that size.
#[test]
fn a_page_limit_stated_by_the_upload_is_refused_by_the_list() -> Result<(), String> {
    let most = pages_below_2g(1);
    let mut d = sized(1, most + 1, most)?.0;
    let mut moved = 0;
    for q in 0..d.plans.len() {
        let states = |c: &ContractData| {
            c.events
                .iter()
                .any(|e| e.launches.iter().any(|l| l.peer.is_some()) && !e.int_post.is_empty())
        };
        let from = d.plans[q]
            .units
            .iter()
            .position(|u| states(&d.contracts[u.contract.0 as usize]));
        let Some(from) = from else { continue };
        let upload = d.plans[q].units[from].contract.0 as usize;
        for u in from + 1..d.plans[q].units.len() {
            let c = d.plans[q].units[u].contract.0 as usize;
            for j in 0..d.contracts[c].events.len() {
                for i in 0..d.contracts[c].events[j].int_pre.len() {
                    let f = d.contracts[c].events[j].int_pre[i].clone();
                    if !matches!(over_one(&f), Some((PAGES, -1, _))) {
                        continue;
                    }
                    let last = d.contracts[upload].events.len() - 1;
                    let posts = &mut d.contracts[upload].events[last].int_post;
                    let at = posts
                        .iter()
                        .position(|p| over_one(p) == over_one(&f))
                        .unwrap_or_else(|| {
                            posts.push(f);
                            posts.len() - 1
                        });
                    d.plans[q].units[u].int_srcs[j].srcs[i] = SrcData::Post {
                        unit: from as u64,
                        event: last as u64,
                        index: at as u64,
                    };
                    moved += 1;
                }
            }
        }
    }
    assert!(moved > 0, "no paged unit");
    assert_eq!(
        cause(&d)?,
        None,
        "the upload states it, so the plan verifier asks no more"
    );
    // Contracts declared up to the most pages that they take: right for a pool of that size, short
    // for this one.
    let mut fits = d.clone();
    fits.plans
        .iter_mut()
        .for_each(|p| p.frame.params[PAGES] = (most, most));
    let origins = origins_of(made_up::origins(&fits)?);
    let model = read::model(&Llama31, config(EIGHT_B)?)?;
    let says = |d: &DeploymentData| {
        verify_deployment::<LmLibrary<made_up::Kernels>>(&model, d, &origins).err()
    };
    assert_eq!(says(&fits), None);
    let why = says(&d);
    let by = matches!(&why, Some(Refusal::Failed { rule: Rule::KernelDeclared, cause, .. }) if *cause == past_its_range());
    assert!(by, "a page too many: {why:?}");
    Ok(())
}

/// The MI210's own kernels: their manifests and their build specs.
const KERNELS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/mi210/kernels/gfx90a"
);

/// The build marks of kernel `entry`'s arguments, in launch order: for each, whether its pointer is
/// `S`. `None` for an entry that Triton did not build. Read by line: the order of the parameters
/// counts.
fn marks(entry: &str) -> Result<Option<Vec<bool>>, String> {
    let Ok(text) = std::fs::read_to_string(format!("{KERNELS}/specs/{entry}.json")) else {
        return Ok(None);
    };
    if !text.contains("\"compiler\": \"triton\"") {
        return Ok(None);
    }
    let (_, params) = text
        .split_once("\"params\": {")
        .ok_or(format!("{entry}: no parameters"))?;
    let (params, _) = params
        .split_once('}')
        .ok_or(format!("{entry}: the parameters do not end"))?;
    // A value in quotes is the type of an argument; any other is a constant of the build and no
    // argument.
    let types = params
        .lines()
        .filter_map(|l| l.trim().trim_end_matches(',').split_once("\": \""))
        .map(|(_, t)| t);
    Ok(Some(
        types
            .map(|t| t.starts_with('*') && t.trim_end_matches('"').ends_with('S'))
            .collect(),
    ))
}

/// The largest value contract `c` lets each of `params` parameters take by its facts over one
/// parameter; `None` for one that it does not bound.
fn largest(c: &ContractData, params: usize) -> Vec<Option<i64>> {
    let facts = || {
        c.events
            .iter()
            .flat_map(|e| &e.int_pre)
            .filter_map(over_one)
    };
    let most = |p: usize| {
        facts()
            .filter(|(q, k, _)| *q == p && *k < 0)
            .map(|(_, k, n)| n / -k)
            .min()
    };
    (0..params).map(most).collect()
}

/// `d` with each plan's parameters up to the largest value that all contracts of the plan take: the
/// plan verifier takes no more. A parameter that none of them bounds stays.
fn at_the_largest(mut d: DeploymentData) -> DeploymentData {
    for p in &mut d.plans {
        let n = p.frame.params.len();
        let own: Vec<_> = p
            .units
            .iter()
            .map(|u| largest(&d.contracts[u.contract.0 as usize], n))
            .collect();
        for (i, range) in p.frame.params.iter_mut().enumerate() {
            let most = own.iter().filter_map(|l| l[i]).min();
            range.1 = most.unwrap_or(range.1).max(range.1);
        }
    }
    d
}

/// Every launch of a kernel of [`KERNELS_UNDER_2G`]: its plan, unit, event and place in the event,
/// in the order of the plans.
fn listed(d: &DeploymentData) -> Vec<[usize; 4]> {
    let codes: Vec<_> = codes()
        .into_iter()
        .filter(|c| KERNELS_UNDER_2G.contains(c.name.as_str()))
        .map(|c| c.digest)
        .collect();
    let mut all = vec![];
    for (q, p) in d.plans.iter().enumerate() {
        for (u, unit) in p.units.iter().enumerate() {
            for (e, event) in d.contracts[unit.contract.0 as usize]
                .events
                .iter()
                .enumerate()
            {
                let of = |(_, l): &(usize, &coral_plan_ir::data::LaunchData)| {
                    codes.iter().any(|c| c[..] == l.digest[..])
                };
                all.extend(
                    event
                        .launches
                        .iter()
                        .enumerate()
                        .filter(of)
                        .map(|(l, _)| [q, u, e, l]),
                );
            }
        }
    }
    all
}

/// The slot of K among the arguments of the attention kernels; V's is the next.
const K_ARG: usize = 2;

/// **The contracts allow just the pages that verified startup allows.** The served pool passes
/// verified startup's check of 32-bit pointers, and so do the plans at the largest sizes that their
/// contracts take, where a plan with a listed kernel has the most pages. One page more is refused
/// at the first launch of a listed kernel, at K. Control: contracts that allow that page more are
/// refused there too.
#[test]
fn startup_takes_the_pages_that_the_contracts_take_and_no_more() -> Result<(), String> {
    let codes = codes();
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let served = i64::from(pages(gpus));
        assert!(
            d.plans
                .iter()
                .all(|p| p.frame.params[PAGES] == (served, served)),
            "{gpus} GPU(s): the served pool"
        );
        assert_eq!(check(d, &codes), Ok(()), "{gpus} GPU(s), {served} pages");

        let most = pages_below_2g(gpus);
        let at = listed(d);
        let [plan, unit, event, launch] = *at.first().ok_or("no plan launches a listed kernel")?;
        let of_listed = |d: &DeploymentData| -> BTreeSet<i64> {
            at.iter()
                .map(|[q, ..]| d.plans[*q].frame.params[PAGES].1)
                .collect()
        };
        let large = at_the_largest(d.clone());
        assert_eq!(
            of_listed(&large),
            BTreeSet::from([most]),
            "{gpus} GPU(s): the contracts' most pages"
        );
        assert_eq!(
            check(&large, &codes),
            Ok(()),
            "{gpus} GPU(s), at the contracts' largest sizes"
        );

        let refused = |d: &DeploymentData| -> Result<(), String> {
            let why = check(d, &codes).err().ok_or("a page too many passes")?;
            let code = why.code.ok_or("no code named")?;
            assert!(
                KERNELS_UNDER_2G.contains(codes[code].name.as_str()),
                "{}",
                codes[code].name
            );
            let cause =
                "a buffer ends more than 2147483646 bytes past a pointer with 32-bit offsets";
            let place = ArgumentRefusal {
                cause,
                plan,
                unit,
                event,
                launch,
                code: Some(code),
                slot: Some(K_ARG),
                bytes: Some(1 << 31),
                multiple_of: None,
            };
            assert_eq!(why, place, "{gpus} GPU(s)");
            Ok(())
        };
        refused(&sized(gpus, most + 1, most)?.0)?;
        let loose = at_the_largest(sized(gpus, served, most + 1)?.0);
        assert_eq!(
            of_listed(&loose),
            BTreeSet::from([most + 1]),
            "{gpus} GPU(s): a page more allowed"
        );
        refused(&loose)?;
    }
    Ok(())
}

/// **The marks that verified startup reads are the build's**: for each kernel that a plan launches,
/// the manifest marks just the pointers that the spec has an `S` on, where Triton built it, and
/// none where another compiler did. A kernel built by Triton without a spec, or a spec without such
/// a manifest, fails by name. And [`KERNELS_UNDER_2G`] is just the launched kernels that mark K and
/// V: one that is missing has no page limit asked of it, and one that no plan runs has a limit for
/// nothing.
#[test]
fn the_launched_kernels_have_the_marks_of_their_builds() -> Result<(), String> {
    let mut launched = BTreeSet::new();
    for gpus in [1, 2] {
        let events = plans(gpus)?
            .deployment
            .contracts
            .iter()
            .flat_map(|c| &c.events);
        launched.extend(events.flat_map(|e| &e.launches).map(|l| l.digest.clone()));
    }
    let (mut marked, mut names) = (0, BTreeSet::new());
    for c in codes().iter().filter(|c| launched.contains(&c.digest[..])) {
        names.insert(c.name.clone());
        let (name, spec) = (&c.name, marks(&c.name)?);
        // A pick of the vendor's library: its manifest lies elsewhere and marks nothing.
        let told: Vec<bool> = c.slots.iter().map(|a| a.kind == NEAR).collect();
        if name.starts_with("lt_") {
            assert_eq!(spec, None, "{name}: a spec of Triton's, and no manifest");
            assert!(!told.contains(&true), "{name}");
            continue;
        }
        let text = std::fs::read_to_string(format!("{KERNELS}/manifests/{name}.manifest"));
        let text = text.map_err(|e| format!("{name}: {e}"))?;
        let want = if text
            .lines()
            .any(|l| l.starts_with("provenance compiler triton "))
        {
            // The compiled kernel has two more arguments, which it never reads.
            let built =
                spec.ok_or_else(|| format!("{name}: built by Triton, and no spec says so"))?;
            built.into_iter().chain([false; 2]).collect()
        } else {
            assert_eq!(
                spec, None,
                "{name}: a spec of Triton's, and a manifest of another compiler"
            );
            vec![false; told.len()]
        };
        assert_eq!(told, want, "{name}");
        marked += told.iter().filter(|m| **m).count();
    }
    println!(
        "{marked} marked pointers in {} launched kernels and picks",
        names.len()
    );
    assert!(marked > 0);
    assert_eq!(
        misfits(code::ALL, &names, &KERNELS_UNDER_2G),
        Vec::<String>::new()
    );
    assert_eq!(
        misfits(code::ALL, &BTreeSet::new(), &BTreeSet::new()),
        ["no launched kernel"]
    );
    for e in KERNELS_UNDER_2G.iter() {
        // Planted: the name taken out of the list, the kernel launched by no plan, and the mark on
        // V gone.
        let without = |all: &BTreeSet<&'static str>| {
            all.iter()
                .copied()
                .filter(|n| n != e)
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            misfits(code::ALL, &names, &without(&KERNELS_UNDER_2G)),
            [format!("{e}: K and V are marked, against the list")]
        );
        let idle = names.iter().filter(|n| n != e).cloned().collect();
        assert_eq!(
            misfits(code::ALL, &idle, &KERNELS_UNDER_2G),
            [format!("{e}: no plan launches it")]
        );
        let mut half = **code::ALL
            .iter()
            .find(|b| b.entry == *e)
            .ok_or("a build of the table")?;
        let unmarked = |p: &BinaryParam| BinaryParam {
            range32: p.range32 && p.name != "value_cache_ptr",
            ..*p
        };
        half.params = half.params.iter().map(unmarked).collect::<Vec<_>>().leak();
        assert_eq!(
            misfits(&[&half], &names, &KERNELS_UNDER_2G),
            [format!("{e}: one of K and V is marked")]
        );
        assert!(
            marks(e)?.is_some_and(|m| m[K_ARG] && m[K_ARG + 1]),
            "{e}: K and V are not marked"
        );
    }
    Ok(())
}
