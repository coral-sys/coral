//! **What a contract says that a collective reads and writes is what the collective does**, for
//! every call that a plan of two GPUs has: a sum its own count in place, a gather one block from
//! each GPU and the block of each GPU on both. The library moves that many bytes whatever the
//! contract says, and the plan check goes by the contract. The call's own words give the number:
//! the count that it is given, the type that its manifest says, and the number of GPUs. Each is
//! asked with every live count at its most and with every one at 1, and an event of a call writes
//! no other buffer. A contract that no plan here has is not asked.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_contract_scaffold::launch_table::{call_of, CollOp, FLOAT32, RCCL_BFLOAT16, RCCL_INT32};
use coral_llama31_h100::H100_TWO;
use coral_model_llama31::{tp2::HALVES, Llama31};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_ir::data::{
    ArgData, DeploymentData, EventData, FrameData, LaunchData, LinearData, VarData, ViewData,
};
use coral_plan_ir::ids::ParamIx;
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, gemma3_27b, h100, llama};
use std::collections::{BTreeMap, BTreeSet};

/// The entry of a collective, by its launch digest. Entries of one collective and one type have one
/// digest, whatever their width.
fn entry(digest: &[u8]) -> &'static str {
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let of = [
        coral_kernel_h100::launch_digests::LAUNCH_DIGESTS,
        coral_kernel_mi210::launch_digests::LAUNCH_DIGESTS,
    ];
    of.into_iter()
        .flatten()
        .find(|(_, d)| *d == hex)
        .unwrap_or_else(|| panic!("no entry has the digest {hex}"))
        .0
}

/// The collective of that digest and the type of its elements, as its manifest says them. It is of
/// [`GPUS`] ranks.
fn call(digest: &[u8]) -> (CollOp, i32) {
    let entry = entry(digest);
    let (op, dtype, ranks) = call_of(entry).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(ranks as usize, GPUS, "{entry}: the ranks");
    (op, dtype)
}

/// The value of each live count that a call is asked at.
type Counts = Vec<i64>;

/// Every live count of `f` at its most, and every one at 1, or as near as its range goes.
fn both_ends(f: &FrameData) -> [Counts; 2] {
    let ones = f
        .params
        .iter()
        .map(|(least, most)| 1.clamp(*least, *most))
        .collect();
    [f.params.iter().map(|p| p.1).collect(), ones]
}

/// `l` at the live counts `at`.
fn value(l: &LinearData, at: &Counts) -> i64 {
    assert!(l.stride_terms.is_empty(), "a size with a stride");
    let term = |(by, v): &(i64, VarData)| match v {
        VarData::Param(p) => by * at[p.0 as usize],
        _ => panic!("a size by a coordinate"),
    };
    l.constant + l.terms.iter().map(term).sum::<i64>()
}

/// The first byte, the end and the number of bytes of the cells of buffer `b` in `views`. A byte
/// that two of them name counts once; each cell's own bytes lie side by side.
fn bytes(views: &[ViewData], b: u64, at: &Counts) -> [i64; 3] {
    let mut runs = vec![];
    for v in views {
        let sizes: Vec<i64> = v.bounds.iter().map(|n| value(n, at)).collect();
        for c in v.cells.iter().filter(|c| c.buffer.0 == b) {
            assert!(
                c.offset.words.is_empty() && v.guards.is_empty(),
                "a collective's bytes lie by a list"
            );
            let first = c.offset.linear.constant;
            let mut steps = vec![0; sizes.len()];
            for (by, x) in &c.offset.linear.terms {
                let VarData::Dim(d) = x else {
                    panic!("a cell of a collective by a live count")
                };
                steps[*d as usize] += by;
            }
            // From the innermost dimension out, each goes on where the ones inside it end.
            let mut dims: Vec<_> = steps
                .into_iter()
                .zip(&sizes)
                .filter(|(_, n)| **n > 1)
                .collect();
            dims.sort_unstable();
            let long = dims.into_iter().fold(c.width as i64, |long, (by, n)| {
                assert_eq!(
                    by, long,
                    "the bytes of a collective's view lie apart, or on each other"
                );
                long * n
            });
            runs.push((first, first + long));
        }
    }
    runs.sort_unstable();
    runs.into_iter()
        .fold([i64::MAX, 0, 0], |[least, end, n], (from, to)| {
            [
                least.min(from),
                end.max(to),
                n + (to - from.max(end)).max(0),
            ]
        })
}

/// The GPUs that every plan here is built for: the number that the library's communicator has. A
/// contract is not asked for it.
const GPUS: usize = 2;

/// A buffer, and there the first byte, the end and the number of bytes.
type Moved = (u64, [i64; 3]);

/// What the library reads at launch `l` and what it writes.
fn moved(l: &LaunchData, at: &Counts) -> [Moved; 2] {
    let (op, dtype) = call(&l.digest);
    let wide = match dtype {
        RCCL_BFLOAT16 => 2,
        FLOAT32 | RCCL_INT32 => 4,
        other => panic!("{}: a type of code {other}", entry(&l.digest)),
    };
    let of = |buffer: u64, offset: &LinearData, n: i64| {
        let first = value(offset, at);
        (buffer, [first, first + n, n])
    };
    match &l.args[..] {
        [ArgData::Ptr {
            buffer: from,
            offset: a,
        }, ArgData::Ptr {
            buffer: to,
            offset: b,
        }, ArgData::Scalar { value: n, .. }]
            if op == CollOp::AllGather =>
        {
            let block = value(&n.linear, at) * wide;
            [
                of(from.0, &a.linear, block),
                of(to.0, &b.linear, block * GPUS as i64),
            ]
        }
        [ArgData::Ptr { buffer, offset }, ArgData::Scalar { value: n, .. }]
            if op == CollOp::AllReduceSum =>
        {
            [of(buffer.0, &offset.linear, value(&n.linear, at) * wide); 2]
        }
        _ => panic!("{}: say here what it reads and writes", entry(&l.digest)),
    }
}

/// What the contract of event `e` says otherwise than its calls do, at the live counts `at`.
fn otherwise(e: &EventData, at: &Counts) -> Vec<String> {
    let mut wrong = vec![];
    let mut got = BTreeSet::new();
    for l in e.launches.iter() {
        let [reads, writes] = moved(l, at);
        got.insert(writes.0);
        for (what, views, (buffer, does)) in
            [("reads", &e.reads, reads), ("writes", &e.writes, writes)]
        {
            let said = bytes(views, buffer, at);
            if said != does {
                wrong.push(format!(
                    "{} on GPU {} {what} {does:?}, said {said:?}",
                    entry(&l.digest),
                    l.rank
                ));
            }
        }
    }
    let said: BTreeSet<u64> = e
        .writes
        .iter()
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer.0)
        .collect();
    if said != got {
        wrong.push(format!("the calls write buffers {got:?}, said {said:?}"));
    }
    wrong
}

/// The events of `d` that are calls: the plan, the contract and the event, each once a plan.
fn calls(d: &DeploymentData) -> Vec<[usize; 3]> {
    let mut all = BTreeSet::new();
    for (q, p) in d.plans.iter().enumerate() {
        for c in p.units.iter().map(|u| u.contract.0 as usize) {
            for (n, e) in d.contracts[c].events.iter().enumerate() {
                let on: Vec<bool> = e.launches.iter().map(|l| l.comm.is_some()).collect();
                if on.contains(&true) {
                    let gpus: BTreeSet<u64> = e.launches.iter().map(|l| l.device).collect();
                    assert!(
                        !on.contains(&false) && gpus.len() == GPUS,
                        "a call is on each GPU, and alone in its event"
                    );
                    all.insert([q, c, n]);
                }
            }
        }
    }
    all.into_iter().collect()
}

/// Each call of `d` does what its contract says, and there are calls of `kinds` entries.
fn check_calls(what: &str, d: &DeploymentData, kinds: usize) {
    let mut seen: BTreeMap<(&str, i64), (usize, Vec<String>)> = BTreeMap::new();
    for [q, c, n] in calls(d) {
        let e = &d.contracts[c].events[n];
        let ends = both_ends(&d.plans[q].frame);
        let one = seen
            .entry((
                entry(&e.launches[0].digest),
                moved(&e.launches[0], &ends[0])[1].1[2],
            ))
            .or_default();
        one.0 += 1;
        one.1.extend(ends.iter().flat_map(|at| otherwise(e, at)));
    }
    for ((name, n), (events, wrong)) in &seen {
        println!(
            "{what}: {name} writes {n} bytes on each GPU; contracts {events}, said otherwise {} {:?}",
            wrong.len(),
            wrong.first()
        );
    }
    let names: BTreeSet<_> = seen.keys().map(|(name, _)| name).collect();
    assert_eq!(names.len(), kinds, "{what}: {names:?}");
    assert!(
        seen.values().all(|(_, wrong)| wrong.is_empty()),
        "{what}: a contract says something else than a call does"
    );
}

#[test]
fn of_llama_on_two_mi210s() -> Result<(), String> {
    check_calls(
        "Llama 3.1 8B on two MI210s",
        &llama::plans(2)?.deployment,
        2,
    );
    Ok(())
}

#[test]
fn of_gemma_on_two_mi210s() -> Result<(), String> {
    check_calls(
        "Gemma 3 27B on two MI210s",
        &gemma3_27b::whole()?.deployment,
        2,
    );
    Ok(())
}

#[test]
fn of_llama_on_two_h100s() -> Result<(), String> {
    let model = Llama31
        .read(config(llama::EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?;
    let mut at = h100::placement(2 * h100::PAGES);
    at.devices.push(at.devices[0] + 1);
    let p = plans_on_gpus(
        &model,
        &Parallelism::of(&[2], &HALVES),
        &(H100_TWO.catalog)(),
        &at,
    )
    .map(ReadPlans::from);
    let d = p.map_err(|e| format!("{e:?}"))?.deployment;
    check_calls("Llama 3.1 8B on two H100s", &d, 2);
    // The gather of the words of the plan with more than one row: of one there is no smaller count
    // to tell a bound from.
    let rows = |[q, ..]: &[usize; 3]| {
        let most = d.plans[*q].frame.params.iter().map(|p| p.1);
        most.filter(|most| *most > 1).min()
    };
    let gathers = |[_, c, n]: &[usize; 3]| {
        call(&d.contracts[*c].events[*n].launches[0].digest).0 == CollOp::AllGather
    };
    let words = |[_, c, n]: &[usize; 3]| match d.contracts[*c].events[*n].launches[0].args.last() {
        Some(ArgData::Scalar { value, .. }) => value.linear.constant,
        _ => panic!("a call without a count"),
    };
    let (at, rows) = calls(&d)
        .into_iter()
        .filter(gathers)
        .find_map(|at| {
            rows(&at)
                .filter(|n| words(&at) == n * 64_128)
                .map(|n| (at, n))
        })
        .ok_or("no gather of the words of several rows")?;
    each_fault_of_a_gather_is_seen(&d, at, rows, 64_128);
    Ok(())
}

/// Planted in one gather, of `words` words of each of `rows` rows, one at a time. In the contract:
/// the first GPU's block alone, the rows in use alone, one more buffer that is written, half of
/// what a GPU sends, and one quarter of what comes said twice in the place of another. In the call:
/// a word a row less, so that the last words stay behind.
fn each_fault_of_a_gather_is_seen(
    d: &DeploymentData,
    [q, c, n]: [usize; 3],
    rows: i64,
    words: i64,
) {
    assert!(
        d.plans[q].frame.params.iter().any(|p| p.1 == rows),
        "a step of {rows} rows"
    );
    let ends = both_ends(&d.plans[q].frame);
    let good = &d.contracts[c].events[n];
    // How many things are said otherwise at each end of the live counts.
    let planted = |plant: &dyn Fn(&mut EventData)| {
        let mut e = good.clone();
        plant(&mut e);
        ends.each_ref().map(|at| otherwise(&e, at).len())
    };
    assert_eq!(planted(&|_| {}), [0, 0], "nothing planted");
    let first_block =
        |e: &mut EventData| e.writes.iter_mut().for_each(|v| v.bounds[0].constant /= 2);
    assert_eq!(
        planted(&first_block),
        [2, 2],
        "the first block alone, on each GPU"
    );
    // A count of the plan in the place of a fixed bound of the view: the same number at its most,
    // and less at 1.
    let counts = d.plans[q]
        .frame
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.1, i))
        .filter(|p| p.0 > 1);
    let (most, live) = counts.min().expect("a live count");
    let in_use = |e: &mut EventData| {
        for v in &mut e.writes {
            let whole = v.bounds[0].constant;
            let (by, rest) = (whole / most, whole % most);
            v.bounds[0] = LinearData {
                constant: rest,
                terms: vec![(by, VarData::Param(ParamIx(live as u64)))],
                stride_terms: vec![],
            };
        }
    };
    assert_eq!(
        planted(&in_use),
        [0, 2],
        "the rows in use alone, on each GPU"
    );
    let one_more = |e: &mut EventData| e.writes.push(e.reads[0].clone());
    assert_eq!(planted(&one_more), [1, 1], "one more buffer");
    let half_sent = |e: &mut EventData| e.reads[0].bounds[0].constant /= 2;
    assert_eq!(planted(&half_sent), [1, 1], "half of what one GPU sends");
    let a_word_less = |e: &mut EventData| {
        for l in e.launches.iter_mut() {
            let Some(ArgData::Scalar { value, .. }) = l.args.last_mut() else {
                panic!("a call without a count")
            };
            assert_eq!(value.linear.constant, rows * words, "{words} words a row");
            value.linear.constant -= rows;
        }
    };
    // Each GPU reads less than is said, and gets less.
    assert_eq!(planted(&a_word_less), [4, 4], "a word a row less");
    // The first byte, the end and the sum of the sizes are the right ones here.
    let a_quarter_twice = |e: &mut EventData| {
        let quarter = |v: &ViewData, at: i64| {
            let mut v = v.clone();
            v.bounds[0].constant /= 4;
            let long = v.bounds[0].constant;
            for c in &mut v.cells {
                c.offset.linear.constant += at * long * c.offset.linear.terms[0].0;
            }
            v
        };
        e.writes = e
            .writes
            .iter()
            .flat_map(|v| [0, 0, 2, 3].map(|at| quarter(v, at)))
            .collect();
    };
    assert_eq!(
        planted(&a_quarter_twice),
        [2, 2],
        "one quarter twice and another left out, on each GPU"
    );
}
