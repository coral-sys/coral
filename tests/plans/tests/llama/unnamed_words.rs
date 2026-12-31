//! **Words that a launch reads and nobody names** (`unnamed`), in every contract that the Llama 3.1
//! 8B plans run on one and on two MI210s and on one H100. A contract promises its result whatever
//! such a word holds. Rows past the live ones may have such words, and a test of the kernel puts
//! junk there. No test does so in a live row, so no contract may have one there, of this model or
//! of the next.
//!
//! Asked of the contracts that run a kernel, and of a buffer in which some entry fact names a word:
//! a table of words. A table without any fact is not told from other values here.
use crate::plans;
use coral_test_plans::contracts::runs_kernel;
use coral_plan_ir::data::{kind_width, AssertData, ContractData, LinearData, PlanData, VarData};
use coral_plan_ir::ids::PlanIx;
use coral_plan_devices::contract_bytes::key_bytes;
use coral_tcb::digest::sha256;
use coral_test_plans::h100;
use coral_test_plans::llama::EIGHT_B;
use coral_test_plans::read::ReadPlans;
use std::collections::{BTreeMap, BTreeSet};

/// Bytes that an event reads: the event, the buffer and the first byte.
type Place = (usize, u64, i64);

/// Parameters by their numbers in the plan.
type Ints = BTreeMap<u64, i64>;

/// Bytes, as runs from a first byte to the one after the last, in order and apart.
#[derive(Debug, PartialEq)]
struct Bytes(Vec<(i64, i64)>);

impl Bytes {
    fn of(mut runs: Vec<(i64, i64)>) -> Bytes {
        runs.sort_unstable();
        let mut all: Vec<(i64, i64)> = vec![];
        for (first, end) in runs {
            match all.last_mut() {
                Some(last) if first <= last.1 => last.1 = last.1.max(end),
                _ => all.push((first, end)),
            }
        }
        Bytes(all)
    }

    /// Those of them that are not among `others`.
    fn without(&self, others: &Bytes) -> Bytes {
        let mut left = vec![];
        for &(mut first, end) in &self.0 {
            let from = others.0.partition_point(|o| o.1 <= first);
            for o in others.0[from..].iter().take_while(|o| o.0 < end) {
                if first < o.0 {
                    left.push((first, o.0));
                }
                first = o.1;
            }
            if first < end {
                left.push((first, end));
            }
        }
        Bytes(left)
    }
}

/// The runs of the elements of `width` bytes that begin at `unit` times `l`, over the box `bounds`.
/// A side of the box along which they touch makes a run longer, any other one makes more runs: a
/// table of a million words is one run.
fn runs(
    l: &LinearData,
    bounds: &[LinearData],
    unit: i64,
    width: u64,
    ints: &Ints,
) -> Result<Vec<(i64, i64)>, String> {
    let at_zero = |l: &LinearData| -> Result<i64, String> {
        l.terms.iter().try_fold(l.constant, |s, (k, v)| match v {
            VarData::Dim(_) => Ok(s),
            VarData::Param(p) => Ok(s + k * ints.get(&p.0).ok_or("a parameter without a value")?),
            _ => Err("a term of the item".to_string()),
        })
    };
    if !l.stride_terms.is_empty()
        || bounds
            .iter()
            .any(|b| b.terms.iter().any(|(_, v)| matches!(v, VarData::Dim(_))))
    {
        return Err("a box or an offset of another form".into());
    }
    let mut sides = vec![];
    for (d, b) in (0u64..).zip(bounds) {
        let step: i64 = l
            .terms
            .iter()
            .filter(|(_, v)| matches!(v, VarData::Dim(x) if *x == d))
            .map(|(k, _)| k)
            .sum();
        sides.push((step * unit, at_zero(b)?));
    }
    if sides.iter().any(|(_, n)| *n < 1) {
        return Ok(vec![]);
    }
    sides.sort_unstable_by_key(|(step, _)| step.abs());
    let first = at_zero(l)? * unit;
    let mut all = vec![(first, first + width as i64)];
    for (step, n) in sides {
        let far = step * (n - 1);
        match all[..] {
            [(first, end)] if step.abs() <= end - first => {
                all = vec![(first + far.min(0), end + far.max(0))]
            }
            _ => {
                all = (0..n)
                    .flat_map(|x| all.iter().map(move |r| (r.0 + step * x, r.1 + step * x)))
                    .collect()
            }
        }
    }
    Ok(all)
}

/// The bytes of buffer `b` that an entry fact names a word at, or an input has an element at.
fn told(c: &ContractData, b: u64, ints: &Ints) -> Result<Bytes, String> {
    let mut all = vec![];
    for f in c.events.iter().flat_map(|e| &e.int_pre) {
        let AssertData::AllHold {
            bounds, conclusion, ..
        } = f
        else {
            continue;
        };
        for (_, w) in conclusion.words.iter().filter(|(_, w)| w.buffer.0 == b) {
            let k = kind_width(&w.kind);
            all.extend(runs(&w.index, bounds, k as i64, k, ints)?);
        }
    }
    for p in &c.inputs {
        for x in p
            .view
            .cells
            .iter()
            .filter(|x| x.buffer.0 == b && x.offset.words.is_empty())
        {
            all.extend(runs(&x.offset.linear, &p.view.bounds, 1, x.width, ints)?);
        }
    }
    Ok(Bytes::of(all))
}

/// The bytes that an event reads in a buffer some fact names a word of, and that nobody names at
/// `ints`: whether some are named at `most`, and the others, each run as its event, buffer and
/// first byte.
fn unnamed(c: &ContractData, ints: &Ints, most: &Ints) -> Result<(bool, Vec<Place>), String> {
    let of_fact = |f: &AssertData| match f {
        AssertData::AllHold { conclusion, .. } => {
            conclusion.words.iter().map(|(_, w)| w.buffer.0).collect()
        }
        _ => vec![],
    };
    let tables: BTreeSet<u64> = c
        .events
        .iter()
        .flat_map(|e| &e.int_pre)
        .flat_map(of_fact)
        .collect();
    let (mut past, mut nobody) = (false, vec![]);
    for b in tables {
        let (now, full) = (told(c, b, ints)?, told(c, b, most)?);
        for (e, event) in c.events.iter().enumerate() {
            let mut read = vec![];
            for (v, x) in event
                .reads
                .iter()
                .flat_map(|v| v.cells.iter().map(move |x| (v, x)))
            {
                if x.buffer.0 != b {
                    continue;
                }
                if !x.offset.words.is_empty() {
                    return Err(format!(
                        "event {e} finds a word of buffer {b} by another word"
                    ));
                }
                read.extend(runs(&x.offset.linear, &v.bounds, 1, x.width, ints)?);
            }
            let open = Bytes::of(read).without(&now);
            let left = open.without(&full);
            past |= open != left;
            nobody.extend(left.0.into_iter().map(|(first, _)| (e, b, first)));
        }
    }
    Ok((past, nobody))
}

/// The digest of contract `c` of plan `q`, which contracts of several plans share.
fn digest(p: &ReadPlans, q: u64, c: &ContractData) -> Result<[u8; 32], String> {
    Ok(sha256(
        &key_bytes(&p.deployment, PlanIx(q), c).ok_or("no key")?,
    ))
}

/// The parameter that says how many live rows `c` has; none where the contract has a constant
/// number of them.
fn live_rows(c: &ContractData) -> Result<Option<u64>, String> {
    let l = &c.items.linear;
    match l.terms.as_slice() {
        _ if !c.items.words.is_empty() || !l.stride_terms.is_empty() => {
            Err("a row count of a word or a stride".into())
        }
        [] => Ok(None),
        [(1, VarData::Param(p))] if l.constant == 0 => Ok(Some(p.0)),
        _ => Err("a row count that is no parameter and no constant".into()),
    }
}

/// The parameters of `plan` at the largest values of its ranges, with the least and with the most
/// live rows of contract `c`.
fn sizes(plan: &PlanData, c: &ContractData) -> Result<[Ints; 2], String> {
    let live = live_rows(c)?;
    let at = |least: bool| {
        let of = (0u64..).zip(&plan.frame.params);
        of.map(|(p, (low, high))| {
            (
                p,
                if least && live == Some(p) {
                    (*low).max(1)
                } else {
                    *high
                },
            )
        })
        .collect()
    };
    Ok([at(true), at(false)])
}

/// Whether some entry fact of `c` is about a word.
fn has_table(c: &ContractData) -> bool {
    let of_word = |f: &AssertData| matches!(f, AssertData::AllHold { conclusion, .. } if !conclusion.words.is_empty());
    c.events.iter().flat_map(|e| &e.int_pre).any(of_word)
}

/// **No launch of the plans `p` reads a word that nobody names**, but in rows past the live ones.
/// It says how many contracts do that.
fn all_named(what: &str, p: &ReadPlans) -> Result<(), String> {
    let d = &p.deployment;
    let (mut seen, mut spare) = (BTreeSet::new(), BTreeSet::new());
    for (q, plan) in (0u64..).zip(&d.plans) {
        for u in &plan.units {
            let c = d
                .contracts
                .get(u.contract.0 as usize)
                .ok_or("a unit names no contract")?;
            if !has_table(c) || !runs_kernel(d, c) {
                continue;
            }
            // One contract may stand in several plans, each with its own ranges.
            let digest = digest(p, q, c)?;
            if !seen.insert((digest, plan.frame.params.clone())) {
                continue;
            }
            let at = |e: String| format!("{what}, contract {}: {e}", u.contract.0);
            let [least, most] = sizes(plan, c).map_err(at)?;
            for ints in [&least, &most] {
                let (past, nobody) = unnamed(c, ints, &most).map_err(at)?;
                assert_eq!(
                    nobody,
                    [],
                    "{what}, contract {}: read in a live row and named by nobody",
                    u.contract.0
                );
                if past {
                    spare.insert(digest);
                }
            }
        }
    }
    println!(
        "UNNAMED-WORDS {what}: {} contracts with a fact on a word, {} read words past the live rows",
        seen.iter().map(|x| x.0).collect::<BTreeSet<_>>().len(),
        spare.len()
    );
    assert!(!seen.is_empty(), "{what}: no contract was asked");
    Ok(())
}

#[test]
fn a_launch_on_one_mi210_reads_named_words_alone() -> Result<(), String> {
    all_named("one MI210", plans(1)?)
}

#[test]
fn a_launch_on_two_mi210s_reads_named_words_alone() -> Result<(), String> {
    all_named("two MI210s", plans(2)?)
}

#[test]
fn a_launch_on_one_h100_reads_named_words_alone() -> Result<(), String> {
    all_named(
        "one H100",
        &h100::plans_of(EIGHT_B, &(coral_llama31_h100::H100.catalog)(), h100::PAGES)?,
    )
}

/// Planted: one read of a table of words begins a word early. The same question finds the word
/// before the first, which nobody names.
#[test]
fn a_launch_that_reads_a_word_beside_the_named_ones_is_told() -> Result<(), String> {
    let p = plans(1)?;
    let d = &p.deployment;
    let of = |(q, plan): (usize, &'static PlanData)| {
        plan.units.iter().map(move |u| (q, u.contract.0 as usize))
    };
    let (q, i) = (0..)
        .zip(&d.plans)
        .flat_map(of)
        .find(|(_, i)| has_table(&d.contracts[*i]) && runs_kernel(d, &d.contracts[*i]))
        .ok_or("no table")?;
    let mut c = d.contracts[i].clone();
    let [_, most] = sizes(&d.plans[q], &c)?;
    assert_eq!(unnamed(&c, &most, &most)?.1, []);
    let named = |f: &AssertData| match f {
        AssertData::AllHold { conclusion, .. } => conclusion.words.first().map(|(_, w)| w.buffer.0),
        _ => None,
    };
    let b = c.events[0]
        .int_pre
        .iter()
        .find_map(named)
        .ok_or("no word")?;
    let mut cells = c.events[0].reads.iter_mut().flat_map(|v| &mut v.cells);
    let x = cells
        .find(|x| x.buffer.0 == b)
        .ok_or("the launch reads no such word")?;
    x.offset.linear.constant -= x.width as i64;
    let (_, nobody) = unnamed(&c, &most, &most)?;
    println!("{nobody:?}");
    assert_eq!(nobody.len(), 1, "the word before the first");
    Ok(())
}
