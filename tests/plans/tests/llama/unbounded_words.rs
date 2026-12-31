//! **Whole numbers that a kernel is handed and that no fact bounds** ([`unbounded_columns`]), in
//! every contract that the real Llama 3.1 8B plans run on one and on two MI210s. The plan verifier
//! asks for the range of a word that says where a launch reads or writes. Of a number that an
//! operator takes as its value it asks nothing, though a kernel may use it as an index: a run then
//! cannot be made at its largest, and nobody would be told.
use crate::plans;
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_plan_ir::data::{
    kind_width, AssertData, ContractData, LinearData, PortData, VarData, WordData,
};
use coral_graph_ir::list;
use coral_plan_ir::plugin::codec::NumberFormat;
use coral_plan_ir::plugin::library::format_of_exec;
use coral_test_plans::contracts::runs_kernel;
use coral_spec::model::value::{CodecIx, WordKindData};
use std::collections::BTreeSet;

/// The number formats a Llama server links.
type Codecs = list![Bf16, F32, I32, I64, U32];

/// The value of `l` at the point `x` of its box; `None` for a form of the item number, a parameter
/// with no value or a number past 64 bits.
fn evaluate(l: &LinearData, x: &[i64], ints: &[Option<i64>]) -> Option<i64> {
    let param = |p: u64| ints.get(usize::try_from(p).ok()?).copied().flatten();
    let point = |d: u64| x.get(usize::try_from(d).ok()?).copied();
    let sum = l.terms.iter().try_fold(l.constant, |sum, (k, v)| match v {
        VarData::Param(p) => sum.checked_add(k.checked_mul(param(p.0)?)?),
        VarData::Dim(d) => sum.checked_add(k.checked_mul(point(*d)?)?),
        VarData::ItemDiv(_) | VarData::ItemMod(_) => None,
    });
    l.stride_terms.iter().try_fold(sum?, |sum, (d, p)| {
        sum.checked_add(point(*d)?.checked_mul(param(*p)?)?)
    })
}

/// The points of the box `n` whose coordinates are each the first, the second or the last.
fn edges(n: &[i64]) -> Vec<Vec<i64>> {
    n.iter().fold(vec![vec![]], |xs, n| {
        let of: BTreeSet<i64> = [0, 1, n - 1]
            .into_iter()
            .filter(|x| (0..*n).contains(x))
            .collect();
        xs.iter()
            .flat_map(|x| of.iter().map(move |i| [&x[..], &[*i]].concat()))
            .collect()
    })
}

/// Whether `index` takes the value `want` at a point of the box `n`: the longest coordinate is
/// solved for, the others tried.
fn takes(index: &LinearData, n: &[i64], ints: &[Option<i64>], want: i64) -> Option<bool> {
    let Some(long) = (0..n.len()).max_by_key(|i| n[*i]) else {
        return Some(evaluate(index, &[], ints)? == want);
    };
    let mut others = vec![vec![]];
    for (i, n) in n.iter().enumerate() {
        let of = 0..if i == long { 1 } else { *n };
        others = others
            .iter()
            .flat_map(|x: &Vec<i64>| of.clone().map(move |v| [&x[..], &[v]].concat()))
            .collect();
    }
    for mut x in others {
        let first = evaluate(index, &x, ints)?;
        x[long] = 1;
        let step = evaluate(index, &x, ints)? - first;
        let left = want - first;
        if left == 0 && n[long] > 0
            || step != 0 && left % step == 0 && (0..n[long]).contains(&(left / step))
        {
            return Some(true);
        }
    }
    Some(false)
}

/// A word that a fact without a guard bounds from above by a sum of parameters with no negative
/// factor, with the box of the fact.
type Bounded<'a> = (&'a [LinearData], &'a WordData);

/// The words that the entry facts of the first event of `c` bound from above: an input is read by
/// them.
fn bounded<'a>(c: &'a ContractData) -> Vec<Bounded<'a>> {
    let one = |f: &'a AssertData| match f {
        // A fact whose rank is not its number of sides has no point, and says nothing.
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } if guards.is_empty()
            && *rank == bounds.len() as u64
            && conclusion.linear.stride_terms.is_empty() =>
        {
            let by_sizes = conclusion
                .linear
                .terms
                .iter()
                .all(|(k, v)| *k >= 0 && matches!(v, VarData::Param(_)));
            match &conclusion.words[..] {
                [(k, w)] if *k < 0 && by_sizes => Some((bounds.as_slice(), w)),
                _ => None,
            }
        }
        _ => None,
    };
    c.events
        .first()
        .into_iter()
        .flat_map(|e| &e.int_pre)
        .filter_map(one)
        .collect()
}

/// The columns of input port `p` (the points of its last coordinate) with an element that none of
/// `words` bounds, at the parameters `ints`: over every cell, at the edges of the other
/// coordinates. `None` for a form that this cannot read.
fn unbounded_columns(
    p: &PortData,
    words: &[Bounded<'_>],
    ints: &[Option<i64>],
) -> Option<Vec<i64>> {
    let size = |bounds: &[LinearData]| {
        bounds
            .iter()
            .map(|b| evaluate(b, &[], ints))
            .collect::<Option<Vec<i64>>>()
    };
    let words: Vec<_> = words
        .iter()
        .map(|(bounds, w)| Some((size(bounds)?, *w)))
        .collect::<Option<_>>()?;
    let n = size(&p.view.bounds)?;
    let (last, n) = n.split_last()?;
    let mut out = Vec::new();
    for column in 0..*last {
        let mut all = true;
        for x in edges(n).into_iter().map(|x| [&x[..], &[column]].concat()) {
            for cell in &p.view.cells {
                if !cell.offset.words.is_empty() {
                    return None;
                }
                let byte = evaluate(&cell.offset.linear, &x, ints)?;
                let mut any = false;
                // A narrower word leaves the rest of the element without a bound.
                let of_cell =
                    |w: &WordData| w.buffer == cell.buffer && kind_width(&w.kind) == cell.width;
                for (n, w) in words.iter().filter(|(_, w)| of_cell(w)) {
                    let width = cell.width as i64;
                    any |= byte % width == 0 && takes(&w.index, n, ints, byte / width)?;
                }
                all &= any;
            }
        }
        if !all {
            out.push(column);
        }
    }
    Some(out)
}

/// A change of a fact, by what it makes of it.
type Weaker = (&'static str, fn(&mut AssertData));

/// Three changes after which a fact bounds no element of a port, though it still names the port's
/// first byte: made to be over one byte of each word, given a rank that is not its number of sides,
/// or made to hang on a stride.
const WEAKER: [Weaker; 3] = [
    ("over a byte of each word", |f| {
        if let AssertData::AllHold { conclusion, .. } = f {
            for (_, w) in &mut conclusion.words {
                let width = kind_width(&w.kind) as i64;
                w.index.constant *= width;
                w.index.terms.iter_mut().for_each(|(k, _)| *k *= width);
                w.kind = WordKindData::U8;
            }
        }
    }),
    ("of another rank", |f| {
        if let AssertData::AllHold { rank, .. } = f {
            *rank += 1;
        }
    }),
    ("by its place", |f| {
        if let AssertData::AllHold { conclusion, .. } = f {
            conclusion.linear.stride_terms.push((0, 0));
        }
    }),
];

/// **Only five of the sampler's settings (temperature, top-k, the stream's two halves, the seeded
/// flag) and its position have no bound**; top-p and min-p are at most 1 by its facts. A contract
/// with another number like that fails here by name: say what it is, and where it is an index bound
/// it by one entry fact over parameters alone. Planted, at each port whose numbers all have a
/// bound: the facts taken away, or each made one of [`WEAKER`], and then the port is named.
#[test]
fn only_the_samplers_settings_have_no_bound() -> Result<(), String> {
    let mut open: BTreeSet<(String, usize, Vec<i64>)> = BTreeSet::new();
    let mut named = 0;
    for gpus in [1, 2] {
        let p = plans(gpus)?;
        let d = &p.deployment;
        let mut seen = BTreeSet::new();
        for (q, (built, plan)) in p.plans.iter().zip(&d.plans).enumerate() {
            let ints: Vec<Option<i64>> = plan
                .frame
                .params
                .iter()
                .map(|(_, most)| Some(*most))
                .collect();
            let mut entries = built.kernels.iter();
            for u in &plan.units {
                let c = d
                    .contracts
                    .get(u.contract.0 as usize)
                    .ok_or("a unit names no contract")?;
                if !runs_kernel(d, c) {
                    continue;
                }
                let entry = entries.next().ok_or("more kernel units than entries")?;
                if !seen.insert((q, u.contract.0)) {
                    continue;
                }
                let words = bounded(c);
                for (i, port) in c.inputs.iter().enumerate() {
                    let format =
                        format_of_exec::<Codecs>(d, CodecIx(port.view.codec)).ok_or("no format")?;
                    if !matches!(format, NumberFormat::Word(_)) {
                        continue;
                    }
                    let unread = || format!("{entry}: port {i} unread");
                    let columns = unbounded_columns(port, &words, &ints).ok_or_else(unread)?;
                    if columns.is_empty() {
                        let without = unbounded_columns(port, &[], &ints).ok_or_else(unread)?;
                        assert!(!without.is_empty(), "{entry}: port {i} without its facts");
                        for (what, change) in WEAKER {
                            let mut c = c.clone();
                            c.events[0].int_pre.iter_mut().for_each(change);
                            let left =
                                unbounded_columns(port, &bounded(&c), &ints).ok_or_else(unread)?;
                            assert!(!left.is_empty(), "{entry}: port {i} with each fact {what}");
                        }
                        named += 1;
                    } else {
                        open.insert((
                            entry.split("_bf16").next().unwrap_or(entry).to_string(),
                            i,
                            columns,
                        ));
                    }
                }
            }
        }
    }
    let got: Vec<(&str, usize, &[i64])> = open
        .iter()
        .map(|(f, i, c)| (f.as_str(), *i, c.as_slice()))
        .collect();
    let sampler = "coral.mi210/sample";
    assert_eq!(
        got,
        [(sampler, 1, &[0, 1, 4, 5, 6][..]), (sampler, 2, &[0][..])]
    );
    println!("{named} ports of whole numbers that all have a bound");
    assert!(named > 0, "no port was planted");
    Ok(())
}
