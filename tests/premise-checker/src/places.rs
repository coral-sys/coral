//! Where a record's copies with a host land on the device. The launches of a record show where it
//! has its buffers, and `run_is_built` compares its copies with them. A record that launches
//! nothing shows no frame: an update of a persistent table, and the load. Its buffers outlive it,
//! so the other records' frames show them: a copy is compared with the place where every frame that
//! has the same home has it.
use crate::matching::Matched;
use crate::recording::{BackendCall, Recording, Work};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_plan_ir::data::{AffineData, ArgData, DeploymentData, VarData};
use std::collections::{BTreeSet, HashMap, HashSet};

/// What [`copies_placed`] saw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CopiesPlaced {
    /// The whole records with a copy, each of whose copies was compared with a place, or with the
    /// rows of its table (`by_row`).
    pub asked: usize,
    /// The homes that some copy starts in and that no frame shows, or whose place needs more than
    /// the record tells: not asked, and the judge refuses the run.
    pub unnamed: BTreeSet<String>,
    /// The copies whose place a parameter of the record moves, and whose record's parameters nobody
    /// kept: asked only that they start at a whole row inside the table.
    pub by_row: usize,
}

/// How far into its buffer a copy starts, at the parameters `params`, each in its range of
/// `ranges`. `Ok(None)`: that needs one that is not there, or more than parameters. `Err`: a
/// parameter the plan does not have, or one out of its range.
fn offset_at(
    offset: &AffineData,
    params: &[i64],
    ranges: &[(i64, i64)],
) -> Result<Option<i128>, String> {
    let l = &offset.linear;
    if !offset.words.is_empty() || !l.stride_terms.is_empty() {
        return Ok(None);
    }
    let mut sum = i128::from(l.constant);
    for (c, v) in &l.terms {
        let VarData::Param(p) = v else {
            return Ok(None);
        };
        let Some(x) = params.get(p.0 as usize) else {
            return Ok(None);
        };
        let (lo, hi) = *ranges
            .get(p.0 as usize)
            .ok_or(format!("the plan has no parameter {}", p.0))?;
        if !(lo..=hi).contains(x) {
            return Err(format!(
                "its parameter {} is {x}, and the plan takes {lo} to {hi}",
                p.0
            ));
        }
        sum += i128::from(*c) * i128::from(*x);
    }
    Ok(Some(sum))
}

/// Where the frames have a home.
enum Shown {
    /// At one place: device and address.
    At(u64, u64),
    /// At two.
    Twice((u64, u64), (u64, u64)),
}

/// Checks that every copy of every record of `rec` on device row `dev` lands where its buffer is.
/// The buffer's base is the one of the record's own frame if it has a launch, else the one place
/// where the frames of all records have the buffer's home. `Err` names the first copy that is
/// elsewhere, or whose home the frames show at two places.
pub fn copies_placed(
    d: &DeploymentData,
    plans: &Plans,
    dev: u64,
    rec: &Recording,
    m: &Matched,
) -> Result<CopiesPlaced, String> {
    // The records, the one cut short too: plan, first and past-last call.
    let cut = m
        .partial
        .as_ref()
        .and_then(|p| p.plans.first().map(|q| (*q, p.first, rec.calls.len())));
    let records: Vec<(usize, usize, usize)> = m.records.iter().copied().chain(cut).collect();
    // What each buffer of a plan holds.
    let mut homes: HashMap<usize, HashMap<u64, Vec<String>>> = HashMap::new();
    for (q, _, _) in &records {
        homes.entry(*q).or_insert_with(|| {
            let mut of: HashMap<u64, Vec<String>> = HashMap::new();
            for (rank, home, b) in &plans.plans[*q].homes {
                of.entry(b.0)
                    .or_default()
                    .push(format!("{home:?} of rank {rank}"));
            }
            of
        });
    }
    let packs = |lo: usize, hi: usize| {
        rec.calls[lo..hi].iter().flat_map(|c| match c {
            BackendCall::Submit(s) => s.packs(),
            _ => &[],
        })
    };
    let mut places: HashMap<&str, Shown> = HashMap::new();
    let mut read = HashSet::new();
    for &(q, lo, hi) in &records {
        let mut last = None;
        for pack in packs(lo, hi).filter(|p| read.insert((q, **p))) {
            let Some((bases, _)) = rec.frame(*pack) else {
                continue;
            };
            if last.replace(bases) == Some(bases) {
                continue;
            }
            for (b, x, at) in bases {
                for home in homes[&q].get(b).into_iter().flatten() {
                    let shown = places.entry(home).or_insert(Shown::At(*x, *at));
                    if let Shown::At(x0, at0) = *shown {
                        if (x0, at0) != (*x, *at) {
                            *shown = Shown::Twice((x0, at0), (*x, *at));
                        }
                    }
                }
            }
        }
    }

    let mut out = CopiesPlaced::default();
    // By record: whether every copy so far was compared.
    let mut whole: HashMap<usize, bool> = HashMap::new();
    for (call, occ) in &m.occurrences {
        let Some(BackendCall::Submit(s)) = rec.calls.get(*call) else {
            continue;
        };
        let at = match &s.work {
            Work::Upload { dst, .. } => dst,
            Work::Read { src, .. } => src,
            _ => continue,
        };
        let k = occ.k as usize;
        let (q, lo, hi) = *records
            .get(k)
            .ok_or(format!("the copy at call {call} is in no record"))?;
        let f = &d.plans[q].frame;
        let event = &d.contracts[d.plans[q].units[occ.unit as usize].contract.0 as usize].events
            [occ.local as usize];
        let on_dev = |b: u64| f.allocs[f.buffers[b as usize].alloc as usize].device == dev;
        let pointer = event
            .launches
            .iter()
            .filter(|l| l.device == dev)
            .flat_map(|l| &l.args)
            .find_map(|a| match a {
                ArgData::Ptr { buffer, offset } if on_dev(buffer.0) => Some((buffer.0, offset)),
                _ => None,
            });
        let (b, offset) = pointer.ok_or(format!(
            "the copy at call {call} has no pointer to device {dev} in its plan"
        ))?;
        let names = homes[&q].get(&b).map_or(&[][..], |x| x);
        let own = packs(lo, hi).find_map(|p| {
            rec.frame(*p)?
                .0
                .iter()
                .find(|x| x.0 == b)
                .map(|x| (x.1, x.2))
        });
        let is = format!(
            "record {k}: the copy at call {call} is at {:#x} on device {}",
            at.base, at.device
        );
        let mut base = own;
        for home in names.iter().filter(|_| own.is_none()) {
            match places.get(home.as_str()) {
                Some(Shown::At(x, at)) => base = base.or(Some((*x, *at))),
                Some(Shown::Twice(a, b)) => {
                    return Err(format!(
                        "{is}, and the records' frames have its buffer's home {home} at two places, {:#x} on device {} and {:#x} on device {}",
                        a.1, a.0, b.1, b.0
                    ));
                }
                None => {}
            }
        }
        let compared = whole.entry(k).or_insert(true);
        let Some((x, base)) = base else {
            *compared = false;
            out.unnamed.insert(
                names
                    .first()
                    .cloned()
                    .unwrap_or_else(|| format!("buffer {b} of plan {q}")),
            );
            continue;
        };
        let laid = rec.laid.get(k);
        // A record cut short may begin several plans: only a whole one's plan is known.
        if let Some(l) = laid.filter(|l| k < m.records.len() && l.plan != q) {
            return Err(format!(
                "record {k} is of plan {q}, and the session laid out one of plan {}",
                l.plan
            ));
        }
        let kept = laid.and_then(|l| l.params.as_deref()).unwrap_or(&[]);
        let start = i128::from(at.base) - i128::from(base);
        if let Some(by) =
            offset_at(offset, kept, &f.params).map_err(|why| format!("{is}, and {why}"))?
        {
            if at.device != x || start != by {
                let want = i128::from(base) + by;
                return Err(format!("{is}, and its buffer {b} ({names:?}) has that place at {want:#x} on device {x}"));
            }
            continue;
        }
        // One parameter alone moves it: a run of whole rows from the row that the parameter names.
        let moves = &offset.linear;
        let alone = offset.words.is_empty() && moves.stride_terms.is_empty();
        let ([(c, VarData::Param(p))], true) = (&moves.terms[..], alone) else {
            *compared = false;
            out.unnamed.insert(format!(
                "{names:?}, at a place that needs more than one parameter"
            ));
            continue;
        };
        let rows = match &plans.plans[q].role {
            PlanRole::Update { rows, .. } => (*rows).max(1),
            _ => 1,
        };
        if at.len == 0 || at.len % rows != 0 {
            return Err(format!(
                "{is}, and its {} bytes are no {rows} whole rows",
                at.len
            ));
        }
        let (row, c, by) = (
            i128::from(at.len / rows),
            i128::from(*c),
            start - i128::from(moves.constant),
        );
        let (lo, hi) = f
            .params
            .get(p.0 as usize)
            .map_or((0, 0), |r| (i128::from(r.0), i128::from(r.1)));
        if at.device != x
            || c == 0
            || by % c != 0
            || !(lo..=hi).contains(&(by / c))
            || by % row != 0
        {
            return Err(format!(
                "{is}, {by} bytes from its buffer {b} ({names:?}): no row of {row} bytes that the plan's parameter {} can name starts there",
                p.0
            ));
        }
        out.by_row += 1;
    }
    out.asked = whole
        .iter()
        .filter(|(k, all)| **k < m.records.len() && **all)
        .count();
    Ok(out)
}
