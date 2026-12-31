//! What a host read is given is what its plan's event says it reads: the runner hands it the whole
//! outbox (`Sides::host_read`), so the event's read views cover every byte that the readback wrote
//! there, however few outputs the record has (`work_fits`, `host_physical.rs`, the case of a read).
//! Asked of every plan with the fewest outputs that it takes and with the most.
use crate::plans;
use coral_plan_ir::data::{DeploymentData, EventData, LinearData, VarData, ViewData};
use coral_premise_checker::works::{work_of_plan, PlanWork};
use coral_test_plans::block;
use coral_test_plans::tiny::paged::build_paged;
use std::collections::BTreeSet;

/// The value of `l` at the integers `ints` and the point `pt`.
fn value(l: &LinearData, ints: &[i64], pt: &[i64]) -> i64 {
    let var = |v: &VarData| match v {
        VarData::Dim(d) => pt[*d as usize],
        VarData::Param(p) => ints[p.0 as usize],
        VarData::ItemDiv(m) => pt[0] / i64::try_from(*m).expect("a small number"),
        VarData::ItemMod(m) => pt[0] % i64::try_from(*m).expect("a small number"),
    };
    let strides = l
        .stride_terms
        .iter()
        .map(|(d, p)| pt[*d as usize] * ints[*p as usize]);
    l.constant + l.terms.iter().map(|(k, v)| k * var(v)).sum::<i64>() + strides.sum::<i64>()
}

/// Each point of a view's box. A bound reads the dimensions before its own alone.
fn points(v: &ViewData, ints: &[i64]) -> Vec<Vec<i64>> {
    v.bounds.iter().fold(vec![vec![]], |all, b| {
        let longer = |pt: Vec<i64>| (0..value(b, ints, &pt)).map(move |i| [&pt[..], &[i]].concat());
        all.into_iter().flat_map(longer).collect()
    })
}

/// The bytes of the cells of `views`, by buffer and offset. Such a view has no guard and reads no
/// index word.
fn bytes<'a>(views: impl Iterator<Item = &'a ViewData>, ints: &[i64]) -> BTreeSet<(u64, i64)> {
    let mut out = BTreeSet::new();
    for v in views {
        assert!(
            v.guards.is_empty() && v.cells.iter().all(|c| c.offset.words.is_empty()),
            "a copy's view is word-free"
        );
        for pt in points(v, ints) {
            for c in &v.cells {
                let from = value(&c.offset.linear, ints, &pt);
                out.extend(
                    (from..from + i64::try_from(c.width).expect("a small width"))
                        .map(|at| (c.buffer.0, at)),
                );
            }
        }
    }
    out
}

fn event(d: &DeploymentData, q: usize, unit: usize, local: usize) -> &EventData {
    &d.contracts[d.plans[q].units[unit].contract.0 as usize].events[local]
}

/// A host read that leaves out bytes which the readback before it wrote: the plan, which end of its
/// integers' range, and how many bytes each has.
type Short = (usize, &'static str, usize, usize);

/// The host reads of plan `q` that leave out bytes, by the engine's list `work` of the plan's
/// events. With it, how many were asked.
fn short(d: &DeploymentData, q: usize, work: &PlanWork) -> (Vec<Short>, usize) {
    let (mut out, mut asked) = (vec![], 0);
    for r in &work.list.reads {
        let back = &work.list.events[r.readback];
        let (back, read) = (event(d, q, back.unit, back.local), event(d, q, r.unit, 0));
        let ends =
            |p: fn(&(i64, i64)) -> i64| d.plans[q].frame.params.iter().map(p).collect::<Vec<_>>();
        for (end, ints) in [("fewest", ends(|p| p.0)), ("most", ends(|p| p.1))] {
            let (wrote, reads) = (
                bytes(back.writes.iter(), &ints),
                bytes(read.reads.iter(), &ints),
            );
            assert!(
                !wrote.is_empty(),
                "plan {q}: its readback writes the outbox"
            );
            asked += 1;
            if !wrote.is_subset(&reads) {
                out.push((q, end, wrote.len(), reads.len()));
            }
        }
    }
    (out, asked)
}

#[test]
fn a_host_read_covers_its_whole_outbox() -> Result<(), String> {
    let small = block::plans(block::config(6))
        .map_err(|e| format!("{e:?}"))?
        .data;
    let all: [(&str, &DeploymentData); 4] = [
        ("llama, one GPU", &plans(1)?.deployment),
        ("llama, two GPUs", &plans(2)?.deployment),
        ("tiny", &build_paged()?.deployment),
        ("block diffusion", &small),
    ];
    let mut bad = vec![];
    for (name, d) in all {
        let (mut out, mut asked) = (vec![], 0);
        for q in 0..d.plans.len() {
            let work = work_of_plan(d, q).map_err(|e| format!("{name}: plan {q}: {e:?}"))?;
            let (no, n) = short(d, q, &work);
            out.extend(no);
            asked += n;
        }
        assert!(asked > 0, "{name}: no host read shows nothing");
        eprintln!(
            "{name}: {asked} host reads asked, {} leave out bytes of the outbox",
            out.len()
        );
        bad.extend(out.into_iter().map(|x| {
            format!(
                "{name}: plan {}, {} outputs: the readback wrote {} bytes, the event reads {}",
                x.0, x.1, x.2, x.3
            )
        }));
    }
    assert!(bad.is_empty(), "{bad:#?}");
    Ok(())
}

/// Control: an event that reads all but the last cells of its outbox is found, also with the most
/// outputs.
#[test]
fn a_host_read_of_less_than_its_outbox_is_found() -> Result<(), String> {
    let mut d = build_paged()?.deployment;
    let work = work_of_plan(&d, 0).map_err(|e| format!("{e:?}"))?;
    let most = |d: &DeploymentData| short(d, 0, &work).0.iter().any(|x| x.1 == "most");
    assert!(!most(&d), "with the most outputs the read is whole");
    let unit = work.list.reads.first().ok_or("no host read")?.unit;
    let c = d.plans[0].units[unit].contract.0 as usize;
    d.contracts[c].events[0].reads[0]
        .bounds
        .first_mut()
        .ok_or("a view without a dimension")?
        .constant -= 1;
    assert!(most(&d));
    Ok(())
}
