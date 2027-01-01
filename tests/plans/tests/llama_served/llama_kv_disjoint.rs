//! The KV write misses the paged pool's old rows, on the real Llama 3.1 8B plans on one MI210: for
//! every pool entry fact (a `Stores` whose cell loads the block table) and every KV write (an event
//! with an `Apart` fact in its `int_pre`), the write misses the fact's rows: another layer's lie in
//! a region of their own, its own layer's on other pages
//! (`values_given::check_event_spares_given`). The pool fact reads its tables in the record's inbox
//! block and the write's facts in the device block; the fill's and the upload's copy pairs say the
//! two hold the same words. The test writes those pairs itself and hands them to the check. Without
//! the pairs, with the pairs not yet live at the write, with the request range past the block,
//! without the `Apart` fact, or with its right value moved, the check refuses. Rows a page are the
//! plan's number, read off the fact and the views: the same tests pass on the tiny model's paged
//! plans (4 rows a page, on the CPU), and a fact that says another number than the views is
//! refused.
use crate::plans;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{
    AffineData, AssertData, DeploymentData, EventData, FrameData, LinearData, PlanData, TargetData,
    VarData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::inside::check_view_fits_given_facts;
use coral_plan_analysis::read_places::reads_of_value;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::values_disjoint::{check_event_misses, name_fits_x};
use coral_plan_dataflow::values_given::{check_event_spares_given, CarriedFactsData, ReadGiven};
use vstd::prelude::Ghost;
use coral_test_plans::tiny::paged::{build_paged, PAGE_ROWS};

fn one_gpu() -> Result<DeploymentData, String> {
    Ok(plans(1)?.deployment.clone())
}

/// A pool entry fact: a `Stores` whose cell offset loads a word.
fn pool_facts(entry: &[AssertData]) -> Vec<(&ViewData, &TargetData)> {
    entry
        .iter()
        .filter_map(|a| match a {
            AssertData::Stores { view, target }
                if view.cells.iter().any(|c| !c.offset.words.is_empty()) =>
            {
                Some((view, target))
            }
            _ => None,
        })
        .collect()
}

fn is_kv_write(e: &EventData) -> bool {
    e.int_pre
        .iter()
        .any(|f| matches!(f, AssertData::Apart { .. }))
}

/// `e`'s writes, with `int_pre` changed by `edit`.
fn variant(e: &EventData, edit: impl Fn(&AssertData) -> Option<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: e.writes.clone(),
        int_pre: e.int_pre.iter().filter_map(edit).collect(),
        int_post: vec![],
    }
}

/// The carried facts: the copy pairs and the unit after which each holds.
type Copies = (Vec<AssertData>, Vec<i64>);

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

/// One half of a copy pair, by hand: `dst[x] - src[x] >= 0` over `x < n`.
fn copy_half(dst: BufferIx, src: BufferIx, n: i64) -> AssertData {
    let w = |b| WordData {
        buffer: b,
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, w(dst)), (-1, w(src))],
        },
    }
}

/// The unit of plan `p` whose one event reads block `src` and writes another: its index, the block
/// it writes, and the block's words.
fn copy_unit(d: &DeploymentData, p: &PlanData, src: BufferIx) -> Option<(i64, BufferIx, i64)> {
    for (u, x) in p.units.iter().enumerate() {
        let Some(e) = d.contracts[x.contract.0 as usize].events.first() else {
            continue;
        };
        let (Some(r), Some(w)) = (e.reads.first(), e.writes.first()) else {
            continue;
        };
        let (Some(rc), Some(wc)) = (r.cells.first(), w.cells.first()) else {
            continue;
        };
        if rc.buffer.0 == src.0 && w.rank == 1 && wc.buffer.0 != src.0 {
            return Some((u as i64, wc.buffer, w.bounds[0].constant));
        }
    }
    None
}

/// The fill's pair (slot from inbox) and the upload's (device from slot), by hand, for the pool
/// facts' inbox `inb`.
fn copies(d: &DeploymentData, p: &PlanData, inb: BufferIx) -> Option<Copies> {
    let (fill, mid, n) = copy_unit(d, p, inb)?;
    let (upload, dev, _) = copy_unit(d, p, mid)?;
    let facts = vec![
        copy_half(mid, inb, n),
        copy_half(inb, mid, n),
        copy_half(dev, mid, n),
        copy_half(mid, dev, n),
    ];
    Some((facts, vec![fill, fill, upload, upload]))
}

/// Whether event `e` of unit `u` leaves the read `rd` alone, by its own facts and those of `facts`
/// whose source ran before `u`.
fn spares(
    frame: &FrameData,
    e: &EventData,
    rd: (&ViewData, &TargetData),
    (facts, live_from): (&Vec<AssertData>, &Vec<i64>),
    u: usize,
) -> bool {
    let places = reads_of_value(Ghost::assume_new(), rd.0, rd.1, Ghost::assume_new(), false);
    let carried = CarriedFactsData { facts, live_from };
    let given = ReadGiven {
        places: &places,
        facts: &carried,
        answers: &SharedAnswers::new(),
        sources: Ghost::assume_new(),
    };
    check_event_spares_given(frame, e, false, &given, u, &mut 0)
}

fn disjoint(
    f: &FrameData,
    e: &EventData,
    rd: (&ViewData, &TargetData),
    u: usize,
    cs: &Copies,
) -> bool {
    spares(f, e, rd, (&cs.0, &cs.1), u)
}

#[test]
fn every_kv_write_misses_every_pool_fact() -> Result<(), String> {
    pool_facts_missed(&one_gpu()?, 16)
}

#[test]
fn tiny_kv_write_misses_every_pool_fact() -> Result<(), String> {
    pool_facts_missed(&build_paged()?.deployment, PAGE_ROWS as i64)
}

/// Bytes of a page and bytes of a row of a page write.
fn row_of(w: &ViewData) -> (i64, i64) {
    let terms = &w.write_units[0].offset.linear.terms;
    (terms[0].0, terms[1].0)
}

/// The page write `w` with rows of half the width, from byte `base` of a page on.
fn half_rows(w: &ViewData, base: i64) -> ViewData {
    let mut w = w.clone();
    let at = &mut w.write_units[0].offset.linear;
    (at.constant, at.terms[1].0) = (base, at.terms[1].0 / 2);
    w.bounds[2].constant /= 2;
    w
}

/// Pages that keep two values of different width: against each kept half, a write of rows half as
/// wide passes where it ends before the half or starts after it. It is refused where one of its
/// rows may reach a kept one that is old: at the half's own place, half a row behind it, one row in
/// front of its end, and one page further.
#[test]
fn tiny_write_of_another_width_misses_a_pool_fact() -> Result<(), String> {
    let d = build_paged()?.deployment;
    let mut judged = [0usize; 2];
    for p in &d.plans {
        let facts = pool_facts(&p.entry);
        let Some(&(v0, _)) = facts.first() else {
            continue;
        };
        let cs = copies(&d, p, v0.guards[0].words[0].1.buffer)
            .ok_or("no fill and upload of the inbox block")?;
        for (u3, u) in p.units.iter().enumerate() {
            for e in d.contracts[u.contract.0 as usize]
                .events
                .iter()
                .filter(|e| is_kv_write(e))
            {
                for fact in &facts {
                    let cell = &fact.0.cells[0];
                    let own = |w: &&ViewData| w.write_units[0].buffer.0 == cell.buffer.0;
                    let Some(w) = e.writes.iter().find(own) else {
                        continue;
                    };
                    let ((page, row), pr) = (row_of(w), w.bounds[4].constant);
                    let (half, start) = (row / 2, cell.offset.linear.constant);
                    let end = start + pr * row;
                    let misses = |base: i64| {
                        let mut e = variant(e, |f| Some(f.clone()));
                        e.writes = vec![half_rows(w, base)];
                        disjoint(&p.frame, &e, *fact, u3, &cs)
                    };
                    let after = end + pr * half <= page;
                    let clear = if after { end } else { start - pr * half };
                    let over = if after { end - half } else { clear + half };
                    assert!(
                        misses(clear),
                        "rows of half the width beside the kept ones are refused"
                    );
                    // From behind, only the first row of the page reaches the last kept one, and
                    // where that one is old the first is too. From the front, the last row reaches
                    // the first kept one, which may be old alone.
                    assert_eq!(
                        misses(over),
                        after,
                        "rows of half the width one row into the kept ones"
                    );
                    assert!(
                        !misses(start + half),
                        "rows of half the width pass half a row behind the kept ones' place"
                    );
                    assert!(
                        !misses(start),
                        "rows of half the width pass at the place of the kept ones"
                    );
                    assert!(
                        !misses(clear + page),
                        "rows of half the width pass one page further"
                    );
                    judged[usize::from(after)] += 1;
                }
            }
        }
    }
    assert!(
        judged[0] > 0 && judged[1] > 0,
        "halves judged: with room before them {}, behind them {}",
        judged[0],
        judged[1]
    );
    Ok(())
}

/// Every KV write of `d` misses every pool fact of its plan; `rows` is the plans' rows a page.
fn pool_facts_missed(d: &DeploymentData, rows: i64) -> Result<(), String> {
    let (mut pairs, mut apart, mut controls) = (0usize, 0usize, 0usize);
    let nothing: Copies = (vec![], vec![]);
    for (q, p) in d.plans.iter().enumerate() {
        let facts = pool_facts(&p.entry);
        let Some(&(v0, _)) = facts.first() else {
            continue;
        };
        let inb = v0.guards[0].words[0].1.buffer;
        // What the check asks of its caller: the fact's cells lie in their buffers by the entry's
        // integer facts.
        for (v, t) in &facts {
            assert!(
                check_view_fits_given_facts(&p.frame, v, &p.entry, &mut 0)
                    && name_fits_x(&p.frame, v, t, &mut 0),
                "plan {q}"
            );
        }
        let cs =
            copies(d, p, inb).ok_or(format!("plan {q}: no fill and upload of the inbox block"))?;
        for (u3, u) in p.units.iter().enumerate() {
            for e in d.contracts[u.contract.0 as usize]
                .events
                .iter()
                .filter(|e| is_kv_write(e))
            {
                let region = e.writes[0].write_units[0].buffer.0;
                let own = |fact: &(&ViewData, &TargetData)| fact.0.cells[0].buffer.0 == region;
                for fact in &facts {
                    if own(fact) {
                        assert!(
                            disjoint(&p.frame, e, *fact, u3, &cs),
                            "plan {q}: a KV write is refused against its own layer's pool fact"
                        );
                        pairs += 1;
                    } else {
                        // As the plan verifier asks it (`values_given`): every write against every
                        // buffer the fact reads.
                        let quiet_on = |f: &FrameData| {
                            let live = vec![-1; p.entry.len()];
                            spares(f, e, *fact, (&p.entry, &live), u3)
                        };
                        let other = fact.0.cells[0].buffer.0;
                        assert!(
                            quiet_on(&p.frame),
                            "plan {q}: a write of region {region} is refused on region {other}"
                        );
                        // Control: the two layers' buffers on one region.
                        if apart % 97 == 0 {
                            let mut shared = p.frame.clone();
                            shared.buffers[other as usize] =
                                shared.buffers[region as usize].clone();
                            assert!(
                                !quiet_on(&shared),
                                "plan {q}: passes with buffers {region} and {other} on one region"
                            );
                        }
                        apart += 1;
                    }
                }
                // Controls, for each write: no copy pairs; no Apart fact; the right family's value
                // moved by one row.
                if let Some(&fact) = facts.iter().find(|f| own(f)) {
                    assert!(
                        !disjoint(&p.frame, e, fact, u3, &nothing),
                        "plan {q}: accepted without the copy pairs"
                    );
                    let none = variant(e, |f| {
                        (!matches!(f, AssertData::Apart { .. })).then(|| f.clone())
                    });
                    assert!(
                        !disjoint(&p.frame, &none, fact, u3, &cs),
                        "plan {q}: accepted without the Apart fact"
                    );
                    let moved = variant(e, |f| {
                        let mut f = f.clone();
                        if let AssertData::Apart { right, .. } = &mut f {
                            right.value.linear.constant += 1;
                        }
                        Some(f)
                    });
                    assert!(
                        !disjoint(&p.frame, &moved, fact, u3, &cs),
                        "plan {q}: accepted with the right value moved"
                    );
                    // The fact's page word says another number of rows a page than the views.
                    let other = variant(e, |f| {
                        let mut f = f.clone();
                        if let AssertData::Apart { right, .. } = &mut f {
                            if let Some(w) = right.value.words.first_mut() {
                                w.0 = if rows == 4 { 16 } else { 4 };
                            }
                        }
                        Some(f)
                    });
                    assert!(
                        !disjoint(&p.frame, &other, fact, u3, &cs),
                        "plan {q}: accepted with the fact's rows a page changed"
                    );
                    // The copy pairs present but not yet live at the write's unit (their source is
                    // the write's unit).
                    let late: Copies = (cs.0.clone(), vec![u3 as i64; cs.1.len()]);
                    assert!(
                        !disjoint(&p.frame, e, fact, u3, &late),
                        "plan {q}: accepted with copy pairs not live at the write"
                    );
                    // The requests' range raised past the block, in the frame and in the event's
                    // facts of its parameters: a guard word could lie beyond the copied words.
                    // Within the range these facts are not needed.
                    let free = variant(e, |f| {
                        let of_params =
                            matches!(f, AssertData::AllHold { bounds, .. } if bounds.is_empty());
                        (!of_params).then(|| f.clone())
                    });
                    let mut wide = p.frame.clone();
                    if let Some(VarData::Param(pi)) =
                        fact.0.bounds[2].terms.first().map(|t| t.1.clone())
                    {
                        wide.params[pi.0 as usize].1 = 1 << 20;
                    }
                    assert!(
                        disjoint(&p.frame, &free, fact, u3, &cs),
                        "plan {q}: refused without the facts of the parameters"
                    );
                    assert!(
                        !disjoint(&wide, &free, fact, u3, &cs),
                        "plan {q}: accepted with the request range past the block"
                    );
                    controls += 1;
                }
            }
        }
    }
    assert!(
        pairs > 0 && apart > 0 && controls > 0,
        "KV writes against pool facts: of one layer {pairs}, of two {apart}, controls {controls}"
    );
    Ok(())
}

fn plain_target() -> TargetData {
    let zero = || AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: zero(),
        index: zero(),
        element: zero(),
        pin: None,
    }
}

#[test]
fn every_kv_write_misses_another_layers_output() -> Result<(), String> {
    outputs_missed(&one_gpu()?)
}

#[test]
fn tiny_kv_write_misses_another_layers_output() -> Result<(), String> {
    outputs_missed(&build_paged()?.deployment)
}

/// Every KV write of `d` misses the output of every other layer's KV write. Control: with the two
/// layers' buffers on one region it does not, and it never misses its own output.
fn outputs_missed(d: &DeploymentData) -> Result<(), String> {
    let t = plain_target();
    let (mut far, mut same) = (0usize, 0usize);
    for (q, p) in d.plans.iter().enumerate() {
        let writes: Vec<&EventData> = p
            .units
            .iter()
            .flat_map(|u| d.contracts[u.contract.0 as usize].events.iter())
            .filter(|e| is_kv_write(e))
            .collect();
        // The outputs of the KV writes: the write views themselves, as `Stores`.
        let outputs: Vec<&ViewData> = writes.iter().flat_map(|e| e.writes.iter()).collect();
        for e in &writes {
            let layer = e.writes[0].write_units[0].buffer.0;
            for v in &outputs {
                if v.cells.len() != 1 {
                    continue;
                }
                let (out, ok) = (
                    v.cells[0].buffer.0,
                    check_event_misses(&p.frame, e, v, &t, &mut 0),
                );
                if out == layer {
                    assert!(
                        !ok,
                        "plan {q}: a KV write passes against its own layer's output"
                    );
                    same += 1;
                } else {
                    assert!(ok, "plan {q}: a KV write of buffer {layer} is refused against the output on buffer {out}");
                    if far % 97 == 0 {
                        let mut shared = p.frame.clone();
                        shared.buffers[out as usize] = shared.buffers[layer as usize].clone();
                        assert!(
                            !check_event_misses(&shared, e, v, &t, &mut 0),
                            "plan {q}: passes with buffers {layer} and {out} on one region"
                        );
                    }
                    far += 1;
                }
            }
        }
    }
    assert!(far > 0 && same > 0, "pairs: far {far}, same layer {same}");
    Ok(())
}
