//! Llama 3.1 8B's plans on one and two MI210s: every read of a value starts at the byte where the
//! unit that made it put it (a joint output, q, k and v of one matmul in one buffer, puts each
//! value at its own byte, so a reader of v must not start at byte 0 of that buffer, where q lies),
//! and every read at a known address has a source: an entry fact, an earlier output, or the plan's
//! hints (`unsourced`). `unsourced` skips a read named through an index word (its bytes are not
//! known there), so such a read of a value whose writer also named it through a word is checked
//! here: it uses the writer's name exactly (the units on the gathered rows name each row by its
//! pick, `W[p]`).
use coral_plan_ir::each_part::Sequential;
use crate::plans;
use coral_model_llama31::Llama31;
use coral_plan_devices::devices::check_devices;
use coral_plan_verifier::only_upload::{check_staged_tables, name_tables};
use coral_plan_ir::data::{AffineData, DeploymentData, LinearData, TargetData, VarData, ViewData};
use coral_plan_schema::config::reference_of;
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::pieces::unsourced;
use coral_plan_ir::terms::target_eq;
use coral_test_plans::listed::lists_of;
use coral_test_plans::config;
use coral_test_plans::plain::Plain;
use std::collections::BTreeMap;

/// The published settings of Llama 3.1 8B that Coral reads (`std/models/configs/README.md`).
const LLAMA31_8B_CONFIG: &str =
    include_str!("../../../../std/models/configs/llama31_8b.config.json");

/// A view's first cell: its buffer and its first byte, when the offset loads no index word.
fn start(v: &ViewData) -> Option<(u64, i64)> {
    let c = v.cells.first()?;
    c.offset
        .words
        .is_empty()
        .then_some((c.buffer.0, c.offset.linear.constant))
}

/// Every read, in every plan, whose start differs from where its value was written in that buffer.
fn misplaced(d: &DeploymentData) -> Vec<String> {
    let mut found = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        // (node base, sub, buffer) -> the first byte its writer used.
        let mut written: BTreeMap<(u64, u64, u64), i64> = BTreeMap::new();
        for (u, unit) in plan.units.iter().enumerate() {
            let c = &d.contracts[unit.contract.0 as usize];
            for (p, port) in c.inputs.iter().enumerate() {
                let (Some(t), Some((b, at))) = (unit.binding.inputs.get(p), start(&port.view))
                else {
                    continue;
                };
                if let Some(w) = written.get(&(t.node.base.0, t.node.sub, b)) {
                    if *w != at {
                        found.push(format!(
                            "plan {q} unit {u} port {p}: node {} read at byte {at}, written at {w}",
                            t.node.base.0
                        ));
                    }
                }
            }
            for (o, out) in c.outputs.iter().enumerate() {
                let (Some(t), Some((b, at))) = (unit.binding.outputs.get(o), start(&out.view))
                else {
                    continue;
                };
                written.entry((t.node.base.0, t.node.sub, b)).or_insert(at);
            }
        }
    }
    found
}

#[test]
fn every_read_starts_where_its_value_was_written_on_one_gpu() -> Result<(), String> {
    let p = plans(1)?;
    let bad = misplaced(&p.deployment);
    assert!(
        bad.is_empty(),
        "{} misplaced reads, first: {:?}",
        bad.len(),
        bad.first()
    );
    Ok(())
}

#[test]
fn every_read_starts_where_its_value_was_written_on_two_gpus() -> Result<(), String> {
    let p = plans(2)?;
    let bad = misplaced(&p.deployment);
    assert!(
        bad.is_empty(),
        "{} misplaced reads, first: {:?}",
        bad.len(),
        bad.first()
    );
    Ok(())
}

/// The reads with no source, in every plan (none).
fn unsourced_reads(d: &DeploymentWire) -> Vec<String> {
    let mut found = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        for at in unsourced(plan, &d.contracts) {
            found.push(format!(
                "plan {q}, unit {:?}, port {}",
                at.unit.map(|u| u.0),
                at.port
            ));
        }
    }
    found
}

/// The reads named through an index word of a node an earlier unit writes, but under a copy (sub)
/// no earlier unit writes: such a read names a value that nothing stored (a rank's gather naming
/// the whole value, sub 0, where the rows are its rank's copy, sub 1 or 2).
fn unwritten_copies(d: &DeploymentData) -> Vec<String> {
    let mut found = vec![];
    for (q, p) in d.plans.iter().enumerate() {
        let written = |u: usize, base: u64, sub: Option<u64>| {
            p.units[..u].iter().any(|e| {
                e.binding
                    .outputs
                    .iter()
                    .any(|o| o.node.base.0 == base && sub.is_none_or(|s| o.node.sub == s))
            })
        };
        for (u, unit) in p.units.iter().enumerate() {
            for (port, t) in unit.binding.inputs.iter().enumerate() {
                let (base, sub) = (t.node.base.0, t.node.sub);
                if !t.index.words.is_empty()
                    && written(u, base, None)
                    && !written(u, base, Some(sub))
                {
                    found.push(format!("plan {q} unit {u} port {port}: {base}.{sub}"));
                }
            }
        }
    }
    found
}

/// The reads named through an index word whose value's latest earlier writer in the same buffer
/// also names it through a word (a unit on the gathered rows reading another's output): each such
/// read that does not use the writer's name exactly, and how many such reads there are.
fn renamed(d: &DeploymentData) -> (Vec<String>, usize) {
    let (mut found, mut n) = (vec![], 0);
    for (q, p) in d.plans.iter().enumerate() {
        let contract = |u: usize| &d.contracts[p.units[u].contract.0 as usize];
        for (u, unit) in p.units.iter().enumerate() {
            for (port, t) in unit.binding.inputs.iter().enumerate() {
                let Some(at) = contract(u)
                    .inputs
                    .get(port)
                    .and_then(|i| i.view.cells.first())
                    .map(|c| c.buffer)
                else {
                    continue;
                };
                // The latest earlier output of this value into this buffer.
                let writer = (0..u).rev().find_map(|e| {
                    let outs = p.units[e].binding.outputs.iter().zip(&contract(e).outputs);
                    outs.filter(|(o, v)| {
                        o.node.base == t.node.base
                            && o.node.sub == t.node.sub
                            && v.view.cells.first().is_some_and(|c| c.buffer == at)
                    })
                    .map(|(o, _)| (e, o))
                    .next()
                });
                let Some((e, o)) =
                    writer.filter(|(_, o)| !t.index.words.is_empty() && !o.index.words.is_empty())
                else {
                    continue;
                };
                n += 1;
                if !target_eq(o, t) {
                    found.push(format!(
                        "plan {q} unit {u} port {port}: read {}, unit {e} stored {}",
                        name(t),
                        name(o)
                    ));
                }
            }
        }
    }
    (found, n)
}

/// A linear term in short: its constant and each term's coefficient and variable.
fn linear_text(l: &LinearData) -> String {
    let var = |v: &VarData| match v {
        VarData::Dim(d) => format!("d{d}"),
        VarData::Param(p) => format!("p{}", p.0),
        VarData::ItemDiv(m) => format!("item/{m}"),
        VarData::ItemMod(m) => format!("item%{m}"),
    };
    let terms: Vec<String> = l
        .terms
        .iter()
        .map(|(k, v)| format!("{k}{}", var(v)))
        .collect();
    format!(
        "{}{}",
        l.constant,
        terms.iter().map(|t| format!("+{t}")).collect::<String>()
    )
}

/// An affine term in short: its linear part and each word's coefficient, buffer and index.
fn affine_text(a: &AffineData) -> String {
    let words: String = a
        .words
        .iter()
        .map(|(k, w)| format!("+{k}W{}[{}]", w.buffer.0, linear_text(&w.index)))
        .collect();
    format!("{}{words}", linear_text(&a.linear))
}

/// A name in short: node, group, index and element.
fn name(t: &TargetData) -> String {
    format!(
        "({}.{} g {} i {} e {})",
        t.node.base.0,
        t.node.sub,
        affine_text(&t.group),
        affine_text(&t.index),
        affine_text(&t.element)
    )
}

#[test]
fn every_read_has_a_source_on_one_gpu() -> Result<(), String> {
    let p = plans(1)?;
    let other = unsourced_reads(&p.built.deployment);
    assert!(
        other.is_empty(),
        "{} reads without a source, first: {:?}",
        other.len(),
        other.first()
    );
    let unwritten = unwritten_copies(&p.deployment);
    assert!(
        unwritten.is_empty(),
        "{} reads by pick of a copy nothing wrote: {unwritten:?}",
        unwritten.len()
    );
    let (renamed, n) = renamed(&p.deployment);
    assert_eq!(renamed, Vec::<String>::new(), "of {n} reads by pick");
    assert!(n > 0, "the gathered rows are read by pick");
    // Every fact is about memory its event's launches see (Rule::Devices), the pick table's
    // included.
    check_devices(&p.deployment, &mut 0).map_err(|e| format!("{e:?}"))?;
    // Every table a name loads (the pick table, the page tables) is written by one event of its
    // plan, the upload.
    check_staged_tables(&p.deployment, &lists_of(&p.deployment), &Sequential, &mut 0)
        .map_err(|e| format!("{e:?}"))?;
    let tables: usize = (0..p.deployment.plans.len())
        .map(|q| name_tables(&p.deployment, q).len())
        .sum();
    println!(
        "{} plans, {tables} (plan, table) pairs checked",
        p.deployment.plans.len()
    );
    Ok(())
}

#[test]
fn every_read_has_a_source_on_two_gpus() -> Result<(), String> {
    let p = plans(2)?;
    let other = unsourced_reads(&p.built.deployment);
    assert!(
        other.is_empty(),
        "{} reads without a source, first: {:?}",
        other.len(),
        other.first()
    );
    let unwritten = unwritten_copies(&p.deployment);
    assert!(
        unwritten.is_empty(),
        "{} reads by pick of a copy nothing wrote: {unwritten:?}",
        unwritten.len()
    );
    let (renamed, n) = renamed(&p.deployment);
    assert_eq!(renamed, Vec::<String>::new(), "of {n} reads by pick");
    assert!(n > 0, "the gathered rows are read by pick");
    // Every fact is about memory its event's launches see (Rule::Devices), the pick table's
    // included.
    check_devices(&p.deployment, &mut 0).map_err(|e| format!("{e:?}"))?;
    // Every table a name loads (the pick table, the page tables) is written by one event of its
    // plan, the upload.
    check_staged_tables(&p.deployment, &lists_of(&p.deployment), &Sequential, &mut 0)
        .map_err(|e| format!("{e:?}"))?;
    let tables: usize = (0..p.deployment.plans.len())
        .map(|q| name_tables(&p.deployment, q).len())
        .sum();
    println!(
        "{} plans, {tables} (plan, table) pairs checked",
        p.deployment.plans.len()
    );
    Ok(())
}

/// The load plan copies each weight's own bytes, its checkpoint tensor's (shape times 2 bytes of
/// bf16), from the host's buffer to a slot, and from there to its first byte in the buffer the
/// serving plans read; weights that share a buffer (q, k and v of one matmul) each get their part.
#[test]
fn the_load_plan_copies_each_weight_exactly() -> Result<(), String> {
    use coral_planner_lm::plan::PlanRole;
    use coral_plan_ir::data::ArgData;
    let r =
        reference_of(&Llama31, &mut config(LLAMA31_8B_CONFIG)?).map_err(|e| format!("{e:?}"))?;
    let rows: Vec<(u64, u64)> = r
        .data
        .weights
        .iter()
        .map(|w| (w.node.0, w.tensors[0].shape.iter().product::<u64>() * 2))
        .collect();
    let p = plans(1)?;
    let d = &p.deployment;
    let q = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .ok_or("a load plan")?;
    let mut checked = 0;
    for unit in &d.plans[q].units {
        let c = &d.contracts[unit.contract.0 as usize];
        let Some(t) = unit.binding.outputs.first() else {
            continue;
        };
        let Some((_, want)) = rows.iter().find(|(n, _)| *n == t.node.base.0) else {
            continue;
        };
        let args = &c.events[0].launches[0].args;
        let (Some(ArgData::Ptr { offset, .. }), Some(ArgData::Scalar { value, .. })) =
            (args.get(1), args.get(2))
        else {
            return Err("a copy's arguments".into());
        };
        assert_eq!(
            value.linear.constant as u64, *want,
            "weight {}",
            t.node.base.0
        );
        // The destination starts where the weight's first cell is in the serving plans' buffer.
        assert_eq!(
            offset.linear.constant, c.outputs[0].view.cells[0].offset.linear.constant,
            "weight {}",
            t.node.base.0
        );
        checked += 1;
    }
    assert_eq!(checked, 2 * rows.len());
    Ok(())
}

/// The copy check accepts the planner's load plan, whose copies move each weight's exact bytes, and
/// refuses, by name, a wrong copy of each of two weights that lie past byte 0 of a shared buffer (k
/// and v, behind q): (a) its destination at byte 0 of that buffer, (b) the whole buffer's bytes for
/// its length, (c) both. Each is refused as the copy's arguments not being its moved range.
#[test]
fn the_copy_check_refuses_the_old_load_plan() -> Result<(), String> {
    use coral_planner_lm::plan::PlanRole;
    use coral_plan_devices::copy::{check_copies, copy_args};
    use coral_plan_ir::data::{ArgData, DeploymentData, FrameData};
    use coral_plan_ir::ids::ContractIx;
    use coral_plan_ir::refusal::{Refusal, Rule, Site};
    fn args(d: &mut DeploymentData, c: usize) -> &mut Vec<ArgData> {
        &mut d.contracts[c].events[0].launches[0].args
    }
    // A buffer's bytes: its tiles' sizes.
    fn bytes_of(f: &FrameData, b: u64) -> i64 {
        let bf = &f.buffers[b as usize];
        let tiles = &f.allocs[bf.alloc as usize].tiles;
        tiles[bf.first as usize..(bf.first + bf.count) as usize]
            .iter()
            .map(|t| t.constant)
            .sum()
    }
    let p = plans(1)?;
    let q = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .ok_or("a load plan")?;
    let mut d = p.deployment.clone();
    assert_eq!(check_copies(&d, &mut 0), Ok(()));
    // The load copies whose destination is past byte 0 of its buffer, with that buffer.
    let past_0 = |a: Option<&ArgData>| match a {
        Some(ArgData::Ptr { buffer, offset }) if offset.linear.constant > 0 => Some(buffer.0),
        _ => None,
    };
    let shared: Vec<(usize, u64)> = d.plans[q]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .filter_map(|c| past_0(d.contracts[c].events[0].launches[0].args.get(1)).map(|b| (c, b)))
        .take(2)
        .collect();
    assert_eq!(shared.len(), 2, "k and v share q's buffer");
    for (c, b) in shared {
        let whole = bytes_of(&d.plans[q].frame, b);
        let refused = Err(Refusal::Failed {
            rule: Rule::Contract,
            cause: copy_args(),
            site: Site {
                contract: Some(ContractIx(c as u64)),
                ..Site::none()
            },
            values: vec![],
        });
        for (to_0, all) in [(true, false), (false, true), (true, true)] {
            // The destination's first byte and the length, set back (or kept), then restored.
            let set = |d: &mut DeploymentData, at: Option<i64>, n: Option<i64>| -> (i64, i64) {
                let mut old = (0, 0);
                if let ArgData::Ptr { offset, .. } = &mut args(d, c)[1] {
                    old.0 = offset.linear.constant;
                    offset.linear.constant = at.unwrap_or(old.0);
                }
                if let ArgData::Scalar { value, .. } = &mut args(d, c)[2] {
                    old.1 = value.linear.constant;
                    value.linear.constant = n.unwrap_or(old.1);
                }
                old
            };
            let old = set(&mut d, to_0.then_some(0), all.then_some(whole));
            assert_eq!(
                check_copies(&d, &mut 0),
                refused,
                "contract {c}, destination at 0: {to_0}, whole buffer: {all}"
            );
            set(&mut d, Some(old.0), Some(old.1));
        }
    }
    assert_eq!(check_copies(&d, &mut 0), Ok(()));
    Ok(())
}

/// A step's tables hold this record's values in the inbox block from the record's start, and in the
/// device block only after the upload. So no entry fact's view or name loads a word of an upload
/// block's device buffer, and no picked unit's name does (a picked row is named through the inbox's
/// pick table); the kernels' guards still read the device block.
fn entry_facts_off_the_device_blocks(two: bool) -> Result<(), String> {
    use coral_planner_lm::plan::frame::{Home, Side};
    use coral_plan_ir::data::{AffineData, AssertData, TargetData};
    let loads =
        |a: &AffineData, bufs: &[u64]| a.words.iter().any(|(_, w)| bufs.contains(&w.buffer.0));
    let name = |t: &TargetData| -> Vec<AffineData> {
        let mut v = vec![t.group.clone(), t.index.clone(), t.element.clone()];
        v.extend(t.pin.iter().flat_map(|p| p.guards.clone()));
        v
    };
    let p = plans(if two { 2 } else { 1 })?;
    let d = &p.deployment;
    let (mut bad, mut on_inbox, mut guarded) = (vec![], 0, 0);
    for (q, (plan, out)) in d.plans.iter().zip(&p.plans).enumerate() {
        let side = |s: Side| -> Vec<u64> {
            out.homes
                .iter()
                .filter(|(_, h, _)| matches!(h, Home::Block(_, x) if *x == s))
                .map(|(_, _, b)| b.0)
                .collect()
        };
        let (device, inbox) = (side(Side::Device), side(Side::Inbox));
        for (i, a) in plan.entry.iter().enumerate() {
            let AssertData::Stores { view, target } = a else {
                continue;
            };
            let words: Vec<&AffineData> = view
                .guards
                .iter()
                .chain(view.cells.iter().map(|c| &c.offset))
                .collect();
            if words.iter().any(|w| loads(w, &device)) {
                bad.push(format!("plan {q} entry fact {i} loads a device block word"));
            }
            // Its name too: a picked row named through the device block would name the last
            // record's pick.
            if name(target).iter().any(|w| loads(w, &device)) {
                bad.push(format!(
                    "plan {q} entry fact {i}'s name loads a device block word"
                ));
            }
            on_inbox += usize::from(words.iter().any(|w| loads(w, &inbox)));
        }
        for (u, unit) in plan.units.iter().enumerate() {
            // A picked unit's names read the pick table in the inbox, like the entry facts that
            // name its values.
            let b = &unit.binding;
            let mut names = vec![b.item_group.clone(), b.item_index.clone()];
            names.extend(b.inputs.iter().chain(&b.outputs).flat_map(name));
            if !b.item_index.words.is_empty() && names.iter().any(|w| loads(w, &device)) {
                bad.push(format!(
                    "plan {q} unit {u}: a picked name loads a device block word"
                ));
            }
            let c = &d.contracts[unit.contract.0 as usize];
            guarded += c
                .inputs
                .iter()
                .filter(|p| p.view.guards.iter().any(|g| loads(g, &device)))
                .count();
        }
    }
    assert!(
        bad.is_empty(),
        "{} found, first: {:?}",
        bad.len(),
        bad.first()
    );
    // The pool's entry facts read the step's tables in the inbox, and the kernels still read them
    // on the device.
    assert!(
        on_inbox > 0 && guarded > 0,
        "{on_inbox} entry facts on the inbox, {guarded} guarded ports"
    );
    Ok(())
}

#[test]
fn entry_facts_read_the_step_tables_in_the_inbox_on_one_gpu() -> Result<(), String> {
    entry_facts_off_the_device_blocks(false)
}

#[test]
fn entry_facts_read_the_step_tables_in_the_inbox_on_two_gpus() -> Result<(), String> {
    entry_facts_off_the_device_blocks(true)
}

/// Every serving plan's fill and upload end their `int_post` with `words_equal` of their own two
/// ends over the block they move (the fill: slot = inbox; the upload: device = slot), so the value
/// check can read a step's table in the inbox where a kernel's guard reads it on the device.
fn copies_state_their_word_pairs(two: bool) -> Result<usize, String> {
    use coral_planner_lm::plan::visit::assert_key;
    use coral_planner_lm::plan::PlanRole;
    use coral_plan_devices::copy::host::words_equal;
    let p = plans(if two { 2 } else { 1 })?;
    let d = &p.deployment;
    let mut seen = 0;
    for (q, (plan, out)) in d.plans.iter().zip(&p.plans).enumerate() {
        if !matches!(out.role, PlanRole::Serving(_)) {
            continue;
        }
        let blocks: Vec<u64> = out
            .homes
            .iter()
            .filter(|(_, h, _)| matches!(h, coral_planner_lm::plan::frame::Home::Block(..)))
            .map(|(_, _, b)| b.0)
            .collect();
        for (u, unit) in plan.units.iter().enumerate() {
            let c = &d.contracts[unit.contract.0 as usize];
            let Some(e) = c.events.last() else { continue };
            let (Some(read), Some(write)) = (e.reads.first(), e.writes.first()) else {
                continue;
            };
            let (Some(src), Some(dst)) = (read.cells.first(), write.cells.first()) else {
                continue;
            };
            // A copy from one block buffer into another: a fill or an upload.
            if !c.body.is_empty()
                || !blocks.contains(&src.buffer.0)
                || !blocks.contains(&dst.buffer.0)
            {
                continue;
            }
            // The block's bytes (its view's items of its cell's width), as i32 words.
            let n = read.bounds[0].constant * src.width as i64 / 4;
            let want: Vec<String> = words_equal(dst.buffer, src.buffer, n)
                .iter()
                .map(|a| assert_key(&a.plain()))
                .collect();
            let have: Vec<String> = e
                .int_post
                .iter()
                .rev()
                .take(2)
                .rev()
                .map(|a| assert_key(&a.plain()))
                .collect();
            assert_eq!(
                have, want,
                "plan {q} unit {u}: its int_post does not end with its word pairs"
            );
            seen += 1;
        }
    }
    Ok(seen)
}

#[test]
fn fills_and_uploads_state_their_word_pairs_on_one_gpu() -> Result<(), String> {
    assert!(copies_state_their_word_pairs(false)? > 0);
    Ok(())
}

#[test]
fn fills_and_uploads_state_their_word_pairs_on_two_gpus() -> Result<(), String> {
    assert!(copies_state_their_word_pairs(true)? > 0);
    Ok(())
}

/// One inbox block a record on two GPUs: every rank's rows block has the first rank's inbox as its
/// host side, so each rank's fill copies the one block into its own slot and the ranks' tables have
/// one source; the host writes each member once. The picks block (positions and settings of the
/// picked rows) is rank 0's alone, where the sampler reads it.
#[test]
fn both_ranks_fill_from_one_inbox_block() -> Result<(), String> {
    use coral_planner_lm::plan::frame::{Home, Side};
    use std::collections::BTreeSet;
    let p = plans(2)?;
    let mut checked = 0;
    for (q, out) in p.plans.iter().enumerate() {
        for picks in [false, true] {
            let inbox: BTreeSet<u64> = out
                .homes
                .iter()
                .filter(|(_, h, _)| *h == Home::Block(picks, Side::Inbox))
                .map(|(_, _, b)| b.0)
                .collect();
            let ranks = out
                .homes
                .iter()
                .filter(|(_, h, _)| *h == Home::Block(picks, Side::Inbox))
                .count();
            if ranks == 0 {
                continue;
            }
            assert_eq!(
                inbox.len(),
                1,
                "plan {q} picks {picks}: {ranks} ranks' blocks over {} inbox buffers",
                inbox.len()
            );
            assert_eq!(
                ranks,
                if picks { 1 } else { 2 },
                "plan {q} picks {picks}: the ranks that have the block"
            );
            checked += 1;
        }
        assert!(
            out.staged.iter().all(|(r, _, _, _)| *r == 0),
            "plan {q}: the host stages one block"
        );
    }
    assert!(checked > 0);
    Ok(())
}

/// Every integer fact a unit takes from an earlier unit (a `Post` source) is stated by a unit that
/// runs on a device the consumer's event touches (its launches' devices and their peers), or the
/// other way round: the order between them is one that the event-level edges keep.
fn int_sources_touch_their_consumers(two: bool) -> Result<usize, String> {
    use coral_plan_ir::data::{EventData, SrcData};
    use std::collections::BTreeSet;
    let p = plans(if two { 2 } else { 1 })?;
    let d = &p.deployment;
    let runs = |e: &EventData| -> BTreeSet<u64> { e.launches.iter().map(|l| l.device).collect() };
    let touches = |e: &EventData| -> BTreeSet<u64> {
        e.launches
            .iter()
            .flat_map(|l| [Some(l.device), l.peer])
            .flatten()
            .collect()
    };
    let (mut checked, mut bad) = (0, vec![]);
    for (q, plan) in d.plans.iter().enumerate() {
        for (u, unit) in plan.units.iter().enumerate() {
            let c = &d.contracts[unit.contract.0 as usize];
            for (j, srcs) in unit.int_srcs.iter().enumerate() {
                let Some(e) = c.events.get(j) else { continue };
                for s in &srcs.srcs {
                    let SrcData::Post {
                        unit: su,
                        event: se,
                        ..
                    } = s
                    else {
                        continue;
                    };
                    let src = &d.contracts[plan.units[*su as usize].contract.0 as usize].events
                        [*se as usize];
                    let near = runs(src).iter().any(|x| touches(e).contains(x))
                        || runs(e).iter().any(|x| touches(src).contains(x));
                    if !near {
                        bad.push(format!(
                            "plan {q} unit {u} event {j}: source unit {su} runs on {:?}",
                            runs(src)
                        ));
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} sources run on no device their consumer touches, first: {:?}",
        bad.len(),
        bad.first()
    );
    Ok(checked)
}

#[test]
fn int_sources_touch_their_consumers_on_one_gpu() -> Result<(), String> {
    assert!(int_sources_touch_their_consumers(false)? > 0);
    Ok(())
}

#[test]
fn int_sources_touch_their_consumers_on_two_gpus() -> Result<(), String> {
    assert!(int_sources_touch_their_consumers(true)? > 0);
    Ok(())
}
