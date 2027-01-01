//! The record check's places, taken from each serving plan at open (`open_places`): every serving
//! plan of both Llama deployments opens, with its rows' inbox (and, where not every row emits, the
//! inbox of the leaves gathered at the picks) as the block's parts, the cache's tables at the rows'
//! inbox words for every cache fact, and the pick table where the exit fact reads it, in the rows'
//! inbox. Controls, each refused by its own fault: a fill pair stated over another length in one
//! direction; one rank's cache fact naming its starts one word off; an `Apart` fact not of the
//! cache write's form; a cache fact stated before its block's upload; a device block longer than
//! its inbox, or written by no upload or by one that leaves its last word; a fill with an entry
//! fact, or whose word pairs or writes leave the last word; a slot on a device; two uploads that
//! read each other's slot, or one before its fill; an inbox on a device; an exit fact naming its
//! row by twice the pick table's word, or by the row after its own, or an output at a place that a
//! word of the record names; a fact keyed by the batched request, or a cache fact, bounding the row
//! by another parameter; a paged exit fact whose lengths lie one word further, or (on two GPUs)
//! that reads the other rank's lengths; a block holding the cell of a fact carried from an earlier
//! record; a paged entry fact whose starts lie one word further, or whose lengths lie in another
//! buffer; a paged fact that counts its pages from a word, in a store where every page stays. A
//! made-up store is opened on the same plans too: a GPU that has its cells and no copy of its
//! tables is refused.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_test_plans::llama::plans;
use coral_runtime_execution::session::opened_plans::left::{check_left, places_and_left};
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::apart_kv::{read_kv_ids, kv_fact_data, KvIds};
use coral_runtime_table_checks::staged_facts::exit_lens::open_exit_lens;
use coral_runtime_table_checks::staged_facts::record_open::{open_places, PlanPlacesFault};
use coral_runtime_table_checks::staged_facts::record_open_stores::{
    open_stores, StoreOpenFault, StoresNamed,
};
use coral_runtime_table_checks::staged_facts::record_states::{
    CellBuffers, StoreTableSet, StoreCopies, StoreCopy, StoreTables, UnitWordsByStore,
};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AssertData, CellData, DeploymentData, VarData};
use coral_plan_dataflow::kept_covers::paged_x;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::std_stores::StdStores;
use coral_test_plans::read::only;

/// The serving plans' indexes.
fn serving(gpus: u64) -> Result<(Vec<usize>, &'static DeploymentData), String> {
    let p = plans(gpus)?;
    let ix = p
        .plans
        .iter()
        .enumerate()
        .filter(|(_, o)| matches!(o.role, PlanRole::Serving(_)))
        .map(|(i, _)| i)
        .collect();
    Ok((ix, &p.deployment))
}

/// Plan `q` of `d` for a control to change, without the other plans: it opens as it is, so what
/// refuses it is the change.
fn alone(d: &DeploymentData, q: usize) -> DeploymentData {
    let one = only(d, &[q]);
    assert_eq!(
        open_places(&one, q, &mut 0).map(|_| ()),
        Ok(()),
        "plan {q} as it is"
    );
    one
}

#[test]
fn every_serving_plan_opens_with_its_inboxes_and_cells() -> Result<(), String> {
    for gpus in [1, 2] {
        let (ix, d) = serving(gpus)?;
        for q in ix {
            let r =
                open_places(d, q, &mut 0).map_err(|e| format!("{gpus} GPUs, plan {q}: {e:?}"))?;
            assert_eq!(
                check_left::<()>(d, q, &mut 0),
                Ok(()),
                "{gpus} GPUs, plan {q}: each output is at its own row"
            );
            assert!(
                !r.parts.is_empty() && r.parts.len() <= 2,
                "{gpus} GPUs, plan {q}: {} parts",
                r.parts.len()
            );
            assert_eq!(
                r.cells.len(),
                1,
                "{gpus} GPUs, plan {q}: one store of pages"
            );
            let t = &r.cells[0].at;
            assert_eq!(
                r.cells[0].blocks.len() as u64,
                gpus,
                "{gpus} GPUs, plan {q}: a block table on each"
            );
            assert!(
                r.parts.iter().any(|p| p.buffer.0 == t.starts.buf),
                "{gpus} GPUs, plan {q}: cells outside the parts"
            );
            assert!(t.lens.buf == t.starts.buf && t.slots.buf == t.starts.buf);
            // Where only some rows emit, the exit fact reads the pick table in the rows' inbox,
            // beside the cells; the leaves gathered at the picks are the second part.
            assert_eq!(
                r.picks.is_some(),
                r.parts.len() == 2,
                "{gpus} GPUs, plan {q}: picks and parts"
            );
            assert_eq!(
                r.every_step,
                r.picks.is_none(),
                "{gpus} GPUs, plan {q}: every row handed without a pick table"
            );
            // The rows parameter is the cache facts' requests bound.
            let reqs = cache_facts(d, q).first().map(|f| f.3.reqs.0);
            assert!(
                reqs.is_some() && r.requests_param == reqs,
                "{gpus} GPUs, plan {q}: rows parameter"
            );
            assert_eq!(
                r.picks_param.is_some(),
                r.picks.is_some(),
                "{gpus} GPUs, plan {q}: picks parameter"
            );
            if let Some(k) = r.picks {
                assert_eq!(
                    k.at.buf, t.starts.buf,
                    "{gpus} GPUs, plan {q}: the pick table's inbox"
                );
                assert!(k.entries > 0);
            }
        }
    }
    Ok(())
}

/// A control: the fill's pair from the inbox stated over one word fewer in one direction no longer
/// says the two buffers are equal, so the fill does not state the slot's words to be the inbox's
/// and the plan is refused at open.
#[test]
fn a_fill_pair_of_another_length_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let inbox = open_places(d, q, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .cells[0]
        .at
        .starts
        .buf;
    let mut d2 = alone(d, q);
    let mut done = false;
    for u in d.plans[q].units.iter() {
        let k = u.contract.0 as usize;
        let Some(e) = d2.contracts[k].events.first_mut() else {
            continue;
        };
        for a in e.int_post.iter_mut() {
            if let AssertData::AllHold {
                bounds, conclusion, ..
            } = a
            {
                if !done && conclusion.words.len() == 2 && conclusion.words[1].1.buffer.0 == inbox {
                    bounds[0].constant -= 1;
                    done = true;
                }
            }
        }
    }
    assert!(done, "the fill states a pair from the inbox");
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Fill)
    );
    Ok(())
}

/// The positions `(contract, event, fact)` of plan `q`'s cache facts, with their ids.
fn cache_facts(d: &DeploymentData, q: usize) -> Vec<(usize, usize, usize, KvIds)> {
    let mut out = Vec::new();
    for u in d.plans[q].units.iter() {
        let k = u.contract.0 as usize;
        for (j, e) in d.contracts[k].events.iter().enumerate() {
            for (i, a) in e.int_pre.iter().enumerate() {
                if let Some(ids) = read_kv_ids(a) {
                    out.push((k, j, i, ids));
                }
            }
        }
    }
    out
}

/// A made-up kind of store on a plan: its three tables are the lengths that the cache facts read,
/// with a copy on each GPU. Its cells are the block tables, of which each GPU has one.
struct Made {
    tables: Option<StoreTables>,
    copies: Vec<StoreCopy>,
    cells: Vec<u64>,
}

/// What verified startup says of that kind on plan `q`, as the plan has it but for `change`.
fn with_a_store(
    d: &DeploymentData,
    q: usize,
    change: impl FnOnce(&mut Made),
) -> Result<Result<(), (usize, StoreOpenFault)>, String> {
    let places = open_places(d, q, &mut 0).map_err(|e| format!("plan {q}: {e:?}"))?;
    let cells = places.cells.first().ok_or("cells")?;
    let (lens, kind, rows) = (cells.at.lens, cells.at.kind, cells.at.requests);
    let at = |x: TableAt| StoreTableSet {
        from: x,
        to: x,
        has: x,
        cell: None,
        kind,
        has_kind: kind,
        requests: rows,
        keeps: 1,
        cut: None,
    };
    let mut there: Vec<TableAt> = vec![];
    for (_, _, _, ids) in cache_facts(d, q) {
        if !there.iter().any(|t| t.buf == ids.lens.buf) {
            there.push(ids.lens);
        }
    }
    let mut said = CopyChains::of_plan(d, q);
    let mut copies = vec![];
    for x in there {
        let by = said
            .chain(d, q, BufferIx(x.buf), &mut 0)
            .map_err(|e| format!("plan {q}: {e:?}"))?
            .upload;
        let word = |x: usize| u32::try_from(x).map_err(|e| e.to_string());
        copies.push(StoreCopy {
            at: at(x),
            upload: (word(by)?, 0),
        });
    }
    let live = places.requests_param.ok_or("a rows parameter")?;
    let mut made = Made {
        tables: Some(StoreTables {
            inbox: at(lens),
            live,
            starts: None,
            pieces: false,
        }),
        copies,
        cells: cells.blocks.iter().map(|b| b.0).collect(),
    };
    change(&mut made);
    // The first store of the list is one that no plan has.
    let mut copies = StoreCopies::new();
    copies.push_row(&[]);
    copies.push_row(&made.copies);
    let cells = CellBuffers::from_rows(&[&[], &made.cells]);
    let named = StoresNamed {
        tables: vec![None, made.tables],
        copies,
        cells: &cells,
    };
    Ok(open_stores(
        d,
        q,
        places,
        named,
        live,
        &mut CopyChains::of_plan(d, q),
        &mut 0,
    )
    .map(|_| ()))
}

/// Every plan opens with such a store, on one GPU and on two, and none takes the host's inbox for a
/// GPU's copy. Each copy is asked by itself: of the first plan, whatever is wrong with the last
/// copy alone is refused by name.
#[test]
fn a_store_opens_with_a_copy_on_each_gpu_that_has_its_cells() -> Result<(), String> {
    let refused = |why| Err((1, why));
    for gpus in [1, 2] {
        let (ix, d) = serving(gpus)?;
        let last = gpus as usize - 1;
        for &q in &ix {
            let whole = with_a_store(d, q, |m| {
                assert_eq!((m.copies.len(), m.cells.len()), (last + 1, last + 1))
            })?;
            assert_eq!(whole, Ok(()), "{gpus} GPUs, plan {q}");
            let inbox = with_a_store(d, q, |m| {
                m.copies[last].at = m.tables.expect("the store").inbox
            })?;
            assert_eq!(
                inbox,
                refused(StoreOpenFault::NoChain),
                "{gpus} GPUs, plan {q}: the inbox is no GPU's copy"
            );
        }
        let says = |change: &dyn Fn(&mut Made)| with_a_store(d, ix[0], |m| change(m));
        let shifted = says(&|m| m.copies[last].at.to.at += 1)?;
        assert_eq!(
            shifted,
            refused(StoreOpenFault::Place),
            "{gpus} GPUs: the units stand a word further on"
        );
        let longer = says(&|m| m.copies[last].at.requests += 1)?;
        assert_eq!(longer, refused(StoreOpenFault::Shape), "{gpus} GPUs");
        let late = says(&|m| m.copies[last].upload.0 += 1)?;
        assert_eq!(
            late,
            refused(StoreOpenFault::Upload),
            "{gpus} GPUs: another event"
        );
        assert_eq!(
            says(&|m| m.copies.clear())?,
            refused(StoreOpenFault::NoCopy),
            "{gpus} GPUs"
        );
        assert_eq!(
            says(&|m| m.tables = None)?,
            refused(StoreOpenFault::NoStore),
            "{gpus} GPUs: a copy of nothing"
        );
        assert_eq!(
            says(&|m| (m.tables, m.copies) = (None, vec![]))?,
            Ok(()),
            "{gpus} GPUs: the plan has no store"
        );
        let nowhere = says(&|m| m.cells.push(u64::MAX))?;
        assert_eq!(
            nowhere,
            refused(StoreOpenFault::OtherGpu),
            "{gpus} GPUs: a cell in no buffer of the plan"
        );
    }
    Ok(())
}

/// The three lists of a kind have a row a store each. One row more or fewer is refused before any
/// store is looked at.
#[test]
fn lists_of_different_numbers_of_stores_are_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let says = |copies: usize, cells: usize| {
        let places = open_places(d, q, &mut 0).map_err(|e| format!("plan {q}: {e:?}"))?;
        let (mut of_copies, mut of_cells) = (StoreCopies::new(), CellBuffers::new());
        (0..copies).for_each(|_| of_copies.open_row());
        (0..cells).for_each(|_| of_cells.open_row());
        let named = StoresNamed {
            tables: vec![None, None],
            copies: of_copies,
            cells: &of_cells,
        };
        Ok::<_, String>(
            open_stores(
                d,
                q,
                places,
                named,
                0,
                &mut CopyChains::of_plan(d, q),
                &mut 0,
            )
            .map(|_| ()),
        )
    };
    let refused = Err((2, StoreOpenFault::Rows));
    assert_eq!(
        (says(2, 2)?, says(1, 2)?, says(3, 2)?, says(2, 1)?),
        (Ok(()), refused, refused, refused)
    );
    Ok(())
}

/// A GPU that has cells of the store and no copy is refused by name: the second one on every plan,
/// and either of the two on the first plan. Where a GPU has no cell nothing is read there, and one
/// copy is enough.
#[test]
fn a_gpu_with_cells_and_no_copy_is_refused_by_name() -> Result<(), String> {
    let (ix, d) = serving(2)?;
    let refused = Err((1, StoreOpenFault::OtherGpu));
    for &q in &ix {
        assert_eq!(
            with_a_store(d, q, |m| m.copies.truncate(1))?,
            refused,
            "plan {q}"
        );
    }
    let q = ix[0];
    assert_eq!(
        with_a_store(d, q, |m| {
            m.copies.remove(0);
        })?,
        refused,
        "the first GPU's is left out"
    );
    assert_eq!(
        with_a_store(d, q, |m| m.copies[1] = m.copies[0])?,
        refused,
        "both copies on one GPU"
    );
    for left in [0, 1] {
        let alone = with_a_store(d, q, |m| {
            m.copies.remove(left);
            m.cells.remove(left);
        })?;
        assert_eq!(alone, Ok(()), "all cells on the GPU other than {left}");
    }
    Ok(())
}

/// A control: on two GPUs, the second rank's cache fact names its starts one word off the first
/// rank's (still inside the copied words), so the two ranks' cells are not one place of the inbox,
/// and the plan is refused at open.
#[test]
fn a_rank_whose_cache_tables_are_shifted_is_refused() -> Result<(), String> {
    let (ix, d) = serving(2)?;
    let q = ix[0];
    let facts = cache_facts(d, q);
    let first = facts.first().ok_or("a cache fact")?.3;
    let &(k, j, i, ids) = facts
        .iter()
        .find(|f| f.3.slots != first.slots)
        .ok_or("a cache fact of another rank")?;
    let mut shifted = ids;
    shifted.starts.at = if ids.starts.at >= 1 {
        ids.starts.at - 1
    } else {
        ids.starts.at + 1
    };
    let mut d2 = alone(d, q);
    d2.contracts[k].events[j].int_pre[i] = kv_fact_data(&shifted);
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::CellsDiffer)
    );
    Ok(())
}

/// The unit of plan `q` that uploads device block `dev`: the first that writes it.
fn upload_of(d: &DeploymentData, q: usize, dev: u64) -> Option<usize> {
    d.plans[q].units.iter().position(|u| {
        let events = &d.contracts[u.contract.0 as usize].events;
        events.iter().any(|e| {
            e.writes
                .iter()
                .any(|v| v.write_units.iter().any(|c| c.buffer.0 == dev))
        })
    })
}

/// A control: a cache fact stated by a unit that does not come after the upload of its tables
/// speaks of words this record may not have sent yet, so the plan is refused at open. On two GPUs
/// it is each rank's own upload that counts: the second rank's fact at the first rank's upload,
/// which stands before the second's, is refused too.
#[test]
fn a_cache_fact_before_its_blocks_upload_is_refused() -> Result<(), String> {
    for gpus in [1, 2] {
        let (ix, d) = serving(gpus)?;
        let q = ix[0];
        let facts = cache_facts(d, q);
        let ups: Vec<(usize, KvIds)> = facts
            .iter()
            .map(|f| Ok((upload_of(d, q, f.3.slots.buf).ok_or("an upload")?, f.3)))
            .collect::<Result<_, String>>()?;
        let last = ups.iter().max_by_key(|x| x.0).ok_or("a cache fact")?;
        let first = ups.iter().map(|x| x.0).min().ok_or("a cache fact")?;
        assert_eq!(gpus == 2, first < last.0, "{gpus} GPUs: one upload a rank");
        // On one GPU the fact goes to the upload itself: it must stand after it.
        let to = first;
        let mut d2 = alone(d, q);
        let k = d.plans[q].units[to].contract.0 as usize;
        d2.contracts[k].events[0]
            .int_pre
            .push(kv_fact_data(&last.1));
        assert_eq!(
            open_places(&d2, q, &mut 0).map(|_| ()),
            Err(PlanPlacesFault::ApartBeforeUpload),
            "{gpus} GPUs"
        );
    }
    Ok(())
}

/// A control: a fill that asks a fact of the memory it starts from is not the plain copy that the
/// chain takes the slot's bytes from; the plan is refused.
#[test]
fn a_fill_with_an_entry_fact_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let ids = cache_facts(d, q).first().ok_or("a cache fact")?.3;
    let fill = upload_of(d, q, ids.slots.buf).ok_or("an upload")? - 1;
    let mut d2 = alone(d, q);
    let k = d.plans[q].units[fill].contract.0 as usize;
    d2.contracts[k].events[0].int_pre.push(kv_fact_data(&ids));
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Fill)
    );
    Ok(())
}

/// A control: on two GPUs, the two uploads read each other's slot, so each device would get the
/// bytes of the other's fill; the plan is refused.
#[test]
fn uploads_that_read_each_others_slot_are_refused() -> Result<(), String> {
    let (ix, d) = serving(2)?;
    let q = ix[0];
    let mut devs: Vec<u64> = cache_facts(d, q).iter().map(|f| f.3.slots.buf).collect();
    devs.sort_unstable();
    devs.dedup();
    assert_eq!(devs.len(), 2, "one device block a rank");
    let at = |dev: u64| -> Result<usize, String> {
        Ok(d.plans[q].units[upload_of(d, q, dev).ok_or("an upload")?]
            .contract
            .0 as usize)
    };
    let (a, b) = (at(devs[0])?, at(devs[1])?);
    let slot = |k: usize| d.contracts[k].events[0].reads[0].cells[0].buffer;
    assert!(
        a != b && slot(a).0 != slot(b).0,
        "each upload reads its own slot"
    );
    let mut d2 = alone(d, q);
    d2.contracts[a].events[0].reads[0].cells[0].buffer = slot(b);
    d2.contracts[b].events[0].reads[0].cells[0].buffer = slot(a);
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Fill)
    );
    Ok(())
}

/// A control: the upload stands before the fill of its slot, so it would send what the slot held
/// before this record; the plan is refused.
#[test]
fn an_upload_before_its_fill_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let u = upload_of(d, q, dev).ok_or("an upload")?;
    let mut d2 = alone(d, q);
    d2.plans[q].units.swap(u - 1, u);
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Fill)
    );
    Ok(())
}

/// A control: a slot that lies on a device is no staging slot of the host; the plan is refused.
#[test]
fn a_slot_on_a_device_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let u = upload_of(d, q, dev).ok_or("an upload")?;
    let slot = d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].reads[0].cells[0]
        .buffer
        .0;
    let mut d2 = alone(d, q);
    let f = &mut d2.plans[q].frame;
    let on = f.allocs[f.buffers[dev as usize].alloc as usize].device;
    let a = f.buffers[slot as usize].alloc as usize;
    f.allocs[a].device = on;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::SlotRow)
    );
    Ok(())
}

/// A control: a fill that writes its slot one word short leaves the slot's last word as it was; the
/// plan is refused.
#[test]
fn a_fill_of_less_than_its_slot_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let fill = upload_of(d, q, dev).ok_or("an upload")? - 1;
    let mut d2 = alone(d, q);
    let k = d.plans[q].units[fill].contract.0 as usize;
    d2.contracts[k].events[0].writes[0].bounds[0].constant -= 1;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Length)
    );
    Ok(())
}

/// A control: a fill that states its word pairs one word short, both ways, leaves the slot's last
/// word unsaid; the plan is refused.
#[test]
fn a_fill_whose_pairs_leave_the_last_word_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let fill = upload_of(d, q, dev).ok_or("an upload")? - 1;
    let mut d2 = alone(d, q);
    let k = d.plans[q].units[fill].contract.0 as usize;
    let mut cut = 0;
    for a in d2.contracts[k].events[0].int_post.iter_mut() {
        if let AssertData::AllHold {
            bounds, conclusion, ..
        } = a
        {
            if conclusion.words.len() == 2 {
                bounds[0].constant -= 1;
                cut += 1;
            }
        }
    }
    assert_eq!(cut, 2, "the fill states one pair, both ways");
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Fill)
    );
    Ok(())
}

/// A control: a device block one word longer than its inbox would hold a word that no record sends;
/// the plan is refused.
#[test]
fn a_device_block_longer_than_its_inbox_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let mut d2 = alone(d, q);
    let f = &mut d2.plans[q].frame;
    let x = f.buffers[dev as usize].clone();
    f.allocs[x.alloc as usize].tiles[(x.first + x.count - 1) as usize].constant += 4;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Length)
    );
    Ok(())
}

/// A control: an upload that moves one word fewer than the device block has, inbox and block of one
/// length, would leave the block's last word as it was; the plan is refused.
#[test]
fn an_upload_of_less_than_its_device_block_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let u = upload_of(d, q, dev).ok_or("an upload")?;
    let mut d2 = alone(d, q);
    let k = d.plans[q].units[u].contract.0 as usize;
    d2.contracts[k].events[0].writes[0].bounds[0].constant -= 1;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Length)
    );
    Ok(())
}

/// A control: an inbox that lies on a device is no part of the block, which the host fills, so the
/// record check would read the cells of no part; the plan is refused.
#[test]
fn cells_in_an_inbox_on_a_device_are_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let inbox = open_places(d, q, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .cells[0]
        .at
        .slots
        .buf;
    let mut d2 = alone(d, q);
    let f = &mut d2.plans[q].frame;
    let on = f.allocs[f.buffers[dev as usize].alloc as usize].device;
    let a = f.buffers[inbox as usize].alloc as usize;
    f.allocs[a].device = on;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::CellsOutside)
    );
    Ok(())
}

/// A control: a device block whose one writer is no upload from a host (its launch names no peer)
/// holds no staged bytes; the plan is refused.
#[test]
fn a_device_block_written_by_no_upload_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let dev = cache_facts(d, q).first().ok_or("a cache fact")?.3.slots.buf;
    let u = upload_of(d, q, dev).ok_or("an upload")?;
    let mut d2 = alone(d, q);
    let k = d.plans[q].units[u].contract.0 as usize;
    for l in d2.contracts[k].events[0].launches.iter_mut() {
        l.peer = None;
    }
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::Writers)
    );
    Ok(())
}

/// A control: an `Apart` fact whose page size is changed in one place only is not the cache write's
/// form; the record check would say nothing of it, so the plan is refused at open by name.
#[test]
fn an_apart_fact_of_another_form_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let &(k, j, i, _) = cache_facts(d, q).first().ok_or("a cache fact")?;
    let mut d2 = alone(d, q);
    let AssertData::Apart { right, .. } = &mut d2.contracts[k].events[j].int_pre[i] else {
        return Err("not Apart".into());
    };
    right.bounds[2].constant += 1;
    assert!(read_kv_ids(&d2.contracts[k].events[j].int_pre[i]).is_none());
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::UnknownApart)
    );
    Ok(())
}

/// The exit fact that names token rows (its group is -2) in plan `q`, and whether its index reads a
/// word.
fn rows_exit(d: &DeploymentData, q: usize) -> Option<(usize, bool)> {
    d.plans[q]
        .exit
        .iter()
        .enumerate()
        .find_map(|(x, a)| match a {
            AssertData::Stores { target, .. }
                if target.group.words.is_empty() && target.group.linear.constant == -2 =>
            {
                Some((x, !target.index.words.is_empty()))
            }
            _ => None,
        })
}

/// A serving plan whose exit fact reads (`picked`) or does not read a pick table word, with that
/// exit fact.
fn plan_with(picked: bool) -> Result<(usize, usize, &'static DeploymentData), String> {
    let (ix, d) = serving(1)?;
    ix.into_iter()
        .find_map(|q| {
            rows_exit(d, q)
                .filter(|e| e.1 == picked)
                .map(|e| (q, e.0, d))
        })
        .ok_or(format!("a serving plan with picked {picked}"))
}

/// A control: the picked exit fact's index is twice the pick table's word, so it names no row the
/// table gives; refused.
#[test]
fn an_exit_index_of_twice_the_pick_word_is_refused() -> Result<(), String> {
    let (q, x, d) = plan_with(true)?;
    let mut d2 = alone(d, q);
    let AssertData::Stores { target, .. } = &mut d2.plans[q].exit[x] else {
        return Err("not Stores".into());
    };
    target.index.words[0].0 = 2;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::ExitIndex)
    );
    Ok(())
}

/// A control: an output whose place depends on a word of the record is not at its row's own place,
/// and no kind of store of Llama's leaves it: refused by name, with the fact.
#[test]
fn an_output_at_a_place_that_a_word_names_is_left_by_nobody() -> Result<(), String> {
    let (q, x, d) = plan_with(true)?;
    let mut d2 = alone(d, q);
    let AssertData::Stores { view, target } = &mut d2.plans[q].exit[x] else {
        return Err("not Stores".into());
    };
    let word = target.index.words[0].clone();
    view.cells[0].offset.words.push(word);
    let said = places_and_left::<StdStores>(&d2, q, true, &mut CopyChains::of_plan(&d2, q), &mut 0)
        .map(|_| ());
    assert_eq!(
        said,
        Err(OpenRefusal::UnclaimedExitFact { plan: q, fact: x })
    );
    assert!(
        places_and_left::<StdStores>(d, q, true, &mut CopyChains::of_plan(d, q), &mut 0).is_ok(),
        "the plan as it is"
    );
    Ok(())
}

/// A control: an exit fact without a pick table names the row after its own (`pt[0] + 1`); refused.
#[test]
fn an_exit_index_of_the_next_row_is_refused() -> Result<(), String> {
    let (q, x, d) = plan_with(false)?;
    let mut d2 = alone(d, q);
    let AssertData::Stores { target, .. } = &mut d2.plans[q].exit[x] else {
        return Err("not Stores".into());
    };
    target.index.linear.constant += 1;
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::ExitIndex)
    );
    Ok(())
}

/// A control: an exit fact keyed by the batched request (`1 * dim(r)`) bounds that row by another
/// parameter than the cache facts' requests bound; the rows past it would be named by nothing, so
/// the plan is refused at open.
#[test]
fn a_row_keyed_fact_bounded_by_another_parameter_is_refused() -> Result<(), String> {
    use coral_plan_ir::data::VarData;
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let reqs = cache_facts(d, q).first().ok_or("a cache fact")?.3.reqs.0;
    let mut d2 = alone(d, q);
    let x = d2.plans[q]
        .exit
        .iter()
        .position(|a| match a {
            AssertData::Stores { target, .. } => {
                target.group.words.is_empty()
                    && target.group.linear.terms.len() == 1
                    && matches!(target.group.linear.terms[0].1, VarData::Dim(_))
            }
            _ => false,
        })
        .ok_or("an exit fact keyed by the batched request")?;
    let AssertData::Stores { view, target } = &mut d2.plans[q].exit[x] else {
        return Err("not Stores".into());
    };
    let VarData::Dim(r) = target.group.linear.terms[0].1 else {
        return Err("not a coordinate".into());
    };
    let other = if reqs == 0 { 1 } else { reqs - 1 };
    view.bounds[r as usize].terms[0].1 = VarData::Param(coral_plan_ir::ids::ParamIx(other));
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::RequestsParam)
    );
    Ok(())
}

/// A control: one cache fact names another requests bound than the others; refused at open.
#[test]
fn a_cache_fact_with_another_requests_bound_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let facts = cache_facts(d, q);
    let &(k, j, i, ids) = facts.get(1).ok_or("two cache facts")?;
    let mut other = ids;
    other.reqs = coral_plan_ir::ids::ParamIx(other.token_count_param.0);
    let mut d2 = alone(d, q);
    d2.contracts[k].events[j].int_pre[i] = kv_fact_data(&other);
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::RequestsParam)
    );
    Ok(())
}

/// A control: a step record of a block diffusion request carries its input's leaf facts from the
/// record that took the input in, so a block with a part on the input's buffer would hold bytes
/// that record staged: refused (`CarriedInBlock`).
#[test]
fn a_block_holding_a_carried_leafs_cell_is_refused() -> Result<(), String> {
    use coral_runtime_table_checks::staged_facts::opened::open_plan;
    use coral_runtime_table_checks::staged_facts::last_record::{
        check_one_request_record, InvocationInputs,
    };
    use coral_runtime_table_checks::staged_facts::record_check::{
        InboxPart, InvocationFault, InvocationPlaces,
    };
    use coral_runtime_table_checks::staged_facts::record_keys::{OneRequestEntry, InvocationKeys};
    use coral_runtime_table_checks::staged_facts::record_leaves::{leaf_places, LeafInputs};
    use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
    use coral_plan_ir::ids::BufferIx;
    use coral_graph_ir::list;
    use coral_plan_ir::plugin::library::formats;
    use vstd::prelude::Ghost;
    type Codecs = list![Bf16, F32, I32, I64, U32];
    let b = coral_test_plans::block::plans(coral_test_plans::block::config(6))
        .map_err(|e| format!("{e:?}"))?;
    let d = &b.data;
    let fs = formats::<(), Codecs>(d).ok_or("a codec row with no format")?;
    let (q, opened, at_leaves) = d
        .plans
        .iter()
        .enumerate()
        .find_map(|(q, plan)| {
            let o = open_plan(&plan.entry, &d.reference_graph, &fs, Ghost::assume_new()).ok()?;
            let at = leaf_places(&plan.entry, &o);
            (!at.is_empty()).then_some((q, o, at))
        })
        .ok_or("a block plan with a client leaf")?;
    let plan = &d.plans[q];
    let parts = vec![InboxPart {
        buffer: BufferIx(at_leaves[0].0),
        start: 0,
        end: 64,
    }];
    let places = InvocationPlaces {
        parts,
        cells: Vec::new(),
        picks: None,
        gives: true,
        every_step: false,
        aux_inputs: None,
        requests_param: None,
        picks_param: None,
        feed: None,
        recurrent_states: Vec::new(),
        copies: StoreCopies::new(),
    };
    let step = OneRequestEntry {
        first: 100,
        input_tokens: 1 << 20,
        takes_input: false,
        back: None,
        den: Ghost::assume_new(),
        load: Ghost::assume_new(),
    };
    let params: Vec<i64> = plan
        .frame
        .params
        .iter()
        .map(|&(lo, hi)| hi.min(1).max(lo))
        .collect();
    let leaves = LeafInputs {
        facts: &plan.entry,
        opened: &opened,
        at: &at_leaves,
        runs: &[],
        late: &[],
        values: &[],
        env: Ghost::assume_new(),
        cx: Ghost::assume_new(),
    };
    let r = check_one_request_record(
        &places,
        &InvocationKeys::Last(&step),
        &[],
        InvocationInputs {
            feed: None,
            recurrent_states: &UnitWordsByStore::new(),
            aux_inputs: &[],
        },
        vec![0u8; 64],
        &params,
        &leaves,
    )
    .map_err(|e| e.0);
    assert!(
        matches!(r, Err(InvocationFault::CarriedInBlock(_))),
        "{:?}",
        r.err()
    );
    Ok(())
}

/// The first paged exit fact of plan `q`, with its one guard that loads a word changed by `edit`.
fn exit_lens_edited(
    d: &DeploymentData,
    q: usize,
    edit: impl Fn(&mut coral_plan_ir::data::WordData),
) -> DeploymentData {
    let mut d2 = alone(d, q);
    let y = d2.plans[q]
        .exit
        .iter()
        .position(
            |a| matches!(a, AssertData::Stores { view, .. } if view.cells.iter().any(|c| !c.offset.words.is_empty())),
        )
        .expect("a paged exit fact");
    let AssertData::Stores { view, .. } = &mut d2.plans[q].exit[y] else {
        panic!("a Stores")
    };
    let g = view
        .guards
        .iter_mut()
        .find(|g| !g.words.is_empty())
        .expect("a length guard");
    edit(&mut g.words[0].1);
    d2
}

/// A control: a paged exit fact whose lengths lie one word further than the cache fact's table is
/// refused at open.
#[test]
fn an_exit_fact_with_lengths_one_word_further_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let d2 = exit_lens_edited(d, q, |w| w.index.constant += 1);
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::ExitLens)
    );
    Ok(())
}

/// The same exit fact on a plan that writes nowhere in the pages: it leaves no row, so it may count
/// by any table. With one write into the pages left it is refused.
#[test]
fn a_plan_that_only_reads_the_pages_counts_by_any_lengths() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let requests = open_places(d, q, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .requests_param;
    let mut reads = exit_lens_edited(d, q, |w| w.index.constant += 1);
    let refused = Err(PlanPlacesFault::ExitLens);
    assert_eq!(open_exit_lens(&reads, q, requests), refused);
    let frame = &reads.plans[q].frame;
    let alloc = |c: &CellData| frame.buffers[c.buffer.0 as usize].alloc;
    let pages: Vec<u64> = reads
        .plans
        .iter()
        .flat_map(|p| &p.entry)
        .filter(|a| paged_x(a))
        .flat_map(|a| match a {
            AssertData::Stores { view, .. } => view.cells.iter().map(alloc).collect(),
            _ => vec![],
        })
        .collect();
    let mut left = vec![];
    for c in &mut reads.contracts {
        for v in c.events.iter_mut().flat_map(|e| &mut e.writes) {
            let (into, beside) = std::mem::take(&mut v.write_units)
                .into_iter()
                .partition(|c| pages.contains(&alloc(c)));
            v.write_units = beside;
            left.push(into);
        }
    }
    assert!(left.iter().any(|x: &Vec<CellData>| !x.is_empty()));
    assert_eq!(open_exit_lens(&reads, q, requests), Ok(()));
    // The pages' table is asked of it all the same.
    let mut other = reads.clone();
    other.plans[q]
        .exit
        .iter_mut()
        .filter(|a| paged_x(a))
        .for_each(from_a_first_page);
    assert_eq!(open_exit_lens(&other, q, requests), refused);
    Ok(())
}

/// A control: on two GPUs, a paged exit fact on one rank that reads the other rank's lengths table
/// is refused at open.
#[test]
fn an_exit_fact_reading_the_other_ranks_lengths_is_refused() -> Result<(), String> {
    let (ix, d) = serving(2)?;
    let q = ix[0];
    let bufs: Vec<u64> = cache_facts(d, q).iter().map(|f| f.3.lens.buf).collect();
    let d2 = exit_lens_edited(d, q, |w| {
        w.buffer.0 = *bufs
            .iter()
            .find(|b| **b != w.buffer.0)
            .expect("the other rank's lengths");
    });
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::ExitLens)
    );
    Ok(())
}

/// The block diffusion plans: a host buffer that no event writes and a client-leaf fact reads is a
/// part. The input record's plan reads the prompt from its inbox, which becomes its part; the round
/// reads the prompt on the device, where the input record's upload put it (its leaf facts are
/// carried), so its leaves add no part.
#[test]
fn every_host_buffer_a_block_plans_leaf_reads_is_a_part() -> Result<(), String> {
    use coral_runtime_table_checks::staged_facts::opened::open_plan;
    use coral_runtime_table_checks::staged_facts::record_leaves::leaf_places;
    use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
    use coral_plan_ir::data::DeviceKindData;
    use coral_graph_ir::list;
    use coral_plan_ir::plugin::library::formats;
    use vstd::prelude::Ghost;
    type Codecs = list![Bf16, F32, I32, I64, U32];
    let b = coral_test_plans::block::plans(coral_test_plans::block::config(6))
        .map_err(|e| format!("{e:?}"))?;
    let d = &b.data;
    let fs = formats::<(), Codecs>(d).ok_or("a codec row with no format")?;
    let mut host_leaves = 0;
    for (q, plan) in d.plans.iter().enumerate() {
        let o = open_plan(&plan.entry, &d.reference_graph, &fs, Ghost::assume_new())
            .map_err(|x| format!("plan {q}: entry fact {x}"))?;
        let r = open_places(d, q, &mut 0).map_err(|e| format!("plan {q}: {e:?}"))?;
        for (buf, x) in leaf_places(&plan.entry, &o) {
            let alloc = &plan.frame.allocs[plan.frame.buffers[buf as usize].alloc as usize];
            if matches!(d.devices[alloc.device as usize].kind, DeviceKindData::Host) {
                assert!(
                    r.parts.iter().any(|p| p.buffer.0 == buf),
                    "plan {q}: client leaf {x}'s host buffer {buf} is no part"
                );
                host_leaves += 1;
            }
        }
    }
    assert!(
        host_leaves > 0,
        "no block plan reads a client leaf on the host"
    );
    Ok(())
}

/// The first paged entry fact of plan `q`, with the words of its old-rows guard (the one with three
/// words) changed by `edit`.
fn entry_guard_edited(
    d: &DeploymentData,
    q: usize,
    edit: impl Fn(&mut Vec<(i64, coral_plan_ir::data::WordData)>),
) -> DeploymentData {
    let mut d2 = alone(d, q);
    let x = d2.plans[q]
        .entry
        .iter()
        .position(|a| {
            matches!(a, AssertData::Stores { view, .. }
                if view.cells.iter().any(|c| !c.offset.words.is_empty()) && view.guards.iter().any(|g| g.words.len() == 3))
        })
        .expect("a paged entry fact with an old-rows guard");
    let AssertData::Stores { view, .. } = &mut d2.plans[q].entry[x] else {
        panic!("a Stores")
    };
    let g = view
        .guards
        .iter_mut()
        .find(|g| g.words.len() == 3)
        .expect("the old-rows guard");
    edit(&mut g.words);
    d2
}

/// A control: a paged entry fact whose old-rows guard reads the starts one word further than the
/// cells' table is refused.
#[test]
fn an_entry_fact_with_starts_one_word_further_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    // The guard's words: the length, then the next row's start (negated), then the row's start.
    let d2 = entry_guard_edited(d, q, |ws| {
        for (_, w) in ws.iter_mut().skip(1) {
            w.index.constant += 1;
        }
    });
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::EntryLens)
    );
    Ok(())
}

/// A control: a paged entry fact whose old-rows guard reads its lengths in another buffer than the
/// cells' is refused.
#[test]
fn an_entry_fact_with_lengths_elsewhere_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let d2 = entry_guard_edited(d, q, |ws| {
        ws[0].1.buffer.0 += 1;
    });
    assert_eq!(
        open_places(&d2, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::EntryLens)
    );
    Ok(())
}

/// `a` with its pages counted from a word of the batched request, as a fact of a store does whose
/// old pages leave: entry `p` of the request's row is page `p + first`. The word is the row's
/// length, so the fact reads a table that is there.
fn from_a_first_page(a: &mut AssertData) {
    let AssertData::Stores { view, .. } = a else {
        panic!("a Stores")
    };
    let word = view
        .guards
        .iter()
        .find_map(|g| g.words.first())
        .expect("a guard that loads the length")
        .1
        .clone();
    let mut guards: Vec<_> = view
        .guards
        .iter_mut()
        .filter(|g| g.words.is_empty())
        .collect();
    assert_eq!(
        guards.len(),
        2,
        "the position lies in the page, from both sides"
    );
    for g in &mut guards {
        let entry = g
            .linear
            .terms
            .iter()
            .find(|t| matches!(t.1, VarData::Dim(3)))
            .expect("the entry of the block table");
        g.words = vec![(entry.0, word.clone())];
    }
}

/// A control: one fact about a paged value counts its pages from a word and the store has none,
/// since each row lists all its pages. The checks of the plans take such a mix (each fact is right
/// of its own record: `one_side_that_keeps_every_page_is_for_startup_to_refuse` in
/// coral-plan-dataflow), and verified startup refuses it.
#[test]
fn a_fact_that_counts_from_a_first_page_where_every_page_stays_is_refused() -> Result<(), String> {
    let (ix, d) = serving(1)?;
    let q = ix[0];
    let paged = |a: &AssertData| matches!(a, AssertData::Stores { view, .. } if view.cells.iter().any(|c| !c.offset.words.is_empty()));
    let mut read = alone(d, q);
    from_a_first_page(
        read.plans[q]
            .entry
            .iter_mut()
            .find(|a| paged(a))
            .expect("a paged entry fact"),
    );
    assert_eq!(
        open_places(&read, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::EntryLens)
    );
    let mut left = alone(d, q);
    from_a_first_page(
        left.plans[q]
            .exit
            .iter_mut()
            .find(|a| paged(a))
            .expect("a paged exit fact"),
    );
    assert_eq!(
        open_places(&left, q, &mut 0).map(|_| ()),
        Err(PlanPlacesFault::ExitLens)
    );
    Ok(())
}
