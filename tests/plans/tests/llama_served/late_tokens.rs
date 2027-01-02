//! **A block opened before its tokens are there and closed behind the wait is the block made in
//! one**, byte for byte, over all serving plans of Llama 3.1 8B: rows that wait for their token
//! beside pieces of prompts whose tokens are known, blocks that are thrown away, and tokens that
//! are refused at the close. The plan has one block for all of them: each record goes over the last
//! one's, whether that went out, was closed and not sent, lost its tokens, or was refused by a
//! block table, and it lies where the first one lay.
use super::kept_block::{record, step_of, Dice};
use crate::records::{
    back, in_one, key_parts, listed, table, value, Given, OwnRuns, PlanRecords, KNOWN, TABLE_ROWS,
    TOKEN,
};
use coral_runtime_execution::session::control::FedToken;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::kept_block::step::{CloseBlockInputs, BlockBuilder};
use coral_plan_dataflow::block_table::NoTable;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::PluginBlockTable;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::record_build::open_written_record;
use coral_runtime_table_checks::staged_facts::record_check::CheckedBlock;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
use coral_runtime_table_checks::staged_facts::written::rows_give::{PageMarks, StepFault};
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::llama::{pages, plans};
use vstd::prelude::Ghost;

/// What verified startup of plan `o` keeps; `late`: the words of its steps may come last.
fn side(o: &PlanRecords<'_>, late: bool) -> BlockBuilder<NoWriter, NoTable> {
    let uploads = BlockUploads {
        contracts: o.contracts,
        list: &o.uploads,
    };
    let names = (&o.params.names, o.params.base.len(), [].as_slice());
    let side = BlockBuilder::open(
        &o.writer,
        &o.places,
        &o.leaves,
        o.entry,
        names,
        &o.at,
        (&uploads, None, None::<PluginBlockTable<NoTable>>),
    );
    let mut side = side.unwrap_or_else(|e| panic!("plan {} is not written: {e:?}", o.q));
    if late {
        let x = o
            .writer
            .leaves_plan
            .iter()
            .position(|l| l.node.base.0 == TOKEN)
            .expect("the words' input");
        assert!(
            side.take_late(&o.writer, x, Ghost::assume_new()),
            "plan {}: its words have no table of their own",
            o.q
        );
    }
    side
}

/// What came after the wait: the values of the step and the fed words.
fn came<'a>(
    o: &'a PlanRecords<'_>,
    batch: &'a Batch,
    x: (&'a [RequestInputWords<'a>], &'a [FedToken<'a>]),
) -> CloseBlockInputs<'a> {
    let uploads = BlockUploads {
        contracts: o.contracts,
        list: &o.uploads,
    };
    CloseBlockInputs {
        places: &o.places,
        batch,
        token_ids: x.0,
        fed: x.1,
        uploads,
    }
}

/// The block goes back to its side, from a record that was sent or was closed and does not go.
/// Where it lies, and how long it is.
fn home(
    side: &mut BlockBuilder<NoWriter, NoTable>,
    plan: usize,
    block: CheckedBlock,
) -> (*const u8, usize) {
    let (bytes, lent) = block.into_bytes();
    assert!(
        lent.is_some_and(|x| x.0 == plan),
        "the block is another plan's"
    );
    let at = (bytes.as_ptr(), bytes.len());
    back(side, (bytes, lent));
    at
}

#[test]
fn a_block_in_two_halves_is_the_block_in_one() {
    let p = plans(1).expect("the plans");
    let keys = key_parts(&p.deployment).expect("the keys");
    let mut opened = vec![];
    for (q, plan) in p.plans.iter().enumerate() {
        if let PlanRole::Serving(b) = &plan.role {
            let o =
                PlanRecords::open(&p.deployment, &keys, q, InvocationKind::Tokens).expect("a plan");
            let sides = (side(&o, false), side(&o, true));
            let room = (
                b.requests as usize,
                b.tokens as usize,
                o.writer.picks_plan.is_some(),
            );
            // Where the block of the halves lies, and the steps of the last record that was closed
            // on it.
            opened.push((o, sides, room, (None, 0)));
        }
    }
    let (mut d, mut marks) = (Dice(23), (PageMarks::new(), PageMarks::new()));
    let (mut waited, mut known, mut thrown, mut refused, mut left, mut shorter, mut untaken) =
        (0, 0, 0, [0; 2], 0, 0, 0);
    for n in 0..600 {
        let i = d.below(opened.len());
        let (o, (whole, halves), room, (place, last)) = &mut opened[i];
        let rows = record(
            &mut d,
            *room,
            o.places.cells[0].at.cells as usize,
            pages(1) as usize,
        );
        let (batch, all) = step_of(&rows);
        let token = o
            .writer
            .leaves_plan
            .iter()
            .position(|l| l.node.base.0 == TOKEN)
            .expect("the words' input");
        let token = &o.writer.leaves_plan[token..=token];
        // A row of one step goes on from the token of the step before: it waits. A piece of a
        // prompt does not.
        let waits: Vec<usize> = batch
            .requests
            .iter()
            .filter(|r| r.count == 1)
            .map(|r| r.first)
            .collect();
        let waits = |v: &LeafValue| v.node.base.0 == TOKEN && waits.contains(&v.step);
        let words = all.iter().filter(|v| v.node.base.0 == TOKEN).count();
        let late = all.iter().filter(|v| waits(v)).count();
        let early: Vec<LeafValue> = step_of(&rows).1.into_iter().filter(|v| !waits(v)).collect();
        let lists: Vec<_> = rows.iter().map(|r| r.pages.clone()).collect();
        let held = listed(TABLE_ROWS, &lists);
        let keys = InvocationKeys::Tokens(&batch);
        let given = |values| Given {
            pages: &held,
            values,
            fed: KNOWN,
            feed: None,
        };
        let one = o.within(o.ranges, &keys, &given(&all), |g| {
            in_one(whole, &o.writer, g, &mut marks.0, i)
        });
        let one = one.unwrap_or_else(|e| panic!("record {n}, plan {}: refused: {e:?}", o.q));
        // Now and then a block table does not take the record's pages: all but its late tokens are
        // written then, and the next record goes over them.
        if d.below(8) == 0 {
            let small = table(1);
            let said = o.within(o.ranges, &keys, &given(&early), |g| {
                open_written_record(g, &o.writer, halves, &mut marks.1, &small)
                    .map(|r| r.return_unused_block(halves))
            });
            untaken += usize::from(said.is_err());
        }
        let open = |halves: &mut BlockBuilder<NoWriter, NoTable>, marks: &mut PageMarks| {
            let half = o.within(o.ranges, &keys, &given(&early), |g| {
                halves.open_block(&o.writer, g, marks)
            });
            half.unwrap_or_else(|e| panic!("record {n}, plan {}: not opened: {e:?}", o.q))
        };
        let half = open(halves, &mut marks.1);
        // The plan has one block. While a record has it no other is opened, and none is made for
        // it.
        let second = o.within(o.ranges, &keys, &given(&early), |g| {
            halves.open_block(&o.writer, g, &mut marks.1).err()
        });
        assert_eq!(
            second,
            Some(StepFault::Out),
            "record {n}, plan {}: two records have one block",
            o.q
        );
        // One record in four is not made after all, or its tokens are refused; the same step is
        // opened again, or another one is next.
        let half = match d.below(16) {
            0 => {
                halves.return_open_block(half);
                thrown += 1;
                open(halves, &mut marks.1)
            }
            k @ 1..=2 if late > 0 => {
                let (mut values, mut fed) = (step_of(&rows).1, KNOWN);
                let at = values.iter().position(waits).expect("a word that waits");
                match k {
                    1 => values[at] = value(values[at].step, TOKEN, vec![128_256]),
                    _ => fed = &[FedToken::FromStep(9)],
                }
                let wrong = OwnRuns::of(&batch, token, &values);
                let said = halves.close_block(
                    &o.writer,
                    half,
                    &came(o, &batch, (&wrong.lent(), fed)),
                    i,
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                );
                let fault = said
                    .err()
                    .unwrap_or_else(|| panic!("record {n}: fault {k} of the words passed"));
                let right = match (k, fault) {
                    (
                        1,
                        StepFault::Value {
                            batch_index: Some(r),
                            ..
                        },
                    ) => batch.requests[r].first == step_of(&rows).1[at].step,
                    (2, StepFault::FromStep(s)) => s == 9,
                    _ => false,
                };
                assert!(right, "record {n}, fault {k}: {fault:?}");
                refused[k - 1] += 1;
                if d.below(2) == 0 {
                    left += 1;
                    home(whole, i, one);
                    continue;
                }
                open(halves, &mut marks.1)
            }
            _ => half,
        };
        let right = OwnRuns::of(&batch, token, &all);
        let two = halves.close_block(
            &o.writer,
            half,
            &came(o, &batch, (&right.lent(), KNOWN)),
            i,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        let two = two.unwrap_or_else(|e| panic!("record {n}, plan {}: not closed: {e:?}", o.q));
        assert!(
            one.bytes() == two.bytes() && one.params() == two.params(),
            "record {n}, plan {}",
            o.q
        );
        // The late tokens are in, and whether it is sent or not makes no difference to the block:
        // the next record on the plan may have fewer steps.
        shorter += usize::from(words < *last);
        *last = words;
        home(whole, i, one);
        let at = home(halves, i, two);
        assert_eq!(
            *place.get_or_insert(at),
            at,
            "record {n}, plan {}: a new block was made",
            o.q
        );
        waited += late;
        known += words - late;
    }
    assert!(
        waited > 400 && known > 400,
        "{waited} words waited, {known} did not"
    );
    assert!(
        shorter > 100 && left > 5 && untaken > 10,
        "{shorter} shorter, {left} left, {untaken} not taken"
    );
    assert!(
        thrown > 5 && refused.iter().all(|n| *n > 5),
        "{thrown} thrown away, {refused:?} refused"
    );
}
