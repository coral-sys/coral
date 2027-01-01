//! How a plan's inbox block is written, found at open (`open_block_writer`). Every serving plan of
//! Llama 3.1 8B on one MI210 and on two, of the tiny model, and the block diffusion plans are
//! accepted, and the bytes that their writers fill are those of the tables and leaves that the
//! plans' builder put in the inboxes, with the sizes written out here, no more and no fewer.
//! Controls, each refused by its own fault: a table that no writer knows, in the inbox that holds
//! the cells' tables, read by a kernel's fact in either GPU's copy, by an entry fact, by an exit
//! fact, by a name, by a kernel's view, or stored there by an entry fact; a table read one row past
//! its end; a read with no bound; a read of a copy that no word pairs tie to the inbox, directly or
//! through another kernel or copy; a read past an inbox's end; a leaf whose rows share bytes or
//! begin inside a word, or that is guarded, or keyed by another table; a read of the bytes between
//! a leaf's rows. A word of which the plan's copies say that it is at least a number takes that
//! number, and stays unwritten if anything else rests on it.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_table_checks::staged_facts::opened::open_plan;
use coral_runtime_table_checks::staged_facts::record_check::{InboxPart, InvocationPlaces};
use coral_runtime_table_checks::staged_facts::record_feed::FeedAt;
use coral_runtime_table_checks::staged_facts::record_numbers::NumberWord;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_writer::{
    open_block_writer, ConstWriteSpec, PlanBlockWriter, WriterFault,
};
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{
    AffineData, AllocData, ArgData, AssertData, BodyNodeData, BufferData, CellData, DeploymentData,
    DeviceKindData, EventData, LinearData, PinData, UnitData, VarData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_graph_ir::list;
use coral_plan_units::paged_read::TableAt;
use coral_plan_ir::plugin::library::formats;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::block;
use coral_test_plans::llama::plans;
use coral_test_plans::read::{only, ReadPlan, ReadPlans};
use coral_test_plans::tiny::paged::build_paged;
use vstd::prelude::Ghost;
use coral_plan_ir::data::kind_width;

type Codecs = list![Bf16, F32, I32, I64, U32];

/// Plan `q`'s writer, opened as a session opens it.
fn opened(
    d: &DeploymentData,
    q: usize,
) -> (InvocationPlaces, Result<PlanBlockWriter, WriterFault>) {
    let places = open_places(d, q, &mut 0).expect("places");
    let w = at_places(d, q, &places);
    (places, w)
}

/// Plan `q`'s writer for tables at `places`.
fn at_places(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
) -> Result<PlanBlockWriter, WriterFault> {
    let fs = formats::<(), Codecs>(d).expect("every codec row has a format");
    let facts = open_plan(
        &d.plans[q].entry,
        &d.reference_graph,
        &fs,
        Ghost::assume_new(),
    )
    .expect("entry facts");
    open_block_writer(d, q, places, &facts)
}

/// Why plan `q` has no writer.
fn refused(d: &DeploymentData, q: usize) -> Option<WriterFault> {
    opened(d, q).1.err()
}

/// Every table and leaf of the writer: its first byte in the block and the byte after its last.
fn spans(w: &PlanBlockWriter) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = w
        .leaves_plan
        .iter()
        .map(|l| (l.span_start, l.span_end))
        .collect();
    let mut table = |at: usize, words: u32, kind: WordKindData| {
        out.push((at, at + words as usize * kind_width(&kind) as usize))
    };
    for c in &w.cells_plans {
        table(c.starts_at, c.requests + 1, c.kind);
        table(c.lens_at, c.requests, c.kind);
        table(c.slots_at, c.tokens, c.slot_kind);
        c.first_at
            .iter()
            .for_each(|at| table(*at, c.requests, c.kind));
    }
    for x in &w.windows_plan {
        let c = &w.cells_plans[x.store];
        table(x.listed.0, c.requests, x.listed.1);
        table(x.low.0, c.tokens, x.low.1);
    }
    if let Some(k) = &w.picks_plan {
        table(k.at, k.entries, k.kind);
    }
    if let Some(f) = &w.feed_plan {
        table(f.has_at, f.tokens, WordKindData::I32);
        table(f.src_at, f.tokens, WordKindData::I32);
    }
    w.consts_plan.iter().for_each(|c| table(c.at, 1, c.kind));
    out
}

/// Which bytes of the block the writer fills. No two of its tables and leaves share one.
fn filled(w: &PlanBlockWriter) -> Vec<bool> {
    let mut out = vec![false; w.block_len];
    for (from, to) in spans(w) {
        for b in &mut out[from..to] {
            assert!(!*b, "two writers fill one byte of {from}..{to}");
            *b = true;
        }
    }
    out
}

/// The bytes of a table or leaf of a record of tokens, on a plan with room for the requests and
/// steps of `class`: a start for each request and one more, a length for each, the cell of each
/// step, the step of each output; the token of each step (32 bits) and its place (64); the place of
/// each output once more, and its seven settings.
fn bytes(home: &Home, class: BatchBucketWire) -> usize {
    let (rows, steps) = (class.requests as usize, class.tokens as usize);
    match home {
        Home::Shared(role) if role == "starts" => 4 * (rows + 1),
        Home::Shared(role) if role == "lens" => 4 * rows,
        Home::Shared(role) if role == "slots" => 8 * steps,
        Home::Shared(role) if role == "pick_rows" => 4 * rows,
        Home::Value(0, 0) => 4 * steps,
        Home::Value(1, 0) => 8 * steps,
        Home::Gathered(1) => 8 * rows,
        Home::Gathered(2) => 7 * 4 * rows,
        // A plan without a pick table has an output in every step's row.
        Home::Value(2, 0) if rows == steps => 7 * 4 * rows,
        _ => panic!("{home:?} is no table of a record of tokens"),
    }
}

fn serving(p: &ReadPlans) -> Vec<(usize, BatchBucketWire)> {
    let class = |(i, o): (usize, &ReadPlan)| match o.role {
        PlanRole::Serving(b) => Some((i, b)),
        _ => None,
    };
    p.plans.iter().enumerate().filter_map(class).collect()
}

/// Every serving plan's writer fills the bytes of its tables and leaves and no other, each where
/// the plans' builder put it.
fn as_the_builder(p: &ReadPlans, plans: usize) {
    let served = serving(p);
    assert_eq!(served.len(), plans);
    for (q, class) in served {
        let (places, w) = opened(&p.deployment, q);
        let w = w.unwrap_or_else(|e| panic!("plan {q}: {e:?}"));
        let parts: Vec<_> = places
            .parts
            .iter()
            .map(|x| (x.buffer, x.start, x.end))
            .collect();
        assert_eq!(w.part_starts, parts, "plan {q}");
        let mut want = vec![false; parts.last().expect("an inbox").2];
        for (_, home, buffer, from) in &p.plans[q].staged {
            let from = parts
                .iter()
                .find(|x| x.0 == *buffer)
                .expect("a part of the block")
                .1
                + *from as usize;
            want[from..from + bytes(home, class)].fill(true);
        }
        assert!(filled(&w) == want, "plan {q}: {:?}", spans(&w));
        let cells = &w.cells_plans[0];
        for (_, home, buffer, from) in &p.plans[q].staged {
            let part = parts
                .iter()
                .find(|x| x.0 == *buffer)
                .expect("a part of the block")
                .1;
            let leaf = |n: u64, picked: bool| {
                let of = |l: &&_| -> bool {
                    let l: &coral_runtime_table_checks::staged_facts::record_writer::LeafWriteSpec =
                        l;
                    (l.node.base.0, l.picked_only) == (n, picked)
                };
                w.leaves_plan.iter().find(of).map(|l| l.span_start)
            };
            let found = match home {
                Home::Shared(role) if role == "slots" => Some(cells.slots_at),
                Home::Shared(role) if role == "lens" => Some(cells.lens_at),
                Home::Shared(role) if role == "starts" => Some(cells.starts_at),
                Home::Shared(role) if role == "pick_rows" => w.picks_plan.map(|k| k.at),
                Home::Value(n, 0) => leaf(*n, false),
                Home::Gathered(n) => leaf(*n, true),
                _ => None,
            };
            assert_eq!(found, Some(part + *from as usize), "plan {q}: {home:?}");
        }
    }
}

/// Buffer `b` of plan `q` is on a host, and no unit writes it.
fn given_by_the_path(d: &DeploymentData, q: usize, b: BufferIx) -> bool {
    let p = &d.plans[q];
    let row = p.frame.allocs[p.frame.buffers[b.0 as usize].alloc as usize].device as usize;
    let events = p
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let written = events
        .flat_map(|e| &e.writes)
        .flat_map(|v| &v.write_units)
        .any(|c| c.buffer == b);
    matches!(d.devices[row].kind, DeviceKindData::Host) && !written
}

/// Plan `q` copies to buffer `b` from another device.
fn uploaded(d: &DeploymentData, q: usize, b: BufferIx) -> bool {
    let events = d.plans[q]
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let copies = events.filter(|e| e.launches.iter().any(|l| l.peer.is_some()));
    copies
        .flat_map(|e| &e.writes)
        .flat_map(|v| &v.write_units)
        .any(|c| c.buffer == b)
}

/// The plans that run no steps, the load and the block table's updates. The path opens no writer
/// for them, since it gives their host buffers itself: the weights' files and a table's zeros at
/// the load, a run of the table at an update. Asked all the same, the writer has nothing to write,
/// or refuses: by a host buffer that no unit of the plan writes, or at an update by the table,
/// where the run's place is the record's to say.
fn the_rest_write_nothing(p: &ReadPlans) {
    let rest = (0..p.plans.len()).filter(|q| !matches!(p.plans[*q].role, PlanRole::Serving(_)));
    let mut seen = 0;
    for q in rest {
        match opened(&p.deployment, q).1 {
            Ok(w) => assert_eq!((w.block_len, spans(&w)), (0, vec![]), "plan {q}"),
            Err(WriterFault::Unwritten { buffer, at: 0 }) => {
                assert!(
                    given_by_the_path(&p.deployment, q, buffer),
                    "plan {q}: {buffer:?}"
                );
            }
            Err(WriterFault::Unplaced { buffer })
                if matches!(p.plans[q].role, PlanRole::Update { .. }) =>
            {
                assert!(uploaded(&p.deployment, q, buffer), "plan {q}: {buffer:?}");
            }
            Err(e) => panic!("plan {q}, {:?}: {e:?}", p.plans[q].role),
        }
        seen += 1;
    }
    assert!(seen >= 2, "a load and an update");
}

#[test]
fn every_llama_plans_writer_fills_the_builders_tables() -> Result<(), String> {
    for (gpus, n) in [(1, 31), (2, 33)] {
        let p = plans(gpus)?;
        as_the_builder(p, n);
        the_rest_write_nothing(p);
    }
    Ok(())
}

#[test]
fn every_tiny_plans_writer_fills_the_builders_tables() -> Result<(), String> {
    let p = build_paged()?;
    as_the_builder(&p, 3);
    the_rest_write_nothing(&p);
    Ok(())
}

/// The input record's block is the prompt, a word of 64 bits for each place. A round's plan reads
/// the prompt where the input record left it, so its block is empty and it has no leaf to write.
#[test]
fn the_block_plans_writers_fill_the_prompt() -> Result<(), String> {
    const ROOM: usize = 6;
    let b = block::plans(block::config(ROOM as i64))?;
    let w = opened(&b.data, INPUT_PLAN)
        .1
        .map_err(|e| format!("{e:?}"))?;
    assert_eq!(filled(&w), [true; 8 * ROOM]);
    assert_eq!(
        (
            w.block_len,
            w.leaves_plan.len(),
            w.leaves_plan[0].picked_only
        ),
        (8 * ROOM, 1, false)
    );
    for q in [ROUND_PLAN, LOAD_PLAN] {
        let w = opened(&b.data, q)
            .1
            .map_err(|e| format!("plan {q}: {e:?}"))?;
        assert_eq!(
            (w.block_len, w.leaves_plan.len(), w.cells_plans.len()),
            (0, 0, 0),
            "plan {q}"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- Controls
/// `c + dim(d)`.
fn dim(c: i64, d: u64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![(1, VarData::Dim(d))],
        stride_terms: vec![],
    }
}

fn number(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The word of `buffer` at `index`, a 32-bit one.
fn word(buffer: BufferIx, index: LinearData) -> AffineData {
    AffineData {
        linear: number(0),
        words: vec![(
            1,
            WordData {
                buffer,
                index,
                kind: WordKindData::I32,
            },
        )],
    }
}

/// `n` words of `buffer` from word `at` on are at least 0.
fn table_fact(buffer: BufferIx, at: i64, n: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![number(n)],
        guards: vec![],
        conclusion: word(buffer, dim(at, 0)),
    }
}

/// `n` words of `buffer` from word `at` on are at most `most`.
fn at_most(buffer: BufferIx, at: i64, n: i64, most: i64) -> AssertData {
    let words = vec![(
        -1,
        WordData {
            buffer,
            index: dim(at, 0),
            kind: WordKindData::I32,
        },
    )];
    AssertData::AllHold {
        rank: 1,
        bounds: vec![number(n)],
        guards: vec![],
        conclusion: AffineData {
            linear: number(most),
            words,
        },
    }
}

/// A plan with a cache, a place of its rows' inbox that no table of it uses, and the copies of that
/// inbox.
struct Under {
    d: DeploymentData,
    q: usize,
    inbox: BufferIx,
    /// The first byte of the unused place, in the inbox: past the starts, before what comes next.
    gap_byte: usize,
    /// The device's copy that each unit with a cache fact reads, with the unit.
    copies: Vec<(usize, BufferIx)>,
}

fn under(d: &DeploymentData, q: usize) -> Under {
    let (places, w) = opened(d, q);
    let (t, w) = (&places.cells[0].at, w.expect("a writer"));
    let part = places
        .parts
        .iter()
        .find(|p| p.buffer.0 == t.starts.buf)
        .expect("the cells' part");
    let gap = (t.starts.at as usize + t.requests as usize + 1) * 4;
    assert!(
        !filled(&w)[part.start + gap..][..8].contains(&true),
        "two words that no writer fills"
    );
    let copies = (0..d.plans[q].units.len())
        .filter_map(|u| {
            let events = &d.contracts[d.plans[q].units[u].contract.0 as usize].events;
            let copy = |a: &AssertData| match a {
                AssertData::Apart { left, .. } => left.value.words.first().map(|(_, w)| w.buffer),
                _ => None,
            };
            events
                .iter()
                .flat_map(|e| &e.int_pre)
                .find_map(copy)
                .map(|b| (u, b))
        })
        .collect();
    // The controls change this plan alone. It has its writer as it is, so what refuses it is the
    // change.
    let d = only(d, &[q]);
    assert_eq!(refused(&d, q), None, "plan {q} as it is");
    Under {
        d,
        q,
        inbox: part.buffer,
        gap_byte: gap,
        copies,
    }
}

impl Under {
    /// Why the plan changed by `change` is refused.
    fn with(&self, change: impl FnOnce(&mut DeploymentData)) -> Option<WriterFault> {
        let mut d = self.d.clone();
        change(&mut d);
        refused(&d, self.q)
    }

    fn unwritten(&self) -> Option<WriterFault> {
        Some(WriterFault::Unwritten {
            buffer: self.inbox,
            at: self.gap_byte,
        })
    }

    fn contract(&self, u: usize) -> usize {
        self.d.plans[self.q].units[u].contract.0 as usize
    }

    /// The gap, as a word of 32 bits.
    fn gap_word_index(&self) -> i64 {
        self.gap_byte as i64 / 4
    }
}

/// The tiny plan whose picks have a table (its first), and the smallest plan of the 8B on two GPUs.
fn both() -> Result<[Under; 2], String> {
    let (tiny, two) = (build_paged()?, plans(2)?);
    Ok([under(&tiny.deployment, 0), under(&two.deployment, 0)])
}

/// A kernel's fact about a table that no writer knows, in the copy of the inbox on the kernel's own
/// GPU: the block would hold zeros there and pass the record check, which judges the inbox by the
/// cells' tables.
#[test]
fn an_unknown_table_that_a_kernels_fact_reads_is_refused() -> Result<(), String> {
    for (x, gpus) in both()?.into_iter().zip([1, 2]) {
        let mut seen: Vec<u64> = x.copies.iter().map(|c| c.1 .0).collect();
        seen.dedup();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), gpus, "a copy on each GPU");
        for b in seen {
            let &(u, copy) = x.copies.iter().find(|c| c.1 .0 == b).ok_or("a unit")?;
            let k = x.contract(u);
            let got = x.with(|d| {
                d.contracts[k].events[0]
                    .int_pre
                    .push(table_fact(copy, x.gap_word_index(), 2))
            });
            assert_eq!(got, x.unwritten(), "{gpus} GPUs, buffer {b}");
            let got = x.with(|d| {
                d.contracts[k].events[0]
                    .int_post
                    .push(table_fact(copy, x.gap_word_index(), 2))
            });
            assert_eq!(
                got,
                x.unwritten(),
                "{gpus} GPUs, buffer {b}, after the kernel"
            );
        }
    }
    Ok(())
}

/// The same table read by the plan's entry facts, exit facts, names and a kernel's view, or stored
/// in the inbox by an entry fact.
#[test]
fn an_unknown_table_is_refused_wherever_it_is_read() -> Result<(), String> {
    for x in both()? {
        let (q, at) = (x.q, x.gap_word_index());
        let &(u, copy) = x.copies.first().ok_or("a unit")?;
        let k = x.contract(u);
        assert_eq!(
            x.with(|d| d.plans[q].entry.push(table_fact(x.inbox, at, 1))),
            x.unwritten()
        );
        assert_eq!(
            x.with(|d| d.plans[q].exit.push(table_fact(copy, at, 1))),
            x.unwritten()
        );
        let name = x.with(|d| d.plans[q].units[u].binding.item_index = word(x.inbox, number(at)));
        assert_eq!(name, x.unwritten());
        let guard = x.with(|d| {
            d.contracts[k].inputs[0]
                .view
                .guards
                .push(word(copy, number(at)))
        });
        assert_eq!(guard, x.unwritten());
        let read = x.with(|d| {
            let v = &mut d.contracts[k].events[0].reads[0];
            (v.cells[0].buffer, v.cells[0].offset, v.cells[0].width) = (
                copy,
                AffineData {
                    linear: number(x.gap_byte as i64),
                    words: vec![],
                },
                4,
            );
        });
        assert_eq!(read, x.unwritten());
        // The first fact of the plan's own that an inbox stores, now of a node that no client
        // gives.
        let other = x.with(|d| {
            let g = &d.reference_graph;
            let kinds = |n: usize| &g.kinds[g.nodes[n].op as usize];
            let client =
                |n: &usize| matches!(kinds(*n), coral_graph_ir::data::OpKindData::ClientInput);
            let node = (0..g.nodes.len())
                .find(|n| !client(n))
                .expect("a computed node") as u64;
            let stored = d.plans[q].entry.iter_mut().find_map(|a| match a {
                AssertData::Stores { view, target } if view.cells[0].buffer == x.inbox => {
                    Some((view, target))
                }
                _ => None,
            });
            let (view, target) = stored.expect("a leaf");
            target.node.base.0 = node;
            view.cells[0].offset.linear.constant = x.gap_byte as i64;
        });
        assert_eq!(other, x.unwritten());
    }
    Ok(())
}

/// A table that a writer knows, read one row past its end, and a read that the plan does not bound.
/// The whole table is accepted.
#[test]
fn a_read_past_a_table_or_with_no_bound_is_refused() -> Result<(), String> {
    for x in both()? {
        let &(u, copy) = x.copies.first().ok_or("a unit")?;
        let k = x.contract(u);
        let (places, _) = opened(&x.d, x.q);
        let t = &places.cells[0].at;
        let rows = i64::from(t.requests);
        let with = |a: AssertData| x.with(|d| d.contracts[k].events[0].int_pre.push(a));
        assert_eq!(with(table_fact(copy, t.starts.at, rows + 1)), None);
        assert_eq!(with(table_fact(copy, t.starts.at, rows + 2)), x.unwritten());
        let past = Some(WriterFault::Unwritten {
            buffer: x.inbox,
            at: (t.lens.at + rows) as usize * 4,
        });
        assert_eq!(with(table_fact(copy, t.lens.at, rows + 1)), past);
        // `open_places` refuses these two already, so the writer is asked with the places of the
        // plan as it was.
        let unplaced = |index: LinearData| {
            let mut d = x.d.clone();
            let fact = AssertData::AllHold {
                rank: 1,
                bounds: vec![number(1)],
                guards: vec![],
                conclusion: word(copy, index),
            };
            d.contracts[k].events[0].int_pre.push(fact);
            at_places(&d, x.q, &places).err()
        };
        let refused = Some(WriterFault::Unplaced { buffer: copy });
        assert_eq!(unplaced(dim(t.lens.at, 0)), None, "a row of the lengths");
        assert_eq!(
            unplaced(dim(t.lens.at, 7)),
            refused,
            "a coordinate without a bound"
        );
        assert_eq!(unplaced(number(-1)), refused, "a word before the buffer");
    }
    Ok(())
}

/// The feed table of a class of one row, in the unused place: a fact that reads its two words
/// refuses the plan unless the places name both, and the writer fills those bytes and no other.
/// Controls: places that name `has` alone or `src` alone, and a table that does not lie in its
/// inbox.
#[test]
fn a_feed_table_is_written_where_the_places_have_both_its_words() -> Result<(), String> {
    for x in both()? {
        let &(u, copy) = x.copies.first().ok_or("a unit")?;
        let k = x.contract(u);
        let mut d = x.d.clone();
        d.contracts[k].events[0]
            .int_pre
            .push(table_fact(copy, x.gap_word_index(), 2));
        let (mut places, w) = opened(&d, x.q);
        assert_eq!(w.err(), x.unwritten(), "no table is named");
        let word = |at: i64| TableAt { buf: x.inbox.0, at };
        let mut with = |has: i64, src: i64, rows: u32| {
            places.feed = Some(FeedAt {
                has: word(has),
                src: word(src),
                tokens: rows,
                prev: 0,
            });
            at_places(&d, x.q, &places)
        };
        let before = filled(&opened(&x.d, x.q).1.map_err(|e| format!("{e:?}"))?);
        let w =
            with(x.gap_word_index(), x.gap_word_index() + 1, 1).map_err(|e| format!("{e:?}"))?;
        let f = w.feed_plan.ok_or("a feed table")?;
        let part = w
            .part_starts
            .iter()
            .find(|p| p.0 == x.inbox)
            .ok_or("the inbox's part")?
            .1;
        assert_eq!(
            (f.has_at, f.src_at, f.tokens),
            (part + x.gap_byte, part + x.gap_byte + 4, 1)
        );
        let more: Vec<usize> = (0..before.len())
            .filter(|b| filled(&w)[*b] != before[*b])
            .collect();
        assert_eq!(
            more,
            (part + x.gap_byte..part + x.gap_byte + 8).collect::<Vec<_>>()
        );
        let half = |at: usize| {
            Some(WriterFault::Unwritten {
                buffer: x.inbox,
                at,
            })
        };
        assert_eq!(
            with(x.gap_word_index(), x.gap_word_index(), 1).err(),
            half(x.gap_byte + 4),
            "`has` alone"
        );
        assert_eq!(
            with(x.gap_word_index() + 1, x.gap_word_index() + 1, 1).err(),
            half(x.gap_byte),
            "`src` alone"
        );
        let outside = Some(WriterFault::Outside { buffer: x.inbox });
        assert_eq!(with(x.gap_word_index(), 1 << 40, 1).err(), outside);
        assert_eq!(with(-1, x.gap_word_index(), 1).err(), outside);
        assert_eq!(
            with(x.gap_word_index(), x.gap_word_index() + 1, u32::MAX).err(),
            outside
        );
    }
    Ok(())
}

/// The first serving plan of `p` whose unused place has a word for each of its requests.
fn with_a_table_unused(p: &ReadPlans) -> Option<Under> {
    let d = &p.deployment;
    let fits = |q: usize| {
        let (places, w) = opened(d, q);
        let (t, w) = (places.cells[0].at, w.ok()?);
        let part = w.part_starts.iter().find(|x| x.0 .0 == t.starts.buf)?;
        let from = part.1 + (t.starts.at as usize + t.requests as usize + 1) * 4;
        let free = filled(&w)
            .get(from..from + 4 * t.requests as usize)?
            .to_vec();
        (!free.contains(&true)).then_some(q)
    };
    let q = serving(p).into_iter().find_map(|(q, _)| fits(q))?;
    Some(under(d, q))
}

/// **How many blocks of 4 positions each request had closed before the record**, in the unused
/// place. A plan's copies say it of the lengths and the starts, and the writer reads the 4 off that
/// fact. Said in another way, or by the kernel alone, the table has no writer, and the start
/// refuses the plan by the first of its words: it does not wait for words that nobody writes.
#[test]
fn closed_blocks_are_written_by_the_fact_of_the_plans_copies_alone() -> Result<(), String> {
    let (tiny, one, two) = (build_paged()?, plans(1)?, plans(2)?);
    let mut asked = 0;
    for p in [&tiny, one, two] {
        let Some(x) = with_a_table_unused(p) else {
            continue;
        };
        asked += 1;
        let (places, w) = opened(&x.d, x.q);
        let w = w.map_err(|e| format!("{e:?}"))?;
        let t = places.cells[0].at;
        let rows = t.requests;
        let part = w.part_starts.iter().find(|p| p.0 == x.inbox);
        let from = part.ok_or("the inbox's part")?.1 + x.gap_byte;
        let gap = x.gap_word_index();
        // `constant` and the words are at least 0 for each request: the length, the start behind
        // the request, its own start, and the table's word.
        let fact = |b: BufferIx, constant: i64, by: [i64; 4]| {
            let at = [t.lens.at, t.starts.at + 1, t.starts.at, gap];
            let words = by.iter().zip(at).filter(|(k, _)| **k != 0);
            AssertData::AllHold {
                rank: 1,
                bounds: vec![number(i64::from(rows))],
                guards: vec![],
                conclusion: AffineData {
                    linear: number(constant),
                    words: words
                        .map(|(k, at)| {
                            let word = WordData {
                                buffer: b,
                                index: dim(at, 0),
                                kind: WordKindData::I32,
                            };
                            (*k, word)
                        })
                        .collect(),
                },
            }
        };
        let (most, least) = ((0, [1, -1, 1, -4]), (3, [-1, 1, -1, 4]));
        // Each GPU's copy states `said`, and a kernel of that GPU reads the table.
        let with = |said: &[(i64, [i64; 4])]| {
            let mut d = x.d.clone();
            for (k, b) in x.uploads() {
                let all = said.iter().map(|(n, by)| fact(b, *n, *by));
                d.contracts[k].events[0].int_post.extend(all);
                let &(u, _) = x.copies.iter().find(|c| c.1 == b).expect("a kernel");
                let e = &mut d.contracts[x.contract(u)].events[0];
                e.int_pre.push(fact(b, most.0, most.1));
            }
            at_places(&d, x.q, &places)
        };
        let w = with(&[least, most]).map_err(|e| format!("{e:?}"))?;
        let found = |w: &PlanBlockWriter| -> Vec<_> {
            w.numbers_plan
                .iter()
                .map(|c| (c.at, c.words, matches!(c.what, NumberWord::ClosedBefore(4))))
                .collect()
        };
        assert_eq!(found(&w), [(from, rows, true)]);
        for (what, said) in [
            ("nobody says it", vec![]),
            ("from below alone", vec![least]),
            ("one position more", vec![(1, most.1)]),
            ("without the request's start", vec![(0, [1, -1, 0, -4])]),
            ("against the request's own start", vec![(0, [1, 1, -1, -4])]),
            ("of twice the length", vec![(0, [2, -1, 1, -4])]),
        ] {
            assert_eq!(with(&said).err(), x.unwritten(), "{what}");
        }
    }
    assert!(asked > 0, "no plan has room for the table");
    Ok(())
}

/// `n + c * w` is at least 0, for the word `w` of `kind` at `at` of `buffer`.
fn bound(buffer: BufferIx, at: i64, kind: WordKindData, (c, n): (i64, i64)) -> AssertData {
    let words = vec![(
        c,
        WordData {
            buffer,
            index: number(at),
            kind,
        },
    )];
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: number(n),
            words,
        },
    }
}

impl Under {
    /// The contract of each GPU's upload of the inbox, with the GPU's buffer.
    fn uploads(&self) -> Vec<(usize, BufferIx)> {
        let peer = |k: &usize| {
            self.d.contracts[*k].events[0]
                .launches
                .iter()
                .any(|l| l.peer.is_some())
        };
        let to = |k: usize| {
            let writes = &self.d.contracts[k].events[0].writes;
            writes
                .iter()
                .flat_map(|v| &v.cells)
                .map(|c| c.buffer)
                .find(|b| self.copies.iter().any(|c| c.1 == *b))
        };
        (0..self.d.plans[self.q].units.len())
            .map(|u| self.contract(u))
            .filter(peer)
            .filter_map(|k| Some((k, to(k)?)))
            .collect()
    }

    /// The plan where each GPU's upload states `facts` of the unused word, and a kernel of that GPU
    /// asks the first of them and reads the word's bytes, changed by `change`: the constants of its
    /// writer, or why it has none.
    fn asked(
        &self,
        facts: &[(WordKindData, (i64, i64))],
        change: impl FnOnce(&mut DeploymentData, usize, BufferIx),
    ) -> Result<Vec<(usize, i64)>, WriterFault> {
        let mut d = self.d.clone();
        for (k, b) in self.uploads() {
            let all = facts
                .iter()
                .map(|(kind, f)| bound(b, self.gap_word_index(), *kind, *f));
            d.contracts[k].events[0].int_post.extend(all);
            let &(u, _) = self
                .copies
                .iter()
                .find(|c| c.1 == b)
                .expect("a kernel of the GPU");
            let e = &mut d.contracts[self.contract(u)].events[0];
            e.int_pre.extend(
                facts
                    .first()
                    .map(|(kind, f)| bound(b, self.gap_word_index(), *kind, *f)),
            );
            let bytes = bytes_of(&e.reads[0], b, self.gap_byte as i64, 4);
            e.reads.push(bytes);
        }
        let &(u, copy) = self.copies.first().expect("a unit");
        change(&mut d, self.contract(u), copy);
        // `open_places` refuses some of the changes before the writer is asked, so it is asked with
        // the places of the plan as it was.
        let places = opened(&self.d, self.q).0;
        at_places(&d, self.q, &places).map(|w| {
            w.consts_plan
                .iter()
                .map(|c: &ConstWriteSpec| (c.at, c.value))
                .collect()
        })
    }
}

/// **A word that a kernel asks to be at least a number, and nothing more, takes that number.** The
/// writer fills its four bytes and no other byte more than before. The larger of two numbers
/// stands, and a number below 0 asks for 0. An upper bound beside it that the number keeps is left
/// to the record, which evaluates it; one that no such number keeps refuses the plan. A bound of a
/// word that a table has changes nothing.
#[test]
fn a_word_with_a_least_number_takes_that_number() -> Result<(), String> {
    use WordKindData::I32;
    for (x, gpus) in both()?.into_iter().zip([1, 2]) {
        assert_eq!(x.uploads().len(), gpus, "an upload for each GPU");
        let w = opened(&x.d, x.q).1.map_err(|e| format!("{e:?}"))?;
        assert!(
            w.consts_plan.is_empty(),
            "the plan as it is has no such word"
        );
        let at = w
            .part_starts
            .iter()
            .find(|p| p.0 == x.inbox)
            .ok_or("the inbox's part")?
            .1
            + x.gap_byte;
        let asked = |facts: &[(i64, i64)]| {
            let facts: Vec<_> = facts.iter().map(|f| (I32, *f)).collect();
            x.asked(&facts, |_, _, _| {})
        };
        assert_eq!(asked(&[(1, -192)]), Ok(vec![(at, 192)]), "{gpus} GPUs");
        assert_eq!(
            asked(&[(1, -192), (1, -1024), (1, -7)]),
            Ok(vec![(at, 1024)]),
            "the larger number"
        );
        assert_eq!(asked(&[(1, 5)]), Ok(vec![(at, 0)]), "at least -5");
        assert_eq!(
            asked(&[(1, -192), (-1, 192)]),
            Ok(vec![(at, 192)]),
            "and at most that very number"
        );
        // No number keeps both, so every record would be refused by the block's bytes: the plan is
        // refused at its startup.
        let none = x.unwritten().ok_or("a fault")?;
        assert_eq!(
            asked(&[(1, -192), (-1, 191)]),
            Err(none),
            "and at most one less"
        );
        assert_eq!(
            asked(&[(1, 1 - (1 << 31))]),
            Ok(vec![(at, i64::from(i32::MAX))]),
            "the word's largest number"
        );

        let mut d = x.d.clone();
        for (k, b) in x.uploads() {
            d.contracts[k].events[0]
                .int_post
                .push(bound(b, x.gap_word_index(), I32, (1, -192)));
        }
        let more = opened(&d, x.q).1.map_err(|e| format!("{e:?}"))?;
        let (before, after) = (filled(&w), filled(&more));
        let new: Vec<usize> = (0..before.len())
            .filter(|b| before[*b] != after[*b])
            .collect();
        assert_eq!(new, (at..at + 4).collect::<Vec<_>>());

        let (places, _) = opened(&x.d, x.q);
        let starts = places.cells.first().ok_or("cells")?.at.starts.at;
        let mut d = x.d.clone();
        for (k, b) in x.uploads() {
            d.contracts[k].events[0]
                .int_post
                .push(bound(b, starts, I32, (1, -3)));
        }
        let w = opened(&d, x.q).1.map_err(|e| format!("{e:?}"))?;
        assert!(w.consts_plan.is_empty(), "the first start is the batch's");
    }
    Ok(())
}

/// **Controls: the word stays unwritten** where no copy asks for a number, and where anything but
/// such a bound rests on it: then the number would pass for a value that nobody chose. A number
/// that the word does not hold, and one word asked for as two kinds, are refused by a name of their
/// own.
#[test]
fn a_word_that_is_more_than_a_least_number_stays_unwritten() -> Result<(), String> {
    use WordKindData::{I32, U32};
    let least = [(I32, (1, -192))];
    for x in both()? {
        let (q, at) = (x.q, x.gap_word_index());
        let unwritten = Err(x.unwritten().ok_or("a fault")?);
        let let_in = std::cell::RefCell::new(vec![]);
        let with = |what: &'static str, change: &dyn Fn(&mut DeploymentData, usize, BufferIx)| {
            let got = x.asked(&least, change);
            if got != unwritten {
                let_in.borrow_mut().push((what, got));
            }
        };
        assert_eq!(
            x.asked(&[], |_, _, _| {}),
            unwritten,
            "a kernel reads the word, and no copy says anything of it"
        );
        assert_eq!(
            x.asked(&[(I32, (-1, 192))], |_, _, _| {}),
            unwritten,
            "at most a number"
        );
        assert_eq!(
            x.asked(&[(I32, (2, -192))], |_, _, _| {}),
            unwritten,
            "twice the word"
        );
        with("the kernel alone asks for the number", &|d, _, _| {
            for (k, _) in x.uploads() {
                d.contracts[k].events[0].int_post.pop();
            }
        });
        // A fact with a coordinate says of each word of a table what a plain one says of one word.
        // That the number keeps it is no other reading of the word.
        let kept = x.asked(&least, |d, k, b| {
            d.contracts[k].events[0].int_pre.push(table_fact(b, at, 1))
        });
        assert!(
            kept.is_ok() && kept == x.asked(&least, |_, _, _| {}),
            "a table's fact that the number keeps: {kept:?}"
        );
        with("a table's fact that the number breaks", &|d, k, b| {
            d.contracts[k].events[0]
                .int_pre
                .push(at_most(b, at, 1, 191));
        });
        let more = x.asked(&least, |d, k, b| {
            d.contracts[k].events[0].int_pre.push(table_fact(b, at, 2))
        });
        assert!(
            matches!(more, Err(WriterFault::Unwritten { .. })),
            "a table's fact over a word without a number: {more:?}"
        );
        let beside = x.asked(&least, |d, k, b| {
            d.contracts[k].events[0]
                .int_pre
                .push(bound(b, at + 1, I32, (1, -192)));
        });
        let its_own = WriterFault::Unwritten {
            buffer: x.inbox,
            at: x.gap_byte + 4,
        };
        assert_eq!(
            beside,
            Err(its_own),
            "the word beside it, which a kernel alone bounds"
        );
        let two = |b: BufferIx| {
            let mut words = word(b, number(at)).words;
            words.push((
                -1,
                WordData {
                    buffer: b,
                    index: number(0),
                    kind: I32,
                },
            ));
            let conclusion = AffineData {
                linear: number(0),
                words,
            };
            AssertData::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion,
            }
        };
        with("a fact that compares it with another word", &|d, k, b| {
            d.contracts[k].events[0].int_pre.push(two(b));
        });
        with("a guard", &|d, k, b| {
            d.contracts[k].inputs[0]
                .view
                .guards
                .push(word(b, number(at)))
        });
        with("a place", &|d, k, b| {
            d.contracts[k].events[0].reads[0].cells[0]
                .offset
                .words
                .extend(word(b, number(at)).words);
        });
        with("a count of items", &|d, k, b| {
            d.contracts[k].items.words = word(b, number(at)).words
        });
        with("a launch's argument", &|d, k, b| {
            let value = word(b, number(at));
            d.contracts[k].events[0].launches[0]
                .args
                .push(ArgData::Scalar { value, width: 4 });
        });
        with("a port", &|d, k, b| {
            let v = bytes_of(&d.contracts[k].inputs[0].view, b, x.gap_byte as i64, 4);
            d.contracts[k].inputs[0].view = v;
        });
        with("a name", &|d, _, b| {
            d.plans[q].units[x.copies[0].0].binding.item_index = word(b, number(at))
        });
        with("the plan's exit", &|d, _, b| {
            d.plans[q].exit.push(bound(b, at, I32, (1, -192)))
        });
        assert_eq!(let_in.into_inner(), vec![]);

        let refused = |facts: &[(WordKindData, (i64, i64))]| matches!(x.asked(facts, |_, _, _| {}), Err(WriterFault::Constant { word, .. }) if word == at as u64);
        assert!(refused(&[(I32, (1, -(1 << 31)))]), "a number past the word");
        assert!(refused(&[(I32, (1, i64::MIN))]), "a number past every word");
        assert!(
            refused(&[(I32, (1, -192)), (U32, (1, -192))]),
            "one word asked for as two kinds"
        );
    }
    Ok(())
}

/// The block plan's input record copies its prompt to the request's buffer part and states no word
/// pairs. Every byte of that inbox is the prompt's, so whichever byte a read of that part finds, a
/// writer filled it. (An inbox with a gap: `a kernel reads a copy without word pairs` below.)
#[test]
fn a_copy_of_an_inbox_with_every_byte_written_may_be_read() -> Result<(), String> {
    let mut d = block::plans(block::config(6))?.data;
    assert_eq!(refused(&d, INPUT_PLAN), None);
    let inbox = open_places(&d, INPUT_PLAN, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .parts[0]
        .buffer;
    let k = d.plans[INPUT_PLAN]
        .units
        .iter()
        .map(|u| u.contract.0 as usize)
        .find(|k| {
            d.contracts[*k].events[0]
                .reads
                .iter()
                .any(|v| v.cells.iter().any(|c| c.buffer == inbox))
        });
    let k = k.ok_or("a copy of the inbox")?;
    let buffer = d.contracts[k].events[0].writes[0].cells[0].buffer;
    d.plans[INPUT_PLAN].exit.push(table_fact(buffer, 0, 1));
    assert_eq!(refused(&d, INPUT_PLAN), None);
    Ok(())
}

/// A leaf that no writer writes: rows that begin inside a word, a guard, an element from the second
/// on, and an index off the pick table's.
#[test]
fn a_leaf_in_another_form_is_refused() -> Result<(), String> {
    let p = build_paged()?;
    let (d, q) = (&p.deployment, 0);
    let w = opened(d, q).1.map_err(|e| format!("{e:?}"))?;
    let of = |picked: bool| {
        w.leaves_plan
            .iter()
            .find(|l| l.picked_only == picked)
            .map(|l| l.fact_index)
            .ok_or("a leaf")
    };
    let (each, picked) = (of(false)?, of(true)?);
    let with = |x: usize, change: &dyn Fn(&mut AssertData)| {
        let mut d = d.clone();
        change(&mut d.plans[q].entry[x]);
        refused(&d, q)
    };
    let leaf = |fact: usize| Some(WriterFault::Leaf { fact });
    let stores = |a: &mut AssertData,
                  f: &dyn Fn(
        &mut coral_plan_ir::data::ViewData,
        &mut coral_plan_ir::data::TargetData,
    )| {
        if let AssertData::Stores { view, target } = a {
            f(view, target);
        }
    };
    let row = |a: &mut AssertData| stores(a, &|v, _| v.cells[0].offset.linear.terms[0].0 += 1);
    let guard = |a: &mut AssertData| {
        stores(a, &|v, _| {
            v.guards.push(AffineData {
                linear: dim(0, 0),
                words: vec![],
            })
        })
    };
    let element = |a: &mut AssertData| stores(a, &|_, t| t.element.linear.constant = 1);
    let other = |a: &mut AssertData| stores(a, &|_, t| t.index.words[0].1.index.constant += 1);
    assert_eq!(with(each, &row), leaf(each));
    assert_eq!(with(each, &guard), leaf(each));
    assert_eq!(with(each, &element), leaf(each));
    assert_eq!(with(picked, &row), leaf(picked));
    assert_eq!(with(picked, &other), leaf(picked));
    Ok(())
}

/// A leaf whose rows have bytes between them has a writer, and what lies between is no writer's: a
/// plan may read the rows' words and the zeros of no other. DeepSeek-V2-Lite's turn of the key
/// reads the second word of each pair.
#[test]
fn rows_with_bytes_between_them_are_read_and_the_bytes_between_are_not() -> Result<(), String> {
    let a = Attack::new()?;
    let w = a
        .with_rows_apart(|_, _, _, _| {})
        .map_err(|e| format!("{e:?}"))?;
    let l = w.leaves_plan.last().ok_or("a leaf")?;
    assert_eq!(
        (l.elem_count, l.elem_stride, l.row_stride),
        (1, 4, 8),
        "one word a row, every second word"
    );
    assert_eq!(
        (l.span_start, l.span_end),
        (l.part_start + 4, w.block_len),
        "the last row ends the part"
    );

    // `n` words of the new inbox, `step` words from one to the next, from word `at` on.
    let words = |b: BufferIx, at: i64, step: i64, n: i64| {
        let index = LinearData {
            constant: at,
            terms: vec![(step, VarData::Dim(0))],
            stride_terms: vec![],
        };
        AssertData::AllHold {
            rank: 1,
            bounds: vec![number(n)],
            guards: vec![],
            conclusion: word(b, index),
        }
    };
    let q = a.x.q;
    let read = |at: i64, step: i64, more: i64| {
        let mut of = (BufferIx(0), 0);
        let got = a.with_rows_apart(|d, b, rows, _| {
            of = (b, rows);
            d.plans[q].entry.push(words(b, at, step, rows + more));
        });
        (got.err(), of.0, of.1)
    };
    assert_eq!(read(1, 2, 0).0, None, "the rows' words");
    for (at, step, more, byte) in [
        (0, 2, 0, 0),
        (0, 1, 0, 0),
        (1, 1, 0, 8),
        (3, 2, -1, usize::MAX),
    ] {
        let (got, b, _) = read(at, step, more);
        let want = (byte != usize::MAX).then_some(WriterFault::Unwritten {
            buffer: b,
            at: byte,
        });
        assert_eq!(got, want, "from word {at} by {step}");
    }
    let (got, b, rows) = read(1, 2, 1);
    assert_eq!(
        got,
        Some(WriterFault::Unwritten {
            buffer: b,
            at: (1 + 2 * rows as usize) * 4
        }),
        "a row too many"
    );

    // Rows that share bytes, or that begin inside a word.
    for step in [0, 2, 3, 6, 9] {
        let mut fact = 0;
        let got = a.with_rows_apart(|d, _, _, _| {
            fact = d.plans[q].entry.len() - 1;
            if let AssertData::Stores { view, .. } = &mut d.plans[q].entry[fact] {
                view.cells[0].offset.linear.terms[0].0 = step;
            }
        });
        assert_eq!(
            got.err(),
            Some(WriterFault::Leaf { fact }),
            "a row each {step} bytes"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- Ways around the walk
/// Bytes `from .. from + n` of `buffer`, read or written one by one.
fn bytes_of(like: &ViewData, buffer: BufferIx, from: i64, n: i64) -> ViewData {
    let cell = CellData {
        buffer,
        offset: AffineData {
            linear: dim(from, 0),
            words: vec![],
        },
        width: 1,
    };
    ViewData {
        rank: 1,
        bounds: vec![number(n)],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        ..like.clone()
    }
}

/// The tiny plan whose picks have a table, and what the attacks below need of it.
struct Attack {
    x: Under,
    places: InvocationPlaces,
    /// The units that fill the slot from the inbox and the GPU's copy from the slot, and a
    /// kernel's.
    fill: usize,
    upload: usize,
    kernel: usize,
    /// The GPU's copy, and the bytes of the inbox.
    copy: BufferIx,
    len: i64,
}

impl Attack {
    fn new() -> Result<Attack, String> {
        let x = under(&build_paged()?.deployment, 0);
        let places = open_places(&x.d, x.q, &mut 0).map_err(|e| format!("{e:?}"))?;
        let &(kernel, copy) = x.copies.first().ok_or("a unit")?;
        let event = |u: usize| &x.d.contracts[x.contract(u)].events[0];
        let units = 0..x.d.plans[x.q].units.len();
        let of = |b: BufferIx| {
            units
                .clone()
                .find(|u| event(*u).reads.iter().any(|v| v.cells[0].buffer == b))
        };
        let fill = of(x.inbox).ok_or("a fill")?;
        let upload = of(event(fill).writes[0].cells[0].buffer).ok_or("an upload")?;
        assert!(
            event(upload)
                .writes
                .iter()
                .any(|v| v.cells[0].buffer == copy),
            "the upload fills the GPU's copy"
        );
        let part = places
            .parts
            .iter()
            .find(|p| p.buffer == x.inbox)
            .ok_or("a part")?;
        let len = (part.end - part.start) as i64;
        Ok(Attack {
            x,
            places,
            fill,
            upload,
            kernel,
            copy,
            len,
        })
    }

    /// A new buffer of `len` bytes, beside `like`.
    fn buffer(&self, d: &mut DeploymentData, like: BufferIx) -> BufferIx {
        let f = &mut d.plans[self.x.q].frame;
        let device = f.allocs[f.buffers[like.0 as usize].alloc as usize].device;
        f.allocs.push(AllocData {
            device,
            tiles: vec![number(self.len)],
        });
        f.buffers.push(BufferData {
            alloc: f.allocs.len() as u64 - 1,
            first: 0,
            count: 1,
        });
        BufferIx(f.buffers.len() as u64 - 1)
    }

    /// One more unit at the plan's end: the launches of unit `like`, with one event that `event`
    /// fills in.
    fn unit(
        &self,
        d: &mut DeploymentData,
        like: usize,
        event: impl FnOnce(&mut EventData, &ViewData),
    ) {
        let q = self.x.q;
        let mut unit: UnitData = d.plans[q].units[like].clone();
        let mut k = d.contracts[unit.contract.0 as usize].clone();
        k.events.truncate(1);
        let e = &mut k.events[0];
        let view = e.reads[0].clone();
        (e.reads, e.writes, e.int_pre, e.int_post) = (vec![], vec![], vec![], vec![]);
        event(e, &view);
        (k.inputs, k.outputs, k.body) = (vec![], vec![], vec![]);
        k.items = AffineData {
            linear: number(1),
            words: vec![],
        };
        let b = &mut unit.binding;
        (b.inputs, b.outputs, b.body_nodes) = (vec![], vec![], vec![]);
        (b.item_group, b.item_index) = (
            AffineData {
                linear: number(0),
                words: vec![],
            },
            AffineData {
                linear: number(0),
                words: vec![],
            },
        );
        unit.contract.0 = d.contracts.len() as u64;
        d.contracts.push(k);
        d.plans[q].units.push(unit);
    }

    /// A copy of the inbox to a new buffer on the GPU, by a new slot, that states no word pairs.
    fn copied(&self, d: &mut DeploymentData) -> BufferIx {
        let slot = d.contracts[self.x.contract(self.fill)].events[0].writes[0].cells[0].buffer;
        let (slot, dev) = (self.buffer(d, slot), self.buffer(d, self.copy));
        self.moves(d, self.fill, (self.x.inbox, 0), (slot, 0), self.len);
        self.moves(d, self.upload, (slot, 0), (dev, 0), self.len);
        dev
    }

    /// A unit like `like` that moves `n` bytes and states nothing.
    fn moves(
        &self,
        d: &mut DeploymentData,
        like: usize,
        from: (BufferIx, i64),
        to: (BufferIx, i64),
        n: i64,
    ) {
        self.unit(d, like, |e, v| {
            e.reads.push(bytes_of(v, from.0, from.1, n));
            e.writes.push(bytes_of(v, to.0, to.1, n));
        });
    }

    /// Why the plan changed by `change` has no writer, where the plan has one more inbox, `full`: a
    /// copy of its token leaf's table and nothing else, so a writer fills every byte. `change` gets
    /// that inbox and its bytes.
    fn with_full(
        &self,
        change: impl FnOnce(&mut DeploymentData, BufferIx, i64),
    ) -> Option<WriterFault> {
        let mut d = self.x.d.clone();
        let full = self.buffer(&mut d, self.x.inbox);
        let w = at_places(&d, self.x.q, &self.places).expect("a writer");
        let leaf = w
            .leaves_plan
            .iter()
            .find(|l| !l.picked_only)
            .expect("a leaf of every row");
        let len = leaf.span_end - leaf.span_start;
        let mut fact = d.plans[self.x.q].entry[leaf.fact_index].clone();
        if let AssertData::Stores { view, .. } = &mut fact {
            view.cells[0].buffer = full;
            view.cells[0].offset.linear.constant = 0;
        }
        d.plans[self.x.q].entry.push(fact);
        let mut places = open_places(&self.x.d, self.x.q, &mut 0).expect("places");
        places.parts.push(InboxPart {
            buffer: full,
            start: w.block_len,
            end: w.block_len + len,
        });
        assert_eq!(
            at_places(&d, self.x.q, &places).err(),
            None,
            "a third inbox, all of it written"
        );
        change(&mut d, full, len as i64);
        at_places(&d, self.x.q, &places).err()
    }

    /// The writer of the plan changed by `change`, where the new inbox's table has its rows apart:
    /// each row lies after as many bytes as it has, which no writer fills. `change` gets the inbox,
    /// its rows and the bytes of one.
    fn with_rows_apart(
        &self,
        change: impl FnOnce(&mut DeploymentData, BufferIx, i64, i64),
    ) -> Result<PlanBlockWriter, WriterFault> {
        let mut d = self.x.d.clone();
        let q = self.x.q;
        let w = at_places(&d, q, &self.places).expect("a writer");
        let leaf = w
            .leaves_plan
            .iter()
            .find(|l| !l.picked_only)
            .expect("a leaf of every row");
        let own = leaf.elem_count * leaf.elem_stride;
        let rows = (leaf.span_end - leaf.span_start) / own;
        let apart = self.buffer(&mut d, self.x.inbox);
        d.plans[q]
            .frame
            .allocs
            .last_mut()
            .expect("the new one")
            .tiles = vec![number((2 * own * rows) as i64)];
        let mut fact = d.plans[q].entry[leaf.fact_index].clone();
        if let AssertData::Stores { view, .. } = &mut fact {
            view.cells[0].buffer = apart;
            let l = &mut view.cells[0].offset.linear;
            (l.constant, l.terms[0].0) = (own as i64, 2 * own as i64);
        }
        d.plans[q].entry.push(fact);
        let mut places = open_places(&self.x.d, q, &mut 0).expect("places");
        places.parts.push(InboxPart {
            buffer: apart,
            start: w.block_len,
            end: w.block_len + 2 * own * rows,
        });
        change(&mut d, apart, rows as i64, own as i64);
        at_places(&d, q, &places)
    }

    /// Why the plan changed by `change` has no writer, at the places of the plan as it was.
    fn with(&self, change: impl FnOnce(&mut DeploymentData)) -> Option<WriterFault> {
        let mut d = self.x.d.clone();
        change(&mut d);
        at_places(&d, self.x.q, &self.places).err()
    }
}

/// The word pairs, each way, that say the first `n` words of `x` are those of `y`.
fn equal(x: BufferIx, y: BufferIx, n: i64) -> [AssertData; 2] {
    [(x, y), (y, x)].map(|(a, b)| {
        let mut words = word(a, dim(0, 0)).words;
        words.push((-1, word(b, dim(0, 0)).words.remove(0).1));
        let conclusion = AffineData {
            linear: number(0),
            words,
        };
        AssertData::AllHold {
            rank: 1,
            bounds: vec![number(n)],
            guards: vec![],
            conclusion,
        }
    })
}

/// Ways to read a byte that no writer fills, which a walk over the facts and the words alone would
/// let through. Each is refused, by the fault that names it.
#[test]
fn no_way_around_the_walk_reads_an_unwritten_byte() -> Result<(), String> {
    let a = Attack::new()?;
    let (gap, at, kernel, copy) = (a.x.gap_byte as i64, a.x.gap_word_index(), a.kernel, a.copy);
    let k = a.x.contract(kernel);
    let unplaced = |b: u64| {
        Some(WriterFault::Unplaced {
            buffer: BufferIx(b),
        })
    };
    let next = a.x.d.plans[a.x.q].frame.buffers.len() as u64;
    let gap_word = || word(copy, number(at));
    let mut seen: Vec<(&str, Option<WriterFault>, Option<WriterFault>)> = vec![];

    // The new buffers are the slot, `next`, and the GPU's, `next + 1`.
    let got = a.with(|d| {
        let dev = a.copied(d);
        a.unit(d, kernel, |e, v| e.reads.push(bytes_of(v, dev, gap, 4)));
    });
    seen.push((
        "a kernel reads a copy without word pairs",
        got,
        unplaced(next + 1),
    ));
    let got = a.with(|d| {
        let dev = a.copied(d);
        let v = bytes_of(&d.contracts[k].inputs[0].view, dev, gap, 4);
        d.contracts[k].inputs[0].view = v;
    });
    seen.push((
        "a port in a copy without word pairs",
        got,
        unplaced(next + 1),
    ));
    let got = a.with(|d| {
        let dev = a.copied(d);
        let more = a.buffer(d, copy);
        a.unit(d, kernel, |e, v| {
            e.reads.push(bytes_of(v, dev, 0, a.len));
            e.writes.push(bytes_of(v, more, 0, a.len));
        });
        a.unit(d, kernel, |e, _| e.int_pre.push(table_fact(more, at, 1)));
    });
    seen.push((
        "a word in what a kernel made of such a copy",
        got,
        unplaced(next + 1),
    ));
    let end = Some(WriterFault::Unwritten {
        buffer: a.x.inbox,
        at: a.len as usize,
    });
    let got = a.with(|d| {
        d.contracts[k].events[0]
            .int_pre
            .push(table_fact(copy, a.len / 4, 1))
    });
    seen.push((
        "a word past the first part, where the second part's table starts",
        got,
        end,
    ));
    let got = a.with(|d| {
        a.moves(d, a.upload, (a.x.inbox, gap), (copy, 0), 4);
        a.unit(d, kernel, |e, _| e.int_pre.push(table_fact(copy, 0, 1)));
    });
    seen.push((
        "a second copy, of another place, into the tied copy",
        got,
        unplaced(copy.0),
    ));
    let got = a.with(|d| {
        let slot = d.contracts[a.x.contract(a.fill)].events[0].writes[0].cells[0].buffer;
        let host = a.buffer(d, slot);
        let dev = a.buffer(d, copy);
        a.moves(d, a.upload, (host, 0), (dev, 0), 8);
        a.unit(d, kernel, |e, v| e.reads.push(bytes_of(v, dev, 0, 4)));
    });
    seen.push((
        "a host buffer that nobody fills",
        got,
        Some(WriterFault::Unwritten {
            buffer: BufferIx(next),
            at: 0,
        }),
    ));
    // The same memory under another buffer's name.
    let got = a.with(|d| {
        let f = &mut d.plans[a.x.q].frame;
        let shared = f.buffers[copy.0 as usize].clone();
        f.buffers.push(shared);
        a.unit(d, kernel, |e, v| {
            e.reads.push(bytes_of(v, BufferIx(next), gap, 4))
        });
    });
    seen.push((
        "the copy's memory under another buffer's name",
        got,
        a.x.unwritten(),
    ));
    let got = a.with(|d| {
        let copies = d.contracts[a.x.contract(a.upload)].events[0]
            .launches
            .clone();
        a.unit(d, kernel, |e, v| {
            e.launches.extend(copies);
            e.reads.push(bytes_of(v, copy, gap, 4));
        });
    });
    seen.push(("a kernel in one event with a copy", got, a.x.unwritten()));
    let got = a.with(|d| {
        a.unit(d, a.fill, |e, v| {
            e.reads.push(bytes_of(v, a.x.inbox, gap, 4))
        })
    });
    seen.push((
        "the host reads the inbox and writes nothing",
        got,
        a.x.unwritten(),
    ));
    let got = a.with(|d| d.contracts[k].items.words = gap_word().words);
    seen.push(("the count of a unit's items", got, a.x.unwritten()));
    let got = a.with(|d| {
        let node = BodyNodeData {
            op: 0,
            args: vec![],
            len: gap_word(),
        };
        d.contracts[k].body.push(node);
    });
    seen.push(("the length of a body node", got, a.x.unwritten()));
    let got = a.with(|d| d.contracts[k].events[0].launches[0].grid.push(gap_word()));
    seen.push(("a launch's grid", got, a.x.unwritten()));
    let got = a.with(|d| {
        d.contracts[k].events[0].launches[0]
            .args
            .push(ArgData::Scalar {
                value: gap_word(),
                width: 4,
            });
    });
    seen.push(("a launch's argument", got, a.x.unwritten()));
    let got = a.with(|d| {
        let units = &mut d.plans[a.x.q].units;
        let pin = units
            .iter_mut()
            .flat_map(|u| &mut u.binding.inputs)
            .find_map(|t| t.pin.as_mut());
        let pin: &mut PinData = pin.expect("a pinned name");
        pin.count = number(a.places.cells[0].at.requests as i64 + 1);
    });
    seen.push((
        "a pinned name with one row more than its port",
        got,
        a.x.unwritten(),
    ));

    // The new buffers: the full inbox, `next`, a slot and the GPU's. The slot is refused already
    // where its word pairs are stated.
    let got = a.with_full(|d, full, len| {
        let slot = a.buffer(d, full);
        let dev = a.buffer(d, copy);
        a.unit(d, a.fill, |e, v| {
            e.reads
                .extend([bytes_of(v, full, 0, len), bytes_of(v, a.x.inbox, gap, 4)]);
            e.writes.push(bytes_of(v, slot, 0, len + 4));
            e.int_post.extend(equal(slot, full, len / 4));
        });
        a.moves(d, a.upload, (slot, len), (dev, 0), 4);
        a.unit(d, kernel, |e, v| e.reads.push(bytes_of(v, dev, 0, 4)));
    });
    seen.push((
        "one copy of a full inbox, stated equal, and of a gap in another",
        got,
        unplaced(next + 1),
    ));
    let nowhere = |v: &ViewData| ViewData {
        cells: vec![],
        write_units: vec![],
        ..v.clone()
    };
    let got = a.with(|d| {
        a.unit(d, a.fill, |e, v| {
            e.reads.push(bytes_of(v, a.x.inbox, gap, 4));
            e.writes.push(nowhere(v));
        });
    });
    seen.push((
        "the host reads the inbox and writes a view without a cell",
        got,
        a.x.unwritten(),
    ));
    let got = a.with(|d| {
        let to = a.buffer(d, a.x.inbox);
        a.unit(d, a.fill, |e, v| {
            e.reads.push(bytes_of(v, a.x.inbox, gap, 4));
            e.writes.push(bytes_of(v, to, 0, 0));
        });
    });
    seen.push((
        "the host reads the inbox and writes no byte",
        got,
        a.x.unwritten(),
    ));
    let nobody = Some(WriterFault::Unwritten {
        buffer: BufferIx(next),
        at: 0,
    });
    let got = a.with(|d| {
        let host = a.buffer(d, a.x.inbox);
        let dev = a.buffer(d, copy);
        a.unit(d, a.fill, |e, v| e.writes.push(bytes_of(v, host, 0, 0)));
        a.moves(d, a.upload, (host, 0), (dev, 0), 8);
    });
    seen.push(("a host buffer that is written no byte", got, nobody));
    let got = a.with(|d| {
        let host = a.buffer(d, a.x.inbox);
        let dev = a.buffer(d, copy);
        let mut fact = d.plans[a.x.q]
            .entry
            .iter()
            .find(|f| matches!(f, AssertData::Stores { .. }))
            .expect("a fact")
            .clone();
        if let AssertData::Stores { view, .. } = &mut fact {
            view.bounds[0] = number(0);
            view.cells[0].buffer = host;
        }
        d.plans[a.x.q].entry.push(fact);
        a.moves(d, a.upload, (host, 0), (dev, 0), 8);
    });
    seen.push((
        "a host buffer that an entry fact says no byte of",
        got,
        nobody,
    ));
    let got = a.with(|d| {
        let all = d.plans[a.x.q]
            .units
            .iter()
            .map(|u| u.contract.0 as usize)
            .collect::<Vec<_>>();
        let c = all
            .into_iter()
            .find(|c| d.contracts[*c].inputs.iter().any(|p| p.pin.is_some()))
            .expect("a pinned port");
        let port = d.contracts[c]
            .inputs
            .iter_mut()
            .find(|p| p.pin.is_some())
            .expect("a pinned port");
        let pin = port.pin.as_mut().expect("a pin");
        pin.guards.clear();
        pin.count = number(a.places.cells[0].at.requests as i64 + 1);
    });
    let t = &a.places.cells[0].at;
    let past = Some(WriterFault::Unwritten {
        buffer: a.x.inbox,
        at: (t.lens.at as usize + t.requests as usize) * 4,
    });
    seen.push(("a pinned port's member count with one row more", got, past));

    let wrong: Vec<_> = seen.iter().filter(|(_, got, want)| got != want).collect();
    assert!(
        wrong.is_empty(),
        "{} of {} not refused as they must be: {wrong:#?}",
        wrong.len(),
        seen.len()
    );
    Ok(())
}
