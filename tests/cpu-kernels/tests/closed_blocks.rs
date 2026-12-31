//! **The launch that counts closed blocks and the attention that reads by its count, together**:
//! which cells of the pages a row reads. That a request reads no other's memory rests, for this
//! read, on what the counting launch leaves: the block table keeps old page numbers after a
//! request's own, and another request may own those pages by now. The count itself says how many
//! blocks are read, so an honest one reads the request's own closed blocks, and one that is too
//! large is seen reading on.
//!
//! Blocks are of 4 places and a page has 8, so 2 rows of entries.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
mod contract;

use contract::World;
use coral_cpu_kernels::{blocks_catalog, TARGET};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use coral_plan_schema::kernel::*;
use std::collections::BTreeSet;

/// Places a page, a block's places, numbers a row, and the bytes of a page: 8 rows of the window in
/// three parts of a number each, and room for as many entries.
const PLACES: u64 = 8;
const BLOCK: u64 = 4;
const WIDTH: u64 = 2;
const PAGE: u64 = 2 * PLACES * 3 * 4;
/// Where the entries' first parts start in a page: after the rows' first two.
const ENTRY: u64 = 2 * PLACES * 4;
const PAGES: u64 = 9;
/// The table's entries a request, for the longest that the kernels take.
const ENTRIES: usize = 64;

/// Three requests of four: their places so far, and the first rows of each in the step. Request 0
/// has rows 0 to 2 at places 6 to 8, request 1 rows 3 to 5 at places 2 to 4, and request 2 row 6 at
/// place 7, the last of its page. Row 7 is of nobody.
const LENS: [i32; 4] = [9, 5, 8, 0];
const STARTS: [i32; 5] = [0, 3, 6, 7, 7];
/// The pages of each request in its table, and after them old numbers: requests 0 and 2 have one of
/// a page that is request 1's now, and request 1 one that is request 0's. The place of request 3
/// has a page of nobody's.
const LISTED: [&[i32]; 4] = [&[1, 2, 5], &[5, 1], &[3, 5], &[6]];

/// The contract of the attention over the last 2 rows and all entries, one head, for 4 requests and
/// 8 rows: node 5, of the queries, the sink, and the rows and the entries in three parts.
fn attention() -> BuiltWire {
    let words = vec![1, WIDTH, 1, 1, 2, BLOCK, 0, 1];
    built(
        "coral/attend-blocks",
        words,
        OpModeWire::Compute,
        (5, WIDTH),
        &[1, 2, 3, 7, 8, 4, 9, 10],
    )
}

/// The contract of the write of the entries' first parts, node 4, at the ends of blocks.
fn write() -> BuiltWire {
    built(
        "coral/mx-codes",
        vec![1, 1, 8, 22],
        OpModeWire::Store(BLOCK),
        (4, 1),
        &[6],
    )
}

fn built(
    op: &str,
    words: Vec<u64>,
    mode: OpModeWire,
    (node, len): (u64, u64),
    inputs: &[u64],
) -> BuiltWire {
    let row = |id: &str, words: Vec<u64>| RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    };
    let codecs = ["coral/f32", "coral/u32", "coral/i64"].map(|id| row(id, vec![]));
    let policy = PolicyWire {
        ops: vec![row(op, words)],
        codecs: codecs.into(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let id = |base| NodeIdWire {
        base: NodeIxWire(base),
        sub: 0,
    };
    let buckets = BatchBucketWire {
        requests: 4,
        tokens: 8,
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: TARGET.to_string(),
        ops: vec![NeedOpWire {
            node: id(node),
            mode,
            steps: StepsWire::All,
            inputs: inputs.iter().map(|n| id(*n)).collect(),
            op: 0,
            len,
        }],
        bucket: buckets,
        max_picked_tokens: 4,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: PAGE,
            cells_per_unit: PLACES,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: None,
        }),
        second_state_layout: None,
        params: ["rows", "requests", "pages"]
            .into_iter()
            .zip(0..)
            .map(|(name, p)| (name.to_string(), ParamIxWire(p)))
            .collect(),
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    let mut all = blocks_catalog();
    all.entries
        .iter_mut()
        .for_each(|e| e.covers.buckets = vec![buckets]);
    all.select(&need).expect("a contract").built
}

/// The first part of packed row `row` of page `page`, one number.
fn at_cell(page: u64, row: u64) -> usize {
    (page * PAGE + ENTRY + row * 4) as usize
}

/// The step's words, and small numbers in the pages.
fn step(k: &BuiltWire) -> World {
    let ints = |w: &[i32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let floats = |n: u64, of: &dyn Fn(u64) -> f32| {
        (0..n)
            .flat_map(|i| of(i).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let mut table = vec![0; 32 * ENTRIES];
    for (s, pages) in LISTED.iter().enumerate() {
        table[s * ENTRIES..][..pages.len()].copy_from_slice(pages);
    }
    let bytes = k.buffers.iter().map(|b| match b.role.as_str() {
        "table" => ints(&table),
        "lens" => ints(&LENS),
        "starts" => ints(&STARTS),
        "closed" => ints(&[-7; 8]),
        // The place of each row in the pool, page times 8 and row; the last row has none.
        "slots" => [14, 15, 16, 42, 43, 44, 31, -1i64]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
        "kv" => floats(PAGES * PAGE / 4, &|i| 0.25 + (i % 13) as f32 / 16.0),
        _ => floats(b.bytes.expect("its bytes") / 4, &|i| 0.5 + i as f32 / 8.0),
    });
    // 7 live rows, 3 live requests, and the pages.
    World {
        bytes: bytes.collect(),
        params: vec![7, 3, PAGES as i64],
    }
}

fn buffer(k: &BuiltWire, role: &str) -> usize {
    k.buffers
        .iter()
        .find(|b| b.role == role)
        .expect("the buffer")
        .buffer
        .0 as usize
}

/// The entries that each row reads, as (page, packed row): those whose change changes its result.
/// Each cell is asked, of every page.
fn read_by(k: &BuiltWire, w: &World) -> Vec<BTreeSet<(u64, u64)>> {
    let (kv, out) = (buffer(k, "kv"), buffer(k, "out"));
    let right = w.after(&k.contract);
    let mut read = vec![BTreeSet::new(); 8];
    for (page, row) in (0..PAGES).flat_map(|page| (0..PLACES / BLOCK).map(move |row| (page, row))) {
        let mut other = w.clone();
        other.bytes[kv][at_cell(page, row)..][..4].copy_from_slice(&3.0f32.to_le_bytes());
        let after = other.after(&k.contract);
        let width = 4 * WIDTH as usize;
        for (t, read) in read.iter_mut().enumerate() {
            if after.bytes[out][t * width..][..width] != right.bytes[out][t * width..][..width] {
                read.insert((page, row));
            }
        }
    }
    read
}

/// The world after the counting launch, and its count of row `t` changed to `count`.
fn counted(k: &BuiltWire, change: Option<(usize, i32)>) -> World {
    let mut w = step(k).after(k.run_first.as_ref().expect("the counting launch"));
    if let Some((t, count)) = change {
        w.bytes[buffer(k, "closed")][4 * t..][..4].copy_from_slice(&count.to_le_bytes());
    }
    w
}

/// **Each row reads the closed blocks of its own request, and no other cell**: at the places before
/// an end, on it and after it, 2 to 4 and 6 to 8. They are the cells that the contract names. A row
/// of nobody reads nothing. The old page numbers after a request's own are of no account.
#[test]
fn an_honest_count_reads_the_requests_own_closed_blocks() {
    let k = attention();
    let w = counted(&k, None);
    let set = |cells: &[(u64, u64)]| cells.iter().copied().collect::<BTreeSet<_>>();
    let own = [
        set(&[(1, 0)]),
        set(&[(1, 0), (1, 1)]),
        set(&[(1, 0), (1, 1)]),
        set(&[]),
        set(&[(5, 0)]),
        set(&[(5, 0)]),
        set(&[(3, 0), (3, 1)]),
        set(&[]),
    ];
    assert_eq!(read_by(&k, &w), own);
    // What the port names of all rows together.
    let first = |page, row| (buffer(&k, "kv"), at_cell(page, row));
    let port = w.named([&k.contract.inputs[5].view]);
    let named = (0..PAGES)
        .flat_map(|p| [(p, 0), (p, 1)])
        .filter(|(p, r)| port.contains(&first(*p, *r)));
    assert_eq!(
        named.collect::<BTreeSet<_>>(),
        own.iter().flatten().copied().collect()
    );
    // The launch leaves its facts, and the read asks for them.
    let facts = &k.run_first.as_ref().expect("the launch").events[0].int_post;
    assert_eq!((facts.len(), w.broken(facts)), (3, vec![]));
    assert!(facts
        .iter()
        .all(|f| k.contract.events[0].int_pre.contains(f)));
    assert_eq!(w.broken(&k.contract.events[0].int_pre), []);
}

/// **A count that is too large is seen reading on**, and a fact of the read refuses it: into a page
/// that another request owns now, into a row of the request's own last page that it has not
/// written, and after the request's room in the table. One that is too small reads less.
#[test]
fn a_wrong_count_reads_other_cells_and_no_fact_allows_it() {
    let k = attention();
    let honest = read_by(&k, &counted(&k, None));
    // The facts by their places in the count's list: it counts no open block, and it leaves no
    // closed one out.
    let (open, left_out) = ([1], [2]);
    let wrong = [
        (
            "one too many behind a full page: the next number is of a page that request 1 has",
            6,
            3,
            Some((5, 0)),
            open,
        ),
        (
            "the same of request 1: a page that request 0 has",
            4,
            3,
            Some((1, 0)),
            open,
        ),
        (
            "one too many in the last page: a row that is not written yet",
            5,
            2,
            Some((5, 1)),
            open,
        ),
        (
            "a block more than the table has room for: the next request's first page",
            6,
            2 * ENTRIES as i32 + 1,
            Some((6, 0)),
            open,
        ),
        ("one too few", 1, 1, None, left_out),
    ];
    let facts = &k.run_first.as_ref().expect("the launch").events[0].int_post;
    for (what, t, count, strange, fact) in wrong {
        let w = counted(&k, Some((t, count)));
        let read = read_by(&k, &w);
        for (other, cells) in read.iter().enumerate().filter(|(other, _)| *other != t) {
            assert_eq!(*cells, honest[other], "{what}: row {other}");
        }
        match strange {
            Some(cell) => assert!(
                read[t].contains(&cell) && !honest[t].contains(&cell),
                "{what}: {:?}",
                read[t]
            ),
            None => assert!(
                read[t].is_subset(&honest[t]) && read[t] != honest[t],
                "{what}: {:?}",
                read[t]
            ),
        }
        assert_eq!(w.broken(facts), fact, "{what}: the one fact that breaks");
        assert!(
            facts
                .iter()
                .all(|f| k.contract.events[0].int_pre.contains(f)),
            "the read asks for each of them"
        );
    }
}

/// **An entry that is written in the same step**: the write runs first, then the count and the
/// read. The rows at places 7, 3 and 7 end a block; each such entry is read from its own row on by
/// the rows of its request, and by no other row. An entry of a row that ends no block is written
/// nowhere and read by nobody.
#[test]
fn an_entry_written_in_the_step_is_read_by_its_own_request_from_its_row_on() {
    let (store, k) = (write(), attention());
    let (from, pool, out) = (0, buffer(&store, "kv"), buffer(&k, "out"));
    let width = 4 * WIDTH as usize;
    // The step with the entry of row `new` changed: the pages after the write, and the results.
    let run = |new: Option<usize>| {
        let mut w = step(&store);
        if let Some(t) = new {
            w.bytes[from][t * 4..][..4].copy_from_slice(&3.0f32.to_le_bytes());
        }
        assert_eq!(w.broken(&store.contract.events[0].int_pre), []);
        let pages = w.after(&store.contract).bytes[pool].clone();
        let mut read = counted(&k, None);
        read.bytes[buffer(&k, "kv")].clone_from(&pages);
        (pages, read.after(&k.contract).bytes[out].clone())
    };
    let (pages, right) = run(None);
    let before = step(&store).bytes[pool].clone();
    let written: BTreeSet<usize> = (0..pages.len())
        .filter(|i| pages[*i] != before[*i])
        .map(|i| i / 4)
        .collect();
    let cells = [(1, 1), (3, 1), (5, 0)].map(|(page, row)| at_cell(page, row) / 4);
    assert_eq!(written, cells.into(), "the cells that the write changes");
    let readers: [&[usize]; 8] = [&[], &[1, 2], &[], &[], &[4, 5], &[], &[6], &[]];
    for (new, want) in readers.iter().enumerate() {
        let (_, other) = run(Some(new));
        let moved: Vec<usize> = (0..8)
            .filter(|t| other[t * width..][..width] != right[t * width..][..width])
            .collect();
        assert_eq!(moved, *want, "the entry of row {new}");
    }
}
