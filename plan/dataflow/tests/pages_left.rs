//! Values in a page pool whose requests give old pages back: entry `p` of a request's row of the
//! page table is its page `p + first`, `first` one word a request. The checks of the facts take it
//! (`check_kept_named`, `check_kept_cells`), each record with a table of its own; whatever does not
//! fit is refused. A fact is over position 0, element 1, batched request 2, entry 3 and row in
//! page 4.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_plan_ir::each_part::Sequential;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::kept_cells_check::*;
use coral_plan_dataflow::kept_named::*;
use coral_spec::model::value::WordKindData;

const POOL: u64 = 0;
const TABLE: u64 = 1;
/// The block that a record's entry reads, and the one on the device that its exit reads.
const STAGED: u64 = 3;
const DEVICE: u64 = 4;
/// In both: the lengths, the starts and the pages that have left, from these words on.
const LENS: i64 = 64;
const STARTS: i64 = 128;
const LEFT: i64 = 256;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// Word `at + batched request` of block `b`.
fn of_row(b: u64, at: i64) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(at, vec![(1, VarData::Dim(2))]),
        kind: WordKindData::I32,
    }
}

/// `sign * (position - 16 * (entry + first[batched request]) - row in page)`.
fn in_page(b: u64, sign: i64) -> AffineData {
    let linear = lin(
        0,
        vec![
            (sign, VarData::Dim(0)),
            (-16 * sign, VarData::Dim(3)),
            (-sign, VarData::Dim(4)),
        ],
    );
    AffineData {
        linear,
        words: vec![(-16 * sign, of_row(b, LEFT))],
    }
}

/// The positions below the length, less the record's own rows with `old`.
fn below(b: u64, old: bool) -> AffineData {
    let mut words = vec![(1, of_row(b, LENS))];
    if old {
        words.extend([(-1, of_row(b, STARTS + 1)), (1, of_row(b, STARTS))]);
    }
    AffineData {
        linear: lin(-1, vec![(-1, VarData::Dim(0))]),
        words,
    }
}

/// The value in the pool: requests of up to 1,024 positions, 8 entries a request, 16 rows a page.
fn kept(b: u64, old: bool) -> AssertData {
    let page = WordData {
        buffer: BufferIx(TABLE),
        index: lin(0, vec![(8, VarData::Dim(2)), (1, VarData::Dim(3))]),
        kind: WordKindData::I32,
    };
    let offset = AffineData {
        linear: lin(0, vec![(256, VarData::Dim(4)), (2, VarData::Dim(1))]),
        words: vec![(4096, page)],
    };
    let requests = lin(0, vec![(1, VarData::Param(ParamIx(2)))]);
    let view = ViewData {
        rank: 5,
        bounds: vec![
            lin(1024, vec![]),
            lin(128, vec![]),
            requests,
            lin(8, vec![]),
            lin(16, vec![]),
        ],
        guards: vec![below(b, old), in_page(b, 1), in_page(b, -1)],
        cells: vec![CellData {
            buffer: BufferIx(POOL),
            offset,
            width: 2,
        }],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: plain(lin(0, vec![(1, VarData::Dim(2))])),
        index: plain(lin(0, vec![(1, VarData::Dim(0))])),
        element: plain(lin(0, vec![(1, VarData::Dim(1))])),
        pin: None,
    };
    AssertData::Stores { view, target }
}

fn entry() -> AssertData {
    kept(STAGED, true)
}

fn exit() -> AssertData {
    kept(DEVICE, false)
}

/// `a` with its view changed.
fn with(mut a: AssertData, change: impl Fn(&mut ViewData)) -> AssertData {
    if let AssertData::Stores { view, .. } = &mut a {
        change(view);
    }
    a
}

/// The same fact where every page stays: a request has no more positions than its row of the table
/// has rows of pages.
fn whole(a: AssertData) -> AssertData {
    with(a, |v| {
        v.bounds[0] = lin(128, vec![]);
        v.guards[1..].iter_mut().for_each(|g| g.words.clear());
    })
}

/// One plan that reads `entry` and leaves `exit`.
fn plans(entry: AssertData, exit: AssertData) -> DeploymentData {
    let plan = PlanData {
        units: vec![],
        streams: 1,
        entry: vec![entry],
        exit: vec![exit],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: (0..5)
                .map(|_| AllocData {
                    device: 0,
                    tiles: vec![lin(4096, vec![])],
                })
                .collect(),
            buffers: (0..5)
                .map(|a| BufferData {
                    alloc: a,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![plan],
    }
}

/// The refusal by `cause` of the plan's one entry fact, the values with it `values`.
fn refused(cause: Option<&'static str>, values: &[i64]) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    cause.map_or(Ok(()), |cause| {
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values: values.to_vec(),
        })
    })
}

/// The plan is refused by the check of the names, or by the check of the cells for its entry fact
/// or for its exit fact, or taken by both.
fn judged(
    entry: AssertData,
    exit: AssertData,
    names: Option<&'static str>,
    cells: Option<&'static str>,
) {
    let d = plans(entry, exit);
    let at: &[i64] = if cells == Some(CAUSE_CELLS_LEFT) {
        &[0, 0, 0]
    } else {
        &[0]
    };
    assert_eq!(
        (
            check_kept_named(&d, &Sequential, &mut 0),
            check_kept_cells(&d, &Sequential, &mut 0)
        ),
        (refused(names, &[0]), refused(cells, at))
    );
}

const PAGE: Option<&str> = Some(CAUSE_PAGE_FORM);
const READ: Option<&str> = Some(CAUSE_CELLS_READ);
const LEAVES: Option<&str> = Some(CAUSE_CELLS_LEFT);

#[test]
fn pages_that_have_left_pass() {
    judged(entry(), exit(), None, None);
    judged(whole(entry()), whole(exit()), None, None);
}

/// Each fact is right of its own record, so the facts' checks take the two. That a store's facts
/// all count from its rows' first page, or none does, is asked where a session opens (`exit_lens`).
#[test]
fn one_side_that_keeps_every_page_is_for_startup_to_refuse() {
    judged(entry(), whole(exit()), None, None);
    judged(whole(entry()), exit(), None, None);
}

#[test]
fn a_first_page_one_too_large_or_too_small_is_refused() {
    for pages in [1, -1] {
        // In both guards, so that they agree on the wrong page.
        let off = |a| {
            with(a, |v| {
                v.guards[1].linear.constant = -16 * pages;
                v.guards[2].linear.constant = 16 * pages;
            })
        };
        judged(off(entry()), exit(), PAGE, READ);
        judged(entry(), off(exit()), None, LEAVES);
        judged(off(entry()), off(exit()), PAGE, READ);
    }
}

#[test]
fn another_requests_word_is_refused() {
    // The next batched request's in one guard.
    let next = |a| with(a, |v| v.guards[2].words[0].1.index.constant += 1);
    judged(next(entry()), exit(), PAGE, READ);
    judged(entry(), next(exit()), None, LEAVES);
    // Counted by the entry in place of the batched request, in both.
    let by_entry = |a| {
        with(a, |v| {
            v.guards[1..]
                .iter_mut()
                .for_each(|g| g.words[0].1.index.terms[0].1 = VarData::Dim(3))
        })
    };
    judged(by_entry(entry()), exit(), PAGE, READ);
    judged(entry(), by_entry(exit()), None, LEAVES);
}

#[test]
fn another_tables_word_and_a_third_guard_with_one_are_refused() {
    // One guard of the exit fact counts from the lengths.
    let lengths = with(exit(), |v| v.guards[1].words[0].1 = of_row(DEVICE, LENS));
    judged(entry(), lengths, None, LEAVES);
    // `first >= 1` as a guard: at the exit it leaves positions out.
    let some = |b| AffineData {
        linear: lin(-1, vec![]),
        words: vec![(1, of_row(b, LEFT))],
    };
    judged(
        entry(),
        with(exit(), |v| v.guards.push(some(DEVICE))),
        None,
        LEAVES,
    );
    let read = with(entry(), |v| v.guards.push(some(STAGED)));
    judged(read, exit(), PAGE, READ);
}

#[test]
fn a_place_that_reads_the_entry_itself_is_refused() {
    // Each entry has its own part of the page: after a page has left, the row lies elsewhere.
    let by_entry = |a| {
        with(a, |v| {
            v.cells[0].offset.linear.terms.push((64, VarData::Dim(3)))
        })
    };
    judged(by_entry(entry()), by_entry(exit()), None, READ);
    judged(
        by_entry(whole(entry())),
        by_entry(whole(exit())),
        None,
        READ,
    );
}

#[test]
fn a_guard_on_the_entry_is_refused() {
    // The first four entries only: they are other pages in the earlier record.
    let few = |a| {
        with(a, |v| {
            v.guards.push(plain(lin(3, vec![(-1, VarData::Dim(3))])))
        })
    };
    judged(few(entry()), few(exit()), None, READ);
    judged(few(whole(entry())), few(whole(exit())), None, READ);
}
