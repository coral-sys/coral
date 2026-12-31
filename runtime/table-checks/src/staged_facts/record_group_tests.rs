//! Tests of a session's steps, one after another: what each sends of the block table, that a GPU
//! then holds the table that the step wants and no other row changed, that a refused or dropped
//! step loses nothing, and that a failed submission leaves no state to go on from.
use super::owned_rows::OwnedStores;
use super::block_table::BlockTable;
use super::cell_tests::{batch, plan, entry};
use super::last_record_tests::no_leaves;
use super::record_cells::BatchPages;
use super::record_check::{CheckedBlock, InvocationPlaces, StoreCells};
use super::record_group::{
    with_tables, CheckedStepInvocations, StepInvocationsFault, CheckedStep, StepInvocationBytes,
    TableState,
};
use super::record_keys::InvocationKeys;
use super::record_leaves::LeafInputs;
use super::record_params::{token_params, ParamNames};
use super::record_states::UnitWordsByStore;
use super::record_uploads::BlockUploads;
use super::rows_most::BatchNumbers;
use crate::batch::Batch;
use coral_collections::{lent::LentLists, ragged::Ragged};
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::Ghost;

/// The table: 32 rows of 6 entries, for a pool of 1,000 pages.
pub(super) const ROWS: usize = 32;
pub(super) const WIDTH: usize = 6;
const NONE: u64 = u64::MAX;
const OK: Result<(), ()> = Ok(());

/// The pages of each request, one list for each. A request runs one step, whose position is the
/// last cell of its last page.
type Pages = Vec<Vec<u32>>;

fn requests(pages: &Pages) -> Batch {
    batch(pages.iter().map(|p| entry(4 * p.len() - 1, 1)).collect())
}

fn listed(pages: &Pages) -> BatchPages<'_> {
    let mut all = LentLists::new();
    pages.iter().for_each(|p| all.push_list(p));
    BatchPages::whole(all)
}

/// The step on `pages`, checked against `table_state`. Its block is empty, since nothing here looks
/// at it.
fn check(
    pages: &Pages,
    table_state: &TableState,
) -> Result<CheckedStepInvocations, StepInvocationsFault> {
    checked(&[listed(pages)], requests(pages), table_state)
}

/// The step of the batch `requests` with the pages `stores`, checked against `table_state`.
pub(super) fn checked(
    stores: &[BatchPages<'_>],
    requests: Batch,
    table_state: &TableState,
) -> Result<CheckedStepInvocations, StepInvocationsFault> {
    let places = InvocationPlaces {
        parts: vec![],
        cells: vec![StoreCells {
            at: plan(32, 32),
            blocks: vec![BufferIx(40)],
        }],
        picks: None,
        gives: true,
        every_step: false,
        aux_inputs: None,
        requests_param: Some(1),
        picks_param: None,
        feed: None,
        recurrent_states: vec![],
        copies: Ragged::new(),
    };
    let names = ParamNames {
        steps: 0,
        picks: NONE,
        batched_requests: 1,
        input: NONE,
        back: NONE,
        buffer_part: NONE,
        prev: 2,
        per_gpu_counts: (NONE, 0),
        each: 0,
    };
    let ranges = [(0, 32), (0, 32), (0, 32)];
    let params = token_params(&ranges, names);
    let opened = no_leaves();
    let leaves = LeafInputs {
        facts: &[],
        opened: &opened,
        at: &[],
        runs: &[],
        late: &[],
        values: &[],
        env: Ghost::assume_new(),
        cx: Ghost::assume_new(),
    };
    let changed = CheckedStep {
        places: &places,
        params: &params,
        ranges: &ranges,
        leaves: &leaves,
        uploads: BlockUploads {
            contracts: &[],
            list: &[],
        },
        fed: &[],
        feed: None,
        links: Ghost::assume_new(),
        keys: &InvocationKeys::Tokens(&requests),
        buffer_part: 0,
        pages: stores,
        words: &UnitWordsByStore::new(),
        aux_inputs: &[],
        owned: OwnedStores {
            pages: &[],
            units: 0,
        },
        most: BatchNumbers::none(),
    };
    let block = CheckedBlock::of_read(vec![], vec![], vec![], vec![], Ghost::assume_new());
    with_tables(&changed, block, table_state).map_err(|e| e.0)
}

/// A session with one GPU, and the words of the table there.
struct Session {
    table_state: Option<TableState>,
    gpu: Vec<i32>,
}

impl Session {
    /// A session whose first step ran the requests on `pages`.
    fn begun(pages: &Pages) -> Session {
        let mut s = Session {
            table_state: Some(TableState::open(
                BlockTable::open(1000, ROWS, WIDTH).into_iter().collect(),
            )),
            gpu: vec![-1; ROWS * WIDTH],
        };
        assert_eq!(
            s.step(pages),
            [(0, ROWS)],
            "the first step sends the whole table"
        );
        s
    }

    fn table_state(&self) -> &TableState {
        self.table_state.as_ref().expect("the session goes on")
    }

    /// Puts the runs of `sent` into the table on the GPU. The step was checked before.
    fn uploaded(&mut self, sent: &StepInvocationBytes) {
        for w in sent.updates().row(0) {
            for (k, b) in w.bytes().chunks(4).enumerate() {
                self.gpu[w.row() * WIDTH + k] = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }

    /// Submits one step on `pages`, and returns the first row and the number of rows of each run.
    /// The GPU then has every page, and the rows that kept their pages are as they were.
    fn step(&mut self, pages: &Pages) -> Vec<(usize, usize)> {
        let c = check(pages, self.table_state()).unwrap_or_else(|e| panic!("{e:?}"));
        let before = self.gpu.clone();
        let (sent, out) = self.table_state.take().expect("a state").send_checked(c);
        self.uploaded(&sent);
        self.table_state = out.settle(&OK);
        for (r, p) in pages.iter().enumerate() {
            let now = &self.gpu[r * WIDTH..][..WIDTH];
            assert!(
                p.iter().zip(now).all(|(u, w)| *u as i32 == *w),
                "row {r} has its pages"
            );
            let kept = p
                .iter()
                .zip(&before[r * WIDTH..])
                .all(|(u, w)| *u as i32 == *w);
            assert!(
                !kept || before[r * WIDTH..][..WIDTH] == *now || before[0] == -1,
                "row {r} did not change"
            );
        }
        sent.updates()
            .row(0)
            .iter()
            .map(|w| (w.row(), w.rows()))
            .collect()
    }
}

/// 32 requests with two pages each.
fn pages() -> Pages {
    (0..32).map(|r| vec![10 + r, 50 + r]).collect()
}

/// The pages of `pages`, with one more page for each request in `rows`.
fn moved(changed: &[usize], to: u32) -> Pages {
    let mut p = pages();
    changed.iter().for_each(|r| p[*r].push(to + *r as u32));
    p
}

#[test]
fn a_step_sends_the_rows_that_changed_in_few_runs() {
    for (changed, runs) in [
        (&[][..], &[][..]),
        (&[3], &[(3, 1)]),
        (&[3, 20], &[(3, 1), (20, 1)]),
        (&[7, 8], &[(7, 2)]),
        // Moved up from the table's end: a run has 1, 2, 4, 8, 16 or 32 rows.
        (&[29, 30, 31], &[(28, 4)]),
        // Six rows far apart go out in three runs, 18 rows.
        (&[1, 4, 9, 15, 22, 30], &[(1, 16), (22, 1), (30, 1)]),
    ] {
        let mut s = Session::begun(&pages());
        assert_eq!(s.step(&moved(changed, 200)), runs, "rows {changed:?}");
        assert_eq!(s.step(&moved(changed, 200)), [], "nothing changed since");
    }
}

/// A step that is refused, and one that is checked and dropped, do not mark anything as sent: the
/// next good step brings the row that changed first, also if it changed again in between.
#[test]
fn a_refused_step_loses_no_row() {
    let mut s = Session::begun(&pages());
    let first = moved(&[5], 200);
    let mut bad = first;
    bad[9].push(1000);
    assert_eq!(
        check(&bad, s.table_state()).err(),
        Some(StepInvocationsFault::Pages(9)),
        "a page that the pool does not have"
    );
    let again = moved(&[5, 20], 300);
    drop(check(&again, s.table_state()).unwrap_or_else(|e| panic!("{e:?}")));
    assert_eq!(s.step(&again), [(5, 1), (20, 1)]);
}

/// The first of two update records was submitted and the second was not: there is no state, so
/// nothing is checked or sent again.
#[test]
fn a_failed_submission_leaves_no_state() {
    let mut s = Session::begun(&pages());
    let c = check(&moved(&[3, 20], 200), s.table_state()).unwrap_or_else(|e| panic!("{e:?}"));
    let (sent, out) = s.table_state.take().expect("a state").send_checked(c);
    assert_eq!(sent.updates().row(0).len(), 2);
    assert!(out
        .settle(&Err::<(), &str>("the second update record was refused"))
        .is_none());
}
