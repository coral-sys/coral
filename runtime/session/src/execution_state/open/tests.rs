//! Tests of what opens a session.
use super::{check_plan_cells, pass_cells_fit, pass_store, PlanCellsRefusal, ChainStore, StoreCells};
use coral_runtime_table_checks::staged_facts::record_cells::{CellTables, WindowAt};
use coral_runtime_session_tables::ids::{StoreId, StoreShape};
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData::I32;

/// The tables of a store in a plan's block, with 16 cells a page, and the word of the first listed
/// page if `left`.
fn cells(left: bool) -> StoreCells {
    let at = TableAt { buf: 0, at: 0 };
    let window = left.then_some(WindowAt {
        first: at,
        most: 64,
    });
    let at = CellTables {
        starts: at,
        lens: at,
        slots: at,
        kind: I32,
        slot_kind: I32,
        requests: 2,
        tokens: 2,
        cells: 16,
        window,
    };
    StoreCells { at, blocks: vec![] }
}

/// A plan has to count from the first listed page if the graph gives the store a window, and
/// may do so if it gives none: there the first listed page is the first one of the request. A
/// plan without cells is asked nothing.
#[test]
fn a_plan_counts_from_the_first_page_where_the_store_has_a_window() {
    let store = |n: u32, window| ChainStore {
        store: StoreId(n),
        size: 16,
        units: 64,
        reserved_pages: 0,
        width: 4,
        window,
        pass_rows: false,
    };
    let stores = [store(0, None), store(1, Some(8))];
    assert_eq!(
        check_plan_cells(&stores, &[cells(false), cells(true)], 64),
        Ok(())
    );
    assert_eq!(
        check_plan_cells(&stores, &[cells(false), cells(false)], 64),
        Err(PlanCellsRefusal::Window(1))
    );
    assert_eq!(
        check_plan_cells(&stores, &[cells(true), cells(true)], 64),
        Ok(())
    );
    assert_eq!(
        check_plan_cells(&stores, &[cells(true), cells(true)], 65),
        Err(PlanCellsRefusal::Rows(0, 64))
    );
    assert_eq!(
        check_plan_cells(&stores, &[cells(true), cells(false)], 64),
        Err(PlanCellsRefusal::Window(1))
    );
    assert_eq!(
        check_plan_cells(&stores, &[cells(false)], 64),
        Err(PlanCellsRefusal::Cells)
    );
    assert_eq!(check_plan_cells(&stores, &[], 64), Ok(()));
}

/// A plan of three passes has three caches of its own, all over the table of the store that has the
/// passes' positions, however many stores there are and wherever that table is. Each pass is
/// checked, also the last one.
#[test]
fn each_pass_of_a_plan_that_proposes_counts_the_cells_of_the_store_with_its_rows() {
    let store = |n: u32, size| ChainStore {
        store: StoreId(n),
        size,
        units: 64,
        reserved_pages: 0,
        width: 4,
        window: None,
        pass_rows: n == 0,
    };
    // The table of the store with the passes' rows, by its number.
    let on = |table| {
        [StoreShape {
            units: 64,
            reserved_pages: 0,
            parts: 1,
            rows: 2,
            width: 4,
            cells: 16,
            table,
            pass_rows: true,
        }]
    };
    let first = on(Some(0));
    let three = [cells(false), cells(false), cells(false)];
    assert_eq!(
        check_plan_cells(&[store(0, 16)], &three, 64),
        Err(PlanCellsRefusal::Cells),
        "as a plan that runs steps"
    );
    assert_eq!(pass_cells_fit(&[store(0, 16)], &first, &three), Ok(()));
    assert_eq!(
        pass_cells_fit(&[store(0, 16), store(1, 8)], &first, &three),
        Ok(())
    );
    assert_eq!(
        pass_cells_fit(&[store(0, 8), store(1, 16)], &first, &three),
        Err(PlanCellsRefusal::Cells)
    );
    assert_eq!(
        pass_cells_fit(&[], &[], &three),
        Err(PlanCellsRefusal::Cells),
        "no store has pages"
    );
    assert_eq!(
        pass_cells_fit(&[store(1, 16)], &on(None), &three),
        Err(PlanCellsRefusal::Cells),
        "no store has the passes' rows"
    );
    assert_eq!(pass_cells_fit(&[], &[], &[]), Ok(()));
    let mut last = [cells(false), cells(false), cells(false)];
    last[2].at.cells = 8;
    assert_eq!(
        pass_cells_fit(&[store(0, 16)], &first, &last),
        Err(PlanCellsRefusal::Cells),
        "the last pass alone"
    );
    assert_eq!(
        pass_cells_fit(&[store(0, 16)], &first, &[cells(false), cells(true)]),
        Err(PlanCellsRefusal::Window(1)),
        "a pass that takes a first page from its block"
    );
    // The store may let old pages go: the session counts from the first page that is listed.
    let slid = |n: u32| ChainStore {
        store: StoreId(n),
        size: 16,
        units: 64,
        reserved_pages: 0,
        width: 4,
        window: Some(8),
        pass_rows: n == 0,
    };
    assert_eq!(
        pass_cells_fit(&[slid(0)], &first, &three),
        Ok(()),
        "a store whose old pages leave"
    );
    assert_eq!(
        pass_cells_fit(&[store(0, 16), slid(1)], &first, &three),
        Ok(())
    );
    assert_eq!(
        pass_cells_fit(&[slid(0)], &first, &[]),
        Ok(()),
        "it has no cells there"
    );
    // The plans name another store first, so the table of the passes' rows is the second one. A
    // pass over the first one is refused.
    let window_first = [slid(1), store(0, 16)];
    assert_eq!(
        (pass_store(&window_first), pass_store(&[store(0, 16)])),
        (1, 0)
    );
    assert_eq!(pass_cells_fit(&window_first, &on(Some(1)), &three), Ok(()));
    assert_eq!(
        pass_cells_fit(&window_first, &first, &three),
        Err(PlanCellsRefusal::Cells)
    );
    assert_eq!(
        pass_cells_fit(&window_first, &first, &[]),
        Err(PlanCellsRefusal::Cells),
        "also without cells"
    );
}

/// The plan speaks of 64 tokens. If the store's old pages leave, a request may have that many
/// and no more. A store that keeps every page asks nothing of it.
#[test]
fn a_request_has_no_more_rows_than_the_plan_speaks_of() {
    let store = |n: u32, window| ChainStore {
        store: StoreId(n),
        size: 16,
        units: 64,
        reserved_pages: 0,
        width: 4,
        window,
        pass_rows: false,
    };
    let (whole, window) = ([store(0, None)], [store(0, Some(8))]);
    assert_eq!(check_plan_cells(&window, &[cells(true)], 64), Ok(()));
    assert_eq!(
        check_plan_cells(&window, &[cells(true)], 65),
        Err(PlanCellsRefusal::Rows(0, 64))
    );
    assert_eq!(check_plan_cells(&whole, &[cells(false)], 65), Ok(()));
}
