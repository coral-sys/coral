//! Tests of `chain_stores`: for which graphs a session can check the cells of a batched request.

use super::{chain_stores, StepSchema, StepWindow, StoreId, StoreShape};
use coral_runtime_session_tables::lineage::{StepInputForm, RuleStages, StepEdge};
use coral_spec::model::value::{TensorCodec, WordKindData};

/// A schema with two edges, the input edge first, and one cross-step input that reads the last
/// steps, up to `hi` back, along `edge`.
fn schema(edge: usize, hi: Option<u32>) -> StepSchema {
    StepSchema {
        rule: RuleStages {
            stage: 0,
            input_stage: 2,
            first_stage: 3,
            input_first: true,
            fed: true,
            across: 0,
            within: 0,
            feed: None,
        },
        edges: vec![
            StepEdge {
                id: 0,
                chains: true,
                kept: false,
            },
            StepEdge {
                id: 1,
                chains: false,
                kept: false,
            },
        ],
        input: 0,
        chain: 0,
        windows: vec![StepWindow {
            store: StoreId(0),
            edge,
            lo: 1,
            hi,
        }],
        load_edge: 9,
        load_stage: 1,
        input_form: StepInputForm {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: Vec::new(),
            width: 4,
        },
        values: Vec::new(),
        numbers: coral_runtime_session_tables::lineage::keys::ledger_for_kinds(&[], 0),
    }
}

/// The listed stores, and whether the batched requests of the schema can be checked.
fn judged(g: &StepSchema) -> (Vec<u32>, bool) {
    let shapes = [StoreShape {
        units: 2,
        reserved_pages: 0,
        parts: 1,
        rows: 1,
        width: 2,
        cells: 4,
        table: None,
        pass_rows: false,
    }];
    let (stores, whole) = chain_stores(g, &shapes).expect("a store of a valid shape");
    (stores.iter().map(|s| s.store.0).collect(), whole)
}

/// The check covers the whole chain along the input edge, so an input that reads only part of it is
/// covered too.
#[test]
fn a_bounded_read_on_the_input_edge_is_taken() {
    assert_eq!(judged(&schema(0, Some(3))), (vec![0], true));
    assert_eq!(judged(&schema(0, None)), (vec![0], true));
}

/// The check says nothing about the steps on another edge.
#[test]
fn a_read_on_another_edge_is_refused() {
    assert_eq!(judged(&schema(1, None)), (vec![0], false));
    assert_eq!(judged(&schema(1, Some(3))), (vec![0], false));
}

/// Block diffusion keeps no cells from step to step: there is nothing to check, and its batched
/// requests can run.
#[test]
fn a_graph_that_reads_no_store_is_taken() {
    let mut g = schema(0, None);
    g.windows.clear();
    assert_eq!(judged(&g), (vec![], true));
}

/// A store's window is the farthest of the reads of that store. There is none if one of them reads
/// back to the first step.
#[test]
fn the_window_is_the_farthest_read_of_the_store() {
    let shapes = [
        StoreShape {
            units: 2,
            reserved_pages: 0,
            parts: 1,
            rows: 1,
            width: 2,
            cells: 4,
            table: None,
            pass_rows: false,
        },
        StoreShape {
            units: 2,
            reserved_pages: 0,
            parts: 1,
            rows: 1,
            width: 2,
            cells: 4,
            table: None,
            pass_rows: false,
        },
    ];
    let windows = |reads: &[(u32, Option<u32>)]| {
        let mut g = schema(0, None);
        g.windows = reads
            .iter()
            .map(|&(s, hi)| StepWindow {
                store: StoreId(s),
                edge: 0,
                lo: 0,
                hi,
            })
            .collect();
        let (stores, _) = chain_stores(&g, &shapes).expect("stores of valid shapes");
        stores
            .iter()
            .map(|s| (s.store.0, s.window))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        windows(&[(0, Some(3)), (0, Some(9)), (0, Some(5))]),
        [(0, Some(9))]
    );
    assert_eq!(
        windows(&[(0, Some(3)), (0, None), (0, Some(5))]),
        [(0, None)]
    );
    assert_eq!(
        windows(&[(1, Some(3)), (0, None), (1, Some(5)), (0, Some(4))]),
        [(1, Some(5)), (0, None)]
    );
}
