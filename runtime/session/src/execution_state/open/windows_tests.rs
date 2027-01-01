//! What verified startup says of the stores whose old pages leave a request, over an engine whose
//! graph reads its stores as each test says.
use super::super::rooms::Unfit;
use super::{check_retention_windows, StepSchemaRefused, SessionRefused};
use coral_runtime_execution::session::control::{
    EngineHandle, StepInputForm, RuleStages, SessionNumber, StepEdge, StepSchema, StepWindow,
    StoreId, StoreShape,
};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
use coral_graph_ir::plugin::list::Named;
use coral_runtime_plugin::plugin::step_rule::{
    Advance, Candidates, Commit, CommitOutput, Depths, StepRule,
};
use coral_runtime_plugin::plugin::{Request, TensorData, TensorRef};
use coral_spec::serving::request::Depth;
use coral_spec::model::value::{TensorCodec, WordKindData};
use vstd::prelude::Ghost;

/// A rule that is never asked: the check reads the graph and the stores alone.
struct Unasked;

impl Named for Unasked {
    fn id_exec() -> &'static str {
        "test.rules/unasked"
    }
}

impl DecodeSpec<()> for Unasked {
    fn of_words(_: &[u64]) -> Option<Self> {
        None
    }

    fn links_exec(_: &[u64]) -> Links {
        unreachable!()
    }

    fn check_matches_deployment(_: &[u64], _: &DeploymentData) -> Result<(), &'static str> {
        Err("never asked")
    }
}

impl StepRule<()> for Unasked {
    type ReqState = ();

    fn width_exec(&self) -> u32 {
        1
    }

    fn valid(&self, _: &TensorRef<'_>) -> bool {
        false
    }

    fn admits(&self, _: &Request) -> bool {
        false
    }

    fn max_steps_exec(&self, _: &Request) -> Option<u64> {
        None
    }

    fn client_seed_exec(&self, _: &Request) -> Option<u64> {
        None
    }

    fn leaf_shape_exec(&self, _: NodeIx, _: bool) -> Vec<u64> {
        unreachable!()
    }

    fn place_leaf_exec(&self, _: &Depths, _: Ghost<Depth>, _: NodeIx) -> TensorData {
        unreachable!()
    }

    fn request_leaf_exec(
        &self,
        _: &Request,
        _: u64,
        _: &Depths,
        _: Ghost<Depth>,
        _: NodeIx,
    ) -> TensorData {
        unreachable!()
    }

    fn start(&self, _: &Request) {}

    fn feed_check(
        &self,
        _: &[Option<TensorRef<'_>>],
        _: &[Option<u32>],
        _: &[TensorRef<'_>],
    ) -> bool {
        false
    }

    fn commit<'a>(&self, _: &Candidates<'a>, _: &mut ()) -> Advance<'a> {
        unreachable!()
    }

    fn cut(&self, _: &Commit<'_>, _: &Request, _: u64) -> CommitOutput {
        unreachable!()
    }
}

/// A store of `units` pages of 16 steps, whose block table is the `table`th, with 2 rows of
/// `units / 2` entries.
fn store(units: u32, table: usize) -> StoreShape {
    StoreShape {
        units,
        reserved_pages: 0,
        parts: 1,
        rows: 2,
        width: units as usize / 2,
        cells: 16,
        table: Some(table),
        pass_rows: false,
    }
}

/// What the check says of these stores, each said to keep so many steps, where the graph reads them
/// as `reads` names them, in that order: a store, and how far back.
fn said(
    reads: &[(u32, Option<u32>)],
    shapes: &[StoreShape],
    backs: &[Option<u32>],
) -> Result<(), SessionRefused> {
    let schema = StepSchema {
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
        edges: vec![StepEdge {
            id: 0,
            chains: true,
            kept: false,
        }],
        input: 0,
        chain: 0,
        windows: reads
            .iter()
            .map(|&(s, hi)| StepWindow {
                store: StoreId(s),
                edge: 0,
                lo: 0,
                hi,
            })
            .collect(),
        load_edge: 9,
        load_stage: 1,
        input_form: StepInputForm {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: Vec::new(),
            width: 4,
        },
        values: Vec::new(),
        numbers: coral_runtime_session_tables::lineage::keys::ledger_for_kinds(&[], 0),
    };
    let h = EngineHandle::open(
        schema,
        shapes,
        Unasked,
        SessionNumber::next().expect("a number"),
        (1, 1, None),
    )
    .expect("a schema and its stores");
    check_retention_windows::<(), Unasked, ()>(&h, shapes, backs, 1, Ghost::assume_new())
}

/// A store read 1,024 steps back beside one read back to the first step, in both orders of the
/// graph's reads: the check finds each store's own table. The store and its row of the table have
/// 65 pages a request, and one entry fewer is refused.
#[test]
fn a_window_beside_a_store_that_keeps_all_is_taken_in_both_orders() {
    let backs = [None, Some(1024)];
    let (all, near) = ((0, None), (1, Some(1024)));
    assert!(said(&[all, near], &[store(256, 0), store(130, 1)], &backs).is_ok());
    assert!(said(&[near, all], &[store(256, 1), store(132, 0)], &backs).is_ok());
    // The tables stand in the opposite order to the reads.
    for reads in [[all, near], [near, all]] {
        let at = usize::from(reads[0] == all);
        let got = said(&reads, &[store(256, at), store(132, 1 - at)], &backs);
        assert!(matches!(
            got,
            Err(SessionRefused::WindowElsewhere { store: 1 })
        ));
    }
    let got = said(&[all, near], &[store(256, 0), store(128, 1)], &backs);
    assert!(matches!(
        got,
        Err(SessionRefused::WindowRoom {
            store: 1,
            back: 1024,
            lacks: Unfit::One
        })
    ));
}

/// A store may be said to keep more than is read, but never less: it is refused where a read goes
/// one step farther back, and where a read goes back to the first step. The farthest of its reads
/// counts.
#[test]
fn a_store_that_is_read_farther_back_than_it_keeps_is_refused() {
    let one = |reads: &[(u32, Option<u32>)], back| said(reads, &[store(132, 0)], &[Some(back)]);
    assert!(one(&[(0, Some(1000))], 1024).is_ok());
    assert!(one(&[(0, Some(8)), (0, Some(1024))], 1024).is_ok());
    let far = [
        (vec![(0, Some(1024))], Some(1024)),
        (vec![(0, Some(8)), (0, Some(1024))], Some(1024)),
    ];
    for (reads, farthest) in far.into_iter().chain([
        (vec![(0, None)], None),
        (vec![(0, Some(8)), (0, None)], None),
    ]) {
        let got = one(&reads, 1023);
        assert!(
            matches!(got, Err(SessionRefused::WindowReads { store: 0, back: 1023, reads }) if reads == farthest),
            "{reads:?}"
        );
    }
}

/// A record gives one number of pages that left, for all of these stores. So two stores that keep
/// different numbers of steps are refused in both orders, and so are two whose pages have different
/// numbers of steps.
#[test]
fn two_windows_that_are_unlike_are_refused_in_both_orders() {
    let reads = |far: [u32; 2]| [(0, Some(far[0])), (1, Some(far[1]))];
    let stores = || [store(264, 0), store(264, 1)];
    assert!(said(&reads([512, 512]), &stores(), &[Some(512); 2]).is_ok());
    // What the list says counts, not what is read.
    assert!(said(&reads([512, 1024]), &stores(), &[Some(1024); 2]).is_ok());
    for far in [[512, 1024], [1024, 512]] {
        let got = said(&reads(far), &stores(), &far.map(Some));
        assert!(
            matches!(
                got,
                Err(SessionRefused::WindowsUnlike { first: 0, store: 1 })
            ),
            "{far:?}"
        );
    }
    for other in [0, 1] {
        let mut stores = stores();
        stores[other].cells = 32;
        let got = said(&reads([512, 512]), &stores, &[Some(512); 2]);
        assert!(
            matches!(
                got,
                Err(SessionRefused::WindowsUnlike { first: 0, store: 1 })
            ),
            "store {other}"
        );
    }
}

/// A store that was said to keep every page must do so: where the graph reads only its last steps,
/// its old pages could leave, so it is refused. Nothing is asked of a store that no step reads, or
/// of one that the list does not name.
#[test]
fn a_store_said_to_keep_all_whose_pages_could_leave_is_refused() {
    let one =
        |reads: &[(u32, Option<u32>)], backs: &[Option<u32>]| said(reads, &[store(132, 0)], backs);
    assert!(one(&[(0, None)], &[None]).is_ok());
    assert!(one(&[(0, Some(8)), (0, None)], &[None]).is_ok());
    let got = one(&[(0, Some(8))], &[None]);
    assert!(matches!(
        got,
        Err(SessionRefused::WindowUnsaid { store: 0, reads: 8 })
    ));
    assert!(one(&[], &[None]).is_ok());
    assert!(one(&[(0, Some(8))], &[]).is_ok());
    assert!(matches!(
        one(&[(0, None)], &[None, None]),
        Err(SessionRefused::Schema(StepSchemaRefused::Backs {
            said: 2,
            stores: 1
        }))
    ));
}
