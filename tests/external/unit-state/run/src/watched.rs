//! The outside store behind a wrapper that counts the session's calls. Every answer is the store's
//! own, but for a planted fault.
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::staged_facts::record_states::{
    RequestStateRead, StoreCopy, StoreTables,
};
use coral_runtime_table_checks::store_driver::{
    RequestAndLastStep, RequestStateTransition, RequestStateWords, RequestStore, RestoreRole,
    StoreDriver,
};
use coral_runtime_table_checks::store_served::{StorePlaced, StoreServed};
use coral_runtime_table_checks::stores::StoreSourced;
use coral_runtime_session_tables::origins::CellContents;
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::data::{AssertData, DeploymentData};
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::stores::StoreSpec;
use coral_plan_units::key_forms::KeyParts;
use external_unit_state::kind::KeptUnits;
use external_unit_state::store::{UnitActions, UnitStore};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use vstd::prelude::Ghost;

/// What the session asked of the store.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub entered: usize,
    pub left: usize,
    /// Rows of all the records that the store took.
    pub rows: usize,
    /// The most rows of one record.
    pub most: usize,
    /// The units of the rows that began without a step, in order.
    pub begun: Vec<usize>,
    /// How often the planted fault struck.
    pub struck: usize,
    /// How often the store answered that it cannot serve a batch.
    pub refused: usize,
    /// How often the session asked for actions at the request slots, or gave the store's units to
    /// them. Of a store with its own units it never does.
    pub by_request_slots: usize,
}

/// A planted fault. `OtherStep` and `OldStep` are of one request alone, from the first record on in
/// which there is such a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// The first record with two rows that go on from a state tells them each other's units.
    Exchanged,
    /// The store is told that the request goes on from the last step of another one.
    OtherStep,
    /// The store is told that the request goes on from the step before its last one.
    OldStep,
}

/// The last steps with which the session asked, by request, in order; and whom the fault struck.
#[derive(Default)]
struct Asked {
    lasts: BTreeMap<u64, Vec<u64>>,
    struck: Option<u64>,
}

thread_local! {
    static COUNTS: RefCell<Counts> = RefCell::default();
    static FAULT: Cell<Fault> = const { Cell::new(Fault::None) };
    static ASKED: RefCell<Asked> = RefCell::default();
}

/// The counts since the last call. `fault`: what goes wrong from here on.
pub fn counted(fault: Fault) -> Counts {
    FAULT.set(fault);
    ASKED.take();
    COUNTS.take()
}

/// What the store is told in place of `x`.
fn told(x: RequestAndLastStep) -> RequestAndLastStep {
    ASKED.with_borrow_mut(|a| {
        if let Some(l) = x.last {
            let own = a.lasts.entry(x.request).or_default();
            if own.last() != Some(&l) {
                own.push(l);
            }
        }
        if a.struck.is_some_and(|q| q != x.request) || x.last.is_none() {
            return x;
        }
        let wrong = match FAULT.get() {
            Fault::None | Fault::Exchanged => None,
            Fault::OtherStep => a
                .lasts
                .iter()
                .find(|(q, _)| **q != x.request)
                .and_then(|(_, l)| l.last().copied()),
            Fault::OldStep => a.lasts[&x.request].iter().rev().nth(1).copied(),
        };
        if wrong.is_none() {
            return x;
        }
        a.struck = Some(x.request);
        count(|c| c.struck += 1);
        RequestAndLastStep { last: wrong, ..x }
    })
}

fn count(f: impl FnOnce(&mut Counts)) {
    COUNTS.with_borrow_mut(f);
}

/// The store.
pub struct Watched(UnitStore);

impl StoreDriver for Watched {
    type Actions = UnitActions;

    fn submit(&mut self, actions: &UnitActions, record: u64) {
        let (reads, _, _) = UnitStore::words(actions);
        count(|c| {
            c.rows += reads.len();
            c.most = c.most.max(reads.len());
            c.begun
                .extend(reads.iter().filter(|r| !r.has).map(|r| r.from));
        });
        self.0.submit(actions, record);
    }

    fn complete_records_below(&mut self, n: u64) {
        self.0.complete_records_below(n);
    }
}

impl RequestStore for Watched {
    fn has_room(&self) -> bool {
        self.0.has_room()
    }

    fn enter(&mut self, request: u64) {
        count(|c| c.entered += 1);
        self.0.enter(request);
    }

    fn leave(&mut self, request: u64) {
        count(|c| c.left += 1);
        self.0.leave(request);
    }

    fn actions(
        &self,
        batch: &Batch,
        whose: &[RequestAndLastStep],
        keeps: u32,
    ) -> Option<UnitActions> {
        let whose: Vec<_> = whose.iter().map(|x| told(*x)).collect();
        let x = self.0.actions(batch, &whose, keeps);
        count(|c| c.refused += usize::from(x.is_none()));
        x
    }

    fn can_use_request_slots(&self) -> bool {
        self.0.can_use_request_slots()
    }

    fn does_offer_units(&self) -> bool {
        self.0.does_offer_units()
    }

    fn use_request_slots(&mut self) {
        count(|c| c.by_request_slots += 1);
        self.0.use_request_slots();
    }

    fn actions_for_request_slots(
        &self,
        said: Option<RequestStateWords>,
        keeps: Option<u32>,
        a: Ghost<RequestStateTransition>,
    ) -> Option<UnitActions> {
        count(|c| c.by_request_slots += 1);
        self.0.actions_for_request_slots(said, keeps, a)
    }

    fn no_actions() -> UnitActions {
        UnitStore::no_actions()
    }

    fn words(actions: &UnitActions) -> (Vec<RequestStateRead>, Vec<usize>, Vec<usize>) {
        let (mut reads, mut writes, cuts) = UnitStore::words(actions);
        if FAULT.get() == Fault::Exchanged && reads.len() > 1 && reads[0].has && reads[1].has {
            FAULT.set(Fault::None);
            reads.swap(0, 1);
            writes.swap(0, 1);
            count(|c| c.struck += 1);
        }
        (reads, writes, cuts)
    }

    fn unit_total(&self) -> usize {
        self.0.unit_total()
    }

    fn places(&self) -> Option<u64> {
        self.0.places()
    }

    fn restore_role_and_units(&self) -> (RestoreRole, usize) {
        self.0.restore_role_and_units()
    }

    fn restore_actions(
        &self,
        b: Option<(u32, u64)>,
        held: Ghost<CellContents>,
        after: Ghost<CellContents>,
    ) -> UnitActions {
        self.0.restore_actions(b, held, after)
    }
}

/// The kind, with the wrapper as its store.
pub struct KeptWatched;

impl Named for KeptWatched {
    fn id_exec() -> &'static str {
        "external/unit-states-watched"
    }
}

impl StoreSpec for KeptWatched {
    fn check_is_about(a: &AssertData, steps: &mut u64) -> bool {
        KeptUnits::check_is_about(a, steps)
    }

    fn check_is_left(a: &AssertData, steps: &mut u64) -> bool {
        KeptUnits::check_is_left(a, steps)
    }

    fn check(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> Result<(), Refusal> {
        KeptUnits::check(d, n, steps)
    }
}

impl StoreSourced for KeptWatched {}

impl StorePlaced for KeptWatched {
    type Driver = Watched;

    fn compute_store_tables(d: &DeploymentData, n: &KeyParts, plan: usize) -> Option<StoreTables> {
        KeptUnits::compute_store_tables(d, n, plan)
    }

    fn compute_store_copies(d: &DeploymentData, n: &KeyParts, plan: usize) -> Vec<StoreCopy> {
        KeptUnits::compute_store_copies(d, n, plan)
    }

    fn compute_cell_buffers(d: &DeploymentData, n: &KeyParts) -> Vec<u64> {
        KeptUnits::compute_cell_buffers(d, n)
    }

    fn open(d: &DeploymentData, n: &KeyParts) -> Option<Watched> {
        KeptUnits::open(d, n).map(Watched)
    }
}

impl StoreServed for KeptWatched {}
