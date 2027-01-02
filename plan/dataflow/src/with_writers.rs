//! **How a library names the writer of its kernels' own tables** ([`WithWriters`]): beside the
//! kinds of state that its deployments keep, in the same place of the library's type. No other list
//! of a library is touched, and a library without such a kernel says nothing.
//!
//! The kinds are those of the list `S`, question by question. The writer is asked by the engine
//! alone ([`WritesTables`]), at verified startup and in each step. A library names a plugin's own
//! table of the block ([`BlockTable`]) in the same way ([`WithTables`]).
use crate::block_table::{BlockTable, NoTable};
use crate::guarded_words::GuardedLaw;
use crate::stores::{StoreList, StoreSpec};
use crate::table_writer::{ChosenPlan, KernelHint, TableWriter, BatchOfUnits};
#[cfg(verus_keep_ghost)]
use crate::table_writer::WriterBatchCounts;
use coral_plan_input_tables::column::Column;
use coral_plan_ir::data::{AssertData, DeploymentData, EventData};
use coral_plan_ir::ids::BufferIx;
use coral_graph_ir::plugin::list::Cons;
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::key_forms::KeyParts;
use std::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// The kinds of `S`, and the writer `W` of tables for the kernels that keep them.
#[verifier::reject_recursive_types_in_ground_variants(S)]
#[verifier::reject_recursive_types_in_ground_variants(W)]
pub struct WithWriters<S, W>(PhantomData<(S, W)>);

impl<S: StoreList, W> StoreList for WithWriters<S, W> {
    open spec fn knows(a: AssertData) -> bool {
        S::knows(a)
    }

    open spec fn alone(a: AssertData) -> bool {
        S::alone(a)
    }

    open spec fn left(a: AssertData) -> bool {
        S::left(a)
    }

    open spec fn left_once(a: AssertData) -> bool {
        S::left_once(a)
    }

    open spec fn all_kept(d: DeploymentData, n: KeyParts) -> bool {
        S::all_kept(d, n)
    }

    fn knows_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::knows_x(a, steps)
    }

    fn alone_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::alone_x(a, steps)
    }

    fn left_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::left_x(a, steps)
    }

    fn left_once_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::left_once_x(a, steps)
    }

    fn check_all(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        S::check_all(d, n, steps)
    }
}

/// The kinds of `S`, and a plugin's own table `T` of the block, for the kernels that read it.
#[verifier::reject_recursive_types_in_ground_variants(S)]
#[verifier::reject_recursive_types_in_ground_variants(T)]
pub struct WithTables<S, T>(PhantomData<(S, T)>);

impl<S: StoreList, T> StoreList for WithTables<S, T> {
    open spec fn knows(a: AssertData) -> bool {
        S::knows(a)
    }

    open spec fn alone(a: AssertData) -> bool {
        S::alone(a)
    }

    open spec fn left(a: AssertData) -> bool {
        S::left(a)
    }

    open spec fn left_once(a: AssertData) -> bool {
        S::left_once(a)
    }

    open spec fn all_kept(d: DeploymentData, n: KeyParts) -> bool {
        S::all_kept(d, n)
    }

    fn knows_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::knows_x(a, steps)
    }

    fn alone_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::alone_x(a, steps)
    }

    fn left_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::left_x(a, steps)
    }

    fn left_once_x(a: &AssertData, steps: &mut u64) -> (r: bool) {
        S::left_once_x(a, steps)
    }

    fn check_all(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> (r: Result<(), Refusal>) {
        S::check_all(d, n, steps)
    }
}

/// **A list of kinds that says who writes its kernels' own tables**, and the plugin's own table of
/// the block.
pub trait WritesTables: StoreList {
    /// The writer.
    type Writer: TableWriter;

    /// The plugin's own table of the block.
    type Table: BlockTable;
}

impl WritesTables for () {
    type Writer = NoWriter;

    type Table = NoTable;
}

impl<A: StoreSpec, T: StoreList> WritesTables for Cons<A, T> {
    type Writer = NoWriter;

    type Table = NoTable;
}

impl<S: StoreList, W: TableWriter> WritesTables for WithWriters<S, W> {
    type Writer = W;

    type Table = NoTable;
}

impl<S: StoreList, T: BlockTable> WritesTables for WithTables<S, T> {
    type Writer = NoWriter;

    type Table = T;
}

/// **The writer of a library whose kernels have no tables of their own**: it finds none in any
/// plan.
pub struct NoWriter;

impl TableWriter for NoWriter {
    type Slots = ();

    open spec fn of(&self, p: ChosenPlan<'_>) -> bool {
        false
    }

    open spec fn columns(&self) -> Seq<Column> {
        Seq::empty()
    }

    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    open spec fn written(&self, b: Seq<u8>, v: WriterBatchCounts) -> bool {
        false
    }

    // verus-lint: allow(bytes): the block's bytes, which a writer fills
    open spec fn stands(&self, b: Seq<u8>, n: int) -> bool {
        false
    }

    fn slots(named: &[(&'static str, usize)]) -> (r: Option<()>) {
        None
    }

    open spec fn binds(
        &self,
        p: ChosenPlan<'_>,
        es: Seq<EventData>,
        hints: Seq<KernelHint<()>>,
        pool: BufferIx,
    ) -> bool {
        false
    }

    fn find(p: &ChosenPlan<'_>, hints: &[KernelHint<()>]) -> (r: Result<
        Option<Self>,
        &'static str,
    >) {
        Ok(None)
    }

    fn is_bound(
        &self,
        p: &ChosenPlan<'_>,
        es: &[EventData],
        hints: &[KernelHint<()>],
        pool: BufferIx,
    ) -> (r: Result<(), &'static str>) {
        Err("no kernel of the library has tables of its own")
    }

    fn list_columns(&self) -> (cs: Vec<Column>) {
        Vec::new()
    }

    fn open(&self, b: &mut [u8], p: Ghost<ChosenPlan<'_>>) {
    }

    fn write<R: BatchOfUnits>(&self, b: &mut [u8], rows: &R, was: usize, p: Ghost<ChosenPlan<'_>>) {
    }

    proof fn lemma_stays(
        &self,
        old: Seq<u8>,
        new: Seq<u8>,
        v: WriterBatchCounts,
        p: ChosenPlan<'_>,
    ) {
    }

    proof fn lemma_stands_stays(&self, old: Seq<u8>, new: Seq<u8>, n: int, p: ChosenPlan<'_>) {
    }

    fn laws(&self, p: &ChosenPlan<'_>) -> (ls: Vec<GuardedLaw>) {
        Vec::new()
    }
}

} // verus!
