//! What a session serves with ([`SessionLibrary`]): the library's bound in the engine, the session
//! and the server.
use crate::served_list::{OwnKinds, PlacedList, ServedList};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{AssertData, DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
use coral_plan_dataflow::served_library::ServedLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{kept_values::KeptValues, std_stores::StdStores};
use coral_plan_dataflow::stores::KeepsStores;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::{StoreList, StoreSpec};
use coral_plan_dataflow::table_writer::TableWriter;
use coral_plan_dataflow::block_table::BlockTable;
use coral_plan_dataflow::with_writers::WritesTables;
use vstd::prelude::*;

verus! {

/// **A library that a session serves with.** Whatever the session's proof needs of it beyond
/// [`ServedLibrary`] is stated here, once.
pub trait SessionLibrary: ServedLibrary {
    /// The kinds of kept state that the session does not keep itself, in the order of the library's
    /// list. Pages, request slots, kept outputs and the auxiliary inputs of requests are the
    /// session's own.
    type Kinds: ServedList;

    /// Who writes the tables that a kernel of the library wants in a form of its own
    /// (`WithWriters`).
    type Writer: TableWriter;

    /// The plugin's own table of the block that a kernel of the library reads (`WithTables`).
    type Table: BlockTable;

    /// **Every kind that the library lists is one of the session's or one of these.** So the
    /// session has a source for each fact that the plan verifier knows by the library's list. And
    /// the plans keep the values that requests have, where the library lists them.
    proof fn lemma_kinds(d: DeploymentData, n: KeyParts, a: AssertData)
        ensures
            <Self::Stores as StoreList>::knows(a) ==> StdStores::knows(a) || KeptValues::is_about(a)
                || Self::Kinds::knows(a),
            <Self::Stores as StoreList>::all_kept(d, n) ==> Self::Kinds::all_kept(d, n),
            <Self::Stores as StoreList>::all_kept(d, n) && <Self::Stores as StoreList>::knows(a)
                && !StdStores::knows(a) && !Self::Kinds::knows(a) ==> KeptValues::kept_by_plans(
                d,
                n,
            ),
    ;
}

/// **The kinds of state that a session can keep**, as the bound of a list that a serving root
/// names: a list of [`OwnKinds`]' form, with who writes its tables.
pub trait SessionStores: OwnKinds + WritesTables {

}

impl<S: OwnKinds + WritesTables> SessionStores for S {

}

/// The stores of those kinds. Use this one name everywhere: to the solver a second name, tied to it
/// by a bound, is another type.
pub type DriverListOf<L> = <<L as SessionLibrary>::Kinds as PlacedList>::Own;

/// A library lists `KeptPages`, `KeptBufferParts` and `KeptPicks`, `KeptValues` if requests have
/// auxiliary inputs, and then its own kinds, or none at all ([`OwnKinds`]).
impl<L: ServedLibrary> SessionLibrary for L where
    <L as KeepsStores>::Stores: OwnKinds + WritesTables,
 {
    type Kinds = <<L as KeepsStores>::Stores as OwnKinds>::Kinds;

    type Writer = <<L as KeepsStores>::Stores as WritesTables>::Writer;

    type Table = <<L as KeepsStores>::Stores as WritesTables>::Table;

    proof fn lemma_kinds(d: DeploymentData, n: KeyParts, a: AssertData) {
        <<L as KeepsStores>::Stores as OwnKinds>::lemma_split(d, n, a);
    }
}

} // verus!
