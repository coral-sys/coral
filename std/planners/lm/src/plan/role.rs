//! What each plan of a deployment is for ([`PlanRole`]).
use super::moves::{MoveParams, TransferDirection};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::PassLayout;

/// What a plan is for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PlanRole {
    /// A serving plan of this class.
    Serving(BatchBucketWire),
    /// A plan that computes the value of an auxiliary input of a request ([`super::ExtraPlan`]).
    /// Its steps are of a stage of their own, and the class says how many are in one plan
    /// invocation.
    Value(BatchBucketWire),
    /// A plan of the model's steps for a plan invocation of this class in which some step uses an
    /// auxiliary input of its request ([`super::ExtraPlan`]).
    Using(BatchBucketWire),
    /// A draft plan that runs after a plan invocation of the serving plan of this class
    /// ([`super::proposes`]). It states no value.
    Proposes {
        /// The class of the plan invocation before it, whose rows its first pass has.
        after_class: BatchBucketWire,
        /// What each pass takes from the host and gives back.
        passes: Vec<PassLayout>,
    },
    /// The load plan: runs once at the start, copies the weights and fills the persistent tables.
    Load,
    /// The plan that writes runs of `rows` whole rows of the persistent table `table`. A table has
    /// one such plan for each length in [`super::run_lengths`], so both fields are needed to name a
    /// plan.
    Update {
        /// The table's role.
        table: String,
        /// The run's rows.
        rows: u64,
    },
    /// A plan that copies whole pages of one store between the GPU and host memory
    /// ([`super::add_moves`]).
    MovesPages {
        /// The store's place among the stores of pages.
        store: u64,
        /// The number of pages that a plan invocation copies.
        pages: u64,
        /// The direction of the copy.
        direction: TransferDirection,
        /// The parameters that name the pages.
        params: MoveParams,
    },
    /// A plan that copies one unit of a store of states between the GPU and host memory.
    MovesState {
        /// The store's place among the stores of states.
        store: u64,
        /// The direction of the copy.
        direction: TransferDirection,
        /// The parameters that name the unit, in the way that they name a first page.
        params: MoveParams,
    },
}
