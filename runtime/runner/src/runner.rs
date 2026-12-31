//! The runner: it hands each record's work to the devices, tracks what completed and reads results
//! back.
//!
//! - [`sides`]: the op-by-op path, with one device's backend handle and one side per host. Every
//!   device call goes to one stream, every host unit to its host's log, each log in submission
//!   order; each call holds the waits that its caller chose.
//! - [`record`]: one record on that path: its events in order, host units filling the staging
//!   slots, uploads and readbacks from the caller's slots, a ticket on the last entry.
//! - [`packed`]: a plan's launches packed once at open, right for every record whose buffers keep
//!   their places.
//! - [`copy_ranges`]: which bytes an upload or a readback moves, from its launch and the record's
//!   arguments.
//! - [`event_work`]: one event of a record from the plan's event list, at the record's arguments.
//! - [`side_indices`]: for each device index of the deployment, its index among the sides, which
//!   `event_work` reads.
//! - [`entries`]: why each submitted entry is right: its calls are the part's expected calls.
//! - [`graph`]: a run of launch events captured as one graph and replayed as one entry: such an
//!   entry equals its graph.
//! - [`runs`]: a plan's launches grouped into runs, each captured as one graph when the plan is
//!   opened, and why each is a run of every record.
//! - [`plan_events`]: a plan's units as the events that a record submits, worked out once when the
//!   plan is opened.
//! - [`plan_meet`]: every pair of a plan's order that meets is one that the runner orders, checked
//!   once at open.
//! - [`order`]: why what the runner submits meets the core's ordering duties (waits cover
//!   happens-before, waits point forward, no wait without a token, one order per communicator),
//!   with one log for each device and each host.
pub mod copy_ranges;
pub mod entries;
pub mod event_work;
pub mod graph;
pub mod held;
pub mod kept_copy;
pub mod order;
pub mod packed;
pub mod plan_events;
pub mod plan_meet;
pub mod record;
pub mod side_indices;
pub mod run_order;
pub mod runs;
pub mod sides;
