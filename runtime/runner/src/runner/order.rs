//! The order of what the runner submits, and why it meets the core's ordering duties. Every proof
//! about waits, streams and entry order is here, so a change to the core's rules stays in this one
//! place.
//!
//! - [`logs`]: any number of logs, each in submission order whatever stream an entry is on, with
//!   replayed graphs; the rules that read the logs' order alone.
//! - [`parts`]: every part of every occurrence is in its own device's log, and what that gives.
//! - [`host_live`]: the host's parts among the devices'.
//! - [`in_graph`]: what is known of the calls inside one graph, where the plan leaves some side by
//!   side.
//! - [`two_queues`]: what is known where the copies have a queue of their own, the copy stream.
//! - [`buffers`]: who uses a staging or readback slot, and in which order.
pub mod buffers;
pub mod host_live;
pub mod in_graph;
pub mod logs;
pub mod parts;
pub mod two_queues;
