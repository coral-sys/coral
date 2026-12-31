//! The number types of the scheduling policy.

/// The tokens of a prompt that are still to be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnreadTokens(pub u32);

/// **When a request arrived, against the others**: the smaller one came first. It says who goes
/// before whom and nothing else: it is no time and no count.
/// ```compile_fail,E0308
/// use coral_server_scheduling_policy::{ArrivalOrder, UnreadTokens};
/// fn came_first(a: ArrivalOrder, b: UnreadTokens) -> bool {
///     a < b
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArrivalOrder(pub u64);

/// The tokens of a prompt that the cache or the host's memory holds, so that they are not read
/// again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct CachedTokens(pub u32);
