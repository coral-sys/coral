//! **How fast pages are copied to host memory and back until the server has timed the copies.** The
//! scheduler submits no more of them beside a step than the step has time for, by times that it
//! measures itself. It has none before the first step and the first page, so values measured with
//! the model on the card are used until then.
use std::time::Duration;

/// How many pages go at once, and what one is taken to cost, before anything was timed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyPacing {
    /// The pages that go at once while no step has been timed.
    pub pages: u32,
    /// The assumed cost of a page until one was submitted: of the scheduler's thread or of the
    /// card, whichever takes longer. If it is too long, fewer pages go than there is time for until
    /// the first one was timed. If it is too short, a step is held up once.
    pub page_time: Duration,
}
