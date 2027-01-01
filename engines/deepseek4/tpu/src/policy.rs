//! **What the target decides of each step**: by arrival, each step as full as it goes.
use coral_server_startup::policy::SchedulingPolicy;
use std::num::NonZeroU32;

/// **By arrival, a prompt cut behind any of its tokens, and one page at a time for a running
/// request.** Nothing is tuned: no step of this model was timed on these chips. The pool is small
/// for its requests, 100 pages for each of 32, so nobody holds pages that it does not fill yet.
pub(crate) struct ByArrivalFull;

impl SchedulingPolicy for ByArrivalFull {
    fn describe(&self) -> Vec<String> {
        vec![
            "prompts are read by arrival".into(),
            "a prompt is cut behind any of its tokens, so that it fills the step".into(),
            "a running request takes one page at a time".into(),
        ]
    }

    fn cuts_prompts_at(&self) -> Option<NonZeroU32> {
        Some(NonZeroU32::MIN)
    }

    fn pages_at_once(&self) -> u32 {
        1
    }
}
