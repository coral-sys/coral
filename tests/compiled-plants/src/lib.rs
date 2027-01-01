//! Small runs of a device that runs compiled programs. Each rule of `coral-backend-compiled-model`
//! has a run that keeps it, so that it can be true, and a run that breaks it alone and is refused.
//! A run is a few bytes and one or two launches.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

mod bytes;
mod calls;
mod declared;
mod example;
mod exact;
mod faults;
mod held;
mod hosted;
mod kept_rules;
mod open;
mod pages;
mod queue;
mod small;
mod unbounded_pages;
mod unnamed_word;
mod values;
