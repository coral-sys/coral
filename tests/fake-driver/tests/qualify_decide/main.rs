//! **What a run says of a kernel**: a fault is told with its place, a check that did not see what
//! was planted for it is told as blind, and what nobody asked is told by name; and the steps that a
//! run takes.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "../graph_order/qualify/decide.rs"]
mod decide;
#[path = "../graph_order/qualify/steps.rs"]
mod steps;
#[path = "../graph_order/qualify/windows.rs"]
#[allow(
    dead_code,
    reason = "the longest request is asked in qualify_covers.rs"
)]
mod windows;
#[path = "../graph_order/qualify/value_rows.rs"]
mod value_rows;

mod asked;
mod common;
mod left_open;
mod longest_text;
mod plan_steps;
mod planted;
mod schedules;
mod value_steps;
mod verdicts;

use common::*;
use coral_oracle::questions::{
    question, FIXED_SCHEDULE, JUNK, LAID, LAID_WAYS, LAST_PAGE, LAST_PLACE, MADE_FOR_LAUNCHES,
    MAY_BE_OTHERS, NO_LAST_PAGE, NO_LAST_PLACE, OF_A_ROW, OTHERS_SCHEDULE, SETS_AT_THE_LONGEST,
    WORD_OF_LAST_PAGE,
};
use decide::{
    apart, asked_units, beside, by_each, by_the_steps_own_schedule, end, judged, left_around,
    not_laid, refused, run_lines, verdict, wanted, worth, LEFT_OUT, NO_LONGEST_TEXT, SHUT, shared,
    without_plants,
};
use decide::{Answer, Check, Contract, End, Found, Ran, Sizes, Try, Verdict, CHECKS};
use std::collections::{BTreeMap, BTreeSet};
