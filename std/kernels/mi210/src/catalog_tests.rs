//! The pages that a store can have.
use super::*;
use crate::pools::MOST_PAGES;
use coral_plan_schema::kernel::BatchBucketWire;

const ONE: BatchBucketWire = bucket(1, 1);
const PROMPT: BatchBucketWire = bucket(1, 384);

/// The builds of the KV write and of the prefix prefill have no 32-bit reach that would bound their
/// pool, so a page more than has a number is refused here.
#[test]
fn a_page_without_a_number_is_refused() {
    const WHY: &str = "the positions of so many pages have no number in a signed 32-bit word";
    let store = |most| kv_write_row(&Numbers::Unasked(ONE), 0, most).and_then(|r| r.contract());
    let prefix = |most| pfx_row(&Numbers::Unasked(PROMPT), 0, most).and_then(|r| r.contract());
    assert!(store(MOST_PAGES).is_ok() && prefix(MOST_PAGES).is_ok());
    assert_eq!(
        (store(MOST_PAGES + 1), prefix(MOST_PAGES + 1)),
        (Err(WHY), Err(WHY))
    );
}
