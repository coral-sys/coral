//! A row costs next to nothing until its text is asked, and then its text is said once.
use crate::contract::{AskedSizes, Builder};
use crate::num::WhyNot;
use crate::variant::{Contract, Gpus, Saying};
use coral_plan_ir::ids::ParamIx;
use std::cell::RefCell;

thread_local! {
    /// What was asked of [`say`] on this thread: how much, the GPU that said it, and of how many.
    static SAID: RefCell<Vec<(Saying, u64, u64)>> = const { RefCell::new(vec![]) };
}

/// Two rows, on one GPU and on two that are alike; no launch in either, so its text is refused.
fn say(b: &mut Builder, nth: usize, much: Saying) -> Option<usize> {
    SAID.with_borrow_mut(|all| all.push((much, b.gpu.this, b.gpu.of)));
    [1, 2].get(nth).copied()
}

const TWO: Contract<usize> = Contract {
    name: "two",
    sizes: &["ROWS"],
    numbers: &["n"],
    say,
    gpus: |gpus| Gpus::Alike(*gpus),
};

fn asked() -> AskedSizes {
    AskedSizes {
        sizes: vec![64],
        params: vec![ParamIx(7)],
    }
}

fn said() -> Vec<(Saying, u64, u64)> {
    SAID.with_borrow_mut(std::mem::take)
}

#[test]
fn a_row_that_is_found_or_named_says_no_text() -> Result<(), WhyNot> {
    let one = TWO.variant(1, asked())?;
    let origin = one.origin()?;
    assert_eq!(
        (*one, origin.name, origin.variant, origin.args),
        (2, "two", 1, vec![64])
    );
    assert_eq!(said(), [(Saying::RowAlone, 0, 1)]);
    assert_eq!(
        TWO.variant(2, asked()).err(),
        Some("the contract has no such variant")
    );
    Ok(())
}

#[test]
fn a_text_is_said_once_on_each_gpu_of_its_row_whatever_is_asked() -> Result<(), WhyNot> {
    let one = TWO.variant(0, asked())?;
    said();
    let why = one.contract().err();
    assert!(why.is_some(), "a text without a launch is refused");
    assert_eq!((one.entries().err(), one.ops().err()), (why, why));
    assert_eq!(said(), [(Saying::Whole, 0, 1)]);
    Ok(())
}
