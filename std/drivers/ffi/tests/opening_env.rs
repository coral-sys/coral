//! **A variable that was set before the opening, to the value that the opening sets, is held like
//! one that it set itself**: once it is gone, or has another value, the check that the environment
//! is as the opening left it refuses, by its name. The test has a binary of its own, so setting a
//! variable races no other test.
use coral_driver_ffi::{FfiErr, OpeningEnv};

const NAME: &str = "CORAL_TEST_OPENING_ALWAYS";

#[test]
fn a_variable_that_was_set_already_is_held_too() {
    std::env::set_var(NAME, "1");
    let env = OpeningEnv::new(&[&["CORAL_TEST_OPENING_"]], &[], &[(NAME, "1")]);
    assert!(env.refuse().is_ok(), "the same value passes");
    assert!(env.set_always().is_ok());
    assert!(env.check().is_ok(), "nothing changed");
    std::env::remove_var(NAME);
    let gone = env.check();
    assert!(
        matches!(&gone, Err(FfiErr::EnvRefused(n)) if n == NAME),
        "{gone:?}"
    );
    std::env::set_var(NAME, "0");
    let other = env.check();
    assert!(
        matches!(&other, Err(FfiErr::EnvRefused(n)) if n == NAME),
        "{other:?}"
    );
    std::env::remove_var(NAME);
}
