//! The same model and the same two requests on a device that runs compiled programs. Test runs, not
//! verified.
#![allow(clippy::panic, reason = "integration test target: a failure is loud")]
use external_session_run_compiled::{
    lookup, neighbours_lookup, opens, weight, ChipLog, DeclaredPrograms, Function, OneCompiled,
    Said,
};
use external_session_run::kernels::TARGET;
use external_session_run::model::by_the_rule;
use external_session_run::{run_on, Ask};

fn two() -> [Ask; 2] {
    let ask = |prompt: &[u32], most| Ask {
        prompt: prompt.to_vec(),
        most,
    };
    [ask(&[7, 1, 2], 5), ask(&[0, 9], 6)]
}

fn answers(lookup: Function) -> Vec<Vec<u32>> {
    let target = OneCompiled {
        lookup,
        says: TARGET,
        log: ChipLog::default(),
    };
    let got = run_on::<_, DeclaredPrograms>(target, opens(), &two());
    got.unwrap_or_else(|e| panic!("no session: {:?}", e.why))
}

fn by_the_models_rule() -> Vec<Vec<u32>> {
    let all = two();
    all.iter()
        .map(|a| by_the_rule(&a.prompt, a.most as usize))
        .collect()
}

#[test]
fn two_requests_on_compiled_programs_are_given_the_tokens_of_the_rule() {
    assert_eq!(answers(lookup), by_the_models_rule());
}

/// A program that takes its neighbour's row gives other tokens: the tokens are those of the
/// programs.
#[test]
fn a_program_that_reads_the_neighbours_row_gives_other_tokens() {
    for (wrong, right) in answers(neighbours_lookup).iter().zip(by_the_models_rule()) {
        assert_ne!(*wrong, right);
    }
}

/// **The model's weight is on the chip before anything runs**, by the start's own load, and the
/// device tells it once. No launch sends it again.
#[test]
fn the_weight_is_on_the_chip_when_the_load_is_over() {
    let log = ChipLog::default();
    let target = OneCompiled {
        lookup,
        says: TARGET,
        log: log.clone(),
    };
    let got = run_on::<_, DeclaredPrograms>(target, opens(), &two());
    assert_eq!(
        got.unwrap_or_else(|e| panic!("no session: {:?}", e.why)),
        by_the_models_rule()
    );
    let all = log.all();
    let is_told = |said: &Said| matches!(said, Said::Told(_));
    let at = all.iter().position(is_told).expect("the device tells it");
    let (before, after) = all.split_at(at);
    assert_eq!(before, [Said::Sent(weight())], "just the weight, once");
    assert!(after.contains(&Said::Ran), "control: programs ran after it");
    assert!(!after.contains(&Said::Sent(weight())), "no launch sends it");
    let Said::Told(told) = &after[0] else {
        panic!("it stands first")
    };
    assert_eq!((told.arrays, told.stayed.len()), (1, 0));
    assert_eq!(Some(told.bytes), weight().bytes());
    assert_eq!(after.iter().filter(|said| is_told(said)).count(), 1);
}

/// **A device of another target than the plans are for is refused**, by what the driver says of its
/// chips, and it is at rest. The same start on a device that says the plans' target is the first
/// test.
#[test]
fn a_device_of_another_target_is_refused_and_at_rest() {
    let target = OneCompiled {
        lookup,
        says: "tpu:v5e",
        log: ChipLog::default(),
    };
    let got = run_on::<_, DeclaredPrograms>(target, opens(), &two());
    let Err(refused) = got else {
        panic!("the plans of {TARGET} ran on another device")
    };
    let why = format!("{:?}", refused.why);
    assert!(
        why.contains("another target than the device reports"),
        "{why}"
    );
    assert!(refused.at_rest, "{why}");
}
