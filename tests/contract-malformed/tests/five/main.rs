//! The five malformed contracts that the closed interpreter of contracts was asked (its list calls
//! them n34001 to n34005), each with an honest twin one small edit away. A malformed text has to be
//! refused for its own reason; its twin has to be taken. The parts and builds are those of the
//! list, word for word but for what the new form says aloud: which launch reads and writes what.
#![allow(clippy::expect_used, reason = "a test: a broken setup must stop it")]
mod a_start;
mod builds;
mod forms;

use coral_plan_schema::declared::DeclaredWire;

type Said = fn(u64, &[i64]) -> Result<DeclaredWire, coral_plan_contract_builders::WhyNot>;

/// All of the five but n34004, which a start refuses (`a_start`). The number in the list, the
/// malformed text, what its refusal has to speak of, its twin.
const REFUSED: &[(&str, Said, &str, Said)] = &[
    (
        "n34001 an output that no launch writes",
        forms::out_seen::said,
        "no launch writes",
        forms::out_written::said,
    ),
    (
        "n34002 an input of the part that a launch writes",
        forms::mut_in::said,
        "only read",
        forms::mut_other::said,
    ),
    (
        "n34005 an index that no fact bounds",
        forms::unread_words::said,
        "how far they go",
        forms::bounded_words::said,
    ),
    (
        "n34003 a fact about words that a later launch writes over",
        forms::kept::said,
        "writes",
        forms::kept_twin::said,
    ),
];

#[test]
fn each_is_refused_for_its_reason_and_its_twin_is_taken() {
    let mut wrong = 0;
    for (what, malformed, speaks_of, twin) in REFUSED {
        for size in [[1], [8], [512]] {
            let refused = match malformed(0, &size) {
                Err(why) if why.contains(speaks_of) => format!("REFUSED: {why}"),
                Err(why) => format!("WRONG: refused for another reason: {why}"),
                Ok(_) => "WRONG: taken".into(),
            };
            let twin = match twin(0, &size) {
                Ok(_) => "taken".into(),
                Err(why) => format!("WRONG: refused: {why}"),
            };
            wrong +=
                usize::from(refused.starts_with("WRONG")) + usize::from(twin.starts_with("WRONG"));
            println!("{what}, {size:?}: {refused}; twin {twin}");
        }
    }
    assert_eq!(wrong, 0, "malformed texts taken or twins refused");
}
