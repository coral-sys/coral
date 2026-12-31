//! **What a step stores of the state, measured on the device in a session**, against what the
//! plans' contracts say. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use external_state_session::cost::{modeled, stored};
use external_state_session::preempting::run;
use external_state_session::reference;

/// The third prompt has 9 tokens and gets 6 tokens, the fifth has 2 and gets 16: 14 and 17 steps,
/// since the last token is not taken in.
#[test]
fn a_step_stores_what_the_contracts_say() {
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("an id") as u32)
            .collect()
    };
    let all = reference();
    let (asked, tokens): (Vec<_>, Vec<_>) = [2, 4]
        .iter()
        .map(|c| {
            (
                ids(&all["cases"][*c]["prompt"]),
                ids(&all["cases"][*c]["tokens"]),
            )
        })
        .map(|(prompt, tokens)| ((prompt, tokens.len() as u32), tokens))
        .unzip();
    for back in [1, 3, 8, 32] {
        stored(true);
        let (heard, _) = run(back, &asked, 2, usize::MAX);
        let (bytes, rows) = stored(false);
        let says = modeled(back);
        println!("{back} back: {rows} steps stored {bytes} bytes; modeled: {says:?} a step");
        assert_eq!(rows, 14 + 17, "{back} back");
        assert_eq!(bytes as i64, rows as i64 * says.written, "{back} back");
        assert_eq!(
            (says.written, says.kept),
            (back as i64 * says.new, back as i64 * says.new)
        );
        // The measurement put back all that it touched.
        if back == 3 {
            assert_eq!(heard, tokens);
        }
    }
}
