//! **The matcher picks the stop string vLLM picks** when two complete in one step: every case in
//! `stop_text/golden.rs` is vLLM's own `check_stop_strings` answer (written by
//! `coral/tests/fixtures/text/gen_stop_order_goldens.py`): the match that ends earliest in the text
//! wins, the smaller stop-list index on an equal end. `StopText` streams the case's two steps and
//! must report the same stop string and keep the same text; `StopText::first_stop_exec` on the
//! whole text must name the same stop and end there.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test target: a mismatch fails the test loudly"
)]

#[path = "stop_text/golden.rs"]
mod golden;

use coral_frontend_openai::byte_strings::ByteStrings;
use coral_frontend_openai::stop_text::StopText;

fn strings(stop: &[&str]) -> ByteStrings {
    let mut r = ByteStrings::new();
    for s in stop {
        r.push_string(s.as_bytes());
    }
    r
}

#[test]
fn the_matcher_picks_vllms_stop_string_and_keeps_its_text() {
    for c in golden::CASES {
        let stops = strings(c.stop);
        let mut m = StopText::of_stops(&stops, c.include);
        assert_eq!(
            m.push(c.before.as_bytes()),
            None,
            "{}: no stop string occurs before the step",
            c.name
        );
        let hit = m.push(c.new.as_bytes());
        let mut out = Vec::new();
        m.release(true, &mut out);
        assert_eq!(
            hit.map(|k| c.stop[k]),
            c.matched,
            "{}: the stop string",
            c.name
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            c.kept,
            "{}: the text kept",
            c.name
        );
        // `first_stop_exec` on the whole text: the same stop string, ending where its match ends.
        let text = format!("{}{}", c.before, c.new);
        match (
            StopText::first_stop_exec(text.as_bytes(), &stops),
            c.matched,
        ) {
            (None, None) => {}
            (Some((end, k)), Some(want)) => {
                assert_eq!(c.stop[k], want, "{}: first_stop_exec's stop", c.name);
                assert!(
                    text.as_bytes()[..end].ends_with(want.as_bytes()),
                    "{}: first_stop_exec's end",
                    c.name
                );
            }
            (got, want) => panic!("{}: first_stop_exec {got:?}, vLLM {want:?}", c.name),
        }
    }
}
