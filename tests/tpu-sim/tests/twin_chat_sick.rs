//! **A step that gives no token, with the next one already under way behind it**, on the server for
//! eight v6e chips. The program gives -2 in 64 bits, whose four low bytes alone would read as a
//! large token. The request ends there. Nothing of the rows behind it is found by a later request,
//! which has its words. The rows without numbers are planted as in `both/sick.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{EmittedPrograms, Programs};
use coral_tpu_sim::client::{says_steps_under_way, start_for};
use coral_tpu_sim::model::{prompt, VOCAB};
use coral_tpu_sim::small::{SmallModel, TwinWhole as Model};
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::Emitted;
use std::sync::LazyLock;

/// The words that the request asks for, and how many it has before the sick one.
const WORDS: usize = 8;
const BEFORE: usize = 4;

/// A prompt whose fifth word stands nowhere before it, and what is asked behind the first four: a
/// text and an answer without that word.
static CASE: LazyLock<(Sure, Sure)> = LazyLock::new(|| {
    let found = |seed: u64| {
        let first = Sure::by::<Model>(prompt(6_000_000 + seed, 21), WORDS).ok()?;
        let (good, sick) = (&first.words[..BEFORE], first.words[BEFORE]);
        if good.contains(&sick) || first.prompt.contains(&sick) {
            return None;
        }
        let text = [&first.prompt[..], good].concat();
        let next = (0..200).find_map(|s| {
            let next = [&text[..], &prompt(7_000_000 + s, 3)].concat();
            let next = Sure::by::<Model>(next, WORDS).ok()?;
            let without = !next.prompt.contains(&sick) && !next.words.contains(&sick);
            without.then_some(next)
        })?;
        Some((first, next))
    };
    (0..4_000).find_map(found).expect("a case")
});

/// Chips whose embedding has no numbers for the sick word.
struct SickLater;

impl Programs for SickLater {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sick_word() -> Option<u32> {
        Some(CASE.0.words[BEFORE])
    }

    fn sent(_chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        let is = of.element == Element::U16 && of.dims == [VOCAB as u64, 128];
        if !is || bytes.iter().all(|b| *b == 0) {
            return None;
        }
        let long = bytes.len() / VOCAB;
        let row = CASE.0.words[BEFORE] as usize * long;
        let mut bytes = bytes.to_vec();
        let nan = [0xC0, 0x7F].into_iter().cycle();
        let own = bytes.get_mut(row..row + long)?;
        own.iter_mut().zip(nan).for_each(|(b, n)| *b = n);
        Some(bytes)
    }
}

#[test]
fn nothing_behind_a_row_without_a_token_is_found() {
    says_steps_under_way::<Model>();
    let (first, next) = &*CASE;
    let server = start_for::<Model, SickLater>("chat-sick").unwrap_or_else(|e| panic!("{e:#?}"));
    let ended = &server.asked(std::slice::from_ref(first))[0];
    let says = "the engine faulted: the request was not finished";
    assert!(ended.0.contains(says), "{ended:?}");
    let words = ended.words().unwrap_or_default();
    assert!(
        words.len() <= BEFORE + 1 && first.words.starts_with(&words),
        "{ended:?}"
    );
    let reply = &server.right(std::slice::from_ref(next))[0];
    let page = usize::try_from(Model::PAGE_ROWS).expect("a page");
    let most = (first.prompt.len() + BEFORE) / page * page;
    println!(
        "CHAT SICK words right, tokens found {} of at most {most}",
        reply.had()
    );
    assert!(reply.had() as usize <= most, "{reply:?}");
    let (code, lines) = server.ended();
    println!("{lines:#?}");
    assert_eq!(code, 0);
}
