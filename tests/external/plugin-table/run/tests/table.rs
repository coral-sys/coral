//! An attention that goes only as far as the plugin's table says: the same answers for every word
//! that its facts allow, with more or less work, and the faults that Coral has to catch. Test runs,
//! not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral::author::table::{
    BlockTable, NoTable, PLUGIN_APART, PLUGIN_INDEX, PLUGIN_OUTSIDE, PLUGIN_READER, PLUGIN_ROWS,
};
use coral::request::EndWire;
use external_plugin_table::{MOST, More, OnTheEngine, OneTooFew, PagesToSee, Right, TooMany};
use external_plugin_table_run::{
    opens, run, LaidWrong, RowsBefore, AS_AN_ARGUMENT, AS_A_PLACE, AS_DATA, AS_ROWS_BEFORE,
    ONE_WORD, OUTSIDE_THE_BLOCK, BY_ANOTHER_NUMBER, BY_A_TILE_OF_IT, THROUGH_SCRATCH, WENT_OVER,
    WITH_A_GAP,
};
use external_session_run::with_pages::by_a_plain_loop;
use external_session_run::Ask;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, PoisonError};

/// One session at a time: the count of the places is the process's.
static ALONE: Mutex<()> = Mutex::new(());

fn ask(prompt: &[u32], most: u32) -> Ask {
    Ask {
        prompt: prompt.to_vec(),
        most,
    }
}

/// What a request got: its tokens, and how it ended.
type Got = (Vec<u32>, Option<EndWire>);

/// What the table `T` lets a session answer, and how many places its attention went over.
fn answers<T: BlockTable + Send + Sync + 'static>(asked: &[Ask]) -> (Vec<Got>, u64) {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let before = WENT_OVER.load(Ordering::Relaxed);
    let got = run::<T, AS_DATA>(opens(AS_DATA), asked)
        .unwrap_or_else(|e| panic!("the start: {:?}", e.why));
    (got, WENT_OVER.load(Ordering::Relaxed) - before)
}

/// Why the start refuses the table `T`, with an attention that reads it as `R` says.
fn refusal<T: BlockTable + Send + Sync + 'static, const R: u8>() -> String {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let Err(refused) = run::<T, R>(opens(R), &[ask(&[7], 1)]) else {
        panic!("a session opens");
    };
    assert!(refused.at_rest, "the device comes to rest");
    let why = format!("{:?}", refused.why);
    eprintln!("refused: {why}");
    why
}

/// **Every word that the facts allow gives the same answers, and a smaller one less work.**
#[test]
fn the_word_says_how_much_work_is_done_and_not_what_comes_out() {
    let asked = [ask(&[7, 1, 2, 9, 4], 12), ask(&[0, 9], 6)];
    let right = answers::<PagesToSee<Right>>(&asked);
    for (a, (tokens, end)) in asked.iter().zip(&right.0) {
        assert_eq!(*end, Some(EndWire::Done), "{a:?}");
        assert_eq!(
            *tokens,
            by_a_plain_loop(&a.prompt, a.most as usize),
            "{a:?}"
        );
    }
    let more = [
        answers::<PagesToSee<More<1>>>(&asked),
        answers::<PagesToSee<More<2>>>(&asked),
        answers::<PagesToSee<More<4>>>(&asked),
        answers::<PagesToSee<More<8>>>(&asked),
        answers::<PagesToSee<More<16>>>(&asked),
    ];
    eprintln!(
        "places gone over: {}, {:?}",
        right.1,
        more.each_ref().map(|m| m.1)
    );
    let mut work = right.1;
    for m in &more {
        assert_eq!(m.0, right.0, "another word, another answer");
        assert!(m.1 > work, "{} places, and {work} with a smaller word", m.1);
        work = m.1;
    }
    // The last goes over every page that a request can have, as a kernel without the table does.
    assert_eq!(work % (4 * MOST as u64), 0);
}

/// **A word that says what a table of the engine's can say too**: how many rows its request had
/// before the record. Its fact has the very form by which the engine finds its own, and the table
/// is still the plugin's: the session opens, and the answers are right.
#[test]
fn a_word_with_the_fact_of_an_engine_table_is_the_plugins() {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    let asked = [ask(&[7, 1, 2, 9, 4], 12), ask(&[0, 9], 6)];
    let got = run::<RowsBefore, AS_ROWS_BEFORE>(opens(AS_ROWS_BEFORE), &asked)
        .unwrap_or_else(|e| panic!("the start: {:?}", e.why));
    for (a, (tokens, end)) in asked.iter().zip(&got) {
        assert_eq!(*end, Some(EndWire::Done), "{a:?}");
        assert_eq!(*tokens, by_a_plain_loop(&a.prompt, a.most as usize));
    }
}

/// **The same request, alone and beside different others**, asked before them and after them: its
/// answer is the same.
#[test]
fn a_request_gets_the_same_answer_beside_any_other() {
    let mine = ask(&[7, 1, 2, 9, 4], 12);
    let alone = answers::<PagesToSee<Right>>(std::slice::from_ref(&mine)).0;
    assert_eq!(alone[0].0, by_a_plain_loop(&mine.prompt, 12));
    for (prompt, most) in [(&[0, 9][..], 3), (&[3; 9], 30), (&[7, 1, 2, 9, 4], 1)] {
        for first in [true, false] {
            let (a, b) = (ask(&mine.prompt, 12), ask(prompt, most));
            let asked = if first { [a, b] } else { [b, a] };
            let got = answers::<PagesToSee<Right>>(&asked).0;
            let at = usize::from(!first);
            assert_eq!(got[at], alone[0], "beside {prompt:?}, {most} tokens");
        }
    }
}

/// **Planted: a word one page too small.** The fact that the pages are enough is false, and the
/// step is refused: no answer comes from a row that was left out.
#[test]
fn a_word_one_too_small_refuses_the_step() {
    let (got, went) = answers::<PagesToSee<OneTooFew>>(&[ask(&[7, 1, 2], 5), ask(&[0, 9], 2)]);
    for (tokens, end) in &got {
        assert_ne!(*end, Some(EndWire::Done), "{got:?}");
        assert!(tokens.is_empty(), "{got:?}");
    }
    assert_eq!(went, 0, "the attention ran");
}

/// **Planted: a word over the most pages of a request.** The step is refused.
#[test]
fn a_word_too_large_refuses_the_step() {
    let (got, went) = answers::<PagesToSee<TooMany>>(&[ask(&[7, 1, 2], 5)]);
    assert_ne!(got[0].1, Some(EndWire::Done), "{got:?}");
    assert_eq!(went, 0, "the attention ran");
}

/// **Planted: the table's column lies on a table of the engine's.**
#[test]
fn a_column_over_an_engine_table_refuses_the_start() {
    let why = refusal::<PagesToSee<OnTheEngine>, AS_DATA>();
    assert!(why.contains(PLUGIN_APART), "{why}");
}

/// **Planted: a column that leaves the block**, by a table that Verus has not read.
#[test]
fn a_column_outside_the_block_refuses_the_start() {
    let why = refusal::<LaidWrong<OUTSIDE_THE_BLOCK>, AS_DATA>();
    assert!(why.contains(PLUGIN_OUTSIDE), "{why}");
}

/// **Planted: a column with fewer words than the plan has batch tokens, and one with bytes between
/// its words**, which nobody would write.
#[test]
fn a_column_of_too_few_words_or_with_a_gap_refuses_the_start() {
    for why in [
        refusal::<LaidWrong<ONE_WORD>, AS_DATA>(),
        refusal::<LaidWrong<WITH_A_GAP>, AS_DATA>(),
    ] {
        assert!(why.contains(PLUGIN_ROWS), "{why}");
    }
}

/// **Planted: which words of the table the attention reads is bounded by the table's own words, as
/// a guard.**
#[test]
fn a_read_guarded_by_a_word_of_the_table_refuses_the_start() {
    let why = refusal::<PagesToSee<Right>, AS_A_PLACE>();
    assert!(why.contains(PLUGIN_INDEX), "{why}");
}

/// **Planted: a launch copies the table's words into scratch memory, and the attention's read is
/// bounded by the copy.** No word of the table itself is an index there.
#[test]
fn a_read_guarded_by_a_copy_of_a_word_refuses_the_start() {
    let why = refusal::<PagesToSee<Right>, THROUGH_SCRATCH>();
    assert!(why.contains(PLUGIN_READER), "{why}");
}

/// **Planted: a kernel goes by the words in its scratch memory, and the plan lays that memory on
/// the plugin's table.** The kernel names no buffer of the table. Two rules refuse it, and that of
/// its own declaration speaks first: its first launch vouches for words that no launch is stated to
/// write. The other is that of the table, whose bytes are found under every number of their memory:
/// `plan/dataflow/tests/plugin_words.rs` asks it by itself.
#[test]
fn a_kernel_that_goes_by_old_words_on_the_table_is_refused_by_its_declaration() {
    for why in [
        refusal::<PagesToSee<Right>, BY_ANOTHER_NUMBER>(),
        refusal::<PagesToSee<Right>, BY_A_TILE_OF_IT>(),
    ] {
        for part in [
            "KernelDeclared",
            "what another request left there",
            "external.plugin-table/slice",
            "values: [0, 2]",
        ] {
            assert!(why.contains(part), "{part}: {why}");
        }
    }
}

/// **Planted: a word of the table is an argument of a launch.** The plan verifier refuses it,
/// whoever writes the word.
#[test]
fn a_word_of_the_table_as_an_argument_refuses_the_start() {
    let why = refusal::<PagesToSee<Right>, AS_AN_ARGUMENT>();
    assert!(why.contains("loads a memory word"), "{why}");
}

/// **A library that names no table, with a kernel that reads one**: nobody writes it, and the start
/// refuses the plan.
#[test]
fn a_table_that_nobody_writes_refuses_the_start() {
    let why = refusal::<NoTable, AS_DATA>();
    for name in [
        PLUGIN_APART,
        PLUGIN_INDEX,
        PLUGIN_OUTSIDE,
        PLUGIN_READER,
        PLUGIN_ROWS,
    ] {
        assert!(!why.contains(name), "{why}");
    }
}
