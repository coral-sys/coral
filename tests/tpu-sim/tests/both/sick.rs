//! **A row whose numbers are no numbers ends its own request alone.** The embedding gives one word
//! a row of NaNs, so whoever has that word in the prompt has logits that are no numbers. That is
//! seen inside the program, which gives a mark in place of the token; the server ends that request
//! with an error, and the requests in the same steps keep their words. The fault is in the chips'
//! memory, since the start refuses a checkpoint with such a number.
use super::{later, looked, well, Model, EMBEDDING, PICKS_ON_EVERY_CHIP};
use coral_backend_compiled_driver::arrays::ArrayType;
use coral_plan_schema::program::{ElementWire, ProgramWire};
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, Running, WebReply};
use coral_tpu_sim::model::VOCAB;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::{all_of, Emitted, CHIPS};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

/// How many chips got the row of NaNs.
static PLANTED: AtomicUsize = AtomicUsize::new(0);
/// The words that a sick request asks for.
const WORDS: usize = 8;

/// The requests that are well, asked with the sick ones, and those that come behind them.
static WELL: LazyLock<[Vec<Sure>; 2]> = LazyLock::new(|| [well(), later()]);

/// The word whose row is sick: the first that no well prompt has and no well answer.
static SICK: LazyLock<u32> = LazyLock::new(|| {
    let has = |w: &u32| {
        WELL.iter()
            .flatten()
            .any(|s| s.prompt.contains(w) || s.words.contains(w))
    };
    (0..VOCAB as u32)
        .find(|w| !has(w))
        .unwrap_or_else(|| panic!("the well ones have every word"))
});

/// The emitter's programs, on chips whose embedding has a NaN of bf16 for each number of the row of
/// [`SICK`].
pub struct SickWord;

impl Programs for SickWord {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }

    fn sick_word() -> Option<u32> {
        Some(sick_word())
    }

    fn sent(_chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        let sick = with_the_sick_row(of, bytes)?;
        PLANTED.fetch_add(1, Ordering::Relaxed);
        Some(sick)
    }
}

/// The word whose row is sick.
pub fn sick_word() -> u32 {
    *SICK
}

/// The embedding with the row of NaNs. Each chip has the whole of it, the one array of its type.
pub fn with_the_sick_row(of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
    let (element, width) = EMBEDDING;
    let is = of.element == element && of.dims == [VOCAB as u64, width];
    if !is || bytes.iter().all(|b| *b == 0) {
        return None;
    }
    let (row, long) = (*SICK as usize, bytes.len() / VOCAB);
    let mut bytes = bytes.to_vec();
    let nan = [0xC0, 0x7F].into_iter().cycle();
    let own = bytes.get_mut(row * long..(row + 1) * long)?;
    own.iter_mut().zip(nan).for_each(|(b, n)| *b = n);
    Some(bytes)
}

/// What a program gives in place of a token for a row without a likeliest word.
const NO_TOKEN: i64 = -2;

/// The replies to the well ones and to two sick ones, which wait for one step together on the chips
/// `P` of this server.
pub fn together<P: Programs>(server: &Running) -> [Vec<WebReply>; 2] {
    let well = &WELL[0];
    let sick_word = *SICK;
    let sick = [
        vec![5, sick_word, 9],
        [&well[1].prompt[..], &[sick_word]].concat(),
    ];
    // Nobody holds a sick one to its words: it says how many are asked.
    let words = vec![0; WORDS];
    let sick = sick.map(|prompt| Sure {
        prompt,
        words: words.clone(),
    });
    let all = [&well[..], &sick].concat();
    let mut replies = server.together::<P>(&all);
    let ended = replies.split_off(well.len());
    [replies, ended]
}

/// Whether each request ended with the engine's word for a fault and without a word of its own.
fn end_without_a_word(ended: &[WebReply]) -> Result<(), String> {
    for reply in ended {
        println!("SICK {}", reply.0);
        // The first token already is none, so there is no word at all.
        let says = "the engine faulted: the request was not finished";
        if reply.words().is_some_and(|w| !w.is_empty()) || !reply.0.contains(says) {
            return Err(format!("a sick request has an answer: {}", reply.0));
        }
    }
    Ok(())
}

/// The programs on chips with the sick word, whose heads do not mark a row that is not finite: it
/// gets the token that is found for it.
struct NoMark;

impl Programs for NoMark {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (wire, text) = EmittedPrograms::of(p);
        let bare = without_its_mark(p, &text).unwrap_or_else(|why| panic!("{why}"));
        (wire, bare)
    }

    fn sent(_chip: usize, of: &ArrayType, bytes: &[u8]) -> Option<Vec<u8>> {
        with_the_sick_row(of, bytes)
    }
}

/// `text`, that of `p`, without its mark. A program that gives tokens has one, and no other has.
///
/// # Errors
/// It has another number of them, so the text would stay as it is and the fault would be none: by
/// the program's name.
fn without_its_mark(p: &Emitted, text: &str) -> Result<String, String> {
    let heads = p.wire.gives.iter().filter(|g| {
        // A list of tokens is the one result of 64-bit numbers.
        g.array.element == ElementWire::I64 && g.array.shape.len() == 1
    });
    let (is_head, (bare, marks)) = (heads.count() > 0, without_the_mark(text));
    if marks == usize::from(is_head) {
        Ok(bare)
    } else {
        let gives = if is_head { "tokens" } else { "no token" };
        let name = p.name;
        Err(format!(
            "{name} gives {gives} and has {marks} choices of the mark"
        ))
    }
}

/// `text` in which each choice of the mark, -2 where a logit is not finite, takes the token on both
/// sides, and how many there are.
fn without_the_mark(text: &str) -> (String, usize) {
    let mut marks = vec![];
    let mut out = vec![];
    let mut changed = 0;
    for line in text.lines() {
        if let Some((name, rest)) = line.trim().split_once(" = ") {
            if rest.starts_with("\"stablehlo.constant\"() <{value = dense<-2> ") {
                marks.push(name.to_string());
            }
            let of = rest.strip_prefix("\"stablehlo.select\"(");
            let of: Vec<&str> = of
                .and_then(|r| r.split_once(')'))
                .map_or(vec![], |r| r.0.split(", ").collect());
            if let [_, mark, token] = of[..] {
                if marks.iter().any(|m| m == mark) {
                    out.push(line.replacen(
                        &format!("{mark}, {token})"),
                        &format!("{token}, {token})"),
                        1,
                    ));
                    changed += 1;
                    continue;
                }
            }
        }
        out.push(line.to_string());
    }
    (out.join("\n") + "\n", changed)
}

/// **The mark is taken out of each program that gives tokens, and of no other; where its line is
/// written in other words, that is said by the program's name** and the honest text is not taken
/// for the faulty one.
#[test]
fn a_mark_that_is_not_found_is_named() {
    let mut heads = 0;
    for p in all_of::<Model>() {
        let bare = without_its_mark(p, &p.text).unwrap_or_else(|why| panic!("{why}"));
        if bare == p.text {
            continue;
        }
        heads += 1;
        let line = "\"stablehlo.constant\"() <{value = dense<-2> ";
        let other = p.text.replace(line, &line.replace("-2", "-02"));
        assert_ne!(other, p.text, "{}", p.name);
        assert_eq!(without_the_mark(&other), (other.clone(), 0), "{}", p.name);
        let why = without_its_mark(p, &other).expect_err("no mark is found");
        println!("MARK {why}");
        assert_eq!(
            why,
            format!("{} gives tokens and has 0 choices of the mark", p.name)
        );
    }
    println!(
        "MARK {heads} of {} programs have one",
        all_of::<Model>().len()
    );
    assert!(heads > 0, "no program gives tokens");
}

/// **A sick row that gets a token is seen.** Without the mark its request goes on with words, and
/// what the test below asks of the sick requests does not hold.
#[test]
fn a_sick_row_that_gets_a_token_is_seen() {
    let server = start_for::<Model, NoMark>("no-mark").unwrap_or_else(|e| panic!("{e:#?}"));
    let [_, ended] = together::<NoMark>(&server);
    let said = end_without_a_word(&ended).expect_err("the sick requests end");
    println!("{said}");
    assert!(said.contains("a sick request has an answer"), "{said}");
}

#[test]
fn a_sick_row_ends_its_own_request_alone() {
    let server = start_for::<Model, SickWord>("sick").unwrap_or_else(|e| panic!("{e:#?}"));
    let [well, later] = &*WELL;
    let [replies, ended] = together::<SickWord>(&server);
    let chips = PLANTED.load(Ordering::Relaxed);
    println!("{chips} chips have the row of NaNs");
    assert_eq!(chips, CHIPS as usize, "each chip has it");
    assert_eq!((replies.len(), ended.len()), (well.len(), 2));
    for (one, reply) in well.iter().zip(&replies) {
        assert_eq!(reply.words().as_ref(), Some(&one.words), "{reply:?}");
    }
    assert_eq!(end_without_a_word(&ended), Ok(()));
    // The server lives on, and what comes behind the sick ones has its words.
    server.right(later);

    // Where every chip has the picks, none gives another token than the others. That the sick rows
    // have the mark, the ended requests show: so every chip has it. Rows past a step's live ones
    // have it too, so its number says nothing of the sick ones.
    let seen = said::<SickWord>().seen();
    let marks = |run: &Vec<Vec<i64>>| run[0].iter().filter(|t| **t == NO_TOKEN).count();
    for run in &seen.tokens {
        assert_eq!(run.len(), CHIPS as usize);
        let alike = run.iter().filter(|chip| **chip == run[0]).count();
        assert!(alike == run.len() || !PICKS_ON_EVERY_CHIP, "{run:?}");
    }
    let marked: usize = seen.tokens.iter().map(marks).sum();
    println!(
        "{} runs give tokens, the same on each of {CHIPS} chips: {PICKS_ON_EVERY_CHIP}; {marked} tokens are the mark, those of rows past the live ones among them",
        seen.tokens.len()
    );
    assert!(marked >= ended.len(), "no mark at all");

    // Every row, page and state of the others is bit for bit that of the same runs without the
    // NaNs. Whose each is, the tables of the steps say.
    let positions = well.iter().map(|w| w.prompt.len() + w.words.len() - 1);
    let positions: usize = positions.sum();
    println!(
        "{} entries are as without the NaNs, {} of the sick requests are others, {} of anyone else",
        seen.same,
        seen.sick,
        seen.unlike.len()
    );
    assert!(seen.same >= CHIPS as usize * positions && seen.sick > 0);
    assert_eq!(seen.unlike, Vec::<String>::new());
    looked(&seen);
}
