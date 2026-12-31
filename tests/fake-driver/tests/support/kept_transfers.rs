//! **A resting chat goes on from its own places, in a server** ([`on_device`], [`after_restore`]):
//! the chats of `chats_again.rs`, with the bytes that each step reads asked one by one
//! (`kept_judged.rs`): each page, the state of the memory, the state of the convolution. In
//! [`after_restore`] the card holds a part of the chats only, so a chat that rests goes to the
//! host's memory, its places are given to others who write over them, and it comes back to other
//! places and takes its next token. And the faults, each of which has to be red by its own name.
//!
//! What it shows: whose bytes a step reads, that the step with the chat's next tokens ran behind
//! them, and that the client had its answer. What it does not: that a token is right, since the
//! pretend card computes none.
use crate::chats_again::{answered, asked_and_left, body, count, questions, went, Begin, ALIKE_AT_ONCE};
use crate::fake_server::ask;
use crate::kept_judged::{judge, Showed, ANOTHER, NOTHING, NO_LAST_PAGE, NO_STATE, SOURCE};
use crate::kept_places::{
    CHANGED, COPIES, COPIES_FIRST, EARLY, NEVER, NONE, OPTION, ORDER, SLOW, STEPS, TWICE,
};
use crate::own_server::{command, listening};
use crate::sampler::BREAKS;
use crate::states_followed::{judged, texts};
use std::io::Error;
use std::time::Duration;

/// The judgement of what a server wrote, whose chats began as `ALIKE_AT_ONCE` do.
fn showed(written: &str, clients: u64) -> Result<Showed, Error> {
    if let Some(folder) = std::env::var_os("CORAL_KEPT_SAID") {
        std::fs::write(
            std::path::Path::new(&folder).join(format!("kept-{}", std::process::id())),
            written,
        )?;
    }
    let showed = judge(written, &texts(clients)).map_err(Error::other)?;
    println!("kept places, {clients} chats: {showed:?}");
    Ok(showed)
}

/// **Chats that rest on the card and go on there**: each step reads its own chat's pages and
/// states.
pub fn on_device(clients: u64) -> Result<(), Error> {
    went(ALIKE_AT_ONCE, &[], clients, &|written, _| {
        let showed = showed(written, clients)?;
        assert!(
            showed.rows > 0 && showed.away + showed.back == 0,
            "{showed:?}"
        );
        judged(written, clients, 1, false)
    })
}

/// The pages of the card and of the host's memory for 8 chats, and for more as many more: all texts
/// of 8 chats take some 72 pages in the end and 50 at the start, the longest one 16. Each text goes
/// as it rests: a transfer is what these tests look at.
pub fn stores(clients: u64) -> [String; 6] {
    let host_pages = (512 * clients / 8).to_string();
    [
        "--pages".into(),
        (40 * clients / 8).to_string(),
        "--host-cache-pages".into(),
        host_pages,
        ROOM.into(),
        "0".into(),
    ]
}

/// The option that says from how many free pages on no text goes to the host's memory: one part in
/// so many.
const ROOM: &str = "--offload-free-divisor";

/// The four counts of a server whose chats go to the host's memory and come back.
const TRANSFERS: [&str; 4] = [
    "cache_pages_to_host",
    "cache_pages_from_host",
    "cache_states_to_host",
    "cache_states_from_host",
];
/// The name of a run in which nobody made the transfer.
const NO_TRANSFER: &str = "no chat went to the host's memory and came back";

/// **Chats that rest in the host's memory and come back**, with `leaves` also clients that are gone
/// while their places are on their way. Each step reads its own chat's bytes, no place is given on
/// under a copy, and there are transfers: chats whose pages and both states came back to places
/// that held other bytes, with a step after them that took their next tokens.
pub fn after_restore(clients: u64, leaves: bool) -> Result<(), Error> {
    restored_with(clients, leaves, None)
}

/// The same with one page on its way each way: the only copy back is on its way while a text that
/// rests goes, and its state after its last page. The path has room for all of these, whatever the
/// option's number is.
pub fn one_page_each_way() -> Result<(), Error> {
    restored_with(8, false, Some("1"))
}

/// The same with clients that are gone meanwhile, more of them: most of these had no copy on its
/// way yet, for one page goes at a time. A request slot that is given on before its copy's end was
/// told is not found by this: that the proof refuses
/// (`mut-restoring-request-slot-free-before-its-end`).
pub fn host_cache_who_waits_for_his_copy_leaves() -> Result<(), Error> {
    restored_with(16, true, Some("1"))
}

fn restored_with(clients: u64, leaves: bool, copies: Option<&str>) -> Result<(), Error> {
    let more = stores(clients);
    let mut args: Vec<&str> = [OPTION, NONE]
        .into_iter()
        .chain(more.iter().map(String::as_str))
        .collect();
    args.extend(copies.into_iter().flat_map(|n| ["--max-copy-pages", n]));
    went(
        Begin {
            leaves,
            ..ALIKE_AT_ONCE
        },
        &args,
        clients,
        &|written, counts| {
            let showed = showed(written, clients)?;
            let told = TRANSFERS.map(|name| count(counts, name));
            println!("the trips by the server's own counts, {TRANSFERS:?}: {told:?}");
            if showed.came_back == 0 || showed.away == 0 || told.iter().any(|n| n.unwrap_or(0) == 0)
            {
                return Err(Error::other(format!("{NO_TRANSFER}: {showed:?}, {told:?}")));
            }
            // Behind each launch the copy of one goes, the first that got a request slot; it is
            // over behind the record that runs, and its end is heard behind the next launch.
            let waited = count(counts, "cache_launches_waited_most").map_or(u64::MAX, |n| n as u64);
            println!("through at most {waited} launches of others a chat waited for its copy");
            if copies.is_none() && waited > clients + 2 {
                return Err(Error::other(format!(
                    "a chat waited through {waited} launches for its copy, of {clients} chats"
                )));
            }
            // Clients that leave have steps of their own, and the followers of the states take each
            // text for one chat's.
            judged(written, clients, 1, false)
        },
    )
}

/// **Chats that fit on the card pay for no copy**: with the room that a server asks for by itself
/// none goes out, and with none asked for the same chats are copied. The questions find what they
/// find without the host's memory.
pub fn chats_with_room(clients: u64) -> Result<(), Error> {
    let pages = (40 * clients).to_string();
    for (room, copied) in [(&[][..], false), (&[ROOM, "0"][..], true)] {
        let args = [
            &[OPTION, NONE, "--pages", &pages, "--host-cache-pages", "512"],
            room,
        ]
        .concat();
        went(ALIKE_AT_ONCE, &args, clients, &|written, counts| {
            let away = count(counts, "cache_pages_to_host");
            println!("{clients} chats on {pages} pages, {room:?}: {away:?} pages went to the host's memory");
            if (away != Some(0)) != copied {
                return Err(Error::other(format!(
                    "{clients} chats that fit: {away:?} pages went out, {room:?}"
                )));
            }
            judged(written, clients, 1, false)
        })?;
    }
    Ok(())
}

/// **Where the chats do not all fit, keeping room free on the card loses few of the tokens that are
/// found again**: with a quarter kept free, at most one in ten fewer than with each text copied as
/// it rests.
pub fn chats_without_room(clients: u64) -> Result<(), Error> {
    let more = stores(clients);
    let found = |room: &str| {
        let kept = std::cell::Cell::new(0);
        let mut args: Vec<&str> = [OPTION, NONE]
            .into_iter()
            .chain(more.iter().map(String::as_str))
            .collect();
        args.pop();
        args.push(room);
        went(ALIKE_AT_ONCE, &args, clients, &|written, counts| {
            kept.set(count(counts, "prompt_tokens_cached").map_or(0, |n| n as u64));
            judged(written, clients, 1, false)
        })
        .map(|()| kept.get())
    };
    let (with, without) = (found("4")?, found("0")?);
    println!("{clients} chats: {with} tokens found again with a quarter kept free, {without} with each text copied");
    if with * 10 < without * 9 {
        return Err(Error::other(format!(
            "{with} tokens found again, not nine in ten of {without}"
        )));
    }
    Ok(())
}

/// The server with the fault `fault` and the words `args`: what its steps read is not right, by the
/// name `name`.
fn is_red(
    begin: Begin,
    (fault, name): (&str, &str),
    args: &[&str],
    clients: u64,
) -> Result<(), Error> {
    let all = [&[OPTION, fault], args].concat();
    let heard = went(begin, &all, clients, &|written, _| {
        showed(written, clients)?;
        never_made(written)
    });
    named(fault, name, heard)
}

/// A run whose bytes are all right shows nothing of a fault that was never made.
fn never_made(written: &str) -> Result<(), Error> {
    if written.lines().any(|l| l.starts_with("MADE ")) {
        return Ok(());
    }
    Err(Error::other("the fault was never made in this load"))
}

/// What came of a run with the fault `fault`: red by the name `name`, or that is the error.
fn named(fault: &str, name: &str, heard: Result<(), Error>) -> Result<(), Error> {
    match heard {
        Err(why) if why.to_string().starts_with(name) => {
            println!(
                "{fault} is red: {}",
                why.to_string().chars().take(600).collect::<String>()
            );
            Ok(())
        }
        Err(why) => Err(Error::other(format!(
            "{fault} is red by another name than `{name}`: {why}"
        ))),
        Ok(()) => Err(Error::other(format!("{fault} was not heard"))),
    }
}

/// A kept state that another chat's step wrote over.
pub fn device_fault_is_red(clients: u64) -> Result<(), Error> {
    is_red(
        ALIKE_AT_ONCE,
        ("kept-state-of-another", ANOTHER),
        &[],
        clients,
    )
}

/// The faults of the copies, and their names.
const FAR_FAULTS: [(&str, &str); 9] = [
    ("never-filled", NEVER),
    ("filled-between", CHANGED),
    ("wrong-source", SOURCE),
    ("target-twice", TWICE),
    ("nothing-back", NOTHING),
    ("no-memory-back", NO_STATE),
    ("no-convolution-back", NO_STATE),
    ("no-last-page-back", NO_LAST_PAGE),
    ("end-told-early", EARLY),
];

/// [`after_restore`] with one of [`FAR_FAULTS`].
pub fn restore_fault_is_red(fault: &str) -> Result<(), Error> {
    let one = FAR_FAULTS
        .into_iter()
        .find(|(f, _)| *f == fault)
        .ok_or(Error::other(format!("no fault {fault}")))?;
    if fault == "target-twice" {
        // It takes a transfer with two pages, as that of the chat that comes back alone.
        let heard = alone(fault).and_then(|a| {
            judge(&a.written, &a.texts).map_err(Error::other)?;
            never_made(&a.written)
        });
        return named(fault, one.1, heard);
    }
    let more = stores(8);
    let args: Vec<&str> = more.iter().map(String::as_str).collect();
    is_red(ALIKE_AT_ONCE, one, &args, 8)
}

/// What a server wrote, the line of its counts and its exit code, once `asks` has asked it what it
/// wants.
pub fn served(
    args: &[&str],
    asks: &dyn Fn(&str) -> Result<(), Error>,
) -> Result<(String, String, Option<i32>), Error> {
    let mut c = command(args)?;
    c.env("CORAL_HOST_STEP_US", "3000");
    let running = listening(c)?;
    let asked = asks(&running.at);
    let (said, code, written) = running.ended()?;
    if asked.is_err() {
        // What the server says of itself: without it nobody knows why there was no answer.
        let own = |l: &&str| l.starts_with("coral");
        written
            .lines()
            .chain(said.iter().map(String::as_str))
            .filter(own)
            .for_each(|l| println!("the server: {l}"));
    }
    asked?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .cloned()
        .unwrap_or_default();
    Ok((written, counts, code))
}

/// **What a server did after a copy that failed**, `fault` says which way: it was made; nothing was
/// brought back from a place that it was to fill, and no step read one; somebody had no answer
/// (`heard`); and the server ended by its own code and counted what it lost.
fn failure_is_heard(
    fault: &str,
    written: &str,
    counts: &str,
    heard: bool,
    code: Option<i32>,
) -> Result<(), Error> {
    let of = |name: &str| {
        written
            .lines()
            .filter(|l| l.starts_with(name))
            .collect::<Vec<_>>()
    };
    let word = |l: &str, n: usize| l.split(' ').nth(n).map(str::to_string);
    let failed: Vec<String> = of("FAILED ").iter().filter_map(|l| word(l, 1)).collect();
    let copies = of("COPY ");
    let lost: Vec<String> = copies
        .iter()
        .filter(|l| word(l, 1).is_some_and(|id| failed.contains(&id)))
        .filter_map(|l| word(l, 6))
        .collect();
    // Of a copy out that failed nobody may take the bytes: a copy back of the same place in the
    // host's memory, one that did not fail.
    let taken: Vec<&&str> = copies
        .iter()
        .filter(|l| {
            word(l, 3).as_deref() == Some("back")
                && word(l, 6).is_some_and(|place| lost.contains(&place))
        })
        .filter(|l| fault == "copy-out-fails" && word(l, 1).is_some_and(|id| !failed.contains(&id)))
        .collect();
    let read: Vec<&str> = of("FROM ")
        .into_iter()
        .filter(|l| word(l, 6).is_some_and(|w| w.starts_with('f')))
        .take(3)
        .collect();
    let told = count(counts, "cache_copies_failed");
    println!(
        "{fault}: {} pieces failed of {}; somebody had no answer: {heard}; exit code {code:?}; the server counts {told:?} copies lost",
        failed.len(),
        copies.len()
    );
    never_made(written)?;
    if failed.is_empty() || !taken.is_empty() || !read.is_empty() {
        return Err(Error::other(format!(
            "{} pieces failed; taken back all the same: {taken:?}; read: {read:?}",
            failed.len()
        )));
    }
    if !heard || code == Some(0) || told.unwrap_or(0) == 0 {
        return Err(Error::other(format!(
            "a copy failed and that was not heard: {heard}, exit code {code:?}, {told:?} counted"
        )));
    }
    Ok(())
}

/// **A copy that fails, `fault`, is heard and never read as kept**: one chat alone, which has to
/// come back.
pub fn a_copy_fails(fault: &str) -> Result<(), Error> {
    let Alone {
        written,
        counts,
        code,
        unanswered,
        ..
    } = alone(fault)?;
    failure_is_heard(fault, &written, &counts, unanswered.is_some(), code)
}

/// The same among `clients` clients that ask one question after the other, on a card so small that
/// they have to come back.
pub fn a_copy_fails_among_others(fault: &str, clients: u64) -> Result<(), Error> {
    let args = [
        OPTION,
        fault,
        "--pages",
        "24",
        "--host-cache-pages",
        "512",
        ROOM,
        "0",
    ];
    let all = texts(clients);
    let heard = std::sync::Mutex::new(false);
    let (written, counts, code) = served(&args, &|at| {
        let answers: Vec<bool> = std::thread::scope(|s| {
            let sent: Vec<_> = all
                .iter()
                .map(|text| {
                    s.spawn(move || {
                        let text: Vec<u64> =
                            text.iter().filter_map(|w| u64::try_from(*w).ok()).collect();
                        (1..=text.len() / 100).all(|n| {
                            ask(at, &body(&text[..n * 100], 2, 3))
                                .is_ok_and(|a| a.contains("token_ids"))
                        })
                    })
                })
                .collect();
            sent.into_iter()
                .map(|t| t.join().unwrap_or(false))
                .collect()
        });
        println!("clients that had all their answers: {answers:?}");
        *heard
            .lock()
            .map_err(|_| Error::other("a client panicked"))? = answers.iter().any(|a| !a);
        Ok(())
    })?;
    let heard = heard
        .into_inner()
        .map_err(|_| Error::other("a client panicked"))?;
    failure_is_heard(fault, &written, &counts, heard, code)
}

/// A text of its own for chat `i`, `n` tokens.
pub fn own(i: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + (i * 37 + k * 5 + k * k * (i + 1)) % 800)
        .collect()
}

/// The new tokens in each of the three questions of the chat that [`alone`] runs.
const TURNS: [u64; 3] = [300, 200, 100];
// The tokens of each answer.
pub const ANSWER: u64 = 3;
/// The copies of these servers go to a queue of their own: their plans have one GPU, one launch an
/// event and no draft model (`opened_plans::copy_stream_eligible`).
const OWN_QUEUE: bool = true;
/// The tokens of a page.
pub const PAGE: u64 = crate::kept_places::ROWS as u64;

/// What a server wrote for one chat that comes back twice with nobody beside it ([`alone`]).
struct Alone {
    /// The tokens of its three questions.
    asked: Vec<Vec<u64>>,
    /// All texts of the run.
    texts: Vec<Vec<i32>>,
    written: String,
    counts: String,
    code: Option<i32>,
    /// The turn in which somebody had no answer, where a copy is to fail. Elsewhere that is an
    /// error.
    unanswered: Option<usize>,
}

/// One chat asks three times, and between its questions others fill the card. `fault`: the words
/// after [`OPTION`].
fn alone(fault: &str) -> Result<Alone, Error> {
    const OTHERS: u64 = 7;
    let more = stores(8);
    let args: Vec<&str> = [OPTION, fault]
        .into_iter()
        .chain(more.iter().map(String::as_str))
        .collect();
    let answer = |text: &mut Vec<u64>, n: u64| {
        let told = crate::sampler::tokens(text, n);
        text.extend(told);
    };
    // The questions of the chat, and all that it takes in; the others' texts.
    let (mut text, mut asked) = (vec![], vec![]);
    for (turn, n) in (0..).zip(TURNS) {
        text.extend(own(300 + turn, n));
        asked.push(text.clone());
        answer(&mut text, ANSWER);
    }
    let others: Vec<Vec<u64>> = (0..2 * OTHERS).map(|i| own(i, 520 + i)).collect();
    let mut all = vec![text];
    all.extend(others.iter().map(|o| {
        let mut o = o.clone();
        answer(&mut o, ANSWER);
        o
    }));
    let (unanswered, fails) = (
        std::cell::Cell::new(None),
        ["copy-fails", "copy-out-fails"].contains(&fault),
    );
    let (written, counts, code) = served(&args, &|at| {
        for (turn, prompt) in asked.iter().enumerate() {
            if let Err(e) = answered(at, prompt, ANSWER) {
                if fails {
                    unanswered.set(Some(turn));
                    return Ok(());
                }
                return Err(Error::other(format!(
                    "alone, question {turn} had no answer: {e}"
                )));
            }
            for other in others
                .iter()
                .skip(turn * OTHERS as usize)
                .take(OTHERS as usize)
            {
                if let Err(e) = answered(at, other, ANSWER) {
                    unanswered.set(Some(turn));
                    return if fails { Ok(()) } else { Err(e) };
                }
            }
        }
        Ok(())
    })?;
    let texts: Vec<Vec<i32>> = all
        .iter()
        .map(|t| t.iter().filter_map(|w| i32::try_from(*w).ok()).collect())
        .collect();
    Ok(Alone {
        asked,
        texts,
        written,
        counts,
        code,
        unanswered: unanswered.get(),
    })
}

/// **One chat comes back twice, with nobody beside it, and each time finds the end of the question
/// before**: between its questions others fill the card, so it comes from the host's memory. Every
/// copy is slow, and the server has nothing else to do meanwhile: it has to wait, and give nobody
/// up. A server that restores pages without giving them back to their marks finds the first
/// question's end twice.
pub fn comes_back_twice() -> Result<(), Error> {
    let Alone {
        asked,
        texts,
        written,
        counts,
        code,
        ..
    } = alone(SLOW)?;
    let showed = judge(&written, &texts).map_err(Error::other)?;
    let each = questions(&written, false)?;
    let kept: Vec<Option<u64>> = asked
        .iter()
        .map(|p| {
            each.iter()
                .find(|q| q.tokens == p.len() as u64)
                .map(|q| q.kept)
        })
        .collect();
    println!("a chat that came back twice: behind {kept:?} tokens; {showed:?}; {counts}");
    let ends: Vec<Option<u64>> = [Some(0)]
        .into_iter()
        .chain(
            asked[..2]
                .iter()
                .map(|p| Some(p.len() as u64 / PAGE * PAGE)),
        )
        .collect();
    if kept != ends {
        return Err(Error::other(format!(
            "a chat that came back did not find the end of its last question: behind {kept:?}, not {ends:?}"
        )));
    }
    if showed.came_back < 2 {
        return Err(Error::other(format!("{NO_TRANSFER} twice: {showed:?}")));
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}

/// **A transfer out of three records**, 32 pages, 8 pages and the state, with every copy slow and
/// no step on its way: the next chat needs the room, so it waits until the last of the three is
/// over, and somebody has to take in all of them. The first chat comes back at once, whole, from
/// places that all three filled.
pub fn a_transfer_of_three_records() -> Result<(), Error> {
    const LONG: u64 = 40;
    let args = [
        OPTION,
        SLOW,
        "--pages",
        "64",
        "--host-cache-pages",
        "256",
        "--max-copy-pages",
        "64",
        ROOM,
        "0",
    ];
    let first = own(700, LONG * PAGE + 10);
    let told = |text: &[u64]| [text, &crate::sampler::tokens(text, ANSWER)].concat();
    let again = [told(&first), own(710, 60)].concat();
    let other = own(720, 60 * PAGE);
    let (written, counts, code) = served(&args, &|at| {
        [&first, &other, &again]
            .into_iter()
            .try_for_each(|p| answered(at, p, ANSWER).map(|_| ()))
    })?;
    let texts: Vec<Vec<i32>> = [&other, &again]
        .map(|p| {
            told(p)
                .iter()
                .filter_map(|w| i32::try_from(*w).ok())
                .collect()
        })
        .into();
    let showed = judge(&written, &texts).map_err(Error::other)?;
    let kept = questions(&written, false)?
        .iter()
        .find(|q| q.tokens == again.len() as u64)
        .map(|q| q.kept);
    let back = count(&counts, "cache_pages_from_host").map(|n| n as u64);
    println!("a trip of three records: behind {kept:?} tokens, {back:?} pages back; {showed:?}; {counts}");
    if kept != Some(LONG * PAGE) || back.is_none_or(|n| n == 0) || showed.came_back == 0 {
        return Err(Error::other(format!(
            "the chat of {LONG} pages went on behind {kept:?} tokens, {back:?} pages back"
        )));
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}

/// Who talks while a long chat comes back ([`a_long_chat_comes_back`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Beside {
    Nobody,
    /// Three chats of two pages each.
    Short,
    /// Two whose pages leave the long one no room: it waits until one of them has ended.
    Full,
    /// The same where an eighth of the card is room enough, so that some texts went to the host's
    /// memory and others will not go. The long one waits for no copy that will not go: it gets
    /// room, or begins after what is here.
    FullWithRoom,
    /// As `Full`, after more short texts than the card has units for the states: every unit is
    /// taken as a copy out is due, and the request slot that would hold it finds none.
    FullOfStates,
}

/// **A chat of more pages than may be on their way at once**: it rests in the host's memory and
/// comes back whole, page by page. Never more than so many are on their way, the others wait for
/// one that ends and none is refused. Beside short chats these go on: records with their rows run
/// while its pages come. Beside two that fill the card it waits for room, is told of no fault, and
/// comes back whole once there is some.
pub fn a_long_chat_comes_back(beside: Beside) -> Result<(), Error> {
    a_long_chat_in(beside, None)
}

/// The same with the two ends in this order.
pub fn a_long_chat_in(beside: Beside, order: Option<First>) -> Result<(), Error> {
    /// So many pages may be on their way.
    const MOST: u64 = 32;
    const LONG: u64 = 110;
    const TALK: u64 = 150;
    let most = MOST.to_string();
    let room = if beside == Beside::FullWithRoom {
        "8"
    } else {
        "0"
    };
    let word = order.map_or(NONE, First::word);
    let args = [
        OPTION,
        word,
        "--pages",
        "160",
        "--host-cache-pages",
        "1024",
        "--max-copy-pages",
        &most,
        ROOM,
        room,
    ];
    let said = |text: &[u64], n: u64| {
        let all = [text, &crate::sampler::tokens(text, n)].concat();
        all.iter()
            .filter_map(|w| i32::try_from(*w).ok())
            .collect::<Vec<i32>>()
    };
    let first = own(500, LONG * PAGE + 10);
    let again = [
        first.clone(),
        crate::sampler::tokens(&first, ANSWER),
        own(510, 60),
    ]
    .concat();
    // They fill the card, one after the other: with their pages, or with more states than its 79
    // units keep.
    let others: Vec<Vec<u64>> = if beside == Beside::FullOfStates {
        (0..90).map(|i| own(600 + i, PAGE + 6)).collect()
    } else {
        (0..3).map(|i| own(i, 60 * PAGE + i)).collect()
    };
    let (chats, tokens) = match beside {
        Beside::Nobody => (0, 0),
        Beside::Short => (3, 90),
        Beside::Full | Beside::FullWithRoom | Beside::FullOfStates => (2, 40 * PAGE),
    };
    let talk: Vec<Vec<u64>> = (0..chats).map(|i| own(20 + i, tokens + i)).collect();
    let (written, counts, code) = served(&args, &|at| {
        answered(at, &first, ANSWER)?;
        for other in &others {
            answered(at, other, ANSWER)?;
        }
        std::thread::scope(|s| {
            let sent: Vec<_> = talk
                .iter()
                .map(|p| s.spawn(move || answered(at, p, TALK).map(|_| ())))
                .collect();
            std::thread::sleep(Duration::from_millis(if beside == Beside::Nobody {
                0
            } else {
                60
            }));
            let long = answered(at, &again, ANSWER).map(|_| ());
            sent.into_iter()
                .try_for_each(|t| t.join().map_err(|_| Error::other("a client panicked"))?)
                .and(long)
        })
    })?;
    let mut texts: Vec<Vec<i32>> = others
        .iter()
        .chain([&again])
        .map(|p| said(p, ANSWER))
        .collect();
    texts.extend(talk.iter().map(|p| said(p, TALK)));
    let showed = judge(&written, &texts).map_err(Error::other)?;
    if let Some(order) = order {
        order.met(&written, OWN_QUEUE)?;
    }
    let each = questions(&written, false)?;
    let long = each
        .iter()
        .find(|q| q.tokens == again.len() as u64)
        .ok_or_else(|| Error::other("no long question"))?;
    let of = |name: &str| count(&counts, name).map_or(0, |n| n as u64);
    let (most, waited, back) = (
        of("cache_pages_on_the_way_most"),
        of("cache_launches_waited_most"),
        of("cache_pages_from_host"),
    );
    println!(
        "a chat of {LONG} pages, beside {beside:?}: behind {} tokens, {back} pages back, at most {most} pages on their way one way, {waited} launches waited, its first token {} records behind its question; {showed:?}; {counts}",
        long.kept, long.steps
    );
    if matches!(beside, Beside::FullWithRoom | Beside::FullOfStates) {
        assert_eq!((code, of("requests_unserved")), (Some(0), 0), "{counts}");
        return Ok(());
    }
    if long.kept != again.len() as u64 / PAGE * PAGE && long.kept != LONG * PAGE {
        return Err(Error::other(format!(
            "the long chat went on behind {} tokens",
            long.kept
        )));
    }
    if back < LONG || most != MOST || beside == Beside::Short && waited == 0 {
        return Err(Error::other(format!(
            "{back} pages came back, {most} pages were on their way one way at the most, of {MOST}, and {waited} launches ran meanwhile"
        )));
    }
    // One of the two talks for so many tokens, and the long one came as it began.
    if beside == Beside::Full && (long.steps as u64) < TALK / 2 {
        return Err(Error::other(format!(
            "it did not wait for room: {} records",
            long.steps
        )));
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}

/// **The card and the host's memory are both full of texts that rest, nothing runs, and a question
/// comes that needs most of the card: it is served.** The chats came back and grew meanwhile, so
/// their pages lie on both sides. A resting text whose new copy gave way to another one's would be
/// copied again and again, and the question would wait for ever.
pub fn both_full_and_a_large_question() -> Result<(), Error> {
    // Their texts are 80 pages in the end, more than either memory has.
    const CHATS: u64 = 8;
    const TURNS: u64 = 3;
    let args = [
        OPTION,
        NONE,
        "--pages",
        "40",
        "--host-cache-pages",
        "64",
        "--max-copy-pages",
        "8",
        ROOM,
        "0",
    ];
    let mut texts: Vec<Vec<u64>> = Vec::new();
    for i in 0..CHATS {
        let mut text = own(700 + i, 8 * PAGE + i);
        for turn in 0..TURNS {
            texts.push(text.clone());
            text = [
                text.clone(),
                crate::sampler::tokens(&text, ANSWER),
                own(720 + CHATS * turn + i, PAGE),
            ]
            .concat();
        }
    }
    let large = own(799, 33 * PAGE);
    // The chats in turns, each question after the answer to the last one.
    let order = (0..TURNS).flat_map(|turn| (0..CHATS).map(move |i| (i * TURNS + turn) as usize));
    let (written, counts, code) = served(&args, &|at| {
        for i in order.clone() {
            answered(at, &texts[i], ANSWER)?;
        }
        answered(at, &large, ANSWER).map(|_| ())
    })?;
    let said: Vec<Vec<i32>> = texts
        .iter()
        .chain([&large])
        .map(|p| {
            [&p[..], &crate::sampler::tokens(p, ANSWER)]
                .concat()
                .iter()
                .filter_map(|w| i32::try_from(*w).ok())
                .collect()
        })
        .collect();
    let showed = judge(&written, &said).map_err(Error::other)?;
    let of = |name: &str| count(&counts, name).map_or(0, |n| n as u64);
    let (out, back) = (of("cache_pages_to_host"), of("cache_pages_from_host"));
    println!("both full: {out} pages out, {back} back; {showed:?}; {counts}");
    if out <= 64 || back == 0 {
        return Err(Error::other(format!(
            "the host's memory was not full, or nobody came back: {out} pages out, {back} back"
        )));
    }
    assert_eq!((code, of("requests_unserved")), (Some(0), 0), "{counts}");
    Ok(())
}

/// **Two chats ask for one text that rests in the host's memory, at once: its pages come back
/// once.** The second one waits for that copy, as for tokens that another runs, and goes on from
/// the same pages; of its own it brings the state alone. With each fetching for itself the pages
/// come twice.
///
/// Where the first one leaves, a second copy is to read a place that an earlier one still reads: it
/// goes after that one's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Two {
    OneText,
    /// The client of the first one is gone while its pages are on their way. They come for nobody
    /// then, and the second one, which waited for them, brings them itself.
    Leaves,
    /// Their texts have the same first pages alone. Whether each brings these for itself or the
    /// second one finds them behind the first one's copies hangs on what of the two was copied
    /// before it had to leave the card; both go on after the shared pages at the least, and their
    /// steps read their own bytes.
    OneBeginning,
}

/// **Which ends first on the card, a copy or a step launched behind it.** Where the copies have a
/// queue of their own both can be, and each load has to hold in both. On the steps' queue it is
/// always the copy. The host hears the oldest record first in either order, so where the step ends
/// first its tokens wait for the copy: right, and late.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum First {
    Steps,
    Copies,
}

impl First {
    /// The word after [`OPTION`].
    fn word(self) -> &'static str {
        if self == First::Steps {
            SLOW
        } else {
            COPIES_FIRST
        }
    }

    /// The order was met in the run that wrote `written`, so that a load which never met it is not
    /// taken for one that held in it. `own`: the copies have a queue of their own.
    fn met(self, written: &str, own: bool) -> Result<(), Error> {
        let of = |end: &str| {
            written
                .lines()
                .filter(|l| l.starts_with(ORDER) && l.split(' ').nth(2) == Some(end))
                .count()
        };
        let (steps, copies) = (of(STEPS), of(COPIES));
        println!(
            "{self:?} first: {steps} copies ended behind a later step, {copies} before one, a queue of their own: {own}"
        );
        let right = match (own, self) {
            (true, First::Steps) => steps > 0,
            (_, First::Copies) => copies > 0,
            (false, First::Steps) => steps == 0,
        };
        right.then_some(()).ok_or_else(|| {
            Error::other(format!("{self:?} first was not met: {steps} and {copies}"))
        })
    }
}

/// See [`Two`].
pub fn two_come_back(two: Two) -> Result<(), Error> {
    two_come_back_in(two, First::Steps)
}

/// The same with the two ends in this order.
pub fn two_come_back_in(two: Two, order: First) -> Result<(), Error> {
    const OTHERS: u64 = 7;
    let leaves = two == Two::Leaves;
    let more = stores(8);
    let args: Vec<&str> = [OPTION, order.word()]
        .into_iter()
        .chain(more.iter().map(String::as_str))
        .collect();
    let said = |mut text: Vec<u64>| {
        let told = crate::sampler::tokens(&text, ANSWER);
        text.extend(told);
        text.iter()
            .filter_map(|w| i32::try_from(*w).ok())
            .collect::<Vec<i32>>()
    };
    let first: Vec<Vec<u64>> = match two {
        Two::OneBeginning => [430, 440]
            .map(|i| [own(400, 4 * PAGE), own(i, 100)].concat())
            .into(),
        _ => vec![own(400, 300)],
    };
    // Both go on from the end of a first question, each with tokens of its own after it.
    let both: Vec<Vec<u64>> = [410, 420]
        .iter()
        .zip(first.iter().cycle())
        .map(|(i, f)| [f.clone(), own(*i, 60)].concat())
        .collect();
    let others: Vec<Vec<u64>> = (0..OTHERS).map(|i| own(i, 520 + i)).collect();
    let asks = &|at: &str, i: usize, p: &[u64]| -> Result<(), Error> {
        if leaves && i == 0 {
            return asked_and_left(at, p, 40);
        }
        // The other one comes while the first one's pages are on their way.
        std::thread::sleep(Duration::from_millis(if leaves { 15 } else { 0 }));
        answered(at, p, ANSWER).map(|_| ())
    };
    let (written, counts, code) = served(&args, &|at| {
        for one in first.iter().chain(&others) {
            answered(at, one, ANSWER)?;
        }
        std::thread::scope(|s| {
            let sent: Vec<_> = both
                .iter()
                .enumerate()
                .map(|(i, p)| s.spawn(move || asks(at, i, p)))
                .collect();
            sent.into_iter()
                .try_for_each(|t| t.join().map_err(|_| Error::other("a client panicked"))?)
        })
    })?;
    let texts: Vec<Vec<i32>> = others
        .iter()
        .chain(&both)
        .chain(&first)
        .cloned()
        .map(said)
        .collect();
    let showed = judge(&written, &texts).map_err(Error::other)?;
    order.met(&written, OWN_QUEUE)?;
    let kept: Vec<u64> = questions(&written, leaves)?
        .iter()
        .filter(|q| both.iter().any(|p| p.len() as u64 == q.tokens))
        .map(|q| q.kept)
        .collect();
    let back = count(&counts, "cache_pages_from_host").map(|n| n as u64);
    println!("two chats, {two:?}: behind {kept:?} tokens; {back:?} pages came back; {showed:?}; {counts}");
    let pages = first[0].len() as u64 / PAGE;
    if two == Two::OneBeginning {
        let shared = 4 * PAGE;
        if kept.len() != 2
            || kept.iter().any(|k| *k < shared)
            || back.is_none_or(|n| n < shared / PAGE)
        {
            return Err(Error::other(format!(
                "both were to go on behind the {shared} tokens that they share, from the host's memory: {back:?} pages, behind {kept:?} tokens"
            )));
        }
        assert_eq!(code, Some(0), "{counts}");
        return Ok(());
    }
    // Both texts have one length: of one that left nothing ran.
    let (asked, times) = if two == Two::OneText { (2, 1) } else { (1, 2) };
    if kept != vec![pages * PAGE; asked] || back != Some(times * pages) {
        return Err(Error::other(format!(
            "{pages} pages were to come back {times} times, for {asked} who stayed: {back:?}, behind {kept:?} tokens"
        )));
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}

/// **A fault at the first token leaves nothing**: neither the pages nor the state of that record
/// are found after it. Whoever began there while the record ran, or came in the same moment, ends
/// in a fault of his own or began anew: nobody has a token from there. Control: the same tokens
/// once more behind a good first token are found.
pub fn a_broken_first_token_leaves_nothing() -> Result<(), Error> {
    const TOKENS: u64 = 200;
    let (written, counts, code) = served(&[], &|at| {
        for round in 0..4 {
            let prompt = own(round, TOKENS);
            let longer = |more: u64| -> Vec<u64> {
                prompt
                    .iter()
                    .copied()
                    .chain(own(round + 50, more))
                    .collect()
            };
            let broken = ask(at, &body(&prompt, 5, BREAKS))?;
            if broken.contains("token_ids\":[") && !broken.contains("token_ids\":[]") {
                return Err(Error::other(format!("the broken token was told: {broken}")));
            }
            answered(at, &longer(10 + round), 3)?;
            answered(at, &longer(20 + round), 3)?;
        }
        // And with others beside it, which come while the broken record runs.
        for round in 4..8 {
            let prompt = own(round, TOKENS);
            std::thread::scope(|s| {
                let first = s.spawn(|| ask(at, &body(&prompt, 5, BREAKS)));
                std::thread::sleep(Duration::from_micros(900 * (round - 3)));
                let beside: Vec<u64> = prompt
                    .iter()
                    .copied()
                    .chain(own(round + 50, 30 + round))
                    .collect();
                let second = ask(at, &body(&beside, 3, 3));
                println!(
                    "beside a broken record: {} bytes, {}",
                    first.join().map_or(0, |a| a.map_or(0, |a| a.len())),
                    if second.is_ok_and(|a| a.contains("token_ids")) {
                        "an answer"
                    } else {
                        "a fault"
                    }
                );
            });
        }
        Ok(())
    })?;
    let each = questions(&written, true)?;
    let kept = |tokens: u64| each.iter().find(|q| q.tokens == tokens).map(|q| q.kept);
    for round in 0..4 {
        let (after, control) = (kept(TOKENS + 10 + round), kept(TOKENS + 20 + round));
        println!("round {round}: behind the fault {after:?} tokens were found, behind a good token {control:?}");
        if after != Some(0) {
            return Err(Error::other(format!(
                "behind a fault at the first token {after:?} tokens of it were found"
            )));
        }
        if control.is_none_or(|k| k == 0) {
            return Err(Error::other(format!(
                "control: behind a good first token nothing was found: {counts}"
            )));
        }
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}

/// **Each chat goes on, though every place of a state is taken**: many more chats than there are
/// places, one after the other, and each one's second question goes on from the state that its
/// first one left. A server that counts its places before it makes any leaves a stop without a
/// state.
pub fn all_places_are_taken() -> Result<(), Error> {
    const CHATS: u64 = 240;
    const AT_ONCE: u64 = 4;
    let (written, counts, code) = served(&[], &|at| {
        let line = |first: u64| -> Result<(), Error> {
            for i in (first..CHATS).step_by(AT_ONCE as usize) {
                let mut prompt = own(i, 70 + i);
                prompt.extend(answered(at, &prompt, 2)?);
                prompt.extend(own(i + 1, 300));
                answered(at, &prompt, 2)?;
            }
            Ok(())
        };
        std::thread::scope(|s| {
            let all: Vec<_> = (0..AT_ONCE).map(|k| s.spawn(move || line(k))).collect();
            all.into_iter()
                .try_for_each(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
        })
    })?;
    let each = questions(&written, false)?;
    let lost: Vec<u64> = each
        .iter()
        .filter(|q| q.tokens >= 372 && q.kept == 0)
        .map(|q| q.tokens - 372)
        .collect();
    println!(
        "{} questions of {CHATS} chats; {} chats lost their state; {counts}",
        each.len(),
        lost.len()
    );
    // A first question of 240 chats has 309 tokens at most, so each longer one is a second one.
    if !lost.is_empty() || count(&counts, "states_not_kept") != Some(0) {
        return Err(Error::other(format!(
            "no promise: the chats {lost:?} stopped and found no state of theirs: {counts}"
        )));
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}
