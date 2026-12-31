//! **Chats that begin with the same tokens, one question at a time**: one grows long, others begin
//! like it, and each comes back ([`later_chats_find_their_own`], the same for every served target).
//! Behind an attention window (Gemma 3) the shared part's pages leave the store of the window, and
//! a newcomer finds nothing: he may pay that once, and the long chat once, and nobody more.
//!
//! **A load says something of that store only once it has filled it**, and the store has the pages
//! of 32 request slots beside the kept ones, some 37,000 tokens at the least: after four other
//! chats of 3,000 tokens it is half empty, and every question finds its own, with the fault there.
//! So each script of a window asks that the shared pages have gone (`Nothing`), and is red if they
//! have not.
//!
//! Asked of each question, by the server's own record log: how many of its tokens were found,
//! against the whole pages that its own chat had taken in before, or those that all share. A script
//! says what each has to find.
//!
//! Two scripts ask several at once, on GPUs whose steps take time: chats that come while the first
//! one's beginning is read ([`concurrent_requests_share_a_prefix`]), and 32 short questions to a
//! server that has just started ([`a_cold_start`]).
//!
//! What it does not show: that a found page is the right one (`chats_again.rs` says why), and what
//! a real card does.
use crate::chats_again::{answered, count, questions};
use crate::own_server::{command, listening};
use std::collections::BTreeMap;
use std::io::Error;
use std::time::Duration;

/// The tokens that each question asks for.
const ANSWER: u64 = 3;
/// The long chat, and the first one that begins like it.
const A: u64 = 0;
const B: u64 = 1;
/// From here on: chats that begin like nobody.
const OTHERS: u64 = 100;

/// What one question has to find.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Finds {
    /// All whole pages that its own chat had taken in.
    Own,
    /// Those of the shared part at least.
    Shared,
    /// Nothing: else what the script is about did not come to be, and it says nothing.
    Nothing,
    /// Whatever there is.
    Any,
}
use Finds::{Any, Nothing, Own, Shared};

/// One question: whose it is, how many tokens he says in it, after the shared ones if it is his
/// first, and what it finds.
type Ask = (u64, u64, Finds);

/// A server, and how its chats begin.
#[derive(Clone, Copy)]
pub struct Alike<'a> {
    pub args: &'a [&'a str],
    /// The tokens that all begin with.
    pub shared: u64,
    /// A model that keeps states goes on from the last whole page of a question, others from that
    /// of the answer.
    pub recurrent_states: bool,
}

/// The tokens that chat `who` says itself, from its token `from` on. No two chats have the same
/// first one.
fn says(who: u64, from: u64, n: u64) -> impl Iterator<Item = u64> {
    (from..from + n).map(move |k| 1 + (who * 37 + 11 + k * 5 + k * k * (who % 7 + 1)) % 800)
}

fn name(who: u64) -> String {
    match who {
        A => "A".into(),
        B => "B".into(),
        OTHERS.. => format!("other {}", who - OTHERS),
        _ => format!("newcomer {who}"),
    }
}

/// `n` chats that begin like nobody, from the `from`-th on, each with one question of `tokens`
/// tokens.
fn others(from: u64, n: u64, tokens: u64) -> impl Iterator<Item = Ask> {
    (from..from + n).map(move |i| (OTHERS + i, tokens, Any))
}

/// Each of `asks` after the answer to the one before, and what each found.
fn holds(what: &str, of: Alike<'_>, asks: &[Ask]) -> Result<(), Error> {
    let running = listening(command(of.args)?)?;
    let page = running.said.iter().find_map(|l| {
        l.split_once(" pages of ")?
            .1
            .strip_suffix(" rows")?
            .parse()
            .ok()
    });
    let page: u64 = page.ok_or(Error::other("the server does not say how long a page is"))?;
    let alike: Vec<u64> = (0..of.shared)
        .map(|k| 1 + (k * 7 + k / 100) % 800)
        .collect();
    // Of each chat: its text, the whole pages that it had taken in, and its questions so far.
    let mut chats = BTreeMap::<u64, (Vec<u64>, u64, usize)>::new();
    let mut expected = vec![];
    let answers: Result<(), Error> = asks.iter().try_for_each(|&(who, tokens, finds)| {
        let first = if who < OTHERS { alike.clone() } else { vec![] };
        let (text, own, nth) = chats.entry(who).or_insert((first, 0, 0));
        text.extend(says(who, text.len() as u64, tokens));
        *nth += 1;
        let asked = text.len() as u64;
        expected.push((who, *nth, asked, *own, finds));
        text.extend(answered(&running.at, text, ANSWER)?);
        // The last token of an answer was never taken in, and a question runs its own last token.
        *own = if of.recurrent_states {
            asked - 1
        } else {
            asked + ANSWER - 1
        } / page
            * page;
        Ok(())
    });
    let (said, code, written) = running.ended()?;
    answers?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    let found = questions(&written, false)?;
    if code != Some(0) || found.len() != asks.len() || count(counts, "records_refused") != Some(0) {
        return Err(Error::other(format!(
            "{code:?}, {} of {} questions: {counts}",
            found.len(),
            asks.len()
        )));
    }
    println!("{what}, {:?}, {} tokens shared, pages of {page}: each question, its tokens, those found, those that its chat had taken in", of.args, of.shared);
    let mut wrong = vec![];
    for (&(who, nth, tokens, own, finds), q) in expected.iter().zip(&found) {
        assert_eq!(tokens, q.tokens, "the questions come one by one");
        let right = match finds {
            Own => q.kept >= own,
            Shared => q.kept >= of.shared / page * page,
            Nothing => q.kept == 0,
            Any => true,
        };
        let line = format!("{} {nth}: {tokens} {} {own}", name(who), q.kept);
        println!(
            "   {line}{}",
            if right {
                String::new()
            } else {
                format!("  <- has to find: {finds:?}")
            }
        );
        if !right {
            wrong.push(format!("{line} ({finds:?})"));
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(Error::other(format!(
            "{} of {} questions did not find what they have to: {}",
            wrong.len(),
            asks.len(),
            wrong.join("; ")
        )))
    }
}

/// How many tokens of others fill the store with a sliding window, whose pages are those of 32
/// request slots and the kept ones: four chats of so many. A text's pages behind its own window go
/// first, so the ends of the others' texts stay.
const FILLS: (u64, u64) = (4, 10_000);

/// **A chat that begins like a long one finds its own tokens again from its second question on**,
/// whatever happened to the pages that both share. A grows, `between` (chats, tokens) come and go,
/// and two begin like A. The same for each served target, with its own stores. `gone`: the first of
/// them finds nothing, as the shared part's pages left the store of a window.
pub fn later_chats_find_their_own(
    of: Alike<'_>,
    between: (u64, u64),
    gone: bool,
) -> Result<(), Error> {
    let mut asks = vec![(A, 3_000, Any), (A, 40, Own)];
    asks.extend(others(0, between.0, between.1));
    asks.extend([
        (B, 90, if gone { Nothing } else { Any }),
        (B, 40, Own),
        (B, 40, Own),
    ]);
    asks.extend([(2, 70, Any), (2, 40, Own), (B, 40, Own)]);
    holds("later chats", of, &asks)
}

/// **Two chats after one beginning do not put each other out.** B begins when the shared pages have
/// gone, and pays. Others come and go, and A pays once, from the shared part's end on. From then on
/// both find all of theirs, whoever asks last.
pub fn both_find_their_whole_text(of: Alike<'_>, long_one_last: bool) -> Result<(), Error> {
    let mut asks = vec![(A, 3_000, Any), (A, 40, Own)];
    asks.extend(others(0, FILLS.0, FILLS.1));
    asks.push((B, 90, Nothing));
    asks.extend(others(FILLS.0, FILLS.0, FILLS.1));
    let round = |a: Finds| {
        if long_one_last {
            [(B, 40, Own), (A, 40, a)]
        } else {
            [(A, 40, a), (B, 40, Own)]
        }
    };
    asks.extend([round(Shared), round(Own), round(Own)].concat());
    holds("two in turn", of, &asks)
}

/// **Of ten who begin like one long chat the first pays, the long one once, and nobody else**
/// anything beyond the part that all share.
pub fn ten_begin_like_one(of: Alike<'_>) -> Result<(), Error> {
    let mut asks = vec![(A, 3_000, Any), (A, 40, Own)];
    asks.extend(others(0, FILLS.0, FILLS.1));
    asks.push((B, 90, Nothing));
    asks.extend((2..=10).map(|who| (who, 60 + 7 * who, Shared)));
    asks.extend([(A, 40, Shared), (A, 40, Own)]);
    asks.extend((B..=10).map(|who| (who, 40, Own)));
    holds("ten newcomers", of, &asks)
}

/// **When the shared pages go a second time, one round is lost, and then all is found again.** So
/// many others with a whole window each come after A and B that no older page stays.
pub fn a_full_store_mends_itself(of: Alike<'_>) -> Result<(), Error> {
    let mut asks = vec![(A, 3_000, Any), (A, 40, Own)];
    asks.extend(others(0, FILLS.0, FILLS.1));
    asks.extend([
        (B, 90, Nothing),
        (A, 40, Shared),
        (B, 40, Own),
        (A, 40, Own),
    ]);
    asks.extend(others(FILLS.0, 40, 1_100));
    asks.extend([
        (B, 40, Nothing),
        (A, 40, Any),
        (B, 40, Own),
        (A, 40, Own),
        (B, 40, Own),
    ]);
    holds("a full store", of, &asks)
}

/// How long a step takes in [`concurrent_requests_share_a_prefix`], in microseconds: the long
/// beginning is read for more than a second, and the other chats come meanwhile.
const LONG_STEP_US: &str = "400000";

/// **Chats that come together after one long beginning read it once**: A and B begin alike, a
/// stranger of 8,000 tokens comes between them if `stranger`, each 200 ms after the one before. So
/// the second comes while the first one's prompt is read, long before the pages of the beginning
/// are in the cache, and has to find all of them.
pub fn concurrent_requests_share_a_prefix(of: Alike<'_>, stranger: bool) -> Result<(), Error> {
    let mut server = command(of.args)?;
    server.env("CORAL_HOST_STEP_US", LONG_STEP_US);
    let running = listening(server)?;
    let page = running.said.iter().find_map(|l| {
        l.split_once(" pages of ")?
            .1
            .strip_suffix(" rows")?
            .parse()
            .ok()
    });
    let page: u64 = page.ok_or(Error::other("the server does not say how long a page is"))?;
    let alike = (0..of.shared).map(|k| 1 + (k * 7 + k / 100) % 800);
    let chat = |who: u64, n: u64| {
        alike
            .clone()
            .chain(says(who, of.shared, n))
            .collect::<Vec<u64>>()
    };
    let mut texts = vec![chat(A, 90), chat(B, 60)];
    if stranger {
        texts.insert(1, says(OTHERS, 0, 8_000).collect());
    }
    let at = &running.at;
    let answers = std::thread::scope(|s| {
        let mut sent = vec![];
        for text in &texts {
            sent.push(s.spawn(move || answered(at, text, ANSWER)));
            std::thread::sleep(Duration::from_millis(200));
        }
        sent.into_iter()
            .try_for_each(|t| t.join().map_err(|_| Error::other("a panic"))?.map(drop))
    });
    let (said, code, written) = running.ended()?;
    answers?;
    let found: Vec<(u64, u64, usize)> = questions(&written, false)?
        .iter()
        .map(|q| (q.tokens, q.kept, q.steps))
        .collect();
    println!("together, {:?}, {} tokens shared: of each question its tokens, those found, the steps to its first token: {found:?}", of.args, of.shared);
    // On a busy machine B may be taken in before A: whichever comes first reads the beginning, the
    // other finds it.
    let whole = of.shared / page * page;
    let kept = |n: u64| {
        found
            .iter()
            .filter(|q| q.0 == of.shared + n)
            .map(|q| q.1)
            .collect::<Vec<u64>>()
    };
    match (&kept(90)[..], &kept(60)[..]) {
        (&[a], &[b]) if code == Some(0) && (a >= whole) != (b >= whole) => Ok(()),
        _ => Err(Error::other(format!(
            "{code:?}: the common beginning was not read exactly once: {found:?}; {said:?}"
        ))),
    }
}

/// **On a server that has just started, 32 short questions that begin with one page alike and are
/// asked at once all have their first token within `most` steps**: those that wait until the first
/// one has read that page lose no more.
pub fn a_cold_start(of: Alike<'_>, most: usize) -> Result<(), Error> {
    let mut server = command(of.args)?;
    server.env("CORAL_HOST_STEP_US", LONG_STEP_US);
    let running = listening(server)?;
    let at = &running.at;
    let ask = &|who: u64| {
        let text: Vec<u64> = (0..of.shared)
            .map(|k| 1 + k * 7 % 800)
            .chain(says(who, of.shared, 40))
            .collect();
        answered(at, &text, ANSWER).map(drop)
    };
    let answers = std::thread::scope(|s| {
        let sent: Vec<_> = (0..32).map(|who| s.spawn(move || ask(who))).collect();
        sent.into_iter()
            .try_for_each(|t| t.join().map_err(|_| Error::other("a panic"))?)
    });
    let (_, code, written) = running.ended()?;
    answers?;
    let each: Vec<(usize, u64)> = questions(&written, false)?
        .iter()
        .map(|q| (q.came + q.steps, q.kept))
        .collect();
    println!("cold start, {:?}: of each question the step of its first token, and the tokens found: {each:?}", of.args);
    let last = each.iter().map(|q| q.0).max();
    if code == Some(0) && each.len() == 32 && last.is_some_and(|last| last <= most) {
        Ok(())
    } else {
        Err(Error::other(format!(
            "{code:?}: the last of {} questions has its first token in step {last:?}",
            each.len()
        )))
    }
}
