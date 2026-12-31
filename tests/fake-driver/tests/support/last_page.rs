//! **A chat that grew since its copy went loses nothing when its pages have to leave the card**
//! ([`what_it_said_since_its_copy_stays`]). A page that lies in the host's memory too leaves the
//! card from its text's end on, so one page without a copy there keeps all before it on the card,
//! though by their number they are room.
//!
//! What it shows: behind how many tokens a question begins. What it does not: that a page has the
//! right bytes, since the pretend card computes nothing.
use crate::chats_again::{answered, count, questions};
use crate::own_server::{command, listening};
use crate::sampler::tokens;
use std::io::Error;

/// The tokens that each question asks for. Every question ends five tokens behind a whole page, so
/// its answer fills none.
const ANSWER: u64 = 3;
const REST: u64 = 5;

/// `n` tokens that begin no other text.
fn own(i: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + (i * 37 + k * 5 + k * k * (i + 1)) % 800)
        .collect()
}

/// Chat A asks with 20 pages of `page` tokens, and B with as many: then the card's 48 are short,
/// and A gets its copy. A asks again and says `grows` pages more: by the number of pages with a
/// copy there is room, so these get none. C needs 30 pages. A's third question begins after all
/// that A had said.
pub fn what_it_said_since_its_copy_stays(page: u64, grows: u64) -> Result<(), Error> {
    let ask = |mut text: Vec<u64>, i: u64, pages: u64| {
        let said = text.len() as u64;
        text.extend(own(i, pages * page + REST - said % page));
        text
    };
    let heard = |text: &Vec<u64>| [text.clone(), tokens(text, ANSWER)].concat();
    let a1 = ask(vec![], 1, 20);
    let a2 = ask(heard(&a1), 2, grows);
    let a3 = ask(heard(&a2), 3, 1);
    let all = [
        a1,
        ask(vec![], 4, 20),
        a2.clone(),
        ask(vec![], 5, 30),
        a3.clone(),
    ];
    let running = listening(command(&["--pages", "48", "--host-cache-pages", "512"])?)?;
    let answers: Vec<Result<_, Error>> = all
        .iter()
        .map(|text| answered(&running.at, text, ANSWER))
        .collect();
    let (said, code, written) = running.ended()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    let found: Vec<(u64, u64)> = questions(&written, false)?
        .into_iter()
        .map(|q| (q.tokens, q.kept))
        .collect();
    let transfers = ["cache_pages_to_host", "cache_pages_from_host"]
        .map(|name| count(counts, name).unwrap_or(0));
    let could = a2.len() as u64 / page * page;
    println!("A grows by {grows} pages of {page} tokens: (tokens, found) {found:?}, {transfers:?} pages there and back; the last one could begin behind {could}; {counts}");
    if answers.iter().any(Result::is_err) || code != Some(0) {
        return Err(Error::other(format!(
            "not all were answered, exit code {code:?}: {answers:?}"
        )));
    }
    if transfers.contains(&0) {
        return Err(Error::other(
            "no page went there and came back: this load says nothing",
        ));
    }
    match found.iter().find(|q| q.0 == a3.len() as u64) {
        Some((_, kept)) if *kept == could => Ok(()),
        kept => Err(Error::other(format!(
            "A began behind {kept:?} tokens, not behind {could}"
        ))),
    }
}

/// **After an answer that ended inside a step with guesses the next question begins one page early
/// at the most.** What a request that is over kept of its last step is not told to its pages, so a
/// page that this step filled does not go into the cache, and the next question reads it again. One
/// request after the other: first an answer that all later ones repeat, place by place, so guesses
/// out of it are taken several at a time. Then chats whose answers end at each place of a page,
/// twice, and each asks once more.
#[allow(
    dead_code,
    reason = "for a server that takes guesses out of other answers"
)]
pub fn at_most_one_page_is_read_again(page: u64) -> Result<(), Error> {
    let running = listening(command(&[])?)?;
    let long = 4 * page;
    let mut wrong: Vec<String> = vec![];
    let mut heard = |text: &[u64], says: u64| {
        if let Err(e) = answered(&running.at, text, says) {
            wrong.push(cut(&e.to_string()));
        }
    };
    heard(&own(300, 8 * page + REST), long);
    let mut could = vec![];
    for says in page + 1..=3 * page {
        let mut text = own(300 + says, 8 * page + REST);
        heard(&text, says);
        text.extend(tokens(&text, says));
        could.push((text.len() as u64 - 1) / page * page);
        text.extend(own(400 + says, page));
        heard(&text, 1);
    }
    let (said, code, written) = running.ended()?;
    let all = questions(&written, true)?;
    let later: Vec<u64> = all.iter().skip(2).step_by(2).map(|q| q.kept).collect();
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    let taken = count(counts, "draft_tokens_accepted").unwrap_or(0);
    let again = later.iter().zip(&could).filter(|(k, c)| k < c).count();
    let less: Vec<(u64, u64)> = later
        .iter()
        .copied()
        .zip(could.iter().copied())
        .filter(|(kept, could)| kept + page < *could)
        .collect();
    println!(
        "{} later questions, {} began over a page too early (from, could): {less:?}; {again} read a page again; {taken} guesses taken",
        later.len(),
        less.len()
    );
    if taken < 2 * could.len() {
        return Err(Error::other(format!(
            "{taken} guesses were taken: this load says nothing"
        )));
    }
    if !wrong.is_empty() || code != Some(0) || later.len() != could.len() || !less.is_empty() {
        return Err(Error::other(format!(
            "exit code {code:?}, not answered {wrong:?}, {} later questions of {}, began over a page too early {less:?}",
            later.len(),
            could.len()
        )));
    }
    Ok(())
}

/// The chats of a ring, how many ask at once, and how often each asks.
const CHATS: u64 = 32;
const AT_ONCE: usize = 8;
const ROUNDS: usize = 3;

/// **Chats that all wait for each other's room are all served, and none reads a token twice.** 32
/// texts of eight pages and more, 1.8 times what the card has and places for all in the host's
/// memory; nobody asks his next question before all have had their last one, so whoever comes is
/// the one that left the card longest ago, and each of the eight waits for room that only another
/// one's copy can give. `says`: the tokens of the answers of each round. `recurrent_states`: the
/// model keeps one, and a question goes on from the end of the prompt before, not of the answer.
pub fn a_ring_of_chats_is_served(
    page: u64,
    says: [u64; ROUNDS],
    recurrent_states: bool,
    words: &[&str],
) -> Result<(), Error> {
    // What each chat asks in each round.
    let mut asked: Vec<Vec<Vec<u64>>> = vec![];
    for chat in 0..CHATS {
        let mut text = own(100 + chat, 8 * page + REST);
        let mut all = vec![];
        for round in 0..ROUNDS {
            all.push(text.clone());
            text.extend(tokens(&text, says[round]));
            let more = page + REST + page - text.len() as u64 % page;
            text.extend(own(200 + chat * 3 + round as u64, more));
        }
        asked.push(all);
    }
    let pages = asked
        .iter()
        .map(|all| all[0].len() as u64 / page)
        .sum::<u64>()
        * 5
        / 9;
    let card = pages.to_string();
    let mut c = command(&[&["--pages", &card, "--host-cache-pages", "1024"], words].concat())?;
    c.env("CORAL_HOST_STEP_US", "1000");
    let running = listening(c)?;
    let begun = std::time::Instant::now();
    let mut lost = vec![];
    for round in 0..ROUNDS {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let wrong = std::sync::Mutex::new(vec![]);
        std::thread::scope(|s| {
            for _ in 0..AT_ONCE {
                s.spawn(|| {
                    while let Some(all) =
                        asked.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        if let Err(e) = answered(&running.at, &all[round], says[round]) {
                            wrong
                                .lock()
                                .expect("the list")
                                .push(format!("round {round}: {}", cut(&e.to_string())));
                        }
                    }
                });
            }
        });
        lost.extend(wrong.into_inner().expect("the list"));
    }
    let took = begun.elapsed().as_secs_f32();
    let (said, code, written) = running.ended()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    let of = |name: &str| count(counts, name).unwrap_or(0);
    // All texts of a round are equally long, and the next question holds all of this one.
    let mut again = vec![];
    for round in 1..ROUNDS {
        let (before, now) = (
            asked[0][round - 1].len() as u64,
            asked[0][round].len() as u64,
        );
        let could = (before + if recurrent_states { 0 } else { says[round - 1] } - 1) / page * page;
        let found: Vec<u64> = questions(&written, true)?
            .iter()
            .filter(|q| q.tokens == now)
            .map(|q| q.kept)
            .collect();
        let less: Vec<u64> = found.iter().copied().filter(|k| *k < could).collect();
        println!(
            "  round {round}: {} questions of {now} tokens, {} began before token {could}: {less:?}",
            found.len(),
            less.len()
        );
        again.extend(less);
    }
    let transfers = ["cache_pages_to_host", "cache_pages_from_host"].map(of);
    let unserved = of("requests_unserved");
    println!("a ring on {card} pages of {page} tokens, {says:?} said: {} not answered, {unserved} unserved, {} began too early, {transfers:?} pages there and back, {took:.1} s, exit code {code:?}; {counts}", lost.len(), again.len());
    if transfers.contains(&0) {
        return Err(Error::other(
            "no page went there and came back: this load says nothing",
        ));
    }
    if !lost.is_empty() || unserved > 0 || !again.is_empty() || code != Some(0) {
        return Err(Error::other(format!(
            "not answered {lost:?}, unserved {unserved}, began too early {again:?}"
        )));
    }
    Ok(())
}

/// The first tokens of a line.
fn cut(line: &str) -> String {
    line.chars().take(120).collect()
}
