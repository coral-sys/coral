//! **Draft tokens behind a chat that came back from the host's memory** (`far`), in a server with a
//! draft model of its own: the chats of `chats_again.rs`, on a card that holds a part of them only,
//! so a chat that rests goes to the host's memory and comes back to pages that others wrote over.
//! The network keeps rows of its own in each page, and nothing that a client reads shows whose they
//! are: the model judges each draft token. So what is asked here is **how many draft tokens stay**.
//! The network's body reads its rows (`states_followed.rs`): where one is not its own chat's, that
//! request's draft tokens are wrong ones.
//!
//! **The network's rows do not follow their page**: so the copies have a queue of their own, and
//! each pass leaves out the rows before the first one that is the chat's own (`first_row`). So no
//! draft token is lost behind any chat, and with [`EVERY_ROW`] planted, a network that looks at all
//! of them, some are.
//!
//! What it shows: that, and that each client has the right tokens whatever rows the network reads.
//! What it does not: how many draft tokens a real network gets right, with its own rows or with
//! another chat's.
use crate::chats_again::{
    answered, body, count, over_four, questions, rows_of_answers, went, ALIKE_AT_ONCE,
    SAYS_ITS_ANSWERS,
};
use crate::kept_places::{EARLY, EVERY_ROW, LATE, NONE, NO_OLDER_ROW, OPTION, ROWS, SLOW};
use crate::own_server::{command, listening};
use crate::sampler::{said_right, tokens, HOW, KINDS, NOBODYS};
use crate::states_followed::{by_store, keeps, looked_at, texts, STATES};
use crate::WITH_TEXT;
use coral_kernel_h100::pools::STATES_241;
use std::cell::RefCell;
use std::io::{Error, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const CLIENTS: u64 = 8;
/// A card for a part of the chats, and each text goes as it rests: the numbers of
/// `kept_transfers.rs` for so many chats.
const SMALL: [&str; 6] = [
    "--pages",
    "40",
    "--host-cache-pages",
    "512",
    "--offload-free-divisor",
    "0",
];
/// The server's own counts of what went and what came.
const TRANSFERS: [&str; 4] = [
    "cache_pages_to_host",
    "cache_pages_from_host",
    "cache_states_to_host",
    "cache_states_from_host",
];

/// The names of what can be wrong.
pub const NO_TRANSFER: &str = "no chat went out to the host's memory and came back";
pub const REFUSED: &str = "a pass of the network was refused";
pub const FEWER: &str = "draft tokens were lost behind a chat that came back";
pub const NOT_FROM: &str = "a pass did not begin at the first row that is the chat's own";
pub const FOUR_ROWS: &str = "no step had more than four rows of a request";

/// What a run did with its draft tokens.
#[derive(Debug, Default)]
struct Drafts {
    /// Those that a record tried, and those that stayed, by the server's record log and by how many
    /// tokens the clients asked for.
    tried: u64,
    stayed: u64,
    /// The looks of the network after a page that a copy brought back, and those of them that found
    /// their own rows alone.
    came: usize,
    came_right: usize,
    /// Those of the looks after such a page that left out some rows.
    hid: usize,
    /// The looks that did not begin at the first row that is the chat's own: row 0 where no page
    /// came back, else the end of the last one that did.
    elsewhere: usize,
    /// Of the others those that read no older row at all, though the chat had some. A request that
    /// is over has given its slot back when its last pass goes, so the engine names it none: once a
    /// question at the most.
    none_read: usize,
    questions: usize,
    /// The other looks after an older row, and the right ones.
    near: usize,
    near_right: usize,
    /// How often a chat had older rows and no pass behind the step read any: behind steps whose
    /// first pass only keeps, and behind the others. With the looks these are all the parts that
    /// such chats had in steps with a pass.
    only_kept: usize,
    unread: usize,
    /// The rows of an answer in one step that were more than four.
    over_four: usize,
}

/// The draft tokens of a run that wrote `written`, whose clients asked for `asked` tokens in all.
/// `None`: some were gone before they had theirs, so nobody can count what stayed.
fn drafts(written: &str, asked: Option<u64>) -> Result<Drafts, Error> {
    let not = |line: &str| Error::other(format!("not a line that is known: {line}"));
    let mut g = Drafts::default();
    let (mut rows, mut questions) = (0, 0);
    for line in written.lines() {
        if line.starts_with("REQ ") {
            questions += 1;
        } else if line.starts_with("REC ") {
            for row in line.split(' ').skip(3) {
                let [_, input, steps] = row.split(':').collect::<Vec<_>>()[..] else {
                    return Err(not(line));
                };
                if input.parse::<u64>().is_err() {
                    rows += 1;
                    g.tried += steps.parse::<u64>().map_err(|_| not(line))? - 1;
                }
            }
        } else if let Some(said) = line
            .strip_prefix(keeps::UNREAD)
            .and_then(|l| l.strip_prefix(' '))
        {
            let (rows, chats) = said.split_once(' ').ok_or_else(|| not(line))?;
            let [rows, chats] = [rows, chats].map(str::parse::<usize>);
            *(if rows.map_err(|_| not(line))? > keeps::FEW_ROWS {
                &mut g.only_kept
            } else {
                &mut g.unread
            }) += chats.map_err(|_| not(line))?;
        } else if let Some(look) = line.strip_prefix("DRAFTS ") {
            let [_, old, came, right, from, own_from] = look.split(' ').collect::<Vec<_>>()[..]
            else {
                return Err(not(line));
            };
            if old != "0" {
                let (all, own) = if came == "1" {
                    (&mut g.came, &mut g.came_right)
                } else {
                    (&mut g.near, &mut g.near_right)
                };
                *all += 1;
                *own += usize::from(right == "1");
                g.hid += usize::from(came == "1" && from != "0");
                if from != own_from {
                    if from != old && g.elsewhere < 6 {
                        println!("elsewhere: {line}: it begins at {from}, and its own are from {own_from} on, of {old}");
                    }
                    *(if from == old {
                        &mut g.none_read
                    } else {
                        &mut g.elsewhere
                    }) += 1;
                }
            }
        }
    }
    g.questions = questions as usize;
    // The end of a prompt gives a question's first token; each later row gives one and its draft
    // tokens that stay.
    g.stayed = match asked {
        Some(asked) => asked
            .checked_sub(questions + rows)
            .ok_or_else(|| Error::other("more rows than tokens"))?,
        None => g.tried,
    };
    Ok(g)
}

/// The server with the card's fault `fault`, or `NONE`, and all draft tokens right that are made
/// from a request's own rows.
fn run(fault: &str) -> Result<Drafts, Error> {
    ran(fault, &[])
}

/// The same with the program's words `more`.
fn ran(fault: &str, more: &[&str]) -> Result<Drafts, Error> {
    let args = [&[OPTION, fault, HOW, KINDS[0]][..], &SMALL, more].concat();
    let seen = RefCell::new(Ok(Drafts::default()));
    let served = went(ALIKE_AT_ONCE, &args, CLIENTS, &|written, counts| {
        *seen.borrow_mut() = looked(fault, written, counts);
        Ok(())
    });
    match seen.into_inner() {
        // Without a transfer nothing else says anything.
        Err(why) if why.to_string().starts_with(NO_TRANSFER) => Err(why),
        // Then the tokens of every client, whatever became of the draft tokens.
        look => served.and(look),
    }
}

/// What the server wrote, and its counts.
fn looked(fault: &str, written: &str, counts: &str) -> Result<Drafts, Error> {
    if let Some(folder) = std::env::var_os("CORAL_KEPT_SAID") {
        std::fs::write(
            std::path::Path::new(&folder).join(format!("drafts-{fault}")),
            written,
        )?;
    }
    went_and_came(fault, written, counts)?;
    // Late copies are no fault, and nothing is made.
    if ![NONE, LATE].contains(&fault) && !written.lines().any(|l| l.starts_with("MADE ")) {
        return Err(Error::other("the fault was never made in this load"));
    }
    for said in by_store(written, STATES).values() {
        println!(
            "{fault}: the states of the memory: {:?}",
            looked_at(said, STATES, &texts(CLIENTS))?
        );
    }
    told(
        fault,
        (written, counts),
        Some(crate::chats_again::asked_tokens(CLIENTS)),
    )
}

/// Pages and states went to the host's memory and came back in run `name`, and the card saw no copy
/// that it may not have.
fn went_and_came(name: &str, written: &str, counts: &str) -> Result<(), Error> {
    let told = TRANSFERS.map(|name| count(counts, name).unwrap_or(0));
    println!("{name}: the trips by the server's own counts, {TRANSFERS:?}: {told:?}");
    if told.contains(&0) {
        return Err(Error::other(format!("{NO_TRANSFER}: {told:?}")));
    }
    written
        .lines()
        .find(|l| l.starts_with("FAULT "))
        .map_or(Ok(()), |l| Err(Error::other(l.to_string())))
}

/// No pass was refused, by the server's own count.
fn none_refused(counts: &str) -> Result<(), Error> {
    // A pass that is refused leaves none of its rows, so all later draft tokens of its requests
    // would be made of holes.
    if count(counts, "passes_refused") != Some(0) {
        let whys = counts
            .split(' ')
            .filter(|c| c.starts_with("passes_"))
            .collect::<Vec<_>>();
        return Err(Error::other(format!("{REFUSED}: {whys:?}")));
    }
    Ok(())
}

/// What run `name` did with its draft tokens: no pass was refused, each draft token is of a request
/// that the network read, and it read a page that a copy brought, but where no copy goes.
fn told(name: &str, (written, counts): (&str, &str), asked: Option<u64>) -> Result<Drafts, Error> {
    let mut g = drafts(written, asked)?;
    let rows = rows_of_answers(written)?;
    g.over_four = over_four(&rows).iter().sum();
    println!("{name}: {asked:?} tokens asked for: {g:?}; the rows of an answer in a step, beside a prompt and alone: {rows:?}");
    none_refused(counts)?;
    // `COPY <id> <transfer> <away|back> <kind> ..`
    if let Some(line) = written
        .lines()
        .find(|l| l.starts_with("COPY ") && l.split(' ').nth(4) == Some("drafts"))
    {
        return Err(Error::other(format!(
            "a copy of the network's rows, which the target does not ask for: {line}"
        )));
    }
    if let Some(line) = written.lines().find(|l| l.starts_with(NOBODYS)) {
        return Err(Error::other(format!(
            "the look does not fit the draft tokens: {line}"
        )));
    }
    if name != NEAR && g.came == 0 {
        return Err(Error::other(format!(
            "{NO_TRANSFER}: the network read no page that a copy brought: {g:?}"
        )));
    }
    Ok(g)
}

/// Every draft token stays, and each was made from all rows that are the chat's own: a network that
/// looks at fewer loses nothing here, and a real one would.
fn all_stay(g: &Drafts) -> Result<(), Error> {
    if g.stayed < g.tried || g.came_right < g.came || g.near_right < g.near {
        return Err(Error::other(format!("{FEWER}: {g:?}")));
    }
    if g.elsewhere > 0 || g.none_read > g.questions {
        return Err(Error::other(format!("{NOT_FROM}: {g:?}")));
    }
    Ok(())
}

/// Every draft token stays, and behind a chat that came back some rows were left out for that.
fn all_stay_behind_hidden_rows(g: &Drafts) -> Result<(), Error> {
    if g.hid == 0 {
        return Err(Error::other(format!(
            "no pass left out a row behind a chat that came back: {g:?}"
        )));
    }
    all_stay(g)
}

/// The same, and each look of a chat that had rows before its step read some of them. In these
/// loads a server that is right has no other look, and one whose passes forget the chat's rows
/// after a long step had less than one a question.
fn each_reads_older_rows(g: &Drafts) -> Result<(), Error> {
    if g.none_read > 0 {
        return Err(Error::other(format!(
            "{NOT_FROM}, and read no older one: {g:?}"
        )));
    }
    all_stay_behind_hidden_rows(g)
}

/// **A chat that comes back without the network's rows drafts from its own rows alone**: no draft
/// token is lost behind it, and it has its own tokens (`run` asks that of every client first).
pub fn after_restore() -> Result<(), Error> {
    each_reads_older_rows(&run(NONE)?)
}

/// **A copy that went beside a step and ends while the draft pass behind it runs holds nobody up
/// and ends nobody**: every client has its own tokens, no draft token is lost, and the server ends
/// well. The wait for the pass has to be for the pass, though the copy in front of it is over
/// first: with a wait for the oldest of the two the server would stop by itself.
pub fn after_late_copies() -> Result<(), Error> {
    each_reads_older_rows(&run(LATE)?)
}

/// [`run`] **with up to nine rows of a request in a step**: each chat says its answers before they
/// are given, so its own text gives right draft tokens behind the drafter's three. All of them are
/// counted, and some step had more than four rows.
fn run_with_nine_rows(fault: &str) -> Result<Drafts, Error> {
    let says = |how| {
        SAYS_ITS_ANSWERS
            .lock()
            .map(|mut s| *s = how)
            .map_err(|_| Error::other("a panic"))
    };
    says(Some(said_right))?;
    let done = ran(fault, &WITH_TEXT);
    says(None)?;
    let g = done?;
    if g.over_four == 0 {
        return Err(Error::other(format!("{FOUR_ROWS}: {g:?}")));
    }
    Ok(g)
}

/// [`after_restore`] with nine rows.
pub fn after_restore_with_nine_rows() -> Result<(), Error> {
    all_stay_behind_hidden_rows(&run_with_nine_rows(NONE)?)
}

/// [`after_late_copies`] with nine rows.
pub fn after_late_copies_with_nine_rows() -> Result<(), Error> {
    all_stay_behind_hidden_rows(&run_with_nine_rows(LATE)?)
}

/// **A network that looks at every row of such a chat's pages loses draft tokens**, and no client
/// hears another token.
pub fn every_row_read_is_red() -> Result<(), Error> {
    match all_stay(&run(EVERY_ROW)?) {
        Err(why) if why.to_string().starts_with(FEWER) => {
            println!("{EVERY_ROW} is red: {why}");
            Ok(())
        }
        other => Err(Error::other(format!(
            "{EVERY_ROW} was not heard as `{FEWER}`: {other:?}"
        ))),
    }
}

/// **A network that looks at no row from before the step** drafts without the chat's history. No
/// draft token is lost here for it, so it is told by the row that each pass begins at.
pub fn no_older_row_read_is_red() -> Result<(), Error> {
    match all_stay(&run(NO_OLDER_ROW)?) {
        Err(why) if why.to_string().starts_with(NOT_FROM) => {
            println!("{NO_OLDER_ROW} is red: {why}");
            Ok(())
        }
        other => Err(Error::other(format!(
            "{NO_OLDER_ROW} was not heard as `{NOT_FROM}`: {other:?}"
        ))),
    }
}

/// **The host is told of a copy's end before the bytes are there**: with a queue of their own
/// nothing else orders them, and the card says of the first step that reads such a place that it
/// came too early.
pub fn an_end_told_early_is_red() -> Result<(), Error> {
    const FAULT: &str = "end-told-early";
    match run(FAULT) {
        Err(why) if why.to_string().contains(EARLY) => {
            println!("{FAULT} is red: {why}");
            Ok(())
        }
        other => Err(Error::other(format!(
            "{FAULT} was not heard as `{EARLY}`: {other:?}"
        ))),
    }
}

/// The name of the run in which no chat goes to the host's memory.
const NEAR: &str = "without places";

/// The control: the same chats on the same card without a place in the host's memory. No copy goes,
/// and every draft token stays. Were some lost here, the pretend network or the count would be at
/// fault.
pub fn on_device() -> Result<(), Error> {
    let args = [OPTION, NONE, HOW, KINDS[0], SMALL[0], SMALL[1]];
    went(ALIKE_AT_ONCE, &args, CLIENTS, &|written, counts| {
        assert_eq!(
            TRANSFERS.map(|name| count(counts, name)),
            [Some(0); 4],
            "{counts}"
        );
        all_stay(&told(
            NEAR,
            (written, counts),
            Some(crate::chats_again::asked_tokens(CLIENTS)),
        )?)
    })
}

/// A text of its own for chat `i`, `n` tokens.
fn own(i: u64, n: u64) -> Vec<u64> {
    (0..n)
        .map(|k| 1 + (i * 37 + k * 5 + k * k * (i + 1)) % 800)
        .collect()
}

const PAGE: u64 = ROWS as u64;
/// The tokens of each answer of the two tests below.
const ANSWER: u64 = 12;

/// What the server with the program's words `args` wrote, and its counts, once `asks` has asked it
/// what it wants. It ended by itself and gave nobody up.
fn served(
    args: &[&str],
    asks: &dyn Fn(&str) -> Result<(), Error>,
) -> Result<(String, String), Error> {
    let mut c = command(args)?;
    c.env("CORAL_HOST_STEP_US", "3000");
    let running = listening(c)?;
    // A copy of the network's rows would name what no fact says, and the copies would stay with the
    // steps.
    let queue: Vec<&str> = running
        .said
        .iter()
        .filter_map(|l| l.split_once("offload to the host cache and restore "))
        .map(|l| l.1)
        .collect();
    let host_cache = args.contains(&"--host-cache-pages");
    assert_eq!(
        queue,
        vec!["have a queue of their own, the copy stream"; usize::from(host_cache)],
        "{:?}",
        running.said
    );
    let asked = asks(&running.at);
    let (said, code, written) = running.ended()?;
    asked?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(Error::other("no counts"))?;
    assert_eq!(
        (code, count(counts, "requests_unserved")),
        (Some(0), Some(0)),
        "{counts}"
    );
    Ok((written, counts.clone()))
}

/// The tokens that the last question of `tokens` tokens did not have to run.
fn kept_of(written: &str, tokens: usize) -> Result<Option<u64>, Error> {
    Ok(questions(written, true)?
        .iter()
        .rev()
        .find(|q| q.tokens == tokens as u64)
        .map(|q| q.kept))
}

/// Asks behind `prompt`, and is gone 60 ms after the server says that it runs: its copies of 40 ms
/// each begin with that. By the server's word, for on a full machine it may take its place late.
fn left_as_pages_come_back(at: &str, prompt: &[u64]) -> Result<(), Error> {
    let runs = || -> Option<f64> {
        let (mut to, mut got) = (TcpStream::connect(at).ok()?, String::new());
        to.write_all(b"GET /metrics HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n")
            .ok()?;
        to.read_to_string(&mut got).ok()?;
        got.lines()
            .find(|l| l.starts_with("vllm:num_requests_running{"))?
            .split_once("} ")?
            .1
            .parse()
            .ok()
    };
    let until = |some: bool| {
        let begun = Instant::now();
        while runs().is_none_or(|n| (n > 0.0) != some) {
            if begun.elapsed() > Duration::from_secs(60) {
                return Err(Error::other(format!(
                    "a minute, and some request runs: {}",
                    !some
                )));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(())
    };
    until(false)?;
    let body = body(prompt, ANSWER, 3);
    let mut to = TcpStream::connect(at)?;
    let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
    write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    until(true)?;
    std::thread::sleep(Duration::from_millis(60));
    Ok(())
}

/// **A client is gone while its chat's places come back**, and every copy is slow. Nothing of that
/// transfer is published: the same chat, asked again, brings each of its pages once more, where a
/// published one would be here already. The places are given on behind the end of the copy alone,
/// which the card watches (`FAULT`). It has the right tokens, and no draft token is lost.
pub fn cancelled() -> Result<(), Error> {
    const NAME: &str = "a restore that is cancelled";
    const LONG: u64 = 16;
    let args = [&[OPTION, SLOW, HOW, KINDS[0]][..], &SMALL].concat();
    let first = own(500, LONG * PAGE + 10);
    let again = [first.clone(), tokens(&first, ANSWER), own(510, 60)].concat();
    let (written, counts) = served(&args, &|at| {
        for p in [&first, &own(1, 17 * PAGE), &own(2, 17 * PAGE + 1)] {
            answered(at, p, ANSWER)?;
        }
        // One copy takes 40 ms, and there are as many as pages.
        left_as_pages_come_back(at, &again)?;
        answered(at, &again, ANSWER).map(|_| ())
    })?;
    went_and_came(NAME, &written, &counts)?;
    all_stay_behind_hidden_rows(&told(NAME, (written.as_str(), counts.as_str()), None)?)?;
    let (kept, back) = (
        kept_of(&written, again.len())?,
        count(&counts, "cache_pages_from_host").unwrap_or(0) as u64,
    );
    println!(
        "{NAME}: behind {kept:?} tokens, {back} pages came back for a chat of {LONG}; {counts}"
    );
    if kept != Some(LONG * PAGE) || back <= LONG {
        return Err(Error::other(format!(
            "behind {kept:?} tokens; {back} pages came back, so none came for nobody"
        )));
    }
    Ok(())
}

/// **A chat comes back while no unit is free for one state more.** So many short chats rest that
/// their states take every unit but those that are set aside for what a step writes behind its
/// draft tokens, and for the request slots. The long chat goes on from the end of its last
/// question, with the right tokens, and nobody waits for ever.
///
/// **That no unit was free is asked, not taken for granted**: the first short chat asks again
/// before the long one. Its page is on the card still, and only a card without a free unit let its
/// state go: so the state comes back alone. The count of states without a place (`states_not_kept`)
/// says nothing here: the scheduler makes places before each launch, by letting the oldest go.
pub fn no_spare_unit() -> Result<(), Error> {
    const NAME: &str = "no spare unit";
    const UNITS: u64 = STATES_241 as u64;
    /// So many leave the card no unit, and the host's memory, which has as many places as the card
    /// has units, still has one for the long chat's state.
    const SHORT: u64 = UNITS - 17;
    /// What a step may write behind draft tokens: eight requests with their last token and three
    /// draft tokens.
    const ASIDE: u64 = 8 * 4;
    const _: () = assert!(SHORT > UNITS - 1 - ASIDE && SHORT + 1 < UNITS);
    const LONG: u64 = 40;
    // The short chats have a page each: they fit beside the long one only once that one has left
    // the card.
    let pages = (SHORT + LONG / 2).to_string();
    let args = [
        OPTION,
        NONE,
        HOW,
        KINDS[0],
        "--pages",
        &pages,
        "--host-cache-pages",
        "1024",
        "--offload-free-divisor",
        "0",
    ];
    let first = own(500, LONG * PAGE + 10);
    let again = [first.clone(), tokens(&first, ANSWER), own(510, 60)].concat();
    let short = own(600, PAGE + 6);
    let early = [short.clone(), tokens(&short, ANSWER), own(520, 20)].concat();
    let (written, counts) = served(&args, &|at| {
        answered(at, &first, ANSWER)?;
        (0..SHORT).try_for_each(|i| answered(at, &own(600 + i, PAGE + 6), ANSWER).map(|_| ()))?;
        answered(at, &early, ANSWER)?;
        answered(at, &again, ANSWER).map(|_| ())
    })?;
    went_and_came(NAME, &written, &counts)?;
    all_stay_behind_hidden_rows(&told(
        NAME,
        (written.as_str(), counts.as_str()),
        Some((SHORT + 3) * ANSWER),
    )?)?;
    let kept = [
        kept_of(&written, early.len())?,
        kept_of(&written, again.len())?,
    ];
    let recurrent_states = count(&counts, "cache_states_from_host");
    println!(
        "{NAME}: the short and the long chat went on behind {kept:?} tokens; {recurrent_states:?} states came back; {counts}"
    );
    if recurrent_states != Some(2) {
        return Err(Error::other(format!(
            "{recurrent_states:?} states came back, not the short chat's and the long one's: a unit was free"
        )));
    }
    if kept != [Some(PAGE), Some(LONG * PAGE)] {
        return Err(Error::other(format!(
            "they went on behind {kept:?} tokens, not {PAGE} and {}",
            LONG * PAGE
        )));
    }
    Ok(())
}

/// The clients that ask at once in the tests of the one pool of places, as many as a step has
/// request slots, and the tokens that each asks for.
const AT_ONCE: u64 = 32;
const LONGER: u64 = 40;

/// [`AT_ONCE`] clients at once, each with a text of its own that no chat before them had.
fn all_at_once(at: &str) -> Result<(), Error> {
    let ask = |i: u64| answered(at, &own(5_000 + i, PAGE + 6 + i), LONGER).map(|_| ());
    std::thread::scope(|s| {
        let sent: Vec<_> = (0..AT_ONCE).map(|i| s.spawn(move || ask(i))).collect();
        sent.into_iter().try_for_each(|t| {
            t.join()
                .unwrap_or_else(|_| Err(Error::other("a client panicked")))
        })
    })
}

/// The first question of short chat `i`, and its next one: the first with its answer and 20 tokens
/// more.
fn short_chat(i: u64) -> [Vec<u64>; 2] {
    let first = own(600 + i, PAGE + 6);
    let next = [first.clone(), tokens(&first, ANSWER), own(9_000 + i, 20)].concat();
    [first, next]
}

/// What the steps did in which three quarters of [`AT_ONCE`] or more generate: their rows, and the
/// draft tokens that those tried.
fn busy(written: &str) -> Result<(u64, u64), Error> {
    let (mut rows, mut drafts) = (0, 0);
    for line in written.lines().filter(|l| l.starts_with("REC ")) {
        let steps: Vec<u64> = line
            .split(' ')
            .skip(3)
            .filter_map(|row| match row.split(':').collect::<Vec<_>>()[..] {
                [_, input, steps] if input.parse::<u64>().is_err() => Some(steps.parse()),
                _ => None,
            })
            .collect::<Result<_, _>>()
            .map_err(|_| Error::other(format!("not a line that is known: {line}")))?;
        if steps.len() as u64 * 4 >= AT_ONCE * 3 {
            (rows, drafts) = (
                rows + steps.len() as u64,
                drafts + steps.iter().map(|n| n - 1).sum::<u64>(),
            );
        }
    }
    println!("busy: {drafts} draft tokens in {rows} rows");
    if rows < AT_ONCE * 5 {
        return Err(Error::other(format!(
            "{rows} rows in busy steps: they never generated side by side"
        )));
    }
    Ok((rows, drafts))
}

/// No record was refused, and none went again without its draft tokens; each draft token stayed, as
/// each is right. `asked`: the tokens of all answers.
fn went_at_once(name: &str, (written, counts): (&str, &str), asked: u64) -> Result<(), Error> {
    none_refused(counts)?;
    for never in ["records_refused", "batches_retried_without_drafts"] {
        if count(counts, never) != Some(0) {
            return Err(Error::other(format!("{name}: {never} is not 0: {counts}")));
        }
    }
    if let Some(fault) = written.lines().find(|l| l.starts_with("FAULT ")) {
        return Err(Error::other(fault.to_string()));
    }
    let g = drafts(written, Some(asked))?;
    if g.stayed != g.tried {
        return Err(Error::other(format!("{name}: {FEWER}: {g:?}")));
    }
    Ok(())
}

/// The name of what must not be: a state went for draft tokens and is nowhere now.
const LOST: &str = "a chat lost its state for draft tokens";

/// **Every draft token finds a place while states rest that the host's memory has too**: chats fill
/// the places, then [`AT_ONCE`] clients ask at once, whose steps want 96 places beyond the 32 set
/// aside. No record is refused, each row runs as many draft tokens as on a card where nobody rested
/// (the control, first), and chats whose states gave their places go on behind their last question:
/// the states come back.
pub fn drafts_take_places_of_copied_states() -> Result<(), Error> {
    const NAME: &str = "one pool";
    /// More than find a place on the card beside the places set aside: they take all that there
    /// are.
    const SHORT: u64 = STATES_241 as u64 - AT_ONCE;
    const BACK: u64 = 8;
    let pages = (SHORT + 4 * AT_ONCE).to_string();
    let args = [
        OPTION,
        NONE,
        HOW,
        KINDS[0],
        "--pages",
        &pages,
        "--host-cache-pages",
        "1024",
        "--offload-free-divisor",
        "0",
    ];
    let (written, counts) = served(&args, &all_at_once)?;
    went_at_once("nobody rested", (&written, &counts), AT_ONCE * LONGER)?;
    let (rows, alone) = busy(&written)?;
    let (written, counts) = served(&args, &|at| {
        (0..SHORT).try_for_each(|i| answered(at, &short_chat(i)[0], ANSWER).map(|_| ()))?;
        crate::chats_again::nobody_for_a_while();
        all_at_once(at)?;
        (0..BACK).try_for_each(|i| answered(at, &short_chat(i)[1], ANSWER).map(|_| ()))
    })?;
    println!("{NAME}: {counts}");
    went_at_once(
        NAME,
        (&written, &counts),
        AT_ONCE * LONGER + (SHORT + BACK) * ANSWER,
    )?;
    let (beside, tried) = busy(&written)?;
    let of =
        |name: &str| count(&counts, name).ok_or(Error::other(format!("no count {name}: {counts}")));
    let (wanted, without) = (
        of("state_slots_wanted_for_draft_tokens")?,
        of("draft_tokens_without_state_slot")?,
    );
    if wanted == 0 {
        return Err(Error::other(format!(
            "{NAME}: no step wanted a place of a state: {counts}"
        )));
    }
    // By rows, for the two loads do not fall into the same steps.
    if tried * rows * 100 < alone * beside * 97 {
        return Err(Error::other(format!(
            "{NAME}: {tried} draft tokens in {beside} rows, {alone} in {rows} where nobody rested; {without} found no place"
        )));
    }
    if of("states_evicted_without_offload")? > 0 {
        return Err(Error::other(format!("{LOST}: {counts}")));
    }
    if of("cache_states_from_host")? == 0 {
        return Err(Error::other(format!(
            "{NAME}: no state came back, so none gave its place: {counts}"
        )));
    }
    for i in 0..BACK {
        let kept = kept_of(&written, short_chat(i)[1].len())?;
        if kept != Some(PAGE) {
            return Err(Error::other(format!(
                "{NAME}: chat {i} went on behind {kept:?} tokens, not {PAGE}"
            )));
        }
    }
    Ok(())
}

/// **Without a host's memory no draft token takes a chat's state**: none has a copy there, and a
/// chat that lost its own is read anew. The same clients beside chats of a server without a place
/// in the host's memory, with places for the seats and few more. No record is refused, some draft
/// tokens run and some find no place; no state goes, and every chat goes on behind its last
/// question.
pub fn drafts_leave_every_state_without_host_memory() -> Result<(), Error> {
    const NAME: &str = "one pool without copies";
    /// Beside place 0, those that are set aside and the seats' own this leaves two for each of the
    /// clients, whose prompts and answers go over two pages' ends at the most and keep a state at
    /// each, and 16. So no state has to go for another one, and draft tokens, which want 96 beyond
    /// those set aside, find 80 at the most without one that goes.
    const SHORT: u64 = STATES_241 as u64 - 1 - 4 * AT_ONCE - 16;
    let pages = (SHORT + 6 * AT_ONCE).to_string();
    let args = [OPTION, NONE, HOW, KINDS[0], "--pages", &pages];
    let (written, counts) = served(&args, &|at| {
        (0..SHORT).try_for_each(|i| answered(at, &short_chat(i)[0], ANSWER).map(|_| ()))?;
        all_at_once(at)?;
        (0..SHORT).try_for_each(|i| answered(at, &short_chat(i)[1], ANSWER).map(|_| ()))
    })?;
    println!("{NAME}: {counts}");
    went_at_once(
        NAME,
        (&written, &counts),
        AT_ONCE * LONGER + 2 * SHORT * ANSWER,
    )?;
    let (rows, tried) = busy(&written)?;
    let of =
        |name: &str| count(&counts, name).ok_or(Error::other(format!("no count {name}: {counts}")));
    let (gone, without) = (
        of("states_evicted_without_offload")?,
        of("draft_tokens_without_state_slot")?,
    );
    println!("{NAME}: {tried} draft tokens in {rows} rows, {without} without a place, {gone} states gone");
    if without == 0 || tried == 0 {
        return Err(Error::other(format!(
            "{NAME}: no draft token without a place, or none tried"
        )));
    }
    if gone > 0 {
        return Err(Error::other(format!("{LOST}: {gone} of them")));
    }
    for i in 0..SHORT {
        let kept = kept_of(&written, short_chat(i)[1].len())?;
        if kept != Some(PAGE) {
            return Err(Error::other(format!(
                "{LOST}: chat {i} went on behind {kept:?} tokens, not {PAGE}"
            )));
        }
    }
    Ok(())
}

/// **One copy takes an answer's pages and the state before them.** A chat's state is kept at the
/// end of its prompt, and its answer goes over one more page's end: each chat's two pages and its
/// state go to the host's memory by one copy as a rule, where a copy that began with the state's
/// page left the answer's page to another one. There are more chats than places for states on the
/// card, so the first ones' states have to come back from the host's memory: each of these chats
/// goes on behind its prompt with the right tokens.
pub fn an_answer_and_the_state_before_it_go_in_one_copy() -> Result<(), Error> {
    const NAME: &str = "answers behind a state";
    const LONG: u64 = 70;
    const CHATS: u64 = STATES_241 as u64 + 16;
    let args = [
        OPTION,
        NONE,
        HOW,
        KINDS[0],
        "--pages",
        "128",
        "--host-cache-pages",
        "1024",
        "--host-cache-states",
        "512",
        "--offload-free-divisor",
        "0",
    ];
    let first = |i: u64| own(600 + i, PAGE + 6);
    let next = |i: u64| [first(i), tokens(&first(i), LONG), own(9_000 + i, 20)].concat();
    let (written, counts) = served(&args, &|at| {
        (0..CHATS).try_for_each(|i| answered(at, &first(i), LONG).map(|_| ()))?;
        crate::chats_again::nobody_for_a_while();
        (0..CLIENTS).try_for_each(|i| answered(at, &next(i), ANSWER).map(|_| ()))
    })?;
    println!("{NAME}: {counts}");
    let of =
        |name: &str| count(&counts, name).ok_or(Error::other(format!("no count {name}: {counts}")));
    let copies = of("cache_copies_behind_a_launch")? + of("cache_copies_with_nothing_running")?;
    let (states, pages) = (of("cache_states_to_host")?, of("cache_pages_to_host")?);
    let (chats, turns) = (CHATS as usize, (CHATS + CLIENTS) as usize);
    // Nearly each turn has one copy: 281 were counted for these 265 turns, and 538 where a copy
    // with a state began at the state's page.
    if states < chats || pages < 2 * chats || copies > turns + turns / 4 {
        return Err(Error::other(format!(
            "{NAME}: {copies} copies took {states} states and {pages} pages in {turns} turns: {counts}"
        )));
    }
    let back = of("cache_states_from_host")?;
    if back < CLIENTS as usize {
        return Err(Error::other(format!(
            "{NAME}: {back} states came back for {CLIENTS} chats: {counts}"
        )));
    }
    for i in 0..CLIENTS {
        let kept = kept_of(&written, next(i).len())?;
        if kept != Some(PAGE) {
            return Err(Error::other(format!(
                "{NAME}: chat {i} went on behind {kept:?} tokens, not {PAGE}"
            )));
        }
    }
    Ok(())
}

/// The rows of a record: whether each brings tokens of a prompt, else its request answers, and how
/// many tokens it runs.
fn rows_of(record: &str) -> Vec<(bool, u64)> {
    let row = |r: &str| {
        let (_, rest) = r.split_once(':')?;
        let (input, steps) = rest.split_once(':')?;
        Some((input.parse::<u64>().is_ok(), steps.parse().ok()?))
    };
    record.split(' ').skip(3).filter_map(row).collect()
}

/// **The last tokens of prompts find a place for each**, though states without a copy hold all that
/// are not set aside: a piece of up to nine tokens leaves a state after each, so [`AT_ONCE`] of
/// them want 288 places, and there are fewer. 32 are set aside; the latest pieces wait for the next
/// step. Nobody answers meanwhile, so no draft token asks for a place. States that chats left give
/// theirs, copy or none, as for a request slot. No record is refused: else each request of the step
/// would run alone, one record behind the other. A whole page of each prompt runs first, and leaves
/// a state that stays while the request runs.
pub fn last_pieces_at_once_find_places() -> Result<(), Error> {
    const NAME: &str = "last pieces";
    /// The most tokens of a piece that leaves a state after each.
    const LAST: u64 = 9;
    /// More than there are places.
    const SHORT: u64 = STATES_241 as u64;
    const TIMES: u64 = 6;
    let pages = (SHORT + 6 * AT_ONCE).to_string();
    let args = [OPTION, NONE, HOW, KINDS[0], "--pages", &pages];
    let (written, counts) = served(&args, &|at| {
        (0..SHORT).try_for_each(|i| answered(at, &short_chat(i)[0], ANSWER).map(|_| ()))?;
        (0..TIMES).try_for_each(|k| {
            let asks = |i: u64| answered(at, &own(5_000 + 100 * k + i, PAGE + LAST), 1).map(|_| ());
            std::thread::scope(|s| {
                let sent: Vec<_> = (0..AT_ONCE).map(|i| s.spawn(move || asks(i))).collect();
                sent.into_iter().try_for_each(|t| {
                    t.join()
                        .unwrap_or_else(|_| Err(Error::other("a client panicked")))
                })
            })
        })
    })?;
    println!("{NAME}: {counts}");
    went_at_once(NAME, (&written, &counts), SHORT * ANSWER + TIMES * AT_ONCE)?;
    // The places that each record without a draft token wants.
    let wants = written
        .lines()
        .filter(|l| l.starts_with("REC "))
        .map(rows_of)
        .filter_map(|rows| {
            let drafts = rows.iter().any(|(prompt, steps)| !prompt && *steps > 1);
            (!drafts).then(|| {
                rows.iter()
                    .map(|(_, steps)| if *steps > LAST { 1 } else { *steps })
                    .sum::<u64>()
            })
        });
    let most = wants.max().unwrap_or(0);
    println!("{NAME}: a record without draft tokens wants {most} places at the most, and {AT_ONCE} are set aside");
    if most < 2 * AT_ONCE {
        return Err(Error::other(format!(
            "{NAME}: no record ever wanted many more places than are set aside: {most}"
        )));
    }
    Ok(())
}
