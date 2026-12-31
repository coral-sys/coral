//! **Chats of Gemma 3 on two pretend MI210s whose pages go to the host's memory and come back, by
//! store**: that of the layer that sees all words, and that of the layer behind the window. The
//! chats are those of `chats_again.rs`, the longest of which are longer than the window; whose
//! words a step reads is judged by `window_pages.rs`, and the faults that it makes are each red
//! here by a name of its own.
//!
//! What it does not show: that a kernel computes a word, a collective, or a time.
use crate::chats_again::{
    answered, after_the_answers, count, questions, went, went_on, Begin, StartsAfter, EACH_ITS_OWN,
    nobody_for_a_while, Question,
};
use crate::mi210_server::{GEMMA3, GEMMA3_BY_ARRIVAL, LLAMA, LLAMA_HEAD, MODEL};
use crate::own_server::{command, listening};
use crate::window_pages::{
    in_divided, ANOTHER, BEHIND, DIVIDED, EARLY, ELSEWHERE_BEHIND, ELSEWHERE_WHOLE,
    FIRST_FORGOTTEN, GIVEN, HALF_BEHIND, HALF_WHOLE, HEADS_ROWS, JUDGES, MOVED_BEHIND, MOVED_WHOLE,
    NONE, OF_THE_HEAD, OPTION, PAIR, SHORT_BEHIND, SHORT_WHOLE, TOLD_EARLY, UNIFIED, WHOLE,
    WINDOW_OUT_EARLY,
};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::Error;

/// Eight chats, of which two are longer than the window from their first question on.
pub const CHATS: Begin = Begin {
    shared: 400,
    each: StartsAfter::Nothing,
    leaves: false,
    says: 0,
};
const CLIENTS: u64 = 8;
/// Chats with nothing in common whose later questions have over 512 new words each. **A target may
/// read a question with fewer first**, and then a chat that comes back finds its window on the card
/// still.
pub const LATER_ONES_LONG: Begin = Begin {
    shared: 1,
    each: StartsAfter::Nothing,
    leaves: false,
    says: 520,
};
/// So many chats that the pages behind their windows are more than the store of the request slots
/// has.
pub const MANY: u64 = 64;
/// Each text is copied as it rests: a trip is what these tests look at.
const AS_IT_RESTS: [&str; 2] = ["--offload-free-divisor", "0"];
/// No page behind the window beside those of the request slots, and so many that all windows of
/// [`CLIENTS`] chats stay on the card.
const NONE_KEPT: [&str; 2] = ["--window-kept-pages", "0"];
const ALL_KEPT: [&str; 2] = ["--window-kept-pages", "2048"];
/// The places of the two stores, for more than all chats have; and so few that the pages of
/// [`SOME`] chats go through each of them more than once.
const PLACES: [usize; 2] = [1_024, 768];
const FEW_PLACES: [usize; 2] = [160, 96];
const SOME: u64 = 24;

fn error(why: impl Into<String>) -> Error {
    Error::other(why.into())
}

/// The two loads of one case side by side, each on a server of its own: what they found.
pub fn both<T: Send>(
    one: impl FnOnce() -> Result<T, Error> + Send,
    other: impl FnOnce() -> Result<T, Error> + Send,
) -> Result<(T, T), Error> {
    std::thread::scope(|s| {
        let other = s.spawn(other);
        let one = one();
        let other = other
            .join()
            .unwrap_or_else(|_| Err(error("a load fell, as said above")));
        Ok((one?, other?))
    })
}

/// How many chats came back on both GPUs, by what copies wrote of what their first step behind it
/// read: pages of both stores, of whole texts alone, and of the window alone. And how many read
/// pages behind the window that another text had written before, and how many had given their first
/// pages behind the window away.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Back {
    both: usize,
    whole: usize,
    window: usize,
    over: usize,
    long: usize,
}

impl Back {
    /// From the lines `CAME gpu chat places begins whole window whole-over window-over`; the fewer
    /// of the two GPUs.
    fn of(written: &str) -> Back {
        let on = |gpu: usize| {
            let mut b = Back::default();
            let lines = written.lines().filter_map(|l| l.strip_prefix("CAME "));
            for x in lines.map(|l| {
                l.split(' ')
                    .filter_map(|x| x.parse().ok())
                    .collect::<Vec<usize>>()
            }) {
                let [of, _, _, begins, whole, window, _, over] = x[..] else {
                    continue;
                };
                if of != gpu {
                    continue;
                }
                match (whole, window) {
                    (0, _) => b.window += 1,
                    (_, 0) => b.whole += 1,
                    _ => b.both += 1,
                }
                b.over += usize::from(over > 0);
                b.long += usize::from(begins > 0);
            }
            b
        };
        let (a, b) = (on(0), on(1));
        Back {
            both: a.both.min(b.both),
            whole: a.whole.min(b.whole),
            window: a.window.min(b.window),
            over: a.over.min(b.over),
            long: a.long.min(b.long),
        }
    }
}

/// How many lines of `written` begin with `of`.
pub fn lines(written: &str, of: &str) -> usize {
    written.lines().filter(|l| l.starts_with(of)).count()
}

/// **What the pretend card and the server's own counts say of a run without a fault**: no wrong
/// page, eyes that saw each copy that the server counts, on each GPU, and nobody whom the server
/// ended or lost. A copy of a page is two here, one a GPU. Wrong pages come first: nothing that is
/// only slow may hide one.
pub fn is_right(written: &str, counts: &str) -> Result<(), Error> {
    is_right_of(1, written, counts)
}

/// The same of a model that keeps `layers` layers in each store: a copy of a page is one a layer
/// and GPU.
fn is_right_of(layers: usize, written: &str, counts: &str) -> Result<(), Error> {
    println!(
        "copies: whole pages {} away and {} back, the window's {} away and {} back; {} and {} brought words that their page had already; read by nobody: {} whole ones and {} of the window's; {counts}",
        lines(written, "COPY away whole"),
        lines(written, "COPY back whole"),
        lines(written, "COPY away window"),
        lines(written, "COPY back window"),
        lines(written, "ALIKE whole"),
        lines(written, "ALIKE window"),
        lines(written, "LEFT whole"),
        lines(written, "LEFT window"),
    );
    if let Some(wrong) = written.lines().find(|l| l.starts_with("FAULT ")) {
        return Err(error(format!(
            "{} lines, the first: {wrong}",
            lines(written, "FAULT ")
        )));
    }
    let of = |name: &str| count(counts, name);
    for (name, way) in [
        ("cache_pages_to_host", "COPY away "),
        ("cache_pages_from_host", "COPY back "),
    ] {
        let seen = lines(written, way);
        if of(name).map(|n| 2 * layers * n) != Some(seen) {
            return Err(error(format!(
                "the card saw {seen} copies, and the server counts {:?} pages, {name}",
                of(name)
            )));
        }
    }
    let judged = [lines(written, "JUDGED 0"), lines(written, "JUDGED 1")];
    if judged.contains(&0) {
        return Err(error(format!("the eyes saw nothing: {judged:?}")));
    }
    for name in ["requests_unserved", "requests_lost", "cache_copies_failed"] {
        if of(name) != Some(0) {
            return Err(error(format!("{name}: {:?}", of(name))));
        }
    }
    Ok(())
}

/// `clients` chats that begin as `begin` says, with the options `more`: what came back. `look` sees
/// what the server wrote, and its counts.
fn chats(
    begin: Begin,
    clients: u64,
    more: &[&str],
    look: &dyn Fn(&str, &str) -> Result<(), Error>,
) -> Result<Back, Error> {
    let args = [&[OPTION, NONE, MODEL, GEMMA3], more].concat();
    let back = Cell::new(Back::default());
    went(begin, &args, clients, &|written, counts| {
        is_right(written, counts)?;
        back.set(Back::of(written));
        println!("{clients} chats, {more:?}: {:?}", back.get());
        look(written, counts)
    })?;
    Ok(back.get())
}

fn places([whole, window]: [usize; 2]) -> String {
    format!("{whole},{window}")
}

/// `back` if `what` came back, and what came instead.
fn require_back(back: Back, what: &str, n: usize) -> Result<(), Error> {
    if n > 0 {
        Ok(())
    } else {
        Err(error(format!("no chat came back with {what}: {back:?}")))
    }
}

/// Without places in the host's memory each step reads its own chat's words in both layers, and
/// nothing is copied: the eyes see right words as right.
pub fn both_stores_on_the_card() -> Result<(), Error> {
    let back = chats(CHATS, CLIENTS, &["--pages", "512"], &|_, _| Ok(()))?;
    if back == Back::default() {
        Ok(())
    } else {
        Err(error(format!("nothing was to come back: {back:?}")))
    }
}

/// **A chat goes out whole and comes back whole**, and goes on behind its last answer: what it
/// reads then are its own words, in both layers.
pub fn both_stores_come_back() -> Result<(), Error> {
    let far = places(PLACES);
    let more = [
        &["--pages", "192", "--host-cache-pages", &far][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    let back = chats(CHATS, CLIENTS, &more, &|written, _| {
        goes_on_behind_the_answers(written)?;
        // The control of `each_place_is_given_again`: so many places that some are used once at the
        // most.
        match given_again(written, PLACES) {
            Err(_) => Ok(()),
            Ok(()) => Err(error(
                "so many places were given three times over: the control says nothing",
            )),
        }
    })?;
    require_back(back, "pages of both stores", back.both)
}

/// The pages of a model with one store, on the card and in the host's memory.
const ONE_STORE: [&str; 4] = ["--pages", "192", "--host-cache-pages", "1024"];

/// **Llama's chats, whose layers have one store of pages, go to the host's memory and come back on
/// two GPUs**: each step reads its own chat's tokens in both layers, from the half of each page
/// that a GPU has.
pub fn one_store_comes_back() -> Result<(), Error> {
    one_store_of(LLAMA, 2, &|_| Ok(()))
}

/// **The same with Llama's trained draft head**, which has rows of its own in each page. They stay
/// on the card: no copy moves them, and behind a page that came back the head begins to read where
/// it has written since.
pub fn one_store_comes_back_with_the_heads_rows() -> Result<(), Error> {
    one_store_of(LLAMA_HEAD, OF_THE_HEAD, &|written| {
        let seen = [lines(written, "HEADS 0"), lines(written, "HEADS 1")];
        println!("requests whose pages had the draft head's rows, by GPU: {seen:?}");
        let later = |l: &&str| l.starts_with("HEADS ") && !l.ends_with(" 0");
        let later = written.lines().filter(later).count();
        println!("of these {later} begin behind the first place");
        if seen.contains(&0) || later == 0 {
            return Err(error(
                "nobody looked at the draft head's rows behind a page that came back",
            ));
        }
        Ok(())
    })
}

/// The chats of `model`, which keeps `layers` layers in its one store, and what `look` finds in
/// what the server wrote.
fn one_store_of(
    model: &str,
    layers: usize,
    look: &dyn Fn(&str) -> Result<(), Error>,
) -> Result<(), Error> {
    let args = [&[OPTION, NONE, MODEL, model][..], &ONE_STORE, &AS_IT_RESTS].concat();
    let back = Cell::new(Back::default());
    went(CHATS, &args, CLIENTS, &|written, counts| {
        is_right_of(layers, written, counts)?;
        look(written)?;
        back.set(Back::of(written));
        goes_on_behind_the_answers(written)
    })?;
    println!("{CLIENTS} chats of {model}: {:?}", back.get());
    require_back(back.get(), "its pages", back.get().whole)
}

/// **The same beside draft tokens**, some right and some wrong (`story::fall_into_circles`): a page
/// that goes out has the words that count and never a wrong draft's, and a chat that is back goes
/// on with them.
#[allow(dead_code, reason = "for the program whose server takes draft tokens")]
pub fn both_stores_come_back_beside_draft_tokens() -> Result<(), Error> {
    let far = places(PLACES);
    let more = [
        &["--pages", "192", "--host-cache-pages", &far][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    let back = chats(CHATS, CLIENTS, &more, &|written, counts| {
        goes_on_behind_the_answers(written)?;
        let (tried, stood) = (
            count(counts, "draft_tokens_submitted"),
            count(counts, "draft_tokens_accepted"),
        );
        println!("draft tokens: {tried:?} tried, {stood:?} stood");
        match (tried, stood) {
            (Some(tried), Some(stood)) if stood > 100 && tried > stood + 100 => Ok(()),
            _ => Err(error(
                "too few draft tokens were right, or too few wrong: this asks nothing",
            )),
        }
    })?;
    require_back(back, "pages of both stores", back.both)
}

/// Of the later questions that are longer than the window each begins behind its chat's last
/// answer: neither store lost a page of it.
fn goes_on_behind_the_answers(written: &str) -> Result<(), Error> {
    let mut could = after_the_answers(CLIENTS, CHATS, 16);
    could.sort_unstable();
    let (mut all, mut short) = (0, vec![]);
    for q in questions(written, false)?
        .iter()
        .filter(|q| q.tokens > 1_024)
    {
        // Of two questions as long the one that could begin first: a first question is none of
        // these.
        let Some((_, least)) = could.iter().find(|(tokens, _)| *tokens == q.tokens) else {
            continue;
        };
        all += 1;
        if q.kept < *least {
            short.push(format!(
                "{} words: from {} and not {least}",
                q.tokens, q.kept
            ));
        }
    }
    println!(
        "{} of {all} long later questions began behind the last answer",
        all - short.len()
    );
    if all > 0 && short.is_empty() {
        Ok(())
    } else {
        Err(error(format!(
            "of {all} long later questions some ran words again: {short:?}"
        )))
    }
}

/// **A page behind the window leaves the card with the page of the whole text**, also where the
/// card has room for every window: so who comes back never finds the one here and the other in the
/// host's memory, and gets both.
pub fn the_window_leaves_with_its_text() -> Result<(), Error> {
    let far = places(PLACES);
    let more = [
        &["--pages", "192", "--host-cache-pages", &far][..],
        &AS_IT_RESTS,
        &ALL_KEPT,
    ]
    .concat();
    let back = chats(CHATS, CLIENTS, &more, &|_, _| Ok(()))?;
    require_back(back, "pages of both stores", back.both)?;
    if back.whole > 0 {
        return Err(error(format!(
            "a chat came back with whole pages alone: {back:?}"
        )));
    }
    Ok(())
}

/// Room on the card for every whole page of [`LATER_ONES_LONG`], and for fewer windows than there
/// are chats.
const THE_WINDOW_FAR: [&[&str]; 4] = [
    &["--pages", "16384", "--host-cache-pages", "16384,8192"],
    &AS_IT_RESTS,
    &NONE_KEPT,
    &[JUDGES, "16"],
];

/// **The text is on the card and the window in the host's memory**: room on the card for every
/// whole page, and for fewer windows than there are chats. Who comes back finds pages behind the
/// window there that another had written.
///
/// Here each part of a prompt is checked, and of the steps with one token of a request one in 16:
/// checking them all takes longer than the load. The tests of the other chats in this file check
/// each.
pub fn the_text_is_near_and_the_window_far() -> Result<(), Error> {
    let back = chats(LATER_ONES_LONG, MANY, &THE_WINDOW_FAR.concat(), &|_, _| {
        Ok(())
    })?;
    require_back(back, "pages behind the window alone", back.window)?;
    require_back(
        back,
        "pages behind the window that another had written",
        back.over,
    )?;
    require_back(back, "a text longer than the window", back.long)
}

/// **Too few pages for all, on the card and in the host's memory**: the longest chat takes two
/// thirds of the card, and the host has room for one or two. Everybody is served, by his own words.
pub fn pools_too_small_for_all() -> Result<(), Error> {
    let more = [
        &["--pages", "128", "--host-cache-pages", "128,64"][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    let back = chats(CHATS, CLIENTS, &more, &|_, _| Ok(()))?;
    println!("what came back from so few places: {back:?}");
    Ok(())
}

/// **Each place of both stores is given again**: none stays with a chat that is gone, and none is
/// lost on a trip. The chats have no word in common, for pages that all of them begin with would
/// stay where they are. All get their own words and no copy fails. Whether a chat still finds its
/// text among so few places is luck, and not asked here.
pub fn each_place_is_given_again() -> Result<(), Error> {
    let far = places(FEW_PLACES);
    let few = ["--pages", "384", "--host-cache-pages", &far];
    let args = [
        &[OPTION, NONE, MODEL, GEMMA3][..],
        &few,
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    went_on(EACH_ITS_OWN, &args, SOME, false, &|written, counts| {
        is_right(written, counts)?;
        println!("{SOME} chats, {few:?}: {:?}", Back::of(written));
        given_again(written, FEW_PLACES)
    })
}

/// Whether three times as many pages went out as each of the two stores has `places`: so places are
/// given on again and again, for one lost on each trip would have emptied a store long before. That
/// every place is used says nothing: the one that was given back last goes out first, and some are
/// never needed. Each GPU has places of its own.
fn given_again(written: &str, places: [usize; 2]) -> Result<(), Error> {
    let mut all: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for l in written.lines().filter_map(|l| l.strip_prefix("COPY away ")) {
        if let [store, _page, place] = l.split(' ').collect::<Vec<_>>()[..] {
            *all.entry((store, place)).or_default() += 1;
        }
    }
    for (store, places) in [WHOLE, BEHIND].into_iter().zip(places) {
        let given: Vec<usize> = all
            .iter()
            .filter(|((of, _), _)| *of == store)
            .map(|(_, n)| *n)
            .collect();
        let (used, pages) = (given.len(), given.iter().sum::<usize>());
        println!(
            "places of the {store} store, two GPUs: {pages} pages went to {used} of {}",
            2 * places
        );
        if used > 2 * places || pages < 3 * 2 * places {
            return Err(error(format!(
                "{store}: {pages} pages to {used} of {} places",
                2 * places
            )));
        }
    }
    Ok(())
}

/// **A few pages at once each way**: a trip out has as many of each store, a record each, beside as
/// many that come back, and the path has room for all of them.
pub fn few_pages_at_once() -> Result<(), Error> {
    let far = places(PLACES);
    let more = [
        &[
            "--pages",
            "192",
            "--max-copy-pages",
            "4",
            "--host-cache-pages",
            &far,
        ][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    let back = chats(CHATS, CLIENTS, &more, &|_, _| Ok(()))?;
    require_back(back, "pages of both stores", back.both)
}

/// **Clients that are gone while their pages come**: each later question comes twice, and the first
/// time its client leaves some milliseconds behind it. No page was given on before the end of its
/// copy, and all others read their own.
pub fn clients_leave_while_their_pages_come() -> Result<(), Error> {
    let far = places(PLACES);
    let more = [
        &[
            "--pages",
            "192",
            "--max-copy-pages",
            "16",
            "--host-cache-pages",
            &far,
        ][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    let left = Cell::new(0);
    let back = chats(
        Begin {
            leaves: true,
            ..CHATS
        },
        CLIENTS,
        &more,
        &|written, _| {
            let ran: std::collections::BTreeSet<&str> = written
                .lines()
                .filter(|l| l.starts_with("REC "))
                .flat_map(|l| l.split(' ').skip(3).filter_map(|r| r.split(':').next()))
                .collect();
            let came = written
                .lines()
                .filter_map(|l| l.strip_prefix("REQ ")?.split(' ').next());
            left.set(came.filter(|r| !ran.contains(r)).count());
            Ok(())
        },
    )?;
    println!("left before they had run a word: {}", left.get());
    if left.get() == 0 {
        return Err(error("nobody left before his first word"));
    }
    require_back(back, "pages of both stores", back.both)
}

/// So many prompts at once of so many words each: six windows, so that each is read in several
/// records, and all have more pages behind their windows than that store has.
const LONG_ONES: u64 = 8;
const LONG_WORDS: u64 = 6_000;
/// The words asked for behind each question, and those that a client says behind the first answer.
const LONG_ASKS: u64 = 8;
const LONG_SAYS: u64 = 40;

/// Word `k` of long text `i`.
pub fn long_word(i: u64, k: u64) -> u64 {
    1 + (i * 97 + k * k % 787 + k / 5) % 800
}
/// The second question behind the first one, `text`, and its answer.
fn long_again(i: u64, mut text: Vec<u64>, answer: Vec<u64>) -> Vec<u64> {
    text.extend(answer);
    text.extend((0..LONG_SAYS).map(|k| 1 + (i * 31 + k * 3) % 800));
    text
}
fn long_prompt(i: u64) -> Vec<u64> {
    (0..LONG_WORDS).map(|k| long_word(i, k)).collect()
}
/// All words of each long text that the model takes in.
pub fn long_texts() -> Vec<Vec<u64>> {
    let one = |i: u64| {
        let first = long_prompt(i);
        let answer = crate::sampler::tokens(&first, LONG_ASKS);
        let mut all = long_again(i, first, answer);
        let last = crate::sampler::tokens(&all, LONG_ASKS);
        all.extend(last);
        all
    };
    (0..LONG_ONES).map(one).collect()
}

/// **Long prompts side by side, each asked twice**: every one has its answer, by its own words'
/// pages, though they have more pages behind their windows than the store has.
pub fn long_prompts_side_by_side() -> Result<(), Error> {
    let more = [
        &["--pages", "4000", "--host-cache-pages", "8192,4096"][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    let mut server = command(&[&[OPTION, NONE, MODEL, GEMMA3], &more[..]].concat())?;
    server.env("CORAL_HOST_STEP_US", "10000");
    let running = listening(server)?;
    let at = &running.at;
    let chat = |i: u64| {
        let first = long_prompt(i);
        let answer = answered(at, &first, LONG_ASKS)?;
        answered(at, &long_again(i, first, answer), LONG_ASKS)
    };
    let all: Vec<Result<Vec<u64>, Error>> = std::thread::scope(|s| {
        let sent: Vec<_> = (0..LONG_ONES).map(|i| s.spawn(move || chat(i))).collect();
        sent.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(error("a panic"))))
            .collect()
    });
    nobody_for_a_while();
    let (said, _code, written) = running.ended()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(error("no counts"))?;
    is_right(&written, counts)?;
    if all.iter().any(Result::is_err) {
        return Err(error("a long prompt has no answer, or another one"));
    }
    if lines(&written, "COPY away window") == 0 {
        return Err(error("no page behind a window went to the host's memory"));
    }
    Ok(())
}

/// A chat that writes a long answer, and prompts that go in beside it one after the other: each is
/// read in two pieces, a full step's and one that fits into a step of 1,024 or of 2,048 rows,
/// behind the first piece's pages.
const WRITER: u64 = 60;
const WRITER_WORDS: u64 = 300;
const WRITER_ASKS: u64 = 600;
/// The last one is read in two full steps and one of 1,024 rows: the first piece of a prompt has no
/// page before it that could be a wrong one.
const BESIDE: [u64; 5] = [3_332, 4_282, 3_352, 4_302, 5_748];

fn writer() -> Vec<u64> {
    (0..WRITER_WORDS).map(|k| long_word(WRITER, k)).collect()
}
fn beside(i: usize) -> Vec<u64> {
    (0..BESIDE[i])
        .map(|k| long_word(WRITER + 1 + i as u64, k))
        .collect()
}
/// The texts of these chats with their answers.
pub fn divided_texts() -> Vec<Vec<u64>> {
    let with_answer = |mut text: Vec<u64>, n: u64| {
        let answer = crate::sampler::tokens(&text, n);
        text.extend(answer);
        text
    };
    let all = (0..BESIDE.len()).map(|i| with_answer(beside(i), LONG_ASKS));
    all.chain([with_answer(writer(), WRITER_ASKS)]).collect()
}

/// What the pretend card wrote of these chats under the fault `plant`. Each step is as full as it
/// goes: by the times of the steps, as the target has it, a busy host decides which sizes there
/// are, and one of them may judge nobody.
fn beside_a_writer(plant: &str) -> Result<(String, String), Error> {
    let mut server = command(&[OPTION, plant, MODEL, GEMMA3_BY_ARRIVAL, "--pages", "4000"])?;
    server.env("CORAL_HOST_STEP_US", "10000");
    let running = listening(server)?;
    let at = &running.at;
    let heard = std::thread::scope(|s| {
        let long = s.spawn(move || answered(at, &writer(), WRITER_ASKS).map(drop));
        std::thread::sleep(std::time::Duration::from_millis(300));
        let short =
            (0..BESIDE.len()).try_for_each(|i| answered(at, &beside(i), LONG_ASKS).map(drop));
        let writes_on = !long.is_finished();
        long.join().unwrap_or_else(|_| Err(error("a panic")))?;
        short?;
        writes_on.then_some(()).ok_or(error(
            "the long answer ended before the prompts did: this asks nothing",
        ))
    });
    nobody_for_a_while();
    let (said, _code, written) = running.ended()?;
    heard?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(error("no counts"))?;
    Ok((written, counts.clone()))
}

/// **In a step of 1,024 rows, in one of 2,048 and in one of 2,432, whose requests two launches of a
/// layer divide, every request reads its own chat's pages**, the writer's by the launch for few
/// rows and the prompt's by the other. A launch at one of the sizes that judged nobody is red: the
/// card that ran it was not looked at.
pub fn divided_steps_read_their_own_pages() -> Result<(), Error> {
    let (written, counts) = beside_a_writer(NONE)?;
    is_right(&written, &counts)?;
    for (size, launch) in DIVIDED
        .into_iter()
        .flat_map(|(_, size)| [(size, PAIR), (size, UNIFIED)])
    {
        let of = in_divided(size, launch);
        let seen = [0, 1].map(|gpu| lines(&written, &format!("DIVIDED {gpu} {of}")));
        println!("{of}: {seen:?} requests judged on the two GPUs");
        if seen.contains(&0) {
            return Err(error(format!("{of}: nobody was judged, {seen:?}")));
        }
    }
    Ok(())
}

/// **The first page of each request is another one in the divided steps of one size**: both
/// launches of that size are red by its name, and nothing else is.
fn a_divided_step_reads_a_wrong_page((plant, size): (&str, usize)) -> Result<(), Error> {
    let (written, _) = beside_a_writer(plant)?;
    if lines(&written, "MADE ") == 0 {
        return Err(error("the fault was never made"));
    }
    let faults: Vec<&str> = written
        .lines()
        .filter(|l| l.starts_with("FAULT "))
        .collect();
    let named = [PAIR, UNIFIED].map(|launch| in_divided(size, launch));
    let seen = named
        .clone()
        .map(|of| faults.iter().filter(|l| l.ends_with(&of)).count());
    let other = faults
        .iter()
        .find(|l| !named.iter().any(|of| l.ends_with(of)));
    println!("{plant}: {seen:?} lines by the two launches, another fault: {other:?}");
    if seen.contains(&0) || other.is_some() {
        return Err(error(format!("{plant}: {seen:?}, and {other:?}")));
    }
    Ok(())
}
pub fn a_wrong_page_in_a_step_of_1024_rows() -> Result<(), Error> {
    a_divided_step_reads_a_wrong_page(DIVIDED[0])
}
pub fn a_wrong_page_in_a_step_of_2048_rows() -> Result<(), Error> {
    a_divided_step_reads_a_wrong_page(DIVIDED[1])
}
pub fn a_wrong_page_in_a_step_of_2432_rows() -> Result<(), Error> {
    a_divided_step_reads_a_wrong_page(DIVIDED[2])
}

/// Chats whose client goes on behind its first question with other words than the server said: so
/// many, the words of the answer, which are more pages than the last one of the prompt, and those
/// that the client says.
const CHANGED_ONES: u64 = 16;
const CHANGED_ANSWER: u64 = 120;
const CHANGED_SAYS: u64 = 300;

/// The first question of such a chat, with a length of its own. That of one ends with a page.
fn changed_first(i: u64) -> Vec<u64> {
    (0..3_000 + 37 * i).map(|k| long_word(40 + i, k)).collect()
}
/// The second question: the first one and other words than its answer, from the first of them on.
fn changed_again(i: u64) -> Vec<u64> {
    let mut text = changed_first(i);
    let said = crate::sampler::tokens(&text, 1);
    text.push(1 + said.first().map_or(0, |w| w % 800));
    text.extend((1..CHANGED_SAYS).map(|k| 1 + (i * 31 + k * 3) % 800));
    text
}
/// The answers of the chats that ask an earlier question again, in tokens: more pages than their
/// clients ever send back.
const EARLIER_ANSWER: u64 = 520;
/// The third question of such a chat: the second one, and other words than its answer.
fn changed_third(i: u64) -> Vec<u64> {
    let mut text = changed_again(i);
    let said = crate::sampler::tokens(&text, 1);
    text.push(1 + said.first().map_or(0, |w| w % 800));
    text.extend((1..CHANGED_SAYS).map(|k| 1 + (i * 53 + k * 7) % 800));
    text
}
/// The texts of each such chat, with the longest answers.
pub fn changed_texts() -> Vec<Vec<u64>> {
    let with_answer = |mut text: Vec<u64>, n: u64| {
        let answer = crate::sampler::tokens(&text, n);
        text.extend(answer);
        text
    };
    (0..CHANGED_ONES)
        .flat_map(|i| {
            [
                with_answer(changed_first(i), EARLIER_ANSWER),
                with_answer(changed_again(i), EARLIER_ANSWER),
                with_answer(changed_third(i), EARLIER_ANSWER),
            ]
        })
        .collect()
}

/// How many of these chats began their second question at their first one's last whole page, on a
/// server with the options `more`. Every page that a step read was its own text's.
fn began_at_the_prompts_end(more: &[&str]) -> Result<usize, Error> {
    let few = ["--pages", "1200", "--host-cache-pages", "4096,4096"];
    let log = changed_ones_ask(
        "10000",
        &[&few[..], more].concat(),
        &[(changed_first, CHANGED_ANSWER), (changed_again, LONG_ASKS)],
    )?;
    let mut whole = 0;
    for i in 0..CHANGED_ONES {
        let first = changed_first(i).len() as u64;
        let q = log
            .iter()
            .find(|q| q.tokens == first + CHANGED_SAYS)
            .ok_or(error("a second question is not in the log"))?;
        println!(
            "{more:?}: a prompt of {first} words, and its other end begins at {}",
            q.kept
        );
        whole += usize::from(q.kept == first / 16 * 16);
    }
    Ok(whole)
}

/// These chats ask `rounds`, each a question and the tokens of its answer, on a server with the
/// options `more` whose steps take `step_us`: what its log says of each question. All ask one
/// before anybody asks the next: so each chat rests while others take its pages. Every page that a
/// step read was its own text's.
fn changed_ones_ask(
    step_us: &str,
    more: &[&str],
    rounds: &[(fn(u64) -> Vec<u64>, u64)],
) -> Result<Vec<Question>, Error> {
    let mut server = command(
        &[
            &[OPTION, NONE, MODEL, GEMMA3, JUDGES, "16"],
            &AS_IT_RESTS[..],
            &NONE_KEPT,
            more,
        ]
        .concat(),
    )?;
    server.env("CORAL_HOST_STEP_US", step_us);
    let running = listening(server)?;
    let at = &running.at;
    let all = |ask: fn(u64) -> Vec<u64>, n: u64| -> Result<(), Error> {
        std::thread::scope(|s| {
            let sent: Vec<_> = (0..CHANGED_ONES)
                .map(|i| s.spawn(move || answered(at, &ask(i), n).map(drop)))
                .collect();
            sent.into_iter()
                .try_for_each(|t| t.join().unwrap_or_else(|_| Err(error("a panic"))))
        })
    };
    let asked = rounds.iter().try_for_each(|(ask, n)| all(*ask, *n));
    nobody_for_a_while();
    let (said, _code, written) = running.ended()?;
    let counts = said
        .iter()
        .find(|l| l.starts_with("coral-server: counts "))
        .ok_or(error("no counts"))?;
    is_right(&written, counts)?;
    asked?;
    questions(&written, false)
}

/// **An earlier question asked again finds its text**, two questions later, in a host that is full
/// and after each text has left the card: its window's copies give their places by their age, and
/// the pages of answers that no client sent back are older. Put first, as those of an earlier
/// prompt whose end nobody remembers were, they are gone.
///
/// The three questions copy 3,260 to 3,340 pages of the window's store. 3,260 places, less those
/// that are kept free for the next copy, make some 130 to 210 of them give. The oldest are the
/// answers' of the chats that left the card before the second questions came, some 260: an answer
/// whose text leaves later counts as used then. Played six times each: by age 15 of 15 chats find
/// their first question, and 10 to 12 where an earlier end is put first.
pub fn an_earlier_question_is_found_again() -> Result<(), Error> {
    let room = [
        "--keep-prompt-ends",
        "host",
        "--pages",
        "3000",
        "--host-cache-pages",
        "12000,3260",
    ];
    let log = changed_ones_ask(
        "3000",
        &room,
        &[
            (changed_first, EARLIER_ANSWER),
            (changed_again, EARLIER_ANSWER),
            (changed_third, EARLIER_ANSWER),
            (changed_first, LONG_ASKS),
        ],
    )?;
    let (mut found, mut could, mut last_ends) = (0, 0, 0);
    for i in 0..CHANGED_ONES {
        let first = changed_first(i).len() as u64;
        let of = |tokens: u64| log.iter().filter(move |q| q.tokens == tokens);
        let (once, again) = (of(first).count(), of(first).next_back());
        let again = again.filter(|_| once == 2).ok_or(error(format!(
            "chat {i}: {once} questions of {first} words, and 2 were asked"
        )))?;
        // One prompt ends with a page. Its last token runs again, so it goes on a page sooner, and
        // the window before that place begins a page before all that was copied.
        if first % 16 != 0 {
            could += 1;
            found += u64::from(again.kept == first / 16 * 16);
        }
        println!(
            "chat {i}: {first} words, asked again it goes on at {}",
            again.kept
        );
        // Each next question begins where the prompt before it ended.
        last_ends += [first, first + CHANGED_SAYS]
            .iter()
            .filter(|before| of(*before + CHANGED_SAYS).any(|q| q.kept == *before / 16 * 16))
            .count() as u64;
    }
    let said = format!(
        "of {could} chats {found} found their first question again, and {last_ends} of {} next questions the one before",
        2 * CHANGED_ONES
    );
    println!("{said}");
    if (found, could, last_ends) == (could, CHANGED_ONES - 1, 2 * CHANGED_ONES) {
        Ok(())
    } else {
        Err(error(said))
    }
}

/// **A chat goes on behind its last prompt with pages that came back from the host**, where its
/// client says other words than the server did (`--keep-prompt-ends host`). Control: without the
/// option the window's pages there had no copy, and once they are gone from the card the prompt is
/// read anew.
pub fn a_changed_answer_goes_on_behind_the_prompt() -> Result<(), Error> {
    let (with, without) = both(
        || began_at_the_prompts_end(&["--keep-prompt-ends", "host"]),
        || began_at_the_prompts_end(&[]),
    )?;
    println!("of {CHANGED_ONES} chats {with} began behind their last prompt with the option, {without} without it");
    if with as u64 == CHANGED_ONES && without < with / 2 {
        Ok(())
    } else {
        Err(error(format!("{with} and {without} of {CHANGED_ONES}")))
    }
}

/// **The chats with the fault `plant`**: it was made, and the first thing that is wrong has the
/// name `name`, and behind it `store`. A run without a wrong page, or with another first, is red.
fn is_red(plant: &str, name: &str, store: &str) -> Result<(), Error> {
    let far = places(PLACES);
    let more = [
        &["--pages", "192", "--host-cache-pages", &far][..],
        &AS_IT_RESTS,
        &NONE_KEPT,
    ]
    .concat();
    is_red_in((CHATS, CLIENTS, &more), plant, name, store)
}

/// The same in the load of so many chats that begin so, on a server with such options.
fn is_red_in(
    (begin, clients, more): (Begin, u64, &[&str]),
    plant: &str,
    name: &str,
    store: &str,
) -> Result<(), Error> {
    is_red_of(GEMMA3, (begin, clients, more), plant, name, store)
}

/// Whether the watch's line `first` tells of page `made`, which the plant left out, though no copy
/// brought any page of the chat: all others were on the card still, so it was the only one to come
/// back, and there is no half of a restore to speak of. How many pages have left by then is a
/// matter of time. Of any other page, of more than one, or beside a copy that came, it is another
/// fault.
fn left_out_alone(first: &str, plant: &str, made: &str) -> bool {
    let near = match plant {
        SHORT_BEHIND => true,
        SHORT_WHOLE => false,
        _ => return false,
    };
    first
        .strip_prefix("FAULT ")
        .and_then(|l| l.strip_prefix(ANOTHER))
        .is_some_and(|l| {
            l.contains(&format!(" places, 1 pages, [({near}, "))
                && l.contains(&format!(", {made})]; copies wrote 0 and 0 of its pages"))
        })
}

/// What [`left_out_alone`] takes, and what it refuses.
pub fn a_page_left_out_alone_is_known_by_its_number() -> Result<(), Error> {
    let line = |pages: &str, wrote: &str| {
        format!("FAULT {ANOTHER}: chat 5 on GPU 0 behind 496 places, {pages}; copies wrote {wrote} of its pages")
    };
    let one = line("1 pages, [(false, 30, 20)]", "0 and 0");
    let asked = [
        (true, one.as_str(), SHORT_WHOLE, "20"),
        (false, one.as_str(), SHORT_WHOLE, "21"),
        (false, one.as_str(), SHORT_WHOLE, "0"),
        (false, one.as_str(), SHORT_BEHIND, "20"),
        (false, one.as_str(), MOVED_WHOLE, "20"),
        (
            false,
            &line("2 pages, [(false, 29, 7), (false, 30, 20)]", "0 and 0"),
            SHORT_WHOLE,
            "20",
        ),
        (
            false,
            &line("1 pages, [(false, 30, 20)]", "1 and 0"),
            SHORT_WHOLE,
            "20",
        ),
        (
            false,
            &format!("FAULT {HALF_WHOLE}: chat 5"),
            SHORT_WHOLE,
            "20",
        ),
    ];
    for (want, first, plant, made) in asked {
        if left_out_alone(first, plant, made) != want {
            return Err(error(format!(
                "not {want} of {plant}, page {made}: {first}"
            )));
        }
    }
    Ok(())
}

/// The same of `model`.
fn is_red_of(
    model: &str,
    (begin, clients, more): (Begin, u64, &[&str]),
    plant: &str,
    name: &str,
    store: &str,
) -> Result<(), Error> {
    let args = [&[OPTION, plant, MODEL, model], more].concat();
    let (first, made) = (Cell::new(None), Cell::new(None));
    let heard = went(begin, &args, clients, &|written, _| {
        if lines(written, "MADE ") == 0 {
            return Err(error("the fault was never made"));
        }
        made.set(
            written
                .lines()
                .find_map(|l| l.strip_prefix("MADE "))
                .map(str::to_string),
        );
        for each in [
            HALF_BEHIND,
            HALF_WHOLE,
            ELSEWHERE_BEHIND,
            ELSEWHERE_WHOLE,
            ANOTHER,
            HEADS_ROWS,
            EARLY,
            GIVEN,
        ] {
            println!(
                "{plant}: {} lines: {each}",
                lines(written, &format!("FAULT {each}"))
            );
        }
        let before = written
            .lines()
            .take_while(|l| !l.starts_with("MADE "))
            .filter(|l| l.starts_with("ALIKE "));
        println!(
            "{plant}: {} copies before it brought words that their page had already",
            before.count()
        );
        first.set(
            written
                .lines()
                .find(|l| l.starts_with("FAULT "))
                .map(str::to_string),
        );
        Ok(())
    });
    let (first, made) = (first.take(), made.take().unwrap_or_default());
    if first
        .as_deref()
        .is_some_and(|l| left_out_alone(l, plant, &made))
    {
        println!("{plant}: red as it should be, the one page that was to come back: {first:?}");
        return Ok(());
    }
    match first
        .as_deref()
        .and_then(|l| l.strip_prefix("FAULT ")?.strip_prefix(name))
    {
        Some(behind) if behind.contains(store) => {
            println!("{plant}: red as it should be: {first:?}");
            Ok(())
        }
        _ => Err(error(format!(
            "{plant}: not {name:?} but {first:?}; {heard:?}"
        ))),
    }
}
/// Of Llama's one store on two GPUs: a page that no copy brought, one at another place of its chat,
/// and a step before the copy's end.
pub fn a_page_of_one_store_is_missing() -> Result<(), Error> {
    one_store_is_red(LLAMA, SHORT_WHOLE, HALF_WHOLE)
}
pub fn a_page_of_one_store_comes_back_elsewhere() -> Result<(), Error> {
    one_store_is_red(LLAMA, MOVED_WHOLE, ELSEWHERE_WHOLE)
}
pub fn a_step_reads_one_store_before_the_copys_end() -> Result<(), Error> {
    one_store_is_red(LLAMA, TOLD_EARLY, EARLY)
}
/// Of Llama with its draft head: the head reads places of a page that came back.
pub fn the_heads_first_position_is_forgotten() -> Result<(), Error> {
    one_store_is_red(LLAMA_HEAD, FIRST_FORGOTTEN, HEADS_ROWS)
}
fn one_store_is_red(model: &str, plant: &str, name: &str) -> Result<(), Error> {
    let more = [&ONE_STORE[..], &AS_IT_RESTS].concat();
    is_red_of(model, (CHATS, CLIENTS, &more), plant, name, "")
}
pub fn a_page_behind_the_window_is_missing() -> Result<(), Error> {
    is_red(SHORT_BEHIND, HALF_BEHIND, "")
}
pub fn a_page_of_the_whole_store_is_missing() -> Result<(), Error> {
    is_red(SHORT_WHOLE, HALF_WHOLE, "")
}
pub fn a_page_behind_the_window_comes_back_elsewhere() -> Result<(), Error> {
    is_red(MOVED_BEHIND, ELSEWHERE_BEHIND, "")
}
/// The same where the window alone comes back, and the text lies on the card
/// ([`the_text_is_near_and_the_window_far`]).
pub fn a_far_window_comes_back_elsewhere() -> Result<(), Error> {
    let load = (LATER_ONES_LONG, MANY, &THE_WINDOW_FAR.concat()[..]);
    is_red_in(load, MOVED_BEHIND, ELSEWHERE_BEHIND, "")
}
pub fn a_page_of_the_whole_store_comes_back_elsewhere() -> Result<(), Error> {
    is_red(MOVED_WHOLE, ELSEWHERE_WHOLE, "")
}
/// The host hears of the end of a copy out while the card still reads the page behind the window:
/// whoever has it next writes under the copy.
pub fn a_window_page_is_given_on_before_its_copys_end() -> Result<(), Error> {
    is_red(WINDOW_OUT_EARLY, GIVEN, BEHIND)
}
/// The host hears of the end of every copy that brings a page back while it runs: a step reads a
/// page that is not there yet.
pub fn a_step_reads_before_the_copys_end() -> Result<(), Error> {
    is_red(TOLD_EARLY, EARLY, "")
}
