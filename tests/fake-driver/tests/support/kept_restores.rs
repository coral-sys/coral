//! **What comes back, and what may not be lost, by a server's own counts**: a state that comes
//! alone after pages which are on the card already, a client that is gone while it comes, and a
//! state whose unit another chat needs.
use crate::chats_again::{answered, asked_and_left, count, questions};
use crate::kept_judged::judge;
use crate::kept_places::{NONE, OPTION, SLOW};
use crate::kept_transfers::{own, served, stores, ANSWER, PAGE};
use std::io::Error;

/// A text with the tokens of its answer, as a step reads them.
fn told(text: &[u64], n: u64) -> Vec<i32> {
    let all = [text, &crate::sampler::tokens(text, n)].concat();
    all.iter().filter_map(|w| i32::try_from(*w).ok()).collect()
}

/// **A third chat behind the same tokens brings the state again, and no page**: the second one
/// brought the pages, which are the prefix cache's since then, and the state into a unit of its
/// own, over which it wrote. All come one behind the other, by slow copies.
///
/// `leaves`: between the two a client is gone while that state comes for him, and nothing else. He
/// ran nothing, his copy counts, and whoever comes after him has the state all the same.
pub fn a_state_comes_alone(leaves: bool) -> Result<(), Error> {
    const OTHERS: u64 = 7;
    let more = stores(8);
    let args: Vec<&str> = [OPTION, SLOW]
        .into_iter()
        .chain(more.iter().map(String::as_str))
        .collect();
    let first = own(400, 300);
    let pages = first.len() as u64 / PAGE;
    let others: Vec<Vec<u64>> = (0..OTHERS).map(|i| own(i, 520 + i)).collect();
    // Each goes on with tokens of its own, and of another number, so that a question is known by
    // its length.
    let [second, gone, third] =
        [(410, 60), (415, 61), (420, 62)].map(|(i, n)| [first.clone(), own(i, n)].concat());
    let (written, counts, code) = served(&args, &|at| {
        for one in [&first].into_iter().chain(&others).chain([&second]) {
            answered(at, one, ANSWER)?;
        }
        if leaves {
            // A piece of a slow copy takes 40 ms, and a state has several.
            asked_and_left(at, &gone, 15)?;
        }
        answered(at, &third, ANSWER).map(|_| ())
    })?;
    let texts: Vec<Vec<i32>> = others
        .iter()
        .chain([&second, &third, &first])
        .map(|p| told(p, ANSWER))
        .collect();
    let showed = judge(&written, &texts).map_err(Error::other)?;
    let each = questions(&written, leaves)?;
    let kept = |p: &[u64]| {
        each.iter()
            .find(|q| q.tokens == p.len() as u64)
            .map(|q| q.kept)
    };
    let of = |name: &str| count(&counts, name).map(|n| n as u64);
    let back = (of("cache_pages_from_host"), of("cache_states_from_host"));
    let after = (kept(&second), kept(&gone), kept(&third));
    println!("a state alone, leaves: {leaves}: {back:?} pages and states came back, behind {after:?} tokens; {showed:?}; {counts}");
    let recurrent_states = if leaves { 3 } else { 2 };
    if back != (Some(pages), Some(recurrent_states)) {
        return Err(Error::other(format!(
            "{pages} pages were to come back once and the state {recurrent_states} times: {back:?}"
        )));
    }
    if after != (Some(pages * PAGE), None, Some(pages * PAGE)) {
        return Err(Error::other(format!(
            "those who stayed were to go on behind {} tokens, and nothing to run for who left: {after:?}",
            pages * PAGE
        )));
    }
    assert_eq!(
        (code, of("cache_copies_failed")),
        (Some(0), Some(0)),
        "{counts}"
    );
    Ok(())
}

/// **A state is copied before its unit is given on**: more chats rest than the card has units for
/// their states, with pages free in plenty and places in the host's memory for all. The first one
/// comes back last, and finds its state. A server that sends a text out only as pages run short,
/// and gives units on by age alone, has lost it, and the chat runs its tokens again.
pub fn a_state_goes_out_before_its_unit() -> Result<(), Error> {
    /// The card has 79 units.
    const CHATS: u64 = 100;
    let args = [OPTION, NONE, "--pages", "600", "--host-cache-pages", "1024"];
    let chats: Vec<Vec<u64>> = (0..CHATS).map(|i| own(600 + i, PAGE + 6)).collect();
    let again = [
        chats[0].clone(),
        crate::sampler::tokens(&chats[0], ANSWER),
        own(510, 60),
    ]
    .concat();
    let (written, counts, code) = served(&args, &|at| {
        chats
            .iter()
            .chain([&again])
            .try_for_each(|p| answered(at, p, ANSWER).map(|_| ()))
    })?;
    let texts: Vec<Vec<i32>> = chats
        .iter()
        .chain([&again])
        .map(|p| told(p, ANSWER))
        .collect();
    let showed = judge(&written, &texts).map_err(Error::other)?;
    let kept = questions(&written, false)?
        .iter()
        .find(|q| q.tokens == again.len() as u64)
        .map(|q| q.kept);
    println!("{CHATS} chats rest, and the first one comes back behind {kept:?} tokens; {showed:?}; {counts}");
    if kept != Some(PAGE) {
        return Err(Error::other(format!(
            "the first chat's state was given on and is nowhere: it goes on behind {kept:?} tokens, not {PAGE}"
        )));
    }
    assert_eq!(code, Some(0), "{counts}");
    Ok(())
}

/// **A chat whose client cut what it said goes on from a state before the cut**, though all of it
/// had gone to the host's memory: a text keeps a state on its way in each stretch, and these go
/// there with their pages. Two cuts, one after each stretch's end. A server that sends a text's
/// last state alone begins both at nothing.
pub fn a_cut_text_goes_on_from_the_host() -> Result<(), Error> {
    /// The tokens of a stretch: no fewer than one record takes of a prompt.
    const EACH: u64 = 8_192;
    let each = EACH.to_string();
    let args = [
        OPTION,
        NONE,
        "--pages",
        "320",
        "--host-cache-pages",
        "1024",
        "--offload-free-divisor",
        "0",
        "--host-cache-states",
        "160",
        "--state-every-tokens",
        &each,
    ];
    let whole = own(700, 17_800);
    let others: Vec<Vec<u64>> = (0..3).map(|i| own(710 + i, 150 * PAGE + i)).collect();
    let cuts = [(17_200, 2 * EACH), (10_000, EACH)]
        .map(|(at, kept)| ([&whole[..at], &own(720, 50)].concat(), kept));
    let (written, counts, code) = served(&args, &|at| {
        // Between the cuts all of it leaves the card once more.
        let order = [&whole]
            .into_iter()
            .chain(&others)
            .chain([&cuts[0].0])
            .chain(&others)
            .chain([&cuts[1].0]);
        order
            .into_iter()
            .try_for_each(|p| answered(at, p, ANSWER).map(|_| ()))
    })?;
    let texts: Vec<Vec<i32>> = others
        .iter()
        .chain([&whole, &cuts[0].0, &cuts[1].0])
        .map(|p| told(p, ANSWER))
        .collect();
    let showed = judge(&written, &texts).map_err(Error::other)?;
    let each = questions(&written, false)?;
    let kept = cuts.each_ref().map(|(p, _)| {
        each.iter()
            .find(|q| q.tokens == p.len() as u64)
            .map(|q| q.kept)
    });
    let of = |name: &str| count(&counts, name).map(|n| n as u64);
    let recurrent_states = (of("cache_states_to_host"), of("cache_states_from_host"));
    println!("a text cut twice goes on behind {kept:?} tokens; {recurrent_states:?} states out and back; {showed:?}; {counts}");
    if kept != cuts.each_ref().map(|(_, k)| Some(*k)) || recurrent_states.1.is_none_or(|n| n == 0) {
        return Err(Error::other(format!(
            "it was to go on behind {} and {EACH} tokens, from the host's memory",
            2 * EACH
        )));
    }
    assert_eq!(
        (code, of("cache_copies_failed")),
        (Some(0), Some(0)),
        "{counts}"
    );
    Ok(())
}
