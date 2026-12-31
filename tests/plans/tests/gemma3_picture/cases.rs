//! Many clients: side by side, after a cached beginning, short of pages and short of places for
//! pictures.
use crate::chats::{chat, chats, published, Chat};
use crate::seen::{AskedRow, Event};
use crate::served::{opened, run, serve, ServeOutcome, Small};
use crate::server::Shares;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::gemma3::PAGE_ROWS;
use coral_test_plans::picture_cpu::{model, plans_of, PLACES, VOCAB, WITH_A_SMALL_ONE};

const CACHED: Small = Small {
    shares: Shares::Pages,
    ..Small::PLAIN
};

fn right(ran: &ServeOutcome, asked: &[Chat]) {
    println!(
        "{} chats, {:?}, {} words found, {} records short of pages",
        asked.len(),
        ran.went,
        ran.found,
        ran.short
    );
    assert_eq!(ran.wrong(asked), vec![], "{} asked", asked.len());
}

/// What `asked` hears with room for 16 pictures, everybody alone: for chats that no published
/// answer is known of, by the server that hears all the published ones.
fn alone(asked: Vec<Chat>) -> Vec<Chat> {
    let ran = serve(&Small::PLAIN, &asked, |_| None);
    asked
        .into_iter()
        .zip(ran.heard)
        .map(|(c, (tokens, _))| Chat { tokens, ..c })
        .collect()
}

/// **Everybody at once**: records have rows of several requests, some with a picture's rows and
/// some without. Each picture is computed once for all who bring it.
#[test]
fn all_chats_side_by_side_hear_the_published_tokens() {
    let all: Vec<Chat> = chats()
        .into_iter()
        .chain(published(true))
        .chain(published(false))
        .collect();
    for small in [Small::PLAIN, CACHED] {
        let ran = serve(&small, &all, |c| Some(if c < 9 { 0 } else { c - 8 }));
        right(&ran, &all);
        assert!(
            (2..6).contains(&ran.went.aux_input_batches),
            "{} pictures computed, and two are asked about",
            ran.went.aux_input_batches
        );
    }
}

/// **With a smaller plan for records with a picture every chat hears the same tokens**, one after
/// the other and side by side, and each record that fits in it goes by it: no row of a wider one
/// runs empty for it.
#[test]
fn a_small_plan_for_a_picture_hears_the_published_tokens() {
    let small = Small {
        reads: WITH_A_SMALL_ONE,
        ..Small::PLAIN
    };
    let plans = plans_of(
        &model().expect("a model"),
        small.pages,
        small.units,
        small.reads,
        &|_| (),
    )
    .expect("plans");
    let steps_of = |q: u32| {
        if let PlanRole::Using(b) = &plans.plans[q as usize].role {
            Some(b.tokens)
        } else {
            None
        }
    };
    let all: Vec<Chat> = chats()
        .into_iter()
        .chain(published(true))
        .chain(published(false))
        .collect();
    for beside in [false, true] {
        let ran = serve(&small, &all, |c| {
            beside.then_some(if c < 9 { 0 } else { c - 8 })
        });
        right(&ran, &all);
        // Of the records with a picture's row, and of those of a text that goes there for its few
        // rows.
        let (mut by, mut texts) = ([0, 0], 0);
        for e in &ran.events {
            let Event::Sent { plan, rows } = e else {
                continue;
            };
            let Some(steps) = steps_of(*plan) else {
                continue;
            };
            // A row without an input takes in the token that it was given last.
            let tokens: u32 = rows
                .iter()
                .map(|(_, r)| r.input.map_or(1, |(lo, hi)| hi - lo))
                .sum();
            assert_eq!(
                steps == 6,
                tokens <= 6,
                "{tokens} words went by a plan of {steps}"
            );
            let reads = |(q, r): &(u64, AskedRow)| {
                let prompt = &all[(*q - ran.first) as usize].prompt;
                r.input.is_some_and(|(lo, hi)| {
                    (lo..hi).any(|i| prompt.get(i as usize).is_some_and(|w| *w >= VOCAB))
                })
            };
            if rows.iter().any(reads) {
                by[usize::from(steps == 8)] += 1;
            } else {
                assert_eq!(steps, 6, "a text by a wide plan of pictures");
                texts += 1;
            }
        }
        println!(
            "SMALL PLAN: {} records with a picture's row by the plan of 6, {} by those of 8; {texts} of text alone",
            by[0], by[1]
        );
        assert!(texts > 0, "no text took the small plan");
        assert!(
            by[0] > 0 && by[1] > 0,
            "one of the two was never taken: {by:?}"
        );
    }
}

/// **Two requests with one picture**: it is computed once.
#[test]
fn two_requests_with_one_picture_compute_it_once() {
    let two = [chat("in the middle"), chat("over the end of a record")];
    assert_eq!(two[0].pictures, two[1].pictures);
    let ran = serve(&Small::PLAIN, &two, |_| Some(0));
    right(&ran, &two);
    assert_eq!(ran.went.aux_input_batches, 1);
}

/// **A second question about a picture**, after a beginning that the prefix cache has: nothing of
/// the beginning runs again, and the picture is computed once.
#[test]
fn a_second_question_goes_on_after_the_cached_picture() {
    let first = chat("over the end of a record");
    // The picture's last row is that before this one.
    let after = first
        .prompt
        .iter()
        .rposition(|w| *w >= VOCAB)
        .expect("a picture")
        + 1;
    for (next, whole) in [
        ("a longer question behind the same beginning", true),
        ("another question behind the same picture", false),
    ] {
        let two = [first.clone(), chat(next)];
        let ran = serve(&CACHED, &two, |_| None);
        right(&ran, &two);
        assert_eq!(ran.went.aux_input_batches, 1, "{next}");
        assert!(ran.found > 0, "{next}: nothing was found");
        assert!(
            !whole || ran.found >= after as u64,
            "{next}: the picture ran again, {} words found",
            ran.found
        );
    }
}

/// How many tokens of `c` need not run when it is asked again: the whole pages of all but its last
/// token, and where those end inside a picture the whole pages in front of it.
fn goes_on_after(c: &Chat) -> u64 {
    let page = PAGE_ROWS as usize;
    let inside = |at: usize| c.prompt.get(at).is_some_and(|w| *w > VOCAB);
    let mut end = (c.prompt.len() - 1) / page * page;
    while inside(end) {
        let first = c.prompt[..end]
            .iter()
            .rposition(|w| *w == VOCAB)
            .expect("the picture begins");
        end = first / page * page;
    }
    end as u64
}

/// **The same chat asked again goes on after all of its beginning**, its pictures too, also where
/// the window of the first token that runs covers a picture: in the published model it always does.
/// With an answer of one token, and with the whole one.
#[test]
fn the_same_chat_again_goes_on_after_its_pictures() {
    let mut lost = vec![];
    for c in chats().into_iter().chain(published(true)) {
        for tokens in [1, c.tokens.len()] {
            let c = Chat {
                tokens: c.tokens[..tokens].to_vec(),
                ..c.clone()
            };
            let two = [c.clone(), c.clone()];
            let ran = serve(&CACHED, &two, |_| None);
            assert_eq!(ran.wrong(&two), vec![], "{}", c.shape);
            let want = goes_on_after(&c);
            println!(
                "AGAIN {}, {} words, an answer of {tokens}: {} found, {want} can be",
                c.shape,
                c.prompt.len(),
                ran.found
            );
            if ran.found != want {
                lost.push((c.shape.clone(), c.prompt.len(), tokens, ran.found, want));
            }
        }
    }
    assert!(
        lost.is_empty(),
        "shape, words, answer, found, right: {lost:?}"
    );
}

/// **A chat after a picture that ended a shorter one is kept too.** The first chat's last whole
/// page ends inside the picture, so the second one, which has more tokens behind the same picture,
/// begins in front of it and runs those rows again. Its pages stand beside the first one's, with
/// the same tokens: whoever asks the second one again goes on after all of its beginning.
#[test]
fn a_longer_chat_after_a_picture_that_ended_a_shorter_one_is_kept() {
    let long = chat("over the end of a record");
    // Five tokens, the mark, the picture on rows 6 to 9 and the token behind it: the last whole
    // page of its prompt ends at row 8.
    let short = Chat {
        shape: "short".into(),
        prompt: long.prompt[..11].to_vec(),
        ..long.clone()
    };
    let short = Chat {
        tokens: alone(vec![short.clone()])[0].tokens[..1].to_vec(),
        ..short
    };
    let three = [short, long.clone(), long.clone()];
    let ran = serve(&CACHED, &three, |_| None);
    right(&ran, &three);
    let (found, could) = (ran.found, 4 + goes_on_after(&long));
    println!("{found} words found by the second and the third chat, {could} could be");
    assert_eq!((found, could), (20, 20));
}

/// **The same tokens with another picture find nothing of the first one's**, for all texts and in
/// both orders.
#[test]
fn the_same_tokens_with_another_picture_hear_their_own() {
    let all = chats();
    for two in all.chunks(2).take(7) {
        for two in [[&two[0], &two[1]], [&two[1], &two[0]]] {
            let two = two.map(Clone::clone);
            assert!(two[0].prompt == two[1].prompt && two[0].tokens != two[1].tokens);
            let ran = serve(&CACHED, &two, |_| None);
            right(&ran, &two);
            let first = two[0].prompt.iter().position(|w| *w >= VOCAB);
            assert!(
                ran.found <= first.expect("a picture") as u64,
                "{} words found",
                ran.found
            );
        }
    }
}

/// **Short of pages**: four chats have more tokens than the store has room for, so one that has
/// begun gives its pages back and later runs its tokens again, the picture's among them.
///
/// It is red (`its record was refused: BadBinding`) when `submit::values` looks for the auxiliary
/// inputs of the request under the later run's number and not its client's: no proof sees a right
/// row refused.
#[test]
fn a_chat_that_was_set_aside_hears_the_published_tokens() {
    let four: Vec<Chat> = published(true)
        .into_iter()
        .filter(|c| c.prompt.len() + c.tokens.len() <= 48)
        .collect();
    let four: Vec<Chat> = four.iter().cycle().take(8).cloned().collect();
    let ran = serve(
        &Small {
            pages: [14, 97],
            ..Small::PLAIN
        },
        &four,
        |_| Some(0),
    );
    right(&ran, &four);
    assert!(ran.short > 0, "nobody was short of pages");
}

/// A chat with three pictures: that with two far apart, and a third one in the place of its last
/// words. Its answer has so many words that two of them grow by pages side by side; which words is
/// not known.
fn three(pictures: [u64; 3]) -> Chat {
    let far = chat("two far apart");
    let mut c = Chat {
        shape: format!("three: {pictures:?}"),
        pictures: pictures.to_vec(),
        tokens: vec![0; 20],
        ..far.clone()
    };
    c.prompt.extend_from_slice(&far.prompt[4..10]);
    c.prompt.extend_from_slice(&far.prompt[..3]);
    c
}

/// Serves `asked` in stores of `sizes` pages, two pictures' room, and all hear what each hears
/// alone. What happened in each: the size, where who began again, and the pictures computed.
fn in_stores(
    of: Small,
    asked: &[Chat],
    sizes: std::ops::RangeInclusive<u64>,
) -> Vec<(u64, Vec<Vec<u32>>, u64)> {
    let one = |store| {
        let ran = serve(
            &Small {
                pages: [store, 97],
                units: 2,
                ..of
            },
            asked,
            |_| Some(0),
        );
        right(&ran, asked);
        let again: Vec<Vec<u32>> = ran.began_again().into_values().collect();
        println!(
            "{store} pages: began again behind a word at {again:?}, {} pictures computed",
            ran.went.aux_input_batches
        );
        (store, again, ran.went.aux_input_batches)
    };
    sizes.map(one).collect()
}

/// So many pages have these words.
fn pages(words: usize) -> u64 {
    (words as u64).div_ceil(PAGE_ROWS)
}

/// **A chat with pictures gives way in the middle of its answer and goes on**: two chats of three
/// pictures each, in stores that hold both as they begin and not to their ends. The one that gives
/// way has said a word, and there is room for two pictures, so its later run computes one again
/// that others took the place of. Both hear what each hears alone.
///
/// It is red (`its record was refused: NotStored`) when the session lets a request's pictures go
/// while its later run still needs them.
#[test]
fn a_chat_with_pictures_gives_way_in_its_answer_and_goes_on() {
    let two = alone(vec![three([0, 1, 2]), three([3, 4, 5])]);
    let (prompt, all) = (
        two[0].prompt.len(),
        two[0].prompt.len() + two[0].tokens.len(),
    );
    let ran = in_stores(Small::PLAIN, &two, 2 * pages(prompt + 1)..=2 * pages(all));
    assert!(
        ran.iter()
            .any(|(_, again, values)| !again.is_empty() && *values > 6),
        "no later run computed a picture again: {ran:?}"
    );
}

/// **The same with the prefix cache**: a later run begins behind the pages that its first run left,
/// a whole picture in them.
#[test]
fn a_later_run_begins_behind_a_picture_that_its_first_run_left() {
    let two = alone(vec![three([0, 1, 2]), three([3, 4, 5])]);
    let (prompt, all) = (
        two[0].prompt.len(),
        two[0].prompt.len() + two[0].tokens.len(),
    );
    let first = two[0]
        .prompt
        .iter()
        .position(|w| *w == VOCAB + PLACES - 1)
        .expect("a picture") as u32;
    let ran = in_stores(CACHED, &two, 2 * pages(prompt + 1)..=2 * pages(all));
    assert!(
        ran.iter()
            .any(|(_, again, _)| again.iter().flatten().any(|at| *at > first)),
        "no later run found a picture: {ran:?}"
    );
}

/// **A chat with a picture gives way twice**, each time behind a word: beside a long answer and a
/// short one it gives way, comes back when the short one is over, and gives way again as both that
/// are left grow. In stores that hold one of them whole and not two. With the prefix cache and
/// without.
#[test]
fn a_chat_with_a_picture_gives_way_twice() {
    let of = |(j, n)| Chat {
        tokens: vec![0; n],
        ..chat("in the middle").with_pictures(&[j])
    };
    let three = alone([(0, 40), (1, 12), (2, 40)].map(of).to_vec());
    let whole = pages(three[0].prompt.len() + three[0].tokens.len());
    for small in [Small::PLAIN, CACHED] {
        let ran = in_stores(small, &three, whole + 5..=2 * whole);
        assert!(
            ran.iter()
                .any(|(_, again, _)| again.iter().any(|a| a.len() > 1)),
            "nobody gave way twice: {ran:?}"
        );
    }
}

/// **More pictures than places for them**: one request with three pictures and room for two, and
/// two requests side by side with two of their own each.
#[test]
fn more_pictures_than_places_for_them_are_computed_again() {
    let two = |a, b| Chat {
        shape: format!("two: {a}, {b}"),
        ..chat("two").with_pictures(&[a, b])
    };
    // The tiny model says the same tokens for some other pairs of pictures, so the first pair that
    // it answers otherwise is taken.
    let mut all = alone(
        [three([0, 1, 2]), two(1, 0)]
            .into_iter()
            .chain((1..9).map(|k| two(2 * k, 2 * k + 1)))
            .collect(),
    );
    assert_eq!(all[1].tokens, chat("two").tokens);
    let other = all
        .iter()
        .skip(2)
        .position(|c| c.tokens != all[1].tokens)
        .expect("a pair that changes a word")
        + 2;
    println!(
        "room for two: {}, {:?}; {}, {:?}",
        all[1].shape, all[1].tokens, all[other].shape, all[other].tokens
    );
    all.swap(2, other);
    all.truncate(3);
    let asked = all;
    let small = Small {
        units: 2,
        ..Small::PLAIN
    };
    let ran = serve(&small, &asked[..1], |_| None);
    right(&ran, &asked[..1]);
    assert_eq!(ran.went.aux_input_batches, 3);
    let ran = serve(&small, &asked[1..], |_| Some(0));
    right(&ran, &asked[1..]);
    assert!(ran.went.aux_input_batches >= 4);
    let ran = serve(&small, &asked, |_| Some(0));
    right(&ran, &asked);
}

/// **The same picture again after 40 others**, which all took a place since: it is computed again,
/// and the answer is the same.
#[test]
fn a_picture_asked_again_after_forty_others_is_right() {
    let c = chat("in the middle");
    let mut asked = vec![c.clone()];
    asked.extend((100..140).map(|j| c.with_pictures(&[j])));
    asked.push(c.clone());
    let mut s = opened(&Small::PLAIN);
    let ran = run(&mut s, &asked, |_| None);
    assert_eq!((&ran.heard[0].0, &ran.heard[41].0), (&c.tokens, &c.tokens));
    assert_eq!(ran.went.aux_input_batches, 42);
    let others = ran.heard[1..41].iter().filter(|h| h.0 != c.tokens).count();
    println!("{others} of 40 other pictures are answered otherwise");
    assert!(
        others > 10,
        "{others} of 40 other pictures are answered otherwise"
    );
}
