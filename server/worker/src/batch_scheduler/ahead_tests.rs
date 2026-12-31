//! **Pages that waiting prompts already hold in a sliding-window store**, over the made-up session
//! ([`Made`]): who may take them, that they are counted, and that nobody waits forever for one.
use super::*;
use coral_runtime_requests::AuxiliaryInputKind;

/// A session with a window of 16 tokens. Its sliding-window store has `windowed_pages` pages, and
/// the other store has `pages`.
fn behind_a_window(windowed_pages: usize, pages: usize) -> Made {
    let mut h = Made {
        window: Some(16),
        ..Made::new(pages)
    };
    h.pool[1] = vec![Paper::default(); windowed_pages];
    h
}

/// Leaves `texts` texts of 20 tokens in the prefix cache, which no request reads.
fn rest(h: &mut Made, scheduler: &mut BatchScheduler<Made>, texts: u32) {
    for c in 1..=texts {
        let _rests = serve(h, scheduler, &[(0, tokens(1_000 * c, 17), 4)]);
    }
}

/// **When the first store alone is short, the sliding-window store evicts no page**: a long prompt
/// waits for pages in the first one, and the sliding-window store has room for it.
#[test]
fn a_short_first_store_takes_no_page_from_behind_the_window() {
    let mut h = behind_a_window(200, 60);
    let mut scheduler = h.scheduler();
    rest(&mut h, &mut scheduler, 8);
    let kept = h.cache.values().filter(|m| m.pages[1] != GONE).count();
    serve(
        &mut h,
        &mut scheduler,
        &[(0, tokens(20_000, 5), 40), (0, tokens(30_000, 110), 2)],
    );
    assert!(
        h.did.iter().any(|d| matches!(d, Did::Room(n) if *n > 0)),
        "no page was short, of {kept} that rest"
    );
    assert!(
        !h.did.iter().any(|d| matches!(d, Did::WindowedRoom(_))),
        "pages were asked for behind the window"
    );
}

/// **A shorter piece that came later does not pass a long one**, even if it would fit now and no
/// request ends: the pages that the batch in flight will release go to whoever came first. An
/// answer, two prompts with a picture and a short prompt have request slots, and eleven of the 33
/// pages are another's. While the second request's picture runs, six pages are free: the third
/// request needs eight, and the short one six. With the end of that batch six more come back.
#[test]
fn a_long_piece_is_not_passed_while_a_batch_brings_its_pages() {
    let picture = 28;
    let mut h = behind_a_window(33, 200);
    h.pool[1].iter_mut().take(11).for_each(|p| p.readers = 1);
    let using = vec![None, None, None, None, None, h.plans[2]];
    let mut scheduler = h
        .scheduler()
        .with_values(AuxInputPlans {
            plan: 9,
            kind: AuxiliaryInputKind(0),
            units: 1,
            tokens_per_value: picture,
            reader_plan_sizes: using.clone(),
        })
        .expect("a batch takes a picture");
    h.plans = [&h.plans[..], &using[3..]].concat();
    let comes = [
        (tokens(1_000, 20), 12),
        (tokens(2_000, 11 + picture), 4),
        (tokens(3_000, picture + 2), 2),
        (tokens(4_000, 23), 2),
    ];
    let mut new = comes
        .map(|(prompt, outputs)| root(h.ask(prompt, outputs)))
        .to_vec();
    h.groups = [(2, vec![(11, 11 + picture)]), (3, vec![(0, picture)])].into();
    let (clients, mut short) = (Clients::default(), 0);
    for _ in 0..200 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        counts_no_page_too_many(&h, &scheduler, "a long piece");
        let active_requests = |q: u64| {
            scheduler
                .ones
                .iter()
                .flatten()
                .find(|o| o.req == req(q))
                .map(|o| (o.pos, o.windowed_pages))
        };
        // The second request has the ten pages of its prompt, and the third one's picture has not
        // been sent yet.
        if let (Some((_, 10)), Some(long @ (0, _)), Some(last)) =
            (active_requests(2), active_requests(3), active_requests(4))
        {
            assert_eq!(
                long,
                (0, 0),
                "the long one keeps a part of its pages, with which it cannot run"
            );
            assert_eq!(
                last,
                (0, 0),
                "the short one has pages that who came before it lacks"
            );
            assert!(
                scheduler.next.is_none(),
                "a batch without the long piece is ready"
            );
            if !scheduler.out.is_empty() {
                short += 1;
                assert_eq!(
                    (short, h.free_of(1)),
                    (1, 6),
                    "the long piece sat out one batch, and the short one had room"
                );
            }
        }
        if active_requests(3).is_some_and(|o| o.0 > 0) {
            h.pool[1]
                .iter_mut()
                .take(11)
                .filter(|p| p.tokens.is_empty())
                .for_each(|p| p.readers = 0);
        }
    }
    assert_eq!(short, 1, "the long piece sat out the batch that ran");
    assert!(
        h.asked.values().all(|a| a.ended == Some(EndWire::Done)),
        "all are served"
    );
}

/// **In the last resort no request leaves pages to one before it.** The page lists of two prompts
/// still name pages before their windows and have places for five more, so neither can run, though
/// the pool lacks no page. With a smaller piece the first one takes so many of the seven free pages
/// that the second one lacks some. If the second were held back for that, it would get its smaller
/// piece again and again.
#[test]
fn a_plan_of_smaller_pieces_comes_to_an_end() {
    let mut h = behind_a_window(20, 200);
    h.pool[1].iter_mut().take(13).for_each(|p| p.readers = 1);
    h.width = 13;
    let (mut scheduler, clients) = (h.scheduler(), Clients::default());
    h.before = 8;
    let mut new = [1_000, 2_000]
        .map(|from| root(h.ask(tokens(from, 60), 2)))
        .to_vec();
    h.asks.set(1_000);
    scheduler
        .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
        .expect("the session goes on");
    let ran: Vec<_> = scheduler
        .ones
        .iter()
        .flatten()
        .map(|o| (o.pos, o.windowed_pages))
        .collect();
    assert_eq!(
        ran,
        [(20, 5), (8, 2)],
        "each runs as far as its list and the pages go"
    );
}

/// **The sums match what the session ran**: every batch once, each prompt token that ran, and an
/// answer for each token that came. A picture's batch counts under its own name and in no plan's
/// size. The time of a batch begins when the one before it was back, so all of them together are
/// no longer than the clock went on, though the clock goes on by 5 ms at each look.
#[test]
fn the_sums_are_what_ran() {
    let picture = 28;
    let mut h = Made::new(200);
    let using = vec![None, None, None, None, None, h.plans[2]];
    let looks = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let at = std::sync::Arc::clone(&looks);
    let clock =
        move || Duration::from_millis(5 * at.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let mut scheduler = h
        .scheduler()
        .paced_by(clock, FIRST_COPIES)
        .with_values(AuxInputPlans {
            plan: 9,
            kind: AuxiliaryInputKind(0),
            units: 1,
            tokens_per_value: picture,
            reader_plan_sizes: using.clone(),
        })
        .expect("a batch takes a picture");
    h.plans = [&h.plans[..], &using[3..]].concat();
    h.groups = [(2, vec![(11, 11 + picture)])].into();
    h.unlaid = 1;
    let comes = [
        (0, tokens(1_000, 20), 6),
        (0, tokens(2_000, 11 + picture), 4),
    ];
    serve(&mut h, &mut scheduler, &comes);
    let c = scheduler.counts().expect("it counts");
    let now = c.step_sums.now();
    let all = |i: usize| now.values().map(|sums| sums[i]).sum::<u64>();
    let of_picture = now["picture"];
    assert_eq!((of_picture[0], of_picture[2], of_picture[3]), (1, 0, 0));
    assert!(of_picture[1] >= 5_000, "the picture took no time");
    assert_eq!(
        all(0),
        c.sent.load(std::sync::atomic::Ordering::Relaxed),
        "batches"
    );
    assert_eq!(all(2), 20 + 11 + u64::from(picture), "prompt tokens");
    assert_eq!(all(3), 6 + 4, "answers");
    let went_on = 5_000 * looks.load(std::sync::atomic::Ordering::Relaxed);
    assert!(all(1) <= went_on, "{} microseconds of {went_on}", all(1));
}
