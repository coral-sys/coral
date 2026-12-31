//! The steps that a run takes for a plan.
use super::*;

/// The other step of a plan needs no more pages than the one beside which it is taken, with states
/// and their one long request too: it is taken on the pages that were given back for that.
#[test]
fn the_other_step_needs_no_more_pages() {
    let sizes = [
        (1, 1),
        (1, 16),
        (1, 512),
        (2, 2),
        (4, 4),
        (8, 8),
        (32, 32),
        (6, 128),
        (8, 128),
        (16, 128),
        (32, 128),
    ];
    let sizes = [
        &sizes[..],
        &[(8, 192), (32, 256), (32, 384), (32, 512), (32, 2048)],
    ]
    .concat();
    for s in [false, true]
        .into_iter()
        .flat_map(|recurrent_states| steps::steps(&sizes, recurrent_states, 16))
    {
        for s in std::iter::once(s.clone()).chain(steps::beside(&s, 16)) {
            let Some(o) = steps::other(&s) else {
                assert_eq!(s.rows(), 1, "no other step for {s:?}");
                continue;
            };
            assert!(o.size == s.size && o != s, "{o:?}");
            for cells in [16, 32, 64] {
                assert!(
                    o.pages(cells) <= s.pages(cells),
                    "{cells} rows a page: {o:?} beside {s:?}"
                );
            }
        }
    }
}

/// **One table alone may stay old beside the others of a further step**: the attention's old
/// lengths beside the new starts are a batch in the first of them, and its old starts beside the
/// new lengths in the second. Under the other order of the requests alone neither is one.
#[test]
fn a_further_step_has_the_lengths_or_the_starts_alone_other() {
    let rows = |s: &steps::Step| {
        s.requests
            .iter()
            .map(|(all, before)| all - before)
            .collect::<Vec<_>>()
    };
    let lens = |s: &steps::Step| s.requests.iter().map(|r| r.0).collect::<Vec<_>>();
    // Of `n` rows in all, each request with no more than its length: what the entry facts say of
    // starts and lengths.
    let batch = |lens: &[usize], rows: &[usize]| lens.iter().zip(rows).all(|(all, n)| n <= all);
    let sizes = [
        (1, 1),
        (1, 512),
        (2, 2),
        (32, 32),
        (2, 128),
        (8, 128),
        (16, 128),
        (32, 256),
        (32, 512),
        (32, 2048),
    ];
    for (cells, recurrent_states) in [(16, false), (16, true), (64, false), (64, true)] {
        for s in steps::steps(&sizes, recurrent_states, cells) {
            for s in std::iter::once(s.clone()).chain(steps::beside(&s, cells)) {
                let further = steps::others(&s, cells);
                if s.requests.len() == 1 || s.rows() == s.requests.len() {
                    assert_eq!(further, [], "{s:?}");
                    continue;
                }
                let [lengths, starts] = further.as_slice() else {
                    panic!("{cells} rows a page, {s:?}: {further:?}")
                };
                for o in [lengths, starts] {
                    assert!(
                        o.size == s.size
                            && o.rows() == s.rows()
                            && o.requests.len() == s.requests.len(),
                        "{o:?}"
                    );
                    assert!(o.requests.iter().all(|(all, before)| all > before), "{o:?}");
                    let pages = |x: &steps::Step| {
                        lens(x)
                            .iter()
                            .map(|n| n.div_ceil(cells))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(pages(o), pages(&s), "{o:?}");
                }
                assert_eq!(rows(lengths), rows(&s));
                let same = lens(lengths)
                    .iter()
                    .zip(lens(&s))
                    .filter(|(a, b)| **a == *b)
                    .count();
                assert!(same * 4 <= s.requests.len(), "{same} lengths as in {s:?}");
                assert!(
                    lens(starts) == lens(&s) && rows(starts) != rows(&s),
                    "{starts:?}"
                );
                assert!(
                    batch(&lens(&s), &rows(lengths)) && batch(&lens(starts), &rows(&s)),
                    "{s:?}"
                );
            }
        }
    }
    let wide = steps::steps(&[(32, 512)], false, 16).remove(0);
    let other = steps::other(&wide).expect("another order");
    assert!(
        !batch(&lens(&wide), &rows(&other)) || !batch(&lens(&other), &rows(&wide)),
        "{wide:?}"
    );
}

/// A step whose requests go on from states that stay fills its plan, begins every row at a page's
/// end, and gives each request that has a page and a row more a state to leave on its way.
#[test]
fn a_step_from_states_that_stay_begins_at_pages() {
    for (size, running, long) in [
        ((1, 1), false, 0),
        ((32, 32), true, 0),
        ((32, 64), false, 0),
        ((32, 96), false, 1),
        ((32, 512), false, 2),
        ((1, 512), false, 1),
    ] {
        let s = steps::aside(size, running, 64);
        assert!(
            s.rows() == size.1
                && s.requests.len() <= size.0
                && s.size == size
                && s.running == running,
            "{s:?}"
        );
        assert!(
            s.requests
                .iter()
                .all(|(_, before)| *before > 0 && before % 64 == 0)
                && !steps::alike(&s),
            "{s:?}"
        );
        assert_eq!(
            s.requests
                .iter()
                .filter(|(all, before)| all - before > 64)
                .count(),
            long,
            "{s:?}"
        );
    }
}

/// On a target of 64 rows a page too a request that goes on reads a page before the one that it
/// writes, in the full step and in the part one; no two requests are alike in length or start.
#[test]
fn a_request_that_goes_on_has_an_earlier_page_on_every_target() {
    let sizes = [
        (1, 512),
        (2, 128),
        (8, 128),
        (32, 128),
        (32, 512),
        (32, 2048),
    ];
    for (cells, recurrent_states) in [(16, false), (16, true), (64, false), (64, true)] {
        let begins = |s: &steps::Step| s.requests.iter().all(|r| r.1 == 0);
        for s in steps::steps(&sizes, recurrent_states, cells)
            .into_iter()
            .filter(|s| !begins(s))
        {
            for s in [Some(s.clone()), steps::part(&s, cells)]
                .into_iter()
                .flatten()
            {
                assert!(
                    s.requests.iter().any(|r| r.1 > cells),
                    "{cells} rows a page: {s:?}"
                );
                assert!(s.requests.len() == 1 || !steps::alike(&s), "{s:?}");
            }
        }
    }
    // One token a request: with several pages of rows before some of them, by the target's page.
    let most = |cells| {
        steps::full(32, 32, 0, cells)
            .requests
            .iter()
            .map(|r| r.1 / cells)
            .max()
    };
    assert!(
        most(16) >= Some(2) && most(64) >= Some(2),
        "{:?} {:?}",
        most(16),
        most(64)
    );
}

/// **A plan that takes no token of a prompt gets running requests alone**: each has rows before it
/// in the full step and in every further one, so each has its state. The same size of a plan that
/// takes prompts has one that begins, in the full step of several requests and beside that of one.
#[test]
fn a_plan_of_running_requests_gets_no_other() {
    // The last two are those of a server that tries draft tokens: several rows of a request, and no
    // token of a prompt.
    let sizes = [(1, 1), (2, 2), (4, 4), (8, 8), (32, 32), (8, 32), (16, 32)];
    for cells in [16, 64] {
        for (takes, begins) in [(false, 0), (true, sizes.len())] {
            let all = steps::steps_of(&sizes.map(|size| (size, takes)), true, cells);
            let with_one = |full: &&steps::Step| {
                let further = steps::beside(full, cells);
                let more = further
                    .iter()
                    .chain(std::iter::once(*full))
                    .filter_map(steps::other)
                    .collect::<Vec<_>>();
                std::iter::once(*full)
                    .chain(&further)
                    .chain(&more)
                    .any(|s| s.requests.iter().any(|r| r.1 == 0))
            };
            assert_eq!(
                all.iter().filter(with_one).count(),
                begins,
                "{cells} rows a page, prompts: {takes}"
            );
            assert!(
                all.iter()
                    .all(|s| s.requests.len() == 1 || !steps::alike(s)),
                "{all:?}"
            );
        }
    }
}

/// **In a step over draft tokens alone each request has the same number of rows**, its last token
/// and draft tokens: a server takes no more of a request there than a row for each. Planted: the
/// step of the same size for a plan that takes prompts has a request with more, and one with a
/// single row.
#[test]
fn a_step_over_draft_tokens_alone_gives_each_request_as_many_rows() {
    for (size, each) in [
        ((1, 4), 4),
        ((2, 8), 4),
        ((4, 16), 4),
        ((24, 96), 4),
        ((32, 128), 4),
        ((4, 24), 6),
    ] {
        for cells in [16, 64] {
            let of = |s: &steps::Step| {
                s.requests
                    .iter()
                    .map(|(all, before)| all - before)
                    .collect::<Vec<_>>()
            };
            let full = steps::full_of(size, true, 0, cells);
            assert!(
                of(&full).iter().all(|n| *n == each) && full.requests.len() == size.0,
                "{full:?}"
            );
            assert!(
                full.requests.iter().all(|r| r.1 > cells) && !steps::alike(&full),
                "{full:?}"
            );
            let other = steps::other(&full).expect("another step");
            assert!(of(&other).iter().all(|n| *n == each), "{other:?}");
            let prompts = of(&steps::full_of(size, false, 0, cells));
            assert!(
                size.0 == 1 || prompts.iter().any(|n| *n > each) && prompts.contains(&1),
                "{prompts:?}"
            );
        }
    }
}

/// **A step over draft tokens alone whose plan takes more rows of a request than an equal share
/// deals its rows unevenly**: one request has as many as the plan takes, and with enough requests
/// each count from one to that many stands in the step. As many requests and rows as before, no two
/// requests alike, and the requests' other order is another step. Planted: the equal share has one
/// count alone.
#[test]
fn a_step_over_draft_tokens_alone_has_requests_of_every_count_of_rows() {
    let rows = |s: &steps::Step| {
        s.requests
            .iter()
            .map(|(all, before)| all - before)
            .collect::<Vec<_>>()
    };
    for (size, most, first) in [
        ((2, 8), 9, vec![7, 1]),
        ((4, 16), 9, vec![9, 1, 5, 1]),
        ((8, 32), 9, vec![9, 1, 8, 2, 7, 3, 1, 1]),
        ((24, 96), 9, vec![9, 1, 8, 2, 7, 3, 6, 4, 5, 5]),
        ((32, 128), 9, vec![9, 1, 8, 2, 7, 3, 6, 4, 5, 5]),
        ((8, 24), 4, vec![4, 1, 3, 2]),
    ] {
        for cells in [16, 64] {
            let even = steps::full_of(size, true, 0, cells);
            let step = steps::uneven(&even, most, cells);
            assert_eq!(rows(&step)[..first.len()], first, "{step:?}");
            assert!(
                (step.size, step.requests.len(), step.rows(), step.running)
                    == (size, size.0, size.1, true)
                    && rows(&step).iter().all(|n| (1..=most).contains(n)),
                "{step:?}"
            );
            assert!(
                step.requests.iter().all(|r| r.1 > cells) && !steps::alike(&step),
                "{step:?}"
            );
            let every = |s: &steps::Step| (1..=most).all(|n| rows(s).contains(&n));
            assert_eq!(
                (every(&even), every(&step)),
                (false, size.0 >= most),
                "{size:?}"
            );
            assert_ne!(steps::other(&step).as_ref(), Some(&step));
        }
    }
    // As it was: a share of all rows that the plan takes of a request, a row a request, one request
    // alone, and a plan that takes prompts.
    for (size, running, most) in [
        ((4, 16), true, 4),
        ((32, 128), true, 4),
        ((8, 8), true, 9),
        ((1, 4), true, 9),
        ((4, 16), false, 9),
    ] {
        let step = steps::full_of(size, running, 0, 64);
        assert_eq!(steps::uneven(&step, most, 64), step);
    }
}

/// **A step beside prompts has a short request with a state after each of its rows**, as many as
/// the plan takes, in as many rows as before and with no two requests alike. Planted: the step as
/// it was laid has none in the larger plans, where the only short request has one row.
#[test]
fn a_step_beside_prompts_has_a_short_request_with_every_row() {
    let every = |s: &steps::Step| {
        s.requests
            .iter()
            .any(|(all, before)| *before > 0 && all - before == 4)
    };
    for (size, had) in [
        ((32, 96), true),
        ((32, 512), false),
        ((32, 1280), false),
        ((32, 8192), false),
    ] {
        let full = steps::full_of(size, false, 96, 64);
        let step = steps::with_short(&full, 4);
        assert_eq!(
            (every(&full), every(&step)),
            (had, true),
            "{size:?}: {step:?}"
        );
        assert!(
            step.rows() == full.rows() && !steps::alike(&step),
            "{step:?}"
        );
        assert_eq!(steps::with_short(&step, 4), step);
    }
}

/// **A plan for prompts has a step of few rows with a neighbour among them.** Planted: a kernel
/// whose row takes the number of the row beside it where the live rows do not fill one block of 16,
/// and is right with more. It passes the full step and the one of three quarters of its rows, so a
/// run without a smaller one would call it right.
#[test]
fn a_kernel_that_lets_a_neighbour_in_among_few_rows_is_run_so() {
    let lets_in = |s: &steps::Step| s.requests.len() > 1 && s.rows() < 16;
    for (cells, recurrent_states) in [(16, false), (16, true), (64, false), (64, true)] {
        for (size, prompts) in [
            ((2, 128), true),
            ((32, 64), true),
            ((32, 256), true),
            ((32, 4096), true),
            ((8, 32), false),
        ] {
            let full = &steps::steps_of(&[(size, prompts)], recurrent_states, cells)[0];
            assert!(
                ![Some(full.clone()), steps::part(full, cells)]
                    .iter()
                    .flatten()
                    .any(lets_in),
                "{full:?}"
            );
            let further = steps::beside(full, cells);
            assert!(
                further.iter().any(lets_in),
                "the planted kernel is passed at {size:?}, {cells} rows a page"
            );
        }
    }
}

/// **A plan for prompts of several requests has a step in which a row's neighbour can come in over
/// a gap.** Planted: a faulty scorer of DeepSeek-V4's index. Of four GPUs each has an entry for a
/// row only from its own page on, 128 tokens a page and GPU; a block shares out runs of 256
/// entries, steps over a row without one, and has fetched the input of the row behind each row
/// before it knows. It is told only where the row that gets the wrong input has more than 512
/// entries of 4 tokens. Every other step of the plan passes it, on each GPU. With fewer rows than
/// blocks no block has two, and it is right.
#[test]
fn a_kernel_that_fetches_a_row_without_entries_is_run_so() {
    // The rows of `s` that get another request's input on GPU `gpu`: each row's request, and its
    // tokens up to its own.
    let wrong = |s: &steps::Step, gpu: usize| {
        let of = |(r, (all, before)): (usize, &(usize, usize))| {
            (*before..*all).map(move |at| (r, at + 1))
        };
        let rows: Vec<(usize, usize)> = s.requests.iter().enumerate().flat_map(of).collect();
        let entries = |tokens: usize| (0..tokens / 4).filter(|e| e / 32 % 4 == gpu).count();
        let runs: Vec<usize> = rows.iter().map(|x| entries(x.1).div_ceil(256)).collect();
        let (all, mut row, mut left, mut told) = (
            runs.iter().sum::<usize>(),
            0,
            runs.first().copied().unwrap_or(0),
            0,
        );
        for block in 0..132 {
            // The last blocks have one run more, as the kernel's own plan deals them.
            let mut share = all / 132 + usize::from(block >= 132 - all % 132);
            // The row whose input was fetched last, once a row has been begun.
            let mut fetched = None;
            while share > 0 {
                while left == 0 {
                    row += 1;
                    left = runs[row];
                }
                if fetched.is_some_and(|f: usize| f != row && rows[f].0 != rows[row].0)
                    && rows[row].1 >= 2_052
                {
                    told += 1;
                }
                let took = share.min(left);
                (share, left, fetched) = (share - took, left - took, Some(row + 1));
            }
        }
        told
    };
    for (cells, recurrent_states) in [(16, false), (16, true), (64, false), (128, false)] {
        for size in [
            (3, 256),
            (3, 512),
            (3, 2_048),
            (8, 512),
            (32, 256),
            (32, 512),
            (32, 1_024),
            (32, 2_048),
            (32, 4_096),
        ] {
            let full = &steps::steps(&[size], recurrent_states, cells)[0];
            let between =
                steps::between(full, cells).expect("a step with short texts between long ones");
            assert_eq!(
                (between.size, between.rows()),
                (size, size.1),
                "{between:?}"
            );
            assert!(!steps::alike(&between), "{between:?}");
            // A short one in front of a long one, between two, two in a row and behind the last,
            // where the plan takes so many.
            let long: Vec<bool> = between
                .requests
                .iter()
                .map(|(_, before)| *before >= 2_560)
                .collect();
            let all = [false, true, false, true, false, false, true, false];
            assert_eq!(
                long,
                if size.0 < 8 { &all[1..4] } else { &all[..] },
                "{between:?}"
            );
            assert!(
                between
                    .requests
                    .iter()
                    .zip(&long)
                    .all(|((n, _), long)| *long || *n < 128),
                "{between:?}"
            );
            // GPU 0 has an entry from 4 tokens on, so it is wrong only behind a shorter text than
            // that.
            assert_eq!(
                [1, 2, 3].map(|gpu| wrong(&between, gpu) > 0),
                [true; 3],
                "{between:?}"
            );
            let others = std::iter::once(full.clone())
                .chain(steps::beside(full, cells))
                .filter(|s| *s != between);
            for s in others {
                assert_eq!([0, 1, 2, 3].map(|gpu| wrong(&s, gpu)), [0; 4], "{s:?}");
            }
        }
    }
    // A plan of running requests, of two, or of a row each has none.
    for (size, prompts) in [
        ((8, 128), false),
        ((2, 512), true),
        ((32, 32), true),
        ((192, 192), true),
    ] {
        assert_eq!(
            steps::between(&steps::steps_of(&[(size, prompts)], false, 16)[0], 16),
            None,
            "{size:?}"
        );
    }
}

/// **A plan for prompts has a step whose last piece ends in the last place, with rows of the plan
/// behind it.** Planted: FlashInfer's gated delta rule in chunks, told the true number of chunks.
/// It stores the last block of 64 rows whole where a piece's last chunk has the last place of the
/// scratch. Every other step passes it.
#[test]
fn a_kernel_that_stores_behind_the_last_place_is_run_so() {
    // The rows behind the step's that it stores, in chunks of `chunk` rows: a chunk's place is that
    // of its request with one more for each whole chunk of the other rows before it.
    let stored_behind = |s: &steps::Step, chunk: usize| {
        let (requests, rows) = s.size;
        let places = requests + (rows - requests) / chunk;
        let (mut start, live) = (0, s.rows());
        s.requests
            .iter()
            .enumerate()
            .fold(0, |behind, (r, (all, before))| {
                let n = all - before;
                let place = r.min(start) + (start - r.min(start)) / chunk + n.div_ceil(chunk) - 1;
                start += n;
                let end = (start - n) + n.next_multiple_of(64);
                behind.max(if place + 1 == places {
                    end.min(rows).saturating_sub(live)
                } else {
                    0
                })
            })
    };
    for (cells, recurrent_states) in [(16, false), (16, true), (64, false), (64, true)] {
        for (size, chunk) in [
            ((8, 8_192), 2_048),
            ((32, 12_288), 4_096),
            ((8, 16_384), 4_096),
            ((32, 16_384), 4_096),
        ] {
            let full = &steps::steps(&[size], recurrent_states, cells)[0];
            let last_place = steps::last_place(full, cells)
                .expect("a step with a long request in the last place");
            assert!(
                last_place.size == size && last_place.requests.len() == size.0,
                "{last_place:?}"
            );
            assert!(!steps::alike(&last_place), "{last_place:?}");
            assert!(
                stored_behind(&last_place, chunk) > 0,
                "{size:?}: {last_place:?}"
            );
            for s in std::iter::once(full.clone())
                .chain(steps::beside(full, cells))
                .filter(|s| *s != last_place)
            {
                assert_eq!(stored_behind(&s, chunk), 0, "{s:?}");
            }
        }
    }
    // A plan of running requests, of two, of a row each or of few rows has none.
    for (size, prompts) in [
        ((8, 128), false),
        ((2, 512), true),
        ((32, 32), true),
        ((32, 96), true),
    ] {
        assert_eq!(
            steps::last_place(&steps::steps_of(&[(size, prompts)], false, 16)[0], 16),
            None,
            "{size:?}"
        );
    }
}

/// Each way through a kernel that a plan's full step does not take has a step of its own: a prompt
/// that begins, one with 336 rows before it, and two rows on both sides of an edge between two
/// tiles of 128 keys. None is for a plan that cannot take it.
#[test]
fn each_way_that_the_full_step_does_not_take_has_a_step() {
    for (cells, recurrent_states) in [(16, false), (16, true), (64, false), (64, true)] {
        let of = |size| {
            let full = &steps::steps(&[size], recurrent_states, cells)[0];
            assert_eq!((full.requests.len(), full.rows()), size);
            let mut all = steps::beside(full, cells);
            assert!(
                all.iter()
                    .all(|s| s.size == size && s.requests.len() <= size.0 && s.rows() <= size.1),
                "{all:?}"
            );
            all.retain(|s| Some(s) != steps::part(full, cells).as_ref());
            all.into_iter().map(|s| s.requests).collect::<Vec<_>>()
        };
        assert_eq!(of((1, 128)), [[(128, 0)], [(464, 336)]]);
        // A token alone that begins: a request whose whole text is this step's, which no other plan
        // starts alone.
        assert_eq!(of((1, 1)), [[(1, 0)], [(337, 336)]]);
        // A request alone leaves one place of two empty: it is right for a plan of two, and no
        // other step of it does.
        let one = vec![(cells + 2, cells + 1)];
        assert_eq!(of((2, 2)), [vec![(129, 128), (128, 127)], one.clone()]);
        let [edge] = &of((32, 32))[..] else {
            panic!("one more step")
        };
        assert_eq!(
            (edge.len(), edge[0], edge[1]),
            (32, (129, 128), (128, 127)),
            "{edge:?}"
        );
        // The attention of a plan with one row a request takes no second one.
        assert!(
            edge.iter().all(|(all, before)| all - before == 1),
            "{edge:?}"
        );
        assert!(
            !steps::alike(&steps::Step {
                size: (32, 32),
                running: false,
                requests: edge.clone()
            }),
            "{edge:?}"
        );
        // A row that goes on after a page, and four that begin: two of them side by side are
        // neither the first nor the last of their request.
        let few = vec![(cells + 2, cells + 1), (4, 0)];
        assert_eq!(of((2, 128)), [few.clone(), one]);
        // Of a plan of more requests also the short texts between long ones, and a long one in the
        // last place.
        let [nearly_empty, between, last_place] = &of((32, 512))[..] else {
            panic!("three more steps")
        };
        assert_eq!(
            (nearly_empty, between.len(), last_place.len()),
            (&few, 8, 32)
        );
    }
}

/// A plan's smaller step that is not taken is a gap, by the reason; one that is taken, or that no
/// plan has, is none.
#[test]
fn a_smaller_step_that_is_not_taken_is_told() {
    let part = steps::part(&steps::full(1, 16, 0, 16), 16).expect("a smaller step");
    let need = part.pages(16);
    assert_eq!(steps::left_out(&part, true, need, 16, 99), None);
    assert!(
        steps::left_out(&part, true, need - 1, 16, 99).is_some_and(|x| x.contains("too few pages"))
    );
    assert!(steps::left_out(&part, false, need, 16, 99).is_some_and(|x| x.contains("--steps")));
    let longest = part.requests[0].0;
    assert_eq!(steps::left_out(&part, true, need, 16, longest), None);
    assert!(steps::left_out(&part, true, need, 16, longest - 1)
        .is_some_and(|x| x.contains("longer request")));
}

/// Each step fills its plan, with requests of uneven lengths, and with one that goes on from an
/// earlier step.
#[test]
fn a_step_fills_its_plan() {
    let sizes = [
        (1, 1),
        (2, 2),
        (8, 8),
        (32, 32),
        (1, 128),
        (2, 128),
        (8, 256),
        (8, 2048),
        (32, 512),
        (32, 2048),
        (4, 5),
    ];
    let all = steps::steps(&sizes, false, 16);
    assert_eq!(all.len(), sizes.len());
    for s in &all {
        assert_eq!((s.requests.len(), s.rows()), s.size, "{s:?}");
        assert!(s.requests.iter().all(|(all, before)| all > before), "{s:?}");
        if s.size.0 > 1 {
            assert!(s.requests.iter().any(|r| r.1 > 0), "nobody goes on: {s:?}");
            // One begins, by a prompt of several rows where the plan has more rows than requests.
            let begins = s
                .requests
                .iter()
                .find(|r| r.1 == 0)
                .unwrap_or_else(|| panic!("nobody begins: {s:?}"));
            assert!(
                begins.0 > 1 || s.size.0 == s.size.1 || s.size.1 < 2 * s.size.0,
                "{s:?}"
            );
            assert!(
                !steps::alike(s),
                "another request's length or start is right for one: {s:?}"
            );
            // Planted: the last request has the first one's length.
            let mut two = s.clone();
            let (first, last) = (s.requests[0], s.requests.len() - 1);
            two.requests[last] = (
                first.0,
                first.0 - (s.requests[last].0 - s.requests[last].1).min(first.0),
            );
            assert!(steps::alike(&two), "{two:?}");
        }
    }
    assert!(
        all.windows(2).all(|w| w[0].size.1 <= w[1].size.1),
        "small ones first"
    );
    for s in &all {
        let o = steps::other(s).unwrap_or_else(|| panic!("no other step: {s:?}"));
        assert!(
            o.size == s.size && o.requests.len() == s.size.0 && o.rows() <= s.size.1,
            "{o:?}"
        );
        assert!(
            o.pages(16) <= s.pages(16) && o.requests.iter().all(|(all, before)| all > before),
            "{o:?}"
        );
        let alike = o
            .requests
            .iter()
            .zip(&s.requests)
            .filter(|(a, b)| a == b)
            .count();
        assert!(alike * 2 <= s.size.0, "{alike} requests as in {s:?}");
    }
    // A prompt of one token has another step too, or the graph check of its step would have nothing
    // to ask by.
    let one = |all, before| steps::Step {
        size: (1, 1),
        running: false,
        requests: vec![(all, before)],
    };
    assert_eq!(
        (steps::other(&one(1, 0)), steps::other(&one(2, 1))),
        (Some(one(2, 1)), None)
    );
    assert_eq!(steps::steps(&[(1, 1), (1, 1)], false, 16).len(), 1);
    // After it a step that does not fill the plan: fewer rows, fewer requests where there are more
    // than two, and no request alone that was not. Only a plan of one or two rows has none.
    for s in &all {
        let Some(p) = steps::part(s, 16) else {
            assert!(s.rows() <= 2, "no smaller step: {s:?}");
            continue;
        };
        assert!(
            p.size == s.size && p.rows() < s.rows() && s.rows() > 2,
            "{p:?}"
        );
        assert!(p.requests.len() < s.size.0 || s.size.0 <= 2, "{p:?}");
        assert!(
            (p.requests.len() == 1) == (s.size.0 == 1) && p.rows() >= p.requests.len(),
            "{p:?}"
        );
        assert!(
            p.pages(16) <= s.pages(16),
            "{p:?} needs more pages than {s:?}"
        );
        assert!(
            p.requests.iter().all(|(all, before)| all > before) && !steps::alike(&p),
            "{p:?}"
        );
    }
    let parts: Vec<_> = all
        .iter()
        .filter_map(|s| steps::part(s, 16))
        .map(|p| (p.size, p.requests.len(), p.rows()))
        .collect();
    assert!(
        parts.contains(&((32, 512), 24, 384)) && parts.contains(&((8, 8), 6, 6)),
        "{parts:?}"
    );
    // With states one request of a wide step has 96 rows, where the others keep a row each; the
    // rows stay the plan's.
    for (size, long) in [
        ((32, 512), 96),
        ((32, 256), 96),
        ((32, 128), 96),
        ((32, 2048), 0),
        ((32, 64), 0),
        ((2, 128), 0),
    ] {
        let s = &steps::steps(&[size], true, 16)[0];
        assert_eq!((s.requests.len(), s.rows()), size, "{s:?}");
        let most = s
            .requests
            .iter()
            .map(|(all, before)| all - before)
            .max()
            .unwrap_or(0);
        assert!(long == 0 || most == long, "{size:?}: {most} rows");
        assert!(
            s.requests.iter().all(|(all, before)| all > before)
                && s.requests.iter().any(|r| r.1 == 0),
            "{s:?}"
        );
    }
    // A prompt of 32 rows that begins, and one row with 17 before it.
    assert_eq!(steps::full(2, 33, 0, 16).requests, [(32, 0), (18, 17)]);
    assert_eq!(steps::full(2, 33, 0, 16).pages(16), 2 + 2);
}

/// **The two longest requests of a step have as many pages**, on a page of 16 rows and on one of
/// 64: else the last page of the longest is a word that no other request has at its place.
#[test]
fn no_request_has_the_most_pages_alone() {
    let sizes = [
        (2, 2),
        (4, 4),
        (8, 8),
        (16, 16),
        (32, 32),
        (2, 128),
        (8, 256),
        (32, 64),
        (32, 256),
        (32, 512),
    ];
    for cells in [16, 64] {
        for recurrent_states in [false, true] {
            for s in steps::steps(
                &[&sizes[..], &[(32, 1024), (32, 2048)]].concat(),
                recurrent_states,
                cells,
            ) {
                for s in [steps::part(&s, cells), Some(s)].into_iter().flatten() {
                    let pages: Vec<usize> =
                        s.requests.iter().map(|r| r.0.div_ceil(cells)).collect();
                    let most = pages.iter().max().copied().unwrap_or(0);
                    assert!(
                        pages.iter().filter(|p| **p == most).count() > 1,
                        "{cells} rows a page: {s:?}"
                    );
                    assert!(!steps::alike(&s) && s.rows() <= s.size.1, "{s:?}");
                }
            }
        }
    }
}

/// Where a window slides, its first row lies once at a page's edge and once in its middle: in the
/// step itself or in one beside it, on no more pages and with the same live rows. A request that
/// takes in a page of rows has windows from each place of one, and one no longer than its window
/// has none that begins inside.
#[test]
fn a_window_begins_at_a_pages_edge_and_in_its_middle() {
    for (window, cells) in [(512, 16), (1024, 16), (1024, 64), (500, 16)] {
        for (all, live) in [
            (16_376, 1),
            (16_384, 1),
            (2_000, 5),
            (window + cells + 1, 1),
        ] {
            let step = steps::Step {
                size: (2, 8),
                running: false,
                requests: vec![(7, 6), (all, all - live)],
            };
            let beside = windows::edges(&step, window, cells);
            let begins: BTreeSet<usize> = [&step]
                .into_iter()
                .chain(&beside)
                .map(|s| (s.requests[1].0 - window) % cells)
                .collect();
            assert!(
                begins.is_superset(&BTreeSet::from([0, cells / 2])),
                "{window}, {cells}, {step:?}: {beside:?}"
            );
            for s in &beside {
                assert!(
                    *s != step && s.rows() == step.rows() && s.pages(cells) <= step.pages(cells),
                    "{s:?}"
                );
                assert!(
                    s.requests[1].0 > window && s.requests[0] == step.requests[0],
                    "{s:?}"
                );
            }
        }
        let of = |all, before| steps::Step {
            size: (1, 64),
            running: false,
            requests: vec![(all, before)],
        };
        assert!(
            windows::edges(&of(4_096, 4_096 - cells), window, cells).is_empty(),
            "each place is there"
        );
        assert!(
            windows::edges(&of(window, window - 1), window, cells).is_empty(),
            "no window begins inside"
        );
    }
    let words = |mask, window| [1, 32, 8, 128, mask, window, 0, 0];
    assert_eq!(
        windows::sliding("coral/attention-scaled", &words(2, 1024)),
        Some(1024)
    );
    assert_eq!(windows::sliding("coral/attention", &words(1, 0)), None);
    assert_eq!(windows::sliding("coral/matmul", &words(2, 1024)), None);

    // A window is of the keys and values alone, by the operator that reads them: a small one, of 4
    // rows, would else cut the queries' columns and the rows of every table.
    let (slides, sees_all) = (words(2, 4), words(1, 0));
    let norm = windows::Operator {
        id: "coral/rms-norm",
        words: &[],
        inputs: vec![Some(0), Some(3)],
    };
    let inputs = vec![None, Some(1), Some(2)];
    let slides = windows::Operator {
        id: "coral/attention-scaled",
        words: &slides,
        inputs,
    };
    let sees_all = windows::Operator {
        words: &sees_all,
        ..slides.clone()
    };
    assert_eq!(
        windows::windowed(&[norm.clone(), slides]),
        BTreeMap::from([(1, 4), (2, 4)])
    );
    assert_eq!(windows::windowed(&[norm, sees_all]), BTreeMap::new());
}

/// **The longest request of a step has the whole row of the table, or all pages that the others
/// leave**, so its last row is its page's last one, whichever of the two it is that ends it.
#[test]
fn the_longest_request_ends_a_page() {
    for cells in [16, 64] {
        let row = 8192 * cells;
        for (size, running) in [
            ((1, 1), false),
            ((32, 32), false),
            ((32, 32), true),
            ((1, 512), false),
            ((4, 2048), false),
        ] {
            let full = steps::full_of(size, running, 0, cells);
            let (last, others) = full.requests.split_last().expect("a request");
            let beside: usize = others.iter().map(|x| x.0.div_ceil(cells)).sum();
            // With pages for the whole row and more, with just as many, with one less, and with
            // half.
            for (pages, want) in [
                (18_076, row),
                (8192 + beside, row),
                (8191 + beside, row - cells),
                (4096 + beside, 4096 * cells),
            ] {
                let long = windows::longest(&full, row, pages, cells, 0).expect("a longer one");
                let (all, before) = *long.requests.last().expect("a request");
                assert_eq!(
                    (all, all - before),
                    (want, last.0 - last.1),
                    "{size:?}, {pages} pages of {cells}"
                );
                assert!(
                    all.is_multiple_of(cells)
                        && long.pages(cells) <= pages
                        && long.rows() == full.rows()
                );
            }
        }
    }
}

/// **A request whose last row stands near a page's end has the next page too, for the draft pass
/// behind its step**, which writes two places past it: the pages of the full steps of 32 requests
/// as a server with three draft tokens took them on a pretend card. Without a pass nothing is
/// added. The longest request leaves those places free where the pool bounds it.
#[test]
fn a_draft_pass_behind_a_step_has_its_pages() {
    for (rows, own, with_pass) in [(512, 121, 123), (12_288, 244, 245), (16_384, 307, 308)] {
        let s = steps::full(32, rows, 0, 64);
        assert_eq!(
            (
                s.pages(64),
                s.pages_with_a_pass(64, 2),
                s.pages_with_a_pass(64, 0)
            ),
            (own, with_pass, own)
        );
        let long = windows::longest(&s, 65_472, 1024, 64, 2).expect("a longer one");
        assert_eq!(
            (long.pages_with_a_pass(64, 2), long.rows()),
            (1024, s.rows()),
            "{rows}"
        );
        // Planted: laid as without a pass, it wants a page that the pool does not have.
        let blind = windows::longest(&s, 65_472, 1024, 64, 0).expect("a longer one");
        assert_eq!(
            (blind.pages(64), blind.pages_with_a_pass(64, 2) > 1024),
            (1024, true),
            "{rows}"
        );
    }
}

/// **A plan of draft tokens beside prompts gets the short requests that go on first**: the full
/// step of 32 requests and 12,288 rows has one of one row, which stands third as the step is laid.
/// Nobody is lost, a prompt that begins is no short one however few rows it has, and each kind
/// keeps its order. Control: as it is laid, the step has a piece before that request.
#[test]
fn short_requests_that_go_on_stand_before_the_pieces() {
    for (rows, most) in [(12_288, 4), (16_384, 4), (512, 4), (96, 4)] {
        let s = steps::full(32, rows, 0, 64);
        let short = |r: usize| s.requests[r].1 > 0 && s.requests[r].0 - s.requests[r].1 <= most;
        let falls = |order: &[usize]| order.windows(2).any(|w| !short(w[0]) && short(w[1]));
        let order = steps::short_first(&s.requests, most);
        assert!(!falls(&order), "{rows} rows: {order:?}");
        assert!(
            falls(&(0..32).collect::<Vec<_>>()),
            "{rows} rows: the step stands right as it is laid"
        );
        let mut all = order.clone();
        all.sort_unstable();
        assert_eq!(all, (0..32).collect::<Vec<_>>());
        for kind in [true, false] {
            assert!(order.iter().filter(|r| short(**r) == kind).is_sorted());
        }
    }
    assert_eq!(
        steps::short_first(&[(2, 0), (70, 66), (5, 1), (80, 70)], 4),
        [1, 2, 0, 3]
    );
}
