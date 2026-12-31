//! **The model with both choices in a session whose stores give old pages back**
//! ([`crate::cpu_session`]): the entries of blocks and those of the index lie in a store that keeps
//! every page; the rows for the window and the rows that entries are made of lie in two stores
//! behind a window, whose pages leave a request that reads them no more. The index takes the best 5
//! of its entries, so it leaves some out from the sixth block of 4 tokens on, as the published one
//! does from its 513th on.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
//!
//! **What this says of the index**: the plan that the builder makes of the graph, run by the
//! engine's own session, reads the entries, scales and rows that the graph names, in exact tokens
//! against a walk of the graph. What it does not say is how a card's kernel is bound to its
//! buffers: these are the CPU's contracts, and the plan verifier asks that of a card's.
use crate::cpu_session::prefix::Sharer;
use crate::cpu_session::{with_stores_numbered, Live, Small, Store, REQUEST_SLOTS};
use crate::published::{max_abs_difference, result_with_words};
use crate::session::{run_prompt, prompt, side_by_side, walk_goes_on, walk_says, ALIKE};
use crate::walk::{Fault, Input, Walk};
use coral_model_deepseek4::graph::own;
use coral_operator_values::math::largest;
use coral_plan_schema::graph::RegisteredOp;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::deepseek4::{by_leaf, weights, Tiny, V4Library, V4Rule};
use coral_test_plans::made_up::Kernels;

/// The prompt, and the tokens behind it: together more than three pages of 128, and no more than
/// the table's four. A session keeps 64 tokens at the most that nobody has fetched.
const PROMPT: usize = 340;
const TOKENS: usize = 60;
/// The pages of the store that keeps every page, and of each that gives old ones back: less than
/// the whole text fills.
const PAGES: [u64; 3] = [13, 3, 3];

/// The tiny model whose index takes `chosen` entries.
fn of(chosen: u64) -> Tiny {
    Tiny {
        chosen,
        ..Tiny::of(4)
    }
}

/// Opens the model over its three stores and gives `run` the session.
fn opened(of: &Tiny, run: impl FnOnce(Live<'_, V4Library<Kernels>, V4Rule>)) {
    opened_with(of, PAGES, run);
}

/// The same with so many pages in each store.
fn opened_with(of: &Tiny, pages: [u64; 3], run: impl FnOnce(Live<'_, V4Library<Kernels>, V4Rule>)) {
    let (held, model) = (of.stored(), of.with_windows());
    let numbers = |name: &str| {
        held.get(name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
            .clone()
    };
    let plans = of.plans_in(&model, pages.to_vec()).expect("plans");
    let regions = |store: u64| {
        (0..)
            .zip(&model.regions)
            .filter(|(_, r)| r.store == store)
            .map(|(n, _)| n)
            .collect()
    };
    let stores = plans.built.stores.iter().map(|s| Store {
        table: s.table.clone(),
        regions: regions(s.store),
        pages: s.units,
        size: of.table(),
        back: s.back.map(|n| n as u32),
        told: true,
    });
    let (stores, data): (Vec<Store>, _) =
        (stores.collect(), model_of(model.reference.data.clone()));
    assert_eq!(
        stores.iter().filter(|s| s.back == Some(128)).count(),
        2,
        "two stores behind the window"
    );
    let small = Small {
        plans,
        model: data,
        weights: &numbers,
        apart: &[],
        page_rows: of.page_rows,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    with_stores_numbered::<V4Library<Kernels>, V4Rule, _, _>(small, true, run);
}

#[test]
fn the_plans_of_three_stores_are_accepted() {
    let of = of(5);
    let model = of.with_windows();
    let plans = of.plans_in(&model, PAGES.to_vec()).expect("plans");
    verify_plan::<V4Library<Kernels>>(&model_of(model.reference.data), &plans.deployment)
        .unwrap_or_else(|e| panic!("{e:?}"));
}

/// **A text longer than the stores behind the window have pages for says what the walk says that
/// keeps everything**, to its last token, and holds no more pages there than they have.
#[test]
fn a_text_past_the_window_says_what_the_walk_says_and_gives_its_pages_back() {
    let session = || {
        let (mut heard, mut held) = (None, vec![]);
        opened(&of(5), |mut live| {
            live.held = vec![(0, 0); PAGES.len()];
            heard = Some(run_prompt(&mut live, PROMPT, TOKENS));
            held = live.held.clone();
            live.close();
        });
        (heard.expect("an answer"), held)
    };
    let ((tokens, logits), ((heard, given), held)) =
        side_by_side(|| walk_says(&of(5), PROMPT, TOKENS), session);
    let off = [0, 1].map(|i| max_abs_difference(&logits[i], &given[i]));
    println!("three stores: the first and the last logits are up to {off:?} from the walk's; pages {held:?}");
    assert_eq!(heard, tokens);
    assert!(off.iter().all(|x| *x < ALIKE), "{off:?}");
    // Every page is back, and the most that were out: four of the one store, fewer of the others.
    let mut most: Vec<usize> = held.iter().map(|(now, most)| most + 100 * now).collect();
    most.sort_unstable();
    assert!(most[2] == 4 && most[1] <= 3, "{held:?}");
}

/// **What the index leaves out counts there too**: behind the same text a session with an index
/// that takes 6 entries ends with other logits than the walk with one of 5.
#[test]
fn past_the_window_a_sixth_entry_gives_other_logits() {
    let session = || {
        let mut more = None;
        opened(&of(6), |mut live| {
            more = Some(run_prompt(&mut live, PROMPT, TOKENS).1);
            live.close();
        });
        more.expect("an answer")
    };
    let ((_, logits), more) = side_by_side(|| walk_says(&of(5), PROMPT, TOKENS), session);
    assert!(
        max_abs_difference(&more[1], &logits[1]) > 100.0 * ALIKE,
        "the sixth entry counts for nothing"
    );
}

/// Two texts and the tokens behind them. The first is behind its 24th block of 4 tokens, the second
/// in its 16th, so the index of 5 leaves most out.
const PROMPT_LENGTHS: [usize; 2] = [97, 62];
const MORE: usize = 24;

/// **Two texts side by side, each prompt in pieces, say what the walk says of each alone.** By
/// pieces of 4 tokens a block closes with the last token of a step; by 2 and 3 also with its first
/// and inside it; and the two texts stand at other places of their blocks, so that each has its own
/// list of entries in one step.
#[test]
fn two_texts_in_pieces_read_the_entries_of_their_own_index() {
    let of = of(5);
    let sessions = || {
        let mut all = vec![];
        opened_with(&of, [13, 7, 7], |mut live| {
            for piece in [4, 3, 2] {
                let mut two = PROMPT_LENGTHS.map(|n| live.admit(&prompt(n), MORE as u32));
                live.whole(&mut two, piece)
                    .unwrap_or_else(|e| panic!("pieces of {piece}: {e}"));
                all.push((piece, two.each_mut().map(|c| c.heard())));
            }
            live.close();
        });
        all
    };
    let alone = |at: usize| (walk_says(&of, PROMPT_LENGTHS[at], MORE).0, true);
    let (first, (second, all)) = side_by_side(|| alone(0), || side_by_side(|| alone(1), sessions));
    let want = [first, second];
    assert_ne!(want[0], want[1]);
    assert_eq!(all.len(), 3);
    for (piece, heard) in all {
        assert_eq!(heard, want, "pieces of {piece}");
    }
}

/// What the walk in 32 bits says in the two turns of a chat, `said` tokens behind `first` and
/// [`MORE`] behind these and `then`: one walk, which goes on.
fn walk_two_turns(of: &Tiny, first: &[u32], said: usize, then: &[u32]) -> [Vec<u32>; 2] {
    let m = of.model();
    let mut walk = Walk::in_32_bits(&m, &by_leaf(&m, &weights(&m)));
    let mut best = |t: &u32| {
        largest(
            &walk.step(u64::from(*t), &|_, _, _| None)[m.step.logits.0 as usize],
            1,
        )[0] as u32
    };
    let mut turn = |asked: &[u32], count: usize| {
        let mut tokens = vec![asked.iter().map(&mut best).last().expect("a prompt")];
        while tokens.len() < count {
            tokens.push(best(&tokens[tokens.len() - 1]));
        }
        tokens
    };
    let one = turn(first, said);
    let two = turn(&[&one[said - 1..], then].concat(), MORE);
    [one, two]
}

/// **A chat goes on behind pages that the cache kept**: its second prompt is the first one, its
/// answer and some tokens more, and it begins behind the first page. So the entries of 32 blocks
/// come from another request's steps, and the index chooses among them and those that this one
/// writes.
#[test]
fn a_chat_that_goes_on_reads_the_entries_of_its_first_turn() {
    let of = of(5);
    let (first, then) = (prompt(150), prompt(11));
    let session = || {
        let mut heard = None;
        opened_with(&of, [13, 7, 7], |live| {
            let mut live = live.with_a_cache();
            let mut one = Sharer {
                client: live.admit(&first, 20),
                found: 0,
            };
            live.run(&mut one, 8)
                .unwrap_or_else(|e| panic!("the first turn: {e}"));
            let (said, done) = one.client.heard();
            assert!(live.offer() > 0, "a page comes into the cache");
            let two = live.admit(&[&first[..], &said[..], &then[..]].concat(), MORE as u32);
            let mut two = live
                .after_the_cache(two)
                .unwrap_or_else(|e| panic!("the look: {e}"));
            assert_eq!(two.found, 128, "the tokens of the first page are found");
            live.run(&mut two, 3)
                .unwrap_or_else(|e| panic!("the second turn: {e}"));
            heard = Some([(said, done), two.client.heard()]);
            live.nothing_is_lost().unwrap_or_else(|e| panic!("{e}"));
            live.close();
        });
        heard.expect("two turns")
    };
    let (want, heard) = side_by_side(|| walk_two_turns(&of, &first, 20, &then), session);
    assert_eq!(heard, want.map(|tokens| (tokens, true)), "the two turns");
}

/// How the index may be bound wrongly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wrong {
    Nothing,
    /// Each entry with the scale of the one beside it.
    ScaleBeside,
    /// Each entry as the row in front of its block's last one left it, from the step behind it on.
    RowBefore,
    /// The newest entries in the place of the best.
    Latest,
    /// Every entry is read.
    NoIndex,
}

/// The logits behind `text`, by the walk in 32 bits, with the index `wrong`.
fn logits_with(of: &Tiny, text: &[u32], wrong: Wrong) -> Vec<f64> {
    let m = of.model();
    let mut walk = Walk::in_32_bits(&m, &by_leaf(&m, &weights(&m)));
    let fault = |_: usize, op: &RegisteredOp, ins: &[Input]| match wrong {
        Wrong::ScaleBeside if op.id == own::BLOCK_CHOICE_PART && !ins[3].is_empty() => {
            let mut ins = ins.to_vec();
            ins[3].rotate_left(1);
            Some(result_with_words(op, &ins, &[]))
        }
        // The result of each part has its newest entries, with a better score for a newer one.
        Wrong::Latest if op.id == own::BLOCK_CHOICE_PART => {
            let (chosen, [each, parts, part]) = (
                op.attributes[3] as usize,
                [op.attributes[5], op.attributes[6], op.attributes[7]],
            );
            let own = (0..ins[2].len() as u64)
                .rev()
                .filter(|j| j / each % parts == part)
                .take(chosen);
            let mut result: Vec<f64> = own.map(|j| j as f64).collect();
            result.resize(chosen, -1.0);
            result.extend_from_within(..);
            result[chosen..].iter_mut().for_each(|score| *score += 1.0);
            Some(result)
        }
        Wrong::NoIndex if op.id == own::ATTEND_BLOCKS && op.attributes[6] != 0 => {
            Some(result_with_words(op, &ins[..8], &[(6, 0)]))
        }
        _ => None,
    };
    let fault: Fault = &fault;
    let entries: Vec<_> = m
        .layers
        .iter()
        .filter_map(|l| l.attention.index)
        .flat_map(|i| i.entry)
        .collect();
    assert_eq!(entries.len() % 2, 0);
    assert!(!entries.is_empty(), "the model has an index");
    let mut last = vec![];
    for (at, token) in text.iter().enumerate() {
        last = walk.step(u64::from(*token), fault)[m.step.logits.0 as usize].to_vec();
        if wrong == Wrong::RowBefore && at % 4 == 3 {
            for part in &entries {
                let before = walk.kept_at(part.0, at - 1).clone();
                *walk.kept_at(part.0, at) = before;
            }
        }
    }
    last
}

/// **Each wrong binding would be seen here**: with the scale of the entry beside, the row in front,
/// the newest entries for the best, or no index, the logits behind the first of the texts are
/// others by far more than a session may lie from the walk. Control: with nothing wrong they are
/// the walk's.
#[test]
fn a_wrong_entry_scale_row_or_choice_gives_other_logits() {
    let of = of(5);
    let text = prompt(PROMPT_LENGTHS[0]);
    let every = [
        Wrong::Nothing,
        Wrong::ScaleBeside,
        Wrong::RowBefore,
        Wrong::Latest,
        Wrong::NoIndex,
    ];
    let (right, all) = std::thread::scope(|threads| {
        let (of, text) = (&of, &text);
        let walks = every.map(|wrong| threads.spawn(move || logits_with(of, text, wrong)));
        let right = walk_goes_on(of, text, 1).1[0].clone();
        (right, walks.map(|walk| walk.join().expect("a walk")))
    });
    assert_eq!(max_abs_difference(&all[0], &right), 0.0);
    for (wrong, logits) in every.into_iter().zip(&all).skip(1) {
        let off = max_abs_difference(logits, &right);
        println!("the index with {wrong:?}: the logits are up to {off:.1e} away");
        assert!(off > 100.0 * ALIKE, "{wrong:?} is not seen: {off:.1e}");
    }
}
