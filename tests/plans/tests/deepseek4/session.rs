//! **The tiny models from prompt to token in the engine's own session on the CPU backend**
//! ([`crate::cpu_session`]). The tokens and the logits are those that the published code gave
//! ([`crate::published`]). Blocks are of 8 tokens in the one model, so pieces of a prompt end at
//! every place of a block, and of 128 in the other.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_open::sampled;
use crate::cpu_session::{with_session, Live, Small, Store, REQUEST_SLOTS};
use crate::middles::first_other;
use crate::published::max_abs_difference;
use crate::walk::Walk;
use coral_cpu_kernels::codes;
use coral_operator_values::math::largest;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::deepseek4::{by_leaf, weights, token, Tiny, V4Library, V4Rule};
use coral_test_plans::made_up::Kernels;
use std::collections::BTreeMap;

/// The prompts that the published code was asked, by their tokens: less than a block, a token less
/// than one, one, a token more, and several blocks.
const PROMPTS: [usize; 7] = [3, 7, 8, 9, 16, 17, 41];
/// The tokens that each hears, where a test does not say another number.
const TOKENS: usize = 12;

/// What the published code says after the prompt of `n`: 64 tokens, and the logits that chose the
/// first and the last of them.
pub fn published(of: &Tiny, n: usize) -> (Vec<u32>, [Vec<f64>; 2]) {
    let all: serde_json::Value = serde_json::from_str(of.published).expect("JSON");
    let case = all["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["run"] == "wide" && c["prompt"] == n)
        .expect("the case");
    let row = |key: &str| -> Vec<f64> {
        case[key]
            .as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    };
    let tokens = row("tokens").iter().map(|t| *t as u32).collect();
    (tokens, ["first", "last"].map(row))
}

/// The first [`TOKENS`] after each of the prompts `of`, and a good end. They lie in front of any
/// that is another in 32 bits.
fn expected_answers<const N: usize>(of: [usize; N]) -> [(Vec<u32>, bool); N] {
    assert!(of
        .iter()
        .all(|n| first_other(8, *n).is_none_or(|token| token >= TOKENS)));
    let tiny = Tiny::of(8);
    of.map(|n| (published(&tiny, n).0[..TOKENS].to_vec(), true))
}

/// [`opened`] of the model with blocks of 8 tokens.
fn tiny(
    change: impl Fn(&mut BTreeMap<String, Vec<f32>>),
    run: impl FnOnce(Live<'_, V4Library<Kernels>, V4Rule>),
) {
    opened(&Tiny::of(8), change, run);
}

/// Opens the model `of` with its weights changed by `change`, and gives `run` the session.
fn opened(
    of: &Tiny,
    change: impl Fn(&mut BTreeMap<String, Vec<f32>>),
    run: impl FnOnce(Live<'_, V4Library<Kernels>, V4Rule>),
) {
    let mut held = of.stored();
    change(&mut held);
    let numbers = |name: &str| {
        held.get(name)
            .unwrap_or_else(|| panic!("no tensor {name}"))
            .clone()
    };
    let (plans, model) = (
        of.plans().expect("plans"),
        model_of(of.reference().expect("a model").data),
    );
    let stores = Store::one(of.pages, of.table());
    let small = Small {
        plans,
        model,
        weights: &numbers,
        apart: &[],
        page_rows: of.page_rows,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    with_session::<V4Library<Kernels>, V4Rule, _, _>(small, run);
}

/// The prompt of `n` words that the published code was asked, or one made in the same way.
pub fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| token(n, i) as u32).collect()
}

#[test]
fn verify_plan_accepts_the_plans() {
    for of in [8, 128, 4].map(Tiny::of) {
        accepted(&of);
    }
    accepted(&Tiny {
        longest: Some(2048),
        ..Tiny::of(4)
    });
}

fn accepted(of: &Tiny) {
    let (model, plans) = (
        model_of(of.reference().expect("a model").data),
        of.plans().expect("plans"),
    );
    if let Err(refused) = verify_plan::<V4Library>(&model, &plans.deployment) {
        // The kernel, the ports and the reads of the unit that the refusal names, and what the plan
        // has in the buffer.
        let Refusal::Failed { site, .. } = &refused else {
            panic!("{refused:?}")
        };
        let (Some(plan), Some(unit)) = (site.plan, site.unit) else {
            panic!("{refused:?}")
        };
        let d = &plans.built.deployment;
        let contract =
            &d.contracts[d.plans[plan as usize].units[unit.0 as usize].contract.0 as usize];
        let digest = &contract.events[0].launches[0].digest;
        let kernel = codes()
            .find(|c| c.digest()[..] == digest[..])
            .map(|c| c.name);
        let home = plans.plans[plan as usize]
            .homes
            .iter()
            .filter(|(_, _, b)| Some(*b) == site.buffer)
            .collect::<Vec<_>>();
        let ports: Vec<_> = contract.inputs.iter().map(|p| &p.view.cells).collect();
        let reads: Vec<_> = contract.events[0].reads.iter().map(|v| &v.cells).collect();
        panic!("{refused:?}\nkernel {kernel:?}, buffer {home:?}\nports {ports:?}\nreads {reads:?}");
    }
}

/// **A prompt gives the same tokens whatever pieces it goes in by**: here of 1 to 4 tokens, and
/// longer ones in the next test. Each goes in twice, side by side: the class of one row gives a
/// token in every record, so a prompt's token that is not its last cannot go in by itself.
#[test]
fn a_prompt_in_pieces_hears_the_published_tokens() {
    let want = expected_answers(PROMPTS);
    tiny(
        |_| (),
        |mut live| {
            for piece in 1..=4 {
                for (n, said) in PROMPTS.iter().zip(&want) {
                    let mut two = [
                        live.admit(&prompt(*n), TOKENS as u32),
                        live.admit(&prompt(*n), TOKENS as u32),
                    ];
                    live.whole(&mut two, piece)
                        .unwrap_or_else(|e| panic!("{n} words in pieces of {piece}: {e}"));
                    let heard = two.each_mut().map(|c| c.heard());
                    assert_eq!(
                        heard,
                        [said.clone(), said.clone()],
                        "{n} words in pieces of {piece}"
                    );
                }
            }
            live.close();
        },
    );
}

/// The same of one request alone, by the longer pieces that a record of 8 rows takes.
#[test]
fn a_prompt_alone_in_long_pieces_hears_the_published_tokens() {
    let want = expected_answers(PROMPTS);
    tiny(
        |_| (),
        |mut live| {
            for piece in 2..=8 {
                for (n, said) in PROMPTS.iter().zip(&want) {
                    let mut alone = [live.admit(&prompt(*n), TOKENS as u32)];
                    live.whole(&mut alone, piece)
                        .unwrap_or_else(|e| panic!("{n} words in pieces of {piece}: {e}"));
                    assert_eq!(alone[0].heard(), *said, "{n} words in pieces of {piece}");
                }
            }
            live.close();
        },
    );
}

/// The prompt of `n` tokens, asked for `count` of them: what it hears, and the logits that chose
/// the first and the last token.
pub fn run_prompt(
    live: &mut Live<'_, V4Library<Kernels>, V4Rule>,
    n: usize,
    count: usize,
) -> (Vec<u32>, [Vec<f64>; 2]) {
    sampled();
    let mut alone = [live.admit(&prompt(n), count as u32)];
    live.whole(&mut alone, 8)
        .unwrap_or_else(|e| panic!("{n} words: {e}"));
    let (tokens, whole) = alone[0].heard();
    assert!(whole && tokens.len() == count, "{n} words: {tokens:?}");
    // The launches before are of a piece that does not end the prompt.
    let launches = sampled();
    let chose = [
        &launches[launches.len() - count][0],
        &launches[launches.len() - 1][0],
    ];
    (
        tokens,
        chose.map(|row| row.iter().map(|x| f64::from(*x)).collect()),
    )
}

/// How far a session's logits may lie from those of the walk in 32 bits, which stores each number
/// as the CPU's kernels do and computes it by the same functions. It is held at the first and at
/// the last token behind each prompt.
pub const ALIKE: f64 = 1e-5;

/// **A session says what the graph walked in 32-bit floats says**, 64 tokens behind the prompt of
/// `n`, and with its logits: a token alone says nothing of a difference that is less than its lead.
/// The tokens are the published ones, which are of 64 bits, up to the place that [`first_other`]
/// has. That the numbers beside the middle of two FP8 codes are the whole cause of the others is
/// held in [`crate::middles`].
fn says_what_32_bits_say(live: &mut Live<'_, V4Library<Kernels>, V4Rule>, block: u64, n: usize) {
    let of = Tiny::of(block);
    let (want, (tokens, chose)) = (published(&of, n).0, walk_says(&of, n, 64));
    let left = (0..tokens.len()).find(|i| tokens[*i] != want[*i]);
    assert_eq!(
        left,
        first_other(block, n),
        "{n} words: the first word that is another in 32 bits"
    );
    let (heard, logits) = run_prompt(live, n, tokens.len());
    let off = [0, 1].map(|i| max_abs_difference(&logits[i], &chose[i]));
    println!("blocks of {block}, {n} words: the first other word is {left:?}; the first and the last logits are up to {off:?} from the walk's in 32 bits");
    assert_eq!(heard, tokens, "{n} words");
    assert!(
        off.iter().all(|x| *x < ALIKE),
        "{n} words, from the walk in 32 bits: {off:?}"
    );
}

/// Planted in the session: the experts that the first layer's table names for the last token that
/// is new in the prompt of 128. The walk sees it.
#[test]
fn a_wrong_row_late_in_a_prompt_is_seen() {
    let tokens = prompt(128);
    let at = (0..128)
        .rev()
        .find(|at| !tokens[..*at].contains(&tokens[*at]))
        .expect("a word that is new there");
    let wrong = |weights: &mut BTreeMap<String, Vec<f32>>| {
        let table = weights
            .get_mut("layers.0.ffn.gate.tid2eid")
            .expect("the table");
        for expert in &mut table[3 * tokens[at] as usize..][..3] {
            *expert = (*expert + 1.0) % 12.0;
        }
    };
    let (of, mut heard) = (Tiny::of(128), None);
    opened(&of, wrong, |mut live| {
        heard = Some(run_prompt(&mut live, 128, 1).1);
        live.close();
    });
    let off = max_abs_difference(&heard.expect("an answer")[0], &walk_says(&of, 128, 64).1[0]);
    println!(
        "the word of place {at} takes other experts: the first logits are up to {off:.1e} away"
    );
    assert!(off > 100.0 * ALIKE, "{off:.1e}");
}

macro_rules! by_32_bits {
    ($($name:ident: $block:expr, $n:expr;)*) => { $(#[test] fn $name() {
        opened(&Tiny::of($block), |_| (), |mut live| {
            says_what_32_bits_say(&mut live, $block, $n);
            live.close();
        });
    })* };
}

// The prompts end a token before a block closes, with it and a token behind it, and behind the
// second one: so a block closes in a prompt, in its last token, and by the first token of an
// answer.
by_32_bits! {
    a_session_after_3_words_by_blocks_of_8: 8, 3;
    a_session_after_7_words_by_blocks_of_8: 8, 7;
    a_session_after_8_words_by_blocks_of_8: 8, 8;
    a_session_after_9_words_by_blocks_of_8: 8, 9;
    a_session_after_16_words_by_blocks_of_8: 8, 16;
    a_session_after_17_words_by_blocks_of_8: 8, 17;
    a_session_after_41_words_by_blocks_of_8: 8, 41;
    a_session_after_127_words_by_blocks_of_128: 128, 127;
    a_session_after_128_words_by_blocks_of_128: 128, 128;
    a_session_after_129_words_by_blocks_of_128: 128, 129;
    a_session_after_260_words_by_blocks_of_128: 128, 260;
}

/// What a session of the model `of`, its weights changed by `change`, says behind the prompt of
/// `n`: `count` words, and the logits of the first and the last.
fn session_of(
    of: &Tiny,
    n: usize,
    count: usize,
    change: impl Fn(&mut BTreeMap<String, Vec<f32>>),
) -> (Vec<u32>, [Vec<f64>; 2]) {
    let mut heard = None;
    opened(of, change, |mut live| {
        heard = Some(run_prompt(&mut live, n, count));
        live.close();
    });
    heard.expect("an answer")
}

/// What both give, `walk` on a thread of its own: a test that holds a session against a walk takes
/// as long as the longer of them.
pub fn side_by_side<A: Send, B>(
    walk: impl FnOnce() -> A + Send,
    here: impl FnOnce() -> B,
) -> (A, B) {
    std::thread::scope(|threads| {
        let walk = threads.spawn(walk);
        let here = here();
        (walk.join().expect("the walk"), here)
    })
}

/// The words that the walk in 32 bits says behind the prompt of `n` by itself, `count` of them, and
/// the logits of the first and the last.
pub fn walk_says(of: &Tiny, n: usize, count: usize) -> (Vec<u32>, [Vec<f64>; 2]) {
    walk_goes_on(of, &prompt(n), count)
}

/// The same behind the words `text`.
pub fn walk_goes_on(of: &Tiny, text: &[u32], count: usize) -> (Vec<u32>, [Vec<f64>; 2]) {
    let m = of.model();
    let mut walk = Walk::in_32_bits(&m, &by_leaf(&m, &weights(&m)));
    let mut logits = |token: u32| {
        walk.step(u64::from(token), &|_, _, _| None)[m.step.logits.0 as usize].to_vec()
    };
    let mut row = text
        .iter()
        .copied()
        .map(&mut logits)
        .last()
        .expect("a prompt");
    let (first, mut tokens) = (row.clone(), vec![]);
    for _ in 1..count {
        tokens.push(largest(&row, 1)[0] as u32);
        row = logits(tokens[tokens.len() - 1]);
    }
    tokens.push(largest(&row, 1)[0] as u32);
    (tokens, [first, row])
}

/// **The model with both choices in a session**: layers of three kinds, blocks of 4 and of 128
/// words in one store of pages, an index that takes the best 5 of its entries, and a router. It
/// says what the walk in 32 bits says; and with an index that takes 6 the last logits are others,
/// so what the index leaves out counts.
#[test]
fn a_session_with_an_index_and_a_router_says_what_the_walk_says() {
    let of = |chosen| Tiny {
        chosen,
        ..Tiny::of(4)
    };
    for n in [12, 129] {
        let ((words, logits), (more, (heard, given))) = side_by_side(
            || walk_says(&of(5), n, 40),
            || {
                side_by_side(
                    || walk_says(&of(6), n, 40).1,
                    || session_of(&of(5), n, 40, |_| ()),
                )
            },
        );
        let off = [0, 1].map(|i| max_abs_difference(&logits[i], &given[i]));
        println!(
            "the best 5 of blocks of 4, {n} words: the first and the last logits are up to {off:?} from the walk's"
        );
        assert_eq!(heard, words, "{n} words");
        assert!(off.iter().all(|x| *x < ALIKE), "{n} words: {off:?}");
        assert!(
            max_abs_difference(&more[1], &logits[1]) > 100.0 * ALIKE,
            "{n} words: the sixth entry counts for nothing"
        );
    }
}

/// Four requests side by side, prompts beside tokens, each at another place of its blocks: each
/// hears its own tokens.
#[test]
fn requests_side_by_side_hear_their_own_tokens() {
    let of = [9, 41, 3, 17];
    let want = expected_answers(of);
    tiny(
        |_| (),
        |mut live| {
            let mut cs = of.map(|n| live.admit(&prompt(n), TOKENS as u32));
            live.whole(&mut cs, 2).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(cs.each_mut().map(|c| c.heard()), want);
            live.close();
        },
    );
}

/// One request leaves with some of its tokens, and another comes in on the pages that it gave back,
/// whose old rows and entries still stand there: it and those that stayed hear their own tokens.
#[test]
fn a_request_on_pages_of_another_hears_its_own_tokens() {
    let of = [41, 16, 9];
    let [first, second, third, last] = expected_answers([41, 16, 9, 17]);
    tiny(
        |_| (),
        |mut live| {
            let mut cs: Vec<_> = of
                .iter()
                .map(|n| live.admit(&prompt(*n), TOKENS as u32))
                .collect();
            // The second prompt is in after 8 records of 2 rows a request, so it has some tokens
            // after 12 and not all.
            for _ in 0..12 {
                live.record(&mut cs, 2).unwrap_or_else(|e| panic!("{e}"));
            }
            live.cancel(&mut cs[1]).unwrap_or_else(|e| panic!("{e}"));
            cs.push(live.admit(&prompt(17), TOKENS as u32));
            live.whole(&mut cs, 2).unwrap_or_else(|e| panic!("{e}"));
            let heard: Vec<_> = cs.iter_mut().map(|c| c.heard()).collect();
            assert_eq!([&heard[0], &heard[2], &heard[3]], [&first, &third, &last]);
            let (some, ended) = &heard[1];
            assert!(
                !ended && !some.is_empty() && some.len() < TOKENS && second.0.starts_with(some),
                "{some:?}"
            );
            live.close();
        },
    );
}

/// Planted: the values and the gates of one layer's entries exchanged in the file. Nothing is
/// refused, and the tokens are other ones.
#[test]
fn exchanged_values_and_gates_give_other_tokens() {
    let wrong = |held: &mut BTreeMap<String, Vec<f32>>| {
        let [values, gates] =
            ["wkv", "wgate"].map(|part| format!("layers.1.attn.compressor.{part}.weight"));
        let first = held.remove(&values).expect("the values");
        let second = held.insert(gates, first).expect("the gates");
        held.insert(values, second);
    };
    let want = expected_answers(PROMPTS);
    tiny(wrong, |mut live| {
        let heard = PROMPTS.map(|n| {
            let mut alone = [live.admit(&prompt(n), TOKENS as u32)];
            live.whole(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"));
            alone[0].heard()
        });
        assert_ne!(heard, want);
        live.close();
    });
}
