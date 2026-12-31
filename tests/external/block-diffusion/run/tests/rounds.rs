//! The tiny block-diffusion model from prompt to block, in Coral's session on the simulated CPU,
//! against a 64-bit Python program that knows nothing of Coral. A test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_runtime_execution::session::control::{CallErr, CallRefusal};
use coral_model_diffusion::graph::{EDGE_PROMPT, EDGE_ROUND};
use coral_runtime_serving::sha256;
use coral_test_plans::block::{weights, SCHEDULE};
use external_block_run::model::{Words, CONTEXT};
use external_block_run::{cases, reference, rounds, with_records, with_session, Case, Client};

/// The weights and the schedule here are those that the reference ran on.
#[test]
fn the_weights_are_the_references() {
    let mut all = weights(CONTEXT).unwrap_or_else(|e| panic!("{e:?}"));
    let short = |name: &str| {
        name.strip_suffix(".weight")
            .expect("a weight's name")
            .to_string()
    };
    all.sort_by_key(|w| short(&w.name));
    let bytes = |name: String, x: &[f32]| {
        name.into_bytes()
            .into_iter()
            .chain([0])
            .chain(x.iter().flat_map(|x| x.to_le_bytes()))
            .collect::<Vec<u8>>()
    };
    let stored: Vec<u8> = all
        .iter()
        .flat_map(|w| bytes(short(&w.name), &w.values))
        .collect();
    let digest: String = sha256(&stored).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(reference()["weights_sha256"], digest);
    let schedule: Vec<u64> = SCHEDULE.iter().map(|n| *n as u64).collect();
    assert_eq!(
        reference()["config"]["schedule"],
        serde_json::json!(schedule)
    );
}

/// The two requests that tell whether the second round reads the prompt: their prompts differ in
/// the last word alone, the first round leaves both the same block, and the second does not.
fn pair() -> [Case; 2] {
    let all = cases();
    let [a, b] = [&all[2], &all[3]].map(Case::clone);
    assert_eq!(
        a.prompt[..a.prompt.len() - 1],
        b.prompt[..b.prompt.len() - 1]
    );
    assert_eq!(
        a.blocks[0], b.blocks[0],
        "the first round cannot tell them apart"
    );
    assert!(
        a.blocks[1] != b.blocks[1] && a.blocks[2] != b.blocks[2],
        "the second and the third do"
    );
    [a, b]
}

/// A step of this graph has two parents, on two edges, the input's first, and follows the one
/// before it on the second.
#[test]
fn the_graph_has_two_parent_edges() {
    with_session(Words::Narrow, |live| {
        assert_eq!(live.edges(), (vec![EDGE_PROMPT, EDGE_ROUND], 1));
        live.close();
    });
}

#[test]
fn each_prompt_alone_gets_the_references_blocks() {
    for words in [Words::Narrow, Words::Wide] {
        with_session(words, |mut live| {
            for case in cases() {
                let mut c = live.begin(&case.prompt, 0);
                for (round, want) in case.blocks.iter().enumerate() {
                    let last = round + 1 == rounds();
                    assert_eq!(
                        live.next(&mut c),
                        (want.clone(), last),
                        "{words:?} {:?}, round {round}",
                        case.prompt
                    );
                }
                assert_eq!(
                    c.heard(),
                    (case.blocks[rounds() - 1].clone(), true),
                    "{words:?} {:?}",
                    case.prompt
                );
                live.free(&mut c);
            }
            live.close();
        });
    }
}

/// A client leaves after two rounds of a long prompt, and its slot goes to a request with a short
/// one, which gets its own blocks. The other slot's request stands between two rounds meanwhile,
/// and goes on right.
#[test]
fn a_slot_is_used_again_after_a_client_left() {
    let all = cases();
    let (long, short, other) = (&all[4], &all[0], &all[1]);
    assert!(short.prompt.len() < long.prompt.len());
    with_session(Words::Narrow, |mut live| {
        let mut waits = live.begin(&other.prompt, 1);
        assert_eq!(live.next(&mut waits).0, other.blocks[0]);
        let mut left = live.begin(&long.prompt, 0);
        for want in &long.blocks[..2] {
            assert_eq!(live.next(&mut left), (want.clone(), false));
        }
        live.leave(&left);
        assert_eq!(
            left.heard(),
            (vec![], false),
            "no block was the last one, so none was given out"
        );
        live.free(&mut left);
        let mut comes = live.begin(&short.prompt, 0);
        for want in &short.blocks {
            assert_eq!(live.next(&mut comes).0, *want);
        }
        assert_eq!(comes.heard(), (short.blocks[rounds() - 1].clone(), true));
        for want in &other.blocks[1..] {
            assert_eq!(live.next(&mut waits).0, *want);
        }
        assert_eq!(waits.heard(), (other.blocks[rounds() - 1].clone(), true));
        [&mut comes, &mut waits]
            .into_iter()
            .for_each(|c| live.free(c));
        live.close();
    });
}

/// **Two requests whose rounds take turns.** After its first round each has the same block as the
/// other. So the second round of each gets the right block only if it follows its own prompt's last
/// step, beside the round before.
#[test]
fn two_requests_in_turn_each_read_their_own_prompt() {
    let pair = pair();
    with_session(Words::Narrow, |mut live| {
        let mut both: Vec<Client> = (0u16..)
            .zip(&pair)
            .map(|(slot, case)| live.begin(&case.prompt, slot))
            .collect();
        for round in 0..rounds() {
            for (c, case) in both.iter_mut().zip(&pair) {
                let (block, over) = live.next(c);
                println!("{:?}, round {round}: {block:?}", case.prompt);
                assert_eq!(
                    (block, over),
                    (case.blocks[round].clone(), round + 1 == rounds()),
                    "{:?}",
                    case.prompt
                );
            }
        }
        for (c, case) in both.iter_mut().zip(&pair) {
            assert_eq!(
                c.heard(),
                (case.blocks[rounds() - 1].clone(), true),
                "{:?}",
                case.prompt
            );
            live.free(c);
        }
        live.close();
    });
}

/// **A first round goes right behind its prompt**, while that is on its way: it needs no word of
/// it. The slot is told that the prompt counts only after that round went, and then what it is told
/// of any round. Red if the session wants the prompt's record back first, if the round reads its
/// prompt before it is there, or if the slot takes one of the two words no more once a round stands
/// behind the prompt.
#[test]
fn a_first_round_goes_while_its_prompt_is_on_its_way() {
    let case = &cases()[1];
    with_records(Words::Narrow, 2, |mut live| {
        let mut c = live.enter(&case.prompt, 0);
        let parents = c.follows();
        let sent = live
            .round(&mut c, &parents)
            .unwrap_or_else(|e| panic!("behind a prompt on its way: {e:?}"));
        live.wait();
        assert!(
            live.prompt_counts(&c),
            "the prompt counts, though a round stands behind it"
        );
        assert_eq!(live.took(&mut c, &sent), (case.blocks[0].clone(), false));
        // Each of these begins with the slot's word that nothing of the round before stays.
        for want in &case.blocks[1..] {
            assert_eq!(live.next(&mut c).0, *want);
        }
        // And behind the last one, before the slot is left.
        live.ready(&c);
        assert_eq!(c.heard(), (case.blocks[rounds() - 1].clone(), true));
        live.free(&mut c);
        live.close();
    });
    // So the prompt was on its way there: where one record may be, the round is refused until the
    // prompt is back.
    with_session(Words::Narrow, |mut live| {
        let mut c = live.enter(&case.prompt, 0);
        let parents = c.follows();
        assert_eq!(
            live.round(&mut c, &parents).err(),
            Some(CallErr::Refused(CallRefusal::Full))
        );
        live.wait();
        assert_eq!(live.next(&mut c).0, case.blocks[0]);
        live.leave(&c);
        live.free(&mut c);
        live.close();
    });
}
