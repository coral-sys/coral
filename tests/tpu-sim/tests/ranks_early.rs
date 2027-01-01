//! **The weights are on the chips before the server listens**, by the served start's own load: a
//! checkpoint's files in the pieces of the load plan, cut into eight ranks, with programs of two
//! step sizes that take the same weight. It is alone in its process, since it reads all that the
//! chips were sent.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::model::{prompt, weights, WordProgram};
use coral_tpu_sim::small::{LlamaInRanks, SmallModel};
use coral_tpu_sim::telling::HeldWeight;

/// The model's width.
const WIDTH: u64 = 128;

/// Every matrix went to every chip before the server said that it listens, and no program had run.
/// A prompt of both step sizes sends none after it, and its words are right.
#[test]
fn every_weight_is_on_the_chips_when_the_server_listens() {
    let server = start_for::<LlamaInRanks, EmittedPrograms>("early")
        .unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"));
    let chips = said::<EmittedPrograms>();
    let before = chips.weights();
    assert!(
        chips.runs().is_empty(),
        "no program ran: {:?}",
        chips.runs()
    );
    let of = |held: &[HeldWeight], chip| {
        // Each matrix has the width whole. The table of the angles is not of the checkpoint, and
        // has not.
        let own = held
            .iter()
            .filter(|w| w.chip == chip && w.dims.contains(&WIDTH));
        let mut dims: Vec<Vec<u64>> = own.map(|w| w.dims.clone()).collect();
        dims.sort();
        dims
    };
    let matrices = weights().iter().filter(|w| w.shape.len() == 2).count();
    assert_eq!(matrices, 16, "seven of each layer, the words and the head");
    for chip in 0..LlamaInRanks::RANKS {
        println!("EARLY chip {chip} has {:?}", of(&before, chip));
        assert_eq!(of(&before, chip).len(), matrices, "chip {chip}");
    }

    // A store that nobody has written goes to its chip as zeros, which these chips count.
    let stores = chips.unwritten();
    println!("EARLY {stores} stores without a written page were sent when the server listens");

    let text = prompt(1_002, 5);
    let reply = server.ask(&text, 8);
    let words = reply.words().unwrap_or_else(|| panic!("{}", reply.0));
    assert_eq!(words, WordProgram::new(true).told(&text, 8).words);
    let runs: u64 = chips.runs().values().sum();
    assert!(runs > 0, "control: programs ran");
    let after = chips.weights();
    println!("EARLY went later: {:?}", of(&after[before.len()..], 0));
    assert_eq!(after.len(), before.len(), "a weight went with a launch");
    println!("EARLY {runs} programs ran, and none was sent a weight");
    println!("EARLY {} stores were sent in all", chips.unwritten());
    assert!(stores > 0, "the stores go before the first launch");
    assert_eq!(chips.unwritten(), stores, "a store went with a launch");
}
