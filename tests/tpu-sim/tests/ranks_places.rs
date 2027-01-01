//! **Which part of a weight lies on which chip**, by its bytes as they are read back from the
//! simulated chips: each chip has its rank's part. And why no test of words could stand in place of
//! that: two parts of the head may change places and every word stays right.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::model::{prompt, weights, WordProgram};
use coral_tpu_sim::small::{LlamaInRanks, SmallModel};

/// The words of the vocabulary that a rank's part of the head has, and the model's width.
const PART: [u64; 2] = [6, 128];

/// The bytes of each rank's part of the head's weight, cut out of the checkpoint here.
fn parts() -> Vec<Vec<u8>> {
    let all = weights();
    let head = all.iter().find(|w| w.name == "lm_head.weight");
    let numbers = &head.expect("the head").numbers;
    let bytes = |x: &f32| ((x.to_bits() >> 16) as u16).to_le_bytes();
    let part = |p: &[f32]| p.iter().flat_map(bytes).collect();
    let parts: Vec<Vec<u8>> = numbers
        .chunks((PART[0] * PART[1]) as usize)
        .map(part)
        .collect();
    assert_eq!(parts.len(), LlamaInRanks::RANKS);
    parts
}

/// **Each chip has its own rank's part of the head and no other's**, by the bytes that it gives
/// back.
#[test]
fn each_chip_has_its_ranks_part() {
    let server = start_for::<LlamaInRanks, EmittedPrograms>("places")
        .unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"));
    let reply = server.ask(&prompt(1_002, 5), 1);
    assert!(reply.words().is_some(), "{}", reply.0);
    let (parts, held) = (parts(), said::<EmittedPrograms>().weights());
    let mut chips = 0;
    for chip in 0..LlamaInRanks::RANKS {
        let own = held.iter().filter(|w| w.chip == chip && w.dims == PART);
        let ranks: Vec<Vec<usize>> = own
            .map(|w| (0..parts.len()).filter(|r| parts[*r] == w.bytes).collect())
            .collect();
        println!("PLACES chip {chip} has the parts of the ranks {ranks:?}");
        assert!(!ranks.is_empty(), "chip {chip} got no part");
        assert!(ranks.iter().all(|r| *r == [chip]), "chip {chip}: {ranks:?}");
        chips += 1;
    }
    println!("{chips} of {} chips read", LlamaInRanks::RANKS);
}

/// The word that an exchange of the parts `a` and `b` gives a column of the logits.
fn column(word: usize, a: usize, b: usize) -> usize {
    let long = PART[0] as usize;
    let part = match word / long {
        p if p == a => b,
        p if p == b => a,
        p => p,
    };
    part * long + word % long
}

/// **Why the exchange of the parts 3 and 5 is not seen in the words**, by the separate program
/// alone, without a chip: at each of the answer's 8 steps the largest logit is the same word with
/// the columns 18 to 23 and 30 to 35 exchanged as without, and it is no word of theirs. The
/// control: with the parts 0 and 1 exchanged another word is the largest at the first step already.
#[test]
fn no_exchanged_logit_leads_where_the_words_stay_right() {
    let text = prompt(2_016, 9);
    let first = |row: &[f64]| {
        (0..row.len())
            .max_by(|a, b| row[*a].total_cmp(&row[*b]))
            .expect("a word")
    };
    for rounds in [false, true] {
        let told = WordProgram::new(rounds).told(&text, 8);
        assert_eq!((told.logits.len(), told.words.len()), (8, 8));
        for (step, (row, word)) in told.logits.iter().zip(&told.words).enumerate() {
            let turned: Vec<f64> = (0..row.len()).map(|w| row[column(w, 3, 5)]).collect();
            let of_two = |w: &usize| matches!(w / PART[0] as usize, 3 | 5);
            let next = (0..row.len())
                .filter(of_two)
                .map(|w| row[w])
                .fold(f64::NEG_INFINITY, f64::max);
            let lead = row[*word as usize] - next;
            println!("LOGITS rounded {rounds} step {step}: word {word} at {:.4}, the largest of the exchanged columns {next:.4}, lead {lead:.4}", row[*word as usize]);
            assert_eq!(first(row), *word as usize);
            assert_eq!(
                first(&turned),
                *word as usize,
                "step {step}: an exchanged column would have won"
            );
            assert!(lead > 0.0);
        }
        let row = &told.logits[0];
        let turned: Vec<f64> = (0..row.len()).map(|w| row[column(w, 0, 1)]).collect();
        println!(
            "LOGITS rounded {rounds} control: with 0 and 1 exchanged step 0 gives {}, right is {}",
            first(&turned),
            told.words[0]
        );
        assert_ne!(first(&turned), told.words[0] as usize);
    }
}
