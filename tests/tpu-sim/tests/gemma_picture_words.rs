//! **The separate program says what the published Gemma 3 says about pictures**, before it judges
//! any server: with the sizes and the numbers of the published tiny model it gives the tokens that
//! the authors' code gave for each chat of `tests/plans/tests/gemma3_picture/chats.json`, one and
//! two pictures, in front of a text, in its middle and behind one longer than the window. And what
//! the small Gemma's pictures do to its words, by the published mask and by a wrong one.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_test_plans::authors::siglip::{image_rows, made_up_picture};
use coral_test_plans::picture_cpu::{config_json, model, stored, PLACES, VOCAB, WINDOW};
use coral_test_plans::tiny::words::LETTERS;
use coral_tpu_sim::gemma::model::pictures::{picture, small, Part, Sees, VisionSizes, BYTES, ROWS};
use coral_tpu_sim::gemma::model::{Numbers, Sizes, WordProgram};
use serde_json::Value;
use std::collections::BTreeMap;

/// The published tiny model's sizes, by its `config.json`.
const TINY: Sizes = Sizes {
    layers: 4,
    pattern: 2,
    window: WINDOW as usize,
    width: 24,
    head: 8,
    heads: 6,
    kv_heads: 2,
    divisor: 12.0,
};
const TINY_VISION: VisionSizes = VisionSizes {
    layers: 2,
    width: 15,
    heads: 3,
    channels: 3,
    image: 16,
    patch: 2,
    eps: 1e-5,
    side: 2,
};

/// The published tiny model's numbers, each by its name in the checkpoint.
fn tiny_numbers() -> BTreeMap<String, Numbers> {
    let m = model().unwrap_or_else(|e| panic!("{e}"));
    let all = stored(&m).unwrap_or_else(|e| panic!("{e}"));
    let wide = |(name, w): (String, Vec<f32>)| (name, w.into_iter().map(f64::from).collect());
    all.into_iter().map(wide).collect()
}

/// A chat of the file: its name, its prompt by the test's template (a mark before each picture and
/// one behind it), its pictures' numbers and the published tokens.
type Chat = (String, Vec<Part>, Vec<u64>, Vec<u32>);

/// The chats of the file.
fn chats() -> Vec<Chat> {
    let file = include_str!("../../plans/tests/gemma3_picture/chats.json");
    let all: Value = serde_json::from_str(file).expect("JSON");
    let list = |v: &Value| v.as_array().expect("a list").clone();
    let letter = |c: char| {
        let at = LETTERS.chars().position(|l| l == c);
        Part::Word(at.expect("a letter of the tiny tokenizer") as u32)
    };
    let one = |c: &Value| {
        let (mut prompt, mut pictures) = (vec![], vec![]);
        for part in list(&c["content"]) {
            if let Value::String(text) = part {
                prompt.extend(text.chars().map(letter));
            } else {
                prompt.extend([letter('!'), Part::Picture(pictures.len()), letter(',')]);
                pictures.push(part[0].as_u64().expect("a picture's number"));
            }
        }
        let tokens = list(&c["tokens"]);
        let tokens = tokens.iter().map(|t| t.as_u64().expect("a token") as u32);
        let shape = c["shape"].as_str().expect("a name").to_string();
        (shape, prompt, pictures, tokens.collect())
    };
    list(&all["chats"]).iter().map(one).collect()
}

/// **Every published chat has the published tokens.** Control: with a wrong mask some have
/// not, so these chats tell the two apart.
#[test]
fn the_published_chats_have_the_published_tokens() {
    assert_eq!((TINY_VISION.side * TINY_VISION.side) as u32, PLACES);
    assert_eq!(VOCAB as usize, LETTERS.chars().count() + 1);
    let all = chats();
    let mut told = vec![];
    for sees in [Sees::AsPublished, Sees::FromThePicturesEnd] {
        let program = WordProgram::of(TINY, Some(TINY_VISION), tiny_numbers(), false)
            .with_pictures_seeing(sees);
        let right = all.iter().filter(|(shape, prompt, pictures, tokens)| {
            let bytes: Vec<_> = pictures.iter().map(|p| made_up_picture(*p, 768)).collect();
            let said = program.told_with(prompt, &bytes, tokens.len());
            if said.words != *tokens && sees == Sees::AsPublished {
                println!("{shape}: {:?}, published {tokens:?}", said.words);
            }
            said.words == *tokens
        });
        let right = right.count();
        println!("{sees:?}: {right} of {} published chats", all.len());
        told.push(right);
    }
    assert!(
        all.len() >= 17 && told[0] == all.len(),
        "{told:?} of {}",
        all.len()
    );
    assert!(
        told[1] < all.len(),
        "no chat tells the wrong mask from the published one"
    );
}

/// **A picture's rows are those of the authors' code written out by hand**, number by number.
#[test]
fn a_pictures_rows_are_the_published_ones() {
    let numbers = tiny_numbers();
    let program = WordProgram::of(TINY, Some(TINY_VISION), numbers.clone(), false);
    let config = config_json().unwrap_or_else(|e| panic!("{e}"));
    for seed in [0, 1, 7] {
        let bytes = made_up_picture(seed, 768);
        let want = image_rows(&config, &numbers, &bytes).unwrap_or_else(|e| panic!("{e}"));
        let got = program.rows_of(&bytes);
        assert_eq!((got.len(), got[0].len()), (want.len(), want[0].len()));
        let each = got.concat().into_iter().zip(want.concat());
        let most = each.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("picture {seed}: at most {most:e} apart");
        assert!(most < 1e-9, "{most}");
    }
}

/// **The small Gemma looks at its pictures**: another one gives other words. How many of these
/// prompts tell the wrong mask from the published one is printed.
#[test]
fn the_small_gemmas_words_hang_on_the_picture() {
    let program = small(false, Sees::AsPublished);
    let wrong = small(false, Sees::FromThePicturesEnd);
    let of = [0, 1].map(picture);
    assert_eq!((of[0].len(), program.rows_of(&of[0]).len()), (BYTES, ROWS));
    let (mut other, mut parts) = (0, 0);
    for seed in 0..24_u32 {
        let word = |i: u32| Part::Word(32 + (seed * 37 + i * 11) % 90);
        let before = 3 + seed % 14;
        let mut prompt: Vec<Part> = (0..before).map(word).collect();
        prompt.push(Part::Picture(0));
        prompt.extend((40..46).map(word));
        let said = program.told_with(&prompt, &of, 5).words;
        prompt[before as usize] = Part::Picture(1);
        other += usize::from(program.told_with(&prompt, &of, 5).words != said);
        prompt[before as usize] = Part::Picture(0);
        parts += usize::from(wrong.told_with(&prompt, &of, 5).words != said);
    }
    println!("of 24 prompts {other} have other words with the other picture, {parts} with the wrong mask");
    assert!(other > 12, "the words do not hang on the picture");
}
