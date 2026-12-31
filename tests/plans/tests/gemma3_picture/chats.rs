//! **The chats and the published code's tokens after them**: chats.json, which chats.py beside it
//! writes, and the cases of `tiny_gemma3_pictures.json` for a window that a picture fits in. Each
//! text of chats.json with pictures stands there twice, the second time with the other pictures,
//! and is answered otherwise: who hears the right tokens has looked at the right picture.
use coral_test_plans::picture_cpu::{PLACES, VOCAB, WINDOW};
use coral_test_plans::tiny::words::LETTERS;
use serde_json::Value;

/// The tokens around a picture. The tiny tokenizer has no token to spare, so two of its signs stand
/// for them.
const MARK: char = '!';
const END: char = ',';

/// What a client asks, and the published answer.
#[derive(Clone, Debug)]
pub struct Chat {
    /// What it is there for.
    pub shape: String,
    /// The tokens of the prompt; those from `VOCAB` on stand for a picture's rows.
    pub prompt: Vec<u32>,
    /// Its pictures in order, by the number that the published answers' rule draws them from.
    pub pictures: Vec<u64>,
    /// The published code's greedy tokens.
    pub tokens: Vec<u32>,
}

fn list(v: &Value) -> &[Value] {
    v.as_array().expect("a list")
}

fn tokens(v: &Value) -> Vec<u32> {
    list(v)
        .iter()
        .map(|w| w.as_u64().expect("a word") as u32)
        .collect()
}

impl Chat {
    /// The tokens of `parts`, each a text's letters, one token or a picture `[j]`.
    fn of(shape: &str, parts: &[Value], marked: bool, answer: Vec<u32>) -> Chat {
        let token = |c: char| {
            LETTERS
                .chars()
                .position(|l| l == c)
                .expect("a letter of the tiny tokenizer") as u32
        };
        let (mut prompt, mut pictures) = (vec![], vec![]);
        for part in parts {
            match part {
                Value::String(text) => prompt.extend(text.chars().map(token)),
                Value::Number(w) => prompt.push(w.as_u64().expect("a word") as u32),
                picture => {
                    prompt.extend(marked.then(|| token(MARK)));
                    prompt.extend(VOCAB..VOCAB + PLACES);
                    prompt.extend(marked.then(|| token(END)));
                    pictures.push(picture[0].as_u64().expect("a picture's number"));
                }
            }
        }
        Chat {
            shape: shape.into(),
            prompt,
            pictures,
            tokens: answer,
        }
    }

    /// The same tokens with other pictures. What it is answered is not known.
    pub fn with_pictures(&self, pictures: &[u64]) -> Chat {
        assert_eq!(pictures.len(), self.pictures.len(), "{}", self.shape);
        Chat {
            pictures: pictures.to_vec(),
            ..self.clone()
        }
    }
}

/// All of chats.json, in the file's order: chat `2 n + 1` is chat `2 n` with the other pictures,
/// for the first 14.
pub fn chats() -> Vec<Chat> {
    let all: Value = serde_json::from_str(include_str!("chats.json")).expect("JSON");
    let one = |c: &Value| {
        Chat::of(
            c["shape"].as_str().expect("a name"),
            list(&c["content"]),
            true,
            tokens(&c["tokens"]),
        )
    };
    list(&all["chats"]).iter().map(one).collect()
}

/// The chat of this shape.
pub fn chat(shape: &str) -> Chat {
    chats()
        .into_iter()
        .find(|c| c.shape == shape)
        .unwrap_or_else(|| panic!("no chat {shape}"))
}

/// The published answers of 12 tokens whose pictures the published picture part computed (`true`),
/// and those without a picture (`false`).
pub fn published(pictured: bool) -> Vec<Chat> {
    let file = include_str!("../../../hardware/bench/reference/tiny_gemma3_pictures.json");
    let all: Value = serde_json::from_str(file).expect("JSON");
    let of = |c: &&Value| {
        let text = !list(&c["prompt"]).iter().any(Value::is_array);
        c["window"].as_u64() == Some(WINDOW) && if pictured { c["encoder"] == true } else { text }
    };
    let one = |c: &Value| {
        Chat::of(
            c["shape"].as_str().expect("a name"),
            list(&c["prompt"]),
            false,
            tokens(&c["tokens"]),
        )
    };
    list(&all["cases"]).iter().filter(of).map(one).collect()
}
