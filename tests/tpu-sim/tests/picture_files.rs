//! What the served frontend reads in the files that `src/pictures.rs` writes: the words of a text,
//! the chat with its pictures, and the pictures' bytes. No server starts here.
use coral_frontend_openai::picture::{of_url, PictureSize};
use coral_frontend_openai::text::{ChatSegments, ChatTemplate, SegmentKind, TextTokenizer};
use coral_tpu_sim::pictures::{chat, text_files, url, Said, AROUND, END, SPECIAL};

fn file(name: &str) -> Vec<u8> {
    let all = text_files();
    let one = all.into_iter().find(|f| f.0 == name);
    one.expect("a file of the checkpoint").1
}

fn tokenizer() -> TextTokenizer {
    TextTokenizer::from_json(&file("tokenizer.json")).expect("a tokenizer")
}

/// Every word below 128 that has a text of its own, and the four that have a name.
#[test]
fn a_texts_words_are_its_bytes() {
    let t = tokenizer();
    assert_eq!(t.len(), 256);
    let plain: Vec<u32> = (0..128)
        .filter(|w| SPECIAL.iter().all(|s| s.0 != *w))
        .collect();
    assert_eq!(plain.len(), 125);
    let text: String = plain.iter().map(|w| char::from(*w as u8)).collect();
    assert_eq!(t.encode(&text, false).expect("words"), plain);
    assert_eq!(t.encode("\u{e9}", false).expect("words"), [0xc3, 0xa9]);
    for (word, name) in SPECIAL {
        assert_eq!(t.encode(name, false).expect("a word"), [word]);
        assert!(t.is_special(word));
    }
    let config = file("tokenizer_config.json");
    assert_eq!(t.eos_id(&config).expect("a config"), Some(END));
}

/// The template puts the word that begins a picture where the picture was said, and the frontend's
/// words around it are those that the small model's prompts have.
#[test]
fn a_chat_has_its_pictures_in_their_places() {
    let template = String::from_utf8(file("chat_template.jinja")).expect("text");
    let template = ChatTemplate::from_hf(&file("tokenizer_config.json"), Some(&template));
    let template = template.expect("a template").expect("a template");
    use SegmentKind::{Image, Text};
    let kinds = [Text, Image, Text, Image];
    let of = ChatSegments::new(&["user"], &[0; 4], &kinds, &["ab", "", "c", ""]);
    let text = template.render(&of.expect("a chat"), true);
    let text = text.expect("a text");
    assert_eq!(text, "ab<start_of_image>c<start_of_image>");
    let around = ["\n\n<start_of_image>", "<end_of_image>\n\n"].map(|side| {
        let words = tokenizer().encode(side, false);
        words.expect("words")
    });
    assert_eq!(around, AROUND.map(<[u32]>::to_vec));
}

/// A picture comes out of its address byte for byte, at its own size. One byte more is another one.
#[test]
fn a_picture_comes_through_unchanged() {
    for side in [4, 16] {
        let size = PictureSize {
            rows: side,
            columns: side,
        };
        let long = 3 * side * side;
        let bytes: Vec<u8> = (0..long).map(|i| (i * 37 + i / 7) as u8).collect();
        let read = |b: &[u8]| of_url(url(b, side).as_bytes(), size, &|| 1);
        assert_eq!(read(&bytes).as_ref(), Ok(&bytes), "{side}");
        let mut other = bytes.clone();
        other[long - 1] ^= 1;
        assert_eq!(read(&other), Ok(other));
    }
}

/// The request is JSON that has the parts in their order.
#[test]
fn a_request_says_its_parts_in_order() {
    let parts = [
        Said::Words(vec![65, 34, 10]),
        Said::Picture(vec![7; 48]),
        Said::Words(vec![66]),
    ];
    let body = chat(&parts, 4, 5);
    let parsed = coral_frontend_openai::parse::chat::chat(body.as_bytes(), 256);
    let parsed = parsed.unwrap_or_else(|e| panic!("{e:?}: {body}"));
    assert_eq!(parsed.segs.image_urls().count(), 1);
    assert!(parsed.return_token_ids && body.contains(r#""text": "A\"\u000a""#));
}
