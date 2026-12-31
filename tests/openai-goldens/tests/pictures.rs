//! **A chat's picture gives the bytes that the authors' code gives**: the files and SHA-256s of
//! `coral/tests/fixtures/pictures`, written by `gen_pictures.py` there (transformers 5.12.1 with
//! torchvision's resize); and a picture from a stranger is refused before its memory is taken.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_frontend_openai::admit::{self, ServedModel, DecodeRule, TextFiles};
use coral_frontend_openai::parse::chat::chat as parse_chat;
use coral_frontend_openai::picture::{
    look, of_file, of_url, PictureError, PictureForm, PictureSize, MAX_FILE,
};
use coral_runtime_requests::{ModelInfo, RuleInfo};
use std::path::PathBuf;
use coral_openai_goldens::{load, sha256_hex, Source};

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/pictures")
}

/// Gemma 3's size of a picture, for which the fixtures were made.
const SIZE: PictureSize = PictureSize {
    rows: 896,
    columns: 896,
};

fn file(name: &str) -> Vec<u8> {
    std::fs::read(folder().join(name)).unwrap()
}

/// **Every picture of the fixtures is read to the authors' bytes**: 1 x 1, 3000 x 2, the right
/// size, larger, with alpha, grey, of a palette, JPEG at several qualities, turned by EXIF, and the
/// rarer forms. All that differ are named.
#[test]
fn pictures_give_the_authors_bytes() {
    let golden: serde_json::Value = serde_json::from_slice(&file("golden.json")).unwrap();
    let all = golden["sha256"].as_object().unwrap();
    let wrong: Vec<&String> = all
        .iter()
        .filter(|(name, want)| {
            let bytes = of_file(&file(name), SIZE).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bytes.len(), SIZE.bytes(), "{name}");
            sha256_hex(&bytes) != want.as_str().unwrap()
        })
        .map(|(name, _)| name)
        .collect();
    assert!(
        all.len() == 27 && wrong.is_empty(),
        "{} pictures, other bytes: {wrong:?}",
        all.len()
    );
}

/// Gemma 3's tokens for a picture, as `Gemma3Processor` writes them.
const GEMMA3: PictureForm = PictureForm {
    start: "<start_of_image>",
    place: "<image_soft_token>",
    end: "<end_of_image>",
    padding: "\n\n",
    tokens_per_picture: 256,
    most: 8,
    size: SIZE,
    input: "picture",
};

/// **A chat with pictures becomes the tokens that the authors' processor makes of it**
/// (`words.json`), and the engine's prompt has at place `k` of each picture the vocabulary's size
/// plus `k`.
#[test]
#[ignore = "needs Gemma 3's tokenizer files (Gemma Terms of Use, not committed) in CORAL_HF_GEMMA3_DIR"]
fn a_chat_gets_the_authors_tokens() {
    const VOCAB: u32 = 262_208;
    let files = load("gemma3", Source::Env("CORAL_HF_GEMMA3_DIR")).files;
    let text = TextFiles {
        tokenizer: Some(files["tokenizer.json"].clone()),
        tokenizer_config: Some(files["tokenizer_config.json"].clone()),
        config: format!(r#"{{"vocab_size":{VOCAB},"max_position_embeddings":4096}}"#).into_bytes(),
        generation_config: None,
        chat_template: Some(String::from_utf8(files["chat_template.jinja"].clone()).unwrap()),
    };
    let rule = RuleInfo {
        id: "rule".into(),
        words: vec![],
    };
    let info = ModelInfo {
        name: b"m".to_vec(),
        rules: vec![rule],
        max_request_tokens: 4096,
        width: 1,
    };
    let served = ServedModel::load(
        &info,
        &text,
        DecodeRule {
            id: "rule",
            vocab: |_| Some(VOCAB),
            settings: |_, asked| {
                Ok(admit::RuleSettings {
                    params: vec![],
                    max_new: asked.budget()?,
                    stop: asked.stop,
                })
            },
        },
    )
    .unwrap();
    let served = served.with_pictures(Some(GEMMA3)).unwrap();
    let golden: serde_json::Value = serde_json::from_slice(&file("words.json")).unwrap();
    let place = golden["place"].as_i64().unwrap();
    let url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEklEQVR4nGP4z8DAAMIM/4EAAB/uBfsL2WiLAAAAAElFTkSuQmCC";
    let chats = golden["chats"].as_array().unwrap();
    for chat in chats {
        let mut messages = chat["messages"].clone();
        for part in messages
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .flat_map(|m| m["content"].as_array_mut().unwrap())
        {
            if part["type"] == "image" {
                *part = serde_json::json!({"type": "image_url", "image_url": {"url": url}});
            }
        }
        let body = serde_json::json!({"messages": messages, "max_tokens": 1}).to_string();
        let parsed = parse_chat(body.as_bytes(), VOCAB).unwrap();
        let got = admit::chat(&served, &parsed, None).unwrap();
        let got = admit::read_pictures(parsed.segs, got, &|| 1).unwrap();
        let (mut ids, mut tokens) = (Vec::new(), Vec::new());
        for n in chat["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_i64().unwrap())
        {
            // A number below 0 stands for so many places.
            ids.extend(std::iter::repeat_n(
                if n < 0 { place } else { n },
                usize::try_from(-n).unwrap_or(1),
            ));
            tokens.extend(if n < 0 {
                (0..-n).map(|k| i64::from(VOCAB) + k).collect()
            } else {
                vec![n]
            });
        }
        let name = &chat["name"];
        assert_eq!(
            got.prompt.iter().map(|i| i64::from(*i)).collect::<Vec<_>>(),
            ids,
            "{name}"
        );
        let sent: Vec<i128> = coral_runtime_requests::tensor::words(&got.request.inputs[0].data)
            .unwrap()
            .collect();
        assert_eq!(
            sent,
            tokens.iter().map(|w| i128::from(*w)).collect::<Vec<_>>(),
            "{name}: the engine's prompt"
        );
        assert_eq!(
            got.request.inputs.len(),
            1 + ids.iter().filter(|i| **i == place).count() / 256,
            "{name}"
        );
    }
    assert_eq!(chats.len(), 5);
}

/// The most memory that `f` held at once, in bytes, and its answer.
fn held<T>(f: impl FnOnce() -> T) -> (u64, T) {
    let mut out = None;
    let info = allocation_counter::measure(|| out = Some(f()));
    (info.bytes_max, out.unwrap())
}

/// `file` with the big-endian numbers `width` and `height` in its PNG header, and that chunk's
/// check sum made right.
fn png_says(mut file: Vec<u8>, width: u32, height: u32) -> Vec<u8> {
    file[16..20].copy_from_slice(&width.to_be_bytes());
    file[20..24].copy_from_slice(&height.to_be_bytes());
    let mut sum = flate2::Crc::new();
    sum.update(&file[12..29]);
    file[29..33].copy_from_slice(&sum.sum().to_be_bytes());
    file
}

/// `file` with another width and height in its first JPEG frame header.
fn jpeg_says(mut file: Vec<u8>, width: u16, height: u16) -> Vec<u8> {
    let at = file
        .windows(2)
        .position(|w| w[0] == 0xFF && (0xC0..=0xC2).contains(&w[1]))
        .unwrap();
    file[at + 5..at + 7].copy_from_slice(&height.to_be_bytes());
    file[at + 7..at + 9].copy_from_slice(&width.to_be_bytes());
    file
}

/// **A picture whose header is wrong is refused by name, and no memory is taken for it** (under 1
/// KiB). Control: the honest picture beside each is read, and the count sees the memory of that.
#[test]
fn a_wrong_header_is_refused_without_memory() {
    let (png, jpeg) = (file("alpha.png"), file("fine.jpg"));
    for (file, why) in [
        (
            png_says(png.clone(), 100_000, 100_000),
            PictureError::TooLarge {
                width: 100_000,
                height: 100_000,
            },
        ),
        (
            png_says(png.clone(), 65_536, 1),
            PictureError::TooLarge {
                width: 65_536,
                height: 1,
            },
        ),
        (
            jpeg_says(jpeg.clone(), 65_535, 65_535),
            PictureError::TooLarge {
                width: 65_535,
                height: 65_535,
            },
        ),
        (
            png_says(file("one-pixel.png"), 5_000, 5_000),
            PictureError::HeaderLies,
        ),
        (
            jpeg_says(file("grey.jpg"), 5_792, 5_792)[..3000].to_vec(),
            PictureError::HeaderLies,
        ),
        (b"GIF89a\x01\0\x01\0\0\0\0;".to_vec(), PictureError::Form),
        (b"RIFF\x24\0\0\0WEBPVP8 ".to_vec(), PictureError::Form),
        (png[..20].to_vec(), PictureError::Header),
    ] {
        let (most, answer) = held(|| of_file(&file, SIZE));
        assert_eq!(answer.map(|_| ()), Err(why));
        assert!(most < 1024, "{why:?}: {most} bytes were taken");
    }
    for honest in [png, jpeg] {
        let (most, answer) = held(|| of_file(&honest, SIZE));
        assert!(answer.is_ok() && most > SIZE.bytes() as u64, "{most}");
    }
}

/// **A file cut to half or to nine tenths, or with a wrong byte or a wrong size in its header, is
/// refused by name**, and the cut ones take no more memory than the honest one. Without its last
/// byte alone, a JPEG is refused and a PNG, whose pixels are all there, is read.
#[test]
fn a_damaged_file_is_refused() {
    for name in [
        "alpha.png",
        "palette.png",
        "interlaced.png",
        "fine.jpg",
        "progressive.jpg",
        "grey.jpg",
    ] {
        let whole = file(name);
        let (honest, answer) = held(|| of_file(&whole, SIZE));
        assert!(answer.is_ok(), "{name}");
        for tenths in [5, 9] {
            let (most, answer) = held(|| of_file(&whole[..whole.len() * tenths / 10], SIZE));
            assert_eq!(
                answer.map(|_| ()),
                Err(PictureError::Broken),
                "{name}, {tenths} tenths"
            );
            assert!(
                most <= honest,
                "{name}: {most} bytes, and {honest} for the honest file"
            );
        }
        // A PNG has all its pixels before its end (`check_sums_count_where_they_do_in_pillow`).
        let short = of_file(&whole[..whole.len() - 1], SIZE).map(drop);
        let want = if name.ends_with("png") {
            Ok(())
        } else {
            Err(PictureError::Broken)
        };
        assert_eq!(short, want, "{name} without its last byte");
    }
    let mut wrong = file("alpha.png");
    let middle = wrong.len() / 2;
    wrong[middle] ^= 0x10;
    assert_eq!(of_file(&wrong, SIZE).map(|_| ()), Err(PictureError::Broken));
    // The header says other than the pixels: the PNG has too few rows, the JPEG another number of
    // blocks.
    assert_eq!(
        of_file(&png_says(file("alpha.png"), 500, 301), SIZE).map(|_| ()),
        Err(PictureError::Broken)
    );
    assert_eq!(
        of_file(&jpeg_says(file("fine.jpg"), 700, 1100), SIZE).map(|_| ()),
        Err(PictureError::Broken)
    );
}

/// `file` as a URL that says PNG, whatever it is.
fn url_of(file: &[u8]) -> Vec<u8> {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut url = b"data:image/png;base64,".to_vec();
    for three in file.chunks(3) {
        let bits =
            three.iter().fold(0usize, |n, b| n << 8 | usize::from(*b)) << (8 * (3 - three.len()));
        let letters = [18, 12, 6, 0].map(|shift| LETTERS[bits >> shift & 63]);
        url.extend_from_slice(&letters[..three.len() + 1]);
        url.resize(url.len() + 3 - three.len(), b'=');
    }
    url
}

/// **A URL is judged before its bytes are made**: a text too long, another form, too many pixels
/// and a header that lies are refused under 1 KiB, also at the longest file taken; and only a
/// `data:` URL is read. Control: the same file as a URL gives what the file gives, and [`look`]
/// passes it.
#[test]
fn a_url_is_refused_without_memory() {
    let long = |mut file: Vec<u8>| {
        file.resize(MAX_FILE, 0);
        file
    };
    let mut over = url_of(&long(vec![]));
    over.extend_from_slice(b"AAAA");
    let alpha = file("alpha.png");
    for (url, why) in [
        (over, PictureError::LongFile),
        (url_of(&long(b"GIF89a".to_vec())), PictureError::Form),
        (
            url_of(&long(png_says(alpha.clone(), 100_000, 100_000))),
            PictureError::TooLarge {
                width: 100_000,
                height: 100_000,
            },
        ),
        (
            url_of(&png_says(file("one-pixel.png"), 5_000, 5_000)),
            PictureError::HeaderLies,
        ),
        (b"https://example.com/a.png".to_vec(), PictureError::NotData),
    ] {
        for (most, answer) in [
            held(|| look(&url)),
            held(|| of_url(&url, SIZE, &|| 1).map(drop)),
        ] {
            assert_eq!(answer, Err(why));
            assert!(most < 1024, "{why:?}: {most} bytes were taken");
        }
    }
    let url = url_of(&alpha);
    assert_eq!(
        (held(|| look(&url)), of_url(&url, SIZE, &|| 1)),
        ((0, Ok(())), of_file(&alpha, SIZE))
    );
}

/// **A PNG with a wrong check sum or a wrong end is refused where Pillow refuses it, and gives the
/// same pixels where Pillow takes it**: `sums.json`, one thing wrong in each file, with what Pillow
/// did. Two that Pillow takes are refused here, and are named: it leaves a missing row black, and
/// passes over a chunk that it does not know though the file says that nobody may.
#[test]
fn check_sums_count_where_they_do_in_pillow() {
    const REFUSED_HERE: [&str; 2] = ["a row too few", "unknown critical before"];
    let golden: serde_json::Value = serde_json::from_slice(&file("sums.json")).unwrap();
    let mut read = std::collections::BTreeMap::new();
    let mut taken = 0;
    for case in golden["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let url = format!("data:image/png;base64,{}", case["file"].as_str().unwrap());
        let answer = of_url(url.as_bytes(), SIZE, &|| 1);
        match case["pillow"]
            .as_str()
            .filter(|_| !REFUSED_HERE.contains(&name))
        {
            None => assert_eq!(answer.map(drop), Err(PictureError::Broken), "{name}"),
            Some(like) => {
                read.insert(name, answer.unwrap_or_else(|e| panic!("{name}: {e}")));
                assert!(read[name] == read[like], "{name} is not as {like}");
                taken += 1;
            }
        }
    }
    assert_eq!((taken, golden["cases"].as_array().unwrap().len()), (19, 30));
    assert!(read["honest"] != read["turned"]);
    // The same end, right behind the pixels, of a file whose rows come in seven passes. Twenty
    // bytes less are too few.
    let whole = file("interlaced.png");
    let behind = whole.len() - 12 - 4 - 4;
    assert_eq!(of_file(&whole[..behind], SIZE), of_file(&whole, SIZE));
    assert_eq!(
        of_file(&whole[..behind - 20], SIZE),
        Err(PictureError::Broken)
    );
}
