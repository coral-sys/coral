//! **The committed vLLM goldens and tokenizer fixtures** (`coral/tests/fixtures`), for the golden
//! tests of the OpenAI frontend in `tests/`. A file whose sha256 differs from the one its goldens
//! record is refused. They stand apart from the frontend, whose archive then holds no file of a
//! model's authors but the small ones that its own tests read.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::missing_panics_doc,
    reason = "test fixtures: a missing or altered fixture fails loudly"
)]

use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// SHA-256 (FIPS 180-4) of `data`, as lowercase hex: enough to pin a fixture without a crypto
/// dependency.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for (k, wi) in K.iter().zip(w) {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(*k)
                .wrapping_add(wi);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (x, y) in h.iter_mut().zip(v) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// The committed vLLM goldens' directory (`coral/tests/fixtures/text`), one subdirectory per model.
pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures/text")
}

/// Where a model's upstream tokenizer files come from.
pub enum Source {
    /// Committed beside the goldens, the JSON files gzip-compressed.
    Committed,
    /// Not redistributable: a Hugging Face snapshot directory named by this environment variable.
    Env(&'static str),
}

/// A model's goldens and its upstream files, each checked against the sha256 the goldens record.
pub struct ModelFixture {
    /// Its `golden.json`.
    pub golden: Value,
    /// Its upstream files by name, unzipped.
    pub files: std::collections::BTreeMap<String, Vec<u8>>,
}

/// Model `model`'s goldens and its upstream files from `source`; a file whose sha256 is not the one
/// the goldens record is refused (panics).
pub fn load(model: &str, source: Source) -> ModelFixture {
    let golden: Value =
        serde_json::from_slice(&std::fs::read(fixtures().join(model).join("golden.json")).unwrap())
            .unwrap();
    let dir = match source {
        Source::Committed => fixtures().join(model),
        Source::Env(var) => PathBuf::from(
            std::env::var_os(var)
                .unwrap_or_else(|| panic!("{model}: set {var} to the upstream snapshot directory")),
        ),
    };
    let read = |p: &Path| std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut files = std::collections::BTreeMap::new();
    for (name, want) in golden["sha256"].as_object().unwrap() {
        let gz = dir.join(format!("{name}.gz"));
        let bytes = if matches!(source, Source::Committed) && gz.exists() {
            let mut out = Vec::new();
            flate2::read::GzDecoder::new(read(&gz).as_slice())
                .read_to_end(&mut out)
                .unwrap();
            out
        } else {
            read(&dir.join(name))
        };
        assert_eq!(
            &sha256_hex(&bytes),
            want.as_str().unwrap(),
            "{model}/{name}: not the file the goldens were made from"
        );
        files.insert(name.clone(), bytes);
    }
    ModelFixture { golden, files }
}

/// What ended a stop-golden case, as vLLM reports it (`stop_reason`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopReasonGolden {
    /// Null: the token limit, or no stop.
    None,
    /// One of the request's stop strings.
    Text(String),
    /// One of the request's stop token ids.
    Token(u32),
}

/// **One stop-string golden** (a model's `stop_golden.json`, written by `gen_stop_goldens.py` from
/// vLLM 0.34.0's own incremental detokenizer fed one token per step).
#[derive(Clone, Debug)]
pub struct StopCase {
    /// The case's name.
    pub name: String,
    /// The request's stop strings (one when it sent a string).
    pub stop: Vec<String>,
    /// `include_stop_str_in_output`.
    pub include: bool,
    /// The request's stop token ids.
    pub stop_token_ids: Vec<u32>,
    /// The generated ids, fed one per step.
    pub ids: Vec<u32>,
    /// What vLLM streamed at each step until the request finished.
    pub deltas: Vec<String>,
    /// The whole response's text.
    pub text: String,
    /// `finish_reason`.
    pub finish_reason: String,
    /// `stop_reason`.
    pub stop_reason: StopReasonGolden,
    /// The output token ids vLLM kept.
    pub kept_ids: Vec<u32>,
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
        .collect()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect()
}

/// **Model `model`'s stop goldens** (its `stop_golden.json`), and its committed tokenizer files
/// (checked against the sha256 its goldens record, which the stop goldens were made from).
pub fn stops(model: &str) -> (ModelFixture, Vec<StopCase>) {
    let m = load(model, Source::Committed);
    let golden: Value = serde_json::from_slice(
        &std::fs::read(fixtures().join(model).join("stop_golden.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        golden["files"], m.golden["sha256"],
        "the stop goldens were made from the committed files"
    );
    assert_eq!(golden["vllm"], "0.34.0");
    let cases = golden["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| StopCase {
            name: c["name"].as_str().unwrap().to_string(),
            stop: match &c["stop"] {
                Value::String(s) => vec![s.clone()],
                v => strings(v),
            },
            include: c["include_stop_str_in_output"].as_bool().unwrap(),
            stop_token_ids: u32s(&c["stop_token_ids"]),
            ids: u32s(&c["ids"]),
            deltas: strings(&c["deltas"]),
            text: c["text"].as_str().unwrap().to_string(),
            finish_reason: c["finish_reason"].as_str().unwrap().to_string(),
            stop_reason: match &c["stop_reason"] {
                Value::Null => StopReasonGolden::None,
                Value::String(s) => StopReasonGolden::Text(s.clone()),
                v => StopReasonGolden::Token(u32::try_from(v.as_u64().unwrap()).unwrap()),
            },
            kept_ids: u32s(&c["kept_ids"]),
        })
        .collect();
    (m, cases)
}
