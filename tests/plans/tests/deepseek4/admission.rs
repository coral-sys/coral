//! **The longest text of a target, at admission and behind it.** A target may say a smaller number
//! than the checkpoint's `config.json` (`DeepSeek4::longest`), and its tables of angles end there.
//! The pages have room for more. So admission goes by the target's number: the start's rule for the
//! longest request, the front end's own admission, the tiny model in the engine's session, and the
//! loader's check of the files.
use coral_plan_ir::each_part::Sequential;
use crate::cpu_session::{with_session, Small, Store, REQUEST_SLOTS};
use crate::session::{prompt, published, walk_says};
use coral_runtime_runner::loader::{
    check_weights, WeightSourceFault, WeightTensorRefusal, CheckpointWeightsRefusal,
};
use coral_format_tensor::safetensors::Safetensors;
use coral_frontend_openai::admit::{
    self, AdmittedRequest, RefusedRequest, ServedModel, DecodeRule, TextFiles,
};
use coral_frontend_openai::parse::completion::{completion, Completion};
use coral_model_deepseek4::graph::WINDOW_ANGLES;
use coral_plan_ir::plugin::Library;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::open::{StoreConfigWire, TableConfigWire};
use coral_plan_schema::token_step::{elements, ops, vocab_of, TokenModel};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_server_startup::longest;
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::checkpoint;
use coral_test_plans::deepseek4::{Tiny, V4Library, V4Rule};
use coral_test_plans::made_up::Kernels;
use coral_runtime_requests::{ModelInfo, RuleInfo};
use std::collections::BTreeMap;

/// The words of the target's longest text. The file says 512, and a request's pages have room for
/// as many.
const LONGEST: u64 = 40;
/// A prompt that the published code was asked, and the words that fill the text behind it.
const PROMPT_TOKENS: usize = 17;
const REST: u32 = LONGEST as u32 - PROMPT_TOKENS as u32;

/// What the front end knows of `model`: the longest request is what the start says for these pages.
fn front(of: &Tiny, model: &TokenModel) -> ServedModel {
    let (rows, width) = of.table();
    let table = Some(TableConfigWire {
        requests: rows as u64,
        max_units_per_request: width as u64,
        update_plans: vec![],
    });
    let store = StoreConfigWire {
        units: of.pages,
        reserved_pages: 0,
        parts: 1,
        cells_per_unit: of.page_rows,
        table,
        steps_read: None,
        pass_rows: false,
    };
    let places = longest(model, &[store]).expect("a store with its table");
    let rule = |r: &coral_plan_schema::data::RegisteredSpecWire| RuleInfo {
        id: r.id.clone(),
        words: r.attributes.clone(),
    };
    let rules = model.reference.data.decode.iter().map(rule).collect();
    let files = TextFiles {
        config: of.config().into_bytes(),
        ..TextFiles::default()
    };
    let served = DecodeRule {
        id: ops::SAMPLE_ONE,
        vocab: vocab_of,
        settings: coral_server_startup::token_settings,
    };
    ServedModel::load(
        &ModelInfo {
            name: b"m".to_vec(),
            rules,
            max_request_tokens: places,
            width: 1,
        },
        &files,
        served,
    )
    .expect("the model loads")
}

/// A client asks for `most` words behind `prompt`.
fn admit(
    served: &ServedModel,
    prompt: &[u32],
    most: u32,
) -> Result<AdmittedRequest, RefusedRequest> {
    let body = format!(r#"{{"prompt":{prompt:?},"max_tokens":{most},"temperature":0}}"#);
    let Completion::Served(parsed) = completion(body.as_bytes(), served.vocab()).expect("parses")
    else {
        panic!("keys that are served: {body}")
    };
    admit::completion(served, &parsed)
}

/// The numbers of the tensor `name` for `model`: of a table of angles as many rows as it has.
fn numbers(held: &BTreeMap<String, Vec<f32>>, model: &TokenModel, name: &str) -> Vec<f32> {
    let mut tensors = model.reference.data.weights.iter().flat_map(|w| &w.tensors);
    let tensor = tensors
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tensor {name}"));
    held[name][..elements(&tensor.shape) as usize].to_vec()
}

/// What the engine's session over `model` says behind `prompt`: `most` words, and whether the
/// answer ended well. The session itself takes as many rows as the pages have room for.
fn says(of: &Tiny, model: &TokenModel, prompt: &[u32], most: u32) -> (Vec<u32>, bool) {
    let (held, plans) = (of.stored(), of.plans_of(model).expect("plans"));
    let weights = |name: &str| numbers(&held, model, name);
    let (page_rows, stores) = (of.page_rows, Store::one(of.pages, of.table()));
    let data = model_of(model.reference.data.clone());
    let small = Small {
        plans,
        model: data,
        weights: &weights,
        apart: &[],
        page_rows,
        stores,
        request_slots: REQUEST_SLOTS,
    };
    let mut heard = None;
    with_session::<V4Library<Kernels>, V4Rule, _, _>(small, |mut live| {
        let mut alone = [live.admit(prompt, most)];
        live.whole(&mut alone, 8).unwrap_or_else(|e| panic!("{e}"));
        heard = Some(alone[0].heard());
        live.close();
    });
    heard.expect("an answer")
}

/// **A text of exactly the target's length is served, with the published tokens to its end, and one
/// token more is refused at admission**, with both numbers, whether the prompt or the budget is
/// longer. Nothing is cut. Control: a target without a number takes the same request, up to what
/// its pages have room for.
#[test]
fn a_text_of_the_longest_length_is_served_and_one_word_more_is_refused() {
    let of = Tiny::of(8);
    let model = of.no_longer_than(LONGEST, LONGEST);
    let served = front(&of, &model);
    let whole = admit(&served, &prompt(PROMPT_TOKENS), REST).expect("the longest text");
    assert_eq!((whole.prompt.len(), whole.max_new), (PROMPT_TOKENS, REST));
    assert_eq!(
        says(&of, &model, &whole.prompt, whole.max_new),
        (
            published(&of, PROMPT_TOKENS).0[..REST as usize].to_vec(),
            true
        )
    );
    for (words, most, asked) in [
        (PROMPT_TOKENS, REST + 1, 41),
        (PROMPT_TOKENS + 1, REST, 41),
        (40, 1, 41),
        (41, 1, 42),
    ] {
        let refused = admit(&served, &prompt(words), most).err();
        assert_eq!(
            refused,
            Some(RefusedRequest::TooLarge {
                asked,
                limit: LONGEST
            }),
            "{words} words and {most}"
        );
    }
    let all = front(&of, &of.no_longer_than(u64::MAX, u64::MAX));
    assert_eq!(
        (served.max_request_tokens(), all.max_request_tokens()),
        (40, 512)
    );
    assert!(admit(&all, &prompt(PROMPT_TOKENS), REST + 1).is_ok());
}

/// **A target may end its texts before its tables**: admission goes by the texts, and the tables
/// stay as long as the kernels want them. Behind admission the tokens would still be right here, up
/// to the tables' end.
#[test]
fn the_door_goes_by_the_texts_and_not_by_the_tables() {
    let of = Tiny::of(8);
    let model = of.no_longer_than(u64::MAX, LONGEST);
    let served = front(&of, &model);
    assert_eq!(served.max_request_tokens(), LONGEST as u32);
    assert!(admit(&served, &prompt(PROMPT_TOKENS), REST).is_ok());
    let refused = admit(&served, &prompt(PROMPT_TOKENS), REST + 1).err();
    assert_eq!(
        refused,
        Some(RefusedRequest::TooLarge {
            asked: LONGEST + 1,
            limit: LONGEST
        })
    );
    let table = model
        .reference
        .data
        .weights
        .iter()
        .flat_map(|w| &w.tensors)
        .find(|t| t.name == WINDOW_ANGLES);
    assert_eq!(table.expect("the table").shape[0], 512);
    let want = walk_says(&of, PROMPT_TOKENS, 64).0;
    assert_eq!(
        says(&of, &model, &prompt(PROMPT_TOKENS), want.len() as u32),
        (want, true)
    );
}

/// **Why admission has to hold**: behind the last row of its tables the session says other tokens
/// than the graph's, and refuses nothing.
#[test]
fn behind_the_tables_the_words_are_wrong_in_silence() {
    let of = Tiny::of(8);
    let want = walk_says(&of, PROMPT_TOKENS, 64).0;
    let (words, ended) = says(
        &of,
        &of.no_longer_than(LONGEST, LONGEST),
        &prompt(PROMPT_TOKENS),
        want.len() as u32,
    );
    // The word that the last row's step gives is the last right one.
    let right = REST as usize + 1;
    assert!(ended && words.len() == want.len());
    assert_eq!(words[..right], want[..right]);
    assert_ne!(words[right..], want[right..]);
}

/// Planted: the tables as `coral pin` makes them for the file's own length. **They are refused by
/// their shape** before a session opens. Control: those of the target's length are taken.
#[test]
fn tables_of_the_files_own_length_are_refused_by_their_shape() {
    let of = Tiny::of(8);
    let (short, own, held) = (
        of.no_longer_than(LONGEST, LONGEST),
        of.no_longer_than(u64::MAX, u64::MAX),
        of.stored(),
    );
    let model = model_of(short.reference.data.clone());
    let check = |tables: &TokenModel| {
        let sources = model_of(tables.reference.data.clone()).weights;
        let (header, data) = checkpoint::file(&sources, |name| numbers(&held, tables, name));
        let digest = file_digest(&[&header[..], &data[..]].concat());
        let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
            panic!("the file reads")
        };
        check_weights::<Safetensors, <V4Library<Kernels> as Library>::Codecs, _>(
            &model,
            &[file],
            &[digest],
            &Sequential,
        )
        .map(drop)
    };
    assert_eq!(check(&short), Ok(()));
    let first = model
        .weights
        .iter()
        .position(|w| w.tensors[0].name == WINDOW_ANGLES)
        .expect("the first table");
    assert_eq!(
        check(&own),
        Err(CheckpointWeightsRefusal::Source(
            first,
            0,
            WeightSourceFault::Tensor(WeightTensorRefusal::Shape)
        ))
    );
}
