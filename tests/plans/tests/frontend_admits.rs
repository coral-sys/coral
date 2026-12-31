//! The frontend's requests as the token rule reads them. The parameter names and layouts (`prompt`,
//! `max_new`, `sampling`, `stop`, `seed`) are written in two crates, coral-frontend-openai's
//! admission and coral-decode-rules's token `params_ok`; this test sends what admission builds
//! through `SampleOne::admits`, so a name or layout changed in one crate alone fails here. Both
//! refuse a prompt token past the vocabulary: the frontend early, the rule for every frontend.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: a mismatch fails the test loudly"
)]
use coral_decode_rules::token::sample_one::{vocab_of_words, SampleOne};
use coral_frontend_openai::admit::{self, AdmittedRequest, ServedModel, TextFiles};
use coral_frontend_openai::parse::completion::{completion, Completion};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
use coral_graph_ir::operators;
use coral_spec::model::value::{CodecIx, RuleIx, TensorCodec, WordKindData};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_server_startup::longest_told;
use coral_runtime_plugin::plugin::{NamedTensor, Request, TensorData};
use coral_runtime_requests::{
    IntKind, ModelInfo, NamedTensorWire, RequestWire, RuleInfo, TensorCodecWire,
};

operators! {
    /// The two ops that the rule asks for.
    type Ops = [Sample, FeedToken];
    struct Held;
}

/// The sixteen link words of a token rule (coral-decode-rules's token rule tests use the same).
const LINKS: [u64; 16] = [0, 0, 0, 1, 1, 0, 0, 1, 7, 2, 3, 5, 2, 0, 0, 0];

/// The vocabulary of both the rule and the frontend's model.
const VOCAB: u64 = 10;

fn rule_words() -> Vec<u64> {
    let mut w = LINKS.to_vec();
    w.push(VOCAB);
    w
}

/// The places of the engine for one request, and the model's context.
const PLACES: u64 = 64;

/// What an engine says whose one rule, over the same vocabulary, adds up to `width` steps a record.
fn info(width: u32) -> ModelInfo {
    let rule = RuleInfo {
        id: "coral/sample-one".into(),
        words: rule_words(),
    };
    ModelInfo {
        name: b"m".to_vec(),
        rules: vec![rule],
        max_request_tokens: PLACES,
        width,
    }
}

/// The frontend's served model: one decode rule, `SampleOne` over the same vocabulary, context 64.
fn served() -> ServedModel {
    served_by(&info(1))
}

/// The frontend's served model over an engine that says `info`.
fn served_by(info: &ModelInfo) -> ServedModel {
    let config =
        format!(r#"{{"vocab_size":{VOCAB},"max_position_embeddings":64,"eos_token_id":9}}"#);
    let files = TextFiles {
        config: config.into_bytes(),
        ..TextFiles::default()
    };
    let rule = admit::DecodeRule {
        id: "coral/sample-one",
        vocab: vocab_of_words,
        settings: coral_server_startup::token_settings,
    };
    ServedModel::load(info, &files, rule).expect("the model loads")
}

/// The engine's form of tensors, field by field.
fn tensors(list: &[NamedTensorWire]) -> Vec<NamedTensor> {
    let codec = |c| match c {
        TensorCodecWire::Int(k) => TensorCodec::Int(match k {
            IntKind::U8 => WordKindData::U8,
            IntKind::U32 => WordKindData::U32,
            IntKind::I32 => WordKindData::I32,
            IntKind::U64 => WordKindData::U64,
            IntKind::I64 => WordKindData::I64,
        }),
        TensorCodecWire::Table(c) => TensorCodec::Table(CodecIx(c)),
    };
    let one = |t: &NamedTensorWire| NamedTensor {
        name: t.name.clone(),
        data: TensorData {
            codec: codec(t.data.codec),
            shape: t.data.shape.clone(),
            bytes: t.data.bytes.clone(),
        },
    };
    list.iter().map(one).collect()
}

/// The engine's form of a request, field by field.
fn of_wire(r: &RequestWire) -> Request {
    Request {
        inputs: tensors(&r.inputs),
        params: tensors(&r.params),
        rule: RuleIx(r.rule),
    }
}

/// What admission makes of a completion `body`.
fn admitted(served: &ServedModel, body: &str) -> AdmittedRequest {
    let Completion::Served(parsed) = completion(body.as_bytes(), served.vocab()).expect("parses")
    else {
        panic!("served keys only: {body}");
    };
    admit::completion(served, &parsed).expect("admitted")
}

/// **The token rule admits every request the frontend builds, and counts its steps as the
/// frontend's budget says**: a prompt and budget alone; every sampling key, a seed and a stop
/// token; greedy. Controls: the same request with `max_new` renamed, and one with a prompt token
/// equal to the vocabulary, are refused by the rule.
#[test]
fn the_token_rule_admits_what_the_frontend_sends() {
    let rule = <SampleOne<Ops, Held> as DecodeSpec<Ops>>::of_words(&rule_words())
        .expect("seventeen words");
    let s = served();
    for body in [
        r#"{"prompt":[1,2,3],"max_tokens":5}"#,
        r#"{"prompt":[1,2],"max_tokens":4,"temperature":0.7,"top_k":3,"top_p":0.9,"min_p":0.05,"seed":4294967298,"stop_token_ids":[4]}"#,
        r#"{"prompt":[5],"max_tokens":1,"temperature":0}"#,
    ] {
        let a = admitted(&s, body);
        let r = of_wire(&a.request);
        assert!(
            StepRule::<Ops>::admits(&rule, &r),
            "the rule refuses the frontend's request for {body}"
        );
        let steps = u64::try_from(a.prompt.len()).expect("a length") + u64::from(a.max_new) - 1;
        assert_eq!(
            StepRule::<Ops>::max_steps_exec(&rule, &r),
            Some(steps),
            "{body}"
        );
    }
    // Control: another frontend, one that does not compare the prompt with the vocabulary, gets the
    // rule's refusal.
    let mut past = admitted(&s, r#"{"prompt":[1,2,9],"max_tokens":5}"#);
    assert!(
        StepRule::<Ops>::admits(&rule, &of_wire(&past.request)),
        "the largest token"
    );
    past.request.inputs[0].data = coral_runtime_requests::tensor::of_u32s(&[1, 2, 10]);
    assert!(
        !StepRule::<Ops>::admits(&rule, &of_wire(&past.request)),
        "a prompt token past the vocabulary must be refused"
    );
    let mut renamed = admitted(&s, r#"{"prompt":[1,2,3],"max_tokens":5}"#);
    let budget = renamed
        .request
        .params
        .iter_mut()
        .find(|t| t.name == "max_new")
        .expect("a budget parameter");
    budget.name = "max_tokens".into();
    assert!(
        !StepRule::<Ops>::admits(&rule, &of_wire(&renamed.request)),
        "a renamed parameter must be refused"
    );
}

/// **A request that leaves its length to the server (`max_tokens` null) is taken under a rule that
/// judges six steps at once, where no plan has a step with draft tokens**: the frontend gives it
/// all that is left of the longest request, which the server reckons with the rule's own width, and
/// admission finds a place for each step and for the five behind the last. Control: reckoned with
/// the width of such plans, which is 1, it asks for four places more than the engine has, and so
/// does every other request that leaves its length to the server.
#[test]
fn a_request_without_a_length_fits_under_a_rule_for_draft_tokens() {
    let rule =
        <SampleOne<Ops, Held> as DecodeSpec<Ops>>::of_words(&[&rule_words()[..], &[6]].concat())
            .expect("seventeen words");
    // What admission compares with the engine's places (`places_asked` of
    // coral-runtime-output-streams).
    let asked = |width: u32, prompt: &str| {
        let longest = longest_told(&info(width));
        let s = served_by(&ModelInfo {
            max_request_tokens: longest,
            ..info(width)
        });
        let r =
            of_wire(&admitted(&s, &format!(r#"{{"prompt":{prompt},"max_tokens":null}}"#)).request);
        assert!(
            StepRule::<Ops>::admits(&rule, &r),
            "the rule refuses the request"
        );
        let steps = StepRule::<Ops>::max_steps_exec(&rule, &r).expect("a number of steps");
        (
            longest,
            steps + u64::from(StepRule::<Ops>::width_exec(&rule)) - 1,
        )
    };
    for prompt in ["[1]", "[1,2,3,4,5,6,7,8]"] {
        assert_eq!(
            asked(StepRule::<Ops>::width_exec(&rule), prompt),
            (PLACES - 4, PLACES),
            "{prompt}"
        );
        assert_eq!(asked(1, prompt), (PLACES, PLACES + 4), "{prompt}");
    }
}
