//! The HTTP frontend over an engine that admits nobody: which files, rules and pictures it takes.
use super::*;
use crate::token_settings;
use coral_server_worker::wire::{
    FaultWire, ModelInfo, RequestWire, RuleInfo, ServerEndReason, StreamItemWire, SubmitErrorWire,
    WaitingClient,
};
use coral_server_worker::{Engine, ItemStream, NextPoll, PendingAdmission};

/// The decode rule that the engine here serves.
const RULE: &str = "test/one";

/// An engine that only says which model it has.
struct Quiet(ModelInfo);

/// Its queue, which refuses every request as busy.
struct Refuses;

/// The refusal.
struct Refusal;

/// The stream of an admitted request. There is none here.
enum Never {}

impl Engine for Quiet {
    type Client = Refuses;
    type Closed = ();

    fn client(&self) -> Result<Refuses, FaultWire> {
        Ok(Refuses)
    }

    fn model_info(&self) -> Option<ModelInfo> {
        Some(self.0.clone())
    }

    fn poll(&mut self) -> Result<NextPoll, FaultWire> {
        Ok(NextPoll::Idle)
    }

    fn close(self, _: ServerEndReason) -> Result<(), FaultWire> {
        Ok(())
    }
}

impl RequestQueue for Refuses {
    type Answer = Refusal;

    fn ask(&self, _: RequestWire) -> Refusal {
        Refusal
    }
}

impl PendingAdmission for Refusal {
    type Stream = Never;

    fn take(&mut self) -> Option<Result<Never, SubmitErrorWire>> {
        Some(Err(SubmitErrorWire::Busy))
    }

    fn give_up(self) {}
}

impl ItemStream for Never {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        match *self {}
    }

    fn wake_on(&mut self, _: WaitingClient) {
        match *self {}
    }

    fn stop(self, _: u32) {
        match self {}
    }
}

/// The served engine, whose deployment holds [`RULE`] and the rules `also_holds`.
fn engine(also_holds: &[&'static str]) -> ServedEngine<Refuses> {
    let rules = [&[RULE][..], also_holds].concat();
    let info = ModelInfo {
        name: b"m".to_vec(),
        rules: rules
            .into_iter()
            .map(|id| RuleInfo {
                id: id.into(),
                words: vec![],
            })
            .collect(),
        max_request_tokens: 64,
        width: 1,
    };
    ServedEngine::start(1, |_| Quiet(info)).expect("a thread")
}

/// The HTTP frontend of a checkpoint needs only a `config.json`. It is refused without one, with
/// one of another model, and when a file cannot be read.
#[test]
fn the_http_frontend_is_checked_against_the_model() {
    let engine = engine(&[]);
    let rule = DecodeRule {
        id: RULE,
        vocab: |_| Some(100),
        settings: token_settings,
    };
    let config = |vocab: u32| {
        format!(r#"{{"vocab_size":{vocab},"max_position_embeddings":64,"eos_token_id":9}}"#)
    };
    let over = |file: Option<String>| {
        let mut read = |name: &str| {
            Ok(file
                .clone()
                .filter(|_| name == "config.json")
                .map(String::into_bytes))
        };
        openai_frontend(&engine, &[rule], None, "test", &mut read).err()
    };
    assert_eq!(over(Some(config(100))), None);
    assert!(over(None).is_some_and(|e| e.contains("no config.json")));
    assert!(over(Some(config(7))).is_some());
    let unread = openai_frontend(&engine, &[rule], None, "test", &mut |name| {
        Err(format!("{name}: off its pin"))
    });
    assert!(unread.is_err_and(|e| e.contains("off its pin")));
    // For a target that takes pictures, the words of the deployment's rule must say how, and the
    // checkpoint's vocabulary must have the tokens of that form.
    let mut read = |name: &str| Ok((name == "config.json").then(|| config(100).into_bytes()));
    let mut with =
        |of: PicturesOf| openai_frontend(&engine, &[rule], Some(of), "test", &mut read).err();
    assert!(with(|_| None).is_some_and(|e| e.contains("decode rule test/one names none")));
    let form = |words: &[u64]| {
        let size = PictureSize {
            rows: 2,
            columns: 2,
        };
        let form = PictureForm {
            start: "<b>",
            place: "<p>",
            end: "<e>",
            padding: "",
            tokens_per_picture: 1,
            most: 1,
            size,
            input: "p",
        };
        words.is_empty().then_some(form)
    };
    assert!(with(form).is_some_and(|e| e.contains("PictureToken")));
}

/// **The one rule that is both in the target's list and in the deployment is served**, wherever it
/// stands in either. If the deployment holds none or two of the target's rules, that is refused
/// before a file is read, and the refusal names the rules in both, the target's and the
/// deployment's. The engine also reports the deployment's rules that the target did not list:
/// coral-server-command refuses a session that has one.
#[test]
fn the_one_rule_that_the_deployment_holds_is_served() {
    let rule = |id| DecodeRule {
        id,
        vocab: |_| Some(100),
        settings: token_settings,
    };
    let served = |also_holds: &[&'static str], listed: &[DecodeRule]| {
        let engine = engine(also_holds);
        let mut files = vec![];
        let web = openai_frontend(&engine, listed, None, "test", &mut |name| {
            files.push(name.to_string());
            let config = br#"{"vocab_size":100,"max_position_embeddings":64,"eos_token_id":9}"#;
            Ok((name == "config.json").then(|| config.to_vec()))
        });
        let refused = web.as_ref().is_err();
        assert_eq!(
            files.is_empty(),
            refused,
            "a refusal comes before a file is read: {files:?}"
        );
        assert_eq!(
            engine.rules(),
            [&[RULE][..], also_holds].concat(),
            "the whole table, whichever of them is served"
        );
        web.map(|web| web.rule())
    };
    let (own, two, three) = (rule(RULE), rule("test/two"), rule("test/three"));
    assert_eq!(served(&[], &[own]), Ok(RULE));
    assert_eq!(served(&["test/two"], &[three, two]), Ok("test/two"));
    assert_eq!(served(&["test/three"], &[two, own]), Ok(RULE));
    let refused = |n: usize, both: &str, listed: &str, held: &str| {
        Err(format!(
            "one decode rule is served, and the deployment holds {n} of those that the target lists: [{both}] of [{listed}]; the deployment's are [{held}]"
        ))
    };
    assert_eq!(
        served(&[], &[two, three]),
        refused(0, "", "test/two, test/three", RULE)
    );
    let (listed, held) = ("test/three, test/one, test/two", "test/one, test/two");
    assert_eq!(
        served(&["test/two"], &[three, own, two]),
        refused(2, "test/one, test/two", listed, held)
    );
}
