//! Tests of DeepSeek-V4's chat text. The checkpoint has no template, only Python code
//! (`encoding/encoding_dsv4.py`), so `deepseek_v4_flash.chat_template.jinja` is a template that
//! writes the same text. The four conversations that the authors test their code with come out byte
//! for byte (tools, thinking and tasks included), and so do the plain chats that this server takes.
use std::sync::Arc;

use minijinja::value::{Enumerator, Object};
use minijinja::Value;

use super::{ChatSegments, ChatTemplate, ContentFormat, SegmentKind};
use crate::parse::json::{Malformed, Reader};

const TEMPLATE: &str = include_str!("deepseek_v4_flash.chat_template.jinja");

/// A JSON object with its keys in the file's order, as a Python dict has them.
#[derive(Debug)]
struct Ordered(Vec<(Value, Value)>);

impl Object for Ordered {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(self.0.iter().map(|(k, _)| k.clone()).collect())
    }
}

/// The JSON value at `r`, in the form in which vLLM hands a conversation to a template: a string
/// `content` becomes one text part, and a call's `arguments` become an object.
fn value(r: &mut Reader<'_>) -> Result<Value, Malformed> {
    Ok(match r.peek() {
        Some(b'{') => {
            let mut entries = Vec::new();
            r.object(|r, key| {
                let mut v = value(r)?;
                match (key.as_slice(), v.as_str().map(str::to_owned)) {
                    (b"content", Some(text)) => {
                        let part = Ordered(vec![
                            ("type".into(), "text".into()),
                            ("text".into(), text.into()),
                        ]);
                        v = Value::from(vec![Value::from_object(part)]);
                    }
                    (b"arguments", Some(text)) => v = value(&mut Reader::new(text.as_bytes()))?,
                    _ => {}
                }
                entries.push((
                    Value::from(String::from_utf8(key).map_err(|_| Malformed)?),
                    v,
                ));
                Ok::<(), Malformed>(())
            })?;
            Value::from_object(Ordered(entries))
        }
        Some(b'[') => {
            let mut items = Vec::new();
            r.array(|r| {
                items.push(value(r)?);
                Ok::<(), Malformed>(())
            })?;
            Value::from(items)
        }
        Some(b'"') => Value::from(String::from_utf8(r.string()?).map_err(|_| Malformed)?),
        Some(b't' | b'f') => Value::from(r.bool()?),
        Some(b'n') if r.null() => Value::from(()),
        _ => {
            let number = std::str::from_utf8(r.number()?).map_err(|_| Malformed)?;
            Value::from(number.parse::<i64>().map_err(|_| Malformed)?)
        }
    })
}

fn template() -> ChatTemplate {
    ChatTemplate::new(TEMPLATE, &[], &[]).expect("the template compiles")
}

/// One of the authors' test files: its messages, and the tools given beside them (`none` if there
/// are none).
fn read(file: &str) -> (Value, Value) {
    let v = value(&mut Reader::new(file.as_bytes())).expect("a JSON file");
    match v.get_attr("messages") {
        Ok(messages) if !messages.is_undefined() => (messages, v.get_attr("tools").expect("tools")),
        _ => (v, Value::from(())),
    }
}

#[test]
fn the_authors_four_files_come_out_byte_for_byte() {
    let files = [
        (
            include_str!("deepseek_v4/test_input_1.json"),
            include_str!("deepseek_v4/test_output_1.txt"),
            true,
        ),
        (
            include_str!("deepseek_v4/test_input_2.json"),
            include_str!("deepseek_v4/test_output_2.txt"),
            true,
        ),
        (
            include_str!("deepseek_v4/test_input_3.json"),
            include_str!("deepseek_v4/test_output_3.txt"),
            true,
        ),
        (
            include_str!("deepseek_v4/test_input_4.json"),
            include_str!("deepseek_v4/test_output_4.txt"),
            false,
        ),
    ];
    for (i, (input, want, thinking)) in files.into_iter().enumerate() {
        let (messages, tools) = read(input);
        let settings = [
            ("tools", tools),
            ("thinking", Value::from(thinking)),
            ("reasoning_effort", Value::from("low")),
        ]
        .map(|(k, v)| (k.to_owned(), v))
        .to_vec();
        let got = template().fill(messages, true, settings).expect("renders");
        assert_eq!(got, want, "file {}", i + 1);
    }
}

/// A chat as this server sends it to the template: roles and texts, nothing else. Thinking is on
/// and the effort is high, as in vLLM v0.34.0 when a request names neither.
#[test]
fn a_plain_chat_opens_a_thinking_answer() {
    let t = template();
    assert_eq!(t.content_format(), ContentFormat::OpenAi);
    let (roles, of) = (["system", "user", "assistant", "user"], [0u32, 1, 2, 3, 3]);
    let texts = ["Be brief.", "Hello", "Hi!", "One.", "Two."];
    let chat = ChatSegments::new(&roles, &of, &[SegmentKind::Text; 5], &texts).expect("a chat");
    let got = t.render(&chat, true).expect("renders");
    let rest = got
        .strip_prefix("<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum with no shortcuts permitted.\n")
        .expect("the effort's text first");
    let (_, chat) = rest
        .split_once("left unchecked.\n\n")
        .expect("the end of the effort's text");
    assert_eq!(chat, "Be brief.<｜User｜>Hello<｜Assistant｜></think>Hi!<｜end▁of▁sentence｜><｜User｜>One.\n\nTwo.<｜Assistant｜><think>");
}

/// The names that a request may set, and what they do, as vLLM v0.34.0 reads them.
#[test]
fn a_request_may_choose_thinking_and_effort() {
    let t = template();
    for name in [
        "thinking",
        "enable_thinking",
        "reasoning_effort",
        "drop_thinking",
    ] {
        assert!(t.reads(name), "{name}");
    }
    let chat = ChatSegments::new(&["user"], &[0], &[SegmentKind::Text], &["x"]).expect("a chat");
    let text = |settings: &[(&str, Value)]| {
        let settings = settings
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect();
        t.render_with(&chat, true, settings).expect("renders")
    };
    let (on, off) = (
        "<｜begin▁of▁sentence｜><｜User｜>x<｜Assistant｜><think>",
        "<｜begin▁of▁sentence｜><｜User｜>x<｜Assistant｜></think>",
    );
    assert_eq!(text(&[("reasoning_effort", "low".into())]), on);
    assert_eq!(text(&[("reasoning_effort", "medium".into())]), on);
    assert_eq!(text(&[("reasoning_effort", "none".into())]), off);
    assert_eq!(text(&[("thinking", false.into())]), off);
    assert_eq!(text(&[("enable_thinking", ().into())]), off);
    assert!(
        text(&[("reasoning_effort", "max".into())]).contains("Reasoning Effort: Beyond maximum")
    );
    assert_eq!(text(&[("reasoning_effort", "xhigh".into())]), text(&[]));
    // The effort `none` wins over a name that turns thinking on, and either of the two names turns
    // it on.
    assert_eq!(
        text(&[
            ("reasoning_effort", "none".into()),
            ("enable_thinking", true.into())
        ]),
        off
    );
    let both = [
        ("reasoning_effort", "low".into()),
        ("thinking", false.into()),
        ("enable_thinking", true.into()),
    ];
    assert_eq!(text(&both), on);
}

/// vLLM's encoder opens an assistant's turn after a system message; the authors' own does not.
#[test]
fn a_system_message_opens_the_assistants_turn() {
    let kinds = [SegmentKind::Text; 2];
    let chat =
        ChatSegments::new(&["system", "assistant"], &[0, 1], &kinds, &["S", "A"]).expect("a chat");
    let got = template()
        .render_with(&chat, true, vec![("thinking".to_owned(), false.into())])
        .expect("renders");
    assert_eq!(
        got,
        "<｜begin▁of▁sentence｜>S<｜Assistant｜></think>A<｜end▁of▁sentence｜>"
    );
}

/// A role that the authors' code does not know is refused, not written as another.
#[test]
fn an_unknown_role_is_refused() {
    let chat = ChatSegments::new(&["critic"], &[0], &[SegmentKind::Text], &["x"]).expect("a chat");
    assert!(template()
        .render(&chat, true)
        .expect_err("refused")
        .0
        .contains("Unknown role: critic"));
}
