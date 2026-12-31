//! The program that asks the texts is red where it has to be: a fault that is taken, one that is
//! refused for another reason, one whose twin is refused, and a file that says something it does
//! not know.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_test_contract_malformed::{judged, texts, TextAnswer, Came, TextRunner, TextToAsk};
use std::path::Path;

const FILE: &str = r#"piece build
use coral_plan_schema::binary::{BinaryCall, BinaryParam, BinaryParamKind};
const fn p(name: &'static str) -> BinaryParam {
    BinaryParam { name, kind: BinaryParamKind::Ptr, field: None, range32: false, multiple_of: 1 }
}
pub const COPY: Binary = Binary { entry: "e", call: BinaryCall::Code, block: [1, 1, 1], consts: &[], tune: &[], texts: &[], picks: &[], masks: &[], params: &[p("x"), p("y")], structs: &[] };
end
text copies with build
#[part]
pub fn copy<const W: usize, n: Live<ROWS>>(x: In![f32; n, W], y: Out![f32; n, W]) {
    items![n];
    let [x] = ports![x];
    y = op("o/f", [W], [x]);
}
#[kernel_contract({ binary: COPY, W: 8, on: HERE },)]
pub fn c<const W: usize, rows: Live<ROWS>>(io: copy::Buffers<W, rows>) {
    launch([1], binary { x: &io.x, y: &mut io.y });
    copy(io);
    in_ranges![];
}
end
asks c 0 4
text copies_nothing of copies
- y: &mut io.y }
+ z: &mut io.y }
fault a/refused of copies
- x: &io.x, y
+ y
says a parameter of the build is given nothing
fault a/taken of copies
- "o/f"
+ "o/g"
says nobody refuses another name
fault a/another-reason of copies
- x: &io.x, y
+ y
says a grid has three sizes
fault a/no-twin of copies_nothing
- x: &io.x, z
+ z
says a parameter of the build is given nothing
fault a/of-rustc of copies
- &io.x
+ &io.w
says rustc no field `w`
fault a/at-a-start of copies
- "o/f"
+ "o/g"
says start two_rows: Ambiguous
fault a/before-a-start of copies
- x: &io.x, y
+ y
says start two_rows: Ambiguous
fault a/no-word of copies
- in_ranges![];
+ out_of_ranges![];
says a parameter of the build is given nothing
"#;

#[test]
fn each_answer_is_told_for_what_it_is() {
    let all = texts(&[("here".into(), FILE.into())]).unwrap_or_else(|e| panic!("{e}"));
    let honest = all.honest.iter().map(|h| (&h.code, &h.asks));
    let asked: Vec<_> = honest
        .chain(all.faults.iter().map(|f| (&f.code, &f.asks)))
        .map(|(code, asks)| TextToAsk {
            code,
            asks,
            alone: false,
        })
        .collect();
    let run =
        TextRunner::new(Path::new(env!("CARGO_TARGET_TMPDIR"))).unwrap_or_else(|e| panic!("{e}"));
    let came = run.ask(&asked).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(came[0], TextAnswer::Taken);
    let twin = |name: &str| &came[usize::from(name == "copies_nothing")];
    let told: Vec<_> = (all.faults.iter().zip(&came[2..]))
        .map(|(f, came)| (f.of.as_str(), judged(f, came, twin(&f.twin)).0))
        .collect();
    assert_eq!(
        told,
        [
            ("a/refused", Came::Refused),
            ("a/taken", Came::Taken),
            ("a/another-reason", Came::Other),
            ("a/no-twin", Came::NoTwin),
            ("a/of-rustc", Came::Refused),
            ("a/at-a-start", Came::AtStart),
            ("a/before-a-start", Came::Other),
            ("a/no-word", Came::Other),
        ],
        "{came:#?}"
    );
}

#[test]
fn a_file_is_read_whole_or_refused() {
    for (more, why) in [
        ("fault b of nobody\n- a\nsays b\n", "no text above"),
        (
            "fault b of copies\n- W: 8\n+ W: 8\nsays b\n",
            "nothing is changed",
        ),
        (
            "fault b of copies\n- there is no such word\nsays b\n",
            "stands there 0 times",
        ),
        (
            "fault b of copies\n- in_ranges![];\n",
            "the words of its refusal",
        ),
        ("text copies of copies\n- W: 8\n+ W: 9\n", "two texts"),
        (
            "text other of copies\n- W: 8\n+ W: 9\nsays b\n",
            "has no `says`",
        ),
        ("right b of copies\n", "says why"),
        ("cannot b\n", "says why"),
        ("falut b of copies\n", "no line of a file"),
        ("piece build\nend\n", "two pieces"),
    ] {
        let said = texts(&[("here".into(), format!("{FILE}{more}"))]).expect_err(more);
        assert!(said.contains(why), "{more:?}: {said}");
    }
}
