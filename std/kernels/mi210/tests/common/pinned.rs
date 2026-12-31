//! Holds the catalog's answers by one SHA-256 an entry, over every field in every class of rows and
//! on every rank: what the entry covers, the whole contract with the plan's numbers, the graph
//! value of each port and output, and the buffers' roles. The pins stand in `pins.rs`.
use super::catalog;
use coral_kernel_mi210::catalog::TARGET;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::normal::normal;
use std::io::Write;
use std::process::{Command, Stdio};

/// An entry and its pin.
#[derive(Clone, Copy)]
pub struct Entry {
    /// Its name behind `coral.mi210/`.
    pub id: &'static str,
    /// The covered operations: each one's inputs and the length of its value. Input `n` below 10 is
    /// the value of operation `n`; 101 and 102 are the two parts of the first operation's own
    /// value, and 100 is that value, for a gather on several ranks.
    pub ops: &'static [(&'static [u64], u64)],
    /// SHA-256 over every answer.
    pub pin: &'static str,
}

/// The number of the plan's operation at place `n` of a need: none that a default gives.
fn op(n: u64) -> u64 {
    12 + n
}

/// The codecs of the plan, each at a number of its own.
const CODECS: [&str; 5] = [
    "coral/u32",
    "coral/f32",
    "coral/i32",
    "coral/i64",
    "coral/bf16",
];

/// The plan's parameters.
const PARAMS: [&str; 6] = ["requests", "slots", "rows", "picks", "prev", "pages"];

fn param(role: &str) -> ParamIxWire {
    ParamIxWire(
        6 + PARAMS
            .iter()
            .position(|p| *p == role)
            .expect("a parameter of the plan") as u64,
    )
}

fn policy() -> PolicyWire {
    let codecs = CODECS
        .iter()
        .map(|c| RegisteredSpecWire {
            id: (*c).into(),
            attributes: vec![],
        })
        .collect();
    PolicyWire {
        ops: vec![],
        codecs,
        decode: vec![],
        laws: vec![],
        parts: vec![],
    }
}

/// What a plan asks for `e` at a class and a rank, for the operations and the part that its entry
/// covers.
fn need<'a>(
    e: &Entry,
    policy: &'a PolicyWire,
    rows: BatchBucketWire,
    covers: &CoversWire,
    rank: u64,
) -> NeedWire<'a> {
    let node = |n: u64| NodeIdWire {
        base: NodeIxWire(n % 100),
        sub: 0,
    };
    let input = |n: u64| {
        if n > 100 {
            NodeIdWire {
                base: NodeIxWire(0),
                sub: n - 100,
            }
        } else {
            node(n)
        }
    };
    let ops = e
        .ops
        .iter()
        .enumerate()
        .map(|(n, (inputs, len))| NeedOpWire {
            node: node(n as u64),
            mode: covers.ops[n].mode,
            steps: covers.ops[n].steps,
            inputs: inputs.iter().map(|i| input(*i)).collect(),
            op: op(n as u64),
            len: *len,
        });
    let [part] = &covers.parts[..] else {
        panic!("{} covers another number of parts than one", e.id)
    };
    let part = match part {
        PartPatternWire::Whole => PartNeedWire::Whole,
        PartPatternWire::Copy { count } => PartNeedWire::Copy {
            rank,
            count: *count,
        },
        PartPatternWire::Split { axis, count } => PartNeedWire::Split {
            axis: *axis,
            index: rank,
            count: *count,
        },
        PartPatternWire::AllRanks { count } => PartNeedWire::AllRanks { count: *count },
        PartPatternWire::ByRows { count } => PartNeedWire::ByRows { count: *count },
        PartPatternWire::Alike { count } => PartNeedWire::Alike { count: *count },
    };
    // A join launches on both ranks at once.
    let joint = e.ops[0].0.iter().any(|n| *n >= 100);
    let ranks = if part == PartNeedWire::Whole && !joint {
        vec![5]
    } else {
        vec![4, 5]
    };
    // The pool of the plans: 64 KiB from page to page of a layer on one GPU, half on each of two.
    let page_bytes = 65_536 / ranks.len() as u64;
    NeedWire {
        policy,
        leaves: &[],
        target: TARGET.into(),
        ops: ops.collect(),
        bucket: rows,
        max_picked_tokens: rows.requests,
        item: ItemFormWire::Row,
        part,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: page_bytes,
            cells_per_unit: 16,
            layer: 3,
            max_requests: 40,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: PARAMS.iter().map(|p| ((*p).into(), param(p))).collect(),
        rank,
        device: ranks[rank as usize],
        ranks,
    }
}

/// An answer of an entry: its class, its rank, what was asked and what the catalog built.
pub struct Answer {
    pub class: BatchBucketWire,
    pub rank: u64,
    pub built: BuiltWire,
}

/// What `e` covers, and its answers in every class and on every rank. An event's reads, writes and
/// facts are sets: they stand sorted.
pub fn answers(e: &Entry) -> (CoversWire, Vec<Answer>) {
    let id = format!("coral.mi210/{}", e.id);
    let (catalog, policy) = (catalog(), policy());
    // One name can stand there twice, for steps of one row a request and for those of several: they
    // cover the same but for the classes.
    let entries: Vec<_> = catalog.entries.iter().filter(|e| e.id == id).collect();
    let first = entries.first().unwrap_or_else(|| panic!("no entry {id}"));
    let mut covers = CoversWire {
        buckets: vec![],
        ..first.covers.clone()
    };
    let mut out = vec![];
    for entry in entries {
        let of = &entry.covers;
        assert_eq!(
            CoversWire {
                buckets: covers.buckets.clone(),
                ..of.clone()
            },
            covers,
            "{id}"
        );
        assert!(!of.buckets.is_empty(), "{id} serves no class");
        let [part] = &of.parts[..] else {
            panic!("{id} covers another number of parts than one")
        };
        let ranks = if *part == PartPatternWire::Whole {
            1
        } else {
            2
        };
        for class in &of.buckets {
            assert!(
                !covers.buckets.contains(class),
                "{id}: two entries at {class:?}"
            );
            covers.buckets.push(*class);
            for rank in 0..ranks {
                let at = format!("{id} at {class:?}, rank {rank}");
                let need = need(e, &policy, *class, of, rank);
                let mut built = entry
                    .build
                    .of(&need)
                    .unwrap_or_else(|why| panic!("{at}: {why}"));
                built.contract = normal(built.contract).unwrap_or_else(|why| panic!("{at}: {why}"));
                out.push(Answer {
                    class: *class,
                    rank,
                    built,
                });
            }
        }
    }
    (covers, out)
}

/// The answers of `entries`, each with its entry's name.
pub fn all_answers<'a>(
    entries: impl IntoIterator<Item = &'a Entry>,
) -> Vec<(&'static str, Answer)> {
    entries
        .into_iter()
        .flat_map(|e| answers(e).1.into_iter().map(|a| (e.id, a)))
        .collect()
}

/// SHA-256 by the system's tool.
fn sha256(text: &str) -> String {
    let mut tool = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("sha256sum runs");
    tool.stdin
        .take()
        .expect("its input")
        .write_all(text.as_bytes())
        .expect("written");
    let out = tool.wait_with_output().expect("its output").stdout;
    String::from_utf8(out).expect("text")[..64].to_string()
}

/// The text of an answer, every field a line. No entry here has a contract that runs once in front
/// of it, and its text does not name the place where one would stand; nor the origin, by which the
/// startup finds the declaration: that comparison holds the origin.
fn text(a: &Answer) -> String {
    assert!(
        a.built.run_first.is_none(),
        "a pin has no place for this contract"
    );
    let built = BuiltWire {
        origin: None,
        ..a.built.clone()
    };
    let text = format!("{:?} {} {built:#?}", a.class, a.rank);
    ["run_first", "origin"].iter().fold(text, |text, none| {
        text.replacen(&format!("    {none}: None,\n"), "", 1)
    })
}

/// A change of what an entry covers and of an answer.
type Change = fn(&mut CoversWire, &mut BuiltWire);

const CHANGES: [(&str, Change); 10] = [
    ("an entry fact taken out", |_, b| {
        drop(b.contract.events[0].int_pre.remove(0))
    }),
    ("an entry fact weakened", |_, b| {
        let facts = b.contract.events[0].int_pre.iter_mut();
        let all = facts.filter_map(|f| {
            if let AssertWire::AllHold { conclusion, .. } = f {
                Some(conclusion)
            } else {
                None
            }
        });
        all.last()
            .expect("a fact that holds for all")
            .linear
            .constant += 1;
    }),
    ("a view one byte longer", |_, b| {
        b.contract.events[0].reads[0].cells[0].width += 1
    }),
    ("two parts of an output's place exchanged", |_, b| {
        let view = &mut b.contract.outputs[0].view;
        let terms = &mut view.cells[0].offset.linear.terms;
        if terms.len() > 1 {
            terms.reverse()
        } else {
            view.bounds.reverse()
        }
    }),
    // The prefix kernel gets one pointer three times, so the first two that are not the same.
    ("an argument of a launch exchanged with the next", |_, b| {
        let args = &mut b.contract.events[0].launches[0].args;
        let unlike = (1..args.len())
            .find(|i| args[*i] != args[i - 1])
            .expect("two unlike arguments");
        args.swap(unlike - 1, unlike);
    }),
    ("a buffer of another size", |_, b| {
        b.buffers[0].bytes = Some(1)
    }),
    ("one buffer more", |_, b| {
        b.buffers.push(b.buffers[0].clone())
    }),
    ("an item under another key", |_, b| {
        b.binding.item_group.linear.constant -= 1
    }),
    ("a covered operation with another constant", |c, _| {
        *c.ops[0].words.last_mut().expect("a word of the operation") = WordRuleWire::Is(10_000);
    }),
    ("an operation that has to follow", |c, _| {
        c.followed_by = Some(("coral/add".into(), vec![]))
    }),
];

/// The entry's answers are the pinned ones, and one change of its last answer, or of what it
/// covers, gives another SHA-256.
///
/// With `SHOW` set to the entry's name the answers are printed: here and at the last commit where
/// the test passes, the two texts say what changed.
fn hold(e: &Entry) {
    let (covers, all) = answers(e);
    if std::env::var("SHOW").is_ok_and(|name| name == e.id) {
        println!("{covers:#?}");
        all.iter()
            .for_each(|a| println!("{:?} rank {}\n{:#?}", a.class, a.rank, a.built));
    }
    let (last, before) = all.split_last().expect("an answer");
    let before: String = before.iter().map(text).collect();
    // An entry that names no operation behind its own says nothing there, and its text neither.
    let said = |covers: &CoversWire| format!("{covers:#?}").replace("\n    followed_by: None,", "");
    let pin = |covers: &CoversWire, last: &Answer| {
        sha256(&format!("{}{before}{}", said(covers), text(last)))
    };
    assert_eq!(
        pin(&covers, last),
        e.pin,
        "{}: to see both sides, set SHOW={} with --nocapture",
        e.id,
        e.id
    );
    for (what, change) in CHANGES {
        let (mut covers, mut built) = (covers.clone(), last.built.clone());
        change(&mut covers, &mut built);
        assert_ne!(
            pin(&covers, &Answer { built, ..*last }),
            e.pin,
            "{what}, in {}, leaves the SHA-256 as it was",
            e.id
        );
    }
}

/// Runs `check` on every one of `entries`, each in a thread of its own, and fails with what any of
/// them says.
pub fn each(entries: &[Entry], check: fn(&Entry)) {
    std::thread::scope(|s| {
        let all: Vec<_> = entries
            .iter()
            .map(|e| (e.id, s.spawn(move || check(e))))
            .collect();
        let red: Vec<_> = all
            .into_iter()
            .filter_map(|(id, t)| t.join().is_err().then_some(id))
            .collect();
        assert!(red.is_empty(), "each says why above: {red:?}");
    });
}

/// The answers of `entries` are the pinned ones, and a changed one is not.
pub fn hold_all(entries: &[Entry]) {
    each(entries, hold);
}
