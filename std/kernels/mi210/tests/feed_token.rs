//! What the served contract of the feed token says of a step's rows: its exit facts are the
//! embedding gather's entry facts on the same buffer; each entry fact holds or fails on the rows it
//! speaks of (a row the host feeds, one the device feeds, and the wrong ones); and the catalog's
//! entries key the port of the step before by group -4 and the entry the row takes. That the
//! contract is the pinned one is `rows.rs`'s. No plan of a server runs the kernel, so no launch of
//! it was recorded: its launch is held here to numbers worked out by hand.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use coral_kernel_mi210::binaries::code::IND_2E3EC014;
use common::catalog;
use coral_kernel_mi210::catalog::TARGET;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;
use common::recorded::{bytes_of, names, unlike, Given, Said};
use std::collections::BTreeSet;

/// The entries of `last` the served plans keep: 32 requests, six picks each.
const CAP: u64 = 192;
const VOCAB: u64 = 128_256;
/// The plan's parameters, as [`need`] numbers them.
const LIVE: ParamIxWire = ParamIxWire(1);
const PREV: ParamIxWire = ParamIxWire(4);

/// The served contract at `rows` rows: buffers `leaf` (0), `last` (1), `has` (2), `src` (3) and
/// `tok` (4).
fn built(rows: u64) -> ContractWire {
    let (catalog, policy) = (catalog(), policy(&CODECS, VOCAB));
    let entry = catalog
        .by_id("coral.mi210/ind_2e3ec014")
        .expect("the feed word");
    entry
        .build
        .of(&need(&policy, (rows, rows), PartNeedWire::Whole, 0))
        .expect("built")
        .contract
}

/// What an entry fact says, by the words and the parameters in it.
fn name(fact: &AssertWire) -> &'static str {
    let AssertWire::AllHold {
        guards, conclusion, ..
    } = fact
    else {
        panic!("{fact:?}")
    };
    let term = |of: ParamIxWire| {
        conclusion
            .linear
            .terms
            .iter()
            .find(|t| t.1 == VarWire::Param(of))
            .map(|t| t.0)
    };
    match (
        conclusion.words.first().map(|(k, w)| (w.buffer.0, *k)),
        term(LIVE),
        term(PREV),
        guards.len(),
    ) {
        (None, Some(1), None, 0) => "0 <= rows",
        (None, Some(-1), None, 0) => "rows <= class",
        (None, None, Some(1), 0) => "0 <= prev",
        (None, None, Some(-1), 0) => "prev <= kept",
        (Some((2, 1)), None, None, 0) => "0 <= has",
        (Some((2, -1)), None, None, 0) => "has <= 1",
        (Some((3, 1)), None, None, 1) => "0 <= src",
        (Some((3, -1)), None, None, 1) => "src < kept",
        (Some((3, -1)), None, Some(1), 1) => "src < prev",
        (Some((3, 1)), None, None, 0) => "src is written",
        (Some((0, 1)), None, None, 1) => "0 <= leaf",
        (Some((0, -1)), None, None, 1) => "leaf < vocabulary",
        (None, None, None, 0) => "the size is one the kernel takes",
        other => panic!("another fact: {other:?}"),
    }
}

/// The staged tables of a case, by buffer number: `leaf` (0), `has` (2) and `src` (3), and the
/// entries of `last` written.
struct Tables {
    leaf: Vec<i64>,
    has: Vec<i64>,
    src: Vec<i64>,
    prev: i64,
}

impl Tables {
    /// `term` at row `t` with `live` live rows: its words are entry `t` of a table, its other terms
    /// the two parameters.
    fn at(&self, term: &AffineWire, t: usize, live: i64) -> i64 {
        let words = term.words.iter().map(|(k, w)| {
            let index = (
                w.index.constant,
                w.index.terms.as_slice(),
                w.index.stride_terms.len(),
            );
            assert_eq!(
                (w.kind, index),
                (WordKindWire::I32, (0, &[(1, VarWire::Dim(0))][..], 0))
            );
            let table = match w.buffer.0 {
                0 => &self.leaf,
                2 => &self.has,
                3 => &self.src,
                other => panic!("an entry fact reads buffer {other}"),
            };
            k * table[t]
        });
        let params = term.linear.terms.iter().map(|(k, v)| match v {
            VarWire::Param(p) if *p == LIVE => k * live,
            VarWire::Param(p) if *p == PREV => k * self.prev,
            other => panic!("a term reads {other:?}"),
        });
        term.linear.constant + words.sum::<i64>() + params.sum::<i64>()
    }

    /// The entry facts of `k` that fail with `live` live rows, by their names, sorted.
    fn fails(&self, k: &ContractWire, live: i64) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (i, f) in k.events[0].int_pre.iter().enumerate() {
            let AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } = f
            else {
                panic!("fact {i}: {f:?}")
            };
            let n = match bounds.as_slice() {
                [] => 1,
                [b] if b.terms.is_empty() => b.constant,
                [b] => {
                    assert_eq!(
                        (b.constant, b.terms.as_slice()),
                        (0, &[(1, VarWire::Param(LIVE))][..]),
                        "fact {i}"
                    );
                    live
                }
                more => panic!("fact {i}: {more:?}"),
            };
            let holds = |t: usize| {
                guards.iter().any(|g| self.at(g, t, live) < 0) || self.at(conclusion, t, live) >= 0
            };
            if !(0..n.max(0) as usize).all(holds) {
                out.push(name(f));
            }
        }
        out.sort_unstable();
        out
    }
}

/// The kernel's exit facts and the gather's entry facts on its token ids are one list: at one
/// buffer number and one live count, the same terms. Another buffer's are not.
#[test]
fn the_exit_facts_are_the_embeddings_entry_facts() {
    let (catalog, policy) = (catalog(), policy(&CODECS, VOCAB));
    let embed = catalog
        .by_id("coral.mi210/embed_gather_bf16")
        .expect("the embedding");
    let feed = catalog
        .by_id("coral.mi210/ind_2e3ec014")
        .expect("the feed word");
    for class in &feed.covers.buckets {
        let mut need = need(
            &policy,
            (class.requests, class.tokens),
            PartNeedWire::Whole,
            0,
        );
        let post = feed
            .build
            .of(&need)
            .expect("built")
            .contract
            .events
            .remove(0)
            .int_post;
        need.ops[0] = NeedOpWire {
            op: 0,
            len: 4096,
            ..need.ops[0].clone()
        };
        let mut pre = embed
            .build
            .of(&need)
            .expect("built")
            .contract
            .events
            .remove(0)
            .int_pre;
        // The facts on the token ids: the others are on the live count alone.
        pre.retain(
            |f| matches!(f, AssertWire::AllHold { conclusion, .. } if !conclusion.words.is_empty()),
        );
        assert_eq!((pre.len(), post.len()), (2, 2), "{class:?}");
        assert_ne!(pre, post, "{class:?}: another buffer");
        for f in &mut pre {
            let AssertWire::AllHold { conclusion, .. } = f else {
                panic!("{f:?}")
            };
            assert_eq!(
                conclusion.words[0].1.buffer,
                BufferIxWire(0),
                "the embedding's token ids"
            );
            conclusion.words[0].1.buffer = BufferIxWire(4);
        }
        assert_eq!(pre, post, "{class:?}");
    }
}

/// Every entry fact has a name of its own, so a test that names one means one.
#[test]
fn each_entry_fact_has_its_own_name() {
    let k = built(6);
    let names: BTreeSet<_> = k.events[0].int_pre.iter().map(name).collect();
    assert_eq!((names.len(), k.events[0].int_pre.len()), (13, 13));
}

/// No fact fails.
fn none() -> Vec<&'static str> {
    vec![]
}

/// Six rows, the last two of them padding: each kind of row that is allowed passes, and each wrong
/// one is refused by its own fact.
#[test]
fn each_wrong_row_is_refused_by_its_own_fact() {
    const KEPT: i64 = CAP as i64;
    let k = built(6);
    let good = || Tables {
        // Fed on the device; two host words; fed on the device; two padded rows.
        leaf: vec![-1, 0, 128_255, -1, -7, 200_000],
        has: vec![1, 0, 0, 1, 0, 0],
        src: vec![0, -5, 1 << 30, KEPT - 1, i32::MIN as i64, KEPT + 1],
        prev: KEPT,
    };
    assert_eq!(good().fails(&k, 4), none());
    let with = |change: fn(&mut Tables)| {
        let mut t = good();
        change(&mut t);
        t.fails(&k, 4)
    };
    assert_eq!(with(|t| t.has[2] = -1), ["0 <= has"], "has below 0");
    assert_eq!(
        with(|t| t.has[4] = 2),
        ["0 <= src", "has <= 1"],
        "has above 1 in a padded row, whose src then counts"
    );
    assert_eq!(
        with(|t| t.has[0] = 2),
        ["has <= 1"],
        "has above 1 in a row whose src is an entry"
    );
    assert_eq!(
        with(|t| t.src[0] = -1),
        ["0 <= src"],
        "an entry before the first"
    );
    assert_eq!(
        with(|t| t.src[3] = KEPT),
        ["src < kept", "src < prev"],
        "an entry past the last"
    );
    assert_eq!(
        with(|t| t.has[5] = 1),
        ["src < kept", "src < prev"],
        "a padded row that takes an entry past the last"
    );
    assert_eq!(
        with(|t| t.prev = KEPT - 1),
        ["src < prev"],
        "an entry an older record left"
    );
    assert_eq!(
        with(|t| t.prev = KEPT + 1),
        ["prev <= kept"],
        "more entries written than there are"
    );
    assert_eq!(
        with(|t| t.prev = -1),
        ["0 <= prev", "src < prev"],
        "fewer entries than none"
    );
    assert_eq!(
        good().fails(&built(2), 3),
        ["rows <= class"],
        "more live rows than the class has"
    );
    assert_eq!(
        good().fails(&k, -1),
        ["0 <= rows"],
        "fewer live rows than none"
    );
    assert_eq!(
        with(|t| t.has[0] = 0),
        ["0 <= leaf"],
        "the filler in a row the host should have fed"
    );
    assert_eq!(
        with(|t| t.leaf[1] = 200_000),
        ["leaf < vocabulary"],
        "a host word outside the vocabulary"
    );
}

/// The two facts on `prev` alone, and the two upper bounds on `src`. A row that takes an entry when
/// none was written is refused by the bound on the written ones alone. The bound on the entries
/// there are cannot fail alone: `prev` is at most their count, so what it refuses the other refuses
/// too, unless `prev` is wrong as well.
#[test]
fn the_written_entries_are_bounded_by_their_own_facts() {
    let k = built(2);
    let of = |has: i64, src: i64, prev: i64| {
        Tables {
            leaf: vec![0; 2],
            has: vec![0, has],
            src: vec![0, src],
            prev,
        }
        .fails(&k, 2)
    };
    assert_eq!(of(0, 0, 0), none(), "no entry written, none taken");
    assert_eq!(
        of(1, 0, 0),
        ["src < prev"],
        "an entry taken when none was written"
    );
    assert_eq!(
        of(0, 0, -1),
        ["0 <= prev"],
        "fewer entries than none, none taken"
    );
    assert_eq!(
        of(0, 0, CAP as i64 + 1),
        ["prev <= kept"],
        "more entries written than there are, none taken"
    );
    assert_eq!(
        of(1, CAP as i64, CAP as i64 + 1),
        ["prev <= kept", "src < kept"],
        "an entry past the last, written by the count"
    );
}

/// `src` is written in every captured row: some fact without a guard reads it over all of them, and
/// no i32 fails that fact.
#[test]
fn src_is_written_in_every_captured_row() {
    let k = built(2);
    let unguarded: Vec<&AssertWire> = (k.events[0].int_pre.iter())
        .filter(|f| match f {
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => {
                let reads_src = conclusion
                    .words
                    .iter()
                    .any(|(_, w)| w.buffer == BufferIxWire(3));
                reads_src
                    && guards.is_empty()
                    && bounds[0].terms.is_empty()
                    && bounds[0].constant == 2
            }
            _ => false,
        })
        .collect();
    let [fact] = unguarded[..] else {
        panic!("{unguarded:?}")
    };
    // It bounds `src` below, never above: the coefficient is 1.
    let AssertWire::AllHold { conclusion, .. } = fact else {
        panic!("{fact:?}")
    };
    assert_eq!(
        (conclusion.linear.constant, conclusion.words[0].0),
        (1 << 31, 1)
    );
    let src = vec![i64::from(i32::MIN), i64::from(i32::MAX)];
    let ends = Tables {
        leaf: vec![0; 2],
        has: vec![0; 2],
        src,
        prev: 0,
    };
    assert_eq!(ends.fails(&k, 2), none());
}

/// What the launch reads of the kept picks: where `src` says, and the first entry. It reads them no
/// third time.
fn kept_reads(k: &ContractWire) -> [&ViewWire; 2] {
    let all: Vec<_> = k.events[0]
        .reads
        .iter()
        .filter(|v| v.cells[0].buffer == BufferIxWire(1))
        .collect();
    let (named, first): (Vec<_>, Vec<_>) = all
        .into_iter()
        .partition(|v| !v.cells[0].offset.words.is_empty());
    let ([named], [first]) = (&named[..], &first[..]) else {
        panic!("{} and {} reads", named.len(), first.len())
    };
    [named, first]
}

/// The port of the step before has `has[t]` members, and reads entry `src[t]` only where there is
/// one. The launch reads that too, and for a row that the host feeds the first entry, whatever its
/// `src` holds: it is loaded and not used, so it is a read of the launch and of no port.
#[test]
fn a_row_reads_the_entry_that_src_names_where_has_is_one_and_else_the_first() {
    let k = built(8);
    let t = Tables {
        leaf: vec![0; 2],
        has: vec![1, 0],
        src: vec![9, -3],
        prev: 10,
    };
    let port = &k.inputs[1];
    assert_eq!([0, 1].map(|r| t.at(&port.members, r, 2)), [1, 0]);
    let [named, first] = kept_reads(&k);
    for (v, guards) in [(&port.view, 3), (named, 1)] {
        assert_eq!([0, 1].map(|r| t.at(&v.guards[0], r, 2) >= 0), [true, false]);
        assert_eq!(
            (
                v.guards.len(),
                t.at(&v.cells[0].offset, 0, 2),
                v.cells[0].width
            ),
            (guards, 72, 8)
        );
    }
    assert_eq!(
        [0, 1].map(|r| t.at(&first.guards[0], r, 2) >= 0),
        [false, true]
    );
    let (at, ends) = (
        &first.cells[0].offset.linear,
        first.bounds.iter().map(|b| b.constant).collect::<Vec<_>>(),
    );
    assert_eq!(
        (first.guards.len(), at.constant, &at.terms[..]),
        (1, 0, &[(8, VarWire::Dim(1))][..])
    );
    assert_eq!(
        (ends, first.cells[0].width),
        (vec![8, 1], 8),
        "one entry, for each row of the class"
    );
    assert_eq!(k.inputs[0].members.linear.constant, 1);
    assert_eq!(
        k.body[0].args,
        vec![OperandWire::Input(0), OperandWire::Input(1)]
    );
}

fn policy(codecs: &[&str], vocab: u64) -> PolicyWire {
    let row = |id: &str, words: Vec<u64>| RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    };
    PolicyWire {
        ops: vec![
            row("coral/lookup", vec![1, 128_256, 4096]),
            row("coral/feed-word", vec![vocab]),
        ],
        codecs: codecs.iter().map(|c| row(c, vec![])).collect(),
        decode: Vec::new(),
        laws: Vec::new(),
        parts: Vec::new(),
    }
}

/// The join (node 5) of the leaf (node 3) and the sampler's output (node 90).
fn need(policy: &PolicyWire, bucket: (u64, u64), part: PartNeedWire, rank: u64) -> NeedWire<'_> {
    let node = |n: u64| NodeIdWire {
        base: NodeIxWire(n),
        sub: 0,
    };
    NeedWire {
        ranks: vec![1, 2],
        leaves: &[],
        policy,
        target: TARGET.into(),
        ops: vec![NeedOpWire {
            steps: StepsWire::All,
            node: node(5),
            mode: OpModeWire::Compute,
            inputs: vec![node(3), node(90)],
            op: 1,
            len: 1,
        }],
        bucket: BatchBucketWire {
            requests: bucket.0,
            tokens: bucket.1,
        },
        max_picked_tokens: bucket.0,
        item: ItemFormWire::Row,
        part,
        second_state_layout: None,
        state_layout: None,
        params: vec![
            ("rows".into(), ParamIxWire(1)),
            ("prev".into(), ParamIxWire(4)),
        ],
        rank,
        device: rank + 1,
    }
}

const CODECS: [&str; 4] = ["coral/bf16", "coral/i32", "coral/i64", "coral/u32"];

#[test]
fn the_catalog_keys_the_step_before_by_the_entry_the_row_takes() {
    let (c, p) = (catalog(), policy(&CODECS, VOCAB));
    let cases = [
        (
            (1, 1),
            PartNeedWire::Whole,
            0,
            "coral.mi210/ind_2e3ec014",
            0,
        ),
        (
            (32, 2048),
            PartNeedWire::Whole,
            0,
            "coral.mi210/ind_2e3ec014",
            0,
        ),
        (
            (1, 256),
            PartNeedWire::Copy { rank: 0, count: 2 },
            0,
            "coral.mi210/ind_2e3ec014.copy",
            1,
        ),
        (
            (32, 32),
            PartNeedWire::Copy { rank: 1, count: 2 },
            1,
            "coral.mi210/ind_2e3ec014.copy",
            1,
        ),
    ];
    for (bucket, part, rank, id, sub) in cases {
        let n = need(&p, bucket, part, rank);
        let got = c.select(&n).unwrap_or_else(|e| panic!("{bucket:?}: {e:?}"));
        assert_eq!((got.entry.id.as_str(), got.covered), (id, 1));
        let b = got.built;
        common::assert_launch_digests(id, &b);
        let l = &b.contract.events[0].launches[0];
        assert_eq!((l.rank, l.device), (rank, rank + 1));
        assert_eq!(
            (b.binding.body_nodes[0].sub, b.binding.outputs[0].node.sub),
            (sub, sub)
        );
        let [leaf, before] = b.binding.inputs.as_slice() else {
            panic!("two ports")
        };
        // The leaf by the row itself; the step before by group -4 and the word src[t], in the node
        // the graph names.
        assert_eq!(
            (
                leaf.node.base.0,
                leaf.group.linear.constant,
                leaf.index.words.len()
            ),
            (3, -2, 0)
        );
        assert_eq!(
            (
                before.node.base.0,
                before.node.sub,
                before.group.linear.constant
            ),
            (90, 0, -4)
        );
        let row = LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(0))],
            stride_terms: vec![],
        };
        let src = WordWire {
            buffer: BufferIxWire(3),
            index: row,
            kind: WordKindWire::I32,
        };
        let none = LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        };
        assert_eq!(
            before.index,
            AffineWire {
                linear: none,
                words: vec![(1, src)]
            }
        );
        assert!(before.pin.is_none() && before.group.words.is_empty());
        // The kept picks: as many entries at every class, in the buffer named for them.
        assert_eq!(
            (b.buffers[1].role.as_str(), b.buffers[1].bytes),
            ("last_picks", Some(8 * CAP))
        );
    }
}

/// The port's guards on `src` are the entry facts' own terms, each stated where the first guard
/// holds: so they hold in every row that has a member, and rule none out.
#[test]
fn the_ports_other_guards_are_entry_facts() {
    let k = built(8);
    let [fed, rest @ ..] = k.inputs[1].view.guards.as_slice() else {
        panic!("no guard")
    };
    assert_eq!(rest.len(), 2);
    for g in rest {
        let stated = |f: &AssertWire| {
            matches!(f, AssertWire::AllHold { bounds, guards, conclusion, .. }
                if bounds[..] == kept_reads(&k)[0].bounds[..] && guards[..] == [fed.clone()] && conclusion == g)
        };
        assert_eq!(
            k.events[0].int_pre.iter().filter(|f| stated(f)).count(),
            1,
            "{g:?}"
        );
    }
}

/// Refused: another vocabulary, a class no plan serves, and a plan that lists no i64 codec or no
/// parameter `prev`.
#[test]
fn a_need_the_entry_does_not_cover_is_refused() {
    let c = catalog();
    let (other, no_i64) = (policy(&CODECS, VOCAB - 1), policy(&CODECS[..2], VOCAB));
    let p = policy(&CODECS, VOCAB);
    let whole = PartNeedWire::Whole;
    assert!(matches!(
        c.select(&need(&other, (4, 4), whole, 0)),
        Err(SelectError::Uncovered(_))
    ));
    assert!(matches!(
        c.select(&need(&p, (3, 3), whole, 0)),
        Err(SelectError::Uncovered(_))
    ));
    let missing = c.select(&need(&no_i64, (4, 4), whole, 0));
    assert!(matches!(
        missing,
        Err(SelectError::NotBuilt(_, "the plan has no coral/i64 codec"))
    ));
    let mut no_prev = need(&p, (4, 4), whole, 0);
    no_prev.params.truncate(1);
    assert!(matches!(
        c.select(&no_prev),
        Err(SelectError::NotBuilt(_, "the plan has no 'prev' parameter"))
    ));
}

/// What of `event` is not the launch worked out by hand for `rows` rows: a group of 256 threads for
/// 2,048 rows, a table of one `i32` a row for each of `has`, `src`, `leaf` and `tok`, a pick of 8
/// bytes for each request that is kept, their number and the vocabulary in 8 bytes, the rows in 4,
/// two pointers that nothing reads; and the one thing written is the word of every row that the
/// launch computes.
fn wrong(event: &EventWire, buffers: &[BufferRoleWire], rows: u64) -> Vec<String> {
    let [launch] = &event.launches[..] else {
        panic!("one launch")
    };
    let whole = |buffer, bytes| Said::Buffer {
        buffer,
        from: 0,
        bytes,
    };
    let number = |value: u64, width| Said::Number {
        value: value as i64,
        width,
    };
    let words = vec![
        whole(2, 4 * rows),
        whole(3, 4 * rows),
        whole(1, 8 * CAP),
        whole(0, 4 * rows),
        whole(4, 4 * rows),
        number(CAP, 8),
        number(VOCAB, 8),
        number(rows, 4),
        Said::Null,
        Said::Null,
    ];
    assert_eq!(
        IND_2E3EC014
            .params
            .iter()
            .map(|p| p.name)
            .collect::<Vec<_>>(),
        [
            "in_ptr0",
            "in_ptr1",
            "in_ptr2",
            "in_ptr3",
            "out_ptr0",
            "ks0",
            "ks1",
            "xnumel",
            "global_scratch",
            "profile_scratch"
        ]
    );
    let want = Given {
        grid: vec![rows.div_ceil(2048) as i64, 1, 1],
        block: vec![256, 1, 1],
        words,
    };
    let mut out = unlike(
        &IND_2E3EC014,
        launch,
        &bytes_of(buffers),
        &want,
        |_, said, word| said == *word,
    );
    let [written] = &event.writes[..] else {
        panic!("one thing is written")
    };
    let [cell] = &written.cells[..] else {
        panic!("one word a row")
    };
    if (cell.buffer, cell.width, written.bounds[0].constant) != (BufferIxWire(4), 4, rows as i64) {
        out.push("written".into());
    }
    out
}

/// A fault put into an event, and what it is named by.
type Fault = (fn(&mut EventWire), &'static [&'static str]);

/// Planted: two tables exchanged, a row less, a group more, one row not written. Each is named.
#[test]
fn each_class_launches_its_rows_over_its_own_buffers() {
    let changes: [Fault; 4] = [
        (|e| e.launches[0].args.swap(0, 3), &["in_ptr0", "in_ptr3"]),
        (
            |e| match &mut e.launches[0].args[7] {
                ArgWire::Scalar { value, .. } => value.linear.constant -= 1,
                other => panic!("the rows: {other:?}"),
            },
            &["xnumel"],
        ),
        (|e| e.launches[0].grid[0].linear.constant += 1, &["grid"]),
        (|e| e.writes[0].bounds[0].constant -= 1, &["written"]),
    ];
    let (catalog, policy) = (catalog(), policy(&CODECS, VOCAB));
    let entry = catalog
        .by_id("coral.mi210/ind_2e3ec014")
        .expect("the feed word");
    for class in &entry.covers.buckets {
        let need = need(
            &policy,
            (class.requests, class.tokens),
            PartNeedWire::Whole,
            0,
        );
        let built = entry.build.of(&need).expect("built");
        let [event] = &built.contract.events[..] else {
            panic!("one event")
        };
        assert_eq!(
            wrong(event, &built.buffers, class.tokens),
            Vec::<String>::new(),
            "{class:?}"
        );
        for (change, named) in &changes {
            let mut other = event.clone();
            change(&mut other);
            assert_eq!(
                names(&wrong(&other, &built.buffers, class.tokens)),
                *named,
                "{class:?}"
            );
        }
    }
}
