//! The facts that Llama's served plans state about picks, fed batch tokens and client values are
//! laws of their writers, and a fact that asks a little more is not.
use super::super::record_check::InboxPart;
use super::super::record_params::ParamNames;
use super::super::record_uploads::BlockUpload;
use super::super::record_writer::{FeedWritePlan, LeafWriteSpec, PicksWritePlan};
use super::guarded::is_guarded;
use super::feed_laws::{feed_laws, feed_laws_if, FeedPlan};
use super::laws::{is_fact, is_once};
use super::leaf_laws::{leaf_laws, leaf_laws_if, ElemBound, LeafPlan};
use super::pick_laws::{pick_laws, pick_once, PickPlan};
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, WordData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;
use coral_spec::model::value::WordKindData::{I32, U32};

/// The part of the block that the upload copies, and where its bytes are afterwards.
const PART: usize = 4096;
const DEV: BufferIx = BufferIx(1);
const SLOT: BufferIx = BufferIx(2);
/// The class: batch tokens, and outputs. The GPU keeps as many outputs as well.
const TOKENS: u32 = 32;
const ENTRIES: u32 = 32;
/// Each table's first word in the part, all of four bytes.
const PICKS: i64 = 1152;
const HAS: i64 = 192;
const SRC: i64 = 256;
const TOKEN: i64 = 320;
const SETTINGS: i64 = 1200;
/// The words of one output's settings.
const EACH: i64 = 7;
/// The bits of 1.0.
const ONE: i64 = 0x3F80_0000;
const VOCABULARY: i64 = 128_256;
/// Parameters: the pool's pages, the steps, the batched requests, the outputs, a number that no
/// name uses, and the kept outputs.
const NAMES: ParamNames = ParamNames {
    steps: 1,
    picks: 3,
    batched_requests: 2,
    input: u64::MAX,
    back: u64::MAX,
    buffer_part: u64::MAX,
    prev: 5,
    per_gpu_counts: (u64::MAX, 0),
    each: 0,
};
const PARAMS: usize = 6;

fn at(word: i64) -> usize {
    PART + 4 * word as usize
}

fn upload() -> BlockUpload {
    let part = InboxPart {
        buffer: BufferIx(9),
        start: PART,
        end: PART + 8192,
    };
    BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: SLOT,
        dev: DEV,
        from: vec![],
        like: None,
    }
}

/// The client leaf of `each` words a row from word `first` on.
fn leaf(first: i64, each: usize, kind: WordKindData, picked_only: bool) -> LeafWriteSpec {
    let items = if picked_only { ENTRIES } else { TOKENS } as usize;
    LeafWriteSpec {
        fact_index: 0,
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        part_start: PART,
        base_off: 4 * first as usize,
        row_stride: 4 * each,
        elem_stride: 4,
        elem_count: each,
        kind,
        picked_only,
        span_start: at(first),
        span_end: at(first) + 4 * each * items,
    }
}

/// Whether one of the writers' laws gives the fact.
fn is_law(a: &AssertData) -> bool {
    let (u, names, params) = (upload(), NAMES, PARAMS);
    let picks = PickPlan {
        w: PicksWritePlan {
            at: at(PICKS),
            kind: I32,
            entries: ENTRIES,
        },
        names,
        params,
    };
    let fed = FeedWritePlan {
        has_at: at(HAS),
        src_at: at(SRC),
        tokens: TOKENS,
    };
    let feed = FeedPlan {
        w: fed,
        names,
        params,
        kept: ENTRIES,
    };
    let (token, settings) = (
        leaf(TOKEN, 1, I32, false),
        leaf(SETTINGS, EACH as usize, U32, true),
    );
    let token = LeafPlan {
        s: &token,
        names,
        params,
        feed: Some(fed),
    };
    let settings = LeafPlan {
        s: &settings,
        names,
        params,
        feed: None,
    };
    let word = ElemBound {
        elem: 0,
        lo: 0,
        hi: VOCABULARY - 1,
    };
    let mut laws = pick_laws(&picks);
    laws.extend(feed_laws(&feed));
    laws.extend(leaf_laws(
        &settings,
        ElemBound {
            elem: 2,
            lo: 1,
            hi: ONE,
        },
    ));
    laws.extend(leaf_laws(
        &settings,
        ElemBound {
            elem: 3,
            lo: 0,
            hi: ONE,
        },
    ));
    assert!(leaf_laws(&token, word).is_empty());
    let mut under = feed_laws_if(&feed);
    under.extend(leaf_laws_if(&token, word));
    laws.iter().any(|l| is_fact(a, l, &u))
        || under.iter().any(|l| is_guarded(a, l, &u))
        || is_once(a, &pick_once(&picks), &u)
}

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn param(p: u64) -> VarData {
    VarData::Param(ParamIx(p))
}

/// As many rows as parameter `p` says.
fn live(p: u64) -> LinearData {
    linear(0, vec![(1, param(p))])
}

/// `n` rows.
fn all(n: i64) -> LinearData {
    linear(n, vec![])
}

/// `sum` plus `times` the row's word in the table that starts at word `first`, with `step` words a
/// row.
fn line(sum: LinearData, times: i64, first: i64, step: i64) -> AffineData {
    AffineData {
        linear: sum,
        words: vec![(
            times,
            WordData {
                buffer: DEV,
                index: linear(first, vec![(step, VarData::Dim(0))]),
                kind: I32,
            },
        )],
    }
}

fn holds(bound: LinearData, guards: Vec<AffineData>, conclusion: AffineData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards,
        conclusion,
    }
}

/// The same line over words of another kind, or of another buffer.
fn read_as(mut a: AffineData, buffer: BufferIx, kind: WordKindData) -> AffineData {
    a.words[0].1.buffer = buffer;
    a.words[0].1.kind = kind;
    a
}

fn number(c: i64) -> LinearData {
    linear(c, vec![])
}

/// Below parameter `p`.
fn below(p: u64) -> LinearData {
    linear(-1, vec![(1, param(p))])
}

/// The guard that the batch token is fed. `not_fed` is the guard that it is not.
fn is_fed() -> Vec<AffineData> {
    vec![line(number(-1), 1, HAS, 1)]
}

fn not_fed() -> Vec<AffineData> {
    vec![line(number(0), -1, HAS, 1)]
}

/// A setting of an output: word `j` of its row.
fn setting(sum: i64, times: i64, j: i64) -> AffineData {
    read_as(line(number(sum), times, SETTINGS + j, EACH), DEV, U32)
}

#[test]
fn what_the_served_plans_ask_is_a_law() {
    let facts = [
        holds(live(3), vec![], line(number(0), 1, PICKS, 1)),
        holds(live(3), vec![], line(below(1), -1, PICKS, 1)),
        holds(all(32), vec![], line(below(1), -1, PICKS, 1)),
        holds(all(8), vec![], line(number(0), 1, PICKS, 1)),
        AssertData::Distinct {
            rank: 1,
            bounds: vec![live(3)],
            guards: vec![],
            value: line(number(0), 1, PICKS, 1),
        },
        holds(all(32), vec![], line(number(1), -1, HAS, 1)),
        holds(all(4), vec![], line(number(1 << 31), 1, SRC, 1)),
        holds(all(12), is_fed(), line(number(0), 1, SRC, 1)),
        holds(all(12), is_fed(), line(number(31), -1, SRC, 1)),
        holds(all(12), is_fed(), line(below(5), -1, SRC, 1)),
        holds(live(1), not_fed(), line(number(0), 1, TOKEN, 1)),
        holds(
            live(1),
            not_fed(),
            line(number(VOCABULARY - 1), -1, TOKEN, 1),
        ),
        holds(live(3), vec![], setting(-1, 1, 2)),
        holds(live(3), vec![], setting(ONE, -1, 2)),
        holds(live(3), vec![], setting(ONE, -1, 3)),
        holds(live(3), vec![], read_as(setting(ONE, -1, 3), SLOT, U32)),
    ];
    for (i, a) in facts.iter().enumerate() {
        assert!(is_law(a), "fact {i}");
    }
}

#[test]
fn a_fact_that_asks_more_is_none() {
    let facts = [
        (
            "an entry below the steps less one",
            holds(
                live(3),
                vec![],
                line(linear(-2, vec![(1, param(1))]), -1, PICKS, 1),
            ),
        ),
        (
            "an entry below the batched requests",
            holds(live(3), vec![], line(below(2), -1, PICKS, 1)),
        ),
        (
            "an entry behind the table",
            holds(all(33), vec![], line(number(0), 1, PICKS, 1)),
        ),
        (
            "as many entries as steps",
            holds(live(1), vec![], line(number(0), 1, PICKS, 1)),
        ),
        (
            "the entry after the row's",
            holds(all(32), vec![], line(number(0), 1, PICKS + 1, 1)),
        ),
        (
            "another buffer",
            holds(
                live(3),
                vec![],
                read_as(line(number(0), 1, PICKS, 1), BufferIx(7), I32),
            ),
        ),
        (
            "a word without a sign",
            holds(
                live(3),
                vec![],
                read_as(line(number(0), 1, PICKS, 1), DEV, U32),
            ),
        ),
        (
            "entries behind the last output differ",
            AssertData::Distinct {
                rank: 1,
                bounds: vec![all(32)],
                guards: vec![],
                value: line(number(0), 1, PICKS, 1),
            },
        ),
        (
            "no row is fed",
            holds(all(32), vec![], line(number(0), -1, HAS, 1)),
        ),
        (
            "a kept output where the row is not fed",
            holds(all(12), vec![], line(below(5), -1, SRC, 1)),
        ),
        (
            "a kept output under the other word",
            holds(all(12), not_fed(), line(below(5), -1, SRC, 1)),
        ),
        (
            "fewer kept outputs",
            holds(all(12), is_fed(), line(number(30), -1, SRC, 1)),
        ),
        (
            "a fed row's token",
            holds(live(1), vec![], line(number(0), 1, TOKEN, 1)),
        ),
        (
            "a token under the other word",
            holds(live(1), is_fed(), line(number(0), 1, TOKEN, 1)),
        ),
        (
            "a smaller vocabulary",
            holds(
                live(1),
                not_fed(),
                line(number(VOCABULARY - 2), -1, TOKEN, 1),
            ),
        ),
        (
            "a token behind the live rows",
            holds(all(32), not_fed(), line(number(0), 1, TOKEN, 1)),
        ),
        (
            "a setting above 1",
            holds(live(3), vec![], setting(-2, 1, 2)),
        ),
        (
            "the next setting at least 1",
            holds(live(3), vec![], setting(-1, 1, 3)),
        ),
        (
            "settings of a row of another length",
            holds(
                live(3),
                vec![],
                read_as(line(number(ONE), -1, SETTINGS + 2, 8), DEV, U32),
            ),
        ),
    ];
    for (what, a) in &facts {
        assert!(!is_law(a), "{what}");
    }
}
