//! The gather of the sampled tokens onto both GPUs (`contracts::rows::collective::word_join`): the
//! call's words, what it reads and writes, and what it claims; and the catalogue's entries at every
//! class of the 2-GPU plan, whose names are the sampler's own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::launch_names;
use common::slots::{check_slots, unlisted_pointers};
use common::catalog;
use coral_kernel_mi210::catalog::TARGET;
use coral_kernel_mi210::declared::table_digest_of;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;

/// The call.
const WORD_GATHER: &str = "rccl_tree_all_gather_w2_vh2_i32";
/// The 2-GPU plan's classes, (requests, token rows).
const DECODE: [u64; 8] = [1, 2, 4, 8, 12, 16, 24, 32];
const MIXED: [(u64, u64); 16] = [
    (32, 64),
    (32, 128),
    (1, 256),
    (32, 256),
    (1, 384),
    (32, 384),
    (1, 512),
    (32, 512),
    (1, 768),
    (32, 768),
    (1, 1024),
    (32, 1024),
    (1, 1536),
    (32, 1536),
    (1, 2048),
    (32, 2048),
];

/// The buffer of a view of whole words, its first byte and how many words it has at `picks` live
/// picks, which are parameter `live`.
fn span(v: &ViewWire, live: ParamIxWire, picks: i64) -> (u64, i64, i64) {
    let [c] = v.cells.as_slice() else {
        panic!("one cell")
    };
    assert_eq!(
        (
            c.width,
            c.offset.words.len(),
            c.offset.linear.terms.as_slice()
        ),
        (8, 0, &[(8, VarWire::Dim(0))][..])
    );
    let words = match v.bounds[0].terms.as_slice() {
        [] => v.bounds[0].constant,
        [(1, VarWire::Param(p))] if *p == live && v.bounds[0].constant == 0 => picks,
        other => panic!("{other:?}"),
    };
    assert_eq!([v.bounds[1].constant, v.bounds[2].constant], [1, 1]);
    (c.buffer.0, c.offset.linear.constant, words)
}

/// Both ranks send 32 words and receive 64 in every class; the first rank's live picks are the
/// port, and each rank's output is that port, in the first block. The second rank's send buffer and
/// the second block are named by nothing else.
#[test]
fn both_ranks_send_and_receive_whole_buffers_and_the_first_block_is_the_only_claim() {
    let (c, p) = (catalog(), policy());
    for bucket in DECODE.map(|r| (r, r)).into_iter().chain(MIXED) {
        let k = c
            .select(&need(&p, OpModeWire::Gather, bucket))
            .expect("an entry")
            .built
            .contract;
        let [e] = k.events.as_slice() else {
            panic!("one joint event")
        };
        assert_eq!(
            e.launches
                .iter()
                .map(|l| (l.rank, l.device, l.comm))
                .collect::<Vec<_>>(),
            [(0, 1, Some(0)), (1, 2, Some(0))]
        );
        for (q, l) in e.launches.iter().enumerate() {
            assert_eq!(check_slots(&l.args, &["ptr", "ptr", "i64"]), Ok(()));
            let ArgWire::Scalar { value, .. } = &l.args[2] else {
                panic!("the count")
            };
            assert_eq!(
                (value.linear.constant, value.linear.terms.len()),
                (64, 0),
                "two int32 a word"
            );
            let ends = [&l.args[0], &l.args[1]].map(|a| match a {
                ArgWire::Ptr { buffer, offset } if offset.linear.constant == 0 => buffer.0,
                other => panic!("{other:?}"),
            });
            assert_eq!(ends, [q as u64, q as u64 + 2]);
        }
        let live = ParamIxWire(if bucket.0 == bucket.1 { 1 } else { 3 });
        let spans = |vs: &[ViewWire]| vs.iter().map(|v| span(v, live, 5)).collect::<Vec<_>>();
        assert_eq!(spans(&e.reads), [(0, 0, 32), (1, 0, 32)]);
        assert_eq!(spans(&e.writes), [(2, 0, 64), (3, 0, 64)]);
        assert_eq!(unlisted_pointers(e), Vec::new());
        assert_eq!(
            (k.inputs.len(), span(&k.inputs[0].view, live, 5)),
            (1, (0, 0, 5))
        );
        let outs: Vec<_> = k
            .outputs
            .iter()
            .map(|o| (span(&o.view, live, 5), o.source.clone()))
            .collect();
        assert_eq!(
            outs,
            [
                ((2, 0, 5), OperandWire::Input(0)),
                ((3, 0, 5), OperandWire::Input(0))
            ]
        );
        assert!(k.body.is_empty() && e.int_post.is_empty() && e.preds.is_empty());
    }
}

fn policy() -> PolicyWire {
    let row = |id: &str, words: Vec<u64>| RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    };
    PolicyWire {
        ops: vec![row("coral/sample", vec![128_256])],
        codecs: ["coral/bf16", "coral/i32", "coral/i64", "coral/u32"]
            .map(|c| row(c, vec![]))
            .into(),
        decode: Vec::new(),
        laws: Vec::new(),
        parts: Vec::new(),
    }
}

/// The need of the sampler's node 90 at a class, computed or gathered.
fn need(p: &PolicyWire, mode: OpModeWire, bucket: (u64, u64)) -> NeedWire<'_> {
    let node = |n: u64| NodeIdWire {
        base: NodeIxWire(n),
        sub: 0,
    };
    let inputs = if mode == OpModeWire::Gather {
        vec![node(90)]
    } else {
        vec![node(87), node(88), node(89)]
    };
    let steps = if bucket.0 == bucket.1 {
        StepsWire::All
    } else {
        StepsWire::Emitting
    };
    NeedWire {
        ranks: vec![1, 2],
        leaves: &[],
        policy: p,
        target: TARGET.into(),
        ops: vec![NeedOpWire {
            steps,
            node: node(90),
            mode,
            inputs,
            op: 0,
            len: 1,
        }],
        bucket: BatchBucketWire {
            requests: bucket.0,
            tokens: bucket.1,
        },
        max_picked_tokens: bucket.0,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: None,
        params: ["pages", "rows", "requests", "picks"]
            .iter()
            .enumerate()
            .map(|(i, r)| ((*r).into(), ParamIxWire(i as u64)))
            .collect(),
        rank: 0,
        device: 1,
    }
}

/// At every class the need of the gather finds one entry. Each rank's send and receive buffers are
/// as large in every class, so a part starts at one byte whatever class wrote it. The send buffer
/// of the rank that did not sample is the one buffer that holds no value.
#[test]
fn every_two_gpu_class_gathers_by_one_entry_at_one_size() {
    let (c, p) = (catalog(), policy());
    let decode = DECODE.map(|r| ((r, r), "coral.mi210/rccl_tree_all_gather_w2_vh2_i32.rows"));
    let mixed = MIXED.map(|b| (b, "coral.mi210/rccl_tree_all_gather_w2_vh2_i32"));
    for (bucket, id) in decode.into_iter().chain(mixed) {
        let got = c
            .select(&need(&p, OpModeWire::Gather, bucket))
            .unwrap_or_else(|e| panic!("{bucket:?}: {e:?}"));
        assert_eq!((got.entry.id.as_str(), got.covered), (id, 1));
        let b = got.built;
        // One call: both ranks' launches have its digest.
        assert_eq!(launch_names(id), [WORD_GATHER]);
        let digest = table_digest_of(WORD_GATHER)
            .expect("a row of the launch digest table")
            .to_vec();
        let launches = &b.contract.events[0].launches;
        assert_eq!(
            launches.iter().map(|l| &l.digest).collect::<Vec<_>>(),
            [&digest; 2]
        );
        let roles: Vec<_> = b
            .buffers
            .iter()
            .map(|r| (r.role.as_str(), r.bytes, r.rank, r.scratch))
            .collect();
        let mut want = vec![
            ("send_r0", Some(256), Some(0), false),
            ("send_r1", Some(256), Some(1), true),
            ("recv_r0", Some(512), Some(0), false),
            ("recv_r1", Some(512), Some(1), false),
        ];
        if bucket.0 != bucket.1 {
            want.push(("pick_rows", Some(4 * bucket.0), Some(0), false));
        }
        assert_eq!(roles, want, "{bucket:?}");
        assert!(b.buffers.iter().all(|r| !r.persistent), "{bucket:?}");
        let live = ParamIxWire(if bucket.0 == bucket.1 { 1 } else { 3 });
        assert_eq!(
            b.contract.items.linear.terms,
            [(1, VarWire::Param(live))],
            "{bucket:?}"
        );
        // The most live picks: what every rank's buffers hold, or the entries of the class's pick
        // table.
        let most = if bucket.0 == bucket.1 { 32 } else { bucket.0 };
        let bound = (most as i64, vec![(-1, VarWire::Param(live))]);
        let bounds = b.contract.events[0].int_pre.iter().filter(|f| match f {
            AssertWire::AllHold { conclusion: c, .. } => {
                (c.linear.constant, c.linear.terms.clone()) == bound
            }
            _ => false,
        });
        assert_eq!(bounds.count(), 1, "{bucket:?}");
        assert_eq!(b.contract.inputs[0].view.cells[0].buffer, BufferIxWire(0));
    }
}

/// `t` with every word it reads in buffer 0.
fn in_one_table(mut t: TargetWire) -> TargetWire {
    t.index
        .words
        .iter_mut()
        .for_each(|(_, w)| w.buffer = BufferIxWire(0));
    t
}

/// The gather names its port and both outputs as the sampler names the pick, up to the number of
/// the pick table: one value in three places.
#[test]
fn a_pick_has_one_name_before_and_after_the_gather() {
    let (c, p) = (catalog(), policy());
    for bucket in DECODE.map(|r| (r, r)).into_iter().chain(MIXED) {
        let of = |mode| {
            c.select(&need(&p, mode, bucket))
                .expect("an entry")
                .built
                .binding
        };
        let (made, sent) = (of(OpModeWire::Compute), of(OpModeWire::Gather));
        let name = in_one_table(made.outputs[0].clone());
        assert_eq!(
            name.index.words.len(),
            usize::from(bucket.0 != bucket.1),
            "{bucket:?}"
        );
        let names: Vec<TargetWire> = sent
            .inputs
            .into_iter()
            .chain(sent.outputs)
            .map(in_one_table)
            .collect();
        assert_eq!(names, vec![name; 3], "{bucket:?}");
        assert!(sent.body_nodes.is_empty());
    }
}

/// Refused: a class no plan serves, and a plan without the i64 codec.
#[test]
fn a_need_the_gather_cannot_serve_is_refused() {
    let (c, p) = (catalog(), policy());
    let refused = |n: &NeedWire<'_>| c.select(n).map(|got| got.entry.id.clone()).err();
    assert_eq!(refused(&need(&p, OpModeWire::Gather, (4, 4))), None);
    assert!(matches!(
        refused(&need(&p, OpModeWire::Gather, (3, 3))),
        Some(SelectError::Uncovered(_))
    ));
    let no_i64 = PolicyWire {
        codecs: policy().codecs[..2].to_vec(),
        ..policy()
    };
    assert!(matches!(
        refused(&need(&no_i64, OpModeWire::Gather, (4, 4))),
        Some(SelectError::NotBuilt(..))
    ));
}
