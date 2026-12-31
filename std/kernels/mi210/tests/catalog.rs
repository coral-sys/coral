//! Selection against the served kernel list, for rotary, KV write and attention: in every class of
//! both Llama 3.1 8B plans, the catalog picks exactly the rotary, KV write and attention entries
//! the served programs launch (rotary and KV write at every class; the split pair at small steps,
//! of one row a request and of several; the prefix kernel at a prompt alone; the unified kernel at
//! the others, on two GPUs beside the split pair from 768 rows on). Each pick builds, and its
//! binding and buffer roles have one entry per port, output and buffer.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::catalog;
use coral_kernel_mi210::catalog::{catalog_picture, faults, TARGET};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::*;
use coral_plan_schema::select::SelectError;

#[test]
fn every_row_of_a_contract_gives_its_entry() {
    assert_eq!(faults(), Vec::<String>::new());
}

fn row(id: &str, words: Vec<u64>) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    }
}

/// Op rows: 0 rotate q, 1 rotate k, 2 matmul v, 3 attention (per plan's heads).
fn policy(heads: u64, kv_heads: u64) -> PolicyWire {
    PolicyWire {
        ops: vec![
            row("coral/rotate", vec![1, heads, 128, 0]),
            row("coral/rotate", vec![1, kv_heads, 128, 0]),
            row("coral/matmul", vec![1, kv_heads * 128, 4096, 0]),
            row("coral/attention", vec![1, heads, kv_heads, 128, 1, 0, 0, 0]),
        ],
        codecs: vec![
            row("coral/bf16", vec![]),
            row("coral/f32", vec![]),
            row("coral/i64", vec![]),
            row("coral/i32", vec![]),
        ],
        decode: Vec::new(),
        laws: Vec::new(),
        parts: Vec::new(),
    }
}

fn need_op(op: u64, mode: OpModeWire, len: u64, inputs: usize) -> NeedOpWire {
    NeedOpWire {
        steps: StepsWire::All,
        node: NodeIdWire {
            base: NodeIxWire(10 + op),
            sub: 0,
        },
        mode,
        inputs: (0..inputs as u64)
            .map(|i| NodeIdWire {
                base: NodeIxWire(100 + i),
                sub: 0,
            })
            .collect(),
        op,
        len,
    }
}

/// What a plan asks for `ops`, over the pool that the plans have: 64 KiB from page to page on one
/// GPU, half on each of two.
fn need<'a>(
    policy: &'a PolicyWire,
    ops: Vec<NeedOpWire>,
    rows: (u64, u64),
    part: PartNeedWire,
) -> NeedWire<'a> {
    let page_bytes = if matches!(part, PartNeedWire::Whole) {
        65_536
    } else {
        32_768
    };
    NeedWire {
        ranks: vec![0],
        leaves: &[],
        policy,
        target: TARGET.into(),
        ops,
        bucket: BatchBucketWire {
            requests: rows.0,
            tokens: rows.1,
        },
        max_picked_tokens: rows.0,
        item: ItemFormWire::Row,
        part,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: page_bytes,
            cells_per_unit: 16,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: vec![
            ("pages".into(), ParamIxWire(0)),
            ("rows".into(), ParamIxWire(1)),
            ("requests".into(), ParamIxWire(2)),
            ("slots".into(), ParamIxWire(3)),
        ],
        rank: 0,
        device: 0,
    }
}

/// The three picks (rotary, KV write, attention) for one class.
fn picks(p: &PolicyWire, heads: u64, kv: u64, rows: (u64, u64), part: PartNeedWire) -> [String; 3] {
    let c = catalog();
    let rotary = vec![
        need_op(0, OpModeWire::Compute, heads * 128, 3),
        need_op(1, OpModeWire::Compute, kv * 128, 3),
    ];
    let store = vec![
        need_op(1, OpModeWire::Store(1), kv * 128, 3),
        need_op(2, OpModeWire::Store(1), kv * 128, 2),
    ];
    let attend = vec![need_op(3, OpModeWire::Compute, heads * 128, 3)];
    let pick = |ops: Vec<NeedOpWire>| -> String {
        let n = need(p, ops, rows, part);
        let got = c.select(&n).unwrap_or_else(|e| panic!("{rows:?}: {e:?}"));
        common::assert_launch_digests(&got.entry.id, &got.built);
        let k = &got.built.contract;
        assert_eq!(
            got.built.binding.inputs.len(),
            k.inputs.len(),
            "{}",
            got.entry.id
        );
        assert_eq!(
            got.built.binding.outputs.len(),
            k.outputs.len(),
            "{}",
            got.entry.id
        );
        assert!(!got.built.buffers.is_empty());
        got.entry.id.trim_start_matches("coral.mi210/").to_string()
    };
    [pick(rotary), pick(store), pick(attend)]
}

/// The small steps with draft tokens: requests and rows.
const SEVERAL: [(u64, u64); 6] = [(1, 2), (3, 4), (7, 8), (15, 16), (31, 32), (32, 48)];

#[test]
fn one_gpu_selects_the_served_kernels() {
    let p = policy(32, 8);
    let classes = [1, 2, 4, 8, 12, 16, 24, 32]
        .map(|r| (r, r))
        .into_iter()
        .chain(SEVERAL)
        .chain([64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048].map(|t| (32, t)));
    for rows in classes {
        let attn = match rows {
            (1, 1) => "vua_decode_bf16_qh32_g4_d128_p16_s32_r32",
            (requests, n) if n <= if requests == n { 12 } else { 64 } => {
                "vua_decode_bf16_qh32_g4_d128_p16_s16_r32"
            }
            (_, ..=256) => "uattn_bf16_qh32_kvh8_d128_p16_r32",
            _ => "uattn_bf16_qh32_kvh8_d128_p16_r32_m128",
        };
        assert_eq!(
            picks(&p, 32, 8, rows, PartNeedWire::Whole),
            ["ind_e15bcaed", "kv_write_bf16_kvh8_d128_p16", attn].map(String::from),
            "{rows:?}"
        );
    }
}

/// One request's prompt alone on one GPU: the prefix prefill, built at every class of 384 rows and
/// more, its grid over that one request. With more requests, or at fewer rows, the entry is not the
/// pick: the 32-request class of the same rows keeps the unified kernel.
#[test]
fn one_request_alone_takes_the_prefix_prefill_on_one_gpu() {
    let p = policy(32, 8);
    let attend = |rows| {
        need(
            &p,
            vec![need_op(3, OpModeWire::Compute, 4096, 3)],
            rows,
            PartNeedWire::Whole,
        )
    };
    for t in [384, 512, 768, 1024, 1536, 2048] {
        let shared = "uattn_bf16_qh32_kvh8_d128_p16_r32_m128";
        for (reqs, entry) in [(1, "pfx_fwd_bf16_qh32_kvh8_d128_p16"), (32, shared)] {
            let c = catalog();
            let got = c
                .select(&attend((reqs, t)))
                .unwrap_or_else(|e| panic!("{reqs} x {t}: {e:?}"));
            common::assert_launch_digests(&got.entry.id, &got.built);
            assert_eq!(got.entry.id, format!("coral.mi210/{entry}"), "{reqs} x {t}");
            if reqs == 1 {
                let requests = &got.built.contract.events[0].launches[0].grid[0].linear;
                assert_eq!(
                    (requests.constant, requests.terms.len()),
                    (1, 0),
                    "{t} rows: requests in the grid"
                );
            }
        }
    }
    for rows in [(2, 384), (1, 256)] {
        assert!(
            matches!(
                catalog().select(&attend(rows)),
                Err(SelectError::Uncovered(_))
            ),
            "{rows:?}"
        );
    }
}

#[test]
fn two_gpus_select_the_served_kernels() {
    let p = policy(16, 4);
    let half = |index| PartNeedWire::Split {
        axis: AxisWire::Output,
        index,
        count: 2,
    };
    let decode = [1, 2, 4, 8, 12, 16, 24, 32];
    for rank in 0..2 {
        for (i, r) in decode.iter().enumerate() {
            let attn = match i {
                0 | 1 => "vua_decode_bf16_qh16_g4_d128_p16_s64_r32",
                2 => "vua_decode_bf16_qh16_g4_d128_p16_s32_r32",
                _ => "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
            };
            let got = picks(&p, 16, 4, (*r, *r), half(rank));
            assert_eq!(
                got,
                ["ind_e0025047", "kv_write_bf16_kvh4_d128_p16", attn].map(String::from),
                "{r}"
            );
        }
        for rows in SEVERAL.into_iter().chain([(32, 64), (32, 96)]) {
            let want = match rows.1 {
                ..=8 => "vua_decode_bf16_qh16_g4_d128_p16_s64_r32",
                9..=16 => "vua_decode_bf16_qh16_g4_d128_p16_s32_r32",
                _ => "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
            };
            assert_eq!(picks(&p, 16, 4, rows, half(rank))[2], want, "{rows:?}");
        }
        for t in [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2432] {
            let want = match t {
                ..=256 => "uattn_bf16_qh16_kvh4_d128_p16_r32",
                257..=767 => "uattn_bf16_qh16_kvh4_d128_p16_r32_m128",
                768 => "starts_parted",
                _ => "prompts_parted",
            };
            assert_eq!(picks(&p, 16, 4, (32, t), half(rank))[2], want, "32 x {t}");
        }
        for t in [256, 384, 512, 768, 1024, 1536, 2048] {
            let want = if t >= 1024 {
                "prompts_parted"
            } else {
                "pfx_fwd_bf16_qh16_kvh4_d128_p16"
            };
            assert_eq!(picks(&p, 16, 4, (1, t), half(rank))[2], want, "1 x {t}");
        }
    }
}

#[test]
fn the_catalog_joins_and_refuses_what_it_does_not_cover() {
    // Two entries of one id serve no class in common, so whoever asks for one by its id and its
    // class gets it.
    let mut served = std::collections::BTreeSet::new();
    for e in catalog().entries {
        for c in e.covers.buckets {
            assert!(
                served.insert((e.id.clone(), c.requests, c.tokens)),
                "{} at {c:?}",
                e.id
            );
        }
    }
    // The other joins: no two of its entries have one id.
    assert_eq!(KernelCatalogWire::join(vec![catalog_picture()]).err(), None);
    let p = policy(32, 8);
    // A class the 1-GPU plan does not serve (rows 3).
    let n = need(
        &p,
        vec![need_op(3, OpModeWire::Compute, 4096, 3)],
        (3, 3),
        PartNeedWire::Whole,
    );
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::Uncovered(_))
    ));
    // A plan without the i32 codec.
    let mut q = policy(32, 8);
    q.codecs.pop();
    let n = need(
        &q,
        vec![need_op(3, OpModeWire::Compute, 4096, 3)],
        (1, 1),
        PartNeedWire::Whole,
    );
    assert!(matches!(
        catalog().select(&n),
        Err(SelectError::NotBuilt(_, "the plan has no coral/i32 codec"))
    ));
}

/// The block table's rows are the plan's slots: a table shorter than the class's requests is
/// refused, and so is one longer than the largest one tested, by every attention entry and the KV
/// write. The largest table itself builds, whole.
#[test]
fn a_table_too_short_or_too_long_for_its_kernels_is_refused() {
    let (short, long) = (
        "the class has more requests than the block table has rows",
        "the block table has more rows than the largest one tested",
    );
    let half = PartNeedWire::Split {
        axis: AxisWire::Output,
        index: 0,
        count: 2,
    };
    let attend = |heads: u64| vec![need_op(3, OpModeWire::Compute, heads * 128, 3)];
    let store = || {
        vec![
            need_op(1, OpModeWire::Store(1), 1024, 3),
            need_op(2, OpModeWire::Store(1), 1024, 2),
        ]
    };
    let (one, two) = (policy(32, 8), policy(16, 4));
    let forms = [
        (&one, attend(32), (32, 64), PartNeedWire::Whole),
        (&one, attend(32), (2, 2), PartNeedWire::Whole),
        (&two, attend(16), (32, 64), half),
        (&two, attend(16), (32, 32), half),
        (&two, attend(16), (1, 256), half),
        (&one, attend(32), (1, 384), PartNeedWire::Whole),
        (&one, store(), (32, 64), PartNeedWire::Whole),
    ];
    for (p, ops, rows, part) in forms {
        let at = |slots: u64| {
            let mut n = need(p, ops.clone(), rows, part);
            n.state_layout
                .as_mut()
                .expect("a state layout")
                .max_requests = slots;
            catalog().select(&n).map(|got| {
                let table = got
                    .built
                    .buffers
                    .iter()
                    .find(|b| b.persistent)
                    .expect("the block table");
                table.bytes
            })
        };
        assert_eq!(
            at(rows.0).expect("a row for each request"),
            Some(rows.0 * 32_768)
        );
        assert_eq!(at(256).expect("the largest table"), Some(256 * 32_768));
        assert!(
            matches!(at(rows.0 - 1), Err(SelectError::NotBuilt(_, why)) if why == short),
            "{rows:?}"
        );
        assert!(
            matches!(at(257), Err(SelectError::NotBuilt(_, why)) if why == long),
            "{rows:?}"
        );
    }
}

/// **A page of the pool that has no room for one layer's rows is refused**, by every kernel over
/// the pool: V of a page would lie on K of the next. One GPU's part of a page is 65,536 bytes, and
/// each of two GPUs has half: that half, which is a whole page for the two-GPU kernels, is refused
/// by the one-GPU ones. One part builds, and nothing else: a contract has a row for each page it is
/// written for, so a page of 64 rows, four times as large, and the parts of 32 layers are refused
/// too.
#[test]
fn a_page_smaller_than_the_kernels_rows_is_refused() {
    let half = PartNeedWire::Split {
        axis: AxisWire::Output,
        index: 0,
        count: 2,
    };
    const WHY: &str = "no variant of the contract has the page stride of the plan's pool";
    let mut seen = std::collections::BTreeSet::new();
    for (heads, kv, part, layer_page) in
        [(32, 8, PartNeedWire::Whole, 65_536), (16, 4, half, 32_768)]
    {
        let p = policy(heads, kv);
        let attend = vec![need_op(3, OpModeWire::Compute, heads * 128, 3)];
        let store = vec![
            need_op(1, OpModeWire::Store(1), kv * 128, 3),
            need_op(2, OpModeWire::Store(1), kv * 128, 2),
        ];
        for (ops, rows) in [
            (&attend, (1, 1)),
            (&attend, (4, 4)),
            (&attend, (8, 8)),
            (&attend, (32, 64)),
            (&attend, (32, 128)),
            (&attend, (32, 512)),
            (&attend, (32, 768)),
            (&attend, (32, 1024)),
            (&attend, (1, 384)),
            (&attend, (1, 1024)),
            (&store, (32, 64)),
            (&store, (1, 384)),
        ] {
            let at = |page_bytes: u64| {
                let mut n = need(&p, ops.clone(), rows, part);
                n.state_layout
                    .as_mut()
                    .expect("a state layout")
                    .unit_stride_bytes = page_bytes;
                catalog().select(&n).map(|got| got.entry.id.clone())
            };
            seen.insert(at(layer_page).expect("a page with room"));
            for page in [
                layer_page / 2,
                layer_page + layer_page / 2,
                0,
                4 * layer_page,
                32 * layer_page,
            ] {
                let got = at(page);
                assert!(
                    matches!(&got, Err(SelectError::NotBuilt(_, WHY))),
                    "{heads} heads {rows:?} {page}: {got:?}"
                );
            }
        }
    }
    let pool: Vec<String> = catalog().entries.iter().map(|e| e.id.clone()).collect();
    let pool = pool.into_iter().filter(|id| {
        [
            "kv_write_",
            "pfx_fwd_",
            "prompts_parted",
            "starts_parted",
            "uattn_",
            "vua_decode_",
        ]
        .iter()
        .any(|k| id.contains(k))
    });
    assert_eq!(seen, pool.collect(), "every kernel over the pool");
}
