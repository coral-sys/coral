//! What each kernel of the MI210 catalog would say of itself beside its contract, written out by
//! hand: the operations, the buffers with their bytes, the outputs that copy a port, the table that
//! names the items. `contract_forms.rs` holds the catalog entries that follow from it
//! (`coral_plan_schema::contract_entry`) against the catalog's own.
use coral_kernel_mi210::picks::LISTS;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::declared::DeclaredOpText;
use coral_plan_schema::binary::{constant, Binary};
use coral_plan_schema::binary::BinaryUse::{self, Both, Fact, Read, Scratch, Write};
use coral_plan_schema::contract_entry::{EntryBuffer, EntryBytes, EntryKey, EntryName, EntryVariant};
use coral_plan_schema::data::{AffineWire, AxisWire, LinearWire, VarWire, WordKindWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{NeedWire, PartPatternWire};
use EntryName::{Builds, List};

/// A row, and the place in its operations of each node of the body.
pub type Said = (EntryVariant, Vec<u64>);

fn op(how: &'static str, family: &'static str, words: &[u64], len: u64) -> DeclaredOpText {
    let mode = match how {
        "store" => OpModeWire::Store(1),
        "gather" => OpModeWire::Gather,
        _ => OpModeWire::Compute,
    };
    (
        mode,
        family,
        words.iter().map(|w| Some(*w)).collect(),
        Some(len),
    )
}

/// Buffers of `(name, use, bytes)`, numbered from 0; `kv` is the pool, and `table` the one with a
/// row for each slot.
fn buffers(all: &[(&'static str, BinaryUse, u64)]) -> Vec<EntryBuffer> {
    let one = |(i, &(role, used, bytes)): (u64, &(&'static str, BinaryUse, u64))| {
        let bytes = match role {
            "kv" => EntryBytes::Pool,
            "table" if bytes == TABLE_ROW => EntryBytes::Table {
                row: TABLE_ROW,
                most: 256,
            },
            _ => EntryBytes::Known(bytes),
        };
        EntryBuffer {
            buffer: BufferIxWire(i),
            role,
            usage: used,
            bytes,
            rank: None,
        }
    };
    (0..).zip(all).map(one).collect()
}

/// The bytes of a row of the block table.
const TABLE_ROW: u64 = 8192 * 4;

/// A row whose outputs are values of its body.
fn computes(
    ops: Vec<DeclaredOpText>,
    nodes: &[u64],
    outputs: usize,
    buffers: Vec<EntryBuffer>,
) -> Said {
    (
        EntryVariant {
            origin: None,
            ops,
            buffers,
            copied: vec![None; outputs],
            keyed: None,
            keys: vec![],
            formats: vec![],
            for_value: vec![],
        },
        nodes.to_vec(),
    )
}

/// The same with items named by buffer `table`.
fn keyed((row, nodes): Said, table: u64) -> Said {
    (
        EntryVariant {
            keyed: Some(BufferIxWire(table)),
            ..row
        },
        nodes,
    )
}

/// Attention of `q` and `kv` heads, for `reqs` requests; `segments` of the kernel that keeps
/// partial sums. The pair of 16 segments serves steps of several rows a request too.
fn attention(q: u64, kv: u64, rows: u64, reqs: u64, segments: Option<u64>) -> Said {
    let words = [
        Some(1),
        Some(q),
        Some(kv),
        Some(128),
        None,
        Some(0),
        Some(0),
        Some(0),
    ]
    .to_vec();
    let row = rows * q * 256;
    let mut all = vec![
        ("out", Write, row),
        ("q", Read, row),
        ("kv", BinaryUse::Pool, 0),
        ("table", Read, TABLE_ROW),
    ];
    all.extend([("lens", Read, reqs * 4), ("starts", Read, (reqs + 1) * 4)]);
    if let Some(s) = segments {
        let one = rows * q * s * 4;
        all.extend([
            ("partial", Scratch, one * 128),
            ("max", Scratch, one),
            ("sum", Scratch, one),
        ]);
    }
    computes(
        vec![(OpModeWire::Compute, "coral/attention", words, Some(q * 128))],
        &[0],
        1,
        buffers(&all),
    )
}

/// The library's build that serves product `list` at `rows` plain rows. For 1, 2 and 4 rows another
/// kernel does, but at 4 rows not one GPU's down, whose 14,336 inputs a row are too many for it.
/// The gathered rows are the library's from 1 on.
pub fn library_build(list: &str, rows: u64) -> Option<&'static Binary> {
    let least = match list {
        "lt_l31_tp1_down" => 4,
        "lt_l31_tp1_head_emitting" | "lt_l31_tp2_head_emitting" => 1,
        _ => 8,
    };
    let list = list
        .strip_suffix("_emitting")
        .unwrap_or(list)
        .to_uppercase();
    let builds = LISTS.iter().find(|l| l.0 == list)?.1;
    builds
        .iter()
        .copied()
        .find(|b| rows >= least && rows as usize <= constant(b, "ROWS_HI"))
}

/// The library's product with weights of `parts` values each; `picked` is on the gathered rows.
fn product(list: &str, k: u64, parts: &[u64], rows: u64, picked: bool) -> Said {
    let all: u64 = parts.iter().sum();
    // The other kernel has no workspace.
    let space = library_build(list, rows).map_or(0, |b| constant(b, "WORKSPACE_MAX") as u64);
    let mut held = vec![
        ("x", Read, rows * k * 2),
        ("w", Read, all * k * 2),
        ("d", Write, rows * all * 2),
    ];
    held.push(("workspace", Scratch, space));
    if picked {
        held.push(("pick_rows", Fact, rows * 4));
    }
    let ops = parts
        .iter()
        .map(|&out| op("op", "coral/matmul", &[1, out, k, 0], out))
        .collect();
    let nodes: Vec<u64> = (0..parts.len() as u64).collect();
    let said = computes(ops, &nodes, parts.len(), buffers(&held));
    if picked {
        keyed(said, 4)
    } else {
        said
    }
}

/// What the kernel of entry `id` says at the sizes of `need`.
pub fn said(id: &str, need: &NeedWire<'_>) -> Option<Said> {
    let (rows, reqs) = (need.bucket.tokens, need.bucket.requests);
    let norm = |how| op(how, "coral/rms-norm", &[1, 4096, 1, 100_000, 0], 4096);
    let sum = || op("op", "coral/add", &[4096, 2, 0], 4096);
    let wide = rows * 8192;
    let silu = |w: u64| {
        let held = buffers(&[("gate_up", Read, rows * w * 4), ("y", Write, rows * w * 2)]);
        computes(
            vec![op("op", "coral/gated-silu", &[w, 0], w)],
            &[0],
            1,
            held,
        )
    };
    let rotate = |how, heads: u64| op(how, "coral/rotate", &[1, heads, 128, 0], heads * 128);
    let rotary = |q: u64, kv: u64| {
        let held = buffers(&[
            ("qkv", Read, rows * (q + 2 * kv) * 256),
            ("cos", Read, rows * 256),
            ("sin", Read, rows * 256),
            ("k_out", Write, rows * kv * 256),
            ("q_out", Write, rows * q * 256),
        ]);
        computes(vec![rotate("op", q), rotate("op", kv)], &[0, 1], 2, held)
    };
    let store = |kv: u64, fused: u64| {
        let held = buffers(&[
            ("k", Read, rows * kv * 256),
            ("v", Read, ((rows - 1) * fused + kv * 128) * 2),
            ("kv", BinaryUse::Pool, 0),
            ("slots", Read, rows * 8),
            ("table", Fact, TABLE_ROW),
            ("lens", Fact, reqs * 4),
            ("starts", Fact, (reqs + 1) * 4),
        ]);
        let ops = vec![
            rotate("store", kv),
            op("store", "coral/matmul", &[1, kv * 128, 4096, 0], kv * 128),
        ];
        let (row, nodes) = computes(ops, &[], 2, held);
        (
            EntryVariant {
                copied: vec![Some(0), Some(1)],
                ..row
            },
            nodes,
        )
    };
    let sample = |n: u64, picked: bool| {
        let mut held = vec![
            ("logits", Read, n * 128_256 * 2),
            ("words", Read, n * 28),
            ("pos", Read, n * 8),
        ];
        held.push(("out", Write, n * 8));
        if picked {
            held.push(("pick_rows", Fact, n * 4));
        }
        computes(
            vec![op("op", "coral/sample", &[128_256], 1)],
            &[0],
            1,
            buffers(&held),
        )
    };
    let join = |picked: bool| {
        let (shard, all) = (reqs * 64_128 * 2, reqs * 128_256 * 2);
        let mut held = vec![("shard_r0", Read, shard), ("shard_r1", Read, shard)];
        held.extend([("gathered_r0", Scratch, all), ("gathered_r1", Scratch, all)]);
        held.extend([("logits_r0", Write, all), ("logits_r1", Write, all)]);
        if picked {
            held.push(("pick_rows", Fact, reqs * 4));
        }
        let ops = vec![op("op", "coral/concat", &[1, 64_128, 64_128], 128_256)];
        let (mut row, nodes) = computes(ops, &[0], 2, buffers(&held));
        row.buffers
            .iter_mut()
            .for_each(|b| b.rank = Some(u64::from(b.role.ends_with("_r1"))));
        (row, nodes)
    };
    Some(match id.strip_suffix(".copy").unwrap_or(id) {
        "ind_86034d73" => computes(
            vec![norm("op")],
            &[0],
            1,
            buffers(&[("x", Read, wide), ("w", Read, 8192), ("y", Write, wide)]),
        ),
        "ind_5727e995" => {
            let held = [
                ("a", Read, wide),
                ("b", Read, wide),
                ("w", Read, 8192),
                ("y", Write, wide),
                ("sum", Write, wide),
            ];
            computes(vec![sum(), norm("op")], &[0, 1, 0], 2, buffers(&held))
        }
        "ind_267af156" => silu(14_336),
        "ind_da55bf16" => silu(7168),
        "embed_gather_bf16" => {
            let held = [
                ("tok", Read, rows * 4),
                ("table", Read, 128_256 * 8192),
                ("out", Write, wide),
                ("err", Both, 4),
            ];
            computes(
                vec![op("op", "coral/lookup", &[1, 128_256, 4096], 4096)],
                &[0],
                1,
                buffers(&held),
            )
        }
        "rope_rows_gather_bf16" => {
            let held = buffers(&[
                ("pos", Read, rows * 8),
                ("rope_table", Read, 131_072 * 256),
                ("err", Both, 4),
                ("cos", Write, rows * 256),
                ("sin", Write, rows * 256),
            ]);
            let half = |from| op("op", "coral/repeat-slice", &[128, from, 64, 2], 128);
            computes(
                vec![
                    op("op", "coral/lookup", &[1, 131_072, 128], 128),
                    half(0),
                    half(64),
                ],
                &[0, 1, 2],
                2,
                held,
            )
        }
        "ind_e15bcaed" => rotary(32, 8),
        "ind_e0025047" => rotary(16, 4),
        "kv_write_bf16_kvh8_d128_p16" => store(8, 6144),
        "kv_write_bf16_kvh4_d128_p16" => store(4, 3072),
        "vua_decode_bf16_qh32_g4_d128_p16_s32_r32" => attention(32, 8, rows, rows, Some(32)),
        "vua_decode_bf16_qh32_g4_d128_p16_s16_r32" => attention(32, 8, rows, reqs, Some(16)),
        "vua_decode_bf16_qh16_g4_d128_p16_s64_r32" => attention(16, 4, rows, reqs, Some(64)),
        "vua_decode_bf16_qh16_g4_d128_p16_s32_r32" => attention(16, 4, rows, reqs, Some(32)),
        "vua_decode_bf16_qh16_g4_d128_p16_s16_r32" => attention(16, 4, rows, reqs, Some(16)),
        "uattn_bf16_qh32_kvh8_d128_p16_r32"
        | "uattn_bf16_qh32_kvh8_d128_p16_r32_m128"
        | "pfx_fwd_bf16_qh32_kvh8_d128_p16" => attention(32, 8, rows, reqs, None),
        "uattn_bf16_qh16_kvh4_d128_p16_r32"
        | "uattn_bf16_qh16_kvh4_d128_p16_r32_m128"
        | "pfx_fwd_bf16_qh16_kvh4_d128_p16" => attention(16, 4, rows, reqs, None),
        list @ "lt_l31_tp1_qkv" => product(list, 4096, &[4096, 1024, 1024], rows, false),
        list @ "lt_l31_tp1_o" => product(list, 4096, &[4096], rows, false),
        list @ "lt_l31_tp1_gate_up" => product(list, 4096, &[14_336, 14_336], rows, false),
        list @ "lt_l31_tp1_down" => product(list, 14_336, &[4096], rows, false),
        list @ "lt_l31_tp1_head" => product(list, 4096, &[128_256], reqs, false),
        list @ "lt_l31_tp1_head_emitting" => product(list, 4096, &[128_256], reqs, true),
        list @ "lt_l31_tp2_qkv" => product(list, 4096, &[2048, 512, 512], rows, false),
        list @ "lt_l31_tp2_o" => product(list, 2048, &[4096], rows, false),
        list @ "lt_l31_tp2_gate_up" => product(list, 4096, &[7168, 7168], rows, false),
        list @ "lt_l31_tp2_down" => product(list, 7168, &[4096], rows, false),
        list @ "lt_l31_tp2_head" => product(list, 4096, &[64_128], reqs, false),
        list @ "lt_l31_tp2_head_emitting" => product(list, 4096, &[64_128], reqs, true),
        "head_rows_bf16" => {
            let held = [
                ("pick_rows", Read, reqs * 4),
                ("x", Read, wide),
                ("out", Write, reqs * 8192),
                ("err", Both, 4),
            ];
            // The operation is the norm's: its length stands in no text of this kernel.
            let (family, words) = (norm("gather").1, norm("gather").2);
            let (row, nodes) = computes(
                vec![(OpModeWire::Gather, family, words, None)],
                &[],
                1,
                buffers(&held),
            );
            keyed(
                (
                    EntryVariant {
                        copied: vec![Some(0)],
                        ..row
                    },
                    nodes,
                ),
                0,
            )
        }
        "sample_bf16" => keyed(sample(reqs, true), 4),
        "sample_bf16.rows" => sample(rows, false),
        "rccl_tree_all_reduce_sum_h4096_bf16" => {
            let (mut row, nodes) = computes(
                vec![sum()],
                &[0],
                2,
                buffers(&[("part_r0", Both, wide), ("part_r1", Both, wide)]),
            );
            row.buffers
                .iter_mut()
                .zip(0..)
                .for_each(|(b, q)| b.rank = Some(q));
            (row, nodes)
        }
        "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128" => {
            keyed(join(true), 6)
        }
        "rccl_tree_all_gather_w2_vh64128_bf16+logits_permute_bf16_w2_vh64128.rows" => join(false),
        "ind_2e3ec014" => {
            let mut held = vec![
                ("leaf", Read, rows * 4),
                ("last_picks", Read, 192 * 8),
                ("has", Read, rows * 4),
            ];
            held.extend([("src", Read, rows * 4), ("tok", Write, rows * 4)]);
            let (row, nodes) = computes(
                vec![op("op", "coral/feed-word", &[128_256], 1)],
                &[0],
                1,
                buffers(&held),
            );
            let of_row = LinearWire {
                constant: 0,
                terms: vec![(1, VarWire::Dim(0))],
                stride_terms: vec![],
            };
            let src = WordWire {
                buffer: BufferIxWire(3),
                index: of_row,
                kind: WordKindWire::I32,
            };
            let zero = LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            };
            let kept = AffineWire {
                linear: LinearWire {
                    constant: -4,
                    ..zero.clone()
                },
                words: vec![],
            };
            let index = AffineWire {
                linear: zero,
                words: vec![(1, src)],
            };
            (
                EntryVariant {
                    keys: vec![EntryKey {
                        port: 1,
                        group: Some(kept),
                        index,
                    }],
                    ..row
                },
                nodes,
            )
        }
        _ => return None,
    })
}

/// What an entry is called after, whether it takes the gathered rows if its contract can, and the
/// part it serves.
pub type Named = (EntryName<'static>, Option<bool>, PartPatternWire);

/// The part of entry `id`.
pub fn part(id: &str) -> PartPatternWire {
    let split = |axis| PartPatternWire::Split { axis, count: 2 };
    let halves = [
        "ind_e0025047",
        "ind_da55bf16",
        "kv_write_bf16_kvh4_d128_p16",
        "vua_decode_bf16_qh16",
        "lt_l31_tp2",
    ];
    match id {
        _ if id.ends_with(".copy") => PartPatternWire::Copy { count: 2 },
        "lt_l31_tp2_o" | "lt_l31_tp2_down" => split(AxisWire::Reduction),
        _ if id.contains("_qh16_kvh4_") || halves.iter().any(|h| id.starts_with(h)) => {
            split(AxisWire::Output)
        }
        _ => PartPatternWire::Whole,
    }
}

const GATHER: &str = "rccl_tree_all_gather_w2_vh64128_bf16";
const PERMUTE: &str = "logits_permute_bf16_w2_vh64128";

/// Every entry of the catalog by the rule for its name. A split-KV pair is named for its first
/// launch, a list for the table its builds stand in, a joint contract for each build once.
pub fn names() -> Vec<Named> {
    let (whole, copy) = (PartPatternWire::Whole, PartPatternWire::Copy { count: 2 });
    let mut out: Vec<Named> = vec![
        (Builds(&["ind_86034d73"]), None, whole),
        (Builds(&["ind_5727e995"]), None, whole),
        (Builds(&["embed_gather_bf16"]), None, whole),
        (Builds(&["rope_rows_gather_bf16"]), None, whole),
        (Builds(&["head_rows_bf16"]), None, whole),
        (Builds(&["ind_2e3ec014"]), None, whole),
    ];
    out.extend(
        out.clone()
            .into_iter()
            .map(|(name, picked, _)| (name, picked, copy)),
    );
    let split = |q: &'static str| part(q);
    for one in [
        &["ind_e15bcaed"][..],
        &["ind_e0025047"],
        &["ind_267af156"],
        &["ind_da55bf16"],
        &["kv_write_bf16_kvh8_d128_p16"],
        &["kv_write_bf16_kvh4_d128_p16"],
        &["uattn_bf16_qh32_kvh8_d128_p16_r32"],
        &["uattn_bf16_qh16_kvh4_d128_p16_r32"],
        &["uattn_bf16_qh32_kvh8_d128_p16_r32_m128"],
        &["uattn_bf16_qh16_kvh4_d128_p16_r32_m128"],
        &["pfx_fwd_bf16_qh32_kvh8_d128_p16"],
        &["pfx_fwd_bf16_qh16_kvh4_d128_p16"],
        &[
            "vua_decode_bf16_qh32_g4_d128_p16_s32_r32",
            "vua_reduce_bf16_qh32_g4_d128_s32",
        ],
        &[
            "vua_decode_bf16_qh32_g4_d128_p16_s16_r32",
            "vua_reduce_bf16_qh32_g4_d128_s16",
        ],
        &[
            "vua_decode_bf16_qh16_g4_d128_p16_s64_r32",
            "vua_reduce_bf16_qh16_g4_d128_s64",
        ],
        &[
            "vua_decode_bf16_qh16_g4_d128_p16_s32_r32",
            "vua_reduce_bf16_qh16_g4_d128_s32",
        ],
        &[
            "vua_decode_bf16_qh16_g4_d128_p16_s16_r32",
            "vua_reduce_bf16_qh16_g4_d128_s16",
        ],
        &[
            "rccl_tree_all_reduce_sum_h4096_bf16",
            "rccl_tree_all_reduce_sum_h4096_bf16",
        ],
    ] {
        out.push((Builds(one), None, split(one[0])));
    }
    for list in [
        "lt_l31_tp1_qkv",
        "lt_l31_tp1_o",
        "lt_l31_tp1_gate_up",
        "lt_l31_tp1_down",
        "lt_l31_tp1_head",
    ] {
        out.push((List(list), Some(false), whole));
    }
    for list in [
        "lt_l31_tp2_qkv",
        "lt_l31_tp2_o",
        "lt_l31_tp2_gate_up",
        "lt_l31_tp2_down",
        "lt_l31_tp2_head",
    ] {
        out.push((List(list), Some(false), split(list)));
    }
    for picked in [true, false] {
        out.push((Builds(&["sample_bf16"]), Some(picked), whole));
        out.push((
            Builds(&[GATHER, GATHER, PERMUTE, PERMUTE]),
            Some(picked),
            whole,
        ));
    }
    out.push((List("lt_l31_tp1_head"), Some(true), whole));
    out.push((
        List("lt_l31_tp2_head"),
        Some(true),
        split("lt_l31_tp2_head"),
    ));
    out
}
