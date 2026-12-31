//! Tests of the reader of struct field tables: each form of line, each malformed one, and every
//! committed table.
use super::*;
use crate::layout::args::{args_of, ParamSays};
use crate::layout::{check_struct, takes_one, ByValue, Map, SizeExpr, StructBytes};
use crate::key::tests::{parse, SimtLaunch};
use crate::key::{kernel_code_key, KernelCode};
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use crate::launch_digest::LaunchKey;
use crate::pack::{launch_args, ArgumentPackingRefusal, Slot};
use std::collections::BTreeMap;

const TABLE: &str = "# a comment\nfield p 0 i32 p.n\npad p 4 4\nfield p 8 ptr p.x 1 index64\nfield p 16 ptr p.y 16 range32\nfield p 24 bool p.on\npad p 25 39\nfield p 64 tmap_unread p.map\nfield q 0 f64 q\n";

fn row(at: u32, bytes: u32, run: Holds) -> ByteRun {
    ByteRun { at, bytes, run }
}

/// The table gives every run of the struct asked for, in order, and no run of another struct, with
/// or without a final line break.
#[test]
fn a_table_gives_the_runs_of_one_struct() {
    let want = vec![
        row(0, 4, Holds::Number),
        row(4, 4, Holds::Pad),
        row(
            8,
            8,
            Holds::Pointer {
                near: false,
                multiple: 1,
            },
        ),
        row(
            16,
            8,
            Holds::Pointer {
                near: true,
                multiple: 16,
            },
        ),
        row(24, 1, Holds::Flag),
        row(25, 39, Holds::Pad),
        row(64, 128, Holds::Unread),
    ];
    assert_eq!(table_of(TABLE.as_bytes(), b"p"), Some(want.clone()));
    assert_eq!(table_of(TABLE.trim_end().as_bytes(), b"p"), Some(want));
    assert_eq!(
        table_of(TABLE.as_bytes(), b"q"),
        Some(vec![row(0, 8, Holds::Number)])
    );
    assert_eq!(table_of(TABLE.as_bytes(), b"r"), Some(vec![]));
}

/// Every kind word of a plan's argument, with what is required of that argument. A tensor map's
/// argument is the pointer that it is made from.
#[test]
fn each_word_has_its_kind() {
    let number = |width| ArgumentKind::Number { width };
    let bounded = |hi| ArgumentKind::Bounded {
        width: 4,
        lo: 0,
        hi,
    };
    let far = |near| ArgumentKind::Pointer { near };
    for (word, kind) in [
        ("i64", number(8)),
        ("u64", number(8)),
        ("f64", number(8)),
        ("i32", number(4)),
        ("u32", number(4)),
        ("f32", number(4)),
        ("bool", bounded(1)),
        ("tmap", ArgumentKind::Box),
        ("ptr p.x 1 index64", far(false)),
        ("ptr p.x 16 range32", far(true)),
    ] {
        let line = format!(
            "field p 0 {word}{}\n",
            if word.contains(' ') { "" } else { " p.x" }
        );
        let rows = table_of(line.as_bytes(), b"p").expect("a line");
        let bytes = rows[0].bytes as usize;
        let multiple = if word.contains("16") || word == "tmap" {
            16
        } else {
            1
        };
        let asked = args_of(&[ParamSays::Rows(rows)], &[bytes])
            .expect("few bytes")
            .slots;
        assert_eq!(
            asked,
            [ArgumentRequirement {
                kind,
                multiple_of: multiple
            }],
            "{word}"
        );
    }
}

/// One malformed line refuses the whole table, also when it belongs to another struct. The cases: a
/// pointer that lacks one or both of its last two words, or has them swapped, misspelled or one too
/// many; a multiple of 0, 24 or 512; a pointer's words on another kind; an unknown kind; an invalid
/// number; a missing word; and an empty name or path, where two spaces meet or a line ends in one.
#[test]
fn a_line_of_no_form_refuses_the_table() {
    for (from, to) in [
        (" 1 index64", ""),
        (" 1 index64", " 1"),
        (" 1 index64", " index64"),
        ("1 index64", "index64 1"),
        ("1 index64", "1 index65"),
        ("1 index64", "1 index64 range32"),
        ("16 range32", "0 range32"),
        ("16 range32", "24 range32"),
        ("16 range32", "512 range32"),
        ("p.n", "p.n index64"),
        ("i32 p.n", "unread p.n"),
        ("i32 p.n", "i16 p.n"),
        ("i32 p.n", "u16 p.n"),
        ("i32 p.n", "u640 p.n"),
        ("i32 p.n", "boolean p.n"),
        ("i32 p.n", "u64 p.n 1 index64"),
        ("i32 p.n", "bool p.n 1 index64"),
        ("8 ptr", "x ptr"),
        ("0 i32", "4294967296 i32"),
        ("pad p 4 4", "pad p 4"),
        ("pad p 4 4", "gap p 4 4"),
        ("field p 0", "field  p 0"),
        ("field p 0", "field  0"),
        ("pad p 4 4", "pad  4 4"),
        ("field q 0", "field  0"),
        ("i32 p.n", "i32 "),
        ("ptr p.x 1", "ptr  1"),
        ("f64 q", "f16 q"),
    ] {
        assert!(TABLE.contains(from));
        assert_eq!(
            table_of(TABLE.replacen(from, to, 1).as_bytes(), b"p"),
            None,
            "{from} -> {to}"
        );
    }
}

/// The by-value parameter with the runs `rows` and `bytes` bytes in all, as `args_of` makes it.
fn by_value(rows: &[ByteRun], bytes: usize) -> ByValue {
    args_of(&[ParamSays::Rows(rows.to_vec())], &[bytes])
        .expect("few bytes")
        .by_value
        .remove(0)
}

/// The packed bytes of parameter `b` in a launch of a kernel whose only parameter it is. The
/// stand-in for the driver encodes every tensor map as 128 bytes of 7.
fn sent(b: &ByValue, slots: &[Slot]) -> Result<Vec<u8>, ArgumentPackingRefusal> {
    let sizes = [b.fields.bytes as usize];
    launch_args(slots, &sizes, std::slice::from_ref(b), &|_| Ok([7; 128]))
        .map(|p| p.args().param_bytes())
}

fn number(value: u64, width: u8) -> Slot {
    Slot::Scalar { value, width }
}

/// **A field that the backend fills takes no argument of the plan**: a struct of a number, two such
/// fields and a pointer takes two arguments of the plan but packs four, including the two
/// addresses. Refused: an unknown role, a missing role, an extra word after it, a role on a number,
/// a number in place of an address, and a null in place of an address.
#[test]
fn an_owned_field_is_an_argument_of_the_packing_alone() {
    const OWNED: &str = "field p 0 i64 p.n\nfield p 8 owned p.in table\nfield p 16 ptr p.x 16 index64\nfield p 24 owned p.flags flags\n";
    let rows = table_of(OWNED.as_bytes(), b"p").expect("a table");
    let owned = |role| Holds::Owned { role };
    let want = [
        row(0, 8, Holds::Number),
        row(8, 8, owned(OwnedRole::Table)),
        row(
            16,
            8,
            Holds::Pointer {
                near: false,
                multiple: 16,
            },
        ),
        row(24, 8, owned(OwnedRole::Flags)),
    ];
    assert_eq!(rows, want);
    for (word, role) in [
        ("buffer", OwnedRole::Buffer),
        ("multicast", OwnedRole::Multicast),
    ] {
        let line = format!("field p 0 owned p.a {word}");
        assert_eq!(
            table_of(line.as_bytes(), b"p"),
            Some(vec![row(0, 8, owned(role))])
        );
    }
    for line in [
        "owned p.a",
        "owned p.a local",
        "owned p.a table 1",
        "owned p.a table index64",
        "i64 p.a table",
    ] {
        assert_eq!(
            table_of(format!("field p 0 {line}\n").as_bytes(), b"p"),
            None,
            "{line}"
        );
    }
    let whole = by_value(&rows, 32);
    let asked = args_of(&[ParamSays::Rows(rows)], &[32])
        .expect("few bytes")
        .slots;
    let kinds: Vec<ArgumentKind> = asked.iter().map(|a| a.kind).collect();
    assert_eq!(
        kinds,
        [
            ArgumentKind::Number { width: 8 },
            ArgumentKind::Pointer { near: false }
        ]
    );
    let four = |table, flags| [number(5, 8), table, Slot::Ptr(0x30), flags];
    let bytes: Vec<u8> = [5u64, 0x10, 0x30, 0x40]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(
        sent(&whole, &four(Slot::Ptr(0x10), Slot::Ptr(0x40))),
        Ok(bytes)
    );
    assert_eq!(
        sent(&whole, &four(number(0x10, 8), Slot::Ptr(0x40))),
        Err(ArgumentPackingRefusal::Kind { slot: 1 })
    );
    assert_eq!(
        sent(&whole, &four(Slot::Ptr(0x10), Slot::Null)),
        Err(ArgumentPackingRefusal::Kind { slot: 3 })
    );
    assert_eq!(
        sent(&whole, &[number(5, 8), Slot::Ptr(0x30)]),
        Err(ArgumentPackingRefusal::Count {
            given: 2,
            declared: 3
        })
    );
}

/// **A `u64` has 8 bytes and a `bool` one byte that is 0 or 1**, from the table's line to the
/// launch's bytes. Refused: a struct in which either has another size or place, a flag of 2, a
/// 4-byte number for the `u64`, and the kinds `u8`, `i8`, `u16` and `i16`, so that no small number
/// is taken for a flag.
#[test]
fn a_u64_and_a_bool_have_their_sizes_and_their_rule() {
    const FLAGGED: &str = "field p 0 u64 p.size\nfield p 8 bool p.on\npad p 9 7\n";
    let rows = |table: &str| table_of(table.as_bytes(), b"p").expect("a table");
    let whole = |table: &str| {
        check_struct(&StructBytes {
            bytes: 16,
            spans: rows(table),
        })
    };
    let want = [
        row(0, 8, Holds::Number),
        row(8, 1, Holds::Flag),
        row(9, 7, Holds::Pad),
    ];
    assert_eq!(rows(FLAGGED), want);
    assert!(whole(FLAGGED));
    for (from, to) in [
        ("0 u64", "0 u32"),
        ("0 u64", "0 bool"),
        ("8 bool", "8 u64"),
        ("8 bool", "8 u32"),
        ("p 8 bool p.on\npad p 9 7", "p 8 bool p.on\npad p 12 4"),
        (
            "p 0 u64 p.size\nfield p 8 bool p.on\npad p 9 7",
            "p 0 i32 p.n\nfield p 4 u64 p.size\npad p 12 4",
        ),
    ] {
        assert!(FLAGGED.contains(from));
        assert!(!whole(&FLAGGED.replacen(from, to, 1)), "{from} -> {to}");
    }
    let flagged = by_value(&rows(FLAGGED), 16);
    let slots = |on| [number(0x8877_6655_4433_2211, 8), number(on, 4)];
    for on in [0, 1] {
        let mut want = vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, on, 0];
        want.resize(16, 0);
        assert_eq!(sent(&flagged, &slots(on.into())), Ok(want));
    }
    assert_eq!(
        sent(&flagged, &slots(2)),
        Err(ArgumentPackingRefusal::Value { slot: 1 })
    );
    assert_eq!(
        sent(&flagged, &[number(1, 4), number(1, 4)]),
        Err(ArgumentPackingRefusal::Size { slot: 0 }),
        "4 bytes for a u64"
    );
    for word in ["u8", "i8", "u16", "i16"] {
        assert_eq!(
            table_of(FLAGGED.replacen("bool", word, 1).as_bytes(), b"p"),
            None,
            "{word}"
        );
    }
}

/// **A struct with a tensor map that nothing describes is refused at its launch.** The struct's
/// table gives only the place of the map's 128 bytes. The map's sizes come from the manifest
/// ([`crate::layout::maps::with_maps`]), which this test leaves out. A gap in the bytes is refused
/// with another reason. With the map described, the same struct is packed, and so is one whose map
/// the kernel does not read.
#[test]
fn a_struct_with_a_tensor_map_is_refused_for_its_map() {
    const MAPPED: &str = "field p 0 i64 p.n\npad p 8 56\nfield p 64 tmap p.map\n";
    let rows = |table: &str| table_of(table.as_bytes(), b"p").expect("a table");
    let slots = [number(5, 8), Slot::Ptr(0x4000)];
    let mut mapped = by_value(&rows(MAPPED), 192);
    assert!(check_struct(&mapped.fields), "each byte is in one run");
    assert!(
        mapped.maps.is_empty() && mapped.steps.is_empty(),
        "the maps are read now: this test goes"
    );
    assert_eq!(
        sent(&mapped, &slots),
        Err(ArgumentPackingRefusal::Maps { param: 0 })
    );
    let gap = by_value(&rows(&MAPPED.replacen("pad p 8 56", "pad p 8 48", 1)), 192);
    assert_eq!(
        sent(&gap, &slots),
        Err(ArgumentPackingRefusal::ByValue { param: 0 }),
        "a gap is another refusal"
    );
    mapped.steps = [2048, 32, 4096, 64].map(SizeExpr::Constant).to_vec();
    mapped.maps = vec![Map {
        elem: 9,
        dims: vec![0, 1],
        strides: vec![2],
        tile: vec![3, 1],
        swizzle: 3,
        l2: 3,
        fill: 0,
        written: false,
    }];
    let bytes = sent(&mapped, &slots).expect("the map was all that it lacked");
    assert_eq!(
        (bytes[0], &bytes[1..64], &bytes[64..]),
        (5, &[0; 63][..], &[7; 128][..])
    );
    let unread = by_value(&rows(&MAPPED.replacen("tmap", "tmap_unread", 1)), 192);
    assert!(
        sent(&unread, &slots[..1]).is_ok(),
        "a map that no code reads takes no argument"
    );
}

/// The reason for a pointer's line that lacks its last two words.
const NO_WORDS: &str = "a pointer without its multiple and its index word";
/// The reason for a field of kind `unread`.
const UNREAD: &str = "a field of kind unread";

/// The committed tables that the reader accepts, by the kernels' folder.
const READ: &[(&str, &[&str])] = &[
    (
        "h100/sm90-fa3",
        &[
            "fa3_combine_bf16_k128_s32",
            "fa3_combine_bf16_k128_s64",
            "fa3_fwd_hd128_bf16_paged_causal_g4",
            "fa3_fwd_hd128_bf16_paged_causal_m64",
            "fa3_fwd_hd128_bf16_paged_split_causal",
            "fa3_fwd_hd128_bf16_paged_split_causal_m64",
            "fa3_fwd_hd192_vd128_bf16_causal",
            "fa3_fwd_hd192_vd128_bf16_full",
            "fa3_fwd_hd256_bf16_paged_causal_g8",
            "fa3_fwd_hd256_bf16_paged_full_g8",
            "fa3_fwd_hd256_bf16_paged_split_causal",
            "fa3_fwd_hd256_bf16_paged_split_full",
            "fa3_fwd_hd64_vd512_bf16_paged_split_causal",
            "fa3_fwd_hd64_vd512_bf16_paged_split_full",
            "fa3_prepare_varlen_w1",
            "fa3_prepare_varlen_w16",
            "fa3_prepare_varlen_w2",
            "fa3_prepare_varlen_w32",
            "fa3_prepare_varlen_w4",
            "fa3_prepare_varlen_w8",
        ],
    ),
    (
        "h100/sm90-fi-gdn",
        &[
            "fi_gdn_prefill_rows_bf16",
            "fi_gdn_prefill_rows_bf16_h8_hv16",
        ],
    ),
    (
        "h100/sm90-fi-norm",
        &[
            "fi_cute_fused_add_rmsnorm_wb1_bf16_h2048",
            "fi_cute_rmsnorm_wb1_bf16_h2048",
        ],
    ),
    (
        "h100/sm90-flashmla",
        &[
            "flashmla_combine_bf16_s160",
            "flashmla_decode_bf16_d576",
            "flashmla_sched_meta",
        ],
    ),
    (
        "h100/sm90-fp8-head",
        &[
            "dgswab_n248320_k2048_b128x16_s8_c1",
            "dgswab_n248320_k2048_b128x24_s6_c1",
            "dgswab_n248320_k2048_b128x32_s8_c1",
        ],
    ),
    (
        "h100/sm90-fp8-linear",
        &[
            "dgswab_n1024_k2048_b128x16_s8_c1",
            "dgswab_n12288_k2048_b128x16_s8_c1",
            "dgswab_n12288_k2048_b128x24_s6_c1",
            "dgswab_n12288_k2048_b128x32_s8_c1",
            "dgswab_n2048_k2048_b128x16_s8_c1",
            "dgswab_n2048_k256_b128x16_s8_c1",
            "dgswab_n2048_k4096_b128x16_s8_c1",
            "dgswab_n2048_k512_b128x16_s8_c1",
            "dgswab_n4608_k2048_b128x16_s8_c1",
            "dgswab_n512_k2048_b128x16_s8_c1",
            "dgswab_n6144_k2048_b128x16_s8_c1",
            "dgswab_n9216_k2048_b128x16_s8_c1",
            "dgswab_n9216_k2048_b128x24_s6_c1",
            "dgswab_n9216_k2048_b128x32_s8_c1",
        ],
    ),
    (
        "h100/sm90-qwen",
        &[
            "gdn_mtp_post_conv_f32_vh2_silu_split1",
            "gdn_mtp_post_conv_f32_vh2_silu_split2",
            "gdn_mtp_post_conv_f32_vh2_silu_split4",
        ],
    ),
    ("h100/sm90-v4-flashmla", &["flashmla_v4_sparse_h64"]),
    (
        "h100/sm90-v4-flashmla-plan",
        &["flashmla_v4_sched_both", "flashmla_v4_sched_window"],
    ),
    ("h100/sm90-v4-flashmla-prompt", &["flashmla_v4_prompt_four"]),
    (
        "h100/sm90-v4-fp8",
        &[
            "dgswab_n1024_k4096_b128x16_s8_c1",
            "dgswab_n1536_k4096_b128x16_s8_c1",
            "dgswab_n4096_k2048_b128x16_s8_c1",
            "dgswab_n4096_k512_b128x16_s8_c1",
            "dgswab_n8192_k1024_b128x16_s8_c1",
        ],
    ),
    (
        "h100/sm90-v4-fp8-drafter",
        &["dgswab_n4096_k12288_b128x16_s8_c1"],
    ),
    (
        "h100/sm90-v4-query",
        &[
            "v4_index_query_h64_d128_c1_f32",
            "v4_index_query_h64_d128_c4_f32",
        ],
    ),
    (
        "h100/sm90-vllm034-moe",
        &[
            "vllm034_topk_softmax_bf16_e256",
            "vllm034_topk_softmax_bf16_e64",
            "vllm034_topk_softmax_f32_e64",
        ],
    ),
    (
        "h100/sm90-vllm034-topk",
        &[
            "topk_cs2_k512_f32",
            "topk_cs4_k512_f32",
            "topk_cs8_k512_f32",
        ],
    ),
];

/// The committed tables that the reader refuses, each with every reason. An entry goes to [`READ`]
/// once its table has what is missing. A table that the reader accepts must never move here.
const REFUSED: &[(&str, &[&str], &[&str])] =
    &[("mi210/gfx90a", &[NO_WORDS], &["car_1stage_bf16_w2"])];

/// The text of every committed table, by its name, such as `h100/sm90-fa3/<entry>`.
fn kept() -> BTreeMap<String, String> {
    let crate_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut out = BTreeMap::new();
    for (device, kernels) in [
        ("h100", "../../kernels/h100/kernels"),
        ("mi210", "../../kernels/mi210/kernels"),
    ] {
        for folder in std::fs::read_dir(crate_dir.join(kernels))
            .expect("the kernels")
            .map(|e| e.expect("an entry"))
        {
            let Ok(files) = std::fs::read_dir(folder.path().join("structs")) else {
                continue;
            };
            for path in files.map(|e| e.expect("an entry").path()) {
                if path.extension().is_some_and(|x| x == "fields") {
                    let (of, entry) = (folder.file_name(), path.file_stem().expect("a name"));
                    let name = format!(
                        "{device}/{}/{}",
                        of.to_string_lossy(),
                        entry.to_string_lossy()
                    );
                    out.insert(name, std::fs::read_to_string(&path).expect("a table"));
                }
            }
        }
    }
    out
}

/// Why the reader refuses `table`: the reason for each refused line, without repeats; empty for a
/// table that it accepts. A line gets the reason [`NO_WORDS`] or [`UNREAD`] only if fixing that
/// alone makes it readable; for any other refused line, the reason quotes the line.
fn reasons(table: &str) -> Vec<String> {
    let refused = table
        .lines()
        .filter(|l| table_of(l.as_bytes(), b"none").is_none());
    let mut out: Vec<String> = refused
        .map(|l| {
            let cured = |line: String| table_of(line.as_bytes(), b"none").is_some();
            match l.split(' ').nth(3) {
                Some("ptr") if cured(format!("{l} 1 index64")) => NO_WORDS.into(),
                Some("unread") if cured(l.replacen(" unread ", " i64 ", 1)) => UNREAD.into(),
                _ => format!("the line `{l}`"),
            }
        })
        .collect();
    out.sort();
    out.dedup();
    assert_eq!(
        out.is_empty(),
        table_of(table.as_bytes(), b"none").is_some(),
        "a table is read when each line is"
    );
    out
}

/// The differences between the two lists and the tables `found`, one message for each.
fn off_the_lists(found: &BTreeMap<String, String>) -> Vec<String> {
    let mut listed: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let refused = REFUSED
        .iter()
        .map(|(folder, why, entries)| (*folder, *why, *entries));
    for (folder, why, entries) in READ
        .iter()
        .map(|(folder, entries)| (*folder, &[][..], *entries))
        .chain(refused)
    {
        for entry in entries {
            let mut why: Vec<String> = why.iter().map(|w| (*w).into()).collect();
            why.sort();
            assert!(
                listed.insert(format!("{folder}/{entry}"), why).is_none(),
                "{folder}/{entry} stands twice"
            );
        }
    }
    let mut out: Vec<String> = listed
        .keys()
        .filter(|n| !found.contains_key(*n))
        .map(|n| format!("{n}: listed, and no such table"))
        .collect();
    for (name, table) in found {
        let now = reasons(table);
        match listed.get(name) {
            None => out.push(format!("{name}: on no list")),
            Some(why) if *why != now => {
                out.push(format!("{name}: refused for {now:?}, listed with {why:?}"))
            }
            Some(_) => {}
        }
    }
    out
}

/// **Each committed table is accepted, or is refused for exactly the reasons that [`REFUSED`]
/// gives**, and the two lists together name every committed table and no other.
#[test]
fn every_kept_table_is_on_its_list() {
    assert_eq!(off_the_lists(&kept()), Vec::<String>::new());
}

/// Each change to the tables is reported once, under the changed table's name: an accepted table
/// loses the last two words of a pointer, or gains a field of kind `unread` or a malformed line; a
/// refused table becomes complete; a table is removed; a table is added.
#[test]
fn a_table_that_leaves_its_list_is_seen() {
    let kept = kept();
    let read = "h100/sm90-fa3/fa3_fwd_hd128_bf16_paged_causal_m64";
    let refused = "mi210/gfx90a/car_1stage_bf16_w2";
    let pointer = kept[read]
        .lines()
        .find(|l| l.contains(" ptr "))
        .expect("a pointer");
    let short = pointer.rsplitn(3, ' ').last().expect("five words");
    let said: String = kept[refused]
        .lines()
        .map(|l| {
            if l.contains(" ptr ") {
                format!("{l} 1 index64\n")
            } else {
                format!("{l}\n")
            }
        })
        .collect();
    let more = |line: &str| Some(format!("{}{line}\n", kept[read]));
    let new = "h100/sm90-qwen/new";
    let planted = [
        (
            read,
            Some(kept[read].replacen(pointer, short, 1)),
            format!("refused for {:?}", [NO_WORDS]),
        ),
        (
            read,
            more("field q 0 unread q"),
            format!("refused for {:?}", [UNREAD]),
        ),
        (
            read,
            more("field q 0 i16 q"),
            "refused for [\"the line `field q 0 i16 q`\"]".into(),
        ),
        (
            read,
            more("field q x ptr q"),
            "refused for [\"the line `field q x ptr q`\"]".into(),
        ),
        (refused, Some(said), "refused for []".into()),
        (refused, None, "listed, and no such table".into()),
        (new, Some("field q 0 bool q\n".into()), "on no list".into()),
    ];
    for (name, table, why) in planted {
        let mut found = kept.clone();
        match table {
            Some(t) => found.insert(name.into(), t),
            None => found.remove(name),
        };
        let seen = off_the_lists(&found);
        assert!(
            seen.len() == 1 && seen[0].starts_with(&format!("{name}: {why}")),
            "wanted {name}: {why}\nseen {seen:#?}"
        );
    }
}

/// **Each `bool` field of a committed table takes 0 and 1 and refuses 2.** Missing pointer words
/// are filled in, and tensor maps are marked as unread, so that every flag is reached.
#[test]
fn each_flag_of_the_kept_tables_refuses_a_2() {
    let mut flags = BTreeMap::new();
    for (path, text) in kept() {
        let said: Vec<String> = text
            .lines()
            .map(|l| match l.split(' ').collect::<Vec<_>>()[..] {
                ["field", _, _, "ptr", _] => format!("{l} 1 index64"),
                ["field", _, _, "tmap", _] => l.replacen(" tmap ", " tmap_unread ", 1),
                _ => l.to_string(),
            })
            .collect();
        let said = said.join("\n") + "\n";
        for line in said.lines().filter(|l| l.split(' ').nth(3) == Some("bool")) {
            let words: Vec<&str> = line.split(' ').collect();
            let rows =
                table_of(said.as_bytes(), words[1].as_bytes()).unwrap_or_else(|| panic!("{path}"));
            let last = rows.last().expect("a run");
            let whole = by_value(&rows, (last.at + last.bytes) as usize);
            let runs: Vec<ByteRun> = rows.iter().copied().filter(|r| takes_one(r.run)).collect();
            let at = runs
                .iter()
                .position(|r| r.at.to_string() == words[2])
                .expect("the flag's run");
            let slots = |on: u64| -> Vec<Slot> {
                let one = |(i, r): (usize, &ByteRun)| match r.run {
                    Holds::Flag => number(if i == at { on } else { 0 }, 4),
                    Holds::Pointer { .. } => Slot::Null,
                    _ => number(0, r.bytes as u8),
                };
                runs.iter().enumerate().map(one).collect()
            };
            for on in [0, 1] {
                let bytes = sent(&whole, &slots(on))
                    .unwrap_or_else(|e| panic!("{path}, {}: {e:?}", words[4]));
                assert_eq!(
                    bytes[runs[at].at as usize], on as u8,
                    "{path}, {}",
                    words[4]
                );
            }
            assert_eq!(
                sent(&whole, &slots(2)),
                Err(ArgumentPackingRefusal::Value { slot: at }),
                "{path}, {}",
                words[4]
            );
            *flags
                .entry(words[4].rsplit('.').next().expect("a name").to_string())
                .or_insert(0) += 1;
        }
    }
    let all = [
        ("enable_split_kv", 1),
        ("is_causal", 1),
        ("is_rotary_interleaved", 12),
        ("pack_gqa", 2),
    ];
    assert_eq!(
        flags,
        all.map(|(name, n)| (name.to_string(), n)).into(),
        "a table lost a flag, or a new one came"
    );
}

/// **For every struct of every committed table, the words of its launch key parse back into its
/// runs**, and two structs have the same words exactly when they are equal. Missing pointer words
/// are filled in, and lines of kind `unread` are left out.
#[test]
fn the_keys_words_tell_the_runs_of_the_kept_tables_apart() {
    let mut seen: Vec<(ByValue, LaunchKey)> = Vec::new();
    let mut structs = 0;
    for (path, text) in kept() {
        let said: String = text
            .lines()
            .filter(|l| l.split(' ').nth(3) != Some("unread"))
            .map(|l| match l.split(' ').collect::<Vec<_>>()[..] {
                ["field", _, _, "ptr", _] => format!("{l} 1 index64\n"),
                _ => format!("{l}\n"),
            })
            .collect();
        let mut names: Vec<&str> = said
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .filter_map(|l| l.split(' ').nth(1))
            .collect();
        names.dedup();
        assert!(!names.is_empty(), "{path}: no struct");
        for name in names {
            let rows = table_of(said.as_bytes(), name.as_bytes())
                .unwrap_or_else(|| panic!("{path} {name}"));
            let bytes = rows.last().map(|x| x.at + x.bytes).expect("a run");
            let b = by_value(&rows, bytes as usize);
            let code = KernelCode {
                symbol: "k".into(),
                smem: 0,
                cluster: [1; 3],
                attrs: vec![],
                tma: vec![b.clone()],
            };
            let key = kernel_code_key(&code);
            assert_eq!(
                parse(&key),
                Ok(SimtLaunch::KernelCode(code)),
                "{path} {name}"
            );
            for (other, words) in &seen {
                assert_eq!(*other == b, *words == key, "{path} {name}");
            }
            structs += 1;
            if !seen.iter().any(|(other, _)| *other == b) {
                seen.push((b, key));
            }
        }
    }
    println!("{structs} structs, {} of them different", seen.len());
    let runs = || {
        seen.iter()
            .flat_map(|(b, _)| &b.fields.spans)
            .map(|r| r.run)
    };
    assert!(runs().any(|r| matches!(
        r,
        Holds::Pointer {
            near: true,
            multiple: 2..
        }
    )));
    assert!(runs().any(|r| matches!(r, Holds::Pointer { near: false, .. })));
}

/// **Every committed table that the reader accepts covers each byte of its structs exactly once**,
/// by [`check_struct`], the check that the server uses.
#[test]
fn the_kept_tables_cover_their_structs() {
    for (path, text) in kept().iter().filter(|(_, text)| reasons(text).is_empty()) {
        let lines = text
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let mut names: Vec<&str> = lines.filter_map(|l| l.split(' ').nth(1)).collect();
        names.dedup();
        assert!(!names.is_empty(), "{path}: no struct");
        for name in names {
            let rows = table_of(text.as_bytes(), name.as_bytes())
                .unwrap_or_else(|| panic!("{path} {name}"));
            let bytes = rows.last().map(|x| x.at + x.bytes).expect("a run");
            assert!(
                check_struct(&StructBytes { bytes, spans: rows }),
                "{path} {name}"
            );
        }
    }
}
