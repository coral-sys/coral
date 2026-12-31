//! What the attributes write, read by builders that only say how they were called. The builders
//! stand here, under the name that the attributes write; the texts are kv_write, kv_store and the
//! two parts of facts below it, word for word, and small ones that part the forms.
#![forbid(unsafe_code)]
#![allow(
    non_snake_case,
    non_upper_case_globals,
    missing_docs,
    dead_code,
    reason = "builders and constants as a contract names them"
)]

extern crate self as coral_plan_contract_builders;

mod said;
mod texts;

pub use said::*;

/// Every sign, and which binds more tightly.
#[coral_kernel_contract_forms::part]
pub fn signs<const W: usize, n: Live<ROWS>>(x: In![i32; n]) {
    let twice = |a, b| x[a] + b;
    facts![
        1 + 2 * 3 <= W - 1 - 2,
        8 / 2 % 3 == (1 + 2) * 3,
        0 <= n && n < W && 1 == 1 ==> n < x[n + 1],
        -1 < -(n + 2),
        forall |t < n, r < W - 1| t < r ==> x[t] <= twice(r, t),
        distinct |t < n| 0 <= x[t] ==> x[t],
        apart(|t < n| x[t], |i < W, _ < 1| i < n ==> W * i),
    ];
}

fn kv_write(row: usize) -> texts::kv_write::Variant {
    let n = ParamIxWire;
    let made = texts::kv_write::variant(row, n(4), 512, n(5), 64, n(6), 1000, n(7));
    made.unwrap_or_else(|why| unreachable!("{why}"))
}

#[test]
fn kv_write_whole() {
    let said = kv_write(0).said.clone().join("\n") + "\n";
    let wanted = include_str!("kv_write_0.txt");
    assert!(said == *wanted, "SAID\n{said}DIAS");
    assert_eq!(
        kv_write(0).asked,
        AskedSizes(vec![
            (4, Some(512)),
            (5, Some(64)),
            (6, Some(1000)),
            (7, None)
        ])
    );
}

static BUILDS: &[&Binary] = &[&VLLM_KV_WRITE_FLASH_BF16_B512];

#[test]
fn the_rows_and_the_lists() {
    let rows = (0..4)
        .map(kv_write)
        .map(|v| (v.HIDDEN, v.JOINED, v.on))
        .collect::<Vec<_>>();
    assert_eq!(
        rows,
        [
            (4096, false, "ONE_GPU"),
            (2048, true, "UNSERVED"),
            (4096, false, "TWO_GPU_HALF"),
            (2048, false, "UNSERVED")
        ]
    );
    assert_eq!(texts::kv_write::LAUNCHES, [BUILDS; 4]);
    let named = NamedBuilds {
        said: "VLLM_KV_WRITE_FLASH_BF16_B512",
        each: false,
        all: BUILDS,
    };
    let text = &texts::kv_write::TEXT;
    assert_eq!((text.name, text.builds), ("kv_write", &[named; 4][..]));
    assert_eq!(
        (text.declared)(3, &[512, 64, 1000]).map(|d| d.0),
        Some(kv_write(3).said.clone())
    );
    assert!((text.declared)(4, &[512, 64, 1000]).is_none());
}

#[test]
fn a_flag_picks_its_arm() {
    let stores: Vec<_> = kv_write(1)
        .said
        .clone()
        .into_iter()
        .filter(|s| s.starts_with("store") && s.contains("concat"))
        .collect();
    assert_eq!(stores.len(), 1);
    assert!(
        stores[0].contains("coral/concat [2, 64, (256 - 64)] of line"),
        "{stores:?}"
    );
}

#[test]
fn signs_bind_as_in_rust() {
    let said = signs(7, LiveCount("n"), Buf("x"), &mut Builder::default()).0;
    assert_eq!(
        said,
        [
            "all [] ((1 + (2 * 3)) <= ((7 - 1) - 2))",
            "all [] (((8 / 2) % 3) == ((1 + 2) * 3))",
            "all [] ((((0 <= n) && (n < 7)) && (1 == 1)) ==> (n < x[(n + 1)]))",
            "all [] ((-1) < (-(n + 2)))",
            "all [c0 < n, c1 < (7 - 1)] ((c0 < c1) ==> (x[c0] <= (x[c1] + c0)))",
            "distinct [c0 < n] ((0 <= x[c0]) ==> x[c0])",
            "apart [c0 < n] x[c0] | [c0 < 7, c1 < 1] ((c0 < n) ==> (7 * c0))",
        ]
    );
}
