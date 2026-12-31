//! The first norm's contract against its manifests, at every token row class of both Llama 3.1 8B
//! plans: one launch, one block a row, the argument words, three buffers of their own, each read or
//! written exactly over its binding. And the table's row of its build is what the manifest says.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use coral_kernel_mi210::binaries::code::IND_86034D73;
use coral_kernel_mi210::contracts::rows::norm::norm;
use coral_kernel_mi210::declared::table_digest_of;
use coral_plan_schema::binary::{BinaryCall, BinaryParamKind};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use common::recorded::{unlike, Given, Said};
use common::slots::{check_slots, manifest, manifest_slots, unlisted_pointers};

/// The plans' token row counts.
const ROWS: [u64; 17] = [
    1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048,
];

fn value_of<'a>(text: &'a str, key: &str) -> &'a str {
    text.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no {key} line"))
}

fn row(rows: u64) -> norm::Variant {
    norm::variant(0, ParamIxWire(0), rows as usize).expect("the contract's one row")
}

fn at_rows(rows: u64) -> ContractWire {
    row(rows).contract().expect("a contract")
}

/// A bound's value with the live-row parameter (`ParamIxWire(0)`) at `live`.
fn value(l: &LinearWire, live: u64) -> u64 {
    assert!(l.stride_terms.is_empty());
    let params: i64 = l
        .terms
        .iter()
        .map(|(c, v)| match v {
            VarWire::Param(p) if p.0 == 0 => c * live as i64,
            _ => panic!("only the live rows"),
        })
        .sum();
    (l.constant + params) as u64
}

/// The buffer of a view's one cell and the bytes `[lo, hi)` it can touch with `live` live rows.
fn span(v: &ViewWire, live: u64) -> (u64, u64, u64) {
    assert_eq!(v.cells.len(), 1);
    let c = &v.cells[0];
    assert!(c.offset.words.is_empty());
    let bounds: Vec<u64> = v.bounds.iter().map(|b| value(b, live)).collect();
    let mut hi = c.offset.linear.constant;
    for (coef, var) in &c.offset.linear.terms {
        let VarWire::Dim(d) = var else {
            panic!("only coordinates")
        };
        assert!(*coef >= 0);
        hi += coef * (bounds[*d as usize] as i64 - 1);
    }
    (
        c.buffer.0,
        c.offset.linear.constant as u64,
        hi as u64 + c.width,
    )
}

/// The table's row of the build against both manifests: its name, block, constants, and each
/// parameter's name and kind and whether its pointer is marked as one with 32-bit offsets.
#[test]
fn the_table_says_what_the_manifests_say() {
    let b = &IND_86034D73;
    assert_eq!(
        (b.call, b.tune.len(), b.structs.len()),
        (BinaryCall::Code, 0, 0)
    );
    let m = manifest(b.entry);
    let own = format!(
        "{}/kernels/gfx90a/own/norm_act/{}.manifest",
        env!("CARGO_MANIFEST_DIR"),
        b.entry
    );
    let bound = std::fs::read_to_string(&own).unwrap_or_else(|e| panic!("{own}: {e}"));
    for (text, block) in [(&m, "512".to_string()), (&bound, "512x1x1".to_string())] {
        assert_eq!(value_of(text, "entry"), b.entry);
        assert_eq!(value_of(text, "block"), block);
    }
    assert_eq!(value_of(&m, "code-sha256"), value_of(&bound, "code-sha256"));
    assert_eq!(b.block, [512, 1, 1]);
    let words = |key| {
        m.lines()
            .filter_map(move |l| l.strip_prefix(key))
            .map(|l| l.split(' ').collect::<Vec<_>>())
    };
    let consts: Vec<_> = words("const ")
        .map(|w| (w[0], w[1].parse::<usize>().expect("a number")))
        .collect();
    // Behind them what stands in the kernel's text, and the most rows, by its declaration
    // (`norm_act.family`).
    let said = [
        ("WIDTH", 4096),
        ("EPS_NUM", 1),
        ("EPS_DEN", 100_000),
        ("ROWS_MOST", 65_536),
    ];
    assert_eq!(b.consts, [consts, said.to_vec()].concat());
    let kind = |k| match k {
        BinaryParamKind::Ptr | BinaryParamKind::PtrTo(_) => "ptr",
        BinaryParamKind::NullPtr => "null",
        BinaryParamKind::I32 => "i32",
        other => panic!("this build has no parameter of kind {other:?}"),
    };
    let given: Vec<_> = b
        .params
        .iter()
        .map(|p| (p.name, kind(p.kind), p.range32))
        .collect();
    assert_eq!(
        given,
        words("param ")
            .map(|w| (w[0], w[1], w.contains(&"range32")))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        check_slots(&at_rows(4).events[0].launches[0].args, &manifest_slots(&m)),
        Ok(())
    );
}

#[test]
fn the_build_has_a_launch_digest() {
    assert!(table_digest_of(IND_86034D73.entry).is_some());
}

#[test]
fn the_launch_is_one_block_a_row_at_every_class() {
    for rows in ROWS {
        let k = at_rows(rows);
        assert_eq!(
            (k.events.len(), k.events[0].launches.len()),
            (1, 1),
            "{rows}: one launch"
        );
        assert_eq!(unlisted_pointers(&k.events[0]), Vec::new(), "{rows}");
        let l = &k.events[0].launches[0];
        assert_eq!(row(rows).entries(), Ok(vec![IND_86034D73.entry]), "{rows}");
        let sizes = row(rows).bytes().expect("sizes");
        let bytes = |b: BufferIxWire| {
            let of = sizes
                .iter()
                .find(|s| s.0 == b)
                .ok_or_else(|| format!("no buffer {b:?}"))?;
            Ok(of.1)
        };
        let whole = |buffer, rows: u64| Said::Buffer {
            buffer,
            from: 0,
            bytes: rows * 4096 * 2,
        };
        let number = |value| Said::Number { value, width: 4 };
        let words = vec![
            whole(0, rows),
            whole(1, 1),
            whole(2, rows),
            number(rows as i64),
            number(4096),
            Said::Null,
            Said::Null,
        ];
        let want = Given {
            grid: vec![rows as i64, 1, 1],
            block: vec![512, 1, 1],
            words,
        };
        let wrong = unlike(&IND_86034D73, l, &bytes, &want, |_, said, word| {
            said == *word
        });
        assert_eq!(wrong, Vec::<String>::new(), "{rows}");
    }
}

#[test]
fn three_buffers_are_read_or_written_over_their_bindings() {
    for rows in ROWS {
        let k = at_rows(rows);
        let event = &k.events[0];
        let spans = |vs: &[ViewWire], live| vs.iter().map(|v| span(v, live)).collect::<Vec<_>>();
        let over = |buffer, rows: u64| (buffer, 0, rows * 4096 * 2);
        for live in [1, rows] {
            // The event covers the class's rows, whatever the live count.
            assert_eq!(
                spans(&event.reads, live),
                [over(0, rows), over(1, 1)],
                "{rows}"
            );
            assert_eq!(spans(&event.writes, live), [over(2, rows)], "{rows}");
            // Ports and the output cover the live rows.
            let ports: Vec<_> = k.inputs.iter().map(|p| span(&p.view, live)).collect();
            assert_eq!(ports, [over(0, live), over(1, 1)], "{rows}");
            assert_eq!(
                k.outputs
                    .iter()
                    .map(|o| span(&o.view, live))
                    .collect::<Vec<_>>(),
                [over(2, live)],
                "{rows}"
            );
        }
        assert_eq!(value(&k.items.linear, rows), rows);
        assert_eq!(
            event.int_pre.len(),
            3,
            "{rows}: 0 <= N <= rows, and rows are no more than the kernel takes"
        );
    }
}
