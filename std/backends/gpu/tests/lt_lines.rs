//! The BLASLt line reader on every committed library-call manifest
//! (`std/kernels/h100/kernels/cublaslt/manifests/` and
//! `std/kernels/mi210/kernels/hipblaslt/manifests/`): the verified parser's `family` spans read by
//! [`lt_family`] and its `rows` span by [`lt_rows`] give what an independent split of the same text
//! gives. Controls: each malformed line is refused at its own line.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]

use std::path::{Path, PathBuf};

use coral_backend_gpu::lt::lines::{lt_family, lt_rows, LtLineError};
use coral_backend_gpu::lt::{LtAxis, LtConfig, LtProblem, LtRows};
use coral_kernel_manifest::{family_spans, parse_manifest};

/// The library-call manifests of both targets.
fn manifests() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in [
        "../../kernels/h100/kernels/cublaslt/manifests",
        "../../kernels/mi210/kernels/hipblaslt/manifests",
    ] {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
        out.extend(
            std::fs::read_dir(&d)
                .unwrap_or_else(|e| panic!("{}: {e}", d.display()))
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "manifest")),
        );
    }
    out.sort();
    out
}

/// The reader's answer for manifest text `src`.
fn read(src: &str) -> (Result<(LtProblem, LtConfig), LtLineError>, Option<LtRows>) {
    let b = src.as_bytes();
    let m = parse_manifest(b).expect("the verified parser reads it");
    let spans = family_spans(&m, b).expect("spans inside the bytes");
    let rows = m.optional.rows.and_then(|r| lt_rows(b, r.start, r.end));
    (lt_family(b, &spans), rows)
}

/// The fields of the `family <key>` line of `src`, split on spaces, the key dropped.
fn fields<'a>(src: &'a str, key: &str) -> Vec<&'a str> {
    let line = src
        .lines()
        .find(|l| l.starts_with(&format!("family {key} ")))
        .expect(key);
    line.split(' ').skip(2).collect()
}

fn num(s: &str) -> u64 {
    s.parse().expect("number")
}

#[test]
fn every_library_manifest_reads_as_its_text_says() {
    let paths = manifests();
    assert!(
        paths.len() >= 800,
        "both targets' manifests: {}",
        paths.len()
    );
    for path in &paths {
        let at = path.display();
        let src = std::fs::read_to_string(path).expect("read");
        let (fam, rows) = read(&src);
        let (p, c) = fam.unwrap_or_else(|e| panic!("{at}: refused {e:?}"));
        let op = fields(&src, "lt-op");
        assert_eq!(
            [
                p.op.compute as u64,
                p.op.scale as u64,
                p.op.trans_a as u64,
                p.op.trans_b as u64,
                p.op.beta as u64
            ],
            [num(op[0]), num(op[1]), num(op[2]), num(op[3]), num(op[4])],
            "{at}: op"
        );
        assert_eq!(
            c.workspace_max,
            num(fields(&src, "lt-workspace-max")[0]),
            "{at}: workspace"
        );
        let hex = fields(&src, "lt-algo")[0];
        let bytes: Vec<u8> = c.algo.data.iter().flat_map(|w| w.to_le_bytes()).collect();
        let spelled: String = bytes.iter().map(|x| format!("{x:02x}")).collect();
        assert_eq!(
            spelled, hex,
            "{at}: algorithm bytes, word w little-endian at 8w"
        );
        for (m, name) in [(p.a, "a"), (p.b, "b"), (p.c, "c"), (p.d, "d")] {
            let l = src
                .lines()
                .find(|l| l.starts_with(&format!("family lt-matrix {name} ")))
                .expect(name);
            let f: Vec<&str> = l.split(' ').skip(3).collect();
            let axis = match f[4] {
                "fixed" => LtAxis::Fixed,
                "rows" => LtAxis::Rows,
                "cols" => LtAxis::Cols,
                other => panic!("{at}: axis {other}"),
            };
            assert_eq!(
                (m.dtype as u64, m.rows, m.cols, m.ld, m.m_axis),
                (num(f[0]), num(f[1]), num(f[2]), num(f[3]), axis)
            );
        }
        let bt = fields(&src, "lt-batch");
        assert_eq!(
            [
                p.batch.count as u64,
                p.batch.stride_a,
                p.batch.stride_b,
                p.batch.stride_c,
                p.batch.stride_d
            ],
            [num(bt[0]), num(bt[1]), num(bt[2]), num(bt[3]), num(bt[4])],
            "{at}: batch"
        );
        let r = src
            .lines()
            .find_map(|l| l.strip_prefix("rows "))
            .expect("rows line");
        let (lo, hi) = r.split_once(' ').expect("two numbers");
        assert_eq!(
            rows,
            Some(LtRows {
                lo: num(lo),
                hi: num(hi)
            }),
            "{at}: rows"
        );
    }
}

#[test]
fn each_malformed_line_is_refused_at_its_line() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../kernels/mi210/kernels/hipblaslt/manifests/lt_l31_tp1_down_m256_8c4e3458.manifest",
    );
    let good = std::fs::read_to_string(path).expect("read");
    assert!(
        read(&good).0.is_ok() && read(&good).1.is_some(),
        "the fixture reads"
    );
    let swap = |from: &str, to: &str| {
        assert!(good.contains(from), "{from}");
        good.replacen(from, to, 1)
    };
    let cases: Vec<(&str, String, LtLineError)> = vec![
        (
            "a missing line",
            swap("family lt-batch 1 0 0 0 0\n", ""),
            LtLineError::Count,
        ),
        (
            "an uppercase algorithm digit",
            swap("family lt-algo e5", "family lt-algo E5"),
            LtLineError::Family { line: 0 },
        ),
        (
            "a signed workspace",
            swap("lt-workspace-max 0", "lt-workspace-max +0"),
            LtLineError::Family { line: 1 },
        ),
        (
            "beta 2",
            swap("lt-op 2 0 112 111 0", "lt-op 2 0 112 111 2"),
            LtLineError::Family { line: 2 },
        ),
        (
            "an unknown axis",
            swap("4096 14336 fixed", "4096 14336 col"),
            LtLineError::Family { line: 3 },
        ),
        (
            "a matrix out of order",
            swap("lt-matrix b ", "lt-matrix c "),
            LtLineError::Family { line: 4 },
        ),
        (
            "a batch of none",
            swap("lt-batch 1 0 0 0 0", "lt-batch 0 0 0 0 0"),
            LtLineError::Family { line: 7 },
        ),
    ];
    for (what, src, want) in cases {
        assert_eq!(read(&src).0.err(), Some(want), "{what}");
    }
    assert_eq!(
        read(&swap("rows 128 256", "rows 256 256")).1,
        None,
        "an empty bucket"
    );
    assert_eq!(read(&swap("rows 128 256", "rows 128")).1, None, "one bound");
}

#[test]
fn a_span_outside_the_bytes_is_refused() {
    let b = b"rows 1 2";
    let n = b.len();
    assert_eq!(
        lt_rows(b, 5, n),
        Some(LtRows { lo: 1, hi: 2 }),
        "the span inside reads"
    );
    for (s, e) in [(5, n + 1), (6, 5), (n + 1, n + 1)] {
        assert_eq!(lt_rows(b, s, e), None, "rows {s}..{e}");
        let mut lines = [(0, n); 8];
        lines[7] = (s, e);
        assert_eq!(
            lt_family(b, &lines),
            Err(LtLineError::Span { line: 7 }),
            "family {s}..{e}"
        );
    }
}
