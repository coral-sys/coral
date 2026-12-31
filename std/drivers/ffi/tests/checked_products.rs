//! The matrix products: honest admissions and calls, and each refusal by its name. What Verus
//! proves of every input is tried here on some, by plain cargo.
use coral_driver_ffi::checks::lt::{
    batch_span_bytes, null_algo, span_bytes, LibBatch, LibMatmul, LibMatrix, LibRun, LtPins,
    LtRefusal, LtRefused, LtRowAxis, LtTemplate, LtTemplateMat,
};
use std::cell::{Cell, RefCell};

/// A library that takes every product and wants `need` bytes.
fn yes(need: u64) -> impl Fn(LtTemplate, u64, [u64; 8]) -> Result<u64, ()> {
    move |_, _, _| Ok(need)
}

fn call() -> LibMatmul {
    let w = LibMatrix {
        dtype: 14,
        rows: 1408,
        cols: 2048,
        ld: 1408,
    };
    let x = LibMatrix {
        dtype: 14,
        rows: 1408,
        cols: 8,
        ld: 1408,
    };
    let y = LibMatrix {
        dtype: 14,
        rows: 2048,
        cols: 8,
        ld: 2048,
    };
    LibMatmul {
        compute: 68,
        scale: 0,
        trans_a: 1,
        trans_b: 0,
        beta: 0,
        mats: [w, x, y, y],
        addrs: [0x10_0000, 0x20_0000, 0x30_0000, 0x30_0000],
        batch: LibBatch::ONE,
        algo: [0; 8],
        workspace: 0,
        workspace_len: 0,
    }
}

/// **A template's call at `m` rows**: the row axis of each matrix takes `m`, the fixed ones keep
/// their shape, and the op, algorithm, addresses and workspace are the template's and the run's.
#[test]
fn call_at_fills_the_row_axis() {
    let fixed = LtTemplateMat {
        dtype: 14,
        rows: 1408,
        cols: 2048,
        ld: 1408,
        m_axis: LtRowAxis::Fixed,
    };
    let by_cols = LtTemplateMat {
        dtype: 14,
        rows: 1408,
        cols: 0,
        ld: 1408,
        m_axis: LtRowAxis::Cols,
    };
    let by_rows = LtTemplateMat {
        dtype: 0,
        rows: 0,
        cols: 2048,
        ld: 4096,
        m_axis: LtRowAxis::Rows,
    };
    let batch = LibBatch {
        count: 16,
        strides: [1, 2, 3, 4],
    };
    let mats = [fixed, by_cols, by_rows, by_rows];
    let t = LtTemplate {
        compute: 68,
        scale: 0,
        trans: [1, 0],
        beta: 1,
        mats,
        batch,
    };
    let run = LibRun {
        pick: 0,
        m: 8,
        addrs: [1, 2, 3, 4],
        workspace: 5,
        workspace_len: 6,
    };
    let a = t.admit((7, 8), &[9; 8], 6, yes(6)).expect("admitted");
    let c = a.call(&run).expect("in its bucket");
    assert_eq!(
        c.mats[0],
        LibMatrix {
            dtype: 14,
            rows: 1408,
            cols: 2048,
            ld: 1408
        }
    );
    assert_eq!(
        c.mats[1],
        LibMatrix {
            dtype: 14,
            rows: 1408,
            cols: 8,
            ld: 1408
        }
    );
    assert_eq!(
        c.mats[2],
        LibMatrix {
            dtype: 0,
            rows: 8,
            cols: 2048,
            ld: 4096
        }
    );
    assert_eq!(
        (c.compute, c.scale, c.trans_a, c.trans_b, c.beta),
        (68, 0, 1, 0, 1)
    );
    assert_eq!(
        (c.addrs, c.algo, c.workspace, c.workspace_len),
        ([1, 2, 3, 4], [9; 8], 5, 6)
    );
    assert_eq!(c.batch, batch, "the template's batch, at every row count");
}

/// A 16 x 16 bf16 product whose B, C and D take the row count as columns.
fn template() -> LtTemplate {
    let fixed = LtTemplateMat {
        dtype: 14,
        rows: 16,
        cols: 16,
        ld: 16,
        m_axis: LtRowAxis::Fixed,
    };
    let cols = LtTemplateMat {
        m_axis: LtRowAxis::Cols,
        ..fixed
    };
    LtTemplate {
        compute: 68,
        scale: 0,
        trans: [0, 0],
        beta: 0,
        mats: [fixed, cols, cols, cols],
        batch: LibBatch::ONE,
    }
}

/// One call at `m` rows handed `ws` bytes of workspace.
fn run(m: u64, ws: u64) -> LibRun {
    LibRun {
        pick: 0,
        m,
        addrs: [1, 2, 3, 4],
        workspace: if ws == 0 { 0 } else { 5 },
        workspace_len: ws,
    }
}

/// **Admission checks every row count of the bucket and keeps the largest workspace reported**; the
/// admitted call at `lo + 1` and at `hi` is the product at that row count with the admitted
/// algorithm.
#[test]
fn admission_checks_every_row_count_and_keeps_the_largest_workspace() {
    let seen = RefCell::new(Vec::new());
    let a = template()
        .admit(
            (4, 8),
            &[7; 8],
            4096,
            |t: LtTemplate, m, algo| -> Result<u64, ()> {
                assert_eq!(
                    (t, algo),
                    (template(), [7; 8]),
                    "the product itself is asked for"
                );
                seen.borrow_mut().push((m, t.mats_at(m)[1].cols));
                Ok(if m == 6 { 4096 } else { 1024 })
            },
        )
        .expect("admitted");
    assert_eq!(
        *seen.borrow(),
        [(5, 5), (6, 6), (7, 7), (8, 8)],
        "each m in (lo, hi]"
    );
    assert_eq!((a.rows(), *a.algo(), a.workspace()), ((4, 8), [7; 8], 4096));
    for m in [5, 8] {
        let c = a.call(&run(m, 4096)).expect("in its bucket");
        assert_eq!(
            (c.mats[1].cols, c.mats[3].cols, c.algo, c.workspace_len),
            (m, m, [7; 8], 4096)
        );
    }
}

/// **The admitted call and the admission refuse by name**: a row count outside `(lo, hi]` (lo,
/// hi + 1) and a workspace shorter than the library wants; an empty bucket, a beta above 1, the
/// library's refusal, an answer above the bound and a batch of none.
#[test]
fn an_admitted_call_outside_its_bucket_or_workspace_is_refused() {
    let a = template()
        .admit((4, 8), &[7; 8], 4096, yes(4096))
        .expect("admitted");
    assert_eq!(
        a.call(&run(4, 4096)).err(),
        Some(LtRefusal::Rows),
        "row count lo is outside (lo, hi]"
    );
    assert_eq!(
        a.call(&run(9, 4096)).err(),
        Some(LtRefusal::Rows),
        "row count hi + 1"
    );
    assert_eq!(
        a.call(&run(6, 4095)).err(),
        Some(LtRefusal::Workspace),
        "a short workspace"
    );
    assert!(
        a.call(&run(6, 8192)).is_ok(),
        "more workspace than reported is fine"
    );
    assert_eq!(
        template().admit((4, 4), &[7; 8], 4096, yes(0)).err(),
        Some(LtRefused::Own(LtRefusal::Rows)),
        "an empty bucket"
    );
    let beta2 = LtTemplate {
        beta: 2,
        ..template()
    };
    assert_eq!(
        beta2.admit((4, 8), &[7; 8], 4096, yes(0)).err(),
        Some(LtRefused::Own(LtRefusal::Beta)),
        "beta 2"
    );
    let refused = template().admit(
        (4, 8),
        &[7; 8],
        4096,
        |_: LtTemplate, _: u64, _: [u64; 8]| Err(801),
    );
    assert_eq!(
        refused.err(),
        Some(LtRefused::Library(801)),
        "the library's refusal"
    );
    assert_eq!(
        template().admit((4, 8), &[7; 8], 4095, yes(4096)).err(),
        Some(LtRefused::Own(LtRefusal::Workspace)),
        "a workspace above the bound"
    );
    let no_product = LtTemplate {
        batch: LibBatch {
            count: 0,
            strides: [0; 4],
        },
        ..template()
    };
    assert_eq!(
        no_product.admit((4, 8), &[7; 8], 4096, yes(0)).err(),
        Some(LtRefused::Own(LtRefusal::Batch)),
        "a batch of none"
    );
}

/// **A null (all-zero) algorithm is refused before any library check**, even by a library that
/// accepts everything. One nonzero word is not null, and an admitted pick is pinned and passes the
/// check of its call.
#[test]
fn null_algo_refused() {
    let checked = Cell::new(0);
    let r = template().admit(
        (4, 8),
        &[0; 8],
        4096,
        |_: LtTemplate, _: u64, _: [u64; 8]| -> Result<u64, ()> {
            checked.set(checked.get() + 1);
            Ok(0)
        },
    );
    assert_eq!(
        (r.err(), checked.get()),
        (Some(LtRefused::Own(LtRefusal::NullAlgorithm)), 0),
        "refused before the library"
    );
    assert!(null_algo(&[0; 8]) && !null_algo(&[0, 0, 0, 0, 0, 0, 0, 1]));
    let a = template()
        .admit((4, 8), &[7; 8], 4096, yes(0))
        .expect("admitted");
    let mut pins = LtPins::new();
    assert_eq!(pins.pin(&a), Ok(0));
    assert_eq!(
        pins.check(&run(6, 0), 0, &a),
        Ok(()),
        "the pinned pick for its own row"
    );
}

/// **With picks pinned at 0 and 1, a call is refused** when it names another index than its
/// token's, when the token's index was never pinned here, or when its algorithm is not the one
/// pinned there.
#[test]
fn unpinned_algo_refused() {
    let a0 = template()
        .admit((4, 8), &[7; 8], 4096, yes(0))
        .expect("admitted");
    let a1 = template()
        .admit((4, 8), &[8; 8], 4096, yes(0))
        .expect("admitted");
    let mut pins = LtPins::new();
    assert_eq!(
        (pins.pin(&a0), pins.pin(&a1)),
        (Ok(0), Ok(1)),
        "pinned in order"
    );
    let row = |pick: u32| LibRun { pick, ..run(6, 0) };
    let bad = Err(LtRefusal::Pick);
    assert_eq!(
        pins.check(&row(1), 0, &a0),
        bad,
        "row 1 runs pick 0's token"
    );
    assert_eq!(pins.check(&row(2), 2, &a0), bad, "an index never pinned");
    assert_eq!(
        pins.check(&row(1), 1, &a0),
        bad,
        "index 1 with another algorithm than pinned there"
    );
    assert_eq!(pins.check(&row(0), 0, &a0), Ok(()));
    assert_eq!(pins.check(&row(1), 1, &a1), Ok(()));
}

/// Negative controls, one per refused field; the admitted call passes.
#[test]
fn check_refuses_each_field() {
    assert!(call().check().is_ok());
    assert_eq!(call().scalars(), (1.0, 0.0));
    let refused: [fn(&mut LibMatmul); 13] = [
        |c| c.scale = 14,
        |c| c.beta = 2,
        |c| c.addrs[2] = 0,
        |c| c.workspace = 0x40_0000,
        |c| c.workspace_len = 256,
        |c| c.mats[0].dtype = 99,
        |c| c.mats[1].cols = 0,
        |c| c.mats[3].ld = 2047,
        |c| c.addrs[0] = u64::MAX - 8,
        |c| {
            c.batch = LibBatch {
                count: 0,
                strides: [0; 4],
            }
        },
        |c| {
            c.batch = LibBatch {
                count: 1,
                strides: [0, 0, 0, 64],
            }
        },
        |c| {
            c.batch = LibBatch {
                count: 1 << 31,
                strides: [1, 1, 1, 1],
            }
        },
        |c| {
            c.batch = LibBatch {
                count: 2,
                strides: [0, 0, 0, u64::MAX / 2],
            }
        },
    ];
    for (i, f) in refused.iter().enumerate() {
        let mut c = call();
        f(&mut c);
        assert!(c.check().is_err(), "case {i} must be refused");
    }
}

/// **A batch's span** is its last matrix's end:
/// `((count - 1) * stride + (cols - 1) * ld + rows) * elem`; a batch of one is [`span_bytes`]; no
/// matrix, or an overflow, is `None`. A batched call within the address space passes
/// [`LibMatmul::check`] (16 heads of a 128 x 512 bf16 matrix, 256 elements apart), one whose last D
/// matrix passes the top is refused.
#[test]
fn a_batch_spans_to_its_last_matrix() {
    let m = LibMatrix {
        dtype: 14,
        rows: 128,
        cols: 4,
        ld: 4096,
    };
    assert_eq!(batch_span_bytes(&m, 1, 999), span_bytes(&m));
    assert_eq!(
        batch_span_bytes(&m, 16, 256),
        Some((15 * 256 + 3 * 4096 + 128) * 2)
    );
    assert_eq!(batch_span_bytes(&m, 0, 256), None);
    assert_eq!(batch_span_bytes(&m, u64::MAX, u64::MAX), None);
    let mut c = call();
    c.batch = LibBatch {
        count: 16,
        strides: [1408 * 2048, 1408, 2048, 2048],
    };
    assert!(c.check().is_ok(), "a batch of 16 within the address space");
    c.addrs[3] = u64::MAX - 2048 * 8 * 2 - 16 * 2048;
    assert!(
        c.check().is_err(),
        "the last D matrix passes the top of the address space"
    );
}

/// **The question names the product's own beta**, and so do the scalars of its call: what was
/// admitted for beta 1 was asked for beta 1.
#[test]
fn the_library_is_asked_with_the_products_own_beta() {
    for (beta, scalars) in [(0, (1.0, 0.0)), (1, (1.0, 1.0))] {
        let product = LtTemplate { beta, ..template() };
        let asked = |t: LtTemplate, _: u64, _: [u64; 8]| -> Result<u64, (f32, f32)> {
            if t.scalars() == scalars {
                Ok(64)
            } else {
                Err(t.scalars())
            }
        };
        let a = product.admit((4, 8), &[7; 8], 64, asked).expect("admitted");
        let c = a.call(&run(5, 64)).expect("in its bucket");
        assert_eq!((c.beta, c.scalars()), (beta, scalars));
    }
}
