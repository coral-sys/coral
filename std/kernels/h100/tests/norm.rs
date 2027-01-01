//! Qwen3.6's norms, which Llama's catalog lacks: what each kernel gets, written by hand from its
//! manifest and its source.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::binaries::code;
use coral_kernel_h100::contracts::rows::norm_plus_one::{add_norm_plus_one, norm_plus_one};
use coral_kernel_h100::contracts::rows::norm_rounded::add_norm_rounded;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

/// An argument: a buffer from its start by its number, or a constant.
fn said(arg: &ArgWire) -> (&'static str, i64) {
    let fixed = |a: &AffineWire| {
        a.linear.terms.is_empty() && a.linear.stride_terms.is_empty() && a.words.is_empty()
    };
    match arg {
        ArgWire::Ptr { buffer, offset } if fixed(offset) && offset.linear.constant == 0 => {
            ("buffer", buffer.0 as i64)
        }
        ArgWire::Scalar { value, width: 4 } if fixed(value) => ("4 bytes", value.linear.constant),
        ArgWire::Scalar { value, width: 8 } if fixed(value) => ("8 bytes", value.linear.constant),
        other => panic!("{other:?}"),
    }
}

/// What a contract gives at `$rows` rows, as text: its grid and block, each slot of its build with
/// what it is given, and each output with its formula. Each contract has a row type of its own, so
/// what a row gives is read off here.
macro_rules! told {
    ($contract:ident, $build:expr, $rows:expr) => {{
        let variant = $contract::variant(0, ParamIxWire(0), $rows).expect("the contract's one row");
        let ops: Vec<_> = variant
            .ops()
            .expect("its operations")
            .into_iter()
            .map(|o| (o.1, o.2))
            .collect();
        let names: Vec<_> = variant
            .buffers()
            .expect("its buffers")
            .iter()
            .map(|b| (b.0 .0, b.1))
            .collect();
        told(
            &variant.contract().expect("a contract"),
            $build,
            &ops,
            &names,
        )
    }};
}

fn told(
    contract: &ContractWire,
    build: &Binary,
    ops: &[(&str, Vec<Option<u64>>)],
    names: &[(u64, &str)],
) -> Vec<String> {
    let [event] = &contract.events[..] else {
        panic!("one event")
    };
    let [launch] = &event.launches[..] else {
        panic!("one launch")
    };
    let name = |b: u64| {
        names
            .iter()
            .find(|n| n.0 == b)
            .expect("a buffer of the contract")
            .1
    };
    let of_view = |v: &ViewWire| {
        // Codes and the scales that they are multiplied by are one value.
        v.cells
            .iter()
            .map(|cell| name(cell.buffer.0))
            .collect::<Vec<_>>()
            .join(" by ")
    };
    // The nodes read inputs and nodes before them.
    let mut nodes: Vec<String> = vec![];
    let value = |of: &OperandWire, nodes: &[String]| match of {
        OperandWire::Input(n) => of_view(&contract.inputs[*n as usize].view),
        OperandWire::Body(n) => nodes[*n as usize].clone(),
        OperandWire::Carry { .. } | OperandWire::Extended { .. } => panic!("{of:?}"),
    };
    for node in &contract.body {
        let (op, words) = &ops[node.op as usize];
        let words: Vec<_> = words
            .iter()
            .map(|w| w.map_or("any".into(), |w| w.to_string()))
            .collect();
        let args: Vec<_> = node.args.iter().map(|a| value(a, &nodes)).collect();
        nodes.push(format!("{op}[{}]({})", words.join(" "), args.join(", ")));
    }
    let fixed = |all: &[AffineWire]| all.iter().map(|n| n.linear.constant).collect::<Vec<_>>();
    let mut out = vec![format!(
        "{:?} blocks of {:?}",
        fixed(&launch.grid),
        fixed(&launch.block)
    )];
    assert_eq!(launch.args.len(), build.params.len());
    out.extend(
        launch
            .args
            .iter()
            .zip(build.params)
            .map(|(arg, slot)| match said(arg) {
                ("buffer", b) => format!("{} {}", slot.name, name(b as u64)),
                (width, n) => format!("{} {n} in {width}", slot.name),
            }),
    );
    let mut outputs: Vec<_> = contract
        .outputs
        .iter()
        .map(|o| format!("{} = {}", of_view(&o.view), value(&o.source, &nodes)))
        .collect();
    outputs.sort();
    out.extend(outputs);
    out
}

/// Qwen3.6's norms: 2,048 values a row, an epsilon of 1e-6 and 1 more than the stored weight; four
/// rows a block. That a build is of this width and adds this 1 is asked by rustc.
#[test]
fn the_norms_by_one_more_than_the_weight_get_what_their_source_reads() {
    let eps = format!("eps {} in 4 bytes", 1e-6f32.to_bits());
    for (rows, blocks) in [(1, 1), (4, 1), (5, 2), (32, 8), (2047, 512), (2048, 512)] {
        let (grid, m) = (
            format!("[{blocks}, 1, 1] blocks of [128, 1, 1]"),
            format!("M {rows} in 8 bytes"),
        );
        let normed = |of: &str| format!("coral/rms-norm-plus-one[1 2048 1 1000000 0]({of}, w)");
        let plain = told!(norm_plus_one, &code::FI_CUTE_RMSNORM_WB1_BF16_H2048, rows);
        let y = format!("y = {}", normed("x"));
        assert_eq!(
            plain,
            [&grid[..], "mX.ptr x", "mW.ptr w", "mY.ptr y", &m, &eps, &y]
        );

        let fused = told!(
            add_norm_plus_one,
            &code::FI_CUTE_FUSED_ADD_RMSNORM_WB1_BF16_H2048,
            rows
        );
        let sum = "coral/add[2048 2 0](a, b)";
        let (a, b) = (format!("a = {}", normed(sum)), format!("b = {sum}"));
        assert_eq!(
            fused,
            [
                &grid[..],
                "mX.ptr a",
                "mR.ptr b",
                "mW.ptr w",
                &m,
                &eps,
                &a,
                &b
            ]
        );
    }
}

/// The norm with its rounding: the two launches' arguments in one, the scales group by group, each
/// group's filled up to a multiple of four rows. The rounding is that of the norm which is stored.
#[test]
fn the_norm_and_its_rounding_get_what_their_source_reads() {
    let eps = format!("eps {} in 4 bytes", 1e-6f32.to_bits());
    for (rows, padded) in [(1, 4), (4, 4), (5, 8), (32, 32), (2047, 2048), (8192, 8192)] {
        let got = told!(add_norm_rounded, &code::ADD_RMSNORM_FP8_BF16_H2048, rows);
        let sum = "coral/add[2048 2 0](a, b)";
        let normed = format!("coral/rms-norm-plus-one[1 2048 1 1000000 0]({sum}, w)");
        let want = [
            format!("[{rows}, 1, 1] blocks of [256, 1, 1]"),
            "x a".into(),
            "residual b".into(),
            "w w".into(),
            "codes codes".into(),
            "scales scales".into(),
            format!("step_g {padded} in 8 bytes"),
            "step_m 1 in 8 bytes".into(),
            eps.clone(),
            format!("a = {normed}"),
            format!("b = {sum}"),
            format!("codes by scales = coral/quant-fp8-e4m3[1 2048 128 0]({normed})"),
        ];
        assert_eq!(got, want);
    }
}
