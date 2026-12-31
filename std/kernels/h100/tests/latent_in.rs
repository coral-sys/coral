//! What a step of latent attention does before it attends, as one launch of this project
//! (`latent_in.cu`): the launch, what it makes, the cell where it leaves it, and that it writes
//! nothing into the row that it reads the latent and the key of.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
#[path = "hand/given.rs"]
mod given;
mod hand;

use coral_kernel_h100::contracts::paged::latent_in::{latent_in, latent_in_apart};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;
use given::{given, offset, Given};
use hand::*;

/// Bytes of a page of 16 cells with 576 numbers of 2 bytes.
const PAGE: i64 = 16 * 576 * 2;

fn of(rows: usize) -> Given {
    given!(
        latent_in,
        0,
        rows,
        ParamIxWire(1),
        32,
        ParamIxWire(2),
        9,
        ParamIxWire(3)
    )
    .expect("a contract")
}

#[test]
fn one_launch_norms_turns_and_stores() {
    for rows in [1usize, 24, 128, 8192, 16384] {
        let of = given!(
            latent_in,
            0,
            rows,
            ParamIxWire(1),
            rows.min(32),
            ParamIxWire(2),
            9,
            ParamIxWire(3)
        );
        let of = of.expect("a contract");
        let launch = format!(
            "ds_latent_in [{rows}, 1, 1] after []: q=q kv=kv w=w inv_freq=freq pos=pos cache=pool slot=slots rope_gain={} heads=16 q_stride=3072 kv_stride=576 cells=16 page_stride=9216 \
             cell_stride=576",
            1f32.to_bits()
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(
            of.touches(0),
            [
                vec!["freq", "kv", "pos", "q", "slots", "w"],
                vec!["pool", "q"]
            ]
        );
        let angle = |f: &str| format!("coral/turn-{f}[1 32 1](pos, freq)");
        let turned = |x: &str, heads: i64| {
            format!(
                "coral/rotate-pairs[1 {heads} 64 0]({x}, {}, {})",
                angle("cos"),
                angle("sin")
            )
        };
        assert_eq!(
            of.values(),
            [
                "pool = coral/rms-norm[1 512 1 1000000 0](coral/slice[1 576 0 512](kv), w)"
                    .to_string(),
                format!("pool = {}", turned("coral/slice[1 576 512 64](kv)", 1)),
                format!(
                    "q = coral/concat[16 128 64](coral/slice[16 192 0 128](q), {})",
                    turned("coral/slice[16 192 128 64](q)", 16)
                ),
            ]
        );
    }
}

/// The launch behind one product: the queries, the latent and the key are read out of one row of
/// 3,648 numbers, 2 bytes each, and nothing is written there; the queries go to rows of 3,072.
#[test]
fn the_joined_row_is_read_alone() {
    for rows in [1usize, 24, 512] {
        let of = given!(
            latent_in_apart,
            0,
            rows,
            ParamIxWire(1),
            rows.min(32),
            ParamIxWire(2),
            9,
            ParamIxWire(3)
        );
        let of = of.expect("a contract");
        let launch = format!(
            "ds_latent_in_apart [{rows}, 1, 1] after []: q_in=came q=q kv=kv w=w inv_freq=freq pos=pos cache=pool slot=slots rope_gain={} heads=16 q_in_stride=3648 q_stride=3072 \
             kv_stride=3648 cells=16 page_stride=9216 cell_stride=576",
            1f32.to_bits()
        );
        assert_eq!(of.launches(), [launch]);
        assert_eq!(
            of.touches(0),
            [
                vec!["came", "freq", "kv", "pos", "slots", "w"],
                vec!["pool", "q"]
            ]
        );
        let values = of.values();
        assert_eq!(values.len(), 3);
        assert!(
            values[2].starts_with(
                "q = coral/concat[16 128 64](coral/slice[16 192 0 128](came), coral/rotate-pairs[1 16 64 0](coral/slice[16 192 128 64](came), "
            ),
            "{values:?}"
        );
        // Of row 1 and of number 5: how far each buffer goes on.
        for (name, row) in [("came", 3648), ("kv", 3648)] {
            let view = of
                .contract
                .inputs
                .iter()
                .map(|p| &p.view)
                .find(|v| of.name(v.cells[0].buffer.0) == name)
                .expect("an input");
            assert_eq!(offset(&view.cells[0].offset, &[1, 0, 5]), 2 * (row + 5));
        }
        let queries = of
            .contract
            .outputs
            .iter()
            .map(|o| &o.view)
            .find(|v| of.name(v.cells[0].buffer.0) == "q")
            .expect("the queries");
        assert_eq!(offset(&queries.cells[0].offset, &[1, 0, 5]), 2 * (3072 + 5));
    }
}

/// Cell `i` of page `p`: the latent's number `e` at `576 i + e`, the key's at `576 i + 512 + e`,
/// which is where the attention reads them.
#[test]
fn a_cell_has_the_latent_and_then_the_key() {
    let of = of(24);
    let views: Vec<_> = of
        .contract
        .outputs
        .iter()
        .map(|o| &o.view)
        .filter(|v| of.name(v.cells[0].buffer.0) == "pool")
        .collect();
    let [latent, key] = [512, 64].map(|len| {
        views
            .iter()
            .find(|v| v.bounds[2].constant == len)
            .expect("a stored value")
    });
    let byte = |v: &ViewWire, e: i64, p: i64, i: i64| offset(&v.cells[0].offset, &[0, 0, e, p, i]);
    for (p, i) in [(0, 0), (0, 15), (3, 1), (8, 15)] {
        for e in [0, 511] {
            assert_eq!(byte(latent, e, p, i), PAGE * p + 2 * (576 * i + e));
        }
        for e in [0, 63] {
            assert_eq!(byte(key, e, p, i), PAGE * p + 2 * (576 * i + 512 + e));
        }
    }
}

/// Planted, one at a time: a page of other cells, another page stride, the row's stride of the
/// queries for the key's, the gain left out, a head too few, the slots for the positions.
#[test]
fn a_launch_changed_in_one_place_is_named() {
    let good = of(8);
    let faults: [(&str, ArgWire); 6] = [
        ("cells", int(64)),
        ("page_stride", int(PAGE)),
        ("kv_stride", int(3072)),
        ("rope_gain", int(0)),
        ("heads", int(15)),
        ("pos", pointer(good.buffer("slots"), 0)),
    ];
    for (name, arg) in faults {
        let mut bad = good.clone();
        let at = bad.builds[0]
            .params
            .iter()
            .position(|p| p.name == name)
            .expect("a slot of the build");
        bad.contract.events[0].launches[0].args[at] = arg;
        assert_ne!(bad.launches(), good.launches(), "{name}");
    }
}
