//! **Gemma 3 27B's small kernels on each of two GPUs**: what each contract says its kernel computes
//! and what its launch passes, held to the model's configuration and to the kernel's own source. A
//! contract that says something else compiles as well, so each such mistake is planted here and
//! named.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
mod common;

use common::build;
use common::recorded::{numbers, slots, Said};
use coral_kernel_mi210::contracts::rows::embed_auxiliary::embed_none_auxiliary;
use coral_kernel_mi210::contracts::rows::gated_gelu::gated_gelu;
use coral_kernel_mi210::contracts::rows::norm_generated::{
    norm_add_norm_add_norm_generated, norm_of_add_norm_generated,
};
use coral_kernel_mi210::contracts::rows::norm_plus_one::norm_plus_one;
use coral_kernel_mi210::contracts::rows::rotary_normed::rotary_normed_qk;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::ParamIxWire;

/// An operation of a contract: how it is done, its name, its words and its length.
type Listed = coral_plan_schema::declared::DeclaredOpText;

/// What a contract gives at one number of rows.
struct Small {
    contract: ContractWire,
    build: &'static Binary,
    ops: Vec<Listed>,
    /// Each buffer's number, name and bytes.
    buffers: Vec<(u64, &'static str, Option<u64>)>,
}

/// The contract at `$rows` rows. Each contract has a row type of its own, so what a row gives is
/// read off here.
macro_rules! small {
    ($contract:ident, $rows:expr) => {{
        let row = $contract::variant(0, ParamIxWire(0), $rows).expect("the contract's one row");
        let (names, bytes) = (
            row.buffers().expect("its buffers"),
            row.bytes().expect("their bytes"),
        );
        let of = |b| bytes.iter().find(|s| s.0 == b).expect("a buffer's bytes").1;
        Small {
            contract: row.contract().expect("a contract"),
            build: build(row.entries().expect("its build")[0]),
            ops: row.ops().expect("its operations"),
            buffers: names.iter().map(|b| (b.0 .0, b.1, of(b.0))).collect(),
        }
    }};
}

impl Small {
    fn name(&self, buffer: u64) -> &'static str {
        self.buffers
            .iter()
            .find(|b| b.0 == buffer)
            .expect("a buffer of the contract")
            .1
    }

    /// Where `view` stands for row `t`: its buffer, the first byte, and the bytes from a row to the
    /// next.
    fn place(&self, view: &ViewWire) -> String {
        let [cell] = &view.cells[..] else {
            panic!("{} cells", view.cells.len())
        };
        let at = &cell.offset;
        assert!(
            at.words.is_empty() && at.linear.stride_terms.is_empty(),
            "{at:?}"
        );
        let row: i64 = at
            .linear
            .terms
            .iter()
            .filter(|(_, v)| matches!(v, VarWire::Dim(0)))
            .map(|(k, _)| k)
            .sum();
        format!(
            "{} at {} + {row} t",
            self.name(cell.buffer.0),
            at.linear.constant
        )
    }

    /// `of`, an operation before what it is given.
    fn value(&self, of: &OperandWire, out: &mut Vec<String>) {
        match of {
            OperandWire::Input(n) => out.push(self.place(&self.contract.inputs[*n as usize].view)),
            OperandWire::Body(n) => {
                let node = &self.contract.body[*n as usize];
                let (_, name, words, _) = &self.ops[node.op as usize];
                let words = words
                    .iter()
                    .map(|w| w.map_or(" any".to_string(), |w| format!(" {w}")));
                out.push(format!("{name}{}", words.collect::<String>()));
                node.args.iter().for_each(|a| self.value(a, out));
            }
            OperandWire::Carry { .. } | OperandWire::Extended { .. } => panic!("{of:?}"),
        }
    }

    /// What is wrong with the launch and with the values: the launch takes `grid` blocks and passes
    /// `given`, slot by slot, and the outputs are `values`, the place of each and then its value.
    /// Each difference once.
    fn unlike(&self, grid: i64, given: &[(&str, String)], values: &[&str]) -> Vec<String> {
        let [event] = &self.contract.events[..] else {
            panic!("{} launches", self.contract.events.len())
        };
        let launch = &event.launches[0];
        let bytes = |b: coral_plan_schema::ids::BufferIxWire| {
            Ok(self
                .buffers
                .iter()
                .find(|s| s.0 == b.0)
                .ok_or_else(|| format!("no buffer {}", b.0))?
                .2)
        };
        let passed = |(slot, said): (&'static str, Said)| match said {
            Said::Buffer {
                buffer,
                from: 0,
                bytes,
            } => (slot, format!("{} of {bytes}", self.name(buffer))),
            Said::Number { value, .. } => (slot, value.to_string()),
            other => (slot, format!("{other:?}")),
        };
        let all = slots(self.build, launch, &bytes).unwrap_or_else(|why| panic!("{why}"));
        let all: Vec<_> = all.into_iter().map(passed).collect();
        assert_eq!(all.len(), given.len(), "{all:?}");
        let mut out = vec![];
        if numbers(&launch.grid) != Ok(vec![grid, 1, 1]) {
            out.push(format!("a grid of {:?}, not {grid}", numbers(&launch.grid)));
        }
        for ((slot, is), (name, want)) in all.iter().zip(given) {
            if (slot, is) != (name, want) {
                out.push(format!("{slot} is {is}, not {want}"));
            }
        }
        let mut said = vec![];
        for o in &self.contract.outputs {
            said.push(self.place(&o.view));
            self.value(&o.source, &mut said);
        }
        assert_eq!(said.len(), values.len(), "{said:#?}");
        for (is, want) in said.iter().zip(values).filter(|(is, want)| is != *want) {
            let wrong = format!("`{is}`, not `{want}`");
            if !out.contains(&wrong) {
                out.push(wrong);
            }
        }
        out
    }

    /// Exchanges what the launch passes in two slots.
    fn exchange(&mut self, two: [&str; 2]) {
        let [a, b] = two.map(|n| {
            self.build
                .params
                .iter()
                .position(|p| p.name == n)
                .expect("a slot of the build")
        });
        self.contract.events[0].launches[0].args.swap(a, b);
    }
}

/// The rows that each contract is asked at: around a block's 64 heads, which are 4 rows of q and 8
/// of k, and the most of a step.
const ROWS: [u64; 7] = [1, 3, 4, 5, 9, 33, 2048];

fn number(n: u64) -> String {
    n.to_string()
}

fn buffer(name: &str, bytes: u64) -> String {
    format!("{name} of {bytes}")
}

/// `rmsnorm.hip`: `(s * r) * (1 + w)`, and `eps` is a number of the launch: the f32 nearest to
/// 1/1,000,000.
fn unlike_the_norm(of: &Small, rows: u64) -> Vec<String> {
    let given = [
        ("x", buffer("x", rows * 10_752)),
        ("w", buffer("w", 10_752)),
        ("out", buffer("y", rows * 10_752)),
        ("rows", number(rows)),
        ("n", number(5376)),
        ("eps", number(u64::from(1e-6f32.to_bits()))),
    ];
    let values = [
        "y at 0 + 10752 t",
        "coral/rms-norm-plus-one 1 5376 1 1000000 0",
        "x at 0 + 10752 t",
        "w at 0 + 0 t",
    ];
    of.unlike(rows as i64, &given, &values)
}

/// The residual `r` and the norm of the attention's row, as a value.
const BEHIND_ATTENTION: [&str; 5] = [
    "coral/add 5376 2 0",
    "r at 0 + 10752 t",
    "coral/rms-norm-plus-one 1 5376 1 1000000 0",
    "a at 0 + 10752 t",
    "a_w at 0 + 0 t",
];

/// `k_e8dd7a8e.py`: the norm of `in_ptr0` by `in_ptr1`, added to `in_ptr2`, and the norm of that
/// sum by `in_ptr3`. The sum is stored nowhere.
fn unlike_the_norm_behind_attention(of: &Small, rows: u64) -> Vec<String> {
    let row = |name| buffer(name, rows * 10_752);
    let given = [
        ("in_ptr0", row("a")),
        ("in_ptr1", buffer("a_w", 10_752)),
        ("in_ptr2", row("r")),
        ("in_ptr3", buffer("w", 10_752)),
        ("out_ptr2", row("y")),
        ("xnumel", number(rows)),
        ("r0_numel", number(5376)),
        ("global_scratch", "Null".to_string()),
        ("profile_scratch", "Null".to_string()),
    ];
    let y = [
        "y at 0 + 10752 t",
        "coral/rms-norm-plus-one 1 5376 1 1000000 0",
    ];
    of.unlike(
        rows as i64,
        &given,
        &[&y[..], &BEHIND_ATTENTION, &["w at 0 + 0 t"]].concat(),
    )
}

/// `k_1fbd4e9c.py`: to `in_ptr3` it adds the norm of `in_ptr1` by `in_ptr4` and then that of
/// `in_ptr0` by `in_ptr2`. The sum goes rounded into `out_ptr3`, in f32 into `out_ptr2`, and from
/// there its norm by `in_ptr5` into `out_ptr5`.
fn unlike_the_norms_behind_the_mlp(of: &Small, rows: u64) -> Vec<String> {
    let row = |name| buffer(name, rows * 10_752);
    let given = [
        ("in_ptr0", row("b")),
        ("in_ptr1", row("a")),
        ("in_ptr2", buffer("b_w", 10_752)),
        ("in_ptr3", row("r")),
        ("in_ptr4", buffer("a_w", 10_752)),
        ("in_ptr5", buffer("w", 10_752)),
        ("out_ptr2", buffer("exact", rows * 21_504)),
        ("out_ptr3", row("sum")),
        ("out_ptr5", row("y")),
        ("xnumel", number(rows)),
        ("r0_numel", number(5376)),
        ("global_scratch", "Null".to_string()),
        ("profile_scratch", "Null".to_string()),
    ];
    let second = [
        "coral/rms-norm-plus-one 1 5376 1 1000000 0",
        "b at 0 + 10752 t",
        "b_w at 0 + 0 t",
    ];
    let sum = [&["coral/add 5376 2 0"], &BEHIND_ATTENTION[..], &second].concat();
    let next = [
        "y at 0 + 10752 t",
        "coral/rms-norm-plus-one 1 5376 1 1000000 0",
    ];
    of.unlike(
        rows as i64,
        &given,
        &[
            &["sum at 0 + 10752 t"],
            &sum[..],
            &next,
            &sum,
            &["w at 0 + 0 t"],
        ]
        .concat(),
    )
}

/// `embed_scaled.hip`: the row of the table that the token names, times 73.5.
fn unlike_the_embedding(of: &Small, rows: u64) -> Vec<String> {
    let given = [
        ("tok", buffer("tok", rows * 4)),
        ("table", buffer("table", 262_208 * 10_752)),
        ("out", buffer("out", rows * 10_752)),
        ("err", buffer("err", 4)),
        ("rows", number(rows)),
        ("n", number(5376)),
        ("vocab", number(262_208)),
    ];
    let values = [
        "out at 0 + 10752 t",
        "coral/lookup-or-auxiliary 262208 5376 147 2 256 0",
        "tok at 0 + 4 t",
        "table at 0 + 0 t",
        // No row has a member of a picture's: the view names the table and has no point.
        "table at 0 + 0 t",
    ];
    of.unlike(rows as i64, &given, &values)
}

/// `activation_kernels.hip`: `x_ptr`, the first half of a row, goes through the activation,
/// `y_ptr`, the second, does not (`act_first`). vLLM passes 0, 1 and 0 last.
fn unlike_the_gate(of: &Small, rows: u64) -> Vec<String> {
    let given = [
        ("out", buffer("y", rows * 21_504)),
        ("input", buffer("gate_up", rows * 43_008)),
        ("d", number(10_752)),
        ("limit", number(0)),
        ("alpha", number(u64::from(1f32.to_bits()))),
        ("beta", number(0)),
    ];
    let values = [
        "y at 0 + 21504 t",
        "coral/gated-gelu-tanh 10752 0",
        "gate_up at 0 + 43008 t",
        "gate_up at 21504 + 43008 t",
    ];
    of.unlike(rows as i64, &given, &values)
}

/// `k_8694c5e8.py`: its first blocks compute q, from byte 0 of a row, with `in_ptr1`, into
/// `out_ptr1`; the others k, from value 2,048 on, with `in_ptr4`, into `out_ptr3`. Both turn by the
/// table's row at the row's own position, 64 cosines and 64 sines.
fn unlike_the_turn(of: &Small, rows: u64) -> Vec<String> {
    let given = [
        ("in_ptr0", buffer("qkv", rows * 8192)),
        ("in_ptr1", buffer("q_w", 256)),
        ("in_ptr2", buffer("pos", rows * 8)),
        ("in_ptr3", buffer("rope_table", 131_072 * 256)),
        ("in_ptr4", buffer("k_w", 256)),
        ("out_ptr1", buffer("q_out", rows * 4096)),
        ("out_ptr3", buffer("k_out", rows * 2048)),
        ("xnumel_0", number(rows * 16)),
        ("xnumel_1", number(rows * 8)),
        ("global_scratch", "Null".to_string()),
        ("profile_scratch", "Null".to_string()),
    ];
    let angles = [
        "coral/repeat-slice 128 0 64 2",
        "coral/lookup 1 131072 128",
        "pos at 0 + 8 t",
        "rope_table at 0 + 0 t",
        "coral/repeat-slice 128 64 64 2",
        "coral/lookup 1 131072 128",
        "pos at 0 + 8 t",
        "rope_table at 0 + 0 t",
    ];
    let q = [
        "q_out at 0 + 4096 t",
        "coral/rotate 1 16 128 0",
        "coral/rms-norm-plus-one 16 128 1 1000000 0",
        "qkv at 0 + 8192 t",
        "q_w at 0 + 0 t",
    ];
    let k = [
        "k_out at 0 + 2048 t",
        "coral/rotate 1 8 128 0",
        "coral/rms-norm-plus-one 8 128 1 1000000 0",
        "qkv at 4096 + 8192 t",
        "k_w at 0 + 0 t",
    ];
    let blocks = (rows * 16).div_ceil(64) + (rows * 8).div_ceil(64);
    of.unlike(
        blocks as i64,
        &given,
        &[&q[..], &angles, &k, &angles].concat(),
    )
}

#[test]
fn each_contract_says_what_its_kernel_computes() {
    for rows in ROWS {
        let n = rows as usize;
        assert_eq!(
            unlike_the_norm(&small!(norm_plus_one, n), rows),
            Vec::<String>::new(),
            "{rows} rows"
        );
        let one = small!(norm_of_add_norm_generated, n);
        assert_eq!(
            unlike_the_norm_behind_attention(&one, rows),
            Vec::<String>::new(),
            "{rows} rows"
        );
        let two = small!(norm_add_norm_add_norm_generated, n);
        assert_eq!(
            unlike_the_norms_behind_the_mlp(&two, rows),
            Vec::<String>::new(),
            "{rows} rows"
        );
        assert_eq!(
            unlike_the_embedding(&small!(embed_none_auxiliary, n), rows),
            Vec::<String>::new(),
            "{rows} rows"
        );
        assert_eq!(
            unlike_the_gate(&small!(gated_gelu, n), rows),
            Vec::<String>::new(),
            "{rows} rows"
        );
        assert_eq!(
            unlike_the_turn(&small!(rotary_normed_qk, n), rows),
            Vec::<String>::new(),
            "{rows} rows"
        );
    }
}

/// Planted: the weight as it is stored, for 1 more than it.
#[test]
fn a_norm_by_the_stored_weight_is_named() {
    let mut of = small!(norm_plus_one, 4);
    of.ops[0].1 = "coral/rms-norm";
    let said =
        ["`coral/rms-norm 1 5376 1 1000000 0`, not `coral/rms-norm-plus-one 1 5376 1 1000000 0`"];
    assert_eq!(unlike_the_norm(&of, 4), said);
}

/// Planted: two weights exchanged, and two rows of the sum. Each pair has as many values.
#[test]
fn the_inputs_of_the_norms_around_an_add_exchanged_are_named() {
    let mut of = small!(norm_of_add_norm_generated, 4);
    of.exchange(["in_ptr1", "in_ptr3"]);
    let said = [
        "in_ptr1 is w of 10752, not a_w of 10752",
        "in_ptr3 is a_w of 10752, not w of 10752",
    ];
    assert_eq!(unlike_the_norm_behind_attention(&of, 4), said);
    let mut of = small!(norm_add_norm_add_norm_generated, 4);
    of.exchange(["in_ptr2", "in_ptr4"]);
    let said = [
        "in_ptr2 is a_w of 10752, not b_w of 10752",
        "in_ptr4 is b_w of 10752, not a_w of 10752",
    ];
    assert_eq!(unlike_the_norms_behind_the_mlp(&of, 4), said);
    let mut of = small!(norm_add_norm_add_norm_generated, 4);
    of.exchange(["in_ptr1", "in_ptr3"]);
    let said = [
        "in_ptr1 is r of 43008, not a of 43008",
        "in_ptr3 is a of 43008, not r of 43008",
    ];
    assert_eq!(unlike_the_norms_behind_the_mlp(&of, 4), said);
}

/// Planted: a scale of 1. The build refuses it too, by its `SCALE_Q16`.
#[test]
fn an_embedding_without_its_scale_is_named() {
    let mut of = small!(embed_none_auxiliary, 4);
    let scale = of
        .ops
        .iter_mut()
        .find(|o| o.1 == "coral/lookup-or-auxiliary")
        .expect("the scale");
    scale.2[2] = scale.2[3];
    assert_eq!(
        unlike_the_embedding(&of, 4),
        ["`coral/lookup-or-auxiliary 262208 5376 2 2 256 0`, not `coral/lookup-or-auxiliary 262208 5376 147 2 256 0`"]
    );
}

/// Planted: the activation of the value, times the gate.
#[test]
fn a_gate_taken_for_its_value_is_named() {
    let mut of = small!(gated_gelu, 4);
    of.contract.body[0].args.swap(0, 1);
    let said = [
        "`gate_up at 21504 + 43008 t`, not `gate_up at 0 + 43008 t`",
        "`gate_up at 0 + 43008 t`, not `gate_up at 21504 + 43008 t`",
    ];
    assert_eq!(unlike_the_gate(&of, 4), said);
}

/// Planted: the turned q where k belongs, and the weight of one norm for the other's, which has as
/// many values.
#[test]
fn q_and_k_exchanged_are_named() {
    let mut of = small!(rotary_normed_qk, 4);
    of.exchange(["out_ptr1", "out_ptr3"]);
    let said = [
        "out_ptr1 is k_out of 8192, not q_out of 16384",
        "out_ptr3 is q_out of 16384, not k_out of 8192",
    ];
    assert_eq!(unlike_the_turn(&of, 4), said);
    let mut of = small!(rotary_normed_qk, 4);
    of.exchange(["in_ptr1", "in_ptr4"]);
    assert_eq!(
        unlike_the_turn(&of, 4),
        [
            "in_ptr1 is k_w of 256, not q_w of 256",
            "in_ptr4 is q_w of 256, not k_w of 256"
        ]
    );
}

/// Planted: the angles of the next row's position.
#[test]
fn a_turn_by_the_next_rows_position_is_named() {
    let mut of = small!(rotary_normed_qk, 4);
    let pos = of
        .buffers
        .iter()
        .find(|b| b.1 == "pos")
        .expect("the positions")
        .0;
    let ports = of
        .contract
        .inputs
        .iter_mut()
        .flat_map(|p| &mut p.view.cells);
    ports
        .filter(|c| c.buffer.0 == pos)
        .for_each(|c| c.offset.linear.constant += 8);
    assert_eq!(
        unlike_the_turn(&of, 4),
        ["`pos at 8 + 8 t`, not `pos at 0 + 8 t`"]
    );
}

/// The kernel loads the table at the position of every row that it was launched for, live or not
/// (`xmask` is over `xnumel_0` and `xnumel_1`). So each has to name a row of the table: two facts,
/// from 0 on and below its end, over all captured rows.
#[test]
fn every_captured_row_has_a_position_in_the_table() {
    let of = small!(rotary_normed_qk, 5);
    let pos = of
        .buffers
        .iter()
        .find(|b| b.1 == "pos")
        .expect("the positions")
        .0;
    let about = |f: &&AssertWire| matches!(f, AssertWire::AllHold { conclusion, .. } if conclusion.words.iter().any(|w| w.1.buffer.0 == pos));
    let facts: Vec<&AssertWire> = of.contract.events[0].int_pre.iter().filter(about).collect();
    assert_eq!(facts.len(), 2, "{facts:?}");
    for fact in facts {
        let AssertWire::AllHold { bounds, guards, .. } = fact else {
            panic!("{fact:?}")
        };
        assert_eq!(
            (
                bounds.len(),
                bounds[0].constant,
                bounds[0].terms.len(),
                guards.len()
            ),
            (1, 5, 0, 0),
            "{fact:?}"
        );
    }
}

/// Which blocks of the kernel read and store what, by its source.
#[test]
fn the_turns_source_has_q_in_its_first_blocks() {
    let path = format!(
        "{}/kernels/gfx90a/src/inductor/k_8694c5e8.py",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (_, blocks) = text
        .split_once("    if pid < num_xblocks_0:\n")
        .expect("the first blocks");
    let (q, rest) = blocks
        .split_once("    elif pid < num_xblocks_1:\n")
        .expect("the other blocks");
    let (k, _) = rest
        .split_once("def get_args")
        .expect("the end of the kernel");
    let has = |part: &str| {
        ["in_ptr1 ", "in_ptr4 ", "out_ptr1 ", "out_ptr3 "].map(|slot| part.contains(slot))
    };
    assert_eq!(
        (has(q), has(k)),
        ([true, false, true, false], [false, true, false, true])
    );
    // The sum of squares starts at a head's first value.
    assert!(
        q.contains("in_ptr0 + (r0_2 + 128*x0 + 4096*x1)")
            && k.contains("in_ptr0 + (2048 + r0_6 + 128*x4 + 4096*x5)")
    );
}
