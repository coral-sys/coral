//! A contract that Coral's text makes says what the one says that this crate writes out by hand.
use coral_plan_schema::binary::FORMATS;
use coral_plan_schema::data::{
    AffineWire, AssertWire, ContractWire, LinearWire, NodeIdWire, PolicyWire, RegisteredSpecWire,
    VarWire,
};
use coral_plan_schema::declared::{DeclaredWire, OpModeWire};
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::{
    BatchBucketWire, ItemFormWire, NeedOpWire, NeedWire, PartNeedWire, StepsWire,
};
use rwkv7_kernels::contract::{contract, Covered, Lies};
use rwkv7_kernels::text;

/// The contract that is written by hand, for the operator `op` over `inputs` rows of `n` numbers in
/// steps of `rows`.
fn by_hand(op: &str, inputs: u64, n: u64, rows: u64) -> Result<ContractWire, &'static str> {
    let spec = |id: &str, attributes: Vec<u64>| RegisteredSpecWire {
        id: id.to_string(),
        attributes,
    };
    let node = |i| NodeIdWire {
        base: NodeIxWire(i),
        sub: 0,
    };
    let codecs = FORMATS
        .iter()
        .map(|f| spec(f.codec().unwrap_or("none"), f.words().to_vec()));
    let policy = PolicyWire {
        ops: vec![spec(op, vec![n])],
        codecs: codecs.collect(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: String::new(),
        ops: vec![NeedOpWire {
            node: node(inputs),
            mode: OpModeWire::Compute,
            steps: StepsWire::All,
            inputs: (0..inputs).map(node).collect(),
            op: 0,
            len: n,
        }],
        bucket: BatchBucketWire {
            requests: rows,
            tokens: rows,
        },
        max_picked_tokens: rows,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        state_layout: None,
        second_state_layout: None,
        params: vec![("rows".to_string(), ParamIxWire(0))],
        rank: 0,
        device: 0,
        ranks: vec![0],
    };
    let covered = Covered {
        lies: &[Lies::Row, Lies::Row, Lies::Row][..inputs as usize],
        takes: vec![n; inputs as usize],
        gives: n,
    };
    contract(&need, [0; 32], &[covered]).map(|b| b.contract)
}

/// `c` without what a plan fills in: the code of a launch. A view that is read owns nothing,
/// however it is written.
fn bare(mut c: ContractWire) -> ContractWire {
    for e in &mut c.events {
        for l in &mut e.launches {
            l.digest.clear();
        }
        for v in &mut e.reads {
            v.write_units.clear();
        }
    }
    c
}

/// `constant + by * n` is 0 or more, `n` the live rows.
fn of_rows(constant: u64, by: i64) -> AssertWire {
    let linear = LinearWire {
        constant: constant as i64,
        terms: vec![(by, VarWire::Param(ParamIxWire(0)))],
        stride_terms: vec![],
    };
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineWire {
            linear,
            words: vec![],
        },
    }
}

fn same(said: Result<DeclaredWire, &'static str>, op: &str, inputs: u64, n: u64, rows: u64) {
    let said = said.expect("the text is taken");
    let words = vec![Some(n)];
    assert_eq!(said.ops, vec![(op, words)]);
    let mut hand = by_hand(op, inputs, n, rows).expect("a contract");
    // The text asks one thing more, `in_ranges![]`: the live rows are at most those that the launch
    // is captured for.
    hand.events[0].int_pre = vec![of_rows(0, 1), of_rows(rows, -1)];
    assert_eq!(
        bare(said.contract),
        bare(hand),
        "{op} of {n} at {rows} rows"
    );
}

#[test]
fn a_text_says_what_is_written_by_hand() {
    for rows in [1, 2, 7, 64] {
        for (row, n) in [(0, 32), (1, 128)] {
            let said = text::square_relu::said(row, &[rows as i64]);
            same(said, "external.rwkv7/square-relu", 1, n, rows);
        }
        let said = text::token_mix::said(0, &[rows as i64]);
        same(said, "external.rwkv7/token-mix", 3, 32, rows);
    }
}

#[test]
fn a_format_of_this_crate_is_declared_by_its_own_name() {
    let said = text::square_relu_turned::said(0, &[8]).expect("the text is taken");
    let named: Vec<_> = said.codecs.iter().map(|(_, (name, _))| *name).collect();
    assert_eq!(named, ["external.rwkv7/f32-turned"]);
    let listed = FORMATS.len() as u64;
    assert!(said.codecs.iter().all(|(n, _)| *n >= listed));
}
