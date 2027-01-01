//! **The checked function says yes to every contract that a card runs in the builder's plans with
//! one layer** (`check::check_contract`, a proof behind each yes). A test: it proves nothing. The
//! plans are those of the smallest dense model, with kernels of the CPU backend.
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_graph_ir::data::RegisteredSpec;
use coral_graph_ir::plugin::list::{repeated_id, IdList};
use coral_graph_ir::{list, operators};
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Concat, Lookup, RepeatSlice};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::lookup_rows::LookupRows;
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::rotate::Rotate;
use coral_op_dense::sample::Sample;
use coral_op_dense::scale::Scale;
use coral_plan_ir::data::{
    AffineData, AssertData, BodyNodeData, ContractData, DeploymentData, DeviceKindData, LinearData,
    OperandData, VarData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::{build_layers, state_ranges};
use coral_witness_one_layer::check::{check_contract, NotKnown};
use std::collections::BTreeMap;

operators! {
    /// The operators that the crate knows.
    type Known = [
        Lookup, RepeatSlice, RmsNorm, Matmul, Rotate, Attend, Add, GatedSilu, Sample,
        RmsNormPlusOne, GatedGeluTanh, AttendScaled, FeedToken, LookupRows, Scale, Concat,
    ];
    /// Where the list holds each of them.
    struct KnownHeld;
}
/// The formats that the crate knows.
type Formats = list![F32, Bf16, I32, I64, U32];

/// The builder's plans of the model with one layer.
fn plans() -> DeploymentData {
    let mut p = ReadPlans::from(build_layers(1).expect("plans"));
    state_ranges(&mut p.deployment);
    p.deployment
}

/// What the function answers of contract `k`, in a plan whose numbers have the ranges `params`.
fn can_be_met(
    d: &DeploymentData,
    k: &ContractData,
    params: &Vec<(i64, i64)>,
) -> Result<(), NotKnown> {
    check_contract::<Known, Formats, _, _>(k, params, (&d.policy.ops, &d.policy.codecs))
}

/// The contracts that a card's kernel or a copy from it runs, each with the first plan that has it.
/// An upload and the host's own units are left out.
fn of_a_card(d: &DeploymentData) -> BTreeMap<u64, usize> {
    let host = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
    let mut all = BTreeMap::new();
    for (q, p) in d.plans.iter().enumerate() {
        for u in &p.units {
            let l = &d.contracts[u.contract.0 as usize].events[0].launches[0];
            if !host(l.device) && !l.peer.is_some_and(host_writes_a_card(d, q, u.contract.0)) {
                all.entry(u.contract.0).or_insert(q);
            }
        }
    }
    all
}

/// Whether a copy whose other end is device `x` is an upload.
fn host_writes_a_card(d: &DeploymentData, q: usize, c: u64) -> impl Fn(u64) -> bool + '_ {
    move |x| {
        let host = |x: u64| matches!(d.devices[x as usize].kind, DeviceKindData::Host);
        let f = &d.plans[q].frame;
        let to = d.contracts[c as usize].events[0]
            .writes
            .iter()
            .flat_map(|w| &w.write_units);
        host(x)
            && to
                .into_iter()
                .any(|c| !host(f.allocs[f.buffers[c.buffer.0 as usize].alloc as usize].device))
    }
}

#[test]
fn every_contract_of_the_one_layer_plans_can_be_met() {
    // What the function takes as given of the lists: no id stands twice.
    let twice = |n: Option<usize>, of: fn(usize) -> Option<usize>| of(n.expect("a length"));
    assert_eq!(twice(Known::len_exec(), repeated_id::<Known>), None);
    assert_eq!(twice(Formats::len_exec(), repeated_id::<Formats>), None);
    let d = plans();
    let all = of_a_card(&d);
    let no: Vec<_> = all
        .iter()
        .filter_map(|(c, q)| {
            let why = can_be_met(&d, &d.contracts[*c as usize], &d.plans[*q].frame.params).err()?;
            let k = &d.contracts[*c as usize];
            let ops: Vec<_> = k
                .body
                .iter()
                .map(|b| d.policy.ops[b.op as usize].id.clone())
                .collect();
            Some((*c, why, ops))
        })
        .collect();
    println!(
        "{} of {} contracts can be met; not: {no:?}",
        all.len() - no.len(),
        all.len()
    );
    assert!(
        no.is_empty() && all.len() > 60,
        "{} asked, not met: {no:?}",
        all.len()
    );
}

/// The sampler may promise that its word is at least -2 and below the vocabulary's size, as the
/// served ones do. Planted: one whose word is at least 5 and at most 3, one whose word is at most
/// 0, and a product whose result is one number longer than its words say.
#[test]
fn contracts_that_the_crate_knows_no_result_of_are_refused() {
    let d = plans();
    let all = of_a_card(&d);
    let find = |id: &str| {
        let (c, q) = all
            .iter()
            .find(|(c, _)| {
                d.contracts[**c as usize]
                    .body
                    .iter()
                    .any(|b| d.policy.ops[b.op as usize].id == id)
            })
            .expect("a contract");
        (d.contracts[*c as usize].clone(), &d.plans[*q].frame.params)
    };
    let linear = |constant: i64, terms: Vec<(i64, VarData)>| LinearData {
        constant,
        terms,
        stride_terms: vec![],
    };
    // `constant + k * word >= 0`, of each item's word.
    let fact = |k: i64, constant: i64| AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(1, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(constant, vec![]),
            words: vec![(
                k,
                WordData {
                    buffer: find("coral/sample").0.outputs[0].view.cells[0].buffer,
                    index: linear(0, vec![(1, VarData::Dim(0))]),
                    kind: WordKindData::I64,
                },
            )],
        },
    };
    let (sample, params) = find("coral/sample");
    assert_eq!(can_be_met(&d, &sample, params), Ok(()), "as it is");
    let words = d.policy.ops[sample.body[0].op as usize].attributes[0] as i64;
    for (facts, said) in [
        (vec![fact(1, 2), fact(-1, words - 1)], Ok(())),
        (vec![fact(1, -5), fact(-1, 3)], Err(NotKnown::Fact(0))),
        (vec![fact(1, 2), fact(-1, 0)], Err(NotKnown::Fact(1))),
    ] {
        let mut k = sample.clone();
        k.events[0].int_post = facts;
        assert_eq!(can_be_met(&d, &k, params), said, "promised facts");
    }
    let (matmul, params) = find("coral/matmul");
    assert_eq!(can_be_met(&d, &matmul, params), Ok(()), "as it is");
    let mut long = matmul.clone();
    long.body[0].len.linear.constant += 1;
    assert_eq!(
        can_be_met(&d, &long, params),
        Err(NotKnown::Operator(0)),
        "a length that no result has"
    );
}

/// A contract with one operator more, whose value no output stores: `id` with these words, over
/// `args`, `len` numbers long. The answer is of the whole contract.
fn with_operator(
    d: &DeploymentData,
    (k, params): (&ContractData, &Vec<(i64, i64)>),
    (id, words): (&str, Vec<u64>),
    args: Vec<OperandData>,
    len: u64,
) -> Result<(), NotKnown> {
    let (mut d, mut k) = (d.clone(), k.clone());
    k.body.push(BodyNodeData {
        op: d.policy.ops.len() as u64,
        args,
        len: AffineData {
            linear: LinearData {
                constant: len as i64,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        },
    });
    d.policy.ops.push(RegisteredSpec {
        id: id.to_string(),
        attributes: words,
    });
    can_be_met(&d, &k, params)
}

/// Joined rows, a scaled tensor and a lookup in some rows of a table have a result in the forms
/// that the crate can tell. Planted: rows of two ports, a width and a length that do not fit, a
/// fraction that scales nothing, and a table whose rows are named by numbers that need not be
/// whole.
#[test]
fn joined_scaled_and_partly_held_rows_are_known_by_their_words() {
    let d = plans();
    let all = of_a_card(&d);
    let find = |id: &str| {
        let is = |c: u64| {
            let body = &d.contracts[c as usize].body;
            body.len() == 1 && d.policy.ops[body[0].op as usize].id == id
        };
        let (c, q) = all.iter().find(|(c, _)| is(**c)).expect("a contract");
        (&d.contracts[*c as usize], &d.plans[*q].frame.params)
    };
    let (body, port) = (|| OperandData::Body(0), OperandData::Input);

    let matmul = find("coral/matmul");
    let w = &d.policy.ops[matmul.0.body[0].op as usize].attributes;
    let (made, left, right) = (w[0] * w[1], w[0] * w[2], w[1] * w[2]);
    let refused = Err(NotKnown::Operator(1));
    let ask = |op, args, len| with_operator(&d, matmul, op, args, len);
    let joined = |a, b| ("coral/concat", vec![1, a, b]);
    let two = || vec![body(), body()];
    assert_eq!(ask(joined(made, made), two(), 2 * made), Ok(()));
    let beside = vec![port(0), body()];
    assert_eq!(ask(joined(left, made), beside, left + made), Ok(()));
    let of_two = vec![port(0), port(1)];
    assert_eq!(ask(joined(left, right), of_two, left + right), refused);
    assert_eq!(ask(joined(made, made + 1), two(), 2 * made + 1), refused);
    assert_eq!(ask(joined(made, made), two(), 2 * made + 1), refused);
    let scaled = |by, over| ("coral/scale", vec![made, by, over, 0]);
    assert_eq!(ask(scaled(147, 2), vec![body()], made), Ok(()));
    assert_eq!(ask(scaled(2, 2), vec![body()], made), refused);

    let lookup = find("coral/lookup");
    let w = &d.policy.ops[lookup.0.body[0].op as usize].attributes;
    let some = || {
        let held = vec![w[0], w[1], w[2], 7];
        ("coral/lookup-rows", held)
    };
    let ask = |args| with_operator(&d, lookup, some(), args, w[0] * w[2]);
    assert_eq!(ask(vec![port(0), port(1)]), Ok(()));
    assert_eq!(ask(vec![port(1), port(0)]), refused);
}
