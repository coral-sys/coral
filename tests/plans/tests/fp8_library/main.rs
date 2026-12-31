//! **The library of models with 8-bit weights beside the dense one**
//! (`coral_test_plans::libraries::Fp8Library`, `coral_test_plans::libraries::LmLibrary`): it takes
//! a plan with the FP8 quantizer, which the dense one refuses by the operator's name, and it judges
//! Llama's plans as the dense one does. That a plan is accepted here does not say that a server can
//! run it: no target names the library.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_test_plans::libraries::Fp8Library;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_graph_ir::data::{
    AxisData, IntervalsData, OpKindData, OpListData, PartUseData, RegisteredSpec,
};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_graph_ir::plugin::list::IdList;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::read::{self, checked, nothing, ReadPlans};
use coral_test_plans::{authors, config, gemma3, h100, llama};

const QUANT: &str = "coral/quant-fp8-e4m3";
/// The formats, each with words that it takes: the weights' codes with their scales, and codes
/// alone.
const FORMATS: [(&str, &[u64]); 2] = [("coral/fp8-e4m3-blk", &[0]), ("coral/fp8-e4m3", &[])];

/// What each library says against `d`: the dense one, then the one of 8-bit weights.
fn both(m: &ModelData, d: &DeploymentData) -> [Option<Refusal>; 2] {
    [
        verify_plan::<LmLibrary>(m, d).err(),
        verify_plan::<Fp8Library>(m, d).err(),
    ]
}

/// The plans of the tiny Gemma 3 with the quantizer where it scales a token's row, and the row of
/// that operator. Both operators take one row and give one of its length, so the plans are whole:
/// the kernel's contract, its launch and every read stay.
fn with_the_quantizer(group: u64) -> (ModelData, DeploymentData, usize) {
    let mut m = model_of(authors::gemma3::model().expect("model").data);
    let mut d = gemma3::build_paged().expect("plans").deployment;
    let at = d
        .policy
        .ops
        .iter()
        .position(|r| r.id == "coral/scale")
        .expect("the scale");
    let width = d.policy.ops[at].attributes[0];
    let spec = RegisteredSpec {
        id: QUANT.into(),
        attributes: vec![1, width, group, 0],
    };
    assert!(
        d.contracts
            .iter()
            .any(|c| c.body.iter().any(|n| n.op == at as u64)),
        "a kernel computes it"
    );
    (m.ops[at], d.policy.ops[at]) = (spec.clone(), spec);
    (m, d, at)
}

#[test]
fn a_plan_with_the_quantizer_is_accepted_here_and_refused_by_name_there() {
    // The row has 24 numbers.
    for group in [24, 8] {
        let (m, d, at) = with_the_quantizer(group);
        let unknown = Refusal::Library(LibraryRefusal::UnknownId(SpecKind::Op, at, QUANT.into()));
        assert_eq!(both(&m, &d), [Some(unknown), None], "blocks of {group}");
    }
    // Control: this library reads the operator's words, and refuses blocks that do not fill the
    // row.
    let (m, d, at) = with_the_quantizer(16);
    let words = Refusal::Library(LibraryRefusal::WordsRefused(SpecKind::Op, at, QUANT.into()));
    assert_eq!(verify_plan::<Fp8Library>(&m, &d).err(), Some(words));
}

/// Each format as a row of the plans' own table: the dense library refuses it by name.
#[test]
fn the_formats_of_8_bits_are_known_here_alone() {
    let m = model_of(authors::gemma3::model().expect("model").data);
    let d = gemma3::build_paged().expect("plans").deployment;
    for (id, words) in FORMATS {
        let mut d = d.clone();
        let at = d.policy.codecs.len();
        d.policy.codecs.push(RegisteredSpec {
            id: id.into(),
            attributes: words.to_vec(),
        });
        let unknown = Refusal::Library(LibraryRefusal::UnknownId(SpecKind::Codec, at, id.into()));
        assert_eq!(both(&m, &d), [Some(unknown), None], "{id}");
    }
}

/// The ids of a list, in order.
fn ids<L: IdList>() -> Vec<&'static str> {
    (0..L::len_exec().expect("short"))
        .map(L::id_at_exec)
        .collect()
}

/// Each list is the dense library's with FP8's entries in front, and the step rule is the same.
#[test]
fn each_list_is_the_dense_librarys_after_fp8s() {
    let more = |new: &[&'static str], old: Vec<&'static str>| [new.to_vec(), old].concat();
    assert_eq!(
        ids::<<Fp8Library as Library>::Ops>(),
        more(&[QUANT], ids::<<LmLibrary as Library>::Ops>())
    );
    assert_eq!(
        ids::<<Fp8Library as Library>::Codecs>(),
        more(
            &FORMATS.map(|f| f.0),
            ids::<<LmLibrary as Library>::Codecs>()
        )
    );
    assert_eq!(
        ids::<<Fp8Library as Library>::Laws>(),
        more(
            &["coral/partition-quant"],
            ids::<<LmLibrary as Library>::Laws>()
        )
    );
    assert_eq!(
        ids::<<Fp8Library as Library>::Decodes>(),
        ids::<<LmLibrary as Library>::Decodes>()
    );
}

/// What a library says of a deployment that holds one row alone, the quantizer's split over two
/// GPUs under the law `law`: 512 numbers in blocks of 128, what Qwen3.6's down product reads. The
/// partition table is read before the decode rules, of which there is none here.
fn split_by<L: Library>(law: &str) -> Refusal {
    let mut d = checked(&nothing());
    let mut op = |id: &str, words: &[u64]| {
        d.policy.ops.push(RegisteredSpec {
            id: id.into(),
            attributes: words.to_vec(),
        });
        d.reference_graph.kinds.push(OpKindData::Continuous);
        d.policy.ops.len() as u64 - 1
    };
    let (whole, half) = (op(QUANT, &[1, 512, 128, 0]), op(QUANT, &[1, 256, 128, 0]));
    let combine = op("coral/concat", &[1, 256, 256]);
    let halves = [0, 256].map(|from| op("coral/slice", &[1, 512, from, 256]));
    let cut = || {
        Some(OpListData {
            ops: halves.to_vec(),
        })
    };
    d.reference_graph.parts.push(PartUseData {
        op: whole,
        axis: AxisData::Output,
        extent: 2,
        parts: [(0, 1), (1, 2)]
            .map(|p| IntervalsData { ranges: vec![p] })
            .into(),
        ops: vec![half, half],
        combine,
        in_axes: vec![Some(AxisData::Output)],
        in_slices: vec![cut()],
        out_slices: cut(),
    });
    d.policy.parts.push(RegisteredSpec {
        id: law.into(),
        attributes: vec![],
    });
    L::check(&d).expect_err("it has no decode rule")
}

/// The quantizer's split passes under its own law. The dense law stands beside it and proves no
/// split of the quantizer, so a row that names that one is refused; and the dense library does not
/// know the operator.
#[test]
fn the_quantizers_split_is_its_own_laws_alone() {
    assert_eq!(
        split_by::<Fp8Library>("coral/partition-quant"),
        Refusal::Library(LibraryRefusal::NoDecodeRule)
    );
    let cause = "partition: no split of this op along this axis is proved";
    let refused =
        LibraryRefusal::LawRefused(SpecKind::Partition, 0, "coral/partition".into(), cause);
    assert_eq!(
        split_by::<Fp8Library>("coral/partition"),
        Refusal::Library(refused)
    );
    let unknown = LibraryRefusal::UnknownId(SpecKind::Op, 0, QUANT.into());
    assert_eq!(
        split_by::<LmLibrary>("coral/partition-quant"),
        Refusal::Library(unknown)
    );
}

/// **One library takes the plan of a server with draft tokens and that of one without**: the row of
/// the token rule has a word more, the most steps of a record. A plan whose row says another number
/// than the model's is refused, and so is a number that the rule does not write.
#[test]
fn one_library_takes_a_model_with_draft_tokens_and_without() {
    assert_eq!(
        ids::<<Fp8Library as Library>::Decodes>(),
        ["coral/sample-one"]
    );
    let (m, d, _) = with_the_quantizer(24);
    assert_eq!(verify_plan::<Fp8Library>(&m, &d).err(), None);
    let with = |model: &[u64], plan: &[u64]| {
        let (mut m, mut d, _) = with_the_quantizer(24);
        for (specs, more) in [(&mut m.decode, model), (&mut d.policy.decode, plan)] {
            for r in specs.iter_mut() {
                // A draft token is judged by the word that was put in (word 7), and no step reads
                // its word on the device (word 13).
                (r.attributes[7], r.attributes[13]) = (1, 0);
                r.attributes.extend_from_slice(more);
            }
        }
        verify_plan::<Fp8Library>(&m, &d).err()
    };
    assert_eq!(
        (with(&[], &[]), with(&[4], &[4]), with(&[6], &[6])),
        (None, None, None)
    );
    assert!(
        with(&[4], &[6]).is_some() && with(&[], &[4]).is_some(),
        "the model's own row and the plan's are the same one"
    );
    assert!(with(&[1], &[1]).is_some(), "one step is said by no word");
}

type Change = fn(&mut DeploymentData);

/// Llama 3.1 8B cut to two layers: on one H100, whose plans compute the model's own operators and
/// name no law, and on two MI210s, where the law of splits judges every split. As built both
/// libraries accept them, and each changed one both refuse with the same words.
#[test]
fn llamas_plans_are_judged_alike() {
    let text = h100::cut(2).expect("two layers");
    let m = read::model(&Llama31, config(&text).expect("config")).expect("model");
    let one = h100::plans_of(&text, &(coral_llama31_h100::H100.catalog)(), h100::PAGES)
        .expect("one H100")
        .deployment;
    let two = llama::plans_of_text(&text, &llama::catalog(), &llama::placement(2));
    let two = two.expect("two MI210s");
    let two = ReadPlans::from(two).deployment;
    assert!(
        one.policy.laws.is_empty()
            && one.reference_graph.parts.is_empty()
            && !two.reference_graph.parts.is_empty(),
        "only the splits need a law"
    );
    let changes: [(&str, Change); 5] = [
        ("an operator of nobody", |d| {
            d.policy.ops[0].id = "coral/of-nobody".into()
        }),
        ("an operator without words", |d| {
            d.policy.ops[0].attributes.clear()
        }),
        ("another operator for a node", |d| {
            d.reference_graph.nodes[30].op += 1
        }),
        ("a unit left out", |d| drop(d.plans[0].units.remove(12))),
        ("a split's row changed, or a law of nobody", |d| {
            match d.reference_graph.parts.first_mut() {
                Some(p) => p.extent += 1,
                None => d.policy.laws.push(RegisteredSpec {
                    id: "coral/of-nobody".into(),
                    attributes: vec![],
                }),
            }
        }),
    ];
    for (gpus, d) in [("one H100", &one), ("two MI210s", &two)] {
        assert_eq!(both(&m, d), [None, None], "{gpus}");
        for (what, change) in changes {
            let mut wrong = d.clone();
            change(&mut wrong);
            let [dense, fp8] = both(&m, &wrong);
            assert!(dense.is_some(), "{gpus}: {what} is accepted");
            assert_eq!(dense, fp8, "{gpus}: {what}");
        }
    }
}
