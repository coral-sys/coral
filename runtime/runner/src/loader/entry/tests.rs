//! The view of a weight's entry fact: the plain array passes with its layout, and every other
//! reading of the same bytes is refused.
use crate::loader::places::SourceTensorPlaces;
use crate::loader::toy_files::Codecs;
use super::{check_entry, whole_array, ArrayLayout, EntryFactRefusal};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_graph_ir::data::{NodeIdData, RegisteredSpec};
use coral_plan_ir::data::{AffineData, AssertData, CellData, LinearData, TargetData, VarData, ViewData};
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::model::{ModelData, CheckpointTensorData, WeightSourceData};
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: vec![],
    }
}

/// The view and the target of a bf16 array of 12 elements in buffer 5, read whole.
fn plain() -> (ViewData, TargetData) {
    let cell = CellData {
        buffer: BufferIx(5),
        offset: term(0, vec![(2, VarData::Dim(2))]),
        width: 2,
    };
    let view = ViewData {
        rank: 3,
        bounds: vec![linear(1, vec![]), linear(1, vec![]), linear(12, vec![])],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 3,
        lane: linear(0, vec![]),
    };
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(7),
            sub: 0,
        },
        group: term(-1, vec![]),
        index: term(0, vec![]),
        element: term(0, vec![(1, VarData::Dim(2))]),
        pin: None,
    };
    (view, target)
}

/// Buffer, width, count, codec, key.
type Found = (u64, u64, u64, u64, (i64, i64));

/// The layout found after `change`.
fn layout(change: impl Fn(&mut ViewData, &mut TargetData)) -> Option<Found> {
    let (mut view, mut target) = plain();
    change(&mut view, &mut target);
    let l: ArrayLayout = whole_array(&AssertData::Stores { view, target })?;
    Some((l.buffer, l.width, l.count, l.codec, l.key))
}

#[test]
fn a_plain_array_has_its_layout() {
    assert_eq!(layout(|_, _| {}), Some((5, 2, 12, 3, (-1, 0))));
    let idle = |v: &mut ViewData, _: &mut TargetData| {
        v.cells[0]
            .offset
            .linear
            .terms
            .insert(0, (0, VarData::Dim(0)))
    };
    assert_eq!(
        layout(idle),
        Some((5, 2, 12, 3, (-1, 0))),
        "a coordinate with coefficient 0, as the builder writes it"
    );
}

#[test]
fn every_other_reading_of_the_bytes_is_refused() {
    let by_twice = || vec![(1, VarData::Dim(2)), (1, VarData::Dim(2))];
    let by_row = |a, b| vec![(a, VarData::Dim(1)), (b, VarData::Dim(2))];
    assert_eq!(
        layout(|v, _| v.cells[0].offset.linear.constant = 2),
        None,
        "one element late"
    );
    assert_eq!(
        layout(|v, _| v.cells[0].offset.linear.terms = by_row(2, 6)),
        None,
        "rows and columns swapped"
    );
    assert_eq!(
        layout(|v, _| v.cells[0].offset.linear.terms[0].0 = 4),
        None,
        "every second element"
    );
    assert_eq!(
        layout(|v, _| v.cells[0].offset.linear.terms = by_twice()),
        None,
        "scaled twice"
    );
    assert_eq!(
        layout(|v, _| v.cells[0].offset.linear.terms[0].1 = VarData::Dim(1)),
        None,
        "another coordinate"
    );
    assert_eq!(
        layout(|_, t| t.element.linear.constant = 1),
        None,
        "named one element late"
    );
    assert_eq!(
        layout(|_, t| t.element.linear.terms = by_row(1, 3)),
        None,
        "named by rows and columns swapped"
    );
    assert_eq!(layout(|v, _| v.lane.constant = 1), None, "another lane");
    assert_eq!(
        layout(|v, _| v.guards.push(term(0, vec![]))),
        None,
        "a guard"
    );
    assert_eq!(layout(|v, _| v.cells[0].width = 1), None, "half a cell");
    assert_eq!(
        layout(|v, _| v.bounds[2].terms.push((1, VarData::Dim(0)))),
        None,
        "a count that is no constant"
    );
}

/// A file that is one tensor of two-byte elements after an empty header.
struct OneTensor;

impl CheckpointFormat for OneTensor {
    fn prefix_len() -> usize {
        0
    }
    fn header_len(_prefix: &[u8]) -> Option<u64> {
        Some(0)
    }
    fn open(_header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        let (name, dtype, shape) = (b"w".to_vec(), b"BF16".to_vec(), vec![file_len / 2]);
        Ok(vec![TensorEntry {
            name,
            dtype,
            elem_bytes: 2,
            shape,
            lo: 0,
            hi: file_len,
        }])
    }
}

fn codec(id: &str) -> RegisteredSpec {
    RegisteredSpec {
        id: id.to_string(),
        attributes: vec![],
    }
}

/// What the check says of the plain fact after `change`, for a model whose node 7 is a weight of 12
/// elements.
fn checked(
    change: impl Fn(&mut ViewData, &mut TargetData),
) -> Result<usize, (usize, EntryFactRefusal)> {
    let (mut view, mut target) = plain();
    change(&mut view, &mut target);
    let source = WeightSourceData {
        node: NodeIx(7),
        tensors: vec![CheckpointTensorData {
            name: "w".to_string(),
            shape: vec![12],
        }],
        dtype: "BF16".to_string(),
        codec: codec("bf16"),
        scales: None,
    };
    let graph = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    let model = ModelData {
        graph,
        ops: vec![],
        decode: vec![],
        weights: vec![source],
        leaves: vec![],
    };
    let data = vec![1u8; 24];
    let digest = file_digest(&data);
    let files = [CheckpointFile::<OneTensor>::check(vec![], data, &digest).unwrap()];
    let table = [codec("f32"), codec("i32"), codec("fp16"), codec("bf16")];
    let entry = [AssertData::Stores { view, target }];
    let mut at = SourceTensorPlaces::new();
    at.push(vec![(0, 0)]);
    check_entry::<_, Codecs>(&entry, &model, &files, &at, &table).map(|found| found.len())
}

#[test]
fn an_entry_fact_is_its_weight_source_or_refused_by_name() {
    assert_eq!(checked(|_, _| {}), Ok(1));
    assert_eq!(
        checked(|_, t| t.node.sub = 1),
        Err((0, EntryFactRefusal::Computed)),
        "one rank's slice of the weight"
    );
    assert_eq!(
        checked(|_, t| t.node.base = NodeIx(8)),
        Err((0, EntryFactRefusal::NoSource)),
        "a leaf with no row"
    );
    assert_eq!(
        checked(|v, _| v.cells[0].offset.linear.constant = 2),
        Err((0, EntryFactRefusal::View)),
        "one element late"
    );
    assert_eq!(
        checked(|v, _| v.bounds[2].constant = 11),
        Err((0, EntryFactRefusal::Size)),
        "one element short"
    );
    assert_eq!(
        checked(|v, _| v.codec = 2),
        Err((0, EntryFactRefusal::Codec)),
        "a codec of the same width"
    );
    assert_eq!(
        checked(|v, _| v.codec = 9),
        Err((0, EntryFactRefusal::Codec)),
        "no such codec"
    );
    assert_eq!(
        checked(|_, t| t.group.linear.constant = -2),
        Err((0, EntryFactRefusal::Key)),
        "named as a batch token's value"
    );
    assert_eq!(
        checked(|_, t| t.index.linear.constant = 1),
        Err((0, EntryFactRefusal::Key)),
        "named by a second load step"
    );
}
