//! What a declaration says of cells that nobody reads (`declared::masked_read`,
//! `declared::rows_shown`): the honest form beside each lie, a number or a condition apart.
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::kernels::DeclaredKernel;
use coral_plan_devices::declared::{check_masked_read, check_rows_shown};
use coral_spec::model::value::WordKindData;

const N: VarData = VarData::Param(ParamIx(0));

fn sum(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

/// `linear`, and `by` times the entry of buffer 1 at coordinate 1 for each of `words`.
fn with_len(linear: LinearData, words: &[i64]) -> AffineData {
    let word = |by: &i64| {
        let index = sum(0, &[(1, VarData::Dim(1))]);
        let (buffer, kind) = (BufferIx(1), WordKindData::I32);
        (
            *by,
            WordData {
                buffer,
                index,
                kind,
            },
        )
    };
    AffineData {
        linear,
        words: words.iter().map(word).collect(),
    }
}

/// Cells of 4 bytes of buffer 0 at `at`, over `bounds` and where `guards` hold.
fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, at: LinearData) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(0),
        offset: with_len(at, &[]),
        width: 4,
    };
    ViewData {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: sum(0, &[]),
    }
}

/// A kernel of 1 to `most` rows that reads `reads`, masks `masked` and shows `shown`.
fn kernel(
    most: i64,
    reads: Vec<ViewData>,
    masked: Vec<ViewData>,
    shown: Vec<ViewData>,
) -> DeclaredKernel {
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads,
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let one = with_len(sum(1, &[]), &[]);
    let input = |view| PortData {
        view,
        members: one.clone(),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    DeclaredKernel {
        contract: ContractData {
            events: vec![event],
            items: one.clone(),
            inputs: shown.into_iter().map(input).collect(),
            body: vec![],
            outputs: vec![],
        },
        ops: vec![],
        codecs: vec![],
        params: vec![(1, most)],
        roles: vec![],
        places: vec![],
        masked,
        own_reads: vec![],
        for_value: vec![],
    }
}

/// Position `j` of 16 of request `r` of 4, 64 bytes from request to request, where `guards` hold.
fn positions(guards: Vec<AffineData>) -> ViewData {
    let at = sum(0, &[(4, VarData::Dim(0)), (64, VarData::Dim(1))]);
    view(vec![sum(16, &[]), sum(4, &[])], guards, at)
}

/// `j < len[r]`, or `len[r] <= j`.
fn below() -> AffineData {
    with_len(sum(-1, &[(-1, VarData::Dim(0))]), &[1])
}

fn past() -> AffineData {
    with_len(sum(0, &[(1, VarData::Dim(0))]), &[-1])
}

#[test]
fn a_masked_cell_outside_of_every_read_is_refused() {
    let masks = |v| check_masked_read(&kernel(8, vec![positions(vec![below()])], vec![v], vec![]));
    let third = with_len(sum(-3, &[(1, VarData::Dim(0))]), &[]);
    assert!(masks(positions(vec![below()])), "the read itself");
    assert!(
        masks(positions(vec![third.clone(), below()])),
        "a part of it"
    );
    assert!(
        !masks(positions(vec![third])),
        "nothing says that it is below the length"
    );
    assert!(
        !masks(positions(vec![past()])),
        "what lies behind the length"
    );
    let mut other = positions(vec![below()]);
    other.cells[0].buffer = BufferIx(2);
    assert!(!masks(other), "a buffer that nobody reads");
    let mut wide = positions(vec![below()]);
    wide.bounds[1] = sum(5, &[]);
    assert!(!masks(wide), "a fifth request");
}

/// The read has a coordinate of one place that the masked view has not, and the condition follows
/// from two.
#[test]
fn a_masked_cell_of_a_read_in_another_form_is_taken() {
    let mut read = positions(vec![below()]);
    read.rank = 3;
    read.bounds.push(sum(1, &[]));
    let reads = vec![read];
    // `j + 2 <= x` and `x < len[r]` for a third coordinate `x`: so `j < len[r]`.
    let mut masked = positions(vec![
        with_len(sum(-2, &[(1, VarData::Dim(2)), (-1, VarData::Dim(0))]), &[]),
        with_len(sum(-1, &[(-1, VarData::Dim(2))]), &[1]),
    ]);
    masked.rank = 3;
    masked.bounds.push(sum(16, &[]));
    assert!(check_masked_read(&kernel(
        8,
        reads.clone(),
        vec![masked.clone()],
        vec![]
    )));
    masked.guards.pop();
    assert!(!check_masked_read(&kernel(8, reads, vec![masked], vec![])));
}

/// Rows of 32 bytes: `rows` are read; an item a row, or `n` items a row, are shown.
#[test]
fn an_input_that_shows_more_rows_than_are_read_is_refused() {
    let read = |rows| view(vec![rows], vec![], sum(0, &[(32, VarData::Dim(0))]));
    let shown = |step| view(vec![sum(0, &[(1, N)])], vec![], sum(0, &[(32, step)]));
    let asks = |most, rows, step| {
        check_rows_shown(&kernel(most, vec![read(rows)], vec![], vec![shown(step)]))
    };
    let item = VarData::Dim(0);
    assert!(
        asks(8, sum(0, &[(1, N)]), item.clone()),
        "as many as there are items"
    );
    assert!(asks(8, sum(8, &[]), item.clone()) && asks(8, sum(9, &[]), item.clone()));
    assert!(!asks(9, sum(8, &[]), item), "a ninth item");
    let pairs = VarData::ItemDiv(2);
    assert!(asks(8, sum(4, &[]), pairs.clone()), "two items a row");
    assert!(!asks(9, sum(4, &[]), pairs.clone()) && !asks(8, sum(3, &[]), pairs));
    // Rows of another size, or of a buffer that nobody reads, are not asked.
    let other = view(
        vec![sum(0, &[(1, N)])],
        vec![],
        sum(0, &[(16, VarData::Dim(0))]),
    );
    assert!(check_rows_shown(&kernel(
        9,
        vec![read(sum(8, &[]))],
        vec![],
        vec![other]
    )));
    assert!(check_rows_shown(&kernel(
        9,
        vec![],
        vec![],
        vec![shown(VarData::Dim(0))]
    )));
}
