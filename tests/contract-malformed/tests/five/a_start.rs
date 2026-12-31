//! What a start says of n34004, whose `masked!` names cells that no launch reads: the contract
//! takes it. The same question that a start asks of each declared kernel (`check_instance`,
//! plan/devices/src/declared.rs).
use coral_plan_contract_builders::*;
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_devices::declared::{check_masked_read, check_rows_shown};
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::normal::normal;
use super::builds::TAKE;
use super::forms;

/// `window` whose launch reads rows up to the captured size, as the texts of today's cards say it.
/// A start shows a mask to be read only where the read's bounds are numbers.
#[part]
pub fn wide<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    l: Launch,
    x: In![F; n, WIDTH],
    len: In![i32; n],
    y: Out![F; n, WIDTH],
) {
    requires![at l: forall |t < ROWS| 0 <= len[t] && len[t] <= WIDTH];
    reads![at l: x[size(F) * (WIDTH * t + e)][t < ROWS, e < WIDTH] where e < len[t]];
    items![n];
    let [row] = ports![x];
    let out: [_; WIDTH] = op("coral/scale", [WIDTH, code(F)], [row]);
    y = out;
}

/// The control: a mask over cells that the launch does read.
#[kernel_contract({ binary: TAKE, WIDTH: 64, on: UNSERVED },)]
pub fn inside<const WIDTH: usize, rows: Live<ROWS>>(io: wide::Buffers<bf16, WIDTH, rows>) {
    let one = launch(
        [ROWS],
        binary {
            x: io.x,
            len: &io.len,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    );
    in_ranges![];
    masked![io.x[size(bf16) * (WIDTH * t + e)][t < ROWS, e < WIDTH] where 3 <= e && e < io.len[t]];
    wide(one, io);
}

/// n34004 with the same bounds: one condition from the control.
#[kernel_contract({ binary: TAKE, WIDTH: 64, on: UNSERVED },)]
pub fn outside<const WIDTH: usize, rows: Live<ROWS>>(io: wide::Buffers<bf16, WIDTH, rows>) {
    let one = launch(
        [ROWS],
        binary {
            x: io.x,
            len: &io.len,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    );
    in_ranges![];
    masked![io.x[size(bf16) * (WIDTH * t + e)][t < ROWS, e < WIDTH] where io.len[t] <= e];
    wide(one, io);
}

/// As a start makes a kernel of a declaration: its lists in order, then `kernel_of`. The masked
/// views, and its two questions.
fn start(d: Result<DeclaredWire, WhyNot>) -> (usize, bool, bool) {
    let d = d.expect("finish() takes it");
    let contract = normal(d.contract.clone()).expect("an order of its facts");
    let x = kernel_of(DeclaredWire { contract, ..d }).expect("a kernel of the declaration");
    (x.masked.len(), check_masked_read(&x), check_rows_shown(&x))
}

#[test]
fn a_start_refuses_a_mask_over_cells_that_no_launch_reads() {
    for size in [[1], [8], [512]] {
        let as_listed = start(forms::masked::said(0, &size));
        let (bad, honest) = (
            start(outside::said(0, &size)),
            start(inside::said(0, &size)),
        );
        println!("{size:?} (masked views, they are read, shown rows are read): n34004 as listed {as_listed:?}; its fault over captured rows {bad:?}; honest mask over captured rows {honest:?}");
        assert!(
            !as_listed.1 && !bad.1,
            "a mask that no launch reads is refused"
        );
        assert_eq!(honest, (1, true, true), "an honest mask is taken");
    }
}
