//! The five and their twins in the new form.
use super::builds::{LIST, SCALE, TAKE, USE};
use coral_plan_contract_builders::*;
use coral_kernel_contract_forms::{kernel_contract, part};

#[part]
pub fn copy<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    x: In![F; n, WIDTH],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let [row] = ports![x];
    let out: [_; WIDTH] = op("coral/scale", [WIDTH, code(F)], [row]);
    y = out;
}

#[part]
pub fn picked_rows<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    x: In![F; ROWS, WIDTH],
    perm: In![i32; ROWS],
    y: Out![F; n, WIDTH],
) {
    items![n];
    let v = port![x[size(F) * (WIDTH * perm[t] + e)][t < n, _ < 1, e < WIDTH] members 1];
    let out: [_; WIDTH] = op("coral/scale", [WIDTH, code(F)], [v]);
    y = out;
}

/// n34001: the output is given to the launch as one that it reads. No launch writes it.
#[kernel_contract({ binary: SCALE, WIDTH: 64, on: UNSERVED },)]
pub fn out_seen<const WIDTH: usize, rows: Live<ROWS>>(io: copy::Buffers<bf16, WIDTH, rows>) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            y: &io.y,
            rows: ROWS,
            width: WIDTH,
        },
    );
    in_ranges![];
    copy(io);
}

#[kernel_contract({ binary: SCALE, WIDTH: 64, on: UNSERVED },)]
pub fn out_written<const WIDTH: usize, rows: Live<ROWS>>(io: copy::Buffers<bf16, WIDTH, rows>) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    );
    in_ranges![];
    copy(io);
}

/// n34002: the first launch writes the part's input. The part says that it holds what stood there
/// before.
#[kernel_contract({ binary: SCALE, WIDTH: 64, on: UNSERVED },)]
pub fn mut_in<const WIDTH: usize, rows: Live<ROWS>>(
    io: copy::Buffers<bf16, WIDTH, rows>,
    seed: In![i32; ROWS],
) {
    let first = launch(
        [ROWS],
        binary {
            x: &seed,
            y: &mut io.x,
            rows: ROWS,
            width: WIDTH,
        },
    );
    launch(
        [ROWS],
        binary {
            x: &io.x,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    )
    .after(first);
    in_ranges![];
    requires![at first: forall |t < ROWS| 0 <= seed[t]];
    copy(io);
}

#[kernel_contract({ binary: SCALE, WIDTH: 64, on: UNSERVED },)]
pub fn mut_other<const WIDTH: usize, rows: Live<ROWS>>(
    io: copy::Buffers<bf16, WIDTH, rows>,
    seed: In![i32; ROWS],
    other: Unread![bf16; ROWS, WIDTH],
) {
    let first = launch(
        [ROWS],
        binary {
            x: &seed,
            y: &mut other,
            rows: ROWS,
            width: WIDTH,
        },
    );
    launch(
        [ROWS],
        binary {
            x: &io.x,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    )
    .after(first);
    in_ranges![];
    requires![at first: forall |t < ROWS| 0 <= seed[t]];
    copy(io);
}

/// n34005: the port finds its rows by the words of `perm`, and no fact says how far they go.
#[kernel_contract({ binary: TAKE, WIDTH: 64, on: UNSERVED },)]
pub fn unread_words<const WIDTH: usize, rows: Live<ROWS>>(
    io: picked_rows::Buffers<bf16, WIDTH, rows>,
) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            len: &io.perm,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    );
    in_ranges![];
    picked_rows(io);
}

#[kernel_contract({ binary: TAKE, WIDTH: 64, on: UNSERVED },)]
pub fn bounded_words<const WIDTH: usize, rows: Live<ROWS>>(
    io: picked_rows::Buffers<bf16, WIDTH, rows>,
) {
    let one = launch(
        [ROWS],
        binary {
            x: &io.x,
            len: &io.perm,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    );
    in_ranges![];
    requires![at one: forall |t < ROWS| 0 <= io.perm[t] && io.perm[t] < ROWS];
    picked_rows(io);
}

#[part]
pub fn window<F: Format, const WIDTH: usize, n: Live<ROWS>>(
    l: Launch,
    x: In![F; n, WIDTH],
    len: In![i32; n],
    y: Out![F; n, WIDTH],
) {
    requires![at l: forall |t < n| 0 <= len[t] && len[t] <= WIDTH];
    reads![at l: x[size(F) * (WIDTH * t + e)][t < n, e < WIDTH] where e < len[t]];
    items![n];
    let [row] = ports![x];
    let out: [_; WIDTH] = op("coral/scale", [WIDTH, code(F)], [row]);
    y = out;
}

/// n34003: launch 1 runs once and leaves a bound of `mark`, and says of `order` what launch 3
/// writes over.
#[kernel_contract({ list: LIST, take: USE, WIDTH: 64, on: UNSERVED },)]
pub fn kept<const WIDTH: usize, rows: Live<ROWS>>(
    io: copy::Buffers<bf16, WIDTH, rows>,
    order: Scratch![i32; ROWS],
    mark: Scratch![i32; ROWS],
    other: Scratch![i32; ROWS],
) {
    let made = launch(
        [ROWS],
        list {
            order: &mut order,
            mark: &mut mark,
            rows: ROWS,
        },
    );
    let used = launch(
        [ROWS],
        take {
            x: &io.x,
            order: &order,
            mark: &mark,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    )
    .after(made);
    launch(
        [ROWS],
        list {
            order: &mut order,
            mark: &mut other,
            rows: ROWS,
        },
    )
    .after(used);
    in_ranges![];
    once![at made: forall |t < ROWS| 0 <= mark[t]];
    ensures![at made: forall |t < ROWS| 0 <= order[t]];
    requires![at used: forall |t < ROWS| 0 <= order[t], forall |t < ROWS| 0 <= mark[t]];
    copy(io);
}

#[kernel_contract({ list: LIST, take: USE, WIDTH: 64, on: UNSERVED },)]
pub fn kept_twin<const WIDTH: usize, rows: Live<ROWS>>(
    io: copy::Buffers<bf16, WIDTH, rows>,
    order: Scratch![i32; ROWS],
    mark: Scratch![i32; ROWS],
) {
    let made = launch(
        [ROWS],
        list {
            order: &mut order,
            mark: &mut mark,
            rows: ROWS,
        },
    );
    let used = launch(
        [ROWS],
        take {
            x: &io.x,
            order: &order,
            mark: &mark,
            y: &mut io.y,
            rows: ROWS,
            width: WIDTH,
        },
    )
    .after(made);
    in_ranges![];
    once![at made: forall |t < ROWS| 0 <= mark[t], forall |t < ROWS| 0 <= order[t]];
    requires![at used: forall |t < ROWS| 0 <= order[t], forall |t < ROWS| 0 <= mark[t]];
    copy(io);
}

/// n34004: cells that no launch reads are said to be loaded and to count for nothing.
#[kernel_contract({ binary: TAKE, WIDTH: 64, on: UNSERVED },)]
pub fn masked<const WIDTH: usize, rows: Live<ROWS>>(io: window::Buffers<bf16, WIDTH, rows>) {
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
    masked![io.x[size(bf16) * (WIDTH * t + e)][t < rows, e < WIDTH] where io.len[t] <= e];
    window(one, io);
}

#[kernel_contract({ binary: TAKE, WIDTH: 64, on: UNSERVED },)]
pub fn masked_twin<const WIDTH: usize, rows: Live<ROWS>>(io: window::Buffers<bf16, WIDTH, rows>) {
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
    window(one, io);
}
