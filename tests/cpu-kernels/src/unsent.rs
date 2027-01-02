//! Texts that a test asks and no plan runs: three give a card the words of another though each
//! launch is of one card alone (`copied`, `picked`, `stored_over`), and `sent` is the first of them
//! as one call of both cards. `alike_places` is right, and says which rows its call writes: two
//! cards that are alike, each with facts of its own buffers and a library's call of its own.
use coral_kernel_contract_forms::{kernel_contract, part};
use tables::{COPY, LIBRARY, OWN, PICK, SEND};

/// Kernels that exist nowhere: one of a card alone, and a call of all cards.
pub mod tables {
    use coral_plan_schema::binary::BinaryParamKind::{self, I32, Ptr};
    use coral_plan_schema::binary::{Binary, BinaryBarrier, BinaryCall, BinaryCollective, BinaryParam};

    const fn p(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
        BinaryParam {
            name,
            kind,
            field: None,
            range32: false,
            multiple_of: 1,
        }
    }

    /// A kernel of one card, from `x` to `out`.
    pub const COPY: Binary = Binary {
        entry: "copy",
        call: BinaryCall::Code,
        block: [1, 1, 1],
        consts: &[],
        tune: &[],
        texts: &[],
        picks: &[],
        masks: &[],
        params: &[p("x", Ptr), p("out", Ptr)],
        structs: &[],
    };
    /// A kernel of one card that finds its rows of `x` by a table.
    pub const PICK: Binary = Binary {
        entry: "pick",
        params: &[p("x", Ptr), p("table", Ptr), p("out", Ptr)],
        ..COPY
    };
    /// A kernel of one card on one buffer.
    pub const OWN: Binary = Binary {
        entry: "own",
        params: &[p("buffer", Ptr), p("rank", I32)],
        ..COPY
    };
    /// A library's call of one card.
    pub const LIBRARY: Binary = Binary {
        entry: "library",
        call: BinaryCall::MatmulLib,
        params: &[p("x", Ptr), p("table", Ptr), p("made", Ptr), p("out", Ptr)],
        ..COPY
    };
    /// The first as a call of all cards.
    pub const SEND: Binary = Binary {
        entry: "send",
        call: BinaryCall::Collective(BinaryCollective {
            code: 0,
            barrier: BinaryBarrier::Full,
        }),
        ..COPY
    };
}

/// Each card has its own rows and card 0's, added up.
#[part]
pub fn to_all<const WORLD: usize, const W: usize, n: Live<ROWS>>(
    x: In![i32; n, W],
    out: Out![i32; n, W],
) {
    items![n];
    let rows = each![q < WORLD: port![live_rows(x.on(q))]];
    for q in 0..WORLD {
        out.on(q) = op("coral/add", [W], [rows.nth(0), rows.nth(q)]);
    }
}

/// A launch on each card alone.
#[kernel_contract(ranks = WORLD, { run: COPY, WORLD: 2, W: 8, MOST: 64, on: TEST })]
pub fn copied<const WORLD: usize, const W: usize, const MOST: usize, rows: Live<ROWS>>(
    io: to_all::Buffers<WORLD, W, rows>,
) {
    let copied = each![q < WORLD: launch_on(
        q,
        [1],
        run {
            x: &io.x.on(q),
            out: &mut io.out.on(q),
        },
    )];
    to_all(io);
    in_ranges![];
    requires![at copied: ROWS <= MOST];
}

/// One call of both cards.
#[kernel_contract(ranks = WORLD, { run: SEND, WORLD: 2, W: 8, MOST: 64, on: TEST })]
pub fn sent<const WORLD: usize, const W: usize, const MOST: usize, rows: Live<ROWS>>(
    io: to_all::Buffers<WORLD, W, rows>,
) {
    let sent = call(
        run,
        each![q < WORLD: { x: &io.x.on(q), out: &mut io.out.on(q) }],
    );
    to_all(io);
    in_ranges![];
    requires![at sent: ROWS <= MOST];
}

/// Each card has its own first rows and those of card 0 that card 0's table names, added up.
#[part]
pub fn at_places<const WORLD: usize, const W: usize, const CAP: usize, n: Live<REQS>>(
    each_picked: Launches,
    x: In![f32; CAP],
    table: In![i32; REQS],
    out: Out![f32; n, W],
) {
    items![n];
    let row = port![x.on(0)[size(f32) * (W * table.on(0)[r] + j)][r < n, _ < 1, j < W] members 1];
    let own =
        each![q < WORLD: port![x.on(q)[size(f32) * (W * r + j)][r < n, _ < 1, j < W] members 1]];
    for q in 0..WORLD {
        requires![at each_picked.nth(q): forall |r < REQS| 0 <= table.on(q)[r] && table.on(q)[r] < REQS];
        out.on(q) = op("coral/add", [W], [row, own.nth(q)]);
    }
}

/// A launch on each card alone.
#[kernel_contract(ranks = WORLD, { run: PICK, WORLD: 2, W: 8, CAP: 4096, MOST: 64, on: TEST })]
pub fn picked<
    const WORLD: usize,
    const W: usize,
    const CAP: usize,
    const MOST: usize,
    requests: Live<REQS>,
>(
    io: at_places::Buffers<WORLD, W, CAP, requests>,
) {
    let picked = each![q < WORLD: launch_on(
        q,
        [1],
        run {
            x: &io.x.on(q),
            table: &io.table.on(q),
            out: &mut io.out.on(q),
        },
    )];
    at_places(picked.clone(), io);
    in_ranges![];
    requires![at picked: REQS <= MOST];
}

/// Each card has card 0's words in its own place.
#[part]
pub fn in_place<const WORLD: usize, n: Live<ROWS>>(each_stored: Launches, part: InOut![i32; n]) {
    items![n];
    let first = port![live_rows(part.on(0))];
    for q in 0..WORLD {
        requires![at each_stored.nth(q): 0 <= part.on(q)[0]];
        part.on(q) = first;
    }
}

/// A launch on each card alone.
#[kernel_contract(ranks = WORLD, { run: OWN, WORLD: 2, MOST: 64, on: TEST })]
pub fn stored_over<const WORLD: usize, const MOST: usize, rows: Live<ROWS>>(
    io: in_place::Buffers<WORLD, rows>,
) {
    let stored = each![q < WORLD: launch_on(
        q,
        [1],
        run {
            buffer: both(io.part.on(q)),
            rank: 0,
        },
    )];
    in_place(stored.clone(), io);
    in_ranges![];
    requires![at stored: ROWS <= MOST];
}

/// A row for each request, at the place that the table names.
#[part]
pub fn at_named_places<const W: usize, const CAP: usize, n: Live<REQS>>(
    listed: Launch,
    moved: Launch,
    x: In![f32; n, W],
    table: In![i32; REQS],
    out: Out![f32; CAP],
) {
    items![n];
    requires![at [listed, moved]: forall |r < REQS| 0 <= table[r] && table[r] < REQS];
    writes![at moved: out[size(f32) * (W * table[r] + j)][r < REQS, _ < 1, j < W]];
    let row = port![live_rows(x)];
    output![out[size(f32) * (W * table[r] + j)][r < n, _ < 1, j < W]] = row;
}

/// A launch and a library's call on each card, with a list that the one makes for the other.
#[kernel_contract(alike = WORLD, { list: PICK, move_: LIBRARY, WORLD: 2, W: 8, CAP: 4096, MOST: 64, on: TEST })]
pub fn alike_places<
    const WORLD: usize,
    const W: usize,
    const CAP: usize,
    const MOST: usize,
    requests: Live<REQS>,
>(
    io: at_named_places::Buffers<W, CAP, requests>,
    made: Scratch![i32; REQS],
) {
    let listed = launch(
        [1],
        list {
            x: &io.x,
            table: &io.table,
            out: &mut made,
        },
    );
    let moved = call(move_ {
        x: &io.x,
        table: &io.table,
        made: &made,
        out: io.out,
    })
    .after(listed);
    ensures![at listed: forall |r < REQS| 0 <= made[r] && made[r] < REQS];
    at_named_places(listed, moved, io);
    in_ranges![];
    requires![at [listed, moved]: REQS <= MOST];
}
