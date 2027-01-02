//! **The two kernels over pages**: one puts each row of a record into its place in the pages, and
//! one is an attention that reads the rows of a request there. One function writes the contract of
//! each ([`contract`]), in the plan's numbers and in the kernel's own, as in [`crate::kernels`].
//!
//! Row `j` of request `s` lies in page `table[C s + j / P]`, in its row `j % P`, for `P` rows a
//! page and `C` pages a request. The rows `starts[s] .. starts[s + 1]` of a record are those of
//! request `s`, and with them it has `lens[s]` rows. Coral's session writes these tables. The plan
//! check knows this way to read pages by its form, so the facts here are written in that form.
use crate::device::Memory;
use crate::kernels::{F32, F32_BYTES, FORMATS, I64, U32, Work, linear, number, plain, whole};
use crate::model::LONGEST;
use coral::author::kernel::{contract_of, DeclaredKernel, DeclaredOp, RegisteredSpec, RoleData};
use coral::author::session::file_digest;
use coral::model::ops;
use coral::plan::catalog::{
    AffineWire, ArgWire, AssertWire, BindingWire, BodyNodeWire, BufferIxWire, BufferRoleWire,
    BuiltWire, CellWire, ContractWire, DeclarationOriginWire, EventWire, FamilyWire, LaunchWire,
    LinearWire, NeedWire, NodeIdWire, OpModeWire, OperandWire, OriginPlaceWire, OutputWire,
    ParamIxWire, PinWire, PortWire, TargetWire, VarWire, ViewWire, WordKindWire, WordWire,
};

// The buffers. The first is the rows that come in, the second the pages.
const ROWS_IN: BufferIxWire = BufferIxWire(0);
const PAGES: BufferIxWire = BufferIxWire(1);
/// The result of the attention, or the place of each row in the pages.
const THIRD: BufferIxWire = BufferIxWire(2);
const TABLE: BufferIxWire = BufferIxWire(3);
const LENS: BufferIxWire = BufferIxWire(4);
const STARTS: BufferIxWire = BufferIxWire(5);

// The coordinates of a read of pages: the row, the place in the request, the number, the request,
// the page of the request and the row in the page.
const ROW: VarWire = VarWire::Dim(0);
const PLACE: VarWire = VarWire::Dim(1);
const NUMBER: VarWire = VarWire::Dim(2);
const REQUEST: VarWire = VarWire::Dim(3);
const PAGE: VarWire = VarWire::Dim(4);
const IN_PAGE: VarWire = VarWire::Dim(5);

/// A kernel over pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PageKernel {
    /// Puts each row into its place in the pages.
    Keep,
    /// `coral/attention` with one head, over the rows of a request up to the row's own.
    Attend,
}

/// Both.
pub const PAGE_KERNELS: [PageKernel; 2] = [PageKernel::Keep, PageKernel::Attend];

impl PageKernel {
    /// Its name, whose digest names its code.
    pub fn name(self) -> &'static str {
        match self {
            PageKernel::Keep => "external.session/keep",
            PageKernel::Attend => "external.session/attend",
        }
    }

    /// The digest that a launch names it by.
    pub fn digest(self) -> [u8; 32] {
        file_digest(self.name().as_bytes())
    }

    /// What it does.
    pub fn work(self) -> Work {
        match self {
            PageKernel::Keep => keep,
            PageKernel::Attend => attend,
        }
    }

    /// What it does with which operator's value, and how many words that operator has.
    pub fn covers(self) -> (OpModeWire, &'static str, usize) {
        match self {
            PageKernel::Keep => (OpModeWire::Store(1), ops::LOOKUP, 3),
            PageKernel::Attend => (OpModeWire::Compute, ops::ATTENTION, 8),
        }
    }
}

/// The sizes of a kernel over pages.
#[derive(Clone, Copy)]
struct Sizes {
    /// Numbers of a row.
    len: u64,
    /// Rows and requests of a record.
    rows: u64,
    requests: u64,
    /// Rows and bytes of a page.
    page_rows: u64,
    page_bytes: u64,
    /// Requests in the block table.
    slots: u64,
}

impl Sizes {
    fn words(&self) -> [u64; 6] {
        [
            self.len,
            self.rows,
            self.requests,
            self.page_rows,
            self.page_bytes,
            self.slots,
        ]
    }

    fn of(words: [u64; 6]) -> Option<Sizes> {
        let [len, rows, requests, page_rows, page_bytes, slots] = words;
        let small = words.iter().all(|n| (1..=1 << 16).contains(n));
        let whole = small && LONGEST.is_multiple_of(page_rows);
        (whole && page_bytes >= F32_BYTES * len * page_rows).then_some(Sizes {
            len,
            rows,
            requests,
            page_rows,
            page_bytes,
            slots,
        })
    }

    /// The pages of the longest request.
    fn entries(&self) -> u64 {
        LONGEST / self.page_rows
    }

    /// The bytes of each buffer. The pages are as many as the plan says.
    fn buffers(&self, k: PageKernel) -> [Option<u64>; 6] {
        let rows = F32_BYTES * self.len * self.rows;
        let third = if k == PageKernel::Keep {
            8 * self.rows
        } else {
            rows
        };
        let tables = [
            self.slots * self.entries(),
            self.requests,
            self.requests + 1,
        ];
        let [table, lens, starts] = tables.map(|n| Some(4 * n));
        [Some(rows), None, Some(third), table, lens, starts]
    }
}

/// Which numbers a contract has: the plan's, or the kernel's own.
struct Numbers {
    op: u64,
    formats: [u64; 4],
    /// The parameters that count the rows, the requests and the pages.
    rows: ParamIxWire,
    requests: ParamIxWire,
    pages: ParamIxWire,
    rank: u64,
    device: u64,
}

/// A kernel's own numbers.
const OWN: Numbers = Numbers {
    op: 0,
    formats: [0, 1, 2, 3],
    rows: ParamIxWire(0),
    requests: ParamIxWire(1),
    pages: ParamIxWire(2),
    rank: 0,
    device: 0,
};

/// `args`: the rows that come in, the pages, the place of each row; then the numbers of a row, the
/// rows of a page and its bytes. A row with a place below 0 is no request's.
fn keep(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    let [from, pages, places, len, page_rows, page_bytes] = *args else {
        return None;
    };
    let long = F32_BYTES * len;
    for t in 0..rows as u64 {
        let place = i64::from_le_bytes(memory.read(places + 8 * t, 8)?.try_into().ok()?);
        let Ok(place) = u64::try_from(place) else {
            continue;
        };
        let row = memory.read(from + long * t, long as usize)?.to_vec();
        let page = pages + page_bytes * (place / page_rows);
        memory.write(page + long * (place % page_rows), &row)?;
    }
    Some(())
}

/// `args`: the rows that come in, the pages, the result, the three tables; then the requests, the
/// numbers of a row, the pages of a request, the rows of a page and its bytes. A row that is no
/// request's gets zeros.
fn attend(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    let [from, pages, out, table, lens, starts, requests, len, entries, page_rows, page_bytes] =
        *args
    else {
        return None;
    };
    let long = F32_BYTES * len;
    let word = |m: &Memory, at: u64| {
        let bytes = m.read(at, 4)?.try_into().ok()?;
        u64::try_from(i32::from_le_bytes(bytes)).ok()
    };
    let floats = |m: &Memory, at: u64| -> Option<Vec<f64>> {
        let bytes = m.read(at, long as usize)?.as_chunks::<4>().0;
        Some(
            bytes
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
        )
    };
    for t in 0..rows as u64 {
        let mut seen = vec![];
        for s in 0..requests {
            let end = word(memory, starts + 4 * (s + 1))?;
            if !(word(memory, starts + 4 * s)?..end).contains(&t) {
                continue;
            }
            for j in 0..(word(memory, lens + 4 * s)? + t + 1).checked_sub(end)? {
                let page = word(memory, table + 4 * (entries * s + j / page_rows))?;
                seen.push(floats(
                    memory,
                    pages + page_bytes * page + long * (j % page_rows),
                )?);
            }
        }
        let query = floats(memory, from + long * t)?;
        let row: Vec<u8> = crate::with_pages::attended(&query, &seen)
            .into_iter()
            .flat_map(|x| (x as f32).to_le_bytes())
            .collect();
        memory.write(out + long * t, &row)?;
    }
    Some(())
}

fn times(k: u64, v: VarWire) -> (i64, VarWire) {
    (k as i64, v)
}

/// `constant + k * p`.
fn of_param(constant: i64, k: i64, p: ParamIxWire) -> LinearWire {
    linear(constant, vec![(k, VarWire::Param(p))])
}

fn affine(linear: LinearWire, words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire { linear, words }
}

/// Word `more + d` of a table.
fn at(table: BufferIxWire, d: VarWire, more: i64) -> WordWire {
    WordWire {
        buffer: table,
        index: linear(more, vec![(1, d)]),
        kind: WordKindWire::I32,
    }
}

/// `conclusion >= 0` for each value of coordinate 0 below `bound`.
fn each(bound: LinearWire, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion,
    }
}

/// `len` numbers of `width` bytes for each of `rows` rows, one row behind the other.
fn dense(b: BufferIxWire, (len, width): (u64, u64), rows: LinearWire, codec: u64) -> ViewWire {
    let offset = linear(0, vec![times(width * len, ROW), times(width, NUMBER)]);
    let cell = || CellWire {
        buffer: b,
        offset: plain(offset.clone()),
        width,
    };
    ViewWire {
        rank: 3,
        bounds: vec![rows, whole(1), whole(len)],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: whole(0),
    }
}

/// The request of a row: the one whose rows of the record hold it.
fn own_request(n: &Numbers) -> PinWire {
    PinWire {
        guards: vec![
            affine(
                linear(0, vec![(1, ROW)]),
                vec![(-1, at(STARTS, REQUEST, 0))],
            ),
            affine(
                linear(-1, vec![(-1, ROW)]),
                vec![(1, at(STARTS, REQUEST, 1))],
            ),
        ],
        count: of_param(0, 1, n.requests),
    }
}

/// `lens[s] - starts[s + 1] + t + more`, and `terms`: with `more` 1 the rows that row `t` sees.
fn up_to_row(more: i64, terms: Vec<(i64, VarWire)>) -> AffineWire {
    let terms = [(1, ROW)].into_iter().chain(terms).collect();
    let words = vec![(1, at(LENS, REQUEST, 0)), (-1, at(STARTS, REQUEST, 1))];
    affine(linear(more, terms), words)
}

/// The rows of the pages at the places that `guards` leave, each found by the block table.
fn kept_rows(
    z: &Sizes,
    (rows, requests): (LinearWire, LinearWire),
    mut guards: Vec<AffineWire>,
    codec: u64,
) -> ViewWire {
    let split = |sign: i64| {
        let page = -sign * z.page_rows as i64;
        plain(linear(
            0,
            vec![(sign, PLACE), (page, PAGE), (-sign, IN_PAGE)],
        ))
    };
    guards.extend([split(1), split(-1)]);
    let page = WordWire {
        buffer: TABLE,
        index: linear(0, vec![times(z.entries(), REQUEST), (1, PAGE)]),
        kind: WordKindWire::I32,
    };
    let in_page = vec![times(F32_BYTES * z.len, IN_PAGE), times(F32_BYTES, NUMBER)];
    let cell = || CellWire {
        buffer: PAGES,
        offset: affine(
            linear(0, in_page.clone()),
            vec![(z.page_bytes as i64, page.clone())],
        ),
        width: F32_BYTES,
    };
    let sizes = [LONGEST, z.len].map(whole);
    ViewWire {
        rank: 6,
        bounds: [rows]
            .into_iter()
            .chain(sizes)
            .chain([requests, whole(z.entries()), whole(z.page_rows)])
            .collect(),
        guards,
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: whole(0),
    }
}

/// What the attention relies on in the tables. Each page number is a page. A length is no longer
/// than the longest request, and holds the request's rows of this record. The starts begin at 0,
/// never fall, and end at the number of the rows, so that each row has one request.
fn table_facts(z: &Sizes, n: &Numbers) -> Vec<AssertWire> {
    let (zero, requests) = (|| whole(0), || whole(z.requests));
    let (live, rows) = (|| of_param(0, 1, n.requests), |k| of_param(0, k, n.rows));
    let entries = whole(z.slots * z.entries());
    let once = |linear, word| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: affine(linear, vec![word]),
    };
    let start = |index| WordWire {
        buffer: STARTS,
        index,
        kind: WordKindWire::I32,
    };
    let mut facts = vec![
        each(
            entries.clone(),
            affine(zero(), vec![(1, at(TABLE, ROW, 0))]),
        ),
        each(
            entries,
            affine(of_param(-1, 1, n.pages), vec![(-1, at(TABLE, ROW, 0))]),
        ),
        each(requests(), affine(zero(), vec![(1, at(LENS, ROW, 0))])),
        each(
            requests(),
            affine(whole(LONGEST), vec![(-1, at(LENS, ROW, 0))]),
        ),
        once(zero(), (1, start(zero()))),
        once(zero(), (-1, start(zero()))),
    ];
    for end in [live(), requests()] {
        facts.push(once(rows(-1), (1, start(end.clone()))));
        facts.push(once(rows(1), (-1, start(end))));
    }
    let steps = vec![(1, at(STARTS, ROW, 1)), (-1, at(STARTS, ROW, 0))];
    let new_rows = vec![
        (1, at(LENS, ROW, 0)),
        (-1, at(STARTS, ROW, 1)),
        (1, at(STARTS, ROW, 0)),
    ];
    facts.extend([
        each(requests(), affine(zero(), steps)),
        each(requests(), affine(zero(), vec![(1, at(STARTS, ROW, 0))])),
        each(live(), affine(zero(), new_rows)),
        each(live(), affine(rows(1), vec![(-1, at(STARTS, ROW, 1))])),
    ]);
    facts
}

/// `constant + terms + sign * place`, for the place of row `t` in the pages.
fn with_place(linear_part: LinearWire, sign: i64) -> AffineWire {
    let place = WordWire {
        kind: WordKindWire::I64,
        ..at(THIRD, ROW, 0)
    };
    affine(linear_part, vec![(sign, place)])
}

/// Where row `t` is kept: coordinates row, 0, number, page `q` and row in the page `r`, with
/// `P q + r` its place.
fn kept_at(z: &Sizes, n: &Numbers) -> ViewWire {
    let (page, in_page) = (|| VarWire::Dim(3), || VarWire::Dim(4));
    let rows = z.page_rows as i64;
    let offset = vec![
        times(z.page_bytes, page()),
        times(F32_BYTES * z.len, in_page()),
        times(F32_BYTES, NUMBER),
    ];
    let cell = || CellWire {
        buffer: PAGES,
        offset: plain(linear(0, offset.clone())),
        width: F32_BYTES,
    };
    ViewWire {
        rank: 5,
        bounds: vec![
            of_param(0, 1, n.rows),
            whole(1),
            whole(z.len),
            of_param(0, 1, n.pages),
            whole(z.page_rows),
        ],
        guards: vec![
            with_place(whole(0), 1),
            with_place(linear(0, vec![(rows, page()), (1, in_page())]), -1),
            with_place(linear(0, vec![(-rows, page()), (-1, in_page())]), 1),
        ],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: n.formats[F32],
        lane: whole(0),
    }
}

/// What the write relies on: each place is one of a page and no two rows have the same; a row
/// behind the last has none; no row takes a place that a request held before the record; and the
/// place of a row is the one that the block table gives it.
fn place_facts(z: &Sizes, n: &Numbers) -> Vec<AssertWire> {
    let (rows, live) = (z.page_rows as i64, || of_param(0, 1, n.rows));
    let has_place = || vec![with_place(whole(0), 1)];
    let behind = WordWire {
        buffer: THIRD,
        index: linear(0, vec![(1, ROW), (1, VarWire::Param(n.rows))]),
        kind: WordKindWire::I64,
    };
    let page_of = |s: VarWire, p: VarWire| WordWire {
        buffer: TABLE,
        index: linear(0, vec![times(z.entries(), s), (1, p)]),
        kind: WordKindWire::I32,
    };
    // Coordinates: the request, its page, the row in the page.
    let held = FamilyWire {
        rank: 3,
        bounds: vec![
            of_param(0, 1, n.requests),
            whole(z.entries()),
            whole(z.page_rows),
        ],
        guards: vec![affine(
            linear(-1, vec![(-rows, VarWire::Dim(1)), (-1, VarWire::Dim(2))]),
            vec![
                (1, at(LENS, ROW, 0)),
                (-1, at(STARTS, ROW, 1)),
                (1, at(STARTS, ROW, 0)),
            ],
        )],
        value: affine(
            linear(0, vec![(1, VarWire::Dim(2))]),
            vec![(rows, page_of(ROW, VarWire::Dim(1)))],
        ),
    };
    // Coordinates: the row, its request, the page of the request, the row in the page.
    let (s, p, r) = (|| VarWire::Dim(1), || VarWire::Dim(2), || VarWire::Dim(3));
    let its_place = |sign: i64| {
        let ends = |sign: i64| vec![(-sign, at(LENS, s(), 0)), (sign, at(STARTS, s(), 1))];
        let there = |sign: i64| match sign {
            1 => linear(0, vec![(rows, p()), (1, r()), (-1, ROW)]),
            _ => linear(0, vec![(1, ROW), (-rows, p()), (-1, r())]),
        };
        let place = with_place(linear(0, vec![(-sign, r())]), sign)
            .words
            .remove(0);
        let page = (-sign * rows, page_of(s(), p()));
        AssertWire::AllHold {
            rank: 4,
            bounds: vec![
                live(),
                of_param(0, 1, n.requests),
                whole(z.entries()),
                whole(z.page_rows),
            ],
            guards: vec![
                affine(linear(0, vec![(1, ROW)]), vec![(-1, at(STARTS, s(), 0))]),
                affine(linear(-1, vec![(-1, ROW)]), vec![(1, at(STARTS, s(), 1))]),
                affine(there(1), ends(1)),
                affine(there(-1), ends(-1)),
            ],
            conclusion: affine(
                linear(0, vec![(-sign, r())]),
                if sign == 1 {
                    vec![place, page]
                } else {
                    vec![page, place]
                },
            ),
        }
    };
    vec![
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![live()],
            guards: has_place(),
            conclusion: with_place(of_param(-1, rows, n.pages), -1),
        },
        AssertWire::Distinct {
            rank: 1,
            bounds: vec![live()],
            guards: has_place(),
            value: with_place(whole(0), 1),
        },
        each(
            of_param(z.rows as i64, -1, n.rows),
            affine(linear(-1, vec![]), vec![(-1, behind)]),
        ),
        AssertWire::Apart {
            left: FamilyWire {
                rank: 1,
                bounds: vec![live()],
                guards: has_place(),
                value: with_place(whole(0), 1),
            },
            right: held,
        },
        its_place(1),
        its_place(-1),
    ]
}

/// Every word of a table: the bytes that a kernel loads from it.
fn table(b: BufferIxWire, words: u64, format: usize, n: &Numbers) -> ViewWire {
    dense(b, (1, FORMATS[format].1), whole(words), n.formats[format])
}

/// **The contract of kernel `k`**, in the numbers `n`: one launch.
fn contract(k: PageKernel, z: &Sizes, n: &Numbers) -> ContractWire {
    let (keep, live) = (k == PageKernel::Keep, || of_param(0, 1, n.rows));
    let f32 = n.formats[F32];
    let rows = |b, count| dense(b, (z.len, F32_BYTES), count, f32);
    let port = |view, members, pin| PortWire {
        view: ViewWire {
            write_units: vec![],
            ..view
        },
        members,
        zero: vec![],
        mirror: None,
        pin,
    };
    let mut inputs = vec![port(rows(ROWS_IN, live()), number(1), None)];
    let mut reads = vec![rows(ROWS_IN, whole(z.rows))];
    if keep {
        reads.push(table(THIRD, z.rows, I64, n));
    } else {
        // The keys and the values are the same rows.
        for _ in 0..2 {
            let mut guards = own_request(n).guards;
            guards.push(up_to_row(0, vec![(-1, PLACE)]));
            let seen = kept_rows(z, (live(), of_param(0, 1, n.requests)), guards, f32);
            inputs.push(port(seen, up_to_row(1, vec![]), Some(own_request(n))));
        }
        let below = affine(
            linear(-1, vec![(-1, PLACE)]),
            vec![(1, at(LENS, REQUEST, 0))],
        );
        reads.push(kept_rows(
            z,
            (whole(z.rows), whole(z.requests)),
            vec![below],
            f32,
        ));
        let words = [z.requests * z.entries(), z.requests, z.requests + 1];
        let tables = [TABLE, LENS, STARTS].into_iter().zip(words);
        reads.extend(tables.map(|(b, words)| table(b, words, U32, n)));
    }
    let (writes, result) = if keep {
        (kept_at(z, n), kept_at(z, n))
    } else {
        (rows(THIRD, whole(z.rows)), rows(THIRD, live()))
    };
    let (pointers, scalars) = if keep {
        (3, vec![z.len, z.page_rows, z.page_bytes])
    } else {
        (
            6,
            vec![z.requests, z.len, z.entries(), z.page_rows, z.page_bytes],
        )
    };
    let pointers = (0..pointers).map(|b| ArgWire::Ptr {
        buffer: BufferIxWire(b),
        offset: number(0),
    });
    let scalars = scalars.into_iter().map(|w| ArgWire::Scalar {
        value: number(w),
        width: 8,
    });
    let launch = LaunchWire {
        kernel: 0,
        rank: n.rank,
        device: n.device,
        digest: k.digest().to_vec(),
        grid: vec![number(z.rows), number(1), number(1)],
        block: vec![number(1); 3],
        peer: None,
        comm: None,
        args: pointers.chain(scalars).collect(),
    };
    let attended = || BodyNodeWire {
        op: n.op,
        args: (0..3).map(OperandWire::Input).collect(),
        len: number(z.len),
    };
    ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads,
            writes: vec![writes],
            int_pre: if keep {
                place_facts(z, n)
            } else {
                table_facts(z, n)
            },
            int_post: vec![],
        }],
        items: plain(live()),
        inputs,
        body: if keep { vec![] } else { vec![attended()] },
        outputs: vec![OutputWire {
            view: result,
            source: if keep {
                OperandWire::Input(0)
            } else {
                OperandWire::Body(0)
            },
            live: if keep {
                vec![with_place(whole(0), 1)]
            } else {
                vec![]
            },
            pin: None,
        }],
    }
}

/// The contract of `k` for what a plan needs, and which declaration it is.
pub(crate) fn built(k: PageKernel, need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let asked = need.ops.first().ok_or("the need has no operator")?;
    let kept = need
        .state_layout
        .ok_or("the need does not say how rows are kept")?;
    let words = &need
        .op_spec(asked)
        .ok_or("an operator without its row")?
        .attributes;
    if k == PageKernel::Attend && **words != crate::with_pages::attention_words(asked.len) {
        return Err("an attention that this kernel does not compute");
    }
    let sizes = Sizes::of([
        asked.len,
        need.bucket.tokens,
        need.bucket.requests,
        kept.cells_per_unit,
        kept.unit_stride_bytes,
        kept.max_requests,
    ]);
    let z = sizes.ok_or("sizes that the kernel is not made for")?;
    let mut formats = [0; 4];
    for (at, (id, _)) in formats.iter_mut().zip(FORMATS) {
        *at = need
            .codec(id, &[])
            .ok_or("the plan lacks a number format of the kernel")?;
    }
    let count = |role| {
        need.param(role)
            .ok_or("the plan does not count its rows or its pages")
    };
    let n = Numbers {
        op: asked.op,
        formats,
        rows: count("rows")?,
        requests: count("requests")?,
        pages: count("pages")?,
        rank: need.rank,
        device: need.device,
    };
    let target = |node: &NodeIdWire, group, index, pin| TargetWire {
        node: node.clone(),
        group: plain(group),
        index: plain(index),
        element: plain(linear(0, vec![(1, NUMBER)])),
        pin,
    };
    // Row `t` of the record has the key `(-2, t)`, and the row at a place of a request the key
    // (request, place).
    let row = |node: &NodeIdWire| target(node, linear(-2, vec![]), linear(0, vec![(1, ROW)]), None);
    let seen = |node: &NodeIdWire| {
        let of = |d| linear(0, vec![(1, d)]);
        target(node, of(REQUEST), of(PLACE), Some(own_request(&n)))
    };
    let own = row(&asked.node);
    let inputs = match (k, &asked.inputs[..]) {
        (PageKernel::Keep, _) => vec![own.clone()],
        (PageKernel::Attend, [query, keys, values]) => vec![row(query), seen(keys), seen(values)],
        _ => return Err("the kernel takes a query, keys and values"),
    };
    // The words by which the plan builder knows each buffer. The block table stays on the device.
    let third = if k == PageKernel::Keep {
        "slots"
    } else {
        "out"
    };
    let roles = ["rows", "kv", third, "table", "lens", "starts"];
    let role = |(b, (role, bytes)): (u64, (&str, Option<u64>))| BufferRoleWire {
        buffer: BufferIxWire(b),
        role: role.to_string(),
        bytes,
        scratch: false,
        rank: None,
        persistent: role == "table",
    };
    let place = |b| OriginPlaceWire {
        buffer: BufferIxWire(b),
        offset: whole(0),
    };
    Ok(BuiltWire {
        contract: contract(k, &z, &n),
        run_first: None,
        binding: BindingWire {
            body_nodes: match k {
                PageKernel::Keep => vec![],
                PageKernel::Attend => vec![asked.node.clone()],
            },
            item_group: own.group.clone(),
            item_index: own.index.clone(),
            inputs,
            outputs: vec![own],
        },
        buffers: (0..)
            .zip(roles.into_iter().zip(z.buffers(k)))
            .map(role)
            .collect(),
        origin: Some(DeclarationOriginWire {
            name: k.name().to_string(),
            variant: 0,
            sizes: z.words().map(|w| w as i64).into(),
            places: (0..6).map(place).collect(),
            params: vec![n.rows, n.requests, n.pages],
            ops: match k {
                PageKernel::Keep => vec![],
                PageKernel::Attend => vec![asked.op],
            },
            codecs: (0..).zip(formats).collect(),
            rank_devices: vec![(need.rank, need.device)],
            states_values: true,
            for_value: vec![],
        }),
    })
}

/// What kernel `name` is declared to do at the sizes `args`. `None`: it is no kernel over pages, or
/// not made for them.
pub(crate) fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
    let k = PAGE_KERNELS
        .into_iter()
        .find(|k| k.name() == name && row == 0)?;
    let words: Vec<u64> = args
        .iter()
        .map(|w| u64::try_from(*w).ok())
        .collect::<Option<_>>()?;
    let z = Sizes::of(words.try_into().ok()?)?;
    let ops = match k {
        PageKernel::Keep => vec![],
        PageKernel::Attend => vec![DeclaredOp {
            id: ops::ATTENTION.to_string(),
            words: crate::with_pages::attention_words(z.len).map(Some).into(),
        }],
    };
    let format = |id: &str| RegisteredSpec {
        id: id.to_string(),
        attributes: vec![],
    };
    Some(DeclaredKernel {
        contract: contract_of(contract(k, &z, &OWN)),
        ops,
        codecs: (0..).zip(FORMATS.map(|(id, _)| format(id))).collect(),
        // The rows, the requests and the pages.
        params: vec![(0, z.rows as i64), (0, z.requests as i64), (1, 1 << 12)],
        roles: z
            .buffers(k)
            .into_iter()
            .map(|bytes| RoleData {
                bytes,
                rank: 0,
                align: 1,
                scratch: false,
            })
            .collect(),
        places: vec![],
        masked: vec![],
        own_reads: vec![],
        for_value: vec![],
    })
}
