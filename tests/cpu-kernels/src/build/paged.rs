//! The contracts of the kernels over pages: attention and the other reads of kept rows, and the
//! writes that keep rows. Those of attention have the views, names and facts of the plan verifier's
//! paged forms, term for term. The copy of the emitting rows, which reads no page, stands here too.
//!
//! A page holds `P` rows of every layer's keys and values. The plan gives one buffer a layer: its
//! keys start at byte 0 of page 0 and its values `P` rows further. The tables are the block table
//! (`C` pages a request), the lengths and the query starts, i32, and the slots, i64. `N` rows and
//! `S` requests are live; the kernels get neither number and run over the class's rows and
//! requests.
use super::stored::{self, Place};
use super::*;
use coral_plan_schema::kernel::StateShapeWire;
use coral_plan_schema::place::{place, Placed};
use crate::code;

mod attention;
mod keeps;
mod reads;
pub(crate) use attention::{Attention, attention, attention_apart, attention_from};
pub(crate) use reads::{ReadInput, block_read, gather, row_of_block};
pub(crate) use keeps::{KeptWidths, keep, keep_alone, keep_of_blocks, keep_part, keep_raw};
pub(super) use reads::pick_facts;
use attention::{
    KV, LENS, LOW, OUT, STARTS, TABLE, WHOLE, event_to, every_entry, facts_to, from_low,
    before_facts, had_facts, low_of_row, read_view, request_pin, slid_facts, slid_view,
    table_facts, up_to_row, view_to,
};
use keeps::{slides, without};

/// The longest request that attention over pages and its write are made for.
const LONGEST: u64 = 64;

/// The longest request of a model with entries for blocks of tokens, whose blocks may be of 128.
fn longest_of_blocks() -> u64 {
    stored::ask(|s| s.longest).unwrap_or(512)
}

// Coordinates of the views. A read's: row, position, number, request, page of the request, row in
// the page.
const ROW: VarWire = VarWire::Dim(0);
const POSITION: VarWire = VarWire::Dim(1);
const NUMBER: VarWire = VarWire::Dim(2);
const REQUEST: VarWire = VarWire::Dim(3);
const PAGE: VarWire = VarWire::Dim(4);
const IN_PAGE: VarWire = VarWire::Dim(5);

/// The class and the pages, as the need states them.
struct Pages {
    rows: u64,
    requests: u64,
    /// Rows a page.
    page_rows: u64,
    page_bytes: u64,
    /// Bytes of one kept row, keys or values.
    row_bytes: u64,
    len: u64,
    pages: ParamIxWire,
    live_rows: ParamIxWire,
    /// Rows of the longest request.
    longest: u64,
}

impl Pages {
    fn of(need: &NeedWire<'_>, len: u64) -> Result<Pages, &'static str> {
        Pages::for_requests(need, len, LONGEST)
    }

    /// [`Pages::of`] for requests of up to `longest` rows.
    fn for_requests(need: &NeedWire<'_>, len: u64, longest: u64) -> Result<Pages, &'static str> {
        let state = need
            .state_layout
            .ok_or("the need does not say how earlier places are kept")?;
        if state.cells_per_unit == 0 || !longest.is_multiple_of(state.cells_per_unit) {
            return Err("a request's longest length is not a whole number of pages");
        }
        Ok(Pages {
            rows: need.bucket.tokens,
            requests: need.bucket.requests,
            page_rows: state.cells_per_unit,
            page_bytes: state.unit_stride_bytes,
            row_bytes: 4 * len,
            len,
            pages: need
                .param("pages")
                .ok_or("the frame has no parameter 'pages'")?,
            live_rows: need
                .param("rows")
                .ok_or("the frame has no parameter 'rows'")?,
            longest,
        })
    }

    /// Entries of the block table a request.
    fn entries(&self) -> u64 {
        self.longest / self.page_rows
    }

    /// The first byte of the values.
    fn values(&self) -> u64 {
        self.page_rows * self.row_bytes
    }

    /// Row `t` of an input or a result: `slot.len` numbers at `t * slot.len`.
    fn row_view(&self, slot: &Slot, b: BufferIxWire, count: LinearWire, codec: u64) -> ViewWire {
        view(
            slot,
            b,
            count,
            &Frame {
                live: self.live_rows,
                picks: None,
            },
            codec,
        )
    }
}

fn times(k: u64, v: VarWire) -> (i64, VarWire) {
    (k as i64, v)
}

pub(super) fn of_param(constant: i64, k: i64, p: ParamIxWire) -> LinearWire {
    linear(constant, vec![(k, VarWire::Param(p))])
}

/// Word `at` of an i32 table.
pub(super) fn i32_at(table: BufferIxWire, at: LinearWire) -> WordWire {
    WordWire {
        buffer: table,
        index: at,
        kind: WordKindWire::I32,
    }
}

pub(super) fn affine(linear: LinearWire, words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire { linear, words }
}

/// The requests the table of pages has room for, the same in every class: the table stays on the
/// device from one record to the next, whatever class each has, so its facts do not depend on the
/// class.
fn table_requests() -> u64 {
    stored::ask(|s| s.requests).unwrap_or(32)
}

/// `value >= 0` for every value of coordinate 0 below `bound`.
pub(super) fn each(bound: LinearWire, value: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![bound],
        guards: vec![],
        conclusion: value,
    }
}

/// `value >= 0`.
pub(super) fn once(value: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: value,
    }
}

/// Every word of a table, whatever it means: the bytes a kernel loads from it.
pub(super) fn table_view(b: BufferIxWire, words: u64, format: Format, codec: u64) -> ViewWire {
    let width = format.width();
    let cell = || CellWire {
        buffer: b,
        offset: plain(linear(0, vec![times(width, ROW)])),
        width,
    };
    ViewWire {
        rank: 3,
        bounds: vec![
            linear(words as i64, vec![]),
            linear(1, vec![]),
            linear(1, vec![]),
        ],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec,
        lane: linear(0, vec![]),
    }
}

pub(super) fn number(need: &NeedWire<'_>, f: Format) -> Result<u64, &'static str> {
    need.codec(f.id(), &[])
        .ok_or("the plan lists no codec for a number format of the kernel")
}

/// The roles of a whole block table, one a store. Such a buffer is persistent: it stays on the
/// device from one record to the next, so its size is the same in every class.
const PERSISTENT: [&str; 2] = ["table", "table_2"];

fn roles(all: Vec<(&str, Option<u64>)>) -> Vec<BufferRoleWire> {
    let role = |(i, (role, bytes)): (usize, (&str, Option<u64>))| BufferRoleWire {
        buffer: BufferIxWire(i as u64),
        role: role.to_string(),
        bytes,
        scratch: false,
        rank: None,
        persistent: PERSISTENT.contains(&role),
    };
    all.into_iter().enumerate().map(role).collect()
}

fn pointers(all: &[(BufferIxWire, u64)]) -> Vec<ArgWire> {
    all.iter()
        .map(|(b, at)| ArgWire::Ptr {
            buffer: *b,
            offset: constant_affine(*at),
        })
        .collect()
}

fn launch(need: &NeedWire<'_>, code: &Code, rows: u64, args: Vec<ArgWire>) -> LaunchWire {
    LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: code.digest().to_vec(),
        grid: [rows, 1, 1].map(constant_affine).to_vec(),
        block: [1, 1, 1].map(constant_affine).to_vec(),
        peer: None,
        comm: None,
        args,
    }
}

fn row_target(of: &NodeIdWire) -> TargetWire {
    let (group, index) = Frame {
        live: ParamIxWire(0),
        picks: None,
    }
    .key();
    TargetWire {
        node: node(of),
        group,
        index,
        element: plain(linear(0, vec![(1, NUMBER)])),
        pin: None,
    }
}
