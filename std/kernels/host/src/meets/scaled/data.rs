//! **The contract of a cut of codes and scales as plan data**, proved to denote the kernel's own
//! (`host_scaled_spec`), and the unit read back from it. The launch and the body are the slice's
//! (`host_slice_contract`); the views are written here.
use super::Coded;
use super::super::data::{
    constant_affine_data, host_slice_contract, is_of, constant_linear_data, named, slice_of, small,
    word_of,
};
use crate::contract::{HostSliceUnit, HOST_SCALED_DIGEST};
use crate::kernel::{part_len, whole_len};
use crate::scaled::{runs_are_whole, scales_of, ScaleBlocks};
use crate::slice::HostSlice;
use coral_plan_ir::data::{
    AffineData, CellData, ContractData, EventData, LinearData, OperandData, OutputData, PortData,
    VarData, ViewData,
};
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::super::data::unit_spec,
    super::{
        byte_cell, bytes_view, code_cell, coded_bounds, coded_guards, coded_view, host_scaled_spec,
        part_bytes, stored_view, part_coded, scale_cell, scaled_ok, step, whole_bytes, whole_coded,
        ScaledSpec,
    },
    super::super::{constant_affine, host_slice_spec, lemma_one_event, constant_linear},
    crate::scaled::{part_line, scales_cut},
    coral_plan_ir::data::{
        affines_den, asserts_den, cells_den, linears_den, views_den, BodyNodeData, LaunchData,
    },
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::CodecId,
    coral_spec::execution::memory::*,
    vstd::arithmetic::{
        div_mod::lemma_fundamental_div_mod,
        mul::{lemma_mul_basics, lemma_mul_is_commutative},
    },
};

verus! {

/// **One cut of codes and scales, as the plan builder names it.** [`scaled_parts`] makes one, and
/// only of numbers that fit each other.
pub struct ScaledParts {
    /// The cut of the codes, a byte a number, with the plan's names of a slice.
    pub cut: HostSliceUnit,
    /// Which numbers share a scale, in the whole.
    pub blocks: ScaleBlocks,
    /// The cut of the scales, four bytes each.
    pub scales: HostSlice,
    /// The lines of the whole.
    pub whole_rows: u64,
    /// The lines of the part.
    pub part_rows: u64,
    /// The numbers of a line of the part.
    pub part_line: u64,
}

/// What `p` names, in the core's terms.
// verus-lint: allow(no-new-open-spec): six fields, each as it is
pub open spec fn parts_spec(p: ScaledParts) -> ScaledSpec {
    ScaledSpec {
        cut: unit_spec(p.cut),
        blocks: p.blocks,
        scales: p.scales,
        whole_rows: p.whole_rows as nat,
        part_rows: p.part_rows as nat,
        part_line: p.part_line as nat,
    }
}

/// **The unit that cuts codes as `cut` says and the scales of `blocks` with them.** `None`: the cut
/// names no op, a code is not one byte, a line is not whole blocks, a run begins or ends inside a
/// block, the numbers are not whole lines, or a size does not fit.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn scaled_parts(cut: HostSliceUnit, blocks: ScaleBlocks) -> (r: Option<ScaledParts>)
    ensures
        r matches Some(p) ==> scaled_ok(parts_spec(p)),
{
    let mut cut = cut;
    if cut.op.is_none() || cut.slice.width != 1 {
        return None;
    }
    let scales = scales_of(&cut.slice, &blocks, 4)?;
    let s = &cut.slice;
    let kept = match s.fits() {
        Ok(n) => n,
        Err(_) => return None,
    };
    let (whole, part) = (whole_len(s)?, part_len(s, kept)?);
    let (line, down, along) = (blocks.line as u64, blocks.down as u64, blocks.along as u64);
    if line == 0 || down == 0 || along == 0 || kept == 0 {
        return None;
    }
    let columns = s.columns == blocks.line && s.rows % blocks.down == 0 && runs_are_whole(
        s,
        blocks.along,
    );
    let own = if columns {
        kept as u64
    } else {
        line
    };
    if whole % line != 0 || part % own != 0 {
        return None;
    }
    let (whole_rows, part_rows) = (whole / line, part / own);
    if whole_rows % down != 0 || part_rows % down != 0 || own % along != 0 {
        return None;
    }
    proof {
        reveal(HostSlice::len);
        reveal(HostSlice::src_len);
        lemma_mul_basics(s.whole() as int);
        lemma_mul_basics(s.part() as int);
        lemma_fundamental_div_mod(whole as int, line as int);
        lemma_fundamental_div_mod(part as int, own as int);
        lemma_mul_is_commutative(line as int, whole_rows as int);
        lemma_mul_is_commutative(own as int, part_rows as int);
    }
    let ghost slice = cut.slice;
    cut.more = vec![line, down, along, 4];
    let p = ScaledParts { cut, blocks, scales, whole_rows, part_rows, part_line: own };
    proof {
        reveal(unit_spec);
        reveal(scaled_ok);
        assert(p.cut.slice == slice);
        assert(own == part_line(slice, blocks));
    }
    Some(p)
}

/// The guard `x - size * p - i`, or the same with each sign turned.
fn step_data(x: u64, size: i64, p: u64, up: bool) -> (r: AffineData)
    requires
        size >= 0,
        p < 9,
    ensures
        r.den() == step(x as nat, size as nat, p as nat, up),
{
    let (one, by, back): (i64, i64, i64) = if up {
        (1, -size, -1)
    } else {
        (-1, size, 1)
    };
    let terms = vec![(one, VarData::Dim(x)), (by, VarData::Dim(p)), (back, VarData::Dim(p + 1))];
    let r = AffineData {
        linear: LinearData { constant: 0, terms, stride_terms: Vec::new() },
        words: Vec::new(),
    };
    let ghost want = step(x as nat, size as nat, p as nat, up);
    assert(r.den().linear.terms =~= want.linear.terms);
    assert(r.den().linear.stride_terms =~= want.linear.stride_terms);
    assert(r.den().words =~= want.words);
    r
}

/// A cell of `width` bytes of buffer `b` at `at` and the terms.
fn cell_at(b: BufferIx, at: i64, terms: Vec<(i64, VarData)>, width: u64) -> (r: CellData)
    ensures
        r.den() == (Cell {
            buffer: BufferId(b.0 as nat),
            offset: Affine {
                linear: Linear {
                    constant: at as int,
                    terms: terms@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())),
                    stride_terms: seq![],
                },
                words: seq![],
            },
            dtype: DType { width: width as nat },
        }),
{
    let r = CellData {
        buffer: b,
        offset: AffineData {
            linear: LinearData { constant: at, terms, stride_terms: Vec::new() },
            words: Vec::new(),
        },
        width,
    };
    assert(r.den().offset.linear.stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(r.den().offset.words =~= Seq::<(int, Word)>::empty());
    r
}

/// The nine bounds, of sizes that `lim` gives as coordinates 2 to 8 have them.
fn bounds_data(lim: &[i64; 7], c: Ghost<Coded>) -> (r: Vec<LinearData>)
    requires
        lim@[0] == c@.rows * c@.line && lim@[1] == c@.rows && lim@[2] == c@.line,
        lim@[3] == c@.rows / c@.blocks.down as nat && lim@[4] == c@.blocks.down,
        lim@[5] == c@.line / c@.blocks.along as nat && lim@[6] == c@.blocks.along,
    ensures
        linears_den(r@) == coded_bounds(c@),
{
    let r =
        vec![constant_linear_data(1), constant_linear_data(1), constant_linear_data(lim[0]), constant_linear_data(lim[1]), constant_linear_data(lim[2]), constant_linear_data(lim[3]), constant_linear_data(lim[4]), constant_linear_data(lim[5]), constant_linear_data(lim[6])];
    proof {
        reveal(coded_bounds);
        assert(linears_den(r@) =~= coded_bounds(c@));
    }
    r
}

/// The six guards.
fn guards_data(line: i64, down: i64, along: i64, c: Ghost<Coded>) -> (r: Vec<AffineData>)
    requires
        line >= 0 && line == c@.line && down >= 0 && down == c@.blocks.down && along >= 0 && along
            == c@.blocks.along,
    ensures
        affines_den(r@) == coded_guards(c@),
{
    let r =
        vec![step_data(2, line, 3, true), step_data(2, line, 3, false), step_data(3, down, 5, true), step_data(3, down, 5, false), step_data(4, along, 7, true), step_data(4, along, 7, false)];
    proof {
        reveal(coded_guards);
        assert(affines_den(r@) =~= coded_guards(c@));
    }
    r
}

/// The view of codes and scales from byte `at` of buffer `b`. `None`: a block is empty, or a size
/// does not fit in an `i64`.
fn coded_data(b: BufferIx, at: i64, rows: u64, line: u64, blocks: &ScaleBlocks, codec: u64) -> (r:
    Option<ViewData>)
    requires
        at >= 0,
    ensures
        r matches Some(v) ==> v.den() == coded_view(
            Coded {
                buffer: BufferId(b.0 as nat),
                base: at as nat,
                rows: rows as nat,
                line: line as nat,
                blocks: *blocks,
                codec: CodecId(codec as nat),
            },
        ),
{
    let (down, along) = (blocks.down as u64, blocks.along as u64);
    if down == 0 || along == 0 {
        return None;
    }
    let n = small(rows.checked_mul(line)?)?;
    let (height, side) = (small(rows / down)?, small(line / along)?);
    let (rows, line, down, along) = (small(rows)?, small(line)?, small(down)?, small(along)?);
    let (behind, by) = (at.checked_add(n)?, side.checked_mul(4)?);
    let ghost c = Coded {
        buffer: BufferId(b.0 as nat),
        base: at as nat,
        rows: rows as nat,
        line: line as nat,
        blocks: *blocks,
        codec: CodecId(codec as nat),
    };
    let r = ViewData {
        rank: 9,
        bounds: bounds_data(&[n, rows, line, height, down, side, along], Ghost(c)),
        guards: guards_data(line, down, along, Ghost(c)),
        cells:
            vec![cell_at(b, at, vec![(1, VarData::Dim(2))], 1), cell_at(b, behind, vec![(by, VarData::Dim(5)), (4, VarData::Dim(7))], 4)],
        write_units: Vec::new(),
        codec,
        lane: constant_linear_data(0),
    };
    proof {
        reveal(ViewData::den);
        let v = coded_view(c);
        assert(r.cells@[0].den().offset.linear.terms =~= code_cell(c).offset.linear.terms);
        assert(r.cells@[1].den().offset.linear.terms =~= scale_cell(c).offset.linear.terms);
        assert(cells_den(r.cells@) =~= v.cells);
        assert(cells_den(r.write_units@) =~= v.write_units);
    }
    Some(r)
}

/// The same as the unit stores it: each number owns the byte of its code.
fn stored_data(b: BufferIx, at: i64, rows: u64, line: u64, blocks: &ScaleBlocks, codec: u64) -> (r:
    Option<ViewData>)
    requires
        at >= 0,
    ensures
        r matches Some(v) ==> v.den() == stored_view(
            Coded {
                buffer: BufferId(b.0 as nat),
                base: at as nat,
                rows: rows as nat,
                line: line as nat,
                blocks: *blocks,
                codec: CodecId(codec as nat),
            },
        ),
{
    let read = coded_data(b, at, rows, line, blocks, codec)?;
    let ghost c = Coded {
        buffer: BufferId(b.0 as nat),
        base: at as nat,
        rows: rows as nat,
        line: line as nat,
        blocks: *blocks,
        codec: CodecId(codec as nat),
    };
    let r = ViewData { write_units: vec![cell_at(b, at, vec![(1, VarData::Dim(2))], 1)], ..read };
    proof {
        reveal(ViewData::den);
        assert(r.write_units@[0].den().offset.linear.terms =~= code_cell(c).offset.linear.terms);
        assert(cells_den(r.write_units@) =~= stored_view(c).write_units);
    }
    Some(r)
}

/// Byte `pt[0]` of the bytes from `at` of buffer `b`.
fn byte_data(b: BufferIx, at: i64) -> (r: CellData)
    requires
        at >= 0,
    ensures
        r.den() == byte_cell(BufferId(b.0 as nat), at as nat),
{
    let r = cell_at(b, at, vec![(1, VarData::Dim(0))], 1);
    assert(r.den().offset.linear.terms =~= seq![(1int, Var::Dim(DimId(0)))]);
    r
}

/// `n` bytes from byte `at` of buffer `b`.
fn bytes_data(b: BufferIx, at: i64, n: i64, written: bool) -> (r: ViewData)
    requires
        at >= 0 && n >= 0,
    ensures
        r.den() == bytes_view(BufferId(b.0 as nat), at as nat, n as nat, written),
{
    let write_units = if written {
        vec![byte_data(b, at)]
    } else {
        Vec::new()
    };
    let r = ViewData {
        rank: 1,
        bounds: vec![constant_linear_data(n)],
        guards: Vec::new(),
        cells: vec![byte_data(b, at)],
        write_units,
        codec: 0,
        lane: constant_linear_data(0),
    };
    proof {
        reveal(ViewData::den);
        let v = bytes_view(BufferId(b.0 as nat), at as nat, n as nat, written);
        assert(linears_den(r.bounds@) =~= v.bounds);
        assert(affines_den(r.guards@) =~= v.guards);
        assert(cells_den(r.cells@) =~= v.cells);
        assert(cells_den(r.write_units@) =~= v.write_units);
    }
    r
}

/// The bytes of a cut's array and of its part.
fn sides(s: &HostSlice) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some((whole, part)) ==> whole == s.src_len() && part == s.len(),
{
    let kept = match s.fits() {
        Ok(n) => n,
        Err(_) => return None,
    };
    Some((whole_len(s)?, part_len(s, kept)?))
}

/// The bytes of the whole and of the part, codes and scales.
pub fn scaled_bytes(p: &ScaledParts) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some((whole, part)) ==> whole == whole_bytes(parts_spec(*p)) && part
            == part_bytes(parts_spec(*p)),
{
    proof {
        reveal(unit_spec);
    }
    let (codes, scales) = (sides(&p.cut.slice)?, sides(&p.scales)?);
    Some((codes.0.checked_add(scales.0)?, codes.1.checked_add(scales.1)?))
}

/// **The contract of `p`, as plan data.** `None`: a size does not fit in an `i64`. Its meaning is
/// the kernel's own contract.
pub fn scaled_contract(p: &ScaledParts) -> (r: Option<ContractData>)
    ensures
        r matches Some(c) ==> c.den() == host_scaled_spec(parts_spec(*p)),
{
    proof {
        reveal(unit_spec);
    }
    let cut = &p.cut;
    let bytes = scaled_bytes(p)?;
    let (whole, part) = (small(bytes.0)?, small(bytes.1)?);
    let at = (small(cut.src.1)?, small(cut.dst.1)?);
    let input = coded_data(
        cut.src.0,
        at.0,
        p.whole_rows,
        p.blocks.line as u64,
        &p.blocks,
        cut.codec,
    )?;
    let output = stored_data(cut.dst.0, at.1, p.part_rows, p.part_line, &p.blocks, cut.codec)?;
    let slice = host_slice_contract(cut)?;
    let ghost was = slice;
    let ContractData { events: mut taken_events, body: nodes, .. } = slice;
    let event = taken_events.pop()?;
    let ghost taken = event;
    let events =
        vec![
        EventData {
            launches: event.launches,
            preds: Vec::new(),
            reads: vec![bytes_data(cut.src.0, at.0, whole, false)],
            writes: vec![bytes_data(cut.dst.0, at.1, part, true)],
            int_pre: Vec::new(),
            int_post: Vec::new(),
        },
    ];
    let inputs =
        vec![PortData { view: input, members: constant_affine_data(1), zero: Vec::new(), mirror: None, pin: None }];
    let outputs =
        vec![OutputData { view: output, source: OperandData::Body(0), live: Vec::new(), pin: None }];
    let c = ContractData { events, items: constant_affine_data(1), inputs, body: nodes, outputs };
    proof {
        lemma_events(*p, was, taken, c.events@[0]);
        reveal(ContractData::den);
        reveal(host_scaled_spec);
        let want = host_scaled_spec(parts_spec(*p));
        assert(affines_den(c.inputs@[0].zero@) =~= Seq::<Affine>::empty());
        assert(affines_den(c.outputs@[0].live@) =~= Seq::<Affine>::empty());
        assert(c.den().events =~= want.events);
        assert(c.den().inputs =~= want.inputs);
        assert(c.den().body == want.body);
        assert(c.den().outputs =~= want.outputs);
    }
    Some(c)
}

/// The one event: the slice's launch between the two blocks of bytes.
proof fn lemma_events(p: ScaledParts, slice: ContractData, event: EventData, mine: EventData)
    requires
        slice.den() == host_slice_spec(unit_spec(p.cut)),
        slice.events@.len() >= 1 && event == slice.events@.last(),
        mine.launches == event.launches,
        mine.preds@.len() == 0 && mine.int_pre@.len() == 0 && mine.int_post@.len() == 0,
        mine.reads@.len() == 1 && mine.reads@[0].den() == bytes_view(
            unit_spec(p.cut).src,
            unit_spec(p.cut).src_at,
            whole_bytes(parts_spec(p)),
            false,
        ),
        mine.writes@.len() == 1 && mine.writes@[0].den() == bytes_view(
            unit_spec(p.cut).dst,
            unit_spec(p.cut).dst_at,
            part_bytes(parts_spec(p)),
            true,
        ),
    ensures
        mine.den() == host_scaled_spec(parts_spec(p)).events[0],
{
    lemma_one_event(unit_spec(p.cut));
    let want = host_scaled_spec(parts_spec(p)).events[0];
    assert(event.den() == host_slice_spec(unit_spec(p.cut)).events[0]) by {
        reveal(ContractData::den);
        assert(slice.den().events.len() == slice.events@.len());
        assert(slice.den().events[0] == slice.events@[0].den());
    }
    reveal(EventData::den);
    reveal(host_scaled_spec);
    assert(mine.den().launches == want.launches);
    assert(mine.den().preds =~= want.preds);
    assert(views_den(mine.reads@) =~= want.reads);
    assert(views_den(mine.writes@) =~= want.writes);
    assert(asserts_den(mine.int_pre@) =~= Seq::<MemAssert>::empty());
    assert(asserts_den(mine.int_post@) =~= Seq::<MemAssert>::empty());
}

/// **The unit that a plan's contract names, read back from it**: its launch has this kernel's
/// digest, a slice's words, and then line, down, along and the four bytes of a scale. A guess with
/// no promise but that its numbers fit: the check compares `scaled_contract` of it with the plan's
/// contract.
pub fn scaled_parts_of(c: &ContractData) -> (r: Option<ScaledParts>)
    ensures
        r matches Some(p) ==> scaled_ok(parts_spec(p)),
{
    if c.events.len() != 1 || c.events[0].launches.len() != 1 || c.body.len() != 1 {
        return None;
    }
    let l = &c.events[0].launches[0];
    let words = l.args.len();
    if words < 11 || !is_of(l, &HOST_SCALED_DIGEST) {
        return None;
    }
    let slice = slice_of(vstd::slice::slice_subrange(l.args.as_slice(), 0, words - 4))?;
    let blocks = ScaleBlocks {
        line: word_of(&l.args[words - 4])?,
        down: word_of(&l.args[words - 3])?,
        along: word_of(&l.args[words - 2])?,
    };
    if word_of(&l.args[words - 1])? != 4 {
        return None;
    }
    scaled_parts(named(c, slice, Some(c.body[0].op), Vec::new())?, blocks)
}

} // verus!
