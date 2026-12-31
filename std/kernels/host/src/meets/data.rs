//! **The host slice contract as plan data, proved to denote the kernel's own contract**:
//! [`host_slice_contract`] builds `ContractData` from a [`HostSliceUnit`], and its `den` is
//! `host_slice_spec(unit_spec(u))`, the contract the meets proof is about. The open check compares
//! the plan's contract with this one, so the plan's unit runs the contract proved here.
use crate::contract::{HostSliceUnit, HOST_FP4_DIGEST, HOST_SCALED_DIGEST};
use crate::slice::{SliceRun, HostSlice};
use coral_plan_ir::data::{
    AffineData, ArgData, BodyNodeData, CellData, ContractData, EventData, LaunchData, LinearData,
    OperandData, OutputData, PortData, VarData, ViewData,
};
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::HostSliceSpec,
    super::{
        constant_affine, dst_flat, elem_cell, flat_view, host_slice_spec, host_slots, launch_words,
        constant_linear, out_source, run_words, src_flat, Flat,
    },
    coral_op_dense::sections::SectionRun,
    coral_graph_ir::plugin::op::attr_words,
    coral_plan_ir::data::{affines_den, asserts_den, cells_den, linears_den, views_den},
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::CodecId,
    coral_spec::model::graph::OpId,
    coral_spec::execution::memory::*,
};

verus! {

/// What unit `u` names, in the core's terms. Opaque: a proof that reads a field reveals it.
#[verifier::opaque]
pub open spec fn unit_spec(u: HostSliceUnit) -> HostSliceSpec {
    HostSliceSpec {
        slice: u.slice,
        op: match u.op {
            Some(o) => Some(OpId(o as nat)),
            None => None,
        },
        codec: CodecId(u.codec as nat),
        out_codec: CodecId(u.out_codec as nat),
        kernel: KernelId(u.kernel as nat),
        rank: RankId(u.rank as nat),
        host: DeviceId(u.host as nat),
        digest: u.digest@,
        src: BufferId(u.src.0.0 as nat),
        src_at: u.src.1 as nat,
        dst: BufferId(u.dst.0.0 as nat),
        dst_at: u.dst.1 as nat,
        more: attr_words(u.more@),
    }
}

/// The constant `c`.
pub(in crate::meets) fn constant_linear_data(c: i64) -> (r: LinearData)
    ensures
        r.den() == constant_linear(c as int),
{
    let r = LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() };
    assert(r.den().terms =~= Seq::<(int, Var)>::empty());
    assert(r.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    r
}

/// The constant `c`, reading no memory.
pub(in crate::meets) fn constant_affine_data(c: i64) -> (r: AffineData)
    ensures
        r.den() == constant_affine(c as int),
{
    let r = AffineData { linear: constant_linear_data(c), words: Vec::new() };
    assert(r.den().words =~= Seq::<(int, Word)>::empty());
    r
}

/// The cell of element `pt[2]`: `width` bytes at `base + width * pt[2]` of buffer `b`.
fn cell_data(b: BufferIx, base: i64, width: u64) -> (r: CellData)
    requires
        base >= 0,
        width <= i64::MAX,
    ensures
        r.den() == elem_cell(BufferId(b.0 as nat), base as nat, width as nat),
{
    let r = CellData {
        buffer: b,
        offset: AffineData {
            linear: LinearData {
                constant: base,
                terms: vec![(width as i64, VarData::Dim(2))],
                stride_terms: Vec::new(),
            },
            words: Vec::new(),
        },
        width,
    };
    assert(r.den().offset.linear.terms =~= seq![(width as int, Var::Dim(DimId(2)))]);
    assert(r.den().offset.linear.stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    assert(r.den().offset.words =~= Seq::<(int, Word)>::empty());
    r
}

/// The view of flat layout `f`, with `f`'s fields as plain numbers.
fn view_data(b: BufferIx, base: i64, width: u64, n: i64, codec: u64) -> (r: ViewData)
    requires
        base >= 0,
        n >= 0,
        width <= i64::MAX,
    ensures
        r.den() == flat_view(
            Flat {
                buffer: BufferId(b.0 as nat),
                base: base as nat,
                width: width as nat,
                n: n as nat,
                codec: CodecId(codec as nat),
            },
        ),
{
    let r = ViewData {
        rank: 3,
        bounds: vec![constant_linear_data(1), constant_linear_data(1), constant_linear_data(n)],
        guards: Vec::new(),
        cells: vec![cell_data(b, base, width)],
        write_units: vec![cell_data(b, base, width)],
        codec,
        lane: constant_linear_data(0),
    };
    proof {
        reveal(ViewData::den);
        let f = Flat {
            buffer: BufferId(b.0 as nat),
            base: base as nat,
            width: width as nat,
            n: n as nat,
            codec: CodecId(codec as nat),
        };
        assert(linears_den(r.bounds@) =~= seq![
            constant_linear(1),
            constant_linear(1),
            constant_linear(n as int),
        ]);
        assert(affines_den(r.guards@) =~= Seq::<Affine>::empty());
        assert(cells_den(r.cells@) =~= seq![elem_cell(f.buffer, f.base, f.width)]);
        assert(cells_den(r.write_units@) =~= seq![elem_cell(f.buffer, f.base, f.width)]);
    }
    r
}

/// `x` as an `i64`, when it fits.
pub(in crate::meets) fn small(x: u64) -> (r: Option<i64>)
    ensures
        r matches Some(y) ==> y as int == x as int && y >= 0,
{
    if x <= i64::MAX as u64 {
        Some(x as i64)
    } else {
        None
    }
}

/// Appends `n` to `args` as an 8-byte argument. `None`: it does not fit in an `i64`.
fn push_word(args: &mut Vec<ArgData>, n: u64) -> (r: Option<()>)
    ensures
        r is Some ==> dens(final(args)@) == dens(old(args)@).push(scalar(n as nat)),
{
    let x = small(n)?;
    let ghost before = args@;
    args.push(ArgData::Scalar { value: constant_affine_data(x), width: 8 });
    assert(dens(args@) =~= dens(before).push(scalar(n as nat)));
    Some(())
}

/// What the arguments `args` say.
spec fn dens(args: Seq<ArgData>) -> Seq<ArgSlot> {
    args.map_values(|a: ArgData| a.den())
}

/// The number `n` as an 8-byte argument.
spec fn scalar(n: nat) -> ArgSlot {
    ArgSlot::Scalar { value: constant_affine(n as int), width: 8 }
}

/// The two first bytes.
spec fn ends(u: HostSliceSpec) -> Seq<ArgSlot> {
    seq![
        ArgSlot::Ptr { buffer: u.src, offset: constant_affine(u.src_at as int) },
        ArgSlot::Ptr { buffer: u.dst, offset: constant_affine(u.dst_at as int) },
    ]
}

/// Appends the numbers `w` to `args`. `None`: one of them does not fit in an `i64`.
fn push_words(args: &mut Vec<ArgData>, w: &[u64]) -> (r: Option<()>)
    ensures
        r is Some ==> dens(final(args)@) == dens(old(args)@) + scalars(attr_words(w@)),
{
    let ghost before = dens(args@);
    let words = w.len();
    let mut k: usize = 0;
    assert(dens(args@) =~= before + scalars(attr_words(w@).take(0)));
    while k < words
        invariant
            k <= words && words == w@.len(),
            dens(args@) == before + scalars(attr_words(w@).take(k as int)),
        decreases words - k,
    {
        push_word(args, w[k])?;
        k += 1;
        assert(dens(args@) =~= before + scalars(attr_words(w@).take(k as int)));
    }
    assert(attr_words(w@).take(k as int) =~= attr_words(w@));
    Some(())
}

/// The numbers `w` as 8-byte arguments.
spec fn scalars(w: Seq<nat>) -> Seq<ArgSlot> {
    w.map_values(|n: nat| scalar(n))
}

/// Three numbers for each section of a slice.
fn run_numbers(s: &HostSlice) -> (v: Vec<u64>)
    ensures
        attr_words(v@) == run_words(s.cuts()),
{
    let mut v: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < s.runs.len()
        invariant
            k <= s.runs@.len() && v@.len() == 3 * k,
            forall|i: int|
                0 <= i < k ==> v@[3 * i] == (#[trigger] s.runs@[i]).section && v@[3 * i + 1]
                    == s.runs@[i].first && v@[3 * i + 2] == s.runs@[i].count,
        decreases s.runs@.len() - k,
    {
        let run = &s.runs[k];
        v.push(run.section as u64);
        v.push(run.first as u64);
        v.push(run.count as u64);
        k += 1;
    }
    proof {
        lemma_numbers_are_runs(*s, v@);
    }
    v
}

/// Numbers that say section after section are the words of the sections.
proof fn lemma_numbers_are_runs(s: HostSlice, v: Seq<u64>)
    requires
        v.len() == 3 * s.runs@.len(),
        forall|i: int|
            0 <= i < s.runs@.len() ==> v[3 * i] == (#[trigger] s.runs@[i]).section && v[3 * i + 1]
                == s.runs@[i].first && v[3 * i + 2] == s.runs@[i].count,
    ensures
        attr_words(v) == run_words(s.cuts()),
{
    reveal(run_words);
    let (a, b) = (attr_words(v), run_words(s.cuts()));
    assert forall|j: int| 0 <= j < a.len() implies a[j] == b[j] by {
        let run = s.runs@[j / 3];
        assert(s.cuts()[j / 3] == SectionRun {
            width: run.section as nat,
            first: run.first as nat,
            count: run.count as nat,
        });
    }
    assert(a =~= b);
}

/// Appends the words of a slice to `args`. `None`: one of them does not fit in an `i64`.
fn push_launch_words(args: &mut Vec<ArgData>, s: &HostSlice) -> (r: Option<()>)
    ensures
        r is Some ==> dens(final(args)@) == dens(old(args)@) + scalars(launch_words(*s)),
{
    let ghost before = dens(args@);
    proof {
        reveal(launch_words);
    }
    if s.runs.len() == 1 {
        let run = &s.runs[0];
        let words =
            vec![s.rows as u64, s.columns as u64, run.first as u64, run.count as u64, s.width as u64];
        assert(attr_words(words@) =~= launch_words(*s));
        return push_words(args, words.as_slice());
    }
    let words = vec![s.rows as u64, s.columns as u64, s.width as u64];
    push_words(args, words.as_slice())?;
    let runs = run_numbers(s);
    push_words(args, runs.as_slice())?;
    proof {
        assert(attr_words(words@) + run_words(s.cuts()) =~= launch_words(*s));
        assert(dens(args@) =~= before + scalars(launch_words(*s)));
    }
    Some(())
}

/// The launch's arguments: the two first bytes, then the slice's words and how its bytes are made,
/// or the copy's byte count.
fn args_data(u: &HostSliceUnit, at: (i64, i64), bytes: u64) -> (r: Option<Vec<ArgData>>)
    requires
        at.0 as int == u.src.1 as int && at.1 as int == u.dst.1 as int,
        bytes == u.slice.len(),
    ensures
        r matches Some(args) ==> dens(args@) == host_slots(unit_spec(*u)),
{
    proof {
        reveal(unit_spec);
    }
    let mut args =
        vec![
        ArgData::Ptr { buffer: u.src.0, offset: constant_affine_data(at.0) },
        ArgData::Ptr { buffer: u.dst.0, offset: constant_affine_data(at.1) },
    ];
    assert(dens(args@) =~= ends(unit_spec(*u)));
    match u.op {
        Some(_) => {
            push_launch_words(&mut args, &u.slice)?;
            push_words(&mut args, u.more.as_slice())?;
        },
        None => push_word(&mut args, bytes)?,
    }
    assert(dens(args@) =~= host_slots(unit_spec(*u)));
    Some(args)
}

/// The one launch: the unit's kernel, rank, host and digest, no grid, no block, no peer, and
/// `args`.
fn launch_data(u: &HostSliceUnit, args: Vec<ArgData>) -> (r: LaunchData)
    requires
        dens(args@) == host_slots(unit_spec(*u)),
    ensures
        r.den() == host_slice_spec(unit_spec(*u)).events[0].launches[0],
{
    proof {
        reveal(unit_spec);
    }
    let r = LaunchData {
        kernel: u.kernel,
        rank: u.rank,
        device: u.host,
        digest: vstd::slice::slice_to_vec(u.digest.as_slice()),
        grid: Vec::new(),
        block: Vec::new(),
        peer: None,
        args,
        comm: None,
    };
    proof {
        reveal(LaunchData::den);
        reveal(host_slice_spec);
        assert(r.den().grid =~= Seq::<Affine>::empty());
        assert(r.den().block =~= Seq::<Affine>::empty());
    }
    r
}

/// The one event: `launch`, reading the whole weight and writing the part, with no integer facts.
fn event_data(u: &HostSliceUnit, launch: LaunchData, reads: ViewData, writes: ViewData) -> (r:
    EventData)
    requires
        launch.den() == host_slice_spec(unit_spec(*u)).events[0].launches[0],
        reads.den() == flat_view(src_flat(unit_spec(*u))),
        writes.den() == flat_view(dst_flat(unit_spec(*u))),
    ensures
        r.den() == host_slice_spec(unit_spec(*u)).events[0],
{
    proof {
        reveal(unit_spec);
    }
    let r = EventData {
        launches: vec![launch],
        preds: Vec::new(),
        reads: vec![reads],
        writes: vec![writes],
        int_pre: Vec::new(),
        int_post: Vec::new(),
    };
    proof {
        reveal(EventData::den);
        reveal(host_slice_spec);
        assert(r.den().launches =~= host_slice_spec(unit_spec(*u)).events[0].launches);
        assert(r.den().preds =~= Seq::<EventId>::empty());
        assert(views_den(r.reads@) =~= seq![flat_view(src_flat(unit_spec(*u)))]);
        assert(views_den(r.writes@) =~= seq![flat_view(dst_flat(unit_spec(*u)))]);
        assert(asserts_den(r.int_pre@) =~= Seq::<MemAssert>::empty());
        assert(asserts_den(r.int_post@) =~= Seq::<MemAssert>::empty());
    }
    r
}

/// The unit's port: the whole weight, one member.
fn port_data(u: &HostSliceUnit, view: ViewData) -> (r: PortData)
    requires
        view.den() == flat_view(src_flat(unit_spec(*u))),
    ensures
        r.den() == port(flat_view(src_flat(unit_spec(*u))), constant_affine(1)),
{
    proof {
        reveal(unit_spec);
    }
    let r = PortData {
        view,
        members: constant_affine_data(1),
        zero: Vec::new(),
        mirror: None,
        pin: None,
    };
    assert(affines_den(r.zero@) =~= Seq::<Affine>::empty());
    r
}

/// The unit's output: the part, the body's value (a copy's input).
fn output_data(u: &HostSliceUnit, view: ViewData) -> (r: OutputData)
    requires
        view.den() == flat_view(dst_flat(unit_spec(*u))),
    ensures
        r.den() == (Output {
            view: flat_view(dst_flat(unit_spec(*u))),
            source: out_source(unit_spec(*u)),
            live: seq![],
            pin: no_pin(),
        }),
{
    proof {
        reveal(unit_spec);
    }
    let source = match u.op {
        Some(_) => OperandData::Body(0),
        None => OperandData::Input(0),
    };
    let r = OutputData { view, source, live: Vec::new(), pin: None };
    assert(affines_den(r.live@) =~= Seq::<Affine>::empty());
    r
}

/// The body: the op of the cut over the input, `part` elements long; none for a copy.
fn body_data(u: &HostSliceUnit, part: i64) -> (r: Vec<BodyNodeData>)
    requires
        part as int == u.slice.part(),
    ensures
        r@.map_values(|b: BodyNodeData| b.den()) == host_slice_spec(unit_spec(*u)).body,
{
    proof {
        reveal(unit_spec);
    }
    let r = match u.op {
        Some(
            op,
        ) => vec![BodyNodeData { op, args: vec![OperandData::Input(0)], len: constant_affine_data(part) }],
        None => Vec::new(),
    };
    proof {
        reveal(host_slice_spec);
        if u.op is Some {
            assert(r@[0].den().args =~= seq![Operand::Input(0)]);
        }
        assert(r@.map_values(|b: BodyNodeData| b.den()) =~= host_slice_spec(unit_spec(*u)).body);
    }
    r
}

/// **The contract of host slice unit `u`, as plan data**; `None` if a size does not fit in an
/// `i64`. Its meaning is the kernel's own contract.
pub fn host_slice_contract(u: &HostSliceUnit) -> (r: Option<ContractData>)
    ensures
        r matches Some(c) ==> c.den() == host_slice_spec(unit_spec(*u)),
{
    proof {
        reveal(unit_spec);
    }
    let s = &u.slice;
    let whole = small((s.rows as u64).checked_mul(s.columns as u64)?)?;
    let kept = match s.fits() {
        Ok(n) => n,
        Err(_) => return None,
    };
    let part = small((s.rows as u64).checked_mul(kept as u64)?)?;
    let width = small(s.width as u64)?;
    let at = (small(u.src.1)?, small(u.dst.1)?);
    let bytes = (part as u64).checked_mul(width as u64)?;
    proof {
        reveal(HostSlice::len);
    }
    let launch = launch_data(u, args_data(u, at, bytes)?);
    let event = event_data(
        u,
        launch,
        view_data(u.src.0, at.0, width as u64, whole, u.codec),
        view_data(u.dst.0, at.1, width as u64, part, u.out_codec),
    );
    let input = port_data(u, view_data(u.src.0, at.0, width as u64, whole, u.codec));
    let output = output_data(u, view_data(u.dst.0, at.1, width as u64, part, u.out_codec));
    let c = ContractData {
        events: vec![event],
        items: constant_affine_data(1),
        inputs: vec![input],
        body: body_data(u, part),
        outputs: vec![output],
    };
    proof {
        lemma_assemble(*u, c);
    }
    Some(c)
}

/// The contract's fields are the kernel contract's, one by one.
proof fn lemma_assemble(u: HostSliceUnit, c: ContractData)
    requires
        c.events@.len() == 1 && c.events@[0].den() == host_slice_spec(unit_spec(u)).events[0],
        c.items.den() == constant_affine(1),
        c.inputs@.len() == 1 && c.inputs@[0].den() == port(
            flat_view(src_flat(unit_spec(u))),
            constant_affine(1),
        ),
        c.body@.map_values(|b: BodyNodeData| b.den()) == host_slice_spec(unit_spec(u)).body,
        c.outputs@.len() == 1 && c.outputs@[0].den() == (Output {
            view: flat_view(dst_flat(unit_spec(u))),
            source: out_source(unit_spec(u)),
            live: seq![],
            pin: no_pin(),
        }),
    ensures
        c.den() == host_slice_spec(unit_spec(u)),
{
    let us = unit_spec(u);
    reveal(ContractData::den);
    reveal(host_slice_spec);
    assert(c.den().events =~= host_slice_spec(us).events);
    assert(c.den().inputs =~= host_slice_spec(us).inputs);
    assert(c.den().outputs =~= host_slice_spec(us).outputs);
}

/// A non-negative constant term's value.
fn const_of(a: &AffineData) -> (r: Option<u64>) {
    if a.words.is_empty() && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty()
        && a.linear.constant >= 0 {
        Some(a.linear.constant as u64)
    } else {
        None
    }
}

/// A launch argument that is a pointer at a constant offset: its buffer and offset.
fn ptr_of(a: &ArgData) -> (r: Option<(BufferIx, u64)>) {
    match a {
        ArgData::Ptr { buffer, offset } => Some((*buffer, const_of(offset)?)),
        _ => None,
    }
}

/// A launch argument that is an 8-byte constant scalar: its value, if it fits a `usize`.
pub(in crate::meets) fn word_of(a: &ArgData) -> (r: Option<usize>) {
    let ArgData::Scalar { value: word, width: 8 } = a else { return None };
    let v = const_of(word)?;
    if v <= usize::MAX as u64 {
        Some(v as usize)
    } else {
        None
    }
}

/// The slice that a launch's arguments say, by how many there are: the five words of a row that is
/// one section, or three words and three for each section.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %")]
pub(in crate::meets) fn slice_of(args: &[ArgData]) -> (r: Option<HostSlice>) {
    let words = args.len();
    if words == 7 {
        let columns = word_of(&args[3])?;
        let run = SliceRun {
            section: columns,
            first: word_of(&args[4])?,
            count: word_of(&args[5])?,
        };
        return Some(
            HostSlice {
                rows: word_of(&args[2])?,
                columns,
                runs: vec![run],
                width: word_of(&args[6])?,
            },
        );
    }
    if words < 11 || (words - 5) % 3 != 0 {
        return None;
    }
    let mut runs: Vec<SliceRun> = Vec::new();
    let mut k: usize = 5;
    while words - k >= 3
        invariant
            words == args@.len() && 5 <= k <= words,
        decreases words - k,
    {
        runs.push(
            SliceRun {
                section: word_of(&args[k])?,
                first: word_of(&args[k + 1])?,
                count: word_of(&args[k + 2])?,
            },
        );
        k += 3;
    }
    Some(
        HostSlice {
            rows: word_of(&args[2])?,
            columns: word_of(&args[3])?,
            runs,
            width: word_of(&args[4])?,
        },
    )
}

/// Whether launch `l` is of the host kernel with the digest `d`.
pub(in crate::meets) fn is_of(l: &LaunchData, d: &[u8; 32]) -> bool {
    if l.digest.len() != 32 {
        return false;
    }
    let mut i: usize = 0;
    while i < 32
        invariant
            l.digest@.len() == 32,
        decreases 32 - i,
    {
        if l.digest[i] != d[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// **The unit a plan's contract names, read back from it**, for the check at open: the part from
/// the slice's words (or, for a copy, the input's length and cell width), the op row, the launch's
/// kernel, rank, host and digest, the two codecs, and the two buffers and first bytes. A guess with
/// no promise: the check compares `host_slice_contract(unit)` with the plan's contract, so a wrong
/// guess can only be refused.
pub fn unit_of(c: &ContractData) -> (r: Option<HostSliceUnit>) {
    if c.events.len() != 1 || c.events[0].launches.len() != 1 || c.inputs.len() != 1 {
        return None;
    }
    let l = &c.events[0].launches[0];
    if l.args.len() < 3 || l.digest.len() != 32 {
        return None;
    }
    // The launches of these two kernels say a slice too, and then more: `made_unit_of` and
    // `scaled_parts_of` read them.

    if is_of(l, &HOST_FP4_DIGEST) || is_of(l, &HOST_SCALED_DIGEST) {
        return None;
    }
    let op = if c.body.len() == 1 {
        Some(c.body[0].op)
    } else {
        None
    };
    let slice = match op {
        Some(_) => slice_of(&l.args)?,
        None => {
            let v = &c.inputs[0].view;
            // A copy whose event reads one block of bytes is the fill kernel's, whatever its port
            // looks like.
            let e = &c.events[0];
            if e.reads.len() != 1 || e.reads[0].bounds.len() != 3 {
                return None;
            }
            if l.args.len() != 3 || v.bounds.len() != 3 || v.cells.len() != 1
                || v.bounds[2].constant < 0 {
                return None;
            }
            let n = v.bounds[2].constant as u64;
            let w = v.cells[0].width;
            if n > usize::MAX as u64 || w > usize::MAX as u64 {
                return None;
            }
            HostSlice::copy(n as usize, w as usize)
        },
    };
    named(c, slice, op, Vec::new())
}

/// The unit that `c` names, with its slice, its op and how its bytes are made as they were read.
/// `None`: `c` has no single launch, or no pointers.
pub(in crate::meets) fn named(
    c: &ContractData,
    slice: HostSlice,
    op: Option<u64>,
    made: Vec<u64>,
) -> (r: Option<HostSliceUnit>) {
    if c.events.len() != 1 || c.events[0].launches.len() != 1 || c.inputs.len() != 1
        || c.outputs.len() != 1 {
        return None;
    }
    let l = &c.events[0].launches[0];
    if l.args.len() < 2 || l.digest.len() != 32 {
        return None;
    }
    let mut digest = [0u8;32];
    let mut i: usize = 0;
    while i < 32
        invariant
            l.digest@.len() == 32,
        decreases 32 - i,
    {
        digest[i] = l.digest[i];
        i += 1;
    }
    Some(
        HostSliceUnit {
            slice,
            op,
            kernel: l.kernel,
            rank: l.rank,
            host: l.device,
            codec: c.inputs[0].view.codec,
            out_codec: c.outputs[0].view.codec,
            digest,
            src: ptr_of(&l.args[0])?,
            dst: ptr_of(&l.args[1])?,
            more: made,
        },
    )
}

/// **The unit that makes bytes which a plan's contract names, read back from it**: its launch has
/// the digest of that kernel, the five words of a run of bytes, and then how they are made. A guess
/// with no promise, as [`unit_of`]'s.
pub fn made_unit_of(c: &ContractData) -> (r: Option<HostSliceUnit>) {
    if c.events.len() != 1 || c.events[0].launches.len() != 1 || c.body.len() != 1 {
        return None;
    }
    let l = &c.events[0].launches[0];
    if l.args.len() < 7 || !is_of(l, &HOST_FP4_DIGEST) {
        return None;
    }
    let slice = slice_of(vstd::slice::slice_subrange(l.args.as_slice(), 0, 7))?;
    let mut made: Vec<u64> = Vec::new();
    let mut k: usize = 7;
    while k < l.args.len()
        invariant
            7 <= k <= l.args@.len(),
        decreases l.args@.len() - k,
    {
        made.push(word_of(&l.args[k])? as u64);
        k += 1;
    }
    named(c, slice, Some(c.body[0].op), made)
}

} // verus!
