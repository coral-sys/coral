//! **What the files of a build say of it** ([`row_of`]): the facts by which a contract reads the
//! build, from its manifest and the table of its structs alone. A card's tables, which the
//! declarations name, state the same facts, and nobody proves that they are right; a start holds
//! each against this.
//!
//! Every fact stands in a file: a constant that no line states is not here, and a table that has
//! one has it from somewhere else.
use super::{bytes_at, says};
#[cfg(verus_keep_ghost)]
use super::{ptr_word, range32_word, seen, word};
use crate::layout::lines::end_of_line;
#[cfg(verus_keep_ghost)]
use crate::layout::lines::line_end;
use crate::layout::words::{is_word, Word};
#[cfg(verus_keep_ghost)]
use crate::layout::words::word_is;
use crate::lt::lines::{fields, lt_family, lt_rows};
#[cfg(verus_keep_ghost)]
use crate::lt::lines::{lt_family_is, spec_fields, spec_lt_rows};
use crate::lt::{LtAxis, LtConfig, LtOp, LtProblem, LtRows};
#[cfg(verus_keep_ghost)]
use crate::lt::LtMatrix;
use coral_driver_ffi::{first_transposed, R_16BF, R_32F};
#[cfg(verus_keep_ghost)]
use coral_driver_ffi::checks::lt::spec_first_transposed;
use coral_kernel_manifest::{
    eq_bytes, family_spans, number, parse_manifest, CodeForm, ConstLine, ManifestSpan, ParamLine,
    ParsedManifest,
};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{spec_number, spec_parse, tok_eq, ParsedManifestView};
use coral_collections::same::same;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

/// The enum with a field, apart so the lint exception below covers only Verus's generated accessor.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod faults {
    use vstd::prelude::*;

    verus! {

/// Why nothing is said of a build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFault {
    /// Its file is no manifest of a kernel or of a library call.
    NotAManifest,
    /// The parameter with this index, from 0, is of a form that is not read here, or a struct whose
    /// table is not given or has a line that is not.
    Param(usize),
    /// A product of the vendor's library whose lines are not those of a product that is read here.
    Product,
}

} // verus!
}
pub use faults::RowFault;

verus! {

/// What a file says of one argument that a launch gives.
#[derive(Clone, Debug)]
pub struct SlotSaid {
    /// Its name; for a field of a struct the struct's name, a dot and the field's path.
    pub name: Vec<u8>,
    /// Its bytes: 8 for a tensor map, which is made from an address.
    pub width: u8,
    /// The most that a count given to it may be, by its bytes and its sign; 0 where it takes none.
    pub most: u64,
    /// Whether the build keeps offsets from this pointer in 32 bits.
    pub range32: bool,
    /// What the build takes the value for a multiple of.
    pub multiple_of: u64,
}

/// A [`SlotSaid`], its name as a sequence.
#[verifier::ext_equal]
pub struct SlotSaidView {
    /// See [`SlotSaid::name`].
    pub name: Seq<u8>,
    /// See [`SlotSaid::width`].
    pub width: u8,
    /// See [`SlotSaid::most`].
    pub most: u64,
    /// See [`SlotSaid::range32`].
    pub range32: bool,
    /// See [`SlotSaid::multiple_of`].
    pub multiple_of: u64,
}

impl View for SlotSaid {
    type V = SlotSaidView;

    open spec fn view(&self) -> SlotSaidView {
        SlotSaidView {
            name: self.name@,
            width: self.width,
            most: self.most,
            range32: self.range32,
            multiple_of: self.multiple_of,
        }
    }
}

/// A constant that a file states.
#[derive(Clone, Debug)]
pub struct ConstSaid {
    /// Its name.
    pub name: Vec<u8>,
    /// Its value.
    pub value: u64,
}

impl View for ConstSaid {
    type V = (Seq<u8>, u64);

    open spec fn view(&self) -> (Seq<u8>, u64) {
        (self.name@, self.value)
    }
}

/// A constant that a file states as a word that is no whole number, such as `20.0`, `-1` or
/// `"silu"`.
#[derive(Clone, Debug)]
pub struct WordSaid {
    /// Its name.
    pub name: Vec<u8>,
    /// Its value, letter for letter.
    pub value: Vec<u8>,
}

impl View for WordSaid {
    type V = (Seq<u8>, Seq<u8>);

    open spec fn view(&self) -> (Seq<u8>, Seq<u8>) {
        (self.name@, self.value@)
    }
}

/// **What the files of a build say of it.** A `Binary` (`coral_plan_schema::binary`) is what the
/// card's table claims; this is read at a start, and its one use is to hold the claim against it
/// (`coral_backend_gpu_init::tables`).
#[derive(Clone, Debug)]
pub struct BuildSaid {
    /// Its name.
    pub entry: Vec<u8>,
    /// The threads of a block; 1 in each direction for a library call.
    pub block: [u64; 3],
    /// What it takes, in the order of a launch.
    pub slots: Vec<SlotSaid>,
    /// Its whole constants, with `true` as 1 and `false` as 0; those of a library call follow from
    /// its lines.
    pub consts: Vec<ConstSaid>,
    /// Its other constants, but for those that the file says have no value (`null`). A library call
    /// has none.
    pub words: Vec<WordSaid>,
    /// The steps that it is for: more rows than the first and no more than the second.
    pub rows: Option<(u64, u64)>,
    /// Whether it is a code object, whose launch has a grid, and no library call.
    pub kernel: bool,
}

// ---------------------------------------------------------------- Views of lists
/// The views of `v`.
spec fn slots_view(v: Seq<SlotSaid>) -> Seq<SlotSaidView> {
    v.map_values(|x: SlotSaid| x@)
}

/// The views of `v`.
pub closed spec fn consts_view(v: Seq<ConstSaid>) -> Seq<(Seq<u8>, u64)> {
    v.map_values(|x: ConstSaid| x@)
}

/// The views of `v`.
pub closed spec fn words_view(v: Seq<WordSaid>) -> Seq<(Seq<u8>, Seq<u8>)> {
    v.map_values(|x: WordSaid| x@)
}

/// The view at a place is that of what stands there.
pub proof fn lemma_views_at(cs: Seq<ConstSaid>, ws: Seq<WordSaid>)
    ensures
        consts_view(cs).len() == cs.len() && words_view(ws).len() == ws.len(),
        forall|i: int| 0 <= i < cs.len() ==> #[trigger] consts_view(cs)[i] == cs[i]@,
        forall|i: int| 0 <= i < ws.len() ==> #[trigger] words_view(ws)[i] == ws[i]@,
{
}

fn push_slot(out: &mut Vec<SlotSaid>, x: SlotSaid)
    ensures
        slots_view(final(out)@) == slots_view(old(out)@).push(x@),
{
    let ghost was = out@;
    out.push(x);
    assert(slots_view(out@) =~= slots_view(was).push(x@));
}

fn push_const(out: &mut Vec<ConstSaid>, name: &[u8], value: u64)
    ensures
        consts_view(final(out)@) == consts_view(old(out)@).push((name@, value)),
{
    let ghost was = out@;
    let x = ConstSaid { name: slice_to_vec(name), value };
    out.push(x);
    assert(consts_view(out@) =~= consts_view(was).push((name@, value)));
}

// ---------------------------------------------------------------- Names of fields
/// `s` with a dot for each `[` and without each `]`: `signals[0]` is `signals.0`.
spec fn dotted(s: Seq<u8>) -> Seq<u8>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::empty()
    } else if s.last() == 93 {
        dotted(s.drop_last())
    } else {
        dotted(s.drop_last()).push(
            if s.last() == 91 {
                46
            } else {
                s.last()
            },
        )
    }
}

/// `p` is `param`, or begins with it and a dot.
spec fn is_under(param: Seq<u8>, p: Seq<u8>) -> bool {
    p.len() >= param.len() && p.take(param.len() as int) == param && (p.len() == param.len()
        || p[param.len() as int] == 46)
}

/// **The name of the field of struct `param` that its table calls `path`**: the path, behind the
/// struct's name and a dot where it does not begin with them.
spec fn field_name(param: Seq<u8>, path: Seq<u8>) -> Seq<u8> {
    let p = dotted(path);
    if is_under(param, p) {
        p
    } else {
        param.push(46) + p
    }
}

fn name_of_field(param: &[u8], b: &[u8], s: usize, e: usize) -> (r: Vec<u8>)
    requires
        s <= e <= b@.len(),
    ensures
        r@ == field_name(param@, b@.subrange(s as int, e as int)),
{
    let ghost path = b@.subrange(s as int, e as int);
    let mut p: Vec<u8> = Vec::new();
    let mut i = s;
    assert(path.take(0) =~= Seq::<u8>::empty());
    while i < e
        invariant
            s <= i <= e <= b@.len(),
            path == b@.subrange(s as int, e as int),
            p@ == dotted(path.take(i - s)),
        decreases e - i,
    {
        let c = b[i];
        proof {
            let t = path.take(i + 1 - s);
            assert(t.drop_last() =~= path.take(i - s) && t.last() == c);
        }
        if c == 91 {
            p.push(46);
        } else if c != 93 {
            p.push(c);
        }
        i += 1;
    }
    assert(path.take(i - s) =~= path);
    let n = param.len();
    let mut under = p.len() >= n && (p.len() == n || p[n] == 46);
    let mut j: usize = 0;
    while under && j < n
        invariant
            j <= n == param@.len(),
            under ==> p@.len() >= n && (p@.len() == n || p@[n as int] == 46) && forall|k: int|
                0 <= k < j ==> p@[k] == #[trigger] param@[k],
            !under ==> !is_under(param@, p@),
        decreases
                n - j + if under {
                    1int
                } else {
                    0int
                },
    {
        if p[j] != param[j] {
            assert(p@.take(n as int)[j as int] != param@[j as int]);
            under = false;
        } else {
            j += 1;
        }
    }
    if under {
        assert(p@.take(n as int) =~= param@);
        return p;
    }
    let mut out = slice_to_vec(param);
    out.push(46);
    let ghost head = out@;
    out.extend_from_slice(p.as_slice());
    assert(out@ =~= param@.push(46) + p@);
    out
}

// ---------------------------------------------------------------- What an argument is
/// The bytes of a value whose kind is the word at `f`, and the most that a count given to it may
/// be; `None` for an address and for a word that is no kind.
spec fn plain_kind(b: Seq<u8>, f: (int, int)) -> Option<(u8, u64)> {
    if word_is(b, f, Word::I64) || word_is(b, f, Word::U64) {
        Some((8, 0x7fff_ffff_ffff_ffff))
    } else if word_is(b, f, Word::I32) {
        Some((4, 0x7fff_ffff))
    } else if word_is(b, f, Word::U32) {
        Some((4, 0xffff_ffff))
    } else if word_is(b, f, Word::F64) || word_is(b, f, Word::Tmap) {
        Some((8, 0))
    } else if word_is(b, f, Word::F32) {
        Some((4, 0))
    } else if word_is(b, f, Word::Bool) {
        Some((1, 0))
    } else {
        None
    }
}

fn plain_kind_of(b: &[u8], f: (usize, usize)) -> (r: Option<(u8, u64)>)
    requires
        f.0 <= f.1 <= b@.len(),
    ensures
        r == plain_kind(b@, (f.0 as int, f.1 as int)),
{
    if is_word(b, f, Word::I64) || is_word(b, f, Word::U64) {
        Some((8, 0x7fff_ffff_ffff_ffff))
    } else if is_word(b, f, Word::I32) {
        Some((4, 0x7fff_ffff))
    } else if is_word(b, f, Word::U32) {
        Some((4, 0xffff_ffff))
    } else if is_word(b, f, Word::F64) || is_word(b, f, Word::Tmap) {
        Some((8, 0))
    } else if is_word(b, f, Word::F32) {
        Some((4, 0))
    } else if is_word(b, f, Word::Bool) {
        Some((1, 0))
    } else {
        None
    }
}

/// What line `b[s..e]` of a struct table says of struct `param`: `None` when it is not read;
/// `Some(None)` for no argument, which is a comment, another struct's line, padding, or a tensor
/// map that the build never reads; else the one argument.
spec fn line_slot(b: Seq<u8>, s: int, e: int, param: Seq<u8>) -> Option<Option<SlotSaidView>> {
    let f = spec_fields(b, s, e);
    if s >= e || b[s] == 35 {
        Some(None)
    } else if f.len() < 4 {
        None
    } else if !tok_eq(b, f[1].0, f[1].1, param) || word_is(b, f[0], Word::Pad) {
        Some(None)
    } else if !word_is(b, f[0], Word::Field) || f.len() < 5 {
        None
    } else {
        let name = field_name(param, b.subrange(f[4].0, f[4].1));
        if word_is(b, f[3], Word::Ptr) {
            match if f.len() == 7 {
                spec_number(b, f[5].0, f[5].1, 256)
            } else {
                None
            } {
                Some(n) => if word_is(b, f[6], Word::Index64) || word_is(b, f[6], Word::Range32) {
                    Some(
                        Some(
                            SlotSaidView {
                                name,
                                width: 8,
                                most: 0,
                                range32: word_is(b, f[6], Word::Range32),
                                multiple_of: n,
                            },
                        ),
                    )
                } else {
                    None
                },
                None => None,
            }
        } else if f.len() != 5 {
            None
        } else if word_is(b, f[3], Word::TmapUnread) {
            Some(None)
        } else {
            match plain_kind(b, f[3]) {
                Some((width, most)) => Some(
                    Some(SlotSaidView { name, width, most, range32: false, multiple_of: 1 }),
                ),
                None => None,
            }
        }
    }
}

/// `line_slot`, computed: `Err` for a line that is not read, `Ok(None)` for one that says no
/// argument.
fn slot_of_line(b: &[u8], s: usize, e: usize, param: &[u8]) -> (r: Result<Option<SlotSaid>, ()>)
    requires
        s <= e <= b@.len(),
    ensures
        match r {
            Err(_) => line_slot(b@, s as int, e as int, param@) is None,
            Ok(None) => line_slot(b@, s as int, e as int, param@) == Some(None::<SlotSaidView>),
            Ok(Some(x)) => line_slot(b@, s as int, e as int, param@) == Some(Some(x@)),
        },
{
    if s >= e || b[s] == 35 {
        return Ok(None);
    }
    let f = fields(b, s, e);
    let ghost g = spec_fields(b@, s as int, e as int);
    if f.len() < 4 {
        return Err(());
    }
    assert(f@[0].0 == g[0].0 && f@[1].0 == g[1].0 && f@[2].0 == g[2].0 && f@[3].0 == g[3].0);
    if !eq_bytes(b, f[1].0, f[1].1, param) || is_word(b, f[0], Word::Pad) {
        return Ok(None);
    }
    if !is_word(b, f[0], Word::Field) || f.len() < 5 {
        return Err(());
    }
    assert(f@[4].0 == g[4].0);
    let name = name_of_field(param, b, f[4].0, f[4].1);
    if is_word(b, f[3], Word::Ptr) {
        if f.len() != 7 {
            return Err(());
        }
        assert(f@[5].0 == g[5].0 && f@[6].0 == g[6].0);
        let Some(multiple_of) = number(b, f[5].0, f[5].1, 256) else {
            return Err(());
        };
        let range32 = is_word(b, f[6], Word::Range32);
        if !range32 && !is_word(b, f[6], Word::Index64) {
            return Err(());
        }
        return Ok(Some(SlotSaid { name, width: 8, most: 0, range32, multiple_of }));
    }
    if f.len() != 5 {
        return Err(());
    }
    if is_word(b, f[3], Word::TmapUnread) {
        return Ok(None);
    }
    match plain_kind_of(b, f[3]) {
        Some((width, most)) => Ok(
            Some(SlotSaid { name, width, most, range32: false, multiple_of: 1 }),
        ),
        None => Err(()),
    }
}

/// `acc`, and behind it the arguments that the lines of table `b` from byte `i` on say of struct
/// `param`; `None` when one of them is not read.
#[verifier::opaque]
spec fn table_slots(b: Seq<u8>, i: int, param: Seq<u8>, acc: Seq<SlotSaidView>) -> Option<
    Seq<SlotSaidView>,
>
    decreases b.len() + 1 - i,
{
    let e = line_end(b, i);
    if i >= b.len() || !(i <= e <= b.len()) {
        Some(acc)
    } else {
        match line_slot(b, i, e, param) {
            None => None,
            Some(None) => table_slots(b, e + 1, param, acc),
            Some(Some(x)) => table_slots(b, e + 1, param, acc.push(x)),
        }
    }
}

/// `table_slots`, computed; `false` when a line is not read.
fn add_table(b: &[u8], param: &[u8], out: &mut Vec<SlotSaid>) -> (r: bool)
    ensures
        r ==> table_slots(b@, 0, param@, slots_view(old(out)@)) == Some(slots_view(final(out)@)),
{
    let ghost was = slots_view(out@);
    let mut i: usize = 0;
    while i < b.len()
        invariant
            was == slots_view(old(out)@),
            table_slots(b@, 0, param@, was) == table_slots(b@, i as int, param@, slots_view(out@)),
        decreases b@.len() - i,
    {
        reveal_with_fuel(table_slots, 2);
        let e = end_of_line(b, i);
        match slot_of_line(b, i, e, param) {
            Err(_) => return false,
            Ok(None) => {},
            Ok(Some(x)) => push_slot(out, x),
        }
        if e == b.len() {
            assert(table_slots(b@, e + 1, param@, slots_view(out@)) == Some(slots_view(out@))) by {
                reveal(table_slots);
            }
            return true;
        }
        i = e + 1;
    }
    reveal(table_slots);
    true
}

/// The kind `null`.
spec fn null_word() -> Seq<u8> {
    seq![110u8, 117, 108, 108]
}

/// The span `s` as a pair.
spec fn at(s: ManifestSpan) -> (int, int) {
    (s.start as int, s.end as int)
}

/// `acc`, and behind it the arguments that fill the parameter of line `p` of manifest `b`: one for
/// a parameter that is no struct, and for a struct what its table says.
spec fn param_slots(
    b: Seq<u8>,
    p: ParamLine,
    table: Option<Seq<u8>>,
    acc: Seq<SlotSaidView>,
) -> Option<Seq<SlotSaidView>> {
    let name = word(b, p.name);
    let address = SlotSaidView {
        name,
        width: 8,
        most: 0,
        range32: p.hint is Some,
        multiple_of: p.divisibility,
    };
    if !(p.name.start <= p.name.end <= b.len() && p.kind.start <= p.kind.end <= b.len()) {
        None
    } else if p.hint matches Some(h) && !(word(b, h) == range32_word() && word(b, p.kind)
        == ptr_word()) {
        None
    } else if word(b, p.kind) == ptr_word() || word(b, p.kind) == null_word() {
        Some(acc.push(address))
    } else {
        match plain_kind(b, at(p.kind)) {
            Some((width, most)) => Some(
                acc.push(
                    SlotSaidView {
                        name,
                        width,
                        most,
                        range32: false,
                        // A tensor map's address is a multiple of 16 for every build: the packing
                        // asks it.
                        multiple_of: if word_is(b, at(p.kind), Word::Tmap) {
                            1
                        } else {
                            p.divisibility
                        },
                    },
                ),
            ),
            None => match table {
                Some(t) => table_slots(t, 0, name, acc),
                None => None,
            },
        }
    }
}

/// `param_slots`, computed.
fn add_param(b: &[u8], p: &ParamLine, table: Option<&[u8]>, out: &mut Vec<SlotSaid>) -> (r: bool)
    ensures
        r ==> param_slots(b@, *p, seen(table), slots_view(old(out)@)) == Some(
            slots_view(final(out)@),
        ),
{
    let (ptr, null) = ([112u8, 116, 114], [110u8, 117, 108, 108]);
    let near = [114u8, 97, 110, 103, 101, 51, 50];
    assert(ptr@ =~= ptr_word() && null@ =~= null_word() && near@ =~= range32_word());
    let Some(name) = bytes_at(b, p.name) else {
        return false;
    };
    if p.kind.start > p.kind.end || p.kind.end > b.len() {
        return false;
    }
    let address = says(b, p.kind, ptr.as_slice());
    if let Some(h) = p.hint {
        if !address || !says(b, h, near.as_slice()) {
            return false;
        }
    }
    if address || says(b, p.kind, null.as_slice()) {
        push_slot(
            out,
            SlotSaid {
                name,
                width: 8,
                most: 0,
                range32: p.hint.is_some(),
                multiple_of: p.divisibility,
            },
        );
        return true;
    }
    let k = (p.kind.start, p.kind.end);
    match plain_kind_of(b, k) {
        Some((width, most)) => {
            let multiple_of = if is_word(b, k, Word::Tmap) {
                1
            } else {
                p.divisibility
            };
            push_slot(out, SlotSaid { name, width, most, range32: false, multiple_of });
            true
        },
        None => match table {
            Some(t) => add_table(t, name.as_slice(), out),
            None => false,
        },
    }
}

/// `acc`, and behind it the arguments that fill the parameters `ps` from the `i`-th on.
spec fn params_slots(
    b: Seq<u8>,
    ps: Seq<ParamLine>,
    i: int,
    table: Option<Seq<u8>>,
    acc: Seq<SlotSaidView>,
) -> Option<Seq<SlotSaidView>>
    decreases ps.len() - i,
{
    if i >= ps.len() {
        Some(acc)
    } else {
        match param_slots(b, ps[i], table, acc) {
            Some(more) => params_slots(b, ps, i + 1, table, more),
            None => None,
        }
    }
}

/// `params_slots` of all of them, computed; the index of the first that is not read.
fn slots_of(b: &[u8], ps: &[ParamLine], table: Option<&[u8]>) -> (r: Result<Vec<SlotSaid>, usize>)
    ensures
        r matches Ok(x) ==> params_slots(b@, ps@, 0, seen(table), Seq::empty()) == Some(
            slots_view(x@),
        ),
{
    let mut out: Vec<SlotSaid> = Vec::new();
    let mut i: usize = 0;
    assert(slots_view(out@) =~= Seq::empty());
    while i < ps.len()
        invariant
            i <= ps@.len(),
            params_slots(b@, ps@, 0, seen(table), Seq::empty()) == params_slots(
                b@,
                ps@,
                i as int,
                seen(table),
                slots_view(out@),
            ),
        decreases ps@.len() - i,
    {
        if !add_param(b, &ps[i], table, &mut out) {
            return Err(i);
        }
        i += 1;
    }
    Ok(out)
}

// ---------------------------------------------------------------- Constants
/// The whole number that the word at `s` is: digits, `true` or `false`. `None` for any other word.
spec fn whole_said(b: Seq<u8>, s: ManifestSpan) -> Option<u64> {
    if !(s.start <= s.end <= b.len()) {
        None
    } else if word(b, s) == seq![116u8, 114, 117, 101] {
        Some(1)
    } else if word(b, s) == seq![102u8, 97, 108, 115, 101] {
        Some(0)
    } else {
        spec_number(b, s.start as int, s.end as int, 0x7fff_ffff_ffff_ffff)
    }
}

fn whole_of(b: &[u8], s: ManifestSpan) -> (r: Option<u64>)
    ensures
        r == whole_said(b@, s),
{
    let (yes, no) = ([116u8, 114, 117, 101], [102u8, 97, 108, 115, 101]);
    assert(yes@ =~= seq![116u8, 114, 117, 101] && no@ =~= seq![102u8, 97, 108, 115, 101]);
    if s.start > s.end || s.end > b.len() {
        None
    } else if says(b, s, yes.as_slice()) {
        Some(1)
    } else if says(b, s, no.as_slice()) {
        Some(0)
    } else {
        number(b, s.start, s.end, 0x7fff_ffff_ffff_ffff)
    }
}

/// `acc`, and behind it the whole constants of the lines `cs` from the `i`-th on. One that is no
/// whole number, such as `-1` or `0.5`, is left out: no contract reads it as a number.
spec fn const_lines(b: Seq<u8>, cs: Seq<ConstLine>, i: int, acc: Seq<(Seq<u8>, u64)>) -> Seq<
    (Seq<u8>, u64),
>
    decreases cs.len() - i,
{
    if i >= cs.len() {
        acc
    } else {
        match whole_said(b, cs[i].value) {
            Some(v) if cs[i].name.start <= cs[i].name.end <= b.len() => const_lines(
                b,
                cs,
                i + 1,
                acc.push((word(b, cs[i].name), v)),
            ),
            _ => const_lines(b, cs, i + 1, acc),
        }
    }
}

fn consts_of(b: &[u8], cs: &[ConstLine]) -> (r: Vec<ConstSaid>)
    ensures
        consts_view(r@) == const_lines(b@, cs@, 0, Seq::empty()),
{
    let mut out: Vec<ConstSaid> = Vec::new();
    let mut i: usize = 0;
    assert(consts_view(out@) =~= Seq::empty());
    while i < cs.len()
        invariant
            i <= cs@.len(),
            const_lines(b@, cs@, 0, Seq::empty()) == const_lines(
                b@,
                cs@,
                i as int,
                consts_view(out@),
            ),
        decreases cs@.len() - i,
    {
        if let (Some(v), Some(name)) = (whole_of(b, cs[i].value), bytes_at(b, cs[i].name)) {
            push_const(&mut out, name.as_slice(), v);
        }
        i += 1;
    }
    out
}

/// The value of constant `c` is a word: no whole number, and not `null`, by which a file says that
/// it has none.
spec fn is_worded(b: Seq<u8>, c: ConstLine) -> bool {
    &&& c.name.start <= c.name.end <= b.len() && c.value.start <= c.value.end <= b.len()
    &&& whole_said(b, c.value) is None && word(b, c.value) != seq![110u8, 117, 108, 108]
}

/// `acc`, and behind it the constants of the lines `cs` from the `i`-th on whose value is a word.
spec fn word_lines(b: Seq<u8>, cs: Seq<ConstLine>, i: int, acc: Seq<(Seq<u8>, Seq<u8>)>) -> Seq<
    (Seq<u8>, Seq<u8>),
>
    decreases cs.len() - i,
{
    if i >= cs.len() {
        acc
    } else if is_worded(b, cs[i]) {
        word_lines(b, cs, i + 1, acc.push((word(b, cs[i].name), word(b, cs[i].value))))
    } else {
        word_lines(b, cs, i + 1, acc)
    }
}

fn worded_of(b: &[u8], cs: &[ConstLine]) -> (r: Vec<WordSaid>)
    ensures
        words_view(r@) == word_lines(b@, cs@, 0, Seq::empty()),
{
    let null = [110u8, 117, 108, 108];
    assert(null@ =~= seq![110u8, 117, 108, 108]);
    let mut out: Vec<WordSaid> = Vec::new();
    let mut i: usize = 0;
    assert(words_view(out@) =~= Seq::empty());
    while i < cs.len()
        invariant
            i <= cs@.len() && null@ == seq![110u8, 117, 108, 108],
            word_lines(b@, cs@, 0, Seq::empty()) == word_lines(b@, cs@, i as int, words_view(out@)),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if let (Some(name), Some(value)) = (bytes_at(b, c.name), bytes_at(b, c.value)) {
            if whole_of(b, c.value).is_none() && !says(b, c.value, null.as_slice()) {
                let ghost was = out@;
                let x = WordSaid { name, value };
                out.push(x);
                assert(words_view(out@) =~= words_view(was).push(x@));
            }
        }
        i += 1;
    }
    out
}

/// The value of the first constant `name` of `all` from the `i`-th on.
pub closed spec fn const_at(all: Seq<(Seq<u8>, u64)>, name: Seq<u8>, i: int) -> Option<u64>
    decreases all.len() - i,
{
    if i >= all.len() {
        None
    } else if all[i].0 == name {
        Some(all[i].1)
    } else {
        const_at(all, name, i + 1)
    }
}

/// **The constant `name` of `all`**; `None` where the build states none of that name.
pub fn const_of(all: &[ConstSaid], name: &[u8]) -> (r: Option<u64>)
    ensures
        r == const_at(consts_view(all@), name@, 0),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            const_at(consts_view(all@), name@, 0) == const_at(consts_view(all@), name@, i as int),
        decreases all@.len() - i,
    {
        if same(all[i].name.as_slice(), name) {
            return Some(all[i].value);
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- A product of the vendor's
// library
/// The names that a library call's build has, and those that say which rows a code object is for.
#[derive(Clone, Copy)]
enum Named {
    /// `ROWS_LO`.
    RowsLo,
    /// `ROWS_HI`.
    RowsHi,
    /// `WORKSPACE_MAX`.
    WorkspaceMax,
    /// `K`.
    K,
    /// `N`.
    N,
    /// `D_BITS`.
    DBits,
    /// `W_ROW`.
    WRow,
    /// `X_ROW`.
    XRow,
    /// `D_ROW`.
    DRow,
    /// `WEIGHT_TRANSPOSED`.
    WeightTransposed,
    /// `ADDS_TO_OUT`.
    AddsToOut,
    /// `BATCH`.
    Batch,
    /// `W_STEP`.
    WStep,
    /// `X_STEP`.
    XStep,
    /// `D_STEP`.
    DStep,
    /// `WV_N`.
    WvN,
    /// `weight`.
    SlotWeight,
    /// `x`.
    SlotX,
    /// `d`.
    SlotD,
    /// `rows`.
    SlotRows,
    /// `workspace`.
    SlotWorkspace,
    /// `workspace_bytes`.
    SlotWorkspaceBytes,
}

/// The bytes of a name.
spec fn spelled(k: Named) -> Seq<u8> {
    match k {
        Named::RowsLo => seq![82u8, 79, 87, 83, 95, 76, 79],
        Named::RowsHi => seq![82u8, 79, 87, 83, 95, 72, 73],
        Named::WorkspaceMax => seq![87u8, 79, 82, 75, 83, 80, 65, 67, 69, 95, 77, 65, 88],
        Named::K => seq![75u8],
        Named::N => seq![78u8],
        Named::DBits => seq![68u8, 95, 66, 73, 84, 83],
        Named::WRow => seq![87u8, 95, 82, 79, 87],
        Named::XRow => seq![88u8, 95, 82, 79, 87],
        Named::DRow => seq![68u8, 95, 82, 79, 87],
        Named::WeightTransposed => seq![
            87u8,
            69,
            73,
            71,
            72,
            84,
            95,
            84,
            82,
            65,
            78,
            83,
            80,
            79,
            83,
            69,
            68,
        ],
        Named::AddsToOut => seq![65u8, 68, 68, 83, 95, 84, 79, 95, 79, 85, 84],
        Named::Batch => seq![66u8, 65, 84, 67, 72],
        Named::WStep => seq![87u8, 95, 83, 84, 69, 80],
        Named::XStep => seq![88u8, 95, 83, 84, 69, 80],
        Named::DStep => seq![68u8, 95, 83, 84, 69, 80],
        Named::WvN => seq![87u8, 86, 95, 78],
        Named::SlotWeight => seq![119u8, 101, 105, 103, 104, 116],
        Named::SlotX => seq![120u8],
        Named::SlotD => seq![100u8],
        Named::SlotRows => seq![114u8, 111, 119, 115],
        Named::SlotWorkspace => seq![119u8, 111, 114, 107, 115, 112, 97, 99, 101],
        Named::SlotWorkspaceBytes => seq![
            119u8,
            111,
            114,
            107,
            115,
            112,
            97,
            99,
            101,
            95,
            98,
            121,
            116,
            101,
            115,
        ],
    }
}

fn spell_name(k: Named) -> (r: Vec<u8>)
    ensures
        r@ == spelled(k),
{
    match k {
        Named::RowsLo => {
            let w = [82u8, 79, 87, 83, 95, 76, 79];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::RowsHi => {
            let w = [82u8, 79, 87, 83, 95, 72, 73];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::WorkspaceMax => {
            let w = [87u8, 79, 82, 75, 83, 80, 65, 67, 69, 95, 77, 65, 88];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::K => {
            let w = [75u8];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::N => {
            let w = [78u8];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::DBits => {
            let w = [68u8, 95, 66, 73, 84, 83];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::WRow => {
            let w = [87u8, 95, 82, 79, 87];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::XRow => {
            let w = [88u8, 95, 82, 79, 87];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::DRow => {
            let w = [68u8, 95, 82, 79, 87];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::WeightTransposed => {
            let w = [87u8, 69, 73, 71, 72, 84, 95, 84, 82, 65, 78, 83, 80, 79, 83, 69, 68];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::AddsToOut => {
            let w = [65u8, 68, 68, 83, 95, 84, 79, 95, 79, 85, 84];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::Batch => {
            let w = [66u8, 65, 84, 67, 72];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::WStep => {
            let w = [87u8, 95, 83, 84, 69, 80];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::XStep => {
            let w = [88u8, 95, 83, 84, 69, 80];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::DStep => {
            let w = [68u8, 95, 83, 84, 69, 80];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::WvN => {
            let w = [87u8, 86, 95, 78];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::SlotWeight => {
            let w = [119u8, 101, 105, 103, 104, 116];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::SlotX => {
            let w = [120u8];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::SlotD => {
            let w = [100u8];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::SlotRows => {
            let w = [114u8, 111, 119, 115];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::SlotWorkspace => {
            let w = [119u8, 111, 114, 107, 115, 112, 97, 99, 101];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
        Named::SlotWorkspaceBytes => {
            let w = [119u8, 111, 114, 107, 115, 112, 97, 99, 101, 95, 98, 121, 116, 101, 115];
            assert(w@ =~= spelled(k));
            slice_to_vec(w.as_slice())
        },
    }
}

/// Whether the operation `o` takes the weight transposed; `None` for an operation of another form.
spec fn transposed(o: LtOp) -> Option<bool> {
    if o.scale == R_32F {
        spec_first_transposed(o.compute, o.trans_a, o.trans_b)
    } else {
        None
    }
}

fn is_transposed(o: &LtOp) -> (r: Option<bool>)
    ensures
        r == transposed(*o),
{
    if o.scale == R_32F {
        first_transposed(o.compute, o.trans_a, o.trans_b)
    } else {
        None
    }
}

/// Matrix `m` has a column for each row of the launch.
spec fn grows(m: LtMatrix) -> bool {
    m.m_axis is Cols && m.cols == 0
}

/// `p` is a product that is read here: of a fixed weight of bf16 with rows of bf16, into rows of
/// bf16 or f32, where what is added to is what is written.
spec fn is_product(p: LtProblem) -> bool {
    &&& p.a.m_axis is Fixed && p.a.cols != 0 && grows(p.b) && grows(p.d) && p.c == p.d
    &&& p.a.dtype == R_16BF && p.b.dtype == R_16BF && (p.d.dtype == R_16BF || p.d.dtype == R_32F)
    &&& p.batch.stride_c == p.batch.stride_d
    &&& transposed(p.op) matches Some(t) && if t {
        p.a.rows == p.b.rows && p.a.cols == p.d.rows
    } else {
        p.a.rows == p.d.rows && p.a.cols == p.b.rows
    }
}

fn is_product_of(p: &LtProblem) -> (r: bool)
    ensures
        r == is_product(*p),
{
    let fixed = matches!(p.a.m_axis, LtAxis::Fixed) && p.a.cols != 0;
    let grow = matches!(p.b.m_axis, LtAxis::Cols) && p.b.cols == 0
        && matches!(p.d.m_axis, LtAxis::Cols) && p.d.cols == 0;
    let bits = p.a.dtype == R_16BF && p.b.dtype == R_16BF && (p.d.dtype == R_16BF || p.d.dtype
        == R_32F);
    if !fixed || !grow || !bits || !p.c.same(&p.d) || p.batch.stride_c != p.batch.stride_d {
        return false;
    }
    match is_transposed(&p.op) {
        Some(true) => p.a.rows == p.b.rows && p.a.cols == p.d.rows,
        Some(false) => p.a.rows == p.d.rows && p.a.cols == p.b.rows,
        None => false,
    }
}

/// `acc`, and behind it the constant `k` of value `v` where `there`.
spec fn with_const(acc: Seq<(Seq<u8>, u64)>, there: bool, k: Named, v: u64) -> Seq<(Seq<u8>, u64)> {
    if there {
        acc.push((spelled(k), v))
    } else {
        acc
    }
}

fn add_const(out: &mut Vec<ConstSaid>, there: bool, k: Named, v: u64)
    ensures
        consts_view(final(out)@) == with_const(consts_view(old(out)@), there, k, v),
{
    if there {
        let name = spell_name(k);
        push_const(out, name.as_slice(), v);
    }
}

/// `p` is one product, whose strides say nothing.
spec fn is_alone(p: LtProblem) -> bool {
    p.batch.count == 1 && p.batch.stride_a == 0 && p.batch.stride_b == 0 && p.batch.stride_d == 0
}

/// The sizes of product `p`: always its rows `r`, its workspace, the numbers of a row that it takes
/// (`K`) and gives (`N`); and of what a plain product does not have, each that this one has.
spec fn product_consts(p: LtProblem, c: LtConfig, r: LtRows) -> Seq<(Seq<u8>, u64)> {
    let (k, n) = (p.b.rows, p.d.rows);
    let many = !is_alone(p);
    let s = with_const(Seq::empty(), true, Named::RowsLo, r.lo);
    let s = with_const(s, true, Named::RowsHi, r.hi);
    let s = with_const(s, true, Named::WorkspaceMax, c.workspace_max);
    let s = with_const(s, true, Named::K, k);
    let s = with_const(s, true, Named::N, n);
    let s = with_const(s, p.d.dtype == R_32F, Named::DBits, 32);
    let s = with_const(s, p.a.ld != p.a.rows, Named::WRow, p.a.ld);
    let s = with_const(s, p.b.ld != k, Named::XRow, p.b.ld);
    let s = with_const(s, p.d.ld != n, Named::DRow, p.d.ld);
    let s = with_const(s, transposed(p.op) == Some(false), Named::WeightTransposed, 0);
    let s = with_const(s, p.op.beta != 0, Named::AddsToOut, p.op.beta as u64);
    let s = with_const(s, many, Named::Batch, p.batch.count as u64);
    let s = with_const(s, many, Named::WStep, p.batch.stride_a);
    let s = with_const(s, many, Named::XStep, p.batch.stride_b);
    with_const(s, many, Named::DStep, p.batch.stride_d)
}

fn consts_of_product(p: &LtProblem, c: &LtConfig, r: &LtRows) -> (out: Vec<ConstSaid>)
    ensures
        consts_view(out@) == product_consts(*p, *c, *r),
{
    hide(spelled);
    let many = !(p.batch.count == 1 && p.batch.stride_a == 0 && p.batch.stride_b == 0
        && p.batch.stride_d == 0);
    let plain = matches!(is_transposed(&p.op), Some(false));
    let mut out: Vec<ConstSaid> = Vec::new();
    assert(consts_view(out@) =~= Seq::empty());
    add_const(&mut out, true, Named::RowsLo, r.lo);
    add_const(&mut out, true, Named::RowsHi, r.hi);
    add_const(&mut out, true, Named::WorkspaceMax, c.workspace_max);
    add_const(&mut out, true, Named::K, p.b.rows);
    add_const(&mut out, true, Named::N, p.d.rows);
    add_const(&mut out, p.d.dtype == R_32F, Named::DBits, 32);
    add_const(&mut out, p.a.ld != p.a.rows, Named::WRow, p.a.ld);
    add_const(&mut out, p.b.ld != p.b.rows, Named::XRow, p.b.ld);
    add_const(&mut out, p.d.ld != p.d.rows, Named::DRow, p.d.ld);
    add_const(&mut out, plain, Named::WeightTransposed, 0);
    add_const(&mut out, p.op.beta != 0, Named::AddsToOut, p.op.beta as u64);
    add_const(&mut out, many, Named::Batch, p.batch.count as u64);
    add_const(&mut out, many, Named::WStep, p.batch.stride_a);
    add_const(&mut out, many, Named::XStep, p.batch.stride_b);
    add_const(&mut out, many, Named::DStep, p.batch.stride_d);
    out
}

/// Word `s` of a library call: three addresses, the rows, the workspace and its size. `takes` is
/// what the library takes each for a multiple of; nothing is asked of a workspace of no bytes,
/// which is NULL.
spec fn word_slot(s: int, takes: [u64; 6], space: bool) -> SlotSaidView {
    let address = |k: Named, multiple_of: u64|
        SlotSaidView { name: spelled(k), width: 8, most: 0, range32: false, multiple_of };
    if s == 0 {
        address(Named::SlotWeight, takes@[0])
    } else if s == 1 {
        address(Named::SlotX, takes@[1])
    } else if s == 2 {
        address(Named::SlotD, takes@[2])
    } else if s == 3 {
        SlotSaidView {
            name: spelled(Named::SlotRows),
            width: 4,
            most: 0x7fff_ffff,
            range32: false,
            multiple_of: takes@[3],
        }
    } else if s == 4 {
        address(
            Named::SlotWorkspace,
            if space {
                takes@[4]
            } else {
                1
            },
        )
    } else {
        SlotSaidView {
            name: spelled(Named::SlotWorkspaceBytes),
            width: 8,
            most: 0x7fff_ffff_ffff_ffff,
            range32: false,
            multiple_of: takes@[5],
        }
    }
}

fn word_of(s: usize, takes: &[u64; 6], space: bool) -> (r: SlotSaid)
    requires
        s < 6,
    ensures
        r@ == word_slot(s as int, *takes, space),
{
    let (name, width, most) = match s {
        0 => (Named::SlotWeight, 8, 0),
        1 => (Named::SlotX, 8, 0),
        2 => (Named::SlotD, 8, 0),
        3 => (Named::SlotRows, 4, 0x7fff_ffff),
        4 => (Named::SlotWorkspace, 8, 0),
        _ => (Named::SlotWorkspaceBytes, 8, 0x7fff_ffff_ffff_ffff),
    };
    let multiple_of = if s == 4 && !space {
        1
    } else {
        takes[s]
    };
    SlotSaid { name: spell_name(name), width, most, range32: false, multiple_of }
}

fn words_of_product(takes: &[u64; 6], space: bool) -> (r: Vec<SlotSaid>)
    ensures
        slots_view(r@) == Seq::new(6, |s: int| word_slot(s, *takes, space)),
{
    let mut out: Vec<SlotSaid> = Vec::new();
    let mut s: usize = 0;
    while s < 6
        invariant
            s <= 6 && out@.len() == s,
            forall|j: int| 0 <= j < s ==> (#[trigger] out@[j])@ == word_slot(j, *takes, space),
        decreases 6 - s,
    {
        out.push(word_of(s, takes, space));
        s += 1;
    }
    assert(slots_view(out@) =~= Seq::new(6, |s: int| word_slot(s, *takes, space)));
    out
}

// ---------------------------------------------------------------- A build
/// The steps that a code object with the constants `cs` is for: `ROWS_LO < rows <= ROWS_HI`, or
/// `WV_N` rows exactly. `None` where it states neither: it stands in no list of builds.
spec fn code_rows(cs: Seq<(Seq<u8>, u64)>) -> Option<(u64, u64)> {
    match (
        const_at(cs, spelled(Named::RowsLo), 0),
        const_at(cs, spelled(Named::RowsHi), 0),
        const_at(cs, spelled(Named::WvN), 0),
    ) {
        (Some(lo), Some(hi), _) => Some((lo, hi)),
        (_, _, Some(n)) if n > 0 => Some(((n - 1) as u64, n)),
        _ => None,
    }
}

fn rows_of_code(cs: &[ConstSaid]) -> (r: Option<(u64, u64)>)
    ensures
        r == code_rows(consts_view(cs@)),
{
    let (lo, hi, n) = (
        spell_name(Named::RowsLo),
        spell_name(Named::RowsHi),
        spell_name(Named::WvN),
    );
    let (lo, hi) = (const_of(cs, lo.as_slice()), const_of(cs, hi.as_slice()));
    let n = const_of(cs, n.as_slice());
    if let (Some(lo), Some(hi)) = (lo, hi) {
        return Some((lo, hi));
    }
    match n {
        Some(n) if n > 0 => Some((n - 1, n)),
        _ => None,
    }
}

/// The lines of manifest `b` say product `p` with configuration `c` for the rows `r`.
spec fn product_is(
    b: Seq<u8>,
    m: ParsedManifestView,
    p: LtProblem,
    c: LtConfig,
    r: LtRows,
) -> bool {
    &&& lt_family_is(b, m.family.map_values(|s: ManifestSpan| (s.start, s.end)), p, c)
    &&& m.optional.rows matches Some(s) && spec_lt_rows(b, s.start as int, s.end as int) == Some(r)
    &&& is_product(p)
}

/// **`x` is what the files of a build say of it**: its manifest `b`, the table `table` of its
/// structs, and for a call of the vendor's library what the library takes each word of a launch for
/// a multiple of.
pub closed spec fn row_said(
    x: BuildSaid,
    b: Seq<u8>,
    table: Option<Seq<u8>>,
    takes: [u64; 6],
) -> bool {
    spec_parse(b) matches Ok(m) && x.entry@ == word(b, m.entry) && match m.code {
        CodeForm::Kernel(l) => {
            &&& x.kernel && x.block@ == seq![l.block.x as u64, l.block.y as u64, l.block.z as u64]
            &&& params_slots(b, m.params, 0, table, Seq::empty()) == Some(slots_view(x.slots@))
            &&& consts_view(x.consts@) == const_lines(b, m.consts, 0, Seq::empty())
            &&& words_view(x.words@) == word_lines(b, m.consts, 0, Seq::empty())
            &&& x.rows == code_rows(consts_view(x.consts@))
        },
        CodeForm::Library => {
            &&& !x.kernel && x.block@ == seq![1u64, 1, 1] && x.words@.len() == 0
            &&& exists|p: LtProblem, c: LtConfig, r: LtRows| #[trigger]
                product_is(b, m, p, c, r) && consts_view(x.consts@) == product_consts(p, c, r)
                    && slots_view(x.slots@) == Seq::new(
                    6,
                    |s: int| word_slot(s, takes, c.workspace_max > 0),
                ) && x.rows == Some((r.lo, r.hi))
        },
        _ => false,
    }
}

/// The product that manifest `b` says.
fn product_of(b: &[u8], m: &ParsedManifest) -> (r: Option<(LtProblem, LtConfig, LtRows)>)
    ensures
        r matches Some(x) ==> product_is(b@, m@, x.0, x.1, x.2),
{
    let s = m.optional.rows?;
    let rows = lt_rows(b, s.start, s.end)?;
    let lines = family_spans(m, b)?;
    assert(lines@ =~= m@.family.map_values(|s: ManifestSpan| (s.start, s.end)));
    let (p, c) = match lt_family(b, lines.as_slice()) {
        Ok(x) => x,
        Err(_) => return None,
    };
    if !is_product_of(&p) {
        return None;
    }
    Some((p, c, rows))
}

/// **What the files of a build say of it** (`row_said`).
///
/// # Errors
/// Why nothing is said of it.
pub fn row_of(manifest: &[u8], table: Option<&[u8]>, takes: &[u64; 6]) -> (r: Result<
    BuildSaid,
    RowFault,
>)
    ensures
        r matches Ok(x) ==> row_said(x, manifest@, seen(table), *takes),
{
    let Ok(m) = parse_manifest(manifest) else {
        return Err(RowFault::NotAManifest);
    };
    let Some(entry) = bytes_at(manifest, m.entry) else {
        return Err(RowFault::NotAManifest);
    };
    match m.code {
        CodeForm::Kernel(l) => {
            let slots = match slots_of(manifest, m.params.as_slice(), table) {
                Ok(x) => x,
                Err(i) => return Err(RowFault::Param(i)),
            };
            let consts = consts_of(manifest, m.consts.as_slice());
            let words = worded_of(manifest, m.consts.as_slice());
            let rows = rows_of_code(consts.as_slice());
            let block = [l.block.x as u64, l.block.y as u64, l.block.z as u64];
            assert(block@ =~= seq![l.block.x as u64, l.block.y as u64, l.block.z as u64]);
            Ok(BuildSaid { entry, block, slots, consts, words, rows, kernel: true })
        },
        CodeForm::Library => {
            let Some((p, c, r)) = product_of(manifest, &m) else {
                return Err(RowFault::Product);
            };
            let consts = consts_of_product(&p, &c, &r);
            let slots = words_of_product(takes, c.workspace_max > 0);
            let block = [1u64, 1, 1];
            assert(block@ =~= seq![1u64, 1, 1]);
            assert(product_is(manifest@, m@, p, c, r));
            Ok(
                BuildSaid {
                    entry,
                    block,
                    slots,
                    consts,
                    words: Vec::new(),
                    rows: Some((r.lo, r.hi)),
                    kernel: false,
                },
            )
        },
        _ => Err(RowFault::NotAManifest),
    }
}

} // verus!
