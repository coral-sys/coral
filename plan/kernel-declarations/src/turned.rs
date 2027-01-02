//! **What a start takes of a declared kernel** ([`kernel_of`]): the declaration of a card's text
//! ([`DeclaredWire`]) as the plan checker reads it, one function for every card. Its promise,
//! `taken`, says each field.
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::*;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, DeclaredOp, OwnRead, RoleData};
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::contract_data::{AssertWire, ViewWire};
use coral_plan_schema::declared::{
    DeclaredBuffer, DeclaredParam, DeclaredWire, DeclaredWords, OwnReadWire,
};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::from_wire::{same_assert, same_view};
use coral_plan_verifier::from_wire::{assert_of, view_of};
use coral_plan_verifier::own_devices::contract_on_devices;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::own_devices::contract_placed;
use coral_plan_verifier::own_reads_wire::own_read_of;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::own_reads_wire::same_own_read;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Where a buffer may begin
/// The largest power of two that divides `w`, a number above 0.
pub closed spec fn power_in(w: nat) -> nat
    decreases w,
{
    if w > 0 && w % 2 == 0 {
        2 * power_in(w / 2)
    } else {
        1
    }
}

/// Of these cells each in buffer `n` is as wide as a multiple of no larger power of two than `at`.
pub closed spec fn cells_begin(cells: Seq<CellData>, n: u64, at: u64) -> bool {
    forall|i: int|
        0 <= i < cells.len() && (#[trigger] cells[i]).buffer.0 == n && cells[i].width > 0
            ==> power_in(cells[i].width as nat) <= at
}

/// `cells_begin` for the cells of a view.
pub closed spec fn view_begins(v: ViewData, n: u64, at: u64) -> bool {
    cells_begin(v.cells@, n, at) && cells_begin(v.write_units@, n, at)
}

/// `cells_begin` for each view of a list.
pub closed spec fn views_begin(all: Seq<ViewData>, n: u64, at: u64) -> bool {
    forall|i: int| 0 <= i < all.len() ==> view_begins(#[trigger] all[i], n, at)
}

/// **Buffer `n` of the contract begins at a multiple of `at`**, a power of two, by which each
/// number that the contract shows there lies as its width asks.
pub closed spec fn begins(c: ContractData, n: u64, at: u64) -> bool {
    &&& power_in(at as nat) == at
    &&& forall|e: int|
        0 <= e < c.events@.len() ==> views_begin((#[trigger] c.events@[e]).reads@, n, at)
            && views_begin(c.events@[e].writes@, n, at)
    &&& forall|p: int|
        0 <= p < c.inputs@.len() ==> view_begins((#[trigger] c.inputs@[p]).view, n, at)
    &&& forall|o: int|
        0 <= o < c.outputs@.len() ==> view_begins((#[trigger] c.outputs@[o]).view, n, at)
}

/// Computes `power_in`.
fn power(w: u64) -> (r: u64)
    requires
        w > 0,
    ensures
        r == power_in(w as nat) && 0 < r <= w && power_in(r as nat) == r,
    decreases w,
{
    if w % 2 == 0 {
        2 * power(w / 2)
    } else {
        1
    }
}

/// The larger one of `at` and what the cells ask.
fn after_cells(cells: &Vec<CellData>, n: u64, at: u64) -> (r: u64)
    requires
        power_in(at as nat) == at,
    ensures
        r >= at && power_in(r as nat) == r && cells_begin(cells@, n, r),
{
    let mut r = at;
    let mut i = 0;
    while i < cells.len()
        invariant
            i <= cells@.len() && r >= at && power_in(r as nat) == r,
            forall|k: int|
                0 <= k < i && (#[trigger] cells@[k]).buffer.0 == n && cells@[k].width > 0
                    ==> power_in(cells@[k].width as nat) <= r,
        decreases cells.len() - i,
    {
        let x = &cells[i];
        if x.buffer.0 == n && x.width > 0 {
            let p = power(x.width);
            if p > r {
                r = p;
            }
        }
        i += 1;
    }
    r
}

fn after_view(v: &ViewData, n: u64, at: u64) -> (r: u64)
    requires
        power_in(at as nat) == at,
    ensures
        r >= at && power_in(r as nat) == r && view_begins(*v, n, r),
{
    let r = after_cells(&v.cells, n, at);
    after_cells(&v.write_units, n, r)
}

fn after_views(all: &Vec<ViewData>, n: u64, at: u64) -> (r: u64)
    requires
        power_in(at as nat) == at,
    ensures
        r >= at && power_in(r as nat) == r && views_begin(all@, n, r),
{
    let mut r = at;
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len() && r >= at && power_in(r as nat) == r,
            forall|k: int| 0 <= k < i ==> view_begins(#[trigger] all@[k], n, r),
        decreases all.len() - i,
    {
        r = after_view(&all[i], n, r);
        i += 1;
    }
    r
}

fn begins_at(c: &ContractData, n: u64) -> (r: u64)
    ensures
        begins(*c, n, r),
{
    let mut r = 1;
    let mut i = 0;
    while i < c.events.len()
        invariant
            i <= c.events@.len() && power_in(r as nat) == r,
            forall|e: int|
                0 <= e < i ==> views_begin((#[trigger] c.events@[e]).reads@, n, r) && views_begin(
                    c.events@[e].writes@,
                    n,
                    r,
                ),
        decreases c.events.len() - i,
    {
        r = after_views(&c.events[i].reads, n, r);
        r = after_views(&c.events[i].writes, n, r);
        i += 1;
    }
    let ghost of_events = r;
    let mut i = 0;
    while i < c.inputs.len()
        invariant
            i <= c.inputs@.len() && r >= of_events && power_in(r as nat) == r,
            forall|p: int| 0 <= p < i ==> view_begins((#[trigger] c.inputs@[p]).view, n, r),
        decreases c.inputs.len() - i,
    {
        r = after_view(&c.inputs[i].view, n, r);
        i += 1;
    }
    let ghost of_inputs = r;
    let mut i = 0;
    while i < c.outputs.len()
        invariant
            i <= c.outputs@.len() && r >= of_inputs && power_in(r as nat) == r,
            forall|o: int| 0 <= o < i ==> view_begins((#[trigger] c.outputs@[o]).view, n, r),
        decreases c.outputs.len() - i,
    {
        r = after_view(&c.outputs[i].view, n, r);
        i += 1;
    }
    r
}

// ---------------------------------------------------------------- The kernel
/// Buffer `n` as a start takes it. Of a table with a row for each request no bytes are said, for
/// how many it has depends on the plan's requests, as a pool's depend on its pages.
pub closed spec fn role_taken(c: ContractData, n: u64, x: DeclaredBuffer, r: RoleData) -> bool {
    &&& r.bytes == if x.requests == 0 {
        x.bytes
    } else {
        None
    }
    &&& r.rank == x.rank
    &&& r.scratch == (x.usage is Scratch)
    &&& begins(c, n, r.align)
}

/// An operation as a start takes it.
pub closed spec fn op_taken(x: DeclaredWords, k: DeclaredOp) -> bool {
    k.id@ == x.0@ && k.words@ == x.1@
}

/// A number format as a start takes it: each of its words is said.
pub closed spec fn codec_taken(x: (u64, DeclaredWords), k: (u64, RegisteredSpec)) -> bool {
    &&& k.0 == x.0 && k.1.id@ == x.1.0@
    &&& k.1.attributes@.len() == x.1.1@.len()
    &&& forall|i: int| 0 <= i < x.1.1@.len() ==> x.1.1@[i] == Some(#[trigger] k.1.attributes@[i])
}

/// **`k` is the kernel that `x` declares**, as the plan checker reads it: the contract with each
/// launch on the device of its rank, and beside it each operation, number format, range, buffer,
/// placing input, masked view, named read of its own scratch and fact asked for the value alone
/// that `x` has, and no other.
pub closed spec fn taken(x: DeclaredWire, k: DeclaredKernel) -> bool {
    &&& contract_placed(x.contract, k.contract)
    &&& k.ops@.len() == x.ops@.len()
    &&& forall|i: int| 0 <= i < x.ops@.len() ==> op_taken(x.ops@[i], #[trigger] k.ops@[i])
    &&& k.codecs@.len() == x.codecs@.len()
    &&& forall|i: int|
        0 <= i < x.codecs@.len() ==> codec_taken(x.codecs@[i], #[trigger] k.codecs@[i])
    &&& k.params@.len() == x.params@.len()
    &&& forall|i: int|
        0 <= i < x.params@.len() ==> x.params@[i].range == Some(#[trigger] k.params@[i])
    &&& k.roles@.len() == x.buffers@.len()
    &&& forall|i: int|
        0 <= i < x.buffers@.len() ==> role_taken(
            k.contract,
            i as u64,
            x.buffers@[i],
            #[trigger] k.roles@[i],
        )
    &&& k.places@ == x.placement_ports@
    &&& k.masked@.len() == x.masked@.len()
    &&& forall|i: int| 0 <= i < x.masked@.len() ==> same_view(x.masked@[i], #[trigger] k.masked@[i])
    &&& k.own_reads@.len() == x.own_reads@.len()
    &&& forall|i: int|
        0 <= i < x.own_reads@.len() ==> same_own_read(x.own_reads@[i], #[trigger] k.own_reads@[i])
    &&& k.for_value@.len() == x.for_value@.len()
    &&& forall|i: int|
        0 <= i < x.for_value@.len() ==> same_assert(x.for_value@[i], #[trigger] k.for_value@[i])
}

fn ops_of(all: Vec<DeclaredWords>) -> (r: Vec<DeclaredOp>)
    ensures
        r@.len() == all@.len(),
        forall|i: int| 0 <= i < all@.len() ==> op_taken(all@[i], #[trigger] r@[i]),
{
    let mut r: Vec<DeclaredOp> = Vec::with_capacity(all.len());
    for x in it: all
        invariant
            it.seq() == all@,
            r@.len() == it.index@,
            forall|i: int| 0 <= i < r@.len() ==> op_taken(all@[i], #[trigger] r@[i]),
    {
        let (id, words) = x;
        r.push(DeclaredOp { id: id.to_owned(), words });
    }
    r
}

/// The words of a format, if each is said.
fn all_said(words: Vec<Option<u64>>) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(out) ==> out@.len() == words@.len() && forall|i: int|
            0 <= i < words@.len() ==> words@[i] == Some(#[trigger] out@[i]),
{
    let mut out: Vec<u64> = Vec::with_capacity(words.len());
    for w in it: words
        invariant
            it.seq() == words@,
            out@.len() == it.index@,
            forall|i: int| 0 <= i < out@.len() ==> words@[i] == Some(#[trigger] out@[i]),
    {
        out.push(w?);
    }
    Some(out)
}

fn codecs_of(all: Vec<(u64, DeclaredWords)>) -> (r: Option<Vec<(u64, RegisteredSpec)>>)
    ensures
        r matches Some(out) ==> out@.len() == all@.len() && forall|i: int|
            0 <= i < all@.len() ==> codec_taken(all@[i], #[trigger] out@[i]),
{
    let mut out: Vec<(u64, RegisteredSpec)> = Vec::with_capacity(all.len());
    for x in it: all
        invariant
            it.seq() == all@,
            out@.len() == it.index@,
            forall|i: int| 0 <= i < out@.len() ==> codec_taken(all@[i], #[trigger] out@[i]),
    {
        let (n, (id, words)) = x;
        let attributes = all_said(words)?;
        out.push((n, RegisteredSpec { id: id.to_owned(), attributes }));
    }
    Some(out)
}

fn ranges_of(all: &Vec<DeclaredParam>) -> (r: Option<Vec<(i64, i64)>>)
    ensures
        r matches Some(out) ==> out@.len() == all@.len() && forall|i: int|
            0 <= i < all@.len() ==> all@[i].range == Some(#[trigger] out@[i]),
{
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(all.len());
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> all@[k].range == Some(#[trigger] out@[k]),
        decreases all.len() - i,
    {
        out.push(all[i].range?);
        i += 1;
    }
    Some(out)
}

fn roles_of(c: &ContractData, all: &Vec<DeclaredBuffer>) -> (r: Vec<RoleData>)
    ensures
        r@.len() == all@.len(),
        forall|i: int| 0 <= i < all@.len() ==> role_taken(*c, i as u64, all@[i], #[trigger] r@[i]),
{
    let mut out: Vec<RoleData> = Vec::with_capacity(all.len());
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            out@.len() == i,
            forall|k: int| 0 <= k < i ==> role_taken(*c, k as u64, all@[k], #[trigger] out@[k]),
        decreases all.len() - i,
    {
        let x = &all[i];
        out.push(
            RoleData {
                bytes: if x.requests == 0 {
                    x.bytes
                } else {
                    None
                },
                rank: x.rank,
                align: begins_at(c, i as u64),
                scratch: matches!(x.usage, BinaryUse::Scratch),
            },
        );
        i += 1;
    }
    out
}

fn views_of(all: Vec<ViewWire>) -> (r: Vec<ViewData>)
    ensures
        r@.len() == all@.len(),
        forall|i: int| 0 <= i < all@.len() ==> same_view(all@[i], #[trigger] r@[i]),
{
    let mut r: Vec<ViewData> = Vec::with_capacity(all.len());
    for x in it: all
        invariant
            it.seq() == all@,
            r@.len() == it.index@,
            forall|i: int| 0 <= i < r@.len() ==> same_view(all@[i], #[trigger] r@[i]),
    {
        r.push(view_of(x));
    }
    r
}

fn own_reads_of(all: Vec<OwnReadWire>) -> (r: Vec<OwnRead>)
    ensures
        r@.len() == all@.len(),
        forall|i: int| 0 <= i < all@.len() ==> same_own_read(all@[i], #[trigger] r@[i]),
{
    let mut r: Vec<OwnRead> = Vec::with_capacity(all.len());
    for x in it: all
        invariant
            it.seq() == all@,
            r@.len() == it.index@,
            forall|i: int| 0 <= i < r@.len() ==> same_own_read(all@[i], #[trigger] r@[i]),
    {
        r.push(own_read_of(x));
    }
    r
}

fn asserts_of(all: Vec<AssertWire>) -> (r: Vec<AssertData>)
    ensures
        r@.len() == all@.len(),
        forall|i: int| 0 <= i < all@.len() ==> same_assert(all@[i], #[trigger] r@[i]),
{
    let mut r: Vec<AssertData> = Vec::with_capacity(all.len());
    for x in it: all
        invariant
            it.seq() == all@,
            r@.len() == it.index@,
            forall|i: int| 0 <= i < r@.len() ==> same_assert(all@[i], #[trigger] r@[i]),
    {
        r.push(assert_of(x));
    }
    r
}

/// **The declared kernel `x`, as a start takes it** (`taken`). `None`, so that the kernel has no
/// declaration, where a parameter's range lacks an end, a word of a format is left open, or a
/// launch names a device itself.
#[must_use]
pub fn kernel_of(x: DeclaredWire) -> (r: Option<DeclaredKernel>)
    ensures
        r matches Some(k) ==> taken(x, k),
{
    let DeclaredWire {
        contract,
        builds: _,
        ops,
        codecs,
        params,
        buffers,
        placement_ports: places,
        masked,
        own_reads,
        for_value,
        once_launches: _,
    } = x;
    let placed = contract_on_devices(contract)?;
    let roles = roles_of(&placed, &buffers);
    Some(
        DeclaredKernel {
            contract: placed,
            ops: ops_of(ops),
            codecs: codecs_of(codecs)?,
            params: ranges_of(&params)?,
            roles,
            places,
            masked: views_of(masked),
            own_reads: own_reads_of(own_reads),
            for_value: asserts_of(for_value),
        },
    )
}

} // verus!
