//! **Whether all that a contract reads is on the GPUs** (`check_on_gpus`), and all that says where
//! its bytes are, asked of the plan's data. A kernel's result depends on the bytes of its buffers'
//! devices alone, and a result that is written down is given for the GPUs' bytes. What it writes
//! may be on a host: a copy brings it there.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::frame::*;
#[cfg(verus_keep_ghost)]
use super::rows::rows_placed;
#[cfg(verus_keep_ghost)]
use super::met::contract_on;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The devices that are no host.
pub open spec fn gpus(devices: Seq<DeviceInfo>) -> ISet<DeviceId> {
    ISet::new(|x: DeviceId| !is_host(devices, x))
}

/// Where a plan's buffers are.
struct Homes<'a> {
    f: &'a FrameData,
    devices: &'a Vec<DeviceData>,
}

impl Homes<'_> {
    /// The devices, as the core has them.
    spec fn listed(self) -> Seq<DeviceInfo> {
        self.devices@.map_values(|x: DeviceData| x.den())
    }

    /// Buffer `b` is on a GPU at every argument that the plan admits.
    spec fn holds(self, b: BufferIx) -> bool {
        forall|d: Deployment, q: nat, args: Args| #[trigger]
            args_ok(d, q, args) && d.plans[q as int].frame == self.f.den() ==> buffer_on(
                args,
                gpus(self.listed()),
                BufferId(b.0 as nat),
            )
    }

    spec fn holds_term(self, a: AffineData) -> bool {
        forall|k: int| 0 <= k < a.words@.len() ==> self.holds((#[trigger] a.words@[k]).1.buffer)
    }

    spec fn holds_terms(self, gs: Seq<AffineData>) -> bool {
        forall|k: int| 0 <= k < gs.len() ==> self.holds_term(#[trigger] gs[k])
    }

    spec fn holds_cells(self, cs: Seq<CellData>) -> bool {
        forall|k: int|
            0 <= k < cs.len() ==> self.holds((#[trigger] cs[k]).buffer) && self.holds_term(
                cs[k].offset,
            )
    }

    spec fn holds_view(self, v: ViewData) -> bool {
        self.holds_terms(v.guards@) && self.holds_cells(v.cells@) && self.holds_cells(
            v.write_units@,
        )
    }

    /// What says where the view's elements are.
    spec fn finds_view(self, v: ViewData) -> bool {
        self.holds_terms(v.guards@) && self.holds_offsets(v.cells@) && self.holds_offsets(
            v.write_units@,
        )
    }

    spec fn holds_offsets(self, cs: Seq<CellData>) -> bool {
        forall|k: int| 0 <= k < cs.len() ==> self.holds_term((#[trigger] cs[k]).offset)
    }

    spec fn holds_port(self, q: PortData) -> bool {
        &&& self.holds_view(q.view) && self.holds_terms(q.zero@) && self.holds_term(q.members)
        &&& q.pin matches Some(c) ==> self.holds_terms(c.guards@)
    }

    fn check(&self, b: BufferIx) -> (r: bool)
        ensures
            r ==> self.holds(b),
    {
        if b.0 >= self.f.buffers.len() as u64 {
            return false;
        }
        let a = self.f.buffers[b.0 as usize].alloc;
        if a >= self.f.allocs.len() as u64 {
            return false;
        }
        let x = self.f.allocs[a as usize].device;
        let r = x < self.devices.len() as u64
            && !matches!(
            self.devices[x as usize].kind,
            DeviceKindData::Host
        );
        proof {
            if r {
                reveal(FrameData::den);
                reveal(args_ok);
                assert forall|d: Deployment, q: nat, args: Args| #[trigger]
                    args_ok(d, q, args) && d.plans[q as int].frame
                        == self.f.den() implies buffer_on(
                    args,
                    gpus(self.listed()),
                    BufferId(b.0 as nat),
                ) by {
                    let f = self.f.den();
                    assert(f.buffers.contains_key(BufferId(b.0 as nat)));
                    assert(f.buffers[BufferId(b.0 as nat)].alloc == AllocId(a as nat));
                    assert(f.allocs[AllocId(a as nat)].device == DeviceId(x as nat));
                    assert(args.base[BufferId(b.0 as nat)].device == DeviceId(x as nat));
                    assert(self.listed()[x as int] == self.devices@[x as int].den());
                }
            }
        }
        r
    }

    fn check_term(&self, a: &AffineData) -> (r: bool)
        ensures
            r ==> self.holds_term(*a),
    {
        let mut k: usize = 0;
        while k < a.words.len()
            invariant
                k <= a.words@.len(),
                forall|x: int| 0 <= x < k ==> self.holds((#[trigger] a.words@[x]).1.buffer),
            decreases a.words@.len() - k,
        {
            if !self.check(a.words[k].1.buffer) {
                return false;
            }
            k += 1;
        }
        true
    }

    fn check_terms(&self, gs: &Vec<AffineData>) -> (r: bool)
        ensures
            r ==> self.holds_terms(gs@),
    {
        let mut k: usize = 0;
        while k < gs.len()
            invariant
                k <= gs@.len(),
                forall|x: int| 0 <= x < k ==> self.holds_term(#[trigger] gs@[x]),
            decreases gs@.len() - k,
        {
            if !self.check_term(&gs[k]) {
                return false;
            }
            k += 1;
        }
        true
    }

    fn check_cells(&self, cs: &Vec<CellData>) -> (r: bool)
        ensures
            r ==> self.holds_cells(cs@),
    {
        let mut k: usize = 0;
        while k < cs.len()
            invariant
                k <= cs@.len(),
                forall|x: int|
                    0 <= x < k ==> self.holds((#[trigger] cs@[x]).buffer) && self.holds_term(
                        cs@[x].offset,
                    ),
            decreases cs@.len() - k,
        {
            if !self.check(cs[k].buffer) || !self.check_term(&cs[k].offset) {
                return false;
            }
            k += 1;
        }
        true
    }

    fn check_view(&self, v: &ViewData) -> (r: bool)
        ensures
            r ==> self.holds_view(*v),
    {
        self.check_terms(&v.guards) && self.check_cells(&v.cells) && self.check_cells(
            &v.write_units,
        )
    }

    fn check_offsets(&self, cs: &Vec<CellData>) -> (r: bool)
        ensures
            r ==> self.holds_offsets(cs@),
    {
        let mut k: usize = 0;
        while k < cs.len()
            invariant
                k <= cs@.len(),
                forall|x: int| 0 <= x < k ==> self.holds_term((#[trigger] cs@[x]).offset),
            decreases cs@.len() - k,
        {
            if !self.check_term(&cs[k].offset) {
                return false;
            }
            k += 1;
        }
        true
    }

    fn check_found(&self, v: &ViewData) -> (r: bool)
        ensures
            r ==> self.finds_view(*v),
    {
        self.check_terms(&v.guards) && self.check_offsets(&v.cells) && self.check_offsets(
            &v.write_units,
        )
    }

    fn check_all_found(&self, vs: &Vec<ViewData>) -> (r: bool)
        ensures
            r ==> forall|x: int| 0 <= x < vs@.len() ==> self.finds_view(#[trigger] vs@[x]),
    {
        let mut k: usize = 0;
        while k < vs.len()
            invariant
                k <= vs@.len(),
                forall|x: int| 0 <= x < k ==> self.finds_view(#[trigger] vs@[x]),
            decreases vs@.len() - k,
        {
            if !self.check_found(&vs[k]) {
                return false;
            }
            k += 1;
        }
        true
    }

    fn check_port(&self, q: &PortData) -> (r: bool)
        ensures
            r ==> self.holds_port(*q),
    {
        let pin = match &q.pin {
            None => true,
            Some(c) => self.check_terms(&c.guards),
        };
        pin && self.check_view(&q.view) && self.check_terms(&q.zero) && self.check_term(&q.members)
    }

    /// What is said of the data, of what it denotes.
    proof fn lemma_view(self, v: ViewData, args: Args, d: Deployment, q: nat)
        requires
            self.holds_view(v) && args_ok(d, q, args) && d.plans[q as int].frame == self.f.den(),
        ensures
            view_on(args, gpus(self.listed()), v.den()),
    {
        reveal(ViewData::den);
        reveal(view_on);
        self.lemma_terms(v.guards@, args, d, q);
        self.lemma_cells(v.cells@, args, d, q);
        self.lemma_cells(v.write_units@, args, d, q);
    }

    proof fn lemma_found_there(self, v: ViewData, args: Args, d: Deployment, q: nat)
        requires
            self.finds_view(v) && args_ok(d, q, args) && d.plans[q as int].frame == self.f.den(),
        ensures
            view_found_on(args, gpus(self.listed()), v.den()),
    {
        reveal(ViewData::den);
        reveal(view_found_on);
        let near = gpus(self.listed());
        self.lemma_terms(v.guards@, args, d, q);
        assert forall|k: int| 0 <= k < cells_den(v.cells@).len() implies affine_on(
            args,
            near,
            (#[trigger] cells_den(v.cells@)[k]).offset,
        ) by {
            self.lemma_term(v.cells@[k].offset, args, d, q);
        }
        assert forall|k: int| 0 <= k < cells_den(v.write_units@).len() implies affine_on(
            args,
            near,
            (#[trigger] cells_den(v.write_units@)[k]).offset,
        ) by {
            self.lemma_term(v.write_units@[k].offset, args, d, q);
        }
    }

    /// What says how many tensors an operand has that goes on is on the GPUs, and it goes on from
    /// one of `n` ports.
    spec fn holds_counts(self, s: BodyNodeData, n: nat) -> bool {
        forall|a: int|
            0 <= a < s.args@.len() ==> (#[trigger] s.args@[a] matches OperandData::Extended {
                init,
                count,
                ..
            } ==> init < n && self.holds_term(count))
    }

    /// `holds_counts`.
    fn check_counts(&self, s: &BodyNodeData, n: usize) -> (r: bool)
        ensures
            r ==> self.holds_counts(*s, n as nat),
    {
        let mut a: usize = 0;
        while a < s.args.len()
            invariant
                a <= s.args@.len(),
                forall|x: int|
                    0 <= x < a ==> (#[trigger] s.args@[x] matches OperandData::Extended {
                        init,
                        count,
                        ..
                    } ==> init < n && self.holds_term(count)),
            decreases s.args@.len() - a,
        {
            if let OperandData::Extended { init, count, .. } = &s.args[a] {
                if *init >= n as u64 || !self.check_term(count) {
                    return false;
                }
            }
            a += 1;
        }
        true
    }

    proof fn lemma_term(self, a: AffineData, args: Args, d: Deployment, q: nat)
        requires
            self.holds_term(a) && args_ok(d, q, args) && d.plans[q as int].frame == self.f.den(),
        ensures
            affine_on(args, gpus(self.listed()), a.den()),
    {
        assert forall|k: int| 0 <= k < a.den().words.len() implies buffer_on(
            args,
            gpus(self.listed()),
            (#[trigger] a.den().words[k]).1.buffer,
        ) by {
            assert(self.holds(a.words@[k].1.buffer));
        }
    }

    proof fn lemma_terms(self, gs: Seq<AffineData>, args: Args, d: Deployment, q: nat)
        requires
            self.holds_terms(gs) && args_ok(d, q, args) && d.plans[q as int].frame == self.f.den(),
        ensures
            affines_on(args, gpus(self.listed()), affines_den(gs)),
    {
        assert forall|k: int| 0 <= k < affines_den(gs).len() implies affine_on(
            args,
            gpus(self.listed()),
            #[trigger] affines_den(gs)[k],
        ) by {
            self.lemma_term(gs[k], args, d, q);
        }
    }

    proof fn lemma_cells(self, cs: Seq<CellData>, args: Args, d: Deployment, q: nat)
        requires
            self.holds_cells(cs) && args_ok(d, q, args) && d.plans[q as int].frame == self.f.den(),
        ensures
            cells_on(args, gpus(self.listed()), cells_den(cs)),
    {
        assert forall|k: int| 0 <= k < cells_den(cs).len() implies buffer_on(
            args,
            gpus(self.listed()),
            (#[trigger] cells_den(cs)[k]).buffer,
        ) && affine_on(args, gpus(self.listed()), cells_den(cs)[k].offset) by {
            assert(self.holds(cs[k].buffer));
            self.lemma_term(cs[k].offset, args, d, q);
        }
    }

    proof fn lemma_port(self, x: PortData, args: Args, d: Deployment, q: nat)
        requires
            self.holds_port(x) && args_ok(d, q, args) && d.plans[q as int].frame == self.f.den(),
        ensures
            port_on(args, gpus(self.listed()), x.den()),
    {
        self.lemma_view(x.view, args, d, q);
        self.lemma_terms(x.zero@, args, d, q);
        self.lemma_term(x.members, args, d, q);
        lemma_no_pin();
        if x.pin is Some {
            let c = x.pin->0;
            self.lemma_terms(c.guards@, args, d, q);
            lemma_pinned(c.den());
            assert(c.den().guards == affines_den(c.guards@));
        }
        reveal(port_on);
        reveal(term_on);
    }
}

/// Whether buffer `b` is on a GPU.
pub fn check_buffer_on_gpu(b: BufferIx, f: &FrameData, devices: &Vec<DeviceData>) -> (r: bool)
    ensures
        r ==> forall|d: Deployment, q: nat, args: Args| #[trigger]
            args_ok(d, q, args) && d.plans[q as int].frame == f.den() ==> buffer_on(
                args,
                gpus(devices@.map_values(|x: DeviceData| x.den())),
                BufferId(b.0 as nat),
            ),
{
    Homes { f, devices }.check(b)
}

/// The buffer of a contract's rows of words is one of the frame's: then it has an address.
fn check_rows_in_frame(k: &ContractData, f: &FrameData) -> (r: bool)
    requires
        k.events@.len() >= 1,
    ensures
        r ==> forall|d: Deployment, q: nat, args: Args| #[trigger]
            args_ok(d, q, args) && d.plans[q as int].frame == f.den() ==> rows_placed(
                k.den(),
                args,
            ),
{
    let e = &k.events[k.events.len() - 1];
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(ViewData::den);
        assert(k.den().events.last() == e.den());
    }
    if k.outputs.len() != 1 || e.int_post.is_empty() || e.writes.len() != 1 {
        return true;
    }
    let w = &e.writes[0];
    if w.cells.len() != 1 || w.cells[0].buffer.0 >= f.buffers.len() as u64 {
        return false;
    }
    proof {
        assert(e.den().writes[0] == w.den() && w.den().cells[0] == w.cells@[0].den());
        reveal(args_ok);
        reveal(FrameData::den);
        assert(f.den().buffers.contains_key(BufferId(w.cells@[0].buffer.0 as nat)));
    }
    true
}

/// **All that the contract reads is on a GPU, and so is all that says where its bytes are, at every
/// argument that a plan with the frame `f` admits.**
#[verifier::opaque]
pub open spec fn on_gpus(k: KernelContract, f: ArgFrame, devices: Seq<DeviceInfo>) -> bool {
    forall|d: Deployment, q: nat, args: Args| #[trigger]
        args_ok(d, q, args) && d.plans[q as int].frame == f ==> contract_on(args, gpus(devices), k)
            && rows_placed(k, args)
}

/// `on_gpus`.
pub fn check_on_gpus(k: &ContractData, f: &FrameData, devices: &Vec<DeviceData>) -> (r: bool)
    requires
        k.events@.len() >= 1,
    ensures
        r ==> on_gpus(k.den(), f.den(), devices@.map_values(|x: DeviceData| x.den())),
{
    let h = Homes { f, devices };
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            forall|x: int| 0 <= x < p ==> h.holds_port(#[trigger] k.inputs@[x]),
        decreases k.inputs@.len() - p,
    {
        if !h.check_port(&k.inputs[p]) {
            return false;
        }
        p += 1;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> h.finds_view((#[trigger] k.outputs@[x]).view),
        decreases k.outputs@.len() - o,
    {
        if !h.check_found(&k.outputs[o].view) {
            return false;
        }
        o += 1;
    }
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            b <= k.body@.len(),
            forall|x: int| 0 <= x < b ==> h.holds_term((#[trigger] k.body@[x]).len),
            forall|x: int| 0 <= x < b ==> h.holds_counts(#[trigger] k.body@[x], k.inputs@.len()),
        decreases k.body@.len() - b,
    {
        if !h.check_term(&k.body[b].len) || !h.check_counts(&k.body[b], k.inputs.len()) {
            return false;
        }
        b += 1;
    }
    let e = &k.events[k.events.len() - 1];
    if !h.check_all_found(&e.reads) || !h.check_all_found(&e.writes) || !h.check_term(&k.items)
        || !check_rows_in_frame(k, f) {
        return false;
    }
    proof {
        let near = gpus(h.listed());
        assert forall|d: Deployment, q: nat, args: Args| #[trigger]
            args_ok(d, q, args) && d.plans[q as int].frame == f.den() implies contract_on(
            args,
            near,
            k.den(),
        ) && rows_placed(k.den(), args) by {
            reveal(ContractData::den);
            reveal(EventData::den);
            let kd = k.den();
            assert(kd.events.last() == e.den());
            assert forall|x: int| 0 <= x < kd.inputs.len() implies port_on(
                args,
                near,
                #[trigger] kd.inputs[x],
            ) by {
                assert(h.holds_port(k.inputs@[x]));
                h.lemma_port(k.inputs@[x], args, d, q);
            }
            assert forall|x: int| 0 <= x < kd.outputs.len() implies view_found_on(
                args,
                near,
                (#[trigger] kd.outputs[x]).view,
            ) by {
                assert(h.finds_view(k.outputs@[x].view));
                h.lemma_found_there(k.outputs@[x].view, args, d, q);
            }
            assert forall|x: int| 0 <= x < kd.events.last().reads.len() implies view_found_on(
                args,
                near,
                #[trigger] kd.events.last().reads[x],
            ) by {
                h.lemma_found_there(e.reads@[x], args, d, q);
            }
            assert forall|x: int| 0 <= x < kd.events.last().writes.len() implies view_found_on(
                args,
                near,
                #[trigger] kd.events.last().writes[x],
            ) by {
                h.lemma_found_there(e.writes@[x], args, d, q);
            }
            h.lemma_term(k.items, args, d, q);
            assert forall|x: int| 0 <= x < kd.body.len() implies affine_on(
                args,
                near,
                (#[trigger] kd.body[x]).len,
            ) by {
                assert(h.holds_term(k.body@[x].len));
                h.lemma_term(k.body@[x].len, args, d, q);
            }
            assert forall|x: int, a: int|
                0 <= x < kd.body.len() && 0 <= a < kd.body[x].args.len() implies (
            #[trigger] kd.body[x].args[a] matches Operand::Extended { init, count, .. } ==> term_on(
                args,
                near,
                kd.inputs[init as int].pin,
                count,
            )) by {
                assert(h.holds_counts(k.body@[x], k.inputs@.len()));
                assert(kd.body[x].args[a] == k.body@[x].args@[a].den());
                if let OperandData::Extended { init, count, .. } = k.body@[x].args@[a] {
                    h.lemma_term(count, args, d, q);
                    assert(port_on(args, near, kd.inputs[init as int]));
                    reveal(port_on);
                    reveal(term_on);
                }
            }
            reveal(contract_on);
        }
        reveal(on_gpus);
    }
    true
}

} // verus!
