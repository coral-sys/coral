//! Launches packed once, when the session opens. A serving plan's launches read no parameter, and
//! the GPU buffers that they name keep their addresses, so the words of a launch are the same in
//! every record. Packing them again for each record would cost more than everything else that the
//! engine does for it.
//!
//! [`PackedLaunches`] holds, for each event of a plan that launches, the event's launches from the
//! sealed plan and, where they read no parameter, the packed op. The op is right for every record
//! that has each of the table's buffers where the table has it ([`PackedLaunches::packed`]);
//! [`PackedLaunches::same_places`] tests that, once for each record.
//!
//! The table is given only the buffers that never move. The host buffers of a record's copies are
//! not among them: each is a slot, a different one in every record. A record may have more buffers
//! than the table, and the table says nothing of those.
//!
//! To find which launches read no parameter and name no other buffer, the table packs them with no
//! parameter and no other buffer given. `pack` gives each word its value at the frame, so a launch
//! that reads one of these has a word without a value and is refused. The device also refuses a
//! launch that it can never take, such as one with another block than its kernel's. So a refused
//! event is packed again at a whole frame, with every buffer and every parameter. If the device
//! takes it there, the event is packed anew in each record: it reads a parameter, or names a GPU
//! buffer that is not in the table. If not, verified startup ends, with the event and the device's
//! fault. Which launches a device takes is for the device alone to say; no rule of this file
//! decides it.
use coral_plan_ir::data::LaunchData;
use coral_runtime_plugin::plugin::backend::{Backend, Fault, PackIn, InvocationFrame};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    base_of, frame_args, kept, pack_denotation, packs, same_handle,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ArgSlot, Launch};
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, eval_linear, sum_strides, sum_terms, sum_words, var_val, word_value, Addr, Affine,
    Args, BufferId, DimId, Linear, Mem, ParamId, Point, Var, Word,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    dims_eval, launches_on, received, slot_word_valid, slot_words_valid, Sent,
};
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Where the buffers are
/// **Every buffer of `ps` is in `bases`, at the same place.** `bases` may have more.
#[verifier::opaque]
pub open spec fn bases_included(ps: Seq<(u64, u64, u64)>, bases: Seq<(u64, u64, u64)>) -> bool {
    forall|b: nat| (#[trigger] base_of(ps, b)) is Some ==> base_of(bases, b) == base_of(ps, b)
}

/// The place that an entry of a frame's list names.
spec fn place_of(x: (u64, u64, u64)) -> Addr {
    Addr { device: DeviceId(x.1 as nat), offset: x.2 as int }
}

/// A buffer with a place has an entry that names it.
proof fn lemma_base_entry(ps: Seq<(u64, u64, u64)>, b: nat) -> (j: int)
    requires
        base_of(ps, b) is Some,
    ensures
        0 <= j < ps.len() && ps[j].0 == b && base_of(ps, b) == Some(place_of(ps[j])),
    decreases ps.len(),
{
    if ps.last().0 == b {
        ps.len() - 1
    } else {
        lemma_base_entry(ps.drop_last(), b)
    }
}

/// Where entry `i` is buffer `i`'s, a buffer's place is its entry.
proof fn lemma_base_at(bases: Seq<(u64, u64, u64)>, b: int)
    requires
        forall|i: int| 0 <= i < bases.len() ==> (#[trigger] bases[i]).0 == i,
        0 <= b < bases.len(),
    ensures
        base_of(bases, b as nat) == Some(place_of(bases[b])),
    decreases bases.len(),
{
    if b < bases.len() - 1 {
        let rest = bases.drop_last();
        assert forall|i: int| 0 <= i < rest.len() implies (#[trigger] rest[i]).0 == i by {
            assert(rest[i] == bases[i]);
        }
        assert(bases.last().0 == bases.len() - 1);
        lemma_base_at(rest, b);
    }
}

// ---------------------------------------------------------------- Words that need no parameter
/// `a1` has the buffers of `a0` where `a0` has them, and `a0` gives no parameter.
spec fn only_adds(a0: Args, a1: Args) -> bool {
    &&& forall|b: BufferId| #[trigger]
        a0.base.contains_key(b) ==> a1.base.contains_key(b) && a1.base[b] == a0.base[b]
    &&& forall|p: ParamId| !#[trigger] a0.ints.contains_key(p)
}

/// If the terms of a sum have a value at `a0`, they read no parameter, so the sum has the same
/// value at `a1`.
proof fn lemma_terms_add(a0: Args, a1: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        only_adds(a0, a1),
        n <= ts.len(),
        sum_terms(a0, pt, ts, n) is Some,
    ensures
        sum_terms(a1, pt, ts, n) == sum_terms(a0, pt, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_add(a0, a1, pt, ts, (n - 1) as nat);
        assert(var_val(a0, pt, ts[n - 1].1) is Some);
    }
}

/// The same for a sum of runtime strides: there is none, since each reads a parameter.
proof fn lemma_strides_add(a0: Args, a1: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        only_adds(a0, a1),
        n <= ss.len(),
        sum_strides(a0, pt, ss, n) is Some,
    ensures
        sum_strides(a1, pt, ss, n) == sum_strides(a0, pt, ss, n),
{
    if n > 0 {
        assert(var_val(a0, pt, Var::Param(ss[n - 1].1)) is Some);
    }
}

proof fn lemma_linear_adds(a0: Args, a1: Args, pt: Point, l: Linear)
    requires
        only_adds(a0, a1),
        eval_linear(a0, pt, l) is Some,
    ensures
        eval_linear(a1, pt, l) == eval_linear(a0, pt, l),
{
    lemma_terms_add(a0, a1, pt, l.terms, l.terms.len());
    lemma_strides_add(a0, a1, pt, l.stride_terms, l.stride_terms.len());
}

proof fn lemma_words_add(m: Mem, a0: Args, a1: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        only_adds(a0, a1),
        n <= ws.len(),
        sum_words(m, a0, pt, ws, n) is Some,
    ensures
        sum_words(m, a1, pt, ws, n) == sum_words(m, a0, pt, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_words_add(m, a0, a1, pt, ws, (n - 1) as nat);
        assert(word_value(m, a0, pt, ws[n - 1].1) is Some);
        lemma_linear_adds(a0, a1, pt, ws[n - 1].1.index);
    }
}

proof fn lemma_affine_adds(m: Mem, a0: Args, a1: Args, a: Affine)
    requires
        only_adds(a0, a1),
        eval_affine(m, a0, Seq::empty(), a) is Some,
    ensures
        eval_affine(m, a1, Seq::empty(), a) == eval_affine(m, a0, Seq::empty(), a),
{
    lemma_linear_adds(a0, a1, Seq::empty(), a.linear);
    lemma_words_add(m, a0, a1, Seq::empty(), a.words, a.words.len());
}

proof fn lemma_dims_add(m: Mem, a0: Args, a1: Args, terms: Seq<Affine>, dims: Seq<int>)
    requires
        only_adds(a0, a1),
        dims_eval(m, a0, terms, dims),
    ensures
        dims_eval(m, a1, terms, dims),
{
    assert forall|g: int| 0 <= g < terms.len() implies eval_affine(
        m,
        a1,
        Seq::empty(),
        #[trigger] terms[g],
    ) == eval_affine(m, a0, Seq::empty(), terms[g]) by {
        lemma_affine_adds(m, a0, a1, terms[g]);
    }
}

/// A launch whose words are defined at `a0` receives the same words at `a1`.
proof fn lemma_received_adds(l: Launch, a0: Args, a1: Args, m: Mem)
    requires
        only_adds(a0, a1),
        slot_words_valid(received(l, a0, m)),
    ensures
        received(l, a1, m) == received(l, a0, m),
{
    reveal(received);
    let (r0, r1) = (received(l, a0, m), received(l, a1, m));
    assert forall|s: int| 0 <= s < l.slots.len() implies #[trigger] r1[s] == r0[s] by {
        assert(slot_word_valid(r0[s])) by {
            reveal(slot_words_valid);
        }
        reveal(slot_word_valid);
        match l.slots[s] {
            ArgSlot::Ptr { buffer, offset } => lemma_affine_adds(m, a0, a1, offset),
            ArgSlot::Scalar { value, width } => lemma_affine_adds(m, a0, a1, value),
            ArgSlot::Null => {},
        }
    }
    assert(r1 =~= r0);
}

/// **Calls packed with no parameter given are right for all parameters**, and for all places of the
/// buffers that were not given.
pub proof fn lemma_packs_add(
    ls: Seq<Launch>,
    dev: DeviceId,
    a0: Args,
    a1: Args,
    m: Mem,
    ss: Seq<Sent>,
)
    requires
        forall|b: BufferId| #[trigger]
            a0.base.contains_key(b) ==> a1.base.contains_key(b) && a1.base[b] == a0.base[b],
        forall|p: ParamId| !#[trigger] a0.ints.contains_key(p),
        packs(ls, dev, a0, m, ss),
    ensures
        packs(ls, dev, a1, m, ss),
{
    reveal(packs);
    let idx = launches_on(ls, dev);
    assert forall|t: int| 0 <= t < ss.len() implies {
        let l = ls[idx[t]];
        &&& (#[trigger] ss[t]).words == received(l, a1, m)
        &&& dims_eval(m, a1, l.grid, ss[t].grid)
        &&& dims_eval(m, a1, l.block, ss[t].block)
    } by {
        let l = ls[idx[t]];
        assert(ss[t].code == l.digest);
        lemma_received_adds(l, a0, a1, m);
        lemma_dims_add(m, a0, a1, l.grid, ss[t].grid);
        lemma_dims_add(m, a0, a1, l.block, ss[t].block);
    }
}

// ---------------------------------------------------------------- The table
/// The launches in the core's terms.
// verus-lint: allow(no-new-open-spec): the denotation of an event's launches, as pack_denotation has it
pub open spec fn launch_denotations(ls: Seq<LaunchData>) -> Seq<Launch> {
    ls.map_values(|l: LaunchData| l.den())
}

/// `ss` are the calls of `ls` on `dev` in every record that has the buffers of `bases` there, at
/// any memory.
#[verifier::opaque]
pub open spec fn right_at(
    ls: Seq<Launch>,
    dev: DeviceId,
    bases: Seq<(u64, u64, u64)>,
    ss: Seq<Sent>,
) -> bool {
    forall|f: InvocationFrame, m: Mem|
        bases_included(bases, f.bases@) ==> #[trigger] packs(ls, dev, frame_args(f), m, ss)
}

/// `ss` are the calls of `ls` on `dev` in the record `f`, at any memory.
spec fn calls_in(ls: Seq<Launch>, dev: DeviceId, f: InvocationFrame, ss: Seq<Sent>) -> bool {
    forall|m: Mem| #[trigger] packs(ls, dev, frame_args(f), m, ss)
}

/// The launches `ls` have calls on `dev` in the record `f`, the same at any memory.
pub closed spec fn has_calls(ls: Seq<Launch>, dev: DeviceId, f: InvocationFrame) -> bool {
    exists|ss: Seq<Sent>| #[trigger] calls_in(ls, dev, f, ss)
}

/// One event's launches and, where they read no parameter and name no buffer that moves, their
/// packed op.
struct Entry<'p, B: Backend> {
    launches: &'p [LaunchData],
    packed: Option<B::Packed>,
}

/// A plan's launches, packed at open for the places that its buffers have.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
pub struct PackedLaunches<'p, B: Backend> {
    bases: Vec<(u64, u64, u64)>,
    entries: Vec<Entry<'p, B>>,
    packing_handle: Ghost<(SessionId, DeviceId, nat)>,
}

impl<'p, B: Backend> PackedLaunches<'p, B> {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        forall|i: int|
            0 <= i < self.entries@.len() ==> ((#[trigger] self.entries@[i]).packed matches Some(p)
                ==> B::packed_on(&p) == self.packing_handle@ && B::packed(&p).len() == launches_on(
                launch_denotations(self.entries@[i].launches@),
                self.packing_handle@.1,
            ).len() && right_at(
                launch_denotations(self.entries@[i].launches@),
                self.packing_handle@.1,
                self.bases@,
                B::packed(&p),
            ))
    }

    /// How many events it has.
    pub closed spec fn len(&self) -> nat {
        self.entries@.len()
    }

    /// The launches of event `i`.
    pub closed spec fn launches(&self, i: int) -> Seq<LaunchData> {
        self.entries@[i].launches@
    }

    /// The buffers that never move, and where each is.
    pub closed spec fn spec_bases(&self) -> Seq<(u64, u64, u64)> {
        self.bases@
    }

    /// The device the ops are packed for.
    pub closed spec fn device(&self) -> DeviceId {
        self.packing_handle@.1
    }

    /// The handle that packed them: its session, device and number. Only this handle may launch or
    /// capture them.
    pub closed spec fn spec_packing_handle(&self) -> (SessionId, DeviceId, nat) {
        self.packing_handle@
    }

    /// Whether event `i` is packed.
    pub closed spec fn is_packed(&self, i: int) -> bool {
        self.entries@[i].packed is Some
    }

    /// Packs every event whose launches read no parameter and name no buffer outside `bases`, the
    /// buffers that never move. `whole` is one whole record of the plan: every buffer at its home
    /// and every parameter at the top of its range.
    ///
    /// **An event with a launch that reads a parameter, or that names a GPU buffer outside `bases`,
    /// stays unpacked, and that is no fault**: the device takes it at `whole`. `Err`: the device
    /// takes event `.0` neither without the parameters nor at `whole`, and `.1` is its fault at
    /// `whole`. Only an event that is refused the first time is packed a second time.
    pub fn open(
        dev: &mut B,
        events: &[&'p [LaunchData]],
        bases: Vec<(u64, u64, u64)>,
        whole: &InvocationFrame,
    ) -> (r: Result<Self, (usize, Fault)>)
        requires
            old(dev).wf(),
        ensures
            final(dev).wf(),
            kept(old(dev).view(), final(dev).view(), true),
            r matches Ok(s) ==> {
                &&& s.len() == events@.len()
                &&& s.spec_bases() == bases@
                &&& s.device() == old(dev).view().device
                &&& s.spec_packing_handle() == (
                    old(dev).view().sid,
                    old(dev).view().device,
                    old(dev).view().number,
                )
                &&& forall|i: int|
                    0 <= i < events@.len() ==> #[trigger] s.launches(i) == events@[i]@
                &&& forall|i: int|
                    0 <= i < events@.len() && !#[trigger] s.is_packed(i) ==> has_calls(
                        launch_denotations(events@[i]@),
                        s.device(),
                        *whole,
                    )
            },
            r matches Err(e) ==> e.0 < events@.len(),
    {
        proof {
            reveal(kept);
            reveal(same_handle);
        }
        let frame = InvocationFrame { bases, params: Vec::new() };
        let ghost device = dev.view().device;
        let ghost on = (dev.view().sid, device, dev.view().number);
        let mut entries: Vec<Entry<'p, B>> = Vec::new();
        let mut i: usize = 0;
        while i < events.len()
            invariant
                dev.wf(),
                kept(old(dev).view(), dev.view(), true),
                on == (dev.view().sid, dev.view().device, dev.view().number),
                on == (old(dev).view().sid, old(dev).view().device, old(dev).view().number),
                on.1 == device,
                device == old(dev).view().device,
                frame.params@.len() == 0,
                frame.bases@ == bases@,
                i <= events@.len(),
                entries@.len() == i,
                forall|j: int| 0 <= j < i ==> (#[trigger] entries@[j]).launches@ == events@[j]@,
                forall|j: int|
                    0 <= j < i ==> ((#[trigger] entries@[j]).packed matches Some(p)
                        ==> B::packed_on(&p) == on && B::packed(&p).len() == launches_on(
                        launch_denotations(entries@[j].launches@),
                        device,
                    ).len() && right_at(
                        launch_denotations(entries@[j].launches@),
                        device,
                        frame.bases@,
                        B::packed(&p),
                    )),
                forall|j: int|
                    0 <= j < i && (#[trigger] entries@[j]).packed is None ==> has_calls(
                        launch_denotations(events@[j]@),
                        device,
                        *whole,
                    ),
            decreases events@.len() - i,
        {
            proof {
                reveal(kept);
                reveal(same_handle);
            }
            let launches = events[i];
            let x = PackIn { launches, frame: &frame };
            let packed = match dev.pack(&x) {
                Ok(p) => {
                    proof {
                        assert(pack_denotation(x).0 =~= launch_denotations(launches@));
                        assert forall|m: Mem| #[trigger]
                            packs(
                                launch_denotations(launches@),
                                device,
                                frame_args(frame),
                                m,
                                B::packed(&p),
                            ) by {
                            assert(packs(
                                pack_denotation(x).0,
                                device,
                                pack_denotation(x).1,
                                m,
                                B::packed(&p),
                            ));
                        }
                        lemma_right(launches@, device, frame, B::packed(&p));
                    }
                    Some(p)
                },
                Err(_) => {
                    let again = PackIn { launches, frame: whole };
                    let tried = dev.pack(&again);
                    proof {
                        if tried is Ok {
                            lemma_has_calls(again, device, B::packed(&tried->Ok_0));
                        }
                    }
                    if let Err(why) = tried {
                        return Err((i, why));
                    }
                    None
                },
            };
            entries.push(Entry { launches, packed });
            i += 1;
        }
        Ok(PackedLaunches { bases: frame.bases, entries, packing_handle: Ghost(on) })
    }

    /// Whether the record has the table's buffers where the table has them. It takes one comparison
    /// for each buffer of the record and of the table. `false` only means that the record's
    /// launches go through `pack` again. The record's entry `i` is buffer `i`'s, as the plan's
    /// frame numbers them.
    pub fn same_places(&self, f: &InvocationFrame) -> (r: bool)
        ensures
            r ==> bases_included(self.spec_bases(), f.bases@),
    {
        let mut i: usize = 0;
        while i < f.bases.len()
            invariant
                i <= f.bases@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] f.bases@[j]).0 == j,
            decreases f.bases@.len() - i,
        {
            if f.bases[i].0 != i as u64 {
                return false;
            }
            i += 1;
        }
        let mut k: usize = 0;
        while k < self.bases.len()
            invariant
                k <= self.bases@.len(),
                forall|j: int|
                    0 <= j < k ==> (#[trigger] self.bases@[j]).0 < f.bases@.len()
                        && f.bases@[self.bases@[j].0 as int] == self.bases@[j],
            decreases self.bases@.len() - k,
        {
            let a = self.bases[k];
            if a.0 >= f.bases.len() as u64 {
                return false;
            }
            let b = f.bases[a.0 as usize];
            if a.0 != b.0 || a.1 != b.1 || a.2 != b.2 {
                return false;
            }
            k += 1;
        }
        proof {
            reveal(bases_included);
            assert forall|b: nat| (#[trigger] base_of(self.bases@, b)) is Some implies base_of(
                f.bases@,
                b,
            ) == base_of(self.bases@, b) by {
                let j = lemma_base_entry(self.bases@, b);
                lemma_base_at(f.bases@, self.bases@[j].0 as int);
            }
        }
        true
    }

    /// The launches of event `i`, for a record that packs them itself.
    pub fn read_launches(&self, i: usize) -> (r: &'p [LaunchData])
        requires
            i < self.len(),
        ensures
            r@ == self.launches(i as int),
    {
        self.entries[i].launches
    }

    /// The packed op of event `i`, if it has one: **its calls are the launches' in every record
    /// that has the table's buffers where the table has them**.
    pub fn packed(&self, i: usize) -> (r: Option<&B::Packed>)
        requires
            i < self.len(),
        ensures
            r matches Some(p) ==> forall|f: InvocationFrame, m: Mem|
                bases_included(self.spec_bases(), f.bases@) ==> #[trigger] packs(
                    launch_denotations(self.launches(i as int)),
                    self.device(),
                    frame_args(f),
                    m,
                    B::packed(p),
                ),
            r matches Some(p) ==> B::packed_on(p) == self.spec_packing_handle() && B::packed(
                p,
            ).len() == launches_on(
                launch_denotations(self.launches(i as int)),
                self.device(),
            ).len(),
    {
        proof {
            use_type_invariant(self);
            reveal(right_at);
        }
        self.entries[i].packed.as_ref()
    }

    /// How many events are packed, for a test.
    pub fn packed_count(&self) -> (n: usize)
        ensures
            n <= self.len(),
    {
        let mut n: usize = 0;
        let mut i: usize = 0;
        while i < self.entries.len()
            invariant
                n <= i <= self.entries@.len(),
            decreases self.entries@.len() - i,
        {
            if self.entries[i].packed.is_some() {
                n += 1;
            }
            i += 1;
        }
        n
    }
}

/// If `pack` succeeds at a frame, the launches have calls there.
proof fn lemma_has_calls(x: PackIn, dev: DeviceId, ss: Seq<Sent>)
    requires
        forall|m: Mem| #[trigger] packs(pack_denotation(x).0, dev, pack_denotation(x).1, m, ss),
    ensures
        has_calls(launch_denotations(x.launches@), dev, *x.frame),
{
    assert(pack_denotation(x).0 =~= launch_denotations(x.launches@));
    assert(calls_in(launch_denotations(x.launches@), dev, *x.frame, ss)) by {
        assert forall|m: Mem| #[trigger]
            packs(launch_denotations(x.launches@), dev, frame_args(*x.frame), m, ss) by {
            assert(packs(pack_denotation(x).0, dev, pack_denotation(x).1, m, ss));
        }
    }
}

/// If `pack` succeeds at a frame without parameters, its calls are right at every frame that has
/// the same buffers.
proof fn lemma_right(ls: Seq<LaunchData>, dev: DeviceId, f0: InvocationFrame, ss: Seq<Sent>)
    requires
        f0.params@.len() == 0,
        forall|m: Mem| #[trigger] packs(launch_denotations(ls), dev, frame_args(f0), m, ss),
    ensures
        right_at(launch_denotations(ls), dev, f0.bases@, ss),
        ss.len() == launches_on(launch_denotations(ls), dev).len(),
{
    reveal(right_at);
    assert(ss.len() == launches_on(launch_denotations(ls), dev).len()) by {
        reveal(packs);
        let m: Mem = arbitrary();
        assert(packs(launch_denotations(ls), dev, frame_args(f0), m, ss));
    }
    assert forall|f: InvocationFrame, m: Mem|
        bases_included(f0.bases@, f.bases@) implies #[trigger] packs(
        launch_denotations(ls),
        dev,
        frame_args(f),
        m,
        ss,
    ) by {
        assert(packs(launch_denotations(ls), dev, frame_args(f0), m, ss));
        assert forall|b: BufferId| #[trigger]
            frame_args(f0).base.contains_key(b) implies frame_args(f).base.contains_key(b)
            && frame_args(f).base[b] == frame_args(f0).base[b] by {
            reveal(bases_included);
            assert(base_of(f0.bases@, b.0) is Some);
        }
        lemma_packs_add(launch_denotations(ls), dev, frame_args(f0), frame_args(f), m, ss);
    }
}

} // verus!
