//! **The whole of a launch, for proofs**: a step that was sent from just these arrays and settled
//! is what the device's story asks of a launch (`lemma_launched`).
#[cfg(verus_keep_ghost)]
use super::super::super::programs::*;
#[cfg(verus_keep_ghost)]
use super::super::settle::sent::*;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::RangeContents;
#[cfg(verus_keep_ghost)]
use super::super::Span;
#[cfg(verus_keep_ghost)]
use super::deals::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::request::*;
#[cfg(verus_keep_ghost)]
use super::send::*;
#[cfg(verus_keep_ghost)]
use super::sources::*;
#[cfg(verus_keep_ghost)]
use super::spans::*;
#[cfg(verus_keep_ghost)]
use super::taking::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::line::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::{of_kinds, SignatureView};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::Laid as LaidBytes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::same_on;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use super::super::settle::sent::StepWas;
use crate::own::view::OwnerView;
use vstd::prelude::*;

verus! {

/// The facts about a program that a launch of it uses.
#[verifier::opaque]
pub(in crate::seam::memory) open spec fn launchable(program: Loaded, chips: int) -> bool {
    &&& ported(program.wire) && in_place_right(program.wire) && all_fit(program.wire)
    &&& program.wire.mesh == chips
}

/// A program that fits the owner has them, and it fits each owner with the same programs and chips.
pub(in crate::seam::memory) proof fn lemma_launchable(program: Loaded, v: OwnerView, v2: OwnerView)
    requires
        program_fits(program, program.data(), v),
        v2.programs == v.programs && v2.chips == v.chips,
    ensures
        launchable(program, v.chips),
        program_fits(program, program.data(), v2),
{
    reveal(program_fits);
    reveal(launchable);
}

/// **What the memories of two lists have in common, they keep** when the same arrays are laid over
/// both.
pub(in crate::seam::memory) proof fn lemma_same_mem_lay(
    a: Seq<LaidBytes>,
    b: Seq<LaidBytes>,
    more: Seq<LaidBytes>,
)
    requires
        mem_of(a) == mem_of(b),
    ensures
        mem_of(a + more) == mem_of(b + more),
    decreases more.len(),
{
    if more.len() == 0 {
        assert(a + more =~= a);
        assert(b + more =~= b);
    } else {
        let (front, last) = (more.drop_last(), more.last());
        lemma_same_mem_lay(a, b, front);
        let (x, y) = (a + front, b + front);
        assert(a + more =~= x.push(last));
        assert(b + more =~= y.push(last));
        lemma_mem_push(x, last);
        lemma_mem_push(y, last);
        let (p, q) = (mem_of(x.push(last)).bytes, mem_of(y.push(last)).bytes);
        assert forall|z: Addr| #[trigger] p.contains_key(z) == q.contains_key(z) by {}
        assert forall|z: Addr| #[trigger] p.contains_key(z) implies p[z] == q[z] by {
            assert(q.contains_key(z));
        }
        assert(p =~= q);
    }
}

/// The memory once one array was laid, by the memory before it.
proof fn lemma_mem_push(laid: Seq<LaidBytes>, a: LaidBytes)
    ensures
        forall|x: Addr| #[trigger]
            mem_of(laid.push(a)).bytes.contains_key(x) <==> covers(a, x) || mem_of(
                laid,
            ).bytes.contains_key(x),
        forall|x: Addr| #[trigger]
            mem_of(laid.push(a)).bytes.contains_key(x) ==> mem_of(laid.push(a)).bytes[x]
                == if covers(a, x) {
                byte_at(a, x)
            } else {
                mem_of(laid).bytes[x]
            },
{
    let all = laid.push(a);
    assert(all.drop_last() =~= laid);
    assert forall|x: Addr| #[trigger] mem_of(all).bytes.contains_key(x) implies mem_of(all).bytes[x]
        == if covers(a, x) {
        byte_at(a, x)
    } else {
        mem_of(laid).bytes[x]
    } by {
        if !covers(a, x) {
            lemma_newest(laid, x);
            assert(all[newest(laid, x)->0] == laid[newest(laid, x)->0]);
        }
    }
}

/// The call's addresses are the launch's words.
proof fn lemma_points(of: LaunchOf, program: Loaded, call: Call, told: ToldRanges)
    requires
        launch_of(of, program, call, told),
    ensures
        points_at(of.on, call.at@),
        of.data == program.data() && of.on.dev == told.dev,
        same_on(told.dev, mem_of(told.laid), of.on.m),
{
    reveal(launch_of);
    reveal(Call::is_of);
    reveal(points_at);
}

/// On one chip the kinds of the results are those of the ports that lie there.
proof fn lemma_kinds_at(program: Loaded, v: OwnerView, c: int)
    requires
        program_fits(program, program.data(), v),
        0 <= c < v.chips,
    ensures
        kinds_on(program.data().gives, c, v.programs[program.id.place()].gives),
{
    let (p, of) = (program.data(), v.programs[program.id.place()]);
    let kinds = SignatureView { inputs: of.takes, outputs: of.gives };
    assert(same_on_chips(p, program.wire.takes@, kinds, of.donated) && p.chips == v.chips) by {
        reveal(program_fits);
    }
    assert(kinds_on(p.gives, c, kinds.outputs)) by {
        reveal(same_on_chips);
    }
}

/// The step's kinds of results are those of the ports, chip by chip.
proof fn lemma_kinds(program: Loaded, v: OwnerView)
    requires
        program_fits(program, program.data(), v),
    ensures
        kinds_of_ports(program.data().gives, v.chips, v.programs[program.id.place()].gives),
        v.programs[program.id.place()].file == program.file@,
{
    let (ports, kinds) = (program.data().gives, v.programs[program.id.place()].gives);
    assert(v.programs[program.id.place()].file == program.file@) by {
        reveal(program_fits);
    }
    assert forall|c: int| 0 <= c < v.chips implies kinds.len() == #[trigger] place_on(
        ports,
        c,
        ports.len() as int,
    ) by {
        lemma_kinds_at(program, v, c);
        reveal(kinds_on);
    }
    assert forall|c: int, i: int|
        0 <= c < v.chips && 0 <= i < ports.len() && #[trigger] ports[i].chips.contains(
            c,
        ) implies kinds[place_on(ports, c, i)] == ports[i].kind by {
        lemma_kinds_at(program, v, c);
        reveal(kinds_on);
    }
    reveal(kinds_of_ports);
}

/// The memory that the launch is told over has the bytes of each argument.
proof fn lemma_told_has(
    c: RangeContents,
    o: OwnerView,
    dev: DeviceId,
    arguments: Seq<Span>,
    m: Mem,
    i: int,
)
    requires
        c.wf(o, dev),
        same_on(dev, c.mem(), m),
        0 <= i < arguments.len(),
        arguments[i].at + arguments[i].len <= u64::MAX,
    ensures
        mem_has(m, mem_laid(c.mem(), on_device(dev, arguments[i]))),
{
    let r = on_device(dev, arguments[i]);
    c.lemma_mem_there(o, dev, r);
    reveal(mem_has);
    reveal(same_on);
    let a = mem_laid(c.mem(), r);
    assert forall|x: Addr| #[trigger] covers(a, x) implies m.bytes.contains_key(x) && m.bytes[x]
        == byte_at(a, x) by {
        assert(x.device == dev);
        assert(c.mem().bytes.contains_key(x));
    }
}

/// **What was sent lies right**, as the note of a launch that is told over `of.on`.
proof fn lemma_sent_lies(
    of: LaunchOf,
    program: Loaded,
    launch: LaunchPlace,
    p: Prepared,
    was: StepWas,
    v2: OwnerView,
    n: LaunchNote,
)
    requires
        points_at(of.on, was.at),
        launch == (LaunchPlace {
            wire: program.wire,
            file: program.file@,
            on: of.on,
            arguments: p.arguments,
            results: launch.results,
        }),
        of.on.dev == p.dev,
        prepared(was.owner, p.c, p.m, p.dev, p.made),
        same_on(p.dev, p.m, of.on.m),
        program_fits(program, program.data(), was.owner),
        arguments_right(program.wire, was.at, p.c.map@, p.arguments),
        results_right(program.wire, was.at, p.c.map@, p.arguments, launch.results),
        super::ranges::all_end(p.arguments),
        p.sources.len() == program.wire.takes@.len(),
        p.found(was.owner, program.wire, p.sources.len() as int),
        p.asked(was.request, program, was.owner.chips),
        v2.calls.last() matches CallMade::RanFile { file, ran } && ran.takes == taken_by(
            was.owner,
            was.request,
        ) && of_kinds(
            ran.gives,
            was.owner.chips,
            was.owner.programs[was.request.program.place()].gives,
        ) && n == note_of(launch, p.m, ran, n.program, n.call),
    ensures
        lies_right(program.data(), of.on, n, v2.calls.last()->ran),
{
    let v1 = was.owner;
    let all = all_arrays(p.c.laid@, p.made, p.sources);
    let ran = v2.calls.last()->ran;
    lemma_launchable(program, v1, v1);
    lemma_kinds(program, v1);
    reveal(launchable);
    assert(p.arguments.len() == program.wire.takes@.len()) by {
        reveal(arguments_right);
    }
    assert(launch.results.len() == program.wire.gives@.len()) by {
        reveal(results_right);
    }
    lemma_spans_right(
        program.wire,
        program.file@,
        p.c.map@,
        of.on,
        was.at,
        p.arguments,
        launch.results,
    );
    assert(p.c.wf(v1, p.dev) && p.c.mem() == p.m) by {
        reveal(prepared);
    }
    assert forall|i: int| 0 <= i < launch.arguments.len() implies mem_has(
        launch.on.m,
        #[trigger] taken_at(launch, p.m)[i],
    ) by {
        reveal(super::ranges::all_end);
        lemma_told_has(p.c, v1, p.dev, p.arguments, of.on.m, i);
    }
    assert(all_held(v1, launch, p.m, all)) by {
        reveal(all_held);
        reveal(Prepared::found);
        assert forall|i: int| 0 <= i < all.len() implies values_hold(
            v1,
            launch.wire.takes@[i].array,
            (#[trigger] all[i]).values,
            taken_at(launch, p.m)[i].bytes,
        ) by {
            let _ = p.arguments[i];
            reveal(source_right);
        }
    }
    assert(asks_for(was.request, v1.chips, all)) by {
        reveal(asks_for);
        reveal(Prepared::asked);
    }
    assert(was.request.program == program.id) by {
        reveal(Prepared::asked);
    }
    lemma_note(v1, launch, p.m, all, was.request, ran, n);
}

/// A launch behind its step and before anything of it is written down.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost struct, read by proofs only"))]
pub(in crate::seam::memory) ghost struct LaunchSent {
    /// The memory.
    pub c: RangeContents,
    /// Where its arrays lie, and where they came from.
    pub launch: super::Launched,
    /// The zeros that were made.
    pub made: Seq<super::Made>,
    /// The step.
    pub was: StepWas,
    /// The owner behind the step.
    pub owner: OwnerView,
}

/// **A launch that was sent and settled is one that the device's story takes.** The memory `t3`
/// behind it is the one of the step with the results over it, and the owner `v3` differs from the
/// one behind the step in values alone.
pub(in crate::seam::memory) proof fn lemma_launched(
    of: LaunchOf,
    program: Loaded,
    call: Call,
    before: MemoryAt,
    after: MemoryAt,
    step: LaunchSent,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        launch_of(of, program, call, before.told),
        step.was.before == before.owner && step.was.at == call.at@,
        was_sent(step.c, program, step.launch, step.made, step.was, step.owner, file_did),
        super::ranges::all_end(step.launch.arguments@),
        step.c.mem() == mem_of(before.told.laid) && step.c.told().dev == before.told.dev,
        after.owner == (OwnerView { values: after.owner.values, ..step.owner }),
        mem_of(after.told.laid) == mem_of(
            step.c.told().laid + gives_of(
                program,
                step.c.told().dev,
                step.launch.results@,
                step.owner,
            ),
        ),
    ensures
        launched(of, before, after, step.was.sent.ticket.at(), file_did),
{
    let LaunchSent { c, launch, made, was, owner: v2 } = step;
    let (v, v1, dev) = (before.owner, was.owner, c.told().dev);
    let p = Prepared {
        c,
        m: c.mem(),
        dev,
        made,
        arguments: launch.arguments@,
        sources: launch.sources@,
    };
    lemma_points(of, program, call, before.told);
    reveal(was_sent);
    reveal(sent_from);
    reveal(step_ran);
    lemma_kinds(program, v1);
    assert(was.request.program == program.id) by {
        reveal(Prepared::asked);
    }
    let ran = v2.calls.last()->ran;
    let place = LaunchPlace {
        wire: program.wire,
        file: program.file@,
        on: of.on,
        arguments: launch.arguments@,
        results: launch.results@,
    };
    let n = note_of(place, c.mem(), ran, of.program, v2.calls.len() - 1);
    lemma_sent_lies(of, program, place, p, was, v2, n);
    assert(n.gives == gives_of(program, dev, launch.results@, v2));
    lemma_same_mem_lay(c.told().laid, before.told.laid, n.gives);
    assert(is_launch(of, before, after, n)) by {
        reveal(is_launch);
    }
    lemma_quiet_joins(v.calls, v1.calls, v2.calls.drop_last(), file_did);
    reveal(launched);
}

/// **What `send` gave is what `settle` asks**, over the ranges that were found before anything was
/// brought together: that laid no allocation.
pub(in crate::seam::memory) proof fn lemma_was_sent(
    program: Loaded,
    v: OwnerView,
    c: RangeContents,
    step: LaunchSent,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> (was: StepWas)
    requires
        program_fits(program, program.data(), v),
        arguments_right(program.wire, step.was.at, c.map@, step.launch.arguments@),
        results_right(
            program.wire,
            step.was.at,
            c.map@,
            step.launch.arguments@,
            step.launch.results@,
        ),
        super::ranges::all_end(step.launch.arguments@) && super::ranges::all_end(
            step.launch.results@,
        ),
        step.c.map@.allocations == c.map@.allocations,
        sources_placed(
            program.wire,
            step.c.map@,
            step.made,
            step.launch.arguments@,
            step.launch.sources@,
        ),
        is_sent(
            Prepared {
                c: step.c,
                m: c.mem(),
                dev: c.told().dev,
                made: step.made,
                arguments: step.launch.arguments@,
                sources: step.launch.sources@,
            },
            program,
            v,
            step.owner,
            step.was.sent,
            file_did,
        ),
    ensures
        was.before == v && was.at == step.was.at && was.sent == step.was.sent,
        was_sent(step.c, program, step.launch, step.made, was, step.owner, file_did),
        step.c.mem() == c.mem() && step.c.told().dev == c.told().dev,
{
    let LaunchSent { c: c2, launch, made, was: asked, owner: v2 } = step;
    let at = asked.at;
    let p = Prepared {
        c: c2,
        m: c.mem(),
        dev: c.told().dev,
        made,
        arguments: launch.arguments@,
        sources: launch.sources@,
    };
    reveal(is_sent);
    let sent = choose|was: StepWas| #[trigger]
        sent_from(p, program, was, v2, file_did) && was.before == v && was.sent == asked.sent;
    let was = StepWas { at, ..sent };
    let v1 = was.owner;
    assert(sent_from(p, program, was, v2, file_did)) by {
        reveal(sent_from);
    }
    assert(went_on_but_values(v, v1, file_did) && prepared(v1, c2, p.m, p.dev, made)) by {
        reveal(sent_from);
    }
    assert(c2.mem() == c.mem() && c2.told().dev == c.told().dev) by {
        reveal(prepared);
        c2.lemma_dev(v1, p.dev);
    }
    lemma_launchable(program, v, v1);
    c.map@.lemma_same_inside(c2.map@);
    assert(arguments_right(program.wire, at, c2.map@, launch.arguments@)) by {
        reveal(arguments_right);
    }
    assert(results_right(program.wire, at, c2.map@, launch.arguments@, launch.results@)) by {
        reveal(results_right);
    }
    reveal(was_sent);
    was
}

impl RangeContents {
    /// The device whose memory it is.
    pub(in crate::seam::memory) proof fn lemma_dev(&self, o: OwnerView, dev: DeviceId)
        requires
            self.wf(o, dev),
        ensures
            self.told().dev == dev,
    {
        self.lemma_parts(o, dev);
    }
}

} // verus!
