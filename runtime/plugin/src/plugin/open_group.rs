//! **How a group of open devices starts** (`join_all`): every device joins at once, each on its own
//! thread, and the refusal of one rank ends the start of all. The backend makes sure that a join
//! returns when another rank was refused, or at a limit (`BackendOpener::join`). This module
//! decides which refusal device initialization names (`cause`), and closes the devices that had
//! joined by then.
#[cfg(verus_keep_ghost)]
use crate::plugin::backend::Device;
use super::backend::{Backend, DeviceCollective, Fault};
#[cfg(verus_keep_ghost)]
use super::backend::HandleView;
use super::close::{close_devices, Closed};
#[cfg(verus_keep_ghost)]
use super::close::at_rest;
#[cfg(verus_keep_ghost)]
use super::joined::GpuCommunicators;
use super::joined::SealedCommunicators;
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use super::open::{
    each_new, files_kept, open_done, opened_new, part_joined, token_right, tokens_right, unjoined,
};
use super::open::{
    close_unjoined, AtDevice, BackendOpener, DevicesRefused, UnclosedDevice, HeldWhy, JoinAnswer,
    OpenedOne, DeviceInitError,
};
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::CommId;
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;
use vstd::thread::{spawn, JoinHandle};

verus! {

/// **The code of a join that failed only because another rank's was refused.** Negative, so no
/// vendor's status.
pub const OTHER_RANK_REFUSED: i32 = -48;

/// **The code of a join that did not end within the backend's limit.** Negative, so no vendor's
/// status.
pub const JOIN_UNFINISHED: i32 = -49;

/// How near `why` is to the cause: a rank's own refusal or panic, then a wait that did not end,
/// then a wait given up for another rank.
pub(super) closed spec fn near(why: DevicesRefused) -> int {
    match why {
        DevicesRefused::Vendor { code, .. } => if code == OTHER_RANK_REFUSED {
            0
        } else if code == JOIN_UNFINISHED {
            1
        } else {
            2
        },
        _ => 2,
    }
}

fn distance_to_cause(why: &DevicesRefused) -> (r: u8)
    ensures
        r == near(*why),
{
    match why {
        DevicesRefused::Vendor { code, .. } => if *code == OTHER_RANK_REFUSED {
            0
        } else if *code == JOIN_UNFINISHED {
            1
        } else {
            2
        },
        _ => 2,
    }
}

/// The refusal to name after `why` was met: the nearest to the cause, the first of equal ones.
pub(super) fn cause(was: Option<DevicesRefused>, why: DevicesRefused) -> (r: DevicesRefused)
    ensures
        near(r) >= near(why),
        was matches Some(w) ==> r == if near(why) > near(w) {
            why
        } else {
            w
        },
        was is None ==> r == why,
{
    match was {
        Some(w) => if distance_to_cause(&why) > distance_to_cause(&w) {
            why
        } else {
            w
        },
        None => why,
    }
}

/// The cause named after one more refusal is one of the refusals.
proof fn lemma_cause_among_refusals(
    was: Option<DevicesRefused>,
    refused: Seq<DevicesRefused>,
    why: DevicesRefused,
)
    requires
        was matches Some(w) ==> refused.contains(w),
    ensures
        refused.push(why).contains(why),
        was matches Some(w) ==> refused.push(why).contains(w),
{
    assert(refused.push(why)[refused.len() as int] == why);
    if let Some(w) = was {
        let m = choose|m: int| 0 <= m < refused.len() && refused[m] == w;
        assert(refused.push(why)[m] == w);
    }
}

/// A refused join that gives its handle back gives the handle that was `v`, in some of the
/// communicators `all`.
spec fn back_as<B: Backend>(r: JoinAnswer<B>, v: HandleView, all: IMap<CommId, CommPlace>) -> bool {
    r matches Err(x) ==> (x.back matches Some(y) ==> part_joined::<B>(y, v, all))
}

/// The same of a handle that had just opened as device id `device_id`: it is new but for its joins,
/// and its tokens are its own.
spec fn back_new<B: Backend>(
    r: JoinAnswer<B>,
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
) -> bool {
    r matches Err(x) ==> (x.back matches Some(y) ==> y.0.wf() && token_right::<B>(y.1, y.0.view())
        && opened_new(y.0.view(), d, device_id, home, sid, y.0.view().joins))
}

/// Joins one device to its group on a thread of its own.
fn join_on_thread<O: BackendOpener + 'static>(b: O::B, j: O::Join) -> (h: JoinHandle<
    JoinAnswer<O::B>,
>) where
    O::B: Send + 'static,
    O::Join: Send + 'static,
    <O::B as DeviceCollective>::Comm: Send + 'static,

    requires
        b.wf() && b.view().joins == IMap::<CommId, CommPlace>::empty(),
    ensures
        forall|r: JoinAnswer<O::B>| #[trigger]
            h.predicate(r) ==> (r matches Ok(x) ==> x.0.wf() && x.0.view() == (HandleView {
                joins: O::to_join(&j),
                ..b.view()
            }) && token_right::<O::B>(x.1, x.0.view()) && forall|o: O| #[trigger]
                o.files_in(&b) ==> o.files_in(&x.0)),
        forall|r: JoinAnswer<O::B>| #[trigger]
            h.predicate(r) ==> back_as(r, b.view(), O::to_join(&j)),
{
    spawn(
        move || -> (r: JoinAnswer<O::B>)
            requires
                b.wf() && b.view().joins == IMap::<CommId, CommPlace>::empty(),
            ensures
                r matches Ok(x) ==> x.0.wf() && x.0.view() == (HandleView {
                    joins: O::to_join(&j),
                    ..b.view()
                }) && token_right::<O::B>(x.1, x.0.view()) && forall|o: O| #[trigger]
                    o.files_in(&b) ==> o.files_in(&x.0),
                back_as(r, b.view(), O::to_join(&j)),
            { O::join(b, j) },
    )
}

/// Every handle, and every handle's tokens.
pub(super) type AllJoined<B> = (Vec<B>, SealedCommunicators<B>);

/// **What became of the devices of a refused start of a group**: each place is in `joined` or in
/// `refused`.
#[derive(Debug)]
pub struct GroupStartOutcome {
    /// The places that joined all they were asked to, first to last.
    pub joined: Vec<usize>,
    /// The refusal of every other place, first to last. The communicator of a rank that panicked
    /// once it had one is leaked.
    pub refused: Vec<DevicesRefused>,
    /// The places whose handles were closed together, first to last: each of `joined`, and each
    /// refused one that was in a communicator by then.
    pub ended: Vec<usize>,
    /// The refused places whose handles joined nothing and came to rest, each closed by itself: no
    /// peer's work touches one, so one that does not close keeps none of the others from it. A
    /// place in none of the lists was given up with nothing of it freed: the vendor's call had not
    /// returned in time, the thread panicked, or its own close failed.
    pub alone: Vec<usize>,
    /// How the end of the handles of `ended` went: all closed, or the first fault of the close,
    /// after which none of them is used again and work may still run on some.
    pub closed: Result<Closed, Fault>,
}

/// The place that `why` is about, for the refusal of one device.
// verus-lint: allow(no-new-open-spec): a refusal's place, read by whoever reads `start_ended`
pub open spec fn place(why: DevicesRefused) -> Option<usize> {
    match why {
        DevicesRefused::Vendor { at, .. } => Some(at),
        DevicesRefused::Panicked { at } => Some(at),
        _ => None,
    }
}

/// Place `k` is in one of the lists: it joined, or it was refused.
#[verifier::opaque]
pub open spec fn place_joined_or_refused(
    joined: Seq<usize>,
    refused: Seq<DevicesRefused>,
    k: int,
) -> bool {
    joined.contains(k as usize) || exists|m: int|
        0 <= m < refused.len() && place(#[trigger] refused[m]) == Some(k as usize)
}

/// `v` is a handle of device id `device_id` that joined as `j` and was closed: nothing was ever
/// submitted to it, and it was asked to abort.
// verus-lint: allow(no-new-open-spec): one conjunct over `opened_new`, which is opaque
pub open spec fn joined_then_ended(
    v: HandleView,
    d: Deployment,
    device_id: u64,
    home: u64,
    j: IMap<CommId, CommPlace>,
) -> bool {
    !v.usable && opened_new(HandleView { usable: true, ..v }, d, device_id, home, v.sid, j)
}

/// **`x` names every device of a refused start**, one place each: `why` is one of its refusals, and
/// a close that came back is of every handle of `ended`, in that order, each asked to abort: one of
/// `joined` had joined all that it was asked to.
#[verifier::opaque]
pub open spec fn start_ended(
    x: GroupStartOutcome,
    why: DevicesRefused,
    d: Deployment,
    device_ids: Seq<u64>,
    homes: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
) -> bool {
    &&& x.joined@.len() + x.refused@.len() == device_ids.len() && x.refused@.contains(why)
    &&& forall|k: int|
        0 <= k < device_ids.len() ==> #[trigger] place_joined_or_refused(x.joined@, x.refused@, k)
    &&& x.closed matches Ok(c) ==> c.views().len() == x.ended@.len() && forall|m: int|
        0 <= m < c.views().len() ==> {
            &&& joined_then_ended(
                #[trigger] c.views()[m],
                d,
                device_ids[x.ended@[m] as int],
                homes[x.ended@[m] as int],
                c.views()[m].joins,
            )
            &&& x.joined@.contains(x.ended@[m]) ==> c.views()[m].joins == js[x.ended@[m] as int]
        }
}

/// Place `k` is held.
#[verifier::opaque]
pub open spec fn held_place(held: Seq<UnclosedDevice>, k: int) -> bool {
    exists|m: int| 0 <= m < held.len() && (#[trigger] held[m]).at == k
}

/// **Each of the `n` places of a refused start came to rest or is held**: it is among those of a
/// close that went well, was closed alone, or is in `held`. So with nothing held every device came
/// to rest.
#[verifier::opaque]
pub open spec fn all_closed_or_held(
    x: GroupStartOutcome,
    held: Seq<UnclosedDevice>,
    n: int,
) -> bool {
    forall|k: int|
        0 <= k < n ==> #[trigger] held_place(held, k) || x.closed is Ok && x.ended@.contains(
            k as usize,
        ) || x.alone@.contains(k as usize)
}

/// Each place below `i` is in one of the three lists: the handles that are closed together, those
/// closed alone, and what is held.
#[verifier::opaque]
spec fn listed_below(
    ended: Seq<usize>,
    alone: Seq<usize>,
    held: Seq<UnclosedDevice>,
    i: int,
) -> bool {
    forall|k: int|
        0 <= k < i ==> #[trigger] held_place(held, k) || ended.contains(k as usize)
            || alone.contains(k as usize)
}

/// One more place in one of the three lists leaves the others listed: place `i` is the new one, and
/// `ended1`, `alone1` and `held1` are the lists after it.
proof fn lemma_listed_below_push(
    ended: Seq<usize>,
    alone: Seq<usize>,
    held: Seq<UnclosedDevice>,
    ended1: Seq<usize>,
    alone1: Seq<usize>,
    held1: Seq<UnclosedDevice>,
    i: usize,
)
    requires
        listed_below(ended, alone, held, i as int),
        ({
            ||| ended1 == ended.push(i) && alone1 == alone && held1 == held
            ||| ended1 == ended && alone1 == alone.push(i) && held1 == held
            ||| ended1 == ended && alone1 == alone && exists|x: UnclosedDevice|
                x.at == i && held1 == #[trigger] held.push(x)
        }),
    ensures
        listed_below(ended1, alone1, held1, i + 1),
{
    reveal(listed_below);
    reveal(held_place);
    assert forall|k: int| 0 <= k < i + 1 implies #[trigger] held_place(held1, k) || ended1.contains(
        k as usize,
    ) || alone1.contains(k as usize) by {
        if k == i {
            if ended1 == ended.push(i) {
                assert(ended1[ended.len() as int] == i);
            } else if alone1 == alone.push(i) {
                assert(alone1[alone.len() as int] == i);
            } else {
                assert(held1[held.len() as int].at == i);
            }
        } else {
            assert(held_place(held, k) || ended.contains(k as usize) || alone.contains(k as usize));
            if held_place(held, k) {
                let m = choose|m: int| 0 <= m < held.len() && (#[trigger] held[m]).at == k;
                assert(held1[m] == held[m]);
            } else if ended.contains(k as usize) {
                let m = choose|m: int| 0 <= m < ended.len() && ended[m] == k as usize;
                assert(ended1[m] == k as usize);
            } else {
                let m = choose|m: int| 0 <= m < alone.len() && alone[m] == k as usize;
                assert(alone1[m] == k as usize);
            }
        }
    }
}

/// What is held stays held in a longer list.
proof fn lemma_held_longer(a: Seq<UnclosedDevice>, b: Seq<UnclosedDevice>, k: int)
    requires
        held_place(a, k) || held_place(b, k),
    ensures
        held_place(a + b, k),
{
    reveal(held_place);
    if held_place(a, k) {
        let m = choose|m: int| 0 <= m < a.len() && (#[trigger] a[m]).at == k;
        assert((a + b)[m].at == k);
    } else {
        let m = choose|m: int| 0 <= m < b.len() && (#[trigger] b[m]).at == k;
        assert((a + b)[a.len() + m].at == k);
    }
}

/// Place `k` was closed alone, or is held.
spec fn alone_or_held(alone: Seq<usize>, held: Seq<UnclosedDevice>, k: usize) -> bool {
    alone.contains(k) || held_place(held, k as int)
}

/// One more place, `at[i]`, closed alone or held, leaves the ones before it listed. (The lists one
/// by one: through a tuple the solver does not find a fact about them again.)
proof fn lemma_alone_more(
    at: Seq<usize>,
    i: int,
    alone0: Seq<usize>,
    held0: Seq<UnclosedDevice>,
    alone: Seq<usize>,
    held: Seq<UnclosedDevice>,
)
    requires
        0 <= i < at.len(),
        forall|m: int| 0 <= m < i ==> #[trigger] alone_or_held(alone0, held0, at[m]),
        ({
            ||| alone == alone0.push(at[i]) && held == held0
            ||| alone == alone0 && exists|x: UnclosedDevice|
                x.at == at[i] && held == #[trigger] held0.push(x)
        }),
    ensures
        forall|m: int| 0 <= m <= i ==> #[trigger] alone_or_held(alone, held, at[m]),
{
    reveal(held_place);
    assert forall|m: int| 0 <= m <= i implies #[trigger] alone_or_held(alone, held, at[m]) by {
        if m == i {
            if alone.len() > alone0.len() {
                assert(alone[alone0.len() as int] == at[m]);
            } else {
                assert(held[held0.len() as int].at == at[m]);
            }
        } else {
            assert(alone_or_held(alone0, held0, at[m]));
            if alone0.contains(at[m]) {
                let q = choose|q: int| 0 <= q < alone0.len() && alone0[q] == at[m];
                assert(alone[q] == at[m]);
            } else {
                let q = choose|q: int| 0 <= q < held0.len() && (#[trigger] held0[q]).at == at[m];
                assert(held[q].at == at[m]);
            }
        }
    }
}

/// Each of `n` places that was held, at rest with the others, or to be closed alone, is held, at
/// rest with the others or closed alone in the end.
proof fn lemma_all_rest(
    n: int,
    held: Seq<UnclosedDevice>,
    more: Seq<UnclosedDevice>,
    rested: Seq<usize>,
    at: Seq<usize>,
    alone: Seq<usize>,
)
    requires
        forall|k: int|
            0 <= k < n ==> #[trigger] held_place(held, k) || rested.contains(k as usize)
                || at.contains(k as usize),
        forall|m: int| 0 <= m < at.len() ==> #[trigger] alone_or_held(alone, more, at[m]),
        n <= usize::MAX,
    ensures
        forall|k: int|
            0 <= k < n ==> #[trigger] held_place(held + more, k) || rested.contains(k as usize)
                || alone.contains(k as usize),
{
    assert forall|k: int| 0 <= k < n implies #[trigger] held_place(held + more, k)
        || rested.contains(k as usize) || alone.contains(k as usize) by {
        assert(held_place(held, k) || rested.contains(k as usize) || at.contains(k as usize));
        if held_place(held, k) {
            lemma_held_longer(held, more, k);
        } else if at.contains(k as usize) {
            let m = choose|m: int| 0 <= m < at.len() && at[m] == k as usize;
            assert(alone_or_held(alone, more, at[m]));
            if held_place(more, k) {
                lemma_held_longer(held, more, k);
            }
        }
    }
}

/// Closes each handle of `devs`, which joined nothing, by itself: the places of `at` that came to
/// rest, and those that are held.
fn close_alone<B: Backend>(at: Vec<usize>, devs: Vec<B>) -> (r: (Vec<usize>, Vec<UnclosedDevice>))
    requires
        at@.len() == devs@.len(),
        forall|m: int|
            0 <= m < devs@.len() ==> (#[trigger] devs@[m]).wf() && unjoined(devs@[m].view()),
    ensures
        forall|m: int| 0 <= m < at@.len() ==> #[trigger] alone_or_held(r.0@, r.1@, at@[m]),
{
    let mut devs = devs;
    let (mut alone, mut held): (Vec<usize>, Vec<UnclosedDevice>) = (Vec::new(), Vec::new());
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len() && devs@.len() == at@.len() - i,
            forall|m: int|
                0 <= m < devs@.len() ==> (#[trigger] devs@[m]).wf() && unjoined(devs@[m].view()),
            forall|m: int| 0 <= m < i ==> #[trigger] alone_or_held(alone@, held@, at@[m]),
        decreases at@.len() - i,
    {
        assert(devs@[0].wf());
        let ghost (alone0, held0) = (alone@, held@);
        match close_unjoined(devs.remove(0)) {
            Ok(()) => alone.push(at[i]),
            Err(f) => held.push(UnclosedDevice { at: at[i], why: HeldWhy::Failed(Some(f)) }),
        }
        proof {
            lemma_alone_more(at@, i as int, alone0, held0, alone@, held@);
        }
        i += 1;
    }
    (alone, held)
}

/// A handle that opened new and whose list of tokens is empty joined nothing.
proof fn lemma_unjoined<B: Backend>(
    v: HandleView,
    g: GpuCommunicators<B>,
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
)
    requires
        opened_new(v, d, device_id, home, sid, v.joins) && token_right::<B>(g, v) && g@.len() == 0,
    ensures
        unjoined(v),
{
    reveal(opened_new);
    reveal(token_right);
    reveal(unjoined);
    assert(v.joins =~= IMap::<CommId, CommPlace>::empty());
    assert(v.graph_comms.dom() =~= ISet::empty());
}

/// `after` is `was` and then a held place for each of `ended`: each of `n` places that is in one of
/// the two is held. The rest are `others`.
proof fn lemma_all_held(
    was: Seq<UnclosedDevice>,
    ended: Seq<usize>,
    others: Seq<usize>,
    after: Seq<UnclosedDevice>,
    n: int,
)
    requires
        n <= usize::MAX && forall|k: int|
            0 <= k < n ==> #[trigger] held_place(was, k) || ended.contains(k as usize)
                || others.contains(k as usize),
        after.len() == was.len() + ended.len(),
        forall|m: int| 0 <= m < was.len() ==> after[m] == was[m],
        forall|m: int| 0 <= m < ended.len() ==> (#[trigger] after[was.len() + m]).at == ended[m],
    ensures
        forall|k: int|
            0 <= k < n ==> #[trigger] held_place(after, k) || others.contains(k as usize),
{
    reveal(held_place);
    assert forall|k: int| 0 <= k < n implies #[trigger] held_place(after, k) || others.contains(
        k as usize,
    ) by {
        assert(held_place(was, k) || ended.contains(k as usize) || others.contains(k as usize));
        if held_place(was, k) {
            let m = choose|m: int| 0 <= m < was.len() && (#[trigger] was[m]).at == k;
            assert(after[m].at == k);
        } else if ended.contains(k as usize) {
            let m = choose|m: int| 0 <= m < ended.len() && ended[m] == k as usize;
            assert(after[was.len() + m].at == k);
        }
    }
}

/// Every handle of a close that failed counts as held, beside those of `held`: the close says that
/// one did not come to rest, not which one.
fn mark_all_unclosed(
    held: Vec<UnclosedDevice>,
    ended: &[usize],
    fault: Fault,
    others: Ghost<Seq<usize>>,
    n: Ghost<int>,
) -> (r: Vec<UnclosedDevice>)
    requires
        n@ <= usize::MAX && forall|k: int|
            0 <= k < n@ ==> #[trigger] held_place(held@, k) || ended@.contains(k as usize)
                || others@.contains(k as usize),
    ensures
        forall|k: int| 0 <= k < n@ ==> #[trigger] held_place(r@, k) || others@.contains(k as usize),
{
    let ghost was = held@;
    let mut held = held;
    let mut i: usize = 0;
    while i < ended.len()
        invariant
            i <= ended@.len() && held@.len() == was.len() + i,
            forall|m: int| 0 <= m < was.len() ==> held@[m] == was[m],
            forall|m: int| 0 <= m < i ==> (#[trigger] held@[was.len() + m]).at == ended@[m],
        decreases ended@.len() - i,
    {
        held.push(UnclosedDevice { at: ended[i], why: HeldWhy::Failed(Some(fault)) });
        i += 1;
    }
    proof {
        lemma_all_held(was, ended@, others@, held@, n@);
    }
    held
}

/// One more place, in either list, leaves the others listed.
proof fn lemma_joined_or_refused_push(
    joined: Seq<usize>,
    refused: Seq<DevicesRefused>,
    i: usize,
    x: Option<DevicesRefused>,
)
    requires
        forall|k: int| 0 <= k < i ==> #[trigger] place_joined_or_refused(joined, refused, k),
        x matches Some(why) ==> place(why) == Some(i),
    ensures
        x is None ==> forall|k: int|
            0 <= k <= i ==> #[trigger] place_joined_or_refused(joined.push(i), refused, k),
        x matches Some(why) ==> forall|k: int|
            0 <= k <= i ==> #[trigger] place_joined_or_refused(joined, refused.push(why), k),
{
    reveal(place_joined_or_refused);
    match x {
        None => {
            let after = joined.push(i);
            assert forall|k: int| 0 <= k <= i implies #[trigger] place_joined_or_refused(
                after,
                refused,
                k,
            ) by {
                if k == i {
                    assert(after[joined.len() as int] == i);
                } else {
                    assert(place_joined_or_refused(joined, refused, k));
                    if joined.contains(k as usize) {
                        let m = choose|m: int| 0 <= m < joined.len() && joined[m] == k as usize;
                        assert(after[m] == k as usize);
                    }
                }
            }
        },
        Some(why) => {
            let after = refused.push(why);
            assert forall|k: int| 0 <= k <= i implies #[trigger] place_joined_or_refused(
                joined,
                after,
                k,
            ) by {
                if k == i {
                    assert(place(after[refused.len() as int]) == Some(i));
                } else {
                    assert(place_joined_or_refused(joined, refused, k));
                    if !joined.contains(k as usize) {
                        let m = choose|m: int|
                            0 <= m < refused.len() && place(#[trigger] refused[m]) == Some(
                                k as usize,
                            );
                        assert(after[m] == refused[m]);
                    }
                }
            }
        },
    }
}

/// Joins every device, each on its own thread, and waits for none.
fn join_each<O: BackendOpener + 'static>(
    opened: Vec<OpenedOne<O>>,
    os: Ghost<Seq<AtDevice<O>>>,
    d: Ghost<Deployment>,
    sid: Ghost<SessionId>,
    device_ids: Ghost<Seq<u64>>,
    homes: Ghost<Seq<u64>>,
    js: Ghost<Seq<IMap<CommId, CommPlace>>>,
) -> (threads: Vec<JoinHandle<JoinAnswer<O::B>>>) where
    O::B: Send + 'static,
    O::Join: Send + 'static,
    <O::B as DeviceCollective>::Comm: Send + 'static,

    requires
        opened@.len() == device_ids@.len() && homes@.len() == device_ids@.len() && js@.len()
            == device_ids@.len() && os@.len() == device_ids@.len(),
        forall|k: int|
            0 <= k < opened@.len() ==> open_done::<O>(
                os@[k].opener,
                #[trigger] opened@[k],
                d@,
                device_ids@[k],
                homes@[k],
                sid@,
                js@[k],
            ),
    ensures
        threads@.len() == device_ids@.len(),
        forall|k: int, r: JoinAnswer<O::B>|
            0 <= k < threads@.len() && #[trigger] threads@[k].predicate(r) ==> (r matches Ok(x)
                ==> x.0.wf() && os@[k].opener.files_in(&x.0) && token_right::<O::B>(x.1, x.0.view())
                && opened_new(x.0.view(), d@, device_ids@[k], homes@[k], sid@, js@[k])) && back_new(
                r,
                d@,
                device_ids@[k],
                homes@[k],
                sid@,
            ),
{
    let n = opened.len();
    let mut opened = opened;
    let mut threads: Vec<JoinHandle<JoinAnswer<O::B>>> = Vec::new();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == device_ids@.len() && homes@.len() == n && js@.len() == n && os@.len() == n,
            opened@.len() == n - i && threads@.len() == i,
            forall|k: int|
                0 <= k < opened@.len() ==> open_done::<O>(
                    os@[i + k].opener,
                    #[trigger] opened@[k],
                    d@,
                    device_ids@[i + k],
                    homes@[i + k],
                    sid@,
                    js@[i + k],
                ),
            forall|k: int, r: JoinAnswer<O::B>|
                0 <= k < i && #[trigger] threads@[k].predicate(r) ==> (r matches Ok(x) ==> x.0.wf()
                    && os@[k].opener.files_in(&x.0) && token_right::<O::B>(x.1, x.0.view())
                    && opened_new(x.0.view(), d@, device_ids@[k], homes@[k], sid@, js@[k]))
                    && back_new(r, d@, device_ids@[k], homes@[k], sid@),
        decreases n - i,
    {
        let (b, j) = opened.remove(0);
        let ghost (v, all) = (b.view(), O::to_join(&j));
        proof {
            reveal(opened_new);
        }
        let t = join_on_thread::<O>(b, j);
        proof {
            assert forall|r: JoinAnswer<O::B>| #[trigger] t.predicate(r) implies back_new(
                r,
                d@,
                device_ids@[i as int],
                homes@[i as int],
                sid@,
            ) by {
                assert(back_as(r, v, all));
                reveal(part_joined);
            }
        }
        threads.push(t);
        i += 1;
    }
    threads
}

/// **The only start of a group**: joins every device, each on its own thread and all at once, and
/// waits for them all. If a rank is refused the others' joins return too (`BackendOpener::join`),
/// and the refusal named is that rank's own. Then every handle that joined, and each refused one
/// that is in some of its communicators, is closed, with every abort begun before the first wait
/// ([`close_devices`]), since their peers may be gone. A refused handle in no communicator is
/// closed after that, by itself. [`GroupStartOutcome`] says what became of each, and
/// `all_closed_or_held` which are held.
pub(super) fn join_all<O: BackendOpener + 'static>(
    opened: Vec<OpenedOne<O>>,
    os: Ghost<Seq<AtDevice<O>>>,
    d: Ghost<Deployment>,
    sid: Ghost<SessionId>,
    device_ids: Ghost<Seq<u64>>,
    homes: Ghost<Seq<u64>>,
    js: Ghost<Seq<IMap<CommId, CommPlace>>>,
) -> (r: Result<AllJoined<O::B>, DeviceInitError>) where
    O::B: Send + 'static,
    O::Join: Send + 'static,
    <O::B as DeviceCollective>::Comm: Send + 'static,

    requires
        opened@.len() == device_ids@.len() && homes@.len() == device_ids@.len() && js@.len()
            == device_ids@.len() && os@.len() == device_ids@.len(),
        forall|k: int|
            0 <= k < opened@.len() ==> open_done::<O>(
                os@[k].opener,
                #[trigger] opened@[k],
                d@,
                device_ids@[k],
                homes@[k],
                sid@,
                js@[k],
            ),
    ensures
        r matches Ok((x, c)) ==> tokens_right::<O::B>(c@, x@) && each_new(
            x@,
            d@,
            device_ids@,
            homes@,
            sid@,
            js@,
        ) && files_kept(os@, x@),
        r matches Err(x) ==> x.start matches Some(s) && start_ended(
            *s,
            x.why,
            d@,
            device_ids@,
            homes@,
            js@,
        ) && all_closed_or_held(*s, x.held@, device_ids@.len() as int),
{
    let n = opened.len();
    let mut threads = join_each::<O>(opened, os, d, sid, device_ids, homes, js);
    let mut out: Vec<O::B> = Vec::new();
    let mut comms: SealedCommunicators<O::B> = SealedCommunicators::none();
    let mut joined: Vec<usize> = Vec::new();
    let mut ended: Vec<usize> = Vec::new();
    let mut held: Vec<UnclosedDevice> = Vec::new();
    // The handles that joined nothing, and their places.
    let (mut apart, mut apart_at): (Vec<O::B>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut refused: Vec<DevicesRefused> = Vec::new();
    let mut failed: Option<DevicesRefused> = None;
    let mut i: usize = 0;
    proof {
        reveal(listed_below);
    }
    while i < n
        invariant
            i <= n,
            n == device_ids@.len() && homes@.len() == n && js@.len() == n && os@.len() == n,
            threads@.len() == n - i,
            forall|k: int, r: JoinAnswer<O::B>|
                0 <= k < threads@.len() && #[trigger] threads@[k].predicate(r) ==> (r matches Ok(x)
                    ==> x.0.wf() && os@[i + k].opener.files_in(&x.0) && token_right::<O::B>(
                    x.1,
                    x.0.view(),
                ) && opened_new(
                    x.0.view(),
                    d@,
                    device_ids@[i + k],
                    homes@[i + k],
                    sid@,
                    js@[i + k],
                )) && back_new(r, d@, device_ids@[i + k], homes@[i + k], sid@),
            out@.len() == ended@.len() && comms@.len() == ended@.len() && joined@.len()
                + refused@.len() == i,
            forall|m: int| 0 <= m < joined@.len() ==> #[trigger] joined@[m] < i,
            forall|m: int| 0 <= m < ended@.len() ==> #[trigger] ended@[m] < i,
            forall|m: int|
                0 <= m < out@.len() ==> (#[trigger] out@[m]).wf() && opened_new(
                    out@[m].view(),
                    d@,
                    device_ids@[ended@[m] as int],
                    homes@[ended@[m] as int],
                    sid@,
                    out@[m].view().joins,
                ),
            forall|m: int|
                0 <= m < out@.len() && joined@.contains(ended@[m]) ==> (
                #[trigger] out@[m]).view().joins == js@[ended@[m] as int]
                    && os@[ended@[m] as int].opener.files_in(&out@[m]),
            forall|m: int|
                0 <= m < out@.len() ==> token_right::<O::B>(#[trigger] comms@[m], out@[m].view()),
            forall|k: int| 0 <= k < i ==> #[trigger] place_joined_or_refused(joined@, refused@, k),
            listed_below(ended@, apart_at@, held@, i as int),
            apart@.len() == apart_at@.len(),
            forall|m: int|
                0 <= m < apart@.len() ==> (#[trigger] apart@[m]).wf() && unjoined(apart@[m].view()),
            failed matches Some(w) ==> refused@.contains(w),
            failed is None ==> refused@.len() == 0 && ended@.len() == i && forall|m: int|
                0 <= m < i ==> #[trigger] joined@[m] == m && ended@[m] == m,
        decreases n - i,
    {
        let t = threads.remove(0);
        let ghost (joined0, refused0) = (joined@, refused@);
        let ghost (ended0, apart0, held0) = (ended@, apart_at@, held@);
        match t.join() {
            Ok(Ok((b, c))) => {
                proof {
                    lemma_joins_own(
                        b.view(),
                        d@,
                        device_ids@[i as int],
                        homes@[i as int],
                        sid@,
                        js@[i as int],
                    );
                }
                out.push(b);
                comms.push(c);
                joined.push(i);
                ended.push(i);
                proof {
                    lemma_listed_below_push(ended0, apart0, held0, ended@, apart_at@, held@, i);
                    lemma_joined_more(joined0, ended0, i);
                    lemma_joined_or_refused_push(joined0, refused0, i, None);
                    assert(joined@ == joined0.push(i) && refused@ == refused0);
                    assert forall|k: int| 0 <= k <= i implies #[trigger] place_joined_or_refused(
                        joined@,
                        refused@,
                        k,
                    ) by {
                        assert(place_joined_or_refused(joined0.push(i), refused0, k));
                    }
                }
            },
            Ok(Err(x)) => {
                let why = DevicesRefused::Vendor { at: i, code: x.code };
                match x.back {
                    Some((b, c)) => if c.is_empty() {
                        proof {
                            lemma_unjoined(
                                b.view(),
                                c,
                                d@,
                                device_ids@[i as int],
                                homes@[i as int],
                                sid@,
                            );
                        }
                        apart.push(b);
                        apart_at.push(i);
                    } else {
                        out.push(b);
                        comms.push(c);
                        ended.push(i);
                    },
                    None => held.push(UnclosedDevice { at: i, why: HeldWhy::Failed(None) }),
                }
                refused.push(why);
                proof {
                    lemma_listed_below_push(ended0, apart0, held0, ended@, apart_at@, held@, i);
                    lemma_joined_or_refused_push(joined0, refused0, i, Some(why));
                    assert(joined@ == joined0 && refused@ == refused0.push(why));
                    assert forall|k: int| 0 <= k <= i implies #[trigger] place_joined_or_refused(
                        joined@,
                        refused@,
                        k,
                    ) by {
                        assert(place_joined_or_refused(joined0, refused0.push(why), k));
                    }
                    lemma_cause_among_refusals(failed, refused0, why);
                }
                failed = Some(cause(failed, why));
            },
            Err(()) => {
                let why = DevicesRefused::Panicked { at: i };
                held.push(UnclosedDevice { at: i, why: HeldWhy::Panicked });
                refused.push(why);
                proof {
                    lemma_listed_below_push(ended0, apart0, held0, ended@, apart_at@, held@, i);
                    lemma_joined_or_refused_push(joined0, refused0, i, Some(why));
                    assert(joined@ == joined0 && refused@ == refused0.push(why));
                    assert forall|k: int| 0 <= k <= i implies #[trigger] place_joined_or_refused(
                        joined@,
                        refused@,
                        k,
                    ) by {
                        assert(place_joined_or_refused(joined0, refused0.push(why), k));
                    }
                    lemma_cause_among_refusals(failed, refused0, why);
                }
                failed = Some(cause(failed, why));
            },
        }
        i += 1;
    }
    proof {
        reveal(tokens_right);
        reveal(files_kept);
    }
    let why = match failed {
        Some(why) => why,
        None => {
            proof {
                reveal(each_new);
                assert forall|m: int| 0 <= m < n implies #[trigger] ended@[m] == m
                    && joined@.contains(ended@[m]) by {
                    assert(joined@[m] == m);
                }
                assert forall|m: int| 0 <= m < n implies (#[trigger] out@[m]).wf() && opened_new(
                    out@[m].view(),
                    d@,
                    device_ids@[m],
                    homes@[m],
                    sid@,
                    js@[m],
                ) by {
                    assert(ended@[m] == m);
                }
            }
            return Ok((out, comms));
        },
    };
    let ghost given = out@;
    proof {
        assert(listed_below(ended@, apart_at@, held@, n as int));
        reveal(listed_below);
        reveal(opened_new);
        assert forall|m: int| 0 <= m < out@.len() implies (#[trigger] out@[m]).wf()
            && out@[m].view().usable && out@[m].view().graph_comms.dom().is_empty() by {
            assert(out@[m].view().graph_comms.dom() =~= ISet::empty());
        }
    }
    // The place that the close names is one in `out`, not one of device initialization, so it is
    // left out here.
    let closed = match close_devices(out, comms) {
        Ok(c) => Ok(c),
        Err(x) => Err(x.fault),
    };
    let ghost n0 = n as int;
    let mut held = match &closed {
        Ok(_) => held,
        Err(f) => mark_all_unclosed(held, ended.as_slice(), *f, Ghost(apart_at@), Ghost(n0)),
    };
    let ghost (held1, at) = (held@, apart_at@);
    // Every abort has begun by now, and none of these has a peer.
    let (alone, mut more) = close_alone(apart_at, apart);
    let ghost held2 = more@;
    held.append(&mut more);
    proof {
        reveal(start_ended);
        reveal(all_closed_or_held);
        assert(held@ =~= held1 + held2);
        if closed is Err {
            lemma_all_rest(n0, held1, held2, Seq::empty(), at, alone@);
        }
        if closed is Ok {
            lemma_all_rest(n0, held1, held2, ended@, at, alone@);
            let c = closed->Ok_0;
            assert forall|m: int| 0 <= m < c.views().len() implies {
                &&& joined_then_ended(
                    #[trigger] c.views()[m],
                    d@,
                    device_ids@[ended@[m] as int],
                    homes@[ended@[m] as int],
                    c.views()[m].joins,
                )
                &&& joined@.contains(ended@[m]) ==> c.views()[m].joins == js@[ended@[m] as int]
            } by {
                reveal(at_rest);
                assert(given[m].wf());
                assert(at_rest(given[m].view(), c.views()[m]));
                assert(HandleView { usable: true, ..c.views()[m] } == given[m].view());
            }
        }
    }
    Err(
        DeviceInitError {
            why,
            file: None,
            start: Some(Box::new(GroupStartOutcome { joined, refused, ended, alone, closed })),
            held,
        },
    )
}

/// What a handle that opened new has joined is what `opened_new` says.
proof fn lemma_joins_own(
    v: HandleView,
    d: Deployment,
    device_id: u64,
    home: u64,
    sid: SessionId,
    j: IMap<CommId, CommPlace>,
)
    requires
        opened_new(v, d, device_id, home, sid, j),
    ensures
        v.joins == j && opened_new(v, d, device_id, home, sid, v.joins),
{
    reveal(opened_new);
}

/// One more joined place `i`, above all others, joins none of the places that ended before.
proof fn lemma_joined_more(joined: Seq<usize>, ended: Seq<usize>, i: usize)
    requires
        forall|m: int| 0 <= m < ended.len() ==> #[trigger] ended[m] < i,
    ensures
        forall|m: int|
            0 <= m < ended.len() && joined.push(i).contains(#[trigger] ended[m])
                ==> joined.contains(ended[m]),
{
    assert forall|m: int|
        0 <= m < ended.len() && joined.push(i).contains(
            #[trigger] ended[m],
        ) implies joined.contains(ended[m]) by {
        let q = choose|q: int| 0 <= q < joined.push(i).len() && joined.push(i)[q] == ended[m];
        assert(q < joined.len() ==> joined[q] == ended[m]);
    }
}

} // verus!
