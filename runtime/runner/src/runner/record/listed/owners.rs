//! **The device ids of a session stay under its list** (`lemma_listed_owners_same`): a call keeps
//! the sides' device ids, and every item of every listed record is on one of them, so what is said
//! of an item's device id stays true. Stated in open terms, for a reader outside the record module.
use super::*;

verus! {

/// Every item of a listed record is on a device or host that has the same id before and after a
/// call that kept them (`same_owners`); `l` is the list after the call.
pub proof fn lemma_listed_owners_same<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: (Sides<B>, Sides<B>),
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s.1, l, d),
        same_owners(s.0, s.1),
    ensures
        l.0.len() == l.2.len(),
        s.1.devices().len() == s.0.devices().len() && s.1.hosts().len() == s.0.hosts().len(),
        forall|x: int|
            0 <= x < s.0.devices().len() ==> (#[trigger] s.1.devices()[x]).view().device
                == s.0.devices()[x].view().device,
        forall|x: int|
            0 <= x < s.0.hosts().len() ==> (#[trigger] s.1.hosts()[x]).host()
                == s.0.hosts()[x].host(),
        forall|q: int, i: int|
            0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() ==> owner_id(
                s.1,
                (#[trigger] l.0[q].ws[i]).owner,
            ) == owner_id(s.0, l.0[q].ws[i].owner),
{
    let (s0, s1) = s;
    reveal(listed);
    reveal(subs_fit);
    reveal(same_handle);
    assert forall|x: int| 0 <= x < s0.devices().len() implies (
    #[trigger] s1.devices()[x]).view().device == s0.devices()[x].view().device by {
        assert(same_handle(s0.devices()[x].view(), s1.devices()[x].view()));
    }
    assert forall|q: int, i: int| 0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() implies owner_id(
        s1,
        (#[trigger] l.0[q].ws[i]).owner,
    ) == owner_id(s0, l.0[q].ws[i].owner) by {
        assert(works_fit(l.0[q].ws, k.1.len() as nat, s1));
        let w = l.0[q].ws[i];
        assert(w == l.0[q].ws[i]);
        match w.owner {
            LogOwner::Device(x) => assert(s1.devices()[x as int].view().device
                == s0.devices()[x as int].view().device),
            LogOwner::Host(x) => assert(s1.hosts()[x as int].host() == s0.hosts()[x as int].host()),
        }
    }
}

/// Record `q` of the list has the number `q`.
pub proof fn lemma_listed_number<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    s: Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
)
    requires
        listed(k, s, l, d),
    ensures
        l.0.len() == l.2.len(),
        forall|q: int|
            0 <= q < l.0.len() ==> (#[trigger] l.0[q]).k == q && l.2[q].args == frame_args(
                l.0[q].frame,
            ),
{
    reveal(listed);
    reveal(subs_fit);
    reveal(submissions_numbered);
    assert forall|q: int| 0 <= q < l.0.len() implies (#[trigger] l.0[q]).k == q && l.2[q].args
        == frame_args(l.0[q].frame) by {
        assert(l.2[q].args == frame_args(l.0[q].frame));
    }
}

} // verus!
