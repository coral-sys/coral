//! **What the plan's check says of the facts after a copy to a host**: each is of a word that the
//! copy brings (`arrives`), so `lemma_arrives` gives it from the bytes that came.
use super::super::*;
use super::*;

verus! {

/// **A checked copy that is no upload states after it only facts that arrive.** `p` and `u`: the
/// unit that runs it. A copy between two devices states none.
pub proof fn lemma_host_copy_facts(d: DeploymentData, p: int, u: int)
    requires
        copies_ok(d),
        0 <= p < d.plans@.len(),
        0 <= u < d.plans@[p].units@.len(),
        d.plans@[p].units@[u].contract.0 < d.contracts@.len(),
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@.len() > 0,
        d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@[0].launches@[0].peer is Some,
        !upload_in(
            d.devices@,
            d.plans@[p].frame,
            d.contracts@[d.plans@[p].units@[u].contract.0 as int],
        ),
    ensures
        copy_form(d.contracts@[d.plans@[p].units@[u].contract.0 as int]),
        ({
            let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
            let post = k.events@[0].int_post@;
            forall|i: int|
                #![trigger post[i]]
                0 <= i < post.len() ==> arrives(f, k, post[i]) && !(post[i].den() is Stores)
        }),
{
    let (f, k) = (d.plans@[p].frame, d.contracts@[d.plans@[p].units@[u].contract.0 as int]);
    lemma_peer_copy_in(d, p, u, 0, 0);
    let post = k.events@[0].int_post@;
    assert forall|i: int| #![trigger post[i]] 0 <= i < post.len() implies arrives(f, k, post[i])
        && !(post[i].den() is Stores) by {
        assert(copies_words_to_host(d.devices@, f, k));
        assert(arrives(f, k, k.events@[0].int_post@[i]));
        assert(flat_fact(post[i], 2));
        reveal(AssertData::den);
    }
}

} // verus!
