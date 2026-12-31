//! **A plan's units go into one list**, and the plan says the same of them wherever they are.
use super::*;

verus! {

/// A list of units that is in `a` is in every extension of `a`.
proof fn lemma_listed_more<U>(h: HostUnits<U>, a: Seq<U>, b: Seq<U>)
    requires
        h.listed_in(a),
        a.is_prefix_of(b),
    ensures
        h.listed_in(b),
{
    reveal(HostUnits::listed_in);
    assert forall|i: int| 0 <= i < h.kernel_units().len() implies b[h.first() + i]
        == #[trigger] h.kernel_units()[i] by {
        assert(b[h.first() + i] == a[h.first() + i]);
    }
}

/// The same for a plan's units.
pub(super) proof fn lemma_units_more<U>(x: PlanOpened<U>, y: PlanOpened<U>, a: Seq<U>, b: Seq<U>)
    requires
        units_listed(x, y, a),
        a.is_prefix_of(b),
    ensures
        units_listed(x, y, b),
{
    reveal(units_listed);
    assert forall|i: int| 0 <= i < x.spec_host_units().len() implies (
    #[trigger] y.spec_host_units()[i]).same(&x.spec_host_units()[i])
        && y.spec_host_units()[i].listed_in(b) by {
        lemma_listed_more(y.spec_host_units()[i], a, b);
    }
}

/// Moves one plan's units to the end of `list`, one host after another.
fn give_hosts<U>(host_units: Vec<HostUnits<U>>, list: &mut Vec<U>) -> (r: Vec<HostUnits<U>>)
    requires
        hosts_own(host_units@),
    ensures
        old(list)@.is_prefix_of(final(list)@) && r@.len() == host_units@.len(),
        forall|i: int|
            0 <= i < host_units@.len() ==> (#[trigger] r@[i]).same(&host_units@[i])
                && r@[i].listed_in(final(list)@),
{
    let ghost (hs, l0) = (host_units@, list@);
    let mut left = host_units;
    let mut out: Vec<HostUnits<U>> = Vec::with_capacity(left.len());
    while !left.is_empty()
        invariant
            hosts_own(hs),
            out@.len() + left@.len() == hs.len() && left@ == hs.skip(out@.len() as int),
            l0.is_prefix_of(list@),
            forall|i: int|
                0 <= i < out@.len() ==> (#[trigger] out@[i]).same(&hs[i]) && out@[i].listed_in(
                    list@,
                ),
        decreases left@.len(),
    {
        let ghost (n, l1, done) = (out@.len() as int, list@, out@);
        let x = left.remove(0);
        assert(x == hs[n] && x.unmoved()) by {
            reveal(hosts_own);
        }
        out.push(x.give(list));
        assert forall|i: int| 0 <= i < out@.len() implies (#[trigger] out@[i]).same(&hs[i])
            && out@[i].listed_in(list@) by {
            if i < n {
                assert(out@[i] == done[i]);
                lemma_listed_more(out@[i], l1, list@);
            }
        }
        assert(left@ =~= hs.skip(out@.len() as int));
    }
    out
}

/// Moves one plan's units to the end of `list`.
pub(super) fn give_plan<U>(x: PlanOpened<U>, list: &mut Vec<U>) -> (r: PlanOpened<U>)
    requires
        hosts_own(x.spec_host_units()),
    ensures
        old(list)@.is_prefix_of(final(list)@) && units_listed(x, r, final(list)@),
{
    let host = give_hosts(x.host, list);
    let r = PlanOpened {
        entry_facts: x.entry_facts,
        host,
        places: x.places,
        uploads: x.uploads,
        params: x.params,
        events: x.events,
        launches: x.launches,
        reads: x.reads,
        read_rows: x.read_rows,
        one_request: x.one_request,
        kind: x.kind,
        output: x.output,
        keeps: x.keeps,
        computed_value_kind: x.computed_value_kind,
        plain: x.plain,
    };
    proof {
        reveal(units_listed);
    }
    r
}

} // verus!
