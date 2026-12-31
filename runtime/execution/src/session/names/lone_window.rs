//! **A step that is alone in its group reads the same steps through a group's window as through the
//! window without the group** (`lemma_lone_window`).
//!
//! The graph of a model that takes images lets attention read the reader's whole group. A record
//! without image positions runs a plan whose port has only the last positions up to the batch
//! token's own. For its batch tokens the two are the same steps, since each is a group of its own.
//!
//! To be alone is more than to end the group: the last position of an image ends its group too, and
//! its window has the positions before it, which the window without the group may leave out. So the
//! step before on the groups' edge has to be of another group.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::window::lemma_ancestor_depth;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// Step `s` is a group of its own: it ends its group, and the step before it on the groups' edge is
/// of another group.
// verus-lint: allow(no-new-open-spec): two fields, which a record's check says of each row
pub open spec fn alone(d: StepGraph, s: StepId) -> bool {
    &&& s.0 < d.steps.len() && d.steps[s.0 as int].last == s
    &&& parent(d, s, d.group) matches Some(p) ==> d.steps[p.0 as int].last != s
}

/// The window `w` without the reader's group.
// verus-lint: allow(no-new-open-spec): one field changed
pub open spec fn text_window(w: DepWindow) -> DepWindow {
    DepWindow { pick: Pick::Each, ..w }
}

/// If a filter rejects the first `n` elements of a sequence and accepts the others, it keeps
/// exactly the others.
pub(super) proof fn lemma_filter_rest<T>(s: Seq<T>, keep: spec_fn(T) -> bool, n: int)
    requires
        0 <= n <= s.len(),
        forall|i: int| 0 <= i < n ==> !keep(#[trigger] s[i]),
        forall|i: int| n <= i < s.len() ==> keep(#[trigger] s[i]),
    ensures
        s.filter(keep) == s.subrange(n, s.len() as int),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let rest = s.drop_last();
        if n < s.len() {
            lemma_filter_rest(rest, keep, n);
            assert(rest.subrange(n, rest.len() as int).push(s.last()) =~= s.subrange(
                n,
                s.len() as int,
            ));
        } else {
            lemma_filter_rest(rest, keep, rest.len() as int);
            assert(rest.subrange(rest.len() as int, rest.len() as int) =~= s.subrange(
                n,
                s.len() as int,
            ));
        }
    } else {
        assert(s.filter(keep) =~= s.subrange(n, s.len() as int));
    }
}

/// No earlier step of the chain is in the group of a step that is alone.
proof fn lemma_no_other(d: StepGraph, s: StepId, n: nat)
    requires
        alone(d, s),
        1 <= n <= depth(d, s, d.group),
    ensures
        ancestor(d, s, d.group, n) matches Some(a) && a.0 < s.0 && group_end(d, a) != s,
{
    lemma_ancestor_depth(d, s, d.group, n);
    let a = ancestor(d, s, d.group, n)->Some_0;
    if group_end(d, a) == s {
        assert(group_whole(d, a) && d.steps[a.0 as int].last == s);
        reveal(group_whole);
        // The group runs from `a` to `s` without a gap, so the step before `s` is in it.
        assert(d.steps[s.0 as int].last == s && parent(d, StepId((s.0 as int) as nat), d.group)
            == Some(StepId((s.0 - 1) as nat)));
        if a.0 < s.0 - 1 {
            assert(d.steps[s.0 - 1].last == s);
        }
        assert(StepId((s.0 as int) as nat) == s);
        assert(false);
    }
}

/// **The two windows of a step that is alone have the same steps.**
pub proof fn lemma_lone_window(d: StepGraph, s: StepId, w: DepWindow)
    requires
        alone(d, s),
        w.pick is Group && w.edge == d.group && w.lo == 0 && (w.hi matches Some(h) ==> h >= 1),
    ensures
        window_steps(d, s, w) == window_steps(d, s, text_window(w)),
{
    let (e, reach) = (d.group, depth(d, s, d.group) + 1);
    let run = chain_steps(d, s, e);
    let top = window_top(d, s, text_window(w));
    let keep = taken(d, s, w);
    assert(group_end(d, s) == s);
    assert(run.len() == reach && 1 <= top <= reach);
    assert forall|i: int| 0 <= i < run.len() implies keep(#[trigger] run[i]) == (i >= reach
        - top) by {
        let n = (reach - 1 - i) as nat;
        lemma_ancestor_depth(d, s, e, n);
        assert(run[i] == ancestor(d, s, e, n).unwrap());
        if n >= 1 {
            lemma_no_other(d, s, n);
        } else {
            assert(ancestor(d, s, e, 0) == Some(s));
        }
    }
    lemma_filter_rest(run, keep, reach - top);
    assert(window_steps(d, s, w) == run.filter(keep));
    assert(run.subrange(reach - top, reach as int) =~= window_steps(d, s, text_window(w)));
}

/// The last position of a group of two is not alone: its group's window has the position before it,
/// which a window of one step without the group leaves out. So it is not enough that its group ends
/// at the step.
proof fn control_a_last_place_is_not_alone(d: StepGraph, s: StepId)
    requires
        1 <= s.0 < d.steps.len() && d.steps[s.0 as int].last == s && parent(d, s, d.group) == Some(
            StepId((s.0 - 1) as nat),
        ),
        d.steps[s.0 - 1].last == s,
    ensures
        !alone(d, s),
{
}

} // verus!
