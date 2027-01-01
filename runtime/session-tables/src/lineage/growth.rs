//! What linking adds to the session's request record: a line for each new step, whose input token
//! has the number format and the dimensions of the graph's input node. The submission reads from
//! these lines what a record took in.
#[cfg(verus_keep_ghost)]
use super::given::*;
#[cfg(verus_keep_ghost)]
use super::record::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
#[cfg(verus_keep_ghost)]
use super::input_edge;
use super::Lineage;
#[cfg(verus_keep_ghost)]
use super::{StepsToLink, StepSchema, StepHandle};
#[cfg(verus_keep_ghost)]
use super::seen::learned_below;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use vstd::prelude::*;

verus! {

/// A step's input token, if it holds one, has the number format and the dimensions that the schema
/// gives; and only a step that holds one was fed.
// verus-lint: allow(no-new-open-spec): two equations on a step's row, read where the session shows the rows' form
pub open spec fn in_form(x: StepLine, g: StepSchema) -> bool {
    &&& x.token matches Some(r) ==> r.codec == g.input_form.codec && r.shape == nats(
        g.input_form.shape@,
    )
    &&& x.fed ==> x.token is Some
}

/// Every line of `t` is in the session's input form (`in_form`).
#[verifier::opaque]
pub open spec fn lines_in_form(t: Seq<StepLine>, g: StepSchema) -> bool {
    forall|i: int| 0 <= i < t.len() ==> in_form(#[trigger] t[i], g)
}

/// The load step's line is in form: it holds no input token.
pub(super) proof fn lemma_first_in_form(g: StepSchema)
    ensures
        lines_in_form(first_record().steps, g),
{
    reveal(lines_in_form);
}

/// Every request of `b` is registered in `a` too, each with the same input, seed, input tokens,
/// auxiliary inputs and delivered tokens.
#[verifier::opaque]
pub open spec fn reqs_same(a: LineageLog, b: LineageLog) -> bool {
    forall|q: ReqId| #[trigger]
        b.reqs.contains_key(q) ==> a.reqs.contains_key(q) && b.reqs[q].input == a.reqs[q].input
            && b.reqs[q].resolved_seed == a.reqs[q].resolved_seed && b.reqs[q].tokens
            == a.reqs[q].tokens && b.reqs[q].aux_inputs == a.reqs[q].aux_inputs
            && b.reqs[q].delivered == a.reqs[q].delivered
}

/// The requests of `b` are those of `a`, and maybe more: each with what it asked for, its seed and,
/// once it had one, its last input step.
#[verifier::opaque]
pub open spec fn reqs_later(a: LineageLog, b: LineageLog) -> bool {
    forall|q: ReqId| #[trigger]
        a.reqs.contains_key(q) ==> b.reqs.contains_key(q) && b.reqs[q].input == a.reqs[q].input
            && b.reqs[q].resolved_seed == a.reqs[q].resolved_seed && b.reqs[q].delivered
            == a.reqs[q].delivered && (a.reqs[q].last is Some ==> b.reqs[q].last == a.reqs[q].last)
}

/// `b` is `a` with the steps of `links` linked, one link after another, and `o` names each one's
/// steps.
#[verifier::opaque]
pub open spec fn linked_in_turn(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
) -> bool {
    exists|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o)
}

/// `ls` are the states between the links: `ls[i]` has the first `i` links made.
#[verifier::opaque]
pub open spec fn linked_through(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
) -> bool {
    &&& ls.len() == links.len() + 1 && o@.len() == links.len()
    &&& ls[0] == a && ls[links.len() as int] == b
    &&& forall|i: int|
        0 <= i < links.len() ==> (#[trigger] ls[i]).inv() && ls[i + 1].linked(
            ls[i],
            links[i],
            o@[i],
        )
}

/// No link is made yet.
pub proof fn lemma_linked_none(a: Lineage, links: Seq<StepsToLink>, o: Ragged<StepHandle>)
    requires
        o@.len() == 0,
    ensures
        linked_in_turn(a, links.take(0), a, o),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    assert(linked_through(seq![a], a, links.take(0), a, o));
}

/// One more link is made: `p` is `o` with the names `t` of the next link's steps.
pub proof fn lemma_linked_more(
    a: Lineage,
    links: Seq<StepsToLink>,
    m: Lineage,
    b: Lineage,
    o: Ragged<StepHandle>,
    t: Seq<StepHandle>,
    p: Ragged<StepHandle>,
)
    requires
        m.inv(),
        o@.len() < links.len(),
        p@ == o@.push(t),
        linked_in_turn(a, links.take(o@.len() as int), m, o),
        b.linked(m, links[o@.len() as int], t),
    ensures
        linked_in_turn(a, links.take(o@.len() as int + 1), b, p),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let n = o@.len() as int;
    let old = links.take(n);
    let now = links.take(n + 1);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, old, m, o);
    let ls2 = ls.push(b);
    assert forall|i: int| 0 <= i < now.len() implies (#[trigger] ls2[i]).inv() && ls2[i + 1].linked(
        ls2[i],
        now[i],
        p@[i],
    ) by {
        assert(ls2[i] == ls[i]);
        assert(now[i] == links[i]);
        if i < n {
            assert(old[i] == links[i] && p@[i] == o@[i] && ls2[i + 1] == ls[i + 1]);
        }
    }
    assert(linked_through(ls2, a, now, b, p));
}

/// The links up to the `n`-th teach no step its token, and only add lines.
proof fn lemma_links_teach_none(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    n: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= n <= links.len(),
    ensures
        ls[n].learned() == a.learned() && ls[n].schema() == a.schema(),
        a.known_requests().steps.is_prefix_of(ls[n].known_requests().steps),
    decreases n,
{
    hide(Lineage::linked);
    hide(Lineage::inv);
    hide(Lineage::learned);
    hide(Lineage::known_requests);
    hide(Lineage::schema);
    reveal(linked_through);
    if n > 0 {
        let k = n - 1;
        lemma_links_teach_none(ls, a, links, b, o, k);
        assert(ls[k].inv() && ls[k + 1].linked(ls[k], links[k], o@[k]));
        Lineage::lemma_linked_grows(ls[k], ls[n], links[k], o@[k]);
        Lineage::lemma_linked_lines(ls[k], ls[n], links[k], o@[k]);
        lemma_prefix_trans(
            a.known_requests().steps,
            ls[k].known_requests().steps,
            ls[n].known_requests().steps,
        );
    }
}

/// **Linking teaches no step its token**: the steps that learned one are the same, and each line
/// that the host had is as it was.
pub proof fn lemma_linking_teaches_none(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
)
    requires
        linked_in_turn(a, links, b, o),
    ensures
        b.learned() == a.learned() && b.schema() == a.schema(),
        a.known_requests().steps.is_prefix_of(b.known_requests().steps),
{
    reveal(linked_in_turn);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    lemma_links_teach_none(ls, a, links, b, o, links.len() as int);
    reveal(linked_through);
}

/// What the links leave as it was: the graph, every step before them with what it took in, the
/// requests, and the values that the units hold.
pub proof fn lemma_linked_in_turn(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
)
    requires
        linked_in_turn(a, links, b, o),
    ensures
        b.schema() == a.schema() && b.name() == a.name() && b.step_in_unit() == a.step_in_unit(),
        a.step_graph().steps.is_prefix_of(b.step_graph().steps),
        a.requests().steps.is_prefix_of(b.requests().steps),
        reqs_same(a.requests(), b.requests()),
        reqs_later(a.requests(), b.requests()),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    lemma_links_later(ls, a, links, b, o, 0, links.len() as int);
}

/// What one link leaves as it was.
proof fn lemma_link_later(m: Lineage, c: Lineage, l: StepsToLink, o: Seq<StepHandle>)
    requires
        m.inv(),
        c.linked(m, l, o),
    ensures
        c.schema() == m.schema() && c.name() == m.name() && c.step_in_unit() == m.step_in_unit(),
        m.step_graph().steps.is_prefix_of(c.step_graph().steps),
        m.requests().steps.is_prefix_of(c.requests().steps),
        reqs_same(m.requests(), c.requests()),
        reqs_later(m.requests(), c.requests()),
{
    reveal(reqs_same);
    reveal(reqs_later);
    Lineage::lemma_linked_grows(m, c, l, o);
    Lineage::lemma_linked_lines(m, c, l, o);
    let e = input_edge(m.schema())->0;
    lemma_push_all_lines(m.known_requests(), m.step_graph_after(l), e, m.news(l));
    assert forall|q: ReqId| #[trigger]
        m.requests().reqs.contains_key(q)
            && m.requests().reqs[q].last is Some implies c.requests().reqs[q].last
        == m.requests().reqs[q].last by {
        lemma_push_all_req(m.known_requests(), m.step_graph_after(l), e, m.news(l), q);
    }
}

/// **What later links leave as it was**: what the links after the `i`-th leave of the state that it
/// gave. A request's last input step stays too, once it has one.
pub proof fn lemma_links_later(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    n: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= i <= n <= links.len(),
    ensures
        ls[n].schema() == ls[i].schema() && ls[n].name() == ls[i].name() && ls[n].step_in_unit()
            == ls[i].step_in_unit(),
        ls[i].step_graph().steps.is_prefix_of(ls[n].step_graph().steps),
        ls[i].requests().steps.is_prefix_of(ls[n].requests().steps),
        reqs_same(ls[i].requests(), ls[n].requests()),
        reqs_later(ls[i].requests(), ls[n].requests()),
    decreases n - i,
{
    hide(Lineage::linked);
    hide(Lineage::inv);
    hide(Lineage::step_graph);
    hide(Lineage::requests);
    hide(Lineage::schema);
    hide(Lineage::name);
    if n == i {
        lemma_reqs_trans(ls[i].requests(), ls[i].requests(), ls[i].requests());
    } else {
        let k = n - 1;
        lemma_links_later(ls, a, links, b, o, i, k);
        assert(ls[k].inv() && ls[k + 1].linked(ls[k], links[k], o@[k])) by {
            reveal(linked_through);
        }
        lemma_link_later(ls[k], ls[n], links[k], o@[k]);
        lemma_prefix_trans(
            ls[i].step_graph().steps,
            ls[k].step_graph().steps,
            ls[n].step_graph().steps,
        );
        lemma_prefix_trans(ls[i].requests().steps, ls[k].requests().steps, ls[n].requests().steps);
        lemma_reqs_trans(ls[i].requests(), ls[k].requests(), ls[n].requests());
    }
}

/// `reqs_same` and `reqs_later` hold for a record and itself, and carry over two changes.
proof fn lemma_reqs_trans(a: LineageLog, b: LineageLog, c: LineageLog)
    ensures
        reqs_same(a, a) && reqs_later(a, a),
        reqs_same(a, b) && reqs_same(b, c) ==> reqs_same(a, c),
        reqs_later(a, b) && reqs_later(b, c) ==> reqs_later(a, c),
{
    reveal(reqs_same);
    reveal(reqs_later);
}

/// A beginning of a beginning is a beginning.
pub proof fn lemma_prefix_trans<A>(a: Seq<A>, b: Seq<A>, c: Seq<A>)
    requires
        a.is_prefix_of(b) && b.is_prefix_of(c),
    ensures
        a.is_prefix_of(c),
{
    assert forall|i: int| 0 <= i < a.len() implies #[trigger] a[i] == c.subrange(
        0,
        a.len() as int,
    )[i] by {
        assert(a[i] == b.subrange(0, a.len() as int)[i] && b[i] == c.subrange(
            0,
            b.len() as int,
        )[i]);
    }
    assert(a =~= c.subrange(0, a.len() as int));
}

impl Lineage {
    /// There is one line a step, every line is in the graph's format, and the lines mark the steps
    /// right.
    pub proof fn lemma_lines(&self)
        requires
            self.inv(),
        ensures
            self.requests().steps.len() == self.step_graph().steps.len(),
            lines_in_form(self.requests().steps, self.schema()),
            step_owners_ok(self.requests(), self.step_graph(), input_edge(self.schema())->0),
    {
        self.lemma_known_lines();
        self.lemma_given();
        self.lemma_given_marks();
    }

    /// Each step that learned its token is a step of the run, and has a line.
    pub proof fn lemma_learned_have_lines(&self)
        requires
            self.inv(),
        ensures
            self.known_requests().steps.len() == self.step_graph().steps.len(),
            forall|x: StepId| #[trigger]
                self.learned().contains(x) ==> x.0 < self.step_graph().steps.len(),
    {
        self.lemma_known_lines();
        reveal(learned_below);
    }

    /// The lines of what the host knows are in the graph's format too, and that record is right for
    /// the run's graph with the tokens that chains took in.
    pub(super) proof fn lemma_known_lines(&self)
        requires
            self.inv(),
        ensures
            self.known_requests().steps.len() == self.step_graph().steps.len(),
            lines_in_form(self.known_requests().steps, self.schema()),
            requests_ok(self.known_requests(), self.step_graph(), input_edge(self.schema())->0),
    {
        reveal(record_ok);
        lemma_ok_len(self.known_requests(), self.step_graph(), input_edge(self.schema())->0);
    }

    /// The lines after a link are the ones before, and those of its steps, in the graph's format.
    pub(super) proof fn lemma_lines_after(&self, l: StepsToLink)
        requires
            lines_in_form(self.known_requests().steps, self.schema()),
        ensures
            self.known_requests().steps.is_prefix_of(self.record_after(l).steps),
            lines_in_form(self.record_after(l).steps, self.schema()),
    {
        reveal(lines_in_form);
        let t = self.known_requests();
        let news = self.news(l);
        let t2 = self.record_after(l);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(self.schema())->0, news);
        assert(t.steps =~= t2.steps.subrange(0, t.steps.len() as int));
        assert forall|i: int| 0 <= i < t2.steps.len() implies in_form(
            #[trigger] t2.steps[i],
            self.schema(),
        ) by {
            if i < t.steps.len() {
                assert(t2.steps[i] == t.steps[i]);
            } else {
                let j = i - t.steps.len();
                assert(t2.steps[t.steps.len() + j].token == news[j].token);
                assert(news[j] == self.new_line(l, j));
            }
        }
    }

    /// Linking keeps every line.
    pub(crate) proof fn lemma_linked_lines(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
    )
        requires
            old.inv(),
            new.linked(old, l, o),
        ensures
            old.requests().steps.is_prefix_of(new.requests().steps),
            old.known_requests().steps.is_prefix_of(new.known_requests().steps),
    {
        old.lemma_lines_after(l);
        old.lemma_given_after(l);
    }
}

} // verus!
