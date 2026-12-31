//! The entry of a new live step, made from what its link takes in, and the lemmas that keep each
//! live step's request input ([`inputs_ok`]) when slots change.
use super::{
    leaf_bytes, new_live_step, FedToken, Form, History, Lineage, StepsToLink, UnplacedLiveStep,
    Numbers, LinkInputs, TakenIn, INLINE_EDGES,
};
use coral_spec::serving::request::ReqId;
use vstd::slice::slice_subrange;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::*;

verus! {

impl Lineage {
    /// The entry of new step `pos`, with its number and its parents' numbers when they are known.
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    pub(super) fn build_live_step(&self, l: &StepsToLink, pos: usize) -> (r: UnplacedLiveStep)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            pos < new_steps(self.schema(), *l),
        ensures
            r.right(self.slots.form()),
            self.made_live_step(*l, pos as int, r.step@),
    {
        let form = self.slots.read_layout();
        let taken = self.parts(l, pos);
        let kind = self.kind_at(l, pos, taken.done);
        let len = self.chain_len_at(l, pos);
        let numbers = match self.number_at(pos) {
            Some(number) => Some(self.numbers(l, pos, number, &form)),
            None => None,
        };
        let ghost f = self.fact_after(*l, pos as int);
        new_live_step(&form, taken, kind, len, numbers, Ghost((f.step->0, f.input, f.chain)))
    }

    /// The numbers of new step `pos` and its parents, one per edge.
    fn numbers(&self, l: &StepsToLink, pos: usize, number: usize, form: &Form) -> (r: Numbers)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            pos < new_steps(self.schema(), *l),
            number == self.step_graph().steps.len() + pos,
            *form == self.slots.form(),
        ensures
            r.number == number && r.right(*form),
            parents_known(
                self.step_graph_after(*l),
                self.schema(),
                StepId(number as nat),
                r.parent_numbers@,
            ),
    {
        let ghost mut parent_numbers: Seq<Option<usize>> = Seq::empty();
        // Its own number means that there is no parent: a parent's number is always lower.
        let mut inline_parents = [number;INLINE_EDGES];
        let mut spilled_parents: Vec<Option<usize>> = Vec::new();
        let n = l.parents.len();
        let mut e: usize = 0;
        while e < n
            invariant
                self.inv(),
                self.live_ok(*l),
                shape_ok(self.schema(), *l),
                pos < new_steps(self.schema(), *l),
                number == self.step_graph().steps.len() + pos,
                *form == self.slots.form(),
                form.edges == n && (!form.wide ==> n <= INLINE_EDGES),
                n == l.parents@.len() == self.schema().edges@.len(),
                e <= n && parent_numbers.len() == e,
                forall|x: int|
                    0 <= x < e ==> #[trigger] num_is(
                        parent_numbers[x],
                        parent(
                            self.step_graph_after(*l),
                            StepId(number as nat),
                            edge(self.schema(), x),
                        ),
                    ),
                if form.wide {
                    spilled_parents@ == parent_numbers
                } else {
                    forall|x: int|
                        0 <= x < INLINE_EDGES ==> (#[trigger] inline_parents@[x] < number ==> x < e)
                            && (x < e ==> parent_numbers[x] == (if inline_parents@[x] < number {
                            Some(inline_parents@[x])
                        } else {
                            None
                        }))
                },
            decreases n - e,
        {
            let v = self.new_parent(l, pos, number, e);
            let ghost before = parent_numbers;
            proof {
                parent_numbers = parent_numbers.push(v);
            }
            if form.wide {
                spilled_parents.push(v);
            } else if let Some(p) = v {
                inline_parents[e] = p;
            }
            proof {
                assert forall|x: int| 0 <= x < e + 1 implies #[trigger] num_is(
                    parent_numbers[x],
                    parent(
                        self.step_graph_after(*l),
                        StepId(number as nat),
                        edge(self.schema(), x),
                    ),
                ) by {
                    if x < e {
                        assert(parent_numbers[x] == before[x]);
                    }
                }
            }
            e += 1;
        }
        Numbers { number, inline_parents, spilled_parents, parent_numbers: Ghost(parent_numbers) }
    }

    /// The number of new step `pos`'s parent on edge `k`: the step before it in the link, or the
    /// link's own parent there.
    fn new_parent(&self, l: &StepsToLink, pos: usize, number: usize, k: usize) -> (p: Option<usize>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            pos < new_steps(self.schema(), *l),
            number == self.step_graph().steps.len() + pos,
            k < l.parents@.len(),
        ensures
            num_is(
                p,
                parent(
                    self.step_graph_after(*l),
                    StepId(number as nat),
                    edge(self.schema(), k as int),
                ),
            ),
            p matches Some(x) ==> x < number,
    {
        proof {
            self.lemma_new_parent_at(*l, pos as int, k as int);
        }
        if pos > 0 && self.schema.edges[k].chains {
            return Some(number - 1);
        }
        proof {
            assert(self.fact(l.parent(k as int)) is Some);
            assert(self.slots@[l.parent(k as int).slot as int].step is Some);
        }
        let ghost from = self.slots@[l.parent(k as int).slot as int].step->0;
        match self.find(l.parents[k].1[0]) {
            Some(line) => {
                proof {
                    assert(self.live_step_ok(from));
                    assert(self.fact_of(l.parent(k as int)).step == from.step);
                }
                if line.is_root() {
                    None
                } else {
                    line.step()
                }
            },
            None => vstd::pervasive::unreached(),
        }
    }

    /// What new step `pos` of `l` takes in: its request, the tokens of its chain, whether the chain
    /// took in all of the input, its fed token, and how many of the input's tokens the chain took
    /// in, if it took in nothing else.
    fn parts<'t>(&'t self, l: &StepsToLink<'t>, pos: usize) -> (r: TakenIn<'t>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            pos < new_steps(self.schema(), *l),
        ensures
            self.took_parts(*l, pos as int, r),
    {
        match &l.take {
            LinkInputs::Input { .. } => self.input_parts(l, pos),
            LinkInputs::Fed { .. } => self.fed_parts(l, pos),
            LinkInputs::Delivered { .. } => self.delivered_parts(l, pos),
            LinkInputs::Parent => {
                let ip: usize = self.schema.input;
                proof {
                    assert(self.fact(l.parent(ip as int)) is Some);
                    assert(self.slots@[l.parent(ip as int).slot as int].step is Some);
                }
                match self.find(l.parents[ip].1[0]) {
                    Some(line) => {
                        proof {
                            assert(self.live_step_ok(
                                self.slots@[l.parent(ip as int).slot as int].step->0,
                            ));
                            lemma_inputs_at(
                                self.slots@,
                                self.inputs@,
                                self.next_req,
                                self.schema.input_form.width,
                                l.parent(ip as int).slot as int,
                            );
                        }
                        TakenIn {
                            req: ReqId(line.req),
                            token_ids: None,
                            done: true,
                            fed: None,
                            input_rows: None,
                            owes: false,
                        }
                    },
                    None => vstd::pervasive::unreached(),
                }
            },
        }
    }

    /// The parts agree with the facts that new step `pos` of `l` gets.
    spec fn took_parts(&self, l: StepsToLink, pos: int, t: TakenIn<'_>) -> bool {
        let f = self.fact_after(l, pos);
        &&& t.req == f.req && t.done == f.input_done && t.owes == f.owes
        &&& match t.token_ids {
            Some(h) => h.wf() && f.token_ids == Some(h.seq()),
            None => f.token_ids is None,
        }
        &&& match t.fed {
            Some(b) => f.fed == Some(b@) && b@.len() == self.width(),
            None => f.fed is None,
        }
        &&& self.inputs@.contains_key(t.req) && self.inputs@[t.req] == f.input && f.input.len()
            % self.width() == 0
        &&& t.input_rows matches Some(n) ==> f.token_ids == Some(
            f.input.subrange(0, n * self.width()),
        )
    }

    /// [`Lineage::parts`] of an input link: no fed token.
    fn input_parts<'t>(&'t self, l: &StepsToLink<'t>, pos: usize) -> (r: TakenIn<'t>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            pos < new_steps(self.schema(), *l),
            l.take is Input,
        ensures
            self.took_parts(*l, pos as int, r),
    {
        let (root, lo, hi) = match &l.take {
            LinkInputs::Input { root, lo, hi } => (root, lo, hi),
            _ => vstd::pervasive::unreached(),
        };
        let w = self.schema.input_form.width;
        proof {
            assert(self.fact(**root) is Some);
            assert(self.slots@[root.slot as int].step is Some);
            assert(self.live_step_ok(self.slots@[root.slot as int].step->0));
        }
        let Some(line) = self.find(root) else { return vstd::pervasive::unreached() };
        let Some(token_ids) = self.slots.root(root.slot) else { return vstd::pervasive::unreached()
        };
        let live_steps_in = *lo as usize + pos + 1;
        proof {
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                root.slot as int,
            );
            assert(self.fact_of(**root).input == token_ids@);
            assert(*hi * w <= token_ids@.len());
            assert(live_steps_in <= *hi);
            vstd::arithmetic::mul::lemma_mul_inequality(live_steps_in as int, *hi as int, w as int);
        }
        let total = token_ids.len();
        assert(live_steps_in * w <= total);
        let end = live_steps_in * w;
        TakenIn {
            req: ReqId(line.req),
            token_ids: Some(History::first(token_ids, end)),
            done: end == token_ids.len(),
            fed: None,
            input_rows: Some(live_steps_in),
            owes: line.owes,
        }
    }

    /// [`Lineage::parts`] of a fed link.
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    fn fed_parts<'t>(&'t self, l: &StepsToLink<'t>, pos: usize) -> (r: TakenIn<'t>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            pos < new_steps(self.schema(), *l),
            l.take is Fed,
        ensures
            self.took_parts(*l, pos as int, r),
    {
        let (rows, token_id) = match &l.take {
            LinkInputs::Fed { token_count: rows, token_id } => (rows, token_id),
            _ => vstd::pervasive::unreached(),
        };
        let bytes = leaf_bytes(self.schema.filler_bytes(), token_id);
        let w = self.schema.input_form.width;
        let ip: usize = self.schema.input;
        proof {
            assert(pos < *rows);
            assert(self.fact(l.parent(ip as int)) is Some);
            assert(self.slots@[l.parent(ip as int).slot as int].step is Some);
        }
        match self.find(l.parents[ip].1[0]) {
            Some(line) => {
                proof {
                    assert(self.live_step_ok(self.slots@[l.parent(ip as int).slot as int].step->0));
                    lemma_inputs_at(
                        self.slots@,
                        self.inputs@,
                        self.next_req,
                        self.schema.input_form.width,
                        l.parent(ip as int).slot as int,
                    );
                    assert(bytes@.len() == *rows * w);
                    vstd::arithmetic::mul::lemma_mul_inequality(
                        pos as int + 1,
                        *rows as int,
                        w as int,
                    );
                }
                let total = bytes.len();
                assert((pos + 1) * w <= total);
                let end = (pos + 1) * w;
                // The host does not know a token that only the GPU has: neither it nor what follows
                // it can be a prefix that another request shares.
                let token_ids = match (self.slots.token_ids(l.parents[ip].1[0].slot), token_id) {
                    (Some(h), FedToken::Known(_)) => Some(h.then(slice_subrange(bytes, 0, end))),
                    _ => None,
                };
                assert(pos * w + w == end) by {
                    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                        w as int,
                        pos as int,
                        1,
                    );
                }
                TakenIn {
                    req: ReqId(line.req),
                    token_ids,
                    done: true,
                    fed: Some(slice_subrange(bytes, pos * w, end)),
                    input_rows: None,
                    owes: false,
                }
            },
            None => vstd::pervasive::unreached(),
        }
    }

    /// [`Lineage::parts`] of a link that takes in tokens delivered before: they are the root's, and
    /// after the last of them the run owes no more.
    #[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
    fn delivered_parts<'t>(&'t self, l: &StepsToLink<'t>, pos: usize) -> (r: TakenIn<'t>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            self.inputs_continue_request(*l),
            pos < new_steps(self.schema(), *l),
            l.take is Delivered,
        ensures
            self.took_parts(*l, pos as int, r),
    {
        let (root, lo, hi) = match &l.take {
            LinkInputs::Delivered { root, lo, hi } => (root, lo, hi),
            _ => vstd::pervasive::unreached(),
        };
        let w = self.schema.input_form.width;
        let ip: usize = self.schema.input;
        proof {
            assert(self.fact(**root) is Some && self.fact(l.parent(ip as int)) is Some);
            assert(self.slots@[l.parent(ip as int).slot as int].step is Some);
            self.lemma_delivered_tokens(*l, pos as int);
        }
        let Some(delivered) = self.delivered_tokens(root) else {
            proof {
                // The link takes in at least one delivered token, so there are some.
                vstd::arithmetic::mul::lemma_mul_inequality(1, *hi as int, w as int);
            }
            return vstd::pervasive::unreached();
        };
        let from = l.parents[ip].1[0];
        let Some(line) = self.find(from) else { return vstd::pervasive::unreached() };
        proof {
            assert(self.live_step_ok(self.slots@[from.slot as int].step->0));
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                from.slot as int,
            );
        }
        let total = delivered.len();
        let (first, at) = (*lo as usize, *lo as usize + pos);
        assert(first * w <= at * w <= (at + 1) * w <= total);
        let end = (at + 1) * w;
        let token_ids = match self.slots.token_ids(from.slot) {
            Some(h) => Some(h.then(slice_subrange(delivered, first * w, end))),
            None => None,
        };
        TakenIn {
            req: ReqId(line.req),
            token_ids,
            done: true,
            fed: Some(slice_subrange(delivered, at * w, end)),
            input_rows: None,
            owes: end != total,
        }
    }
}

/// What [`inputs_ok`] says of one slot.
pub(super) proof fn lemma_inputs_at(
    slots: Seq<Slot>,
    inputs: Map<ReqId, Seq<u8>>,
    next_req: u64,
    width: usize,
    k: int,
)
    requires
        inputs_ok(slots, inputs, next_req, width),
        0 <= k < slots.len(),
    ensures
        slots[k].step matches Some(r) ==> input_ok(r, inputs, width),
{
    reveal(inputs_ok);
}

/// A slot that is emptied, or set to an entry that is [`input_ok`], keeps [`inputs_ok`].
pub(super) proof fn lemma_inputs_set(
    slots: Seq<Slot>,
    inputs: Map<ReqId, Seq<u8>>,
    next_req: u64,
    width: usize,
    k: int,
    s: Slot,
)
    requires
        inputs_ok(slots, inputs, next_req, width),
        0 <= k <= slots.len(),
        s.step matches Some(r) ==> input_ok(r, inputs, width),
    ensures
        k < slots.len() ==> inputs_ok(slots.update(k, s), inputs, next_req, width),
        k == slots.len() ==> inputs_ok(slots.push(s), inputs, next_req, width),
{
    reveal(inputs_ok);
    if k < slots.len() {
        let s2 = slots.update(k, s);
        assert forall|i: int| 0 <= i < s2.len() implies ((#[trigger] s2[i]).step matches Some(r)
            ==> input_ok(r, inputs, width)) by {
            if i != k {
                assert(s2[i] == slots[i]);
            }
        }
    } else {
        let s2 = slots.push(s);
        assert forall|i: int| 0 <= i < s2.len() implies ((#[trigger] s2[i]).step matches Some(r)
            ==> input_ok(r, inputs, width)) by {
            if i < slots.len() {
                assert(s2[i] == slots[i]);
            }
        }
    }
}

/// Registering a request with an id at or above the next one keeps [`inputs_ok`].
pub(super) proof fn lemma_inputs_register(
    slots: Seq<Slot>,
    inputs: Map<ReqId, Seq<u8>>,
    next_req: u64,
    width: usize,
    q: ReqId,
    input: Seq<u8>,
)
    requires
        inputs_ok(slots, inputs, next_req, width),
        next_req <= q.0 < u64::MAX,
    ensures
        inputs_ok(slots, inputs.insert(q, input), (q.0 + 1) as u64, width),
        !inputs.contains_key(q),
{
    reveal(inputs_ok);
    let i2 = inputs.insert(q, input);
    assert forall|k: int| 0 <= k < slots.len() implies ((#[trigger] slots[k]).step matches Some(r)
        ==> input_ok(r, i2, width)) by {
        if let Some(r) = slots[k].step {
            assert(input_ok(r, inputs, width));
            assert(r.req != q);
        }
    }
}

/// No live step names a request whose id is at or above the next one.
pub(super) proof fn lemma_inputs_fresh(
    slots: Seq<Slot>,
    inputs: Map<ReqId, Seq<u8>>,
    next_req: u64,
    width: usize,
    q: ReqId,
)
    requires
        inputs_ok(slots, inputs, next_req, width),
        next_req <= q.0,
    ensures
        forall|k: int|
            0 <= k < slots.len() ==> ((#[trigger] slots[k]).step matches Some(r) ==> r.req != q),
{
    reveal(inputs_ok);
    assert forall|k: int| 0 <= k < slots.len() implies ((#[trigger] slots[k]).step matches Some(r)
        ==> r.req != q) by {
        if let Some(r) = slots[k].step {
            assert(input_ok(r, inputs, width));
        }
    }
}

} // verus!
