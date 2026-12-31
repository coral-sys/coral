//! The run-time test of a link: what plain Rust asked for, against the live steps.
use super::*;

verus! {

impl Lineage {
    /// `t` names a live step. The session number only tells a mix-up of sessions from an old token.
    pub fn check_live(&self, t: &StepHandle) -> (r: Result<(), CallRefusal>)
        ensures
            r is Ok ==> self.fact(*t) is Some,
            r matches Err(why) ==> !(why is Faulted),
    {
        if t.session != self.number {
            Err(CallRefusal::OtherSession)
        } else if self.is_live(t) {
            Ok(())
        } else {
            Err(CallRefusal::NotLive)
        }
    }

    /// Every step `l` names is live.
    fn check_steps(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> self.live_ok(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        let mut k: usize = 0;
        while k < l.parents.len()
            invariant
                k <= l.parents@.len(),
                shape_ok(self.schema(), *l),
                forall|x: int| 0 <= x < k ==> self.fact(#[trigger] l.parent(x)) is Some,
            decreases l.parents@.len() - k,
        {
            self.check_live(l.parents[k].1[0])?;
            k += 1;
        }
        match &l.take {
            LinkInputs::Input { root, lo: _, hi: _ } => self.check_live(root),
            LinkInputs::Delivered { root, lo: _, hi: _ } => self.check_live(root),
            _ => Ok(()),
        }
    }

    /// The delivered tokens `lo..hi` of `root` stand at their places (`delivered_tokens_next`).
    fn check_plan_stores(&self, l: &StepsToLink, root: &StepHandle, lo: u32, hi: u32) -> (r: Result<
        (),
        CallRefusal,
    >)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            l.take == (LinkInputs::Delivered { root, lo, hi }),
        ensures
            r is Ok ==> self.delivered_tokens_next(*l, *root, lo as int, hi as int)
                && self.schema().rule.fed && self.after_input(*l) && (
            !self.schema().edges@[self.schema().input as int].chains ==> hi - lo == 1),
            r matches Err(why) ==> !(why is Faulted),
    {
        if !self.schema.rule.fed {
            return Err(CallRefusal::Unsupported);
        }
        self.check_after_input(l)?;
        if !self.schema.edges[self.schema.input].chains && hi - lo != 1 {
            return Err(CallRefusal::BadBinding);
        }
        let (w, p) = (self.schema.input_form.width, l.parents[self.schema.input].1[0]);
        let (Some(delivered), Some(input), Some(a), Some(b), Some(before)) = (
            self.delivered_tokens(root),
            self.input_token_ids(root),
            self.request(root),
            self.request(p),
            self.position(p),
        ) else {
            return Err(CallRefusal::BadBinding);
        };
        if a.0 != b.0 || !self.owes(p) {
            return Err(CallRefusal::BadBinding);
        }
        let (Some(at), Some(end), Some(place)) = (
            (lo as usize).checked_mul(w),
            (hi as usize).checked_mul(w),
            before.checked_add(1),
        ) else {
            return Err(CallRefusal::OutOfRange);
        };
        let (Some(taken), Some(due)) = (place.checked_mul(w), input.len().checked_add(at)) else {
            return Err(CallRefusal::OutOfRange);
        };
        if end > delivered.len() || taken != due {
            return Err(CallRefusal::OutOfRange);
        }
        if !self.schema.plain_input_token(delivered) {
            return Err(CallRefusal::BadBinding);
        }
        Ok(())
    }

    /// The step that `l` goes on from has taken in all that was delivered to its client before
    /// (`parent_owes_none`).
    fn check_owes_none(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            l.parents@.len() > 0,
        ensures
            r is Ok ==> self.parent_owes_none(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        if self.owes(l.parents[self.schema.input].1[0]) {
            Err(CallRefusal::BadBinding)
        } else {
            Ok(())
        }
    }

    /// `l` fits the graph.
    fn check_shape(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        ensures
            r is Ok ==> shape_ok(self.schema(), *l),
            r matches Err(why) ==> !(why is Faulted),
    {
        if l.parents.len() != self.schema.edges.len() {
            return Err(CallRefusal::BadBinding);
        }
        let mut k: usize = 0;
        while k < l.parents.len()
            invariant
                k <= l.parents@.len() == self.schema.edges@.len(),
                forall|x: int|
                    0 <= x < k ==> (#[trigger] l.parents@[x]).0 == self.schema.edges@[x].id
                        && l.parents@[x].1@.len() == 1,
            decreases l.parents@.len() - k,
        {
            if l.parents[k].0 != self.schema.edges[k].id {
                return Err(CallRefusal::BadBinding);
            }
            if l.parents[k].1.len() != 1 {
                return Err(CallRefusal::Unsupported);
            }
            k += 1;
        }
        let n: usize = match &l.take {
            LinkInputs::Input { lo, hi, .. } => {
                if *lo >= *hi {
                    return Err(CallRefusal::OutOfRange);
                }
                (*hi - *lo) as usize
            },
            LinkInputs::Delivered { lo, hi, .. } => {
                if *lo >= *hi {
                    return Err(CallRefusal::OutOfRange);
                }
                (*hi - *lo) as usize
            },
            LinkInputs::Fed { token_count: rows, .. } => {
                if *rows == 0 {
                    return Err(CallRefusal::BadBinding);
                }
                *rows as usize
            },
            LinkInputs::Parent => 1,
        };
        let mut i: usize = 0;
        while i < l.marks.len()
            invariant
                i <= l.marks@.len(),
                n == new_steps(self.schema(), *l),
                n > 0,
                forall|x: int|
                    0 <= x < i ==> #[trigger] l.marks@[x] + 1 < n && (x > 0 ==> l.marks@[x - 1]
                        < l.marks@[x]),
            decreases l.marks@.len() - i,
        {
            if l.marks[i] as usize >= n - 1 || (i > 0 && l.marks[i - 1] >= l.marks[i]) {
                return Err(CallRefusal::BadBinding);
            }
            i += 1;
        }
        Ok(())
    }

    /// The input tokens `l` takes in continue its chain, compared token by token.
    fn check_input(&self, l: &StepsToLink, root: &StepHandle, lo: u32, hi: u32) -> (r: Result<
        (),
        CallRefusal,
    >)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            l.take == (LinkInputs::Input { root, lo, hi }),
            lo < hi,
        ensures
            r is Ok ==> self.inputs_continue_request(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        let Some(token_ids) = self.input_token_ids(root) else {
            return Err(CallRefusal::BadBinding);
        };
        let w = self.step_input_bytes();
        let Some(top) = (hi as usize).checked_mul(w) else {
            return Err(CallRefusal::OutOfRange);
        };
        if top > token_ids.len() {
            return Err(CallRefusal::OutOfRange);
        }
        proof {
            vstd::arithmetic::mul::lemma_mul_inequality(lo as int, hi as int, w as int);
        }
        let from = lo as usize * w;
        if l.parents.is_empty() && lo > 0 {
            return Err(CallRefusal::TokensDiffer);
        }
        let ip: usize = self.schema.input;
        // On an input edge that does not chain, every new step would follow the same parent, so a
        // link takes one token.
        if !self.schema.edges[ip].chains && hi - lo != 1 {
            return Err(CallRefusal::BadBinding);
        }
        // A request's last input token is linked once: the step that takes it in is its last input
        // step, and the steps after it follow that one. To recompute a request after its prompt
        // this rule would have to change: the record's `last` would move to the new step. `link`
        // uses up the input token whether or not the record is submitted, so its caller links only
        // what it will submit: every check that can refuse a record comes before the links.

        if top == token_ids.len() {
            proof {
                assert(self.slots@[root.slot as int].step is Some);
                assert(self.live_step_ok(self.slots@[root.slot as int].step->0));
                lemma_ends_at(
                    self.slots@,
                    self.input_complete@,
                    self.known_requests@,
                    root.slot as int,
                );
            }
            if self.input_complete[root.slot] {
                return Err(CallRefusal::InputAlreadyComplete);
            }
        }
        let Some(req) = self.request(root) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            assert(self.slots@[root.slot as int].step is Some);
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                root.slot as int,
            );
        }
        self.parents_token_ids(l, token_ids, from, &req, lo as usize, w)?;
        self.check_values(l)
    }

    /// Every parent of `l` has tokens that begin `token_ids` (the input of request `req`) within
    /// its first `from` bytes, `lo` input tokens of `w` bytes; the parent on the input edge has
    /// exactly those `from` bytes.
    fn parents_token_ids(
        &self,
        l: &StepsToLink,
        token_ids: &[u8],
        from: usize,
        req: &ReqId,
        lo: usize,
        w: usize,
    ) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            shape_ok(self.schema(), *l),
            from == lo * w,
            from <= token_ids@.len(),
            self.width() == w as nat,
            self.inputs@.contains_key(*req) && self.inputs@[*req] == token_ids@,
        ensures
            r is Ok ==> (forall|x: int|
                0 <= x < l.parents@.len() ==> began_with(
                    token_ids@,
                    from as int,
                    self.fact_of(#[trigger] l.parent(x)),
                )),
            r is Ok ==> (l.parents@.len() > self.input_parent_index(*l) ==> self.fact_of(
                l.parent(self.input_parent_index(*l)),
            ).token_ids == Some(token_ids@.subrange(0, from as int))),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ip: usize = self.schema.input;
        let mut k: usize = 0;
        while k < l.parents.len()
            invariant
                self.inv(),
                k <= l.parents@.len(),
                from == lo * w,
                from <= token_ids@.len(),
                self.width() == w as nat,
                shape_ok(self.schema(), *l),
                ip as int == self.input_parent_index(*l),
                k > ip ==> self.fact_of(l.parent(ip as int)).token_ids == Some(
                    token_ids@.subrange(0, from as int),
                ),
                self.inputs@.contains_key(*req) && self.inputs@[*req] == token_ids@,
                forall|x: int|
                    0 <= x < k ==> began_with(
                        token_ids@,
                        from as int,
                        self.fact_of(#[trigger] l.parent(x)),
                    ),
            decreases l.parents@.len() - k,
        {
            let t = l.parents[k].1[0];
            let len = self.parent_token_ids(t, token_ids, from, req, lo, w)?;
            if k == ip && len != from {
                return Err(CallRefusal::TokensDiffer);
            }
            k += 1;
        }
        Ok(())
    }

    /// How many of the first `from` bytes of `token_ids` (the input of request `req`, `lo` input
    /// tokens of `w` bytes) the tokens of the chain of `t` are, when they begin them. For a step of
    /// the same request whose tokens are the first ones of the input, the number is read off its
    /// line, with no comparing.
    fn parent_token_ids(
        &self,
        t: &StepHandle,
        token_ids: &[u8],
        from: usize,
        req: &ReqId,
        lo: usize,
        w: usize,
    ) -> (r: Result<usize, CallRefusal>)
        requires
            self.inv(),
            self.width() == w as nat,
            from == lo * w,
            from <= token_ids@.len(),
            self.inputs@.contains_key(*req) && self.inputs@[*req] == token_ids@,
        ensures
            r matches Ok(n) ==> (self.fact(*t) matches Some(f) && f.token_ids == Some(
                token_ids@.subrange(0, n as int),
            ) && n <= from),
            r matches Err(why) ==> !(why is Faulted),
    {
        let Some(line) = self.find(t) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                t.slot as int,
            );
        }
        if line.req == req.0 {
            if let Some(n) = count_of(line.input_rows) {
                if n <= lo {
                    proof {
                        vstd::arithmetic::mul::lemma_mul_inequality(n as int, lo as int, w as int);
                    }
                    let m = n * w;
                    return Ok(m);
                }
            }
        }
        let Some(h) = self.slots.token_ids(t.slot) else {
            return Err(CallRefusal::NotCompleted);
        };
        match h.prefix_of(token_ids, from) {
            Some(len) => Ok(len),
            None => Err(CallRefusal::TokensDiffer),
        }
    }

    /// The parents of `l` are of one request, one of them follows all of its input, and so does
    /// every parent but the request's root.
    fn check_after_input(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> self.after_input(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        if l.parents.is_empty() {
            return Err(CallRefusal::BadBinding);
        }
        let Some(first) = self.find(l.parents[0].1[0]) else {
            return Err(CallRefusal::NotLive);
        };
        let mut done = false;
        let mut k: usize = 0;
        while k < l.parents.len()
            invariant
                self.inv(),
                k <= l.parents@.len(),
                shape_ok(self.schema(), *l),
                ReqId(first.req) == self.fact_of(l.parent(0)).req,
                forall|x: int|
                    0 <= x < k ==> self.fact_of(#[trigger] l.parent(x)).req == ReqId(first.req),
                forall|x: int|
                    0 <= x < k && (#[trigger] self.fact_of(l.parent(x))).step is Some
                        ==> self.fact_of(l.parent(x)).input_done,
                done ==> exists|x: int|
                    0 <= x < k && self.fact_of(#[trigger] l.parent(x)).input_done,
            decreases l.parents@.len() - k,
        {
            let Some(line) = self.find(l.parents[k].1[0]) else {
                return Err(CallRefusal::NotLive);
            };
            proof {
                assert(self.live_step_ok(self.slots@[l.parent(k as int).slot as int].step->0));
            }
            if line.req != first.req {
                return Err(CallRefusal::BadBinding);
            }
            // A parent that is a step, not the root, has taken in all of the input.

            if !line.is_root() && !line.done {
                return Err(CallRefusal::BadBinding);
            }
            if line.done {
                done = true;
                proof {
                    assert(self.fact_of(l.parent(k as int)).input_done);
                }
            }
            k += 1;
        }
        if done {
            Ok(())
        } else {
            Err(CallRefusal::BadBinding)
        }
    }

    /// The tokens `l` takes in are ones it may take in.
    fn check_consumed_tokens(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> self.inputs_continue_request(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        match &l.take {
            LinkInputs::Input { root, lo, hi } => self.check_input(l, root, *lo, *hi),
            LinkInputs::Fed { token_count: rows, token_id } => {
                if !self.schema.rule.fed {
                    return Err(CallRefusal::Unsupported);
                }
                if let FedToken::FromStep(n) = token_id {
                    self.check_from_step(l, *rows, *n)?;
                }
                if let FedToken::Known(b) = token_id {
                    if !self.schema.plain_input_token(b) {
                        return Err(CallRefusal::BadBinding);
                    }
                }
                let bytes = leaf_bytes(self.schema.filler_bytes(), token_id);
                self.check_after_input(l)?;
                self.check_owes_none(l)?;
                if !self.schema.edges[self.schema.input].chains && *rows != 1 {
                    return Err(CallRefusal::BadBinding);
                }
                let w = self.step_input_bytes();
                match (*rows as usize).checked_mul(w) {
                    Some(n) => if n == bytes.len() {
                        Ok(())
                    } else {
                        Err(CallRefusal::BadBinding)
                    },
                    None => Err(CallRefusal::BadBinding),
                }
            },
            LinkInputs::Delivered { root, lo, hi } => self.check_plan_stores(l, root, *lo, *hi),
            LinkInputs::Parent => {
                self.check_after_input(l)?;
                self.check_owes_none(l)
            },
        }
    }

    /// A token that only the GPU has: the graph has an edge to read it over, the link is one step,
    /// and the token is the output of the step that the link follows.
    fn check_from_step(&self, l: &StepsToLink, rows: u32, n: usize) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> rows == 1 && self.schema().rule.feed is Some && self.fact_of(
                l.parent(self.input_parent_index(*l)),
            ).step == Some(StepId(n as nat)),
            r matches Err(why) ==> !(why is Faulted),
    {
        if self.schema.rule.feed.is_none() {
            return Err(CallRefusal::Unsupported);
        }
        if rows != 1 {
            return Err(CallRefusal::BadBinding);
        }
        let ip = self.schema.input;
        let Some(line) = self.find(l.parents[ip].1[0]) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            assert(self.live_step_ok(self.slots@[l.parent(ip as int).slot as int].step->0));
        }
        let Some(x) = line.step() else {
            return Err(CallRefusal::BadBinding);
        };
        if x != n {
            return Err(CallRefusal::BadBinding);
        }
        if line.is_root() {
            return Err(CallRefusal::BadBinding);
        }
        Ok(())
    }

    /// The link's parents are where the graph's edges ask (`parents_ok`).
    fn check_parents(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> self.parents_ok(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        self.check_fresh(l)?;
        if let LinkInputs::Parent = &l.take {
            self.check_feed_at_root(l)?;
        }
        self.check_goes_on(l)?;
        self.check_kept(l)
    }

    /// All that the invariant says of a live step or root holds for the one that `t` names.
    proof fn lemma_row_right(&self, t: StepHandle)
        requires
            self.inv(),
            self.row(t) is Some,
        ensures
            self.live_step_ok(self.row(t)->0),
    {
        assert(self.slots@[t.slot as int].step is Some);
    }

    /// A link has one parent on the input edge, and one on each other edge.
    proof fn lemma_one_parent_each(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
        ensures
            self.schema.input < l.parents@.len(),
            forall|k: int| 0 <= k < l.parents@.len() ==> (#[trigger] l.parents@[k]).1@.len() == 1,
    {
    }

    /// The parents of a link that takes in tokens, on every edge but the input edge
    /// (`other_parent_ok`).
    fn check_fresh(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> (!(l.take is Parent) ==> forall|k: int|
                0 <= k < l.parents@.len() && k != self.input_parent_index(*l)
                    ==> self.other_parent_ok(*l, #[trigger] l.parent(k), k)),
            r matches Err(why) ==> !(why is Faulted),
    {
        hide(Lineage::inv);
        proof {
            self.lemma_one_parent_each(*l);
        }
        let ip: usize = self.schema.input;
        let gpu: Option<usize> = match (&l.take, &self.schema.rule.feed) {
            (LinkInputs::Fed { token_id: FedToken::FromStep(_), .. }, Some(f)) => Some(f.at),
            _ => None,
        };
        let who: &StepHandle = match &l.take {
            LinkInputs::Input { root, lo: _, hi: _ } => root,
            LinkInputs::Parent => return Ok(()),
            _ => l.parents[ip].1[0],
        };
        let Some(rr) = self.find(who) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            self.lemma_row_right(*who);
        }
        let mut k: usize = 0;
        while k < l.parents.len()
            invariant
                self.inv(),
                shape_ok(self.schema(), *l),
                !(l.take is Parent),
                self.row(*who) is Some && self.slots.line_matches_step(*rr, self.row(*who)->0),
                self.fact_of(*who).req == self.taker(*l),
                self.live_step_ok(self.row(*who)->0),
                from_step(*l) ==> *who == l.parent(ip as int),
                ip as int == self.input_parent_index(*l),
                k <= l.parents@.len(),
                gpu == (if from_step(*l) {
                    match self.schema().rule.feed {
                        Some(f) => Some(f.at),
                        None => None,
                    }
                } else {
                    None
                }),
                forall|x: int|
                    0 <= x < k && x != ip ==> self.other_parent_ok(*l, #[trigger] l.parent(x), x),
            decreases l.parents@.len() - k,
        {
            if k != ip {
                let Some(line) = self.find(l.parents[k].1[0]) else {
                    return Err(CallRefusal::NotLive);
                };
                proof {
                    self.lemma_row_right(l.parent(k as int));
                }
                if line.req != rr.req {
                    return Err(CallRefusal::BadBinding);
                }
                let on_feed = match gpu {
                    Some(f) => f == k,
                    None => false,
                };
                if on_feed {
                    // The feed edge names the step the link follows, the only one whose output the
                    // join may read.
                    let here = match (!line.is_root() && !rr.is_root(), line.step(), rr.step()) {
                        (true, Some(a), Some(b)) => a == b,
                        _ => false,
                    };
                    if !here {
                        return Err(CallRefusal::BadBinding);
                    }
                } else if !line.is_root() {
                    return Err(CallRefusal::BadBinding);
                }
                proof {
                    assert(on_feed == (from_step(*l) && self.schema().feeds_on(k as int)));
                    assert(self.other_parent_ok(*l, l.parent(k as int), k as int));
                }
            }
            k += 1;
        }
        Ok(())
    }

    /// On each kept edge the link has the parent its predecessor on the chain edge has there, when
    /// that is a step.
    fn check_kept(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> (l.take is Parent && self.schema().chain < l.parents@.len() ==> forall|
                k: int,
            |
                0 <= k < l.parents@.len() && #[trigger] kept_edge(self.schema(), k) ==> (
                self.fact_of(l.parent(self.schema().chain as int)).step matches Some(p)
                    ==> self.fact_of(l.parent(k)).step == parent(
                    self.step_graph(),
                    p,
                    edge(self.schema(), k),
                ))),
            r matches Err(why) ==> !(why is Faulted),
    {
        let c = self.schema.chain;
        if c >= l.parents.len() {
            return Ok(());
        }
        match &l.take {
            LinkInputs::Parent => {},
            _ => return Ok(()),
        }
        let Some(pred) = self.find(l.parents[c].1[0]) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            assert(self.live_step_ok(self.slots@[l.parent(c as int).slot as int].step->0));
        }
        if pred.is_root() {
            return Ok(());
        }
        if !pred.numbered {
            return Err(CallRefusal::Unsupported);
        }
        let at = l.parents[c].1[0].slot;
        let ghost ps = self.slots@[at as int].step->0.nums.parents->0;
        let mut k: usize = 0;
        while k < l.parents.len()
            invariant
                self.inv(),
                shape_ok(self.schema(), *l),
                c == self.schema().chain < l.parents@.len(),
                self.fact_of(l.parent(c as int)).step matches Some(p) && parents_known(
                    self.step_graph(),
                    self.schema(),
                    p,
                    ps,
                ),
                at < self.slots@.len(),
                self.slots@[at as int].step matches Some(r) && r.nums.parents == Some(ps),
                k <= l.parents@.len(),
                forall|x: int|
                    0 <= x < k && #[trigger] kept_edge(self.schema(), x) ==> self.fact_of(
                        l.parent(x),
                    ).step == parent(
                        self.step_graph(),
                        self.fact_of(l.parent(c as int)).step->Some_0,
                        edge(self.schema(), x),
                    ),
            decreases l.parents@.len() - k,
        {
            if k != c && self.schema.edges[k].kept {
                let Some(line) = self.find(l.parents[k].1[0]) else {
                    return Err(CallRefusal::NotLive);
                };
                proof {
                    assert(self.live_step_ok(self.slots@[l.parent(k as int).slot as int].step->0));
                    assert(num_is(
                        ps[k as int],
                        parent(
                            self.step_graph(),
                            self.fact_of(l.parent(c as int)).step->Some_0,
                            edge(self.schema(), k as int),
                        ),
                    ));
                }
                let there = self.slots.parent(at, k);
                let same = if line.is_root() {
                    there.is_none()
                } else {
                    match (line.step(), there) {
                        (Some(x), Some(y)) => x == y,
                        _ => false,
                    }
                };
                if !same {
                    return Err(CallRefusal::BadBinding);
                }
            }
            k += 1;
        }
        Ok(())
    }

    /// Whether `l` feeds one known token on a graph of one parent edge, after a step that has all
    /// of its request's input. Then the line of that step says all that is asked. Every other link
    /// goes the long way, through the four tests.
    #[inline]
    fn known_token_fits(&self, l: &StepsToLink) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> self.live_ok(*l) && shape_ok(self.schema(), *l) && self.inputs_continue_request(
                *l,
            ) && self.parents_ok(*l),
    {
        let token_id = match &l.take {
            LinkInputs::Fed { token_count: rows, token_id: FedToken::Known(token_id) } if *rows
                == 1 => *token_id,
            _ => return false,
        };
        let g = &self.schema;
        if g.edges.len() != 1 || l.parents.len() != 1 || !l.marks.is_empty() || !g.rule.fed
            || token_id.len() != g.input_form.width || !g.plain_input_token(token_id) {
            return false;
        }
        let (edge, on) = (l.parents[0].0, l.parents[0].1);
        if edge != g.edges[0].id || on.len() != 1 || on[0].session != self.number {
            return false;
        }
        let Some(line) = self.find(on[0]) else {
            return false;
        };
        if line.is_root() || !line.done || line.owes {
            return false;
        }
        proof {
            let at = l.parent(0);
            assert(at == *on@[0]);
            assert(self.live_step_ok(self.slots@[at.slot as int].step->0));
            assert(self.fact(at) is Some && self.fact_of(at).input_done);
            Lineage::lemma_schema_parts(self.schema);
            assert(self.input_parent_index(*l) == 0);
            assert(self.after_input(*l));
            self.lemma_fed_tokens(*l);
        }
        true
    }

    /// Tests everything `link` requires. This includes that a link takes in one token (one of the
    /// input, or one fed) on an input edge that does not chain: with more, every new step would
    /// follow the same parent while each claims more tokens than the one before.
    pub fn check_link(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
        ensures
            r is Ok ==> {
                &&& self.live_ok(*l)
                &&& shape_ok(self.schema(), *l)
                &&& self.inputs_continue_request(*l)
                &&& self.parents_ok(*l)
            },
            r matches Err(why) ==> !(why is Faulted),
    {
        if self.known_token_fits(l) {
            return Ok(());
        }
        self.check_shape(l)?;
        self.check_steps(l)?;
        self.check_consumed_tokens(l)?;
        self.check_parents(l)
    }
}

} // verus!
