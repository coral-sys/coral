//! **The prefix cache of a small model's session** ([`super`]), by the public calls of
//! `CheckedExecution`: a request goes on after pages that the cache has, and puts its own there.
//! One request a record. The test says when the cache is asked, as the server's scheduler would.
#![allow(dead_code, reason = "each test target uses part of the support")]
use super::{no_turn, why, Client, Live, Row};
use coral_runtime_execution::session::control::marks::states::LookBack;
use coral_runtime_session::execution_state::checked_execution::active_requests::ServedActiveRequests;
use coral_runtime_session::execution_state::checked_execution::active_requests::wait_and_submit::NextSubmitResult;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_session::execution_state::marks::PrefixMade;
use coral_runtime_session::execution_state::checked_execution::marks::ExecutionPrefixReuse;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_session::execution_state::checked_execution::go::{BatchRefusal, SubmitRefusal};
use std::collections::VecDeque;

/// A state goes for a later one within 256 pages, and one call looks through 768.
const BOUNDS: LookBack = LookBack {
    max_pages_back: 256,
    max_pages_per_call: 768,
    prompt_ends_offloaded: false,
};

/// A request that shares pages with others.
pub struct Sharer {
    pub client: Client,
    /// The rows that it found in the cache.
    pub found: u32,
}

impl<'a, L: SessionLibrary, R: StepRule<L::Ops>> Live<'a, L, R> {
    /// The request slots keep the pages of prompts for later requests from now on. Asked before the
    /// first request comes.
    pub fn with_a_cache(self) -> Self {
        self.with_states_each(0)
    }

    /// The same, and a text keeps a state on its way in each stretch of `tokens`; 0: its last one
    /// alone.
    pub fn with_states_each(mut self, tokens: u32) -> Self {
        assert_eq!(
            self.with_owner_and_slots(|o, s| o.enable_prefix_reuse(s, tokens, BOUNDS)),
            PrefixMade::There,
            "the session keeps prefixes"
        );
        self
    }

    /// `client`, which ran nothing yet, goes on after as many pages of its prompt as the cache has,
    /// but for its last token.
    pub fn after_the_cache(&mut self, mut client: Client) -> Result<Sharer, String> {
        let (root, request_slot) = (
            client.root,
            client.request_slot.ok_or("it has no request slot")?,
        );
        let looked = self
            .call(|o| o.lookup_prefix(root, 1))
            .ok_or("no answer to a look")?;
        let found = match self.with_owner_and_slots(|o, s| o.resume_from_prefix(s, request_slot)) {
            ExecutionPrefixReuse::Hit(n) => n,
            ExecutionPrefixReuse::NotReused => 0,
            ExecutionPrefixReuse::Stale => return Err("what was just found is old".into()),
        };
        if found != looked.token_count {
            return Err(format!(
                "it begins at {found}, and {} words were found",
                looked.token_count
            ));
        }
        (client.place, client.pages) = (found, found / self.cells);
        Ok(Sharer { client, found })
    }

    /// How many words the cache has of the prompt of `client`, which has a request slot and goes on
    /// after none of them.
    pub fn found(&mut self, client: &Client) -> u32 {
        self.call(|o| o.lookup_prefix(client.root, 1))
            .expect("an answer to a look")
            .token_count
    }

    /// Makes places for `n` states that are to stay. How many there are.
    pub fn places(&mut self, n: u32) -> u32 {
        self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, n, 0, 0))
    }

    /// The same for `n` states on the way of their texts.
    pub fn places_on_the_way(&mut self, n: u32) -> u32 {
        self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, 0, n, 0))
    }

    /// **One record of `s` alone**: its next `n` prompt tokens or its last token. The token that it
    /// brings.
    pub fn step(&mut self, s: &mut Sharer, n: u32) -> Result<Option<u32>, String> {
        Ok(self.record(std::slice::from_mut(&mut s.client), n)?[0])
    }

    /// Runs `s` to its end, its prompt by `n` tokens a record.
    pub fn run(&mut self, s: &mut Sharer, n: u32) -> Result<(), String> {
        while !s.client.over {
            self.step(s, n)?;
        }
        Ok(())
    }

    /// **Runs `s` to its end with up to `most` records under way**, its prompt by `n` tokens a
    /// record: a record goes as soon as there is room for one, and then takes its token on the
    /// device where the host has not read it yet. The cache is asked after each record that comes
    /// back, as the server's loop does. How many records took their token on the device.
    pub fn run_under_way(&mut self, s: &mut Sharer, n: u32, most: usize) -> Result<usize, String> {
        self.under_way(s, n, (most, usize::MAX), false)
    }

    /// The same, but between the reading of each record and its delivery a launch is refused, and
    /// each delivery is asked for twice.
    pub fn run_with_refused_launches(
        &mut self,
        s: &mut Sharer,
        n: u32,
        most: usize,
    ) -> Result<usize, String> {
        self.under_way(s, n, (most, usize::MAX), true)
    }

    /// Reads the oldest record, has a launch refused, and delivers what was read.
    fn results_out_after_a_refusal(&mut self) -> Result<(), String> {
        let sent = why(self.with_owner_and_slots(|o, x| {
            // No session has a plan of this number.
            o.wait_and_maybe_submit(x, Some((u32::MAX, &[1])), false)
        }))?;
        if !matches!(sent, NextSubmitResult::Asked(Err(_), _)) {
            return Err("the launch was not refused".into());
        }
        self.with_owner_and_slots(|o, x| (o.deliver_completed_tokens(x), ()));
        Ok(())
    }

    /// The same with two records under way, and the client hangs up after `back` records came back:
    /// one more is under way then.
    pub fn leaves_under_way(&mut self, s: &mut Sharer, n: u32, back: usize) -> Result<(), String> {
        self.under_way(s, n, (2, back), false).map(|_| ())
    }

    /// The record of `s` behind those of `way`, its prompt by `n` tokens: the row, its plan, what
    /// each request slot takes, and whether it is a step of its own behind the prompt.
    fn next_behind(
        &mut self,
        s: &mut Sharer,
        n: u32,
        way: &VecDeque<Row>,
    ) -> Result<(Row, u32, Vec<u32>, bool), String> {
        let sent: u32 = way.iter().map(|r| r.steps).sum();
        let left = s.client.prompt.saturating_sub(s.client.place + sent);
        let row = Row {
            steps: if left > 0 { left.min(n) } else { 1 },
            draft_tokens: vec![],
        };
        self.grow(&mut s.client, sent + row.steps)?;
        let takes = self.stand_first(
            std::slice::from_ref(&s.client),
            &[0],
            std::slice::from_ref(&row),
        );
        let plan = self.plan(1, u64::from(row.steps));
        Ok((row, plan, takes, left == 0))
    }

    /// **Runs `s` to its end as the server's loop does with two records under way**: the next
    /// record goes between the reading of the oldest one and its delivery. How many of its own
    /// steps went before the oldest record was delivered.
    pub fn run_ahead_of_delivery(&mut self, s: &mut Sharer, n: u32) -> Result<usize, String> {
        let mut way: VecDeque<Row> = VecDeque::new();
        let mut ahead = 0;
        while way.len() < 2 {
            let (row, plan, takes, _) = self.next_behind(s, n, &way)?;
            self.with_owner_and_slots(|o, x| o.submit_batch(x, plan, &takes))
                .map_err(no_turn)?;
            way.push_back(row);
        }
        while !way.is_empty() {
            let next = if s.client.over {
                None
            } else {
                Some(self.next_behind(s, n, &way)?)
            };
            let asked = next.as_ref().map(|x| (x.1, &x.2[..]));
            let sent =
                why(self.with_owner_and_slots(|o, x| o.wait_and_maybe_submit(x, asked, false)))?;
            self.with_owner_and_slots(|o, x| (o.deliver_completed_tokens(x), ()));
            let back = way.pop_front().expect("a record is under way");
            match (sent, next) {
                (NextSubmitResult::Asked(Ok(_), _), Some((row, _, _, own))) => {
                    ahead += usize::from(own);
                    way.push_back(row);
                }
                // Its client has no room for one token more.
                (NextSubmitResult::Asked(Err(BatchRefusal::Row(SubmitRefusal::Row(_))), _), _)
                | (NextSubmitResult::No, None) => {}
                (NextSubmitResult::Asked(Err(e), _), _) => return Err(no_turn(e)),
                _ => return Err("the next record was not asked for, or did not go".into()),
            }
            self.brought(std::slice::from_mut(&mut s.client), &[0], &[back])?;
            self.with_owner_and_slots(|o, x| o.cache_full_pages(x, 1));
        }
        Ok(ahead)
    }

    /// How often a request lost the text of its steps, so that its later pages were not kept.
    pub fn texts_lost(&mut self) -> u64 {
        self.with_owner_and_slots(|o, x| {
            let n = x.texts_lost();
            (o, n)
        })
    }

    fn under_way(
        &mut self,
        s: &mut Sharer,
        n: u32,
        (most, back): (usize, usize),
        refused: bool,
    ) -> Result<usize, String> {
        let mut way: VecDeque<Row> = VecDeque::new();
        let (mut on_device, mut came) = (0, 0);
        loop {
            while way.len() < most && !s.client.over {
                let sent: u32 = way.iter().map(|r| r.steps).sum();
                let made = s.client.place + sent;
                let left = s.client.prompt.saturating_sub(made);
                let steps = if left > 0 { left.min(n) } else { 1 };
                let row = Row {
                    steps,
                    draft_tokens: vec![],
                };
                self.grow(&mut s.client, sent + steps)?;
                let takes = self.stand_first(
                    std::slice::from_ref(&s.client),
                    &[0],
                    std::slice::from_ref(&row),
                );
                let plan = self.plan(1, u64::from(steps));
                match self.with_owner_and_slots(|o, x| o.submit_batch(x, plan, &takes)) {
                    Ok(_) => {
                        // A record with an output of this request is under way.
                        on_device += usize::from(left == 0 && !way.is_empty());
                        way.push_back(row);
                        // The server's loop asks the cache here too, when the token that this
                        // record takes on the device was not read yet.
                        self.offer();
                    }
                    // Its client has no room for one token more.
                    Err(BatchRefusal::Row(SubmitRefusal::Row(_))) if !way.is_empty() => break,
                    Err(e) => return Err(no_turn(e)),
                }
            }
            let Some(row) = way.pop_front() else {
                return Ok(on_device);
            };
            if refused {
                self.results_out_after_a_refusal()?;
            } else {
                why(self.request_results_out())?;
            }
            self.brought(std::slice::from_mut(&mut s.client), &[0], &[row])?;
            if refused {
                // Asked for once more, it has nothing to learn or to tell.
                self.with_owner_and_slots(|o, x| (o.deliver_completed_tokens(x), ()));
            }
            self.with_owner_and_slots(|o, x| o.cache_full_pages(x, 1));
            came += 1;
            if came == back {
                assert_eq!(way.len(), most - 1, "a record is under way");
                self.cancel(&mut s.client)?;
                return Ok(on_device);
            }
        }
    }

    /// What `s` read and put in goes from the cache, as after an output of it that was a fault.
    /// Asked while it has a request slot.
    pub fn invalidate(&mut self, s: &Sharer) -> Result<(), String> {
        let request_slot = s.client.request_slot.ok_or("it has no request slot")?;
        self.with_owner_and_slots(|o, x| (o.invalidate_cached_prefix(x, request_slot), ()));
        Ok(())
    }

    /// **One record of `s` alone, and the state after it stays** for later requests: the place is
    /// made before it goes, and the state is held after its launch, before its tokens come, as the
    /// server's loop does. Then `s` goes on over a state of its own.
    pub fn step_and_hold(&mut self, s: &mut Sharer, n: u32) -> Result<Option<u32>, String> {
        self.stays = Some(s.client.request_slot.ok_or("it has no request slot")?);
        let token = self.step(s, n);
        self.stays = None;
        token
    }

    /// What the server's loop says of `s`: whether it may leave the state after its prompt's last
    /// whole page inside a record.
    pub fn leaves(&mut self, s: &Sharer, may: bool) {
        let request_slot = s.client.request_slot.expect("it has a request slot");
        self.with_owner_and_slots(|o, _| (o.set_leaves_recurrent_state(request_slot, may), ()));
    }

    /// How many rows were to leave such a state and found no unit.
    pub fn unplaced(&self) -> u64 {
        self.session().ways_unplaced()
    }

    /// **The next `n` prompt tokens of `next` go after the record that `first` makes one step in**,
    /// and while that one runs `first` loses what it began after: the state that this record reads
    /// goes from the cache, so its unit is free once the record is back. `next` was looked up
    /// before that.
    pub fn after_who_reads(
        &mut self,
        first: &mut Sharer,
        next: &mut Sharer,
        n: u32,
    ) -> Result<(), String> {
        let steps = self.row(&next.client, n).steps;
        self.grow(&mut next.client, steps)?;
        self.grow(&mut first.client, 1)?;
        let request_slot = |s: &Sharer| s.client.request_slot.ok_or("it has no request slot");
        let (reads, goes) = (request_slot(first)?, request_slot(next)?);
        let order = |s: &ServedActiveRequests<u64>| {
            s.look()
                .expect("the request slots")
                .request_slots_in_batch()
                .to_vec()
        };
        let takes = |s: &mut ServedActiveRequests<u64>, who: u16, steps: u32| {
            let at = order(s)
                .iter()
                .position(|x| *x == who)
                .expect("it has a row");
            s.swap_batched_requests(0, at);
            let mut takes = vec![0; order(s).len()];
            takes[0] = steps;
            takes
        };
        let (one, rows) = (self.plan(1, 1), takes(&mut self.request_slots, reads, 1));
        let _record = self
            .with_owner_and_slots(|o, s| o.submit_batch(s, one, &rows))
            .map_err(|_| "the first record")?;
        self.invalidate(first)?;
        let (plan, rows) = (
            self.plan(1, u64::from(steps)),
            takes(&mut self.request_slots, goes, steps),
        );
        why(self
            .with_owner_and_slots(|o, s| o.wait_and_maybe_submit(s, Some((plan, &rows)), false)))?;
        self.with_owner_and_slots(|o, s| (o.deliver_completed_tokens(s), ()));
        why(self.request_results_out())?;
        (first.client.place, next.client.place) =
            (first.client.place + 1, next.client.place + steps);
        Ok(())
    }

    /// Makes places for `n` last states and `way` on the way at once. How many there are.
    pub fn places_for_both(&mut self, n: u32, way: u32) -> u32 {
        self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, n, way, 0))
    }

    /// The cache gets each full page whose tokens are judged. How many came in.
    pub fn offer(&mut self) -> usize {
        self.with_owner_and_slots(|o, s| o.cache_full_pages(s, 2))
    }

    /// The pages that `client` holds in store `store`.
    pub fn pages_of(&self, client: &Client, store: usize) -> usize {
        self.session()
            .request_pages(store, client.request_slot.expect("it has a request slot"))
            .len()
    }

    /// How many steps left the cache and wait for whoever stands on them.
    pub fn late(&self) -> usize {
        self.session().marks_late()
    }

    /// Lets every page of the cache go. Then each store has its `pages` again, or this says which
    /// has not.
    pub fn nothing_is_lost(&mut self) -> Result<(), String> {
        why(self.request_results_out())?;
        let _all = self.with_owner_and_slots(|o, s| o.evict_for_room(s, usize::MAX, usize::MAX));
        self.count();
        self.held
            .iter()
            .all(|h| h.0 == 0)
            .then_some(())
            .ok_or(format!("pages are out: {:?}", self.held))
    }
}

/// A row of a step as the rule about its pages sees it.
#[derive(Clone, Debug)]
pub struct Listed {
    /// The pages of its request, in order.
    pub list: Vec<u32>,
    /// The positions that its request had before the step.
    pub old: u32,
    /// Those that the step writes.
    pub new: u32,
}

/// What a watcher saw of the steps that it let go.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Watched {
    /// The steps.
    pub steps: usize,
    /// Those that were launched while an earlier one was under way.
    pub under_way: usize,
    /// The pages that some row wrote, counted by step.
    pub written: usize,
    /// The pages that several rows of one step listed, counted by step.
    pub shared: usize,
}

/// **`written_pages_exclusive` of the session's proof, asked of numbers**: no row of a step writes
/// a page that another row lists, and no list has a page twice. How many pages are written, and how
/// many stand in several lists.
pub fn written_pages_exclusive(rows: &[Listed], size: u32) -> Result<(usize, usize), String> {
    let mut written = 0;
    for (s, row) in rows.iter().enumerate() {
        for at in row.old / size..(row.old + row.new).div_ceil(size) {
            let page = row
                .list
                .get(at as usize)
                .ok_or(format!("row {s} has no page for position {}", at * size))?;
            written += 1;
            if let Some(r) = (0..rows.len()).find(|r| *r != s && rows[*r].list.contains(page)) {
                return Err(format!(
                    "written_pages_exclusive: row {s} writes page {page}, which row {r} lists"
                ));
            }
        }
    }
    let mut all: Vec<u32> = vec![];
    for (s, row) in rows.iter().enumerate() {
        let mut own = row.list.clone();
        own.sort_unstable();
        own.dedup();
        if own.len() != row.list.len() {
            return Err(format!(
                "written_pages_exclusive: row {s} lists a page twice"
            ));
        }
        all.extend(own);
    }
    all.sort_unstable();
    let shared = all.chunk_by(|a, b| a == b).filter(|c| c.len() > 1).count();
    Ok((written, shared))
}

impl<'a, L: SessionLibrary, R: StepRule<L::Ops>> Live<'a, L, R> {
    /// **Runs `cs` to their ends in joint steps, up to `most` of them under way, and holds each
    /// step against [`written_pages_exclusive`] right before its launch**, by the lists that the
    /// session itself has. Prompts go in by `n` tokens a step. `late`: the first step has the first
    /// of them alone, so the others come while it is under way.
    pub fn run_watched(
        &mut self,
        cs: &mut [Client],
        n: u32,
        most: usize,
        late: bool,
    ) -> Result<Watched, String> {
        let mut way: VecDeque<(Vec<usize>, Vec<Row>)> = VecDeque::new();
        let mut seen = Watched::default();
        loop {
            while way.len() < most && cs.iter().any(|c| !c.over) {
                let going: Vec<usize> = (0..cs.len())
                    .filter(|c| !cs[*c].over && !(late && seen.steps == 0 && *c > 0))
                    .collect();
                let (mut rows, mut listed) = (vec![], vec![]);
                for c in &going {
                    let sent: u32 = way
                        .iter()
                        .flat_map(|(who, rows)| who.iter().zip(rows))
                        .filter(|(who, _)| *who == c)
                        .map(|(_, r)| r.steps)
                        .sum();
                    let made = cs[*c].place + sent;
                    let left = cs[*c].prompt.saturating_sub(made);
                    let steps = if left > 0 { left.min(n) } else { 1 };
                    self.grow(&mut cs[*c], sent + steps)?;
                    let request_slot = cs[*c].request_slot.ok_or("it has no request slot")?;
                    listed.push(Listed {
                        list: self.session().request_pages(0, request_slot).to_vec(),
                        old: made,
                        new: steps,
                    });
                    rows.push(Row {
                        steps,
                        draft_tokens: vec![],
                    });
                }
                let (written, shared) = written_pages_exclusive(&listed, self.cells)?;
                let takes = self.stand_first(cs, &going, &rows);
                let steps = rows.iter().map(|r| u64::from(r.steps)).sum();
                let plan = self.plan(rows.len() as u64, steps);
                match self.with_owner_and_slots(|o, x| o.submit_batch(x, plan, &takes)) {
                    Ok(_) => {
                        seen.steps += 1;
                        seen.under_way += usize::from(!way.is_empty());
                        seen.written += written;
                        seen.shared += shared;
                        way.push_back((going, rows));
                        self.offer();
                    }
                    // A client has no room for one token more.
                    Err(BatchRefusal::Row(SubmitRefusal::Row(_))) if !way.is_empty() => break,
                    Err(e) => return Err(no_turn(e)),
                }
            }
            let Some((going, rows)) = way.pop_front() else {
                return Ok(seen);
            };
            why(self.request_results_out())?;
            self.brought(cs, &going, &rows)?;
            self.with_owner_and_slots(|o, x| o.cache_full_pages(x, 2));
        }
    }
}
