//! **A small language model with pages in the engine's own session on the CPU backend**, for tests:
//! [`with_session`] opens it, and [`Live`] asks it, sends to it and hears it by the public calls of
//! `CheckedExecution`. A request has a slot, and its pages are the request slot's own. No server
//! and no turn: the test says which requests share a record.
//!
//! **A test run, not verified.** The kernels are declared to be what the plans say ([`made_up`]),
//! and nobody tested one. The plans that are run have more than the builder wrote: each contract
//! gets the ranges of its parameters.
//!
//! Another model is one call: its plans, its weights, its library and rule, and its tokens from a
//! separate program ([`Small`]).
use crate::cpu_open::{refused, table};
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_execution::session::control::intake::{AnswerReader, SubmissionSender};
use coral_runtime_execution::session::control::{CallErr, SessionNumber, StoreShape, Stream};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::names::{RequestEndReason, BlockOrigin, ReqName, StepName};
use coral_runtime_session::execution_state::checked_execution::go::{SubmitRefusal, BatchRefusal};
use coral_runtime_session::execution_state::checked_execution::active_requests::wait_and_submit::NextSubmitResult;
use coral_runtime_session::execution_state::checked_execution::active_requests::{
    follows, ServedActiveRequests,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::{PathSizes, TableSizes};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeviceKindData;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_ir::plugin::kernels::NamesKernels;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::backend::HostKernelIn;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StepRule, StreamItem};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{checkpoint, made_up};
use vstd::prelude::Ghost;

#[path = "cpu_prefix.rs"]
pub mod prefix;

type Host = HostKernels<HostSliceKernel, FillKernel>;
type Execution<'a, L, R> =
    CheckedExecution<'a, RadixCache, L, R, Safetensors, CpuBackend, Host, u64>;

/// The most requests under way.
const LIVE: usize = 8;
/// The request slots of a session whose plans have room for so many.
#[allow(
    dead_code,
    reason = "a target whose plans have room for fewer says its own"
)]
pub const REQUEST_SLOTS: u16 = LIVE as u16;

/// One store of a small model's pages.
pub struct Store {
    /// The role of its block table, as the update plans name it.
    pub table: String,
    /// The regions of the model that lie in it.
    pub regions: Vec<u64>,
    /// The pages of its pool.
    pub pages: u64,
    /// The rows of its block table, and the entries of one.
    pub size: (usize, usize),
    /// `Some(w)`: a step reads the last `w` steps alone, itself among them, so the store bounds no
    /// request's length, and the session takes the pages after them back.
    pub back: Option<u32>,
    /// Verified startup is told what the store keeps, and holds the graph, the plans and its pages
    /// against that. For a store with fewer pages than its table has rows for, or one that is said
    /// to be what it is not, a test may leave it untold, and see what a request meets then.
    pub told: bool,
}

impl Store {
    /// The one store of a model with fewer than 64 regions.
    #[allow(
        dead_code,
        reason = "a target whose models have several stores says each"
    )]
    pub fn one(pages: u64, size: (usize, usize)) -> Vec<Store> {
        vec![Store {
            table: "table".to_string(),
            regions: (0..64).collect(),
            pages,
            size,
            back: None,
            told: true,
        }]
    }
}

/// The rows of a request of a model that has no store of pages.
const LONGEST: usize = 64;

/// A small model, as the session takes it.
pub struct Small<'w> {
    /// Its plans, whose contracts bound their parameters.
    pub plans: ReadPlans,
    /// Its graph and weight rows.
    pub model: ModelData,
    /// The numbers of a weight, by its name in the checkpoint.
    pub weights: &'w dyn Fn(&str) -> Vec<f32>,
    /// The names of the tensors that stand in a second file. None: there is one file.
    pub apart: &'w [String],
    /// The rows of a page, the same in every store.
    pub page_rows: u64,
    /// Its stores, in the order in which its caches first name their tables.
    pub stores: Vec<Store>,
    /// The requests that sit at once.
    pub request_slots: u16,
}

/// A session that a test drives, and the requests' way in.
pub struct Live<'a, L: SessionLibrary, R: StepRule<L::Ops>> {
    owner: Option<Execution<'a, L, R>>,
    request_slots: ServedActiveRequests<u64>,
    front: SubmissionSender<u64>,
    /// Each serving plan, with what it takes.
    pub plans: Vec<(u32, BatchBucketWire)>,
    /// The rows of a page.
    cells: u32,
    /// The pages of each store.
    pages: Vec<usize>,
    /// The pages that each store has given out, now and at the most.
    pub held: Vec<(usize, usize)>,
    /// The request slot whose state is to stay behind the next record.
    stays: Option<u16>,
}

/// A request under way.
pub struct Client {
    pub name: ReqName,
    root: StepName,
    /// Its request slot. None once it left.
    request_slot: Option<u16>,
    prompt: u32,
    /// Its steps so far.
    place: u32,
    /// How many pages it got in each store.
    pages: u32,
    /// It has all its tokens, or left.
    pub over: bool,
    stream: Stream<u64>,
}

/// A request that has asked and may still wait.
pub struct Asked {
    /// Its answer, and once it is let in, itself without a request slot.
    answer: AnswerReader<u64>,
    stands: Option<Client>,
    prompt: u32,
}

/// What a request does in a record: its next so many steps, or the one behind its last token with
/// draft tokens.
#[derive(Clone, Debug)]
pub struct Row {
    steps: u32,
    draft_tokens: Vec<u32>,
}

fn why<T>(r: Result<T, CallErr>) -> Result<T, String> {
    r.map_err(|e| format!("{e:?}"))
}

fn no_turn(e: BatchRefusal) -> String {
    match e {
        BatchRefusal::Row(SubmitRefusal::Engine(e)) => format!("{e:?}"),
        BatchRefusal::Row(SubmitRefusal::Row(at)) => format!("row {at} cannot make its steps"),
        BatchRefusal::Row(SubmitRefusal::Takes) => "nobody runs".into(),
        BatchRefusal::Row(SubmitRefusal::Full) => "a record is on its way".into(),
        BatchRefusal::Gone => "the request slots are gone".into(),
    }
}

fn tokens(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")))
        .collect()
}

impl Client {
    /// Its prompt is not all in yet.
    #[allow(dead_code, reason = "some targets ask it")]
    pub fn reads_its_prompt(&self) -> bool {
        self.place < self.prompt
    }

    /// What its client got since the last look: its tokens, and whether its stream ended as it
    /// should.
    pub fn heard(&mut self) -> (Vec<u32>, bool) {
        let mut got = vec![];
        while let Some(x) = self.stream.try_read_token().map(|w| w.open().1) {
            match x {
                StreamItem::Chunk(c) => got.extend(tokens(c.data.as_ref().bytes)),
                StreamItem::End(e) => return (got, matches!(e, End::Done)),
            }
        }
        (got, false)
    }
}

impl<'a, L: SessionLibrary, R: StepRule<L::Ops>> Live<'a, L, R> {
    fn call<T>(&mut self, f: impl FnOnce(Execution<'a, L, R>) -> (Execution<'a, L, R>, T)) -> T {
        let (o, r) = f(self.owner.take().expect("the session is there"));
        self.owner = Some(o);
        r
    }

    /// Lets a greedy request in, for `most` tokens after `prompt`.
    pub fn admit(&mut self, prompt: &[u32], most: u32) -> Client {
        let mut asked = self.ask(prompt, most);
        self.let_in(&mut asked)
            .expect("there is room for the request")
    }

    /// A greedy request asks for `most` tokens after `prompt`. Nobody is let in yet.
    pub fn ask(&mut self, prompt: &[u32], most: u32) -> Asked {
        self.ask_until(prompt, most, &[])
    }

    /// The same, and its answer ends at the first of the tokens `stop`.
    pub fn ask_until(&mut self, prompt: &[u32], most: u32, stop: &[u32]) -> Asked {
        let named = |name: &str, w: &[u32]| {
            let bytes = w.iter().flat_map(|w| w.to_le_bytes()).collect();
            let data = TensorData {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: vec![w.len() as u64],
                bytes,
            };
            NamedTensor {
                name: name.into(),
                data,
            }
        };
        // Temperature 0, no limit on the tokens' number, all of the probability.
        let mut params = vec![
            named("max_new", &[most]),
            named("sampling", &[0, 0, 1f32.to_bits(), 0]),
        ];
        if !stop.is_empty() {
            params.push(named("stop", stop));
        }
        let answer = self.front.ask(
            Request {
                inputs: vec![named("prompt", prompt)],
                params,
                rule: RuleIx(0),
            },
            0,
        );
        Asked {
            answer,
            stands: None,
            prompt: prompt.len() as u32,
        }
    }

    /// The session lets in who waits, and that is `asked` alone, and gives it a request slot.
    /// `None`: it waits on, for its answer or for a request slot.
    pub fn let_in(&mut self, asked: &mut Asked) -> Option<Client> {
        let let_in = self.call(CheckedExecution::admit_waiting);
        if let Some(root) = let_in
            .requests
            .first()
            .map(|r| r.root)
            .filter(|_| asked.stands.is_none())
        {
            let stream = asked
                .answer
                .take()
                .expect("an answer")
                .unwrap_or_else(|_| panic!("the request was refused"));
            let name = self.session().request_of(root).expect("the root's request");
            let (prompt, place, pages) = (asked.prompt, 0, 0);
            asked.stands = Some(Client {
                name,
                root,
                request_slot: None,
                prompt,
                place,
                pages,
                over: false,
                stream,
            });
        }
        let Some(mut c) = asked.stands.take() else {
            // Who is not let in has no answer yet, or is refused.
            assert!(asked.answer.take().is_none(), "the request was refused");
            return None;
        };
        let owner = self.owner.as_ref().expect("the session is there");
        c.request_slot = owner.try_admit_request(&mut self.request_slots, c.root, u32::MAX);
        if c.request_slot.is_none() {
            asked.stands = Some(c);
            return None;
        }
        Some(c)
    }

    /// One call that has the owner and the request slots.
    fn with_owner_and_slots<T>(
        &mut self,
        f: impl FnOnce(Execution<'a, L, R>, &mut ServedActiveRequests<u64>) -> (Execution<'a, L, R>, T),
    ) -> T {
        let (o, r) = f(
            self.owner.take().expect("the session is there"),
            &mut self.request_slots,
        );
        self.owner = Some(o);
        r
    }

    /// Waits for the record on its way, if there is one, and gives its tokens out. None goes after
    /// it.
    pub(super) fn request_results_out(&mut self) -> Result<(), CallErr> {
        let _none_goes =
            self.with_owner_and_slots(|o, s| o.wait_and_maybe_submit(s, None, false))?;
        self.with_owner_and_slots(|o, s| (o.deliver_completed_tokens(s), ()));
        Ok(())
    }

    /// What `c` does next: its next `n` prompt tokens, or, once its prompt is in, the step behind
    /// its last token.
    pub fn row(&self, c: &Client, n: u32) -> Row {
        self.row_with_drafts(c, n, &[])
    }

    /// The same, with `draft_tokens` behind the last token.
    pub fn row_with_drafts(&self, c: &Client, n: u32, draft_tokens: &[u32]) -> Row {
        let left = c.prompt.saturating_sub(c.place);
        let steps = if left > 0 { left.min(n) } else { 1 };
        Row {
            steps: steps + draft_tokens.len() as u32,
            draft_tokens: draft_tokens.to_vec(),
        }
    }

    /// Looks at how many pages are out.
    fn count(&mut self) {
        for (store, pages) in self.pages.iter().enumerate() {
            let out = pages
                - self
                    .owner
                    .as_ref()
                    .and_then(|o| o.free_page_count(store))
                    .expect("the request slots have the pages");
            self.held[store] = (out, self.held[store].1.max(out));
        }
    }

    /// Pages for `c` in each store, until it has room for its next `steps` steps.
    fn grow(&mut self, c: &mut Client, steps: u32) -> Result<(), String> {
        let request_slot = c.request_slot.ok_or("a request that sits nowhere")?;
        while c.pages * self.cells < c.place + steps {
            let stores: Vec<u32> = (0..self.pages.len() as u32).collect();
            if self
                .with_owner_and_slots(|o, s| o.try_allocate_pages(s, request_slot, &stores, (1, 1)))
                .is_none()
            {
                return Err(format!(
                    "not in each of the stores {stores:?} a page is free"
                ));
            }
            c.pages += 1;
            self.count();
        }
        Ok(())
    }

    /// How many pages of each store are free.
    #[allow(dead_code, reason = "some targets ask it")]
    pub fn spare(&self) -> Vec<usize> {
        let free = |store| {
            self.owner
                .as_ref()
                .and_then(|o| o.free_page_count(store))
                .expect("the request slots have the pages")
        };
        (0..self.pages.len()).map(free).collect()
    }

    /// Asks pages of all stores at once for `c`: at least the first number, at most the second. How
    /// many of each it got.
    #[allow(dead_code, reason = "some targets ask it")]
    pub fn asks_pages(&mut self, c: &mut Client, pages: (u32, u32)) -> u32 {
        let (request_slot, stores): (_, Vec<u32>) = (
            c.request_slot.expect("it has a request slot"),
            (0..self.pages.len() as u32).collect(),
        );
        let n = self
            .with_owner_and_slots(|o, s| o.try_allocate_pages(s, request_slot, &stores, pages))
            .unwrap_or(0);
        c.pages += n;
        n
    }

    /// The smallest plan for `rows` requests that take `steps` steps together.
    pub fn plan(&self, rows: u64, steps: u64) -> u32 {
        let fits = |c: &BatchBucketWire| {
            c.requests >= rows && c.tokens >= steps && (rows == steps || c.requests != c.tokens)
        };
        let best = self
            .plans
            .iter()
            .filter(|(_, c)| fits(c))
            .min_by_key(|(_, c)| (c.tokens, c.requests));
        best.expect("a plan that takes them").0
    }

    /// **One record**: each of `cs` that goes on takes its next `n` prompt tokens or its last
    /// token. Then waits for it, and hands out what it brings back. The first token of each client.
    pub fn record(&mut self, cs: &mut [Client], n: u32) -> Result<Vec<Option<u32>>, String> {
        let going: Vec<usize> = (0..cs.len()).filter(|c| !cs[*c].over).collect();
        let mut rows = vec![];
        for c in &going {
            rows.push(self.row(&cs[*c], n));
        }
        self.send(cs, &going, &rows)
    }

    /// Sends `rows`, of the clients `going`, waits, and hands out the tokens.
    pub fn send(
        &mut self,
        cs: &mut [Client],
        going: &[usize],
        rows: &[Row],
    ) -> Result<Vec<Option<u32>>, String> {
        let steps = rows.iter().map(|r| u64::from(r.steps)).sum();
        self.send_to(self.plan(rows.len() as u64, steps), cs, going, rows)
    }

    /// The same by the plan `plan`, whether it takes them or not. Refused: nothing changed but that
    /// each has its pages.
    pub fn send_to(
        &mut self,
        plan: u32,
        cs: &mut [Client],
        going: &[usize],
        rows: &[Row],
    ) -> Result<Vec<Option<u32>>, String> {
        self.hand_over(plan, cs, going, rows)?;
        why(self.request_results_out())?;
        self.brought(cs, going, rows)
    }

    /// Hands the record over by the plan `plan`, and waits for nothing. Refused: as
    /// [`Live::send_to`].
    pub fn hand_over(
        &mut self,
        plan: u32,
        cs: &mut [Client],
        going: &[usize],
        rows: &[Row],
    ) -> Result<(), String> {
        for (c, row) in going.iter().zip(rows) {
            self.grow(&mut cs[*c], row.steps)?;
            self.request_slots.set_proposed_tokens(
                cs[*c].request_slot.expect("it has a request slot"),
                &row.draft_tokens,
            );
        }
        let takes = self.stand_first(cs, going, rows);
        let stays = self.stays;
        if stays.is_some()
            && self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, 1, 0, 0)) == 0
        {
            return Err("there is no place for a state".into());
        }
        self.with_owner_and_slots(|o, s| o.submit_batch(s, plan, &takes))
            .map_err(no_turn)?;
        if stays.is_some_and(|request_slot| {
            !self.with_owner_and_slots(|o, s| o.keep_recurrent_state(s, request_slot))
        }) {
            return Err("the state does not stay".into());
        }
        Ok(())
    }

    /// The request slots of `going` stand first, in that order. The steps that each place of the
    /// request slots takes.
    fn stand_first(&mut self, cs: &[Client], going: &[usize], rows: &[Row]) -> Vec<u32> {
        let order = |s: &ServedActiveRequests<u64>| {
            s.look()
                .expect("the request slots")
                .request_slots_in_batch()
                .to_vec()
        };
        // Those that run stand first.
        for (p, c) in going.iter().enumerate() {
            let at = order(&self.request_slots)
                .iter()
                .position(|s| Some(*s) == cs[*c].request_slot)
                .expect("it has a request slot");
            self.request_slots.swap_batched_requests(p, at);
        }
        let mut takes = vec![0; order(&self.request_slots).len()];
        takes.iter_mut().zip(rows).for_each(|(t, r)| *t = r.steps);
        takes
    }

    /// **Two records of all that go on, one after the other**, each of one step: the second is made
    /// while the first runs, and goes in the call that waits for the first, unless `joins` and
    /// somebody waits for a request slot. How the second was made. `None`: it did not go.
    #[allow(dead_code, reason = "some targets ask it")]
    pub fn one_record_after_another(
        &mut self,
        cs: &mut [Client],
        joins: bool,
    ) -> Result<Option<BlockOrigin>, String> {
        let going: Vec<usize> = (0..cs.len()).filter(|c| !cs[*c].over).collect();
        for c in &going {
            self.grow(&mut cs[*c], 2)?;
        }
        let rows: Vec<Row> = going
            .iter()
            .map(|_| Row {
                steps: 1,
                draft_tokens: vec![],
            })
            .collect();
        let takes = self.stand_first(cs, &going, &rows);
        let plan = self.plan(rows.len() as u64, rows.len() as u64);
        self.with_owner_and_slots(|o, s| o.submit_batch(s, plan, &takes))
            .map_err(no_turn)?;
        let made = match why(self
            .with_owner_and_slots(|o, s| o.wait_and_maybe_submit(s, Some((plan, &takes)), joins)))?
        {
            NextSubmitResult::No => None,
            NextSubmitResult::Asked(sent, made) => Some(sent.map(|_| made).map_err(no_turn)?),
        };
        self.with_owner_and_slots(|o, s| (o.deliver_completed_tokens(s), ()));
        self.brought(cs, &going, &rows)?;
        if made.is_some() {
            why(self.request_results_out())?;
            self.brought(cs, &going, &rows)?;
        }
        Ok(made)
    }

    /// Takes in what a record brought back to `going`, which had `rows` in it, and hands out the
    /// tokens. The first token of each client.
    fn brought(
        &mut self,
        cs: &mut [Client],
        going: &[usize],
        rows: &[Row],
    ) -> Result<Vec<Option<u32>>, String> {
        let mut out = vec![None; cs.len()];
        for b in self
            .request_slots
            .look()
            .expect("the request slots")
            .completed_results()
        {
            let at = going
                .iter()
                .position(|c| cs[*c].request_slot == Some(b.request_slot))
                .ok_or("a row that did not go")?;
            let (c, row, tokens) = (&mut cs[going[at]], &rows[at], b.token_ids.as_slice());
            out[going[at]] = tokens.first().copied();
            // It goes on behind the last token that the rule kept. The steps after that one are
            // none of its own.
            let kept = b
                .delivered
                .as_ref()
                .and_then(|t| t.as_ref().ok())
                .and_then(|h| h.next.last())
                .map_or(0, |at| at + 1);
            c.place += if row.draft_tokens.is_empty() {
                row.steps
            } else {
                kept
            };
            c.over = match &b.delivered {
                Some(Ok(h)) => h.ended.is_some(),
                Some(Err(e)) => return Err(format!("{e:?}")),
                None => b.gone,
            };
        }
        if !self.call(|o| o.deliver_tokens(&mut vec![])) {
            return Err("a client has its list just now".into());
        }
        self.count();
        Ok(out)
    }

    /// The session, to be looked at.
    pub fn session(&self) -> &Execution<'a, L, R> {
        self.owner.as_ref().expect("the session is there")
    }

    /// The client of `c` leaves in the middle: its request ends, and its request slot and its pages
    /// are free.
    pub fn cancel(&mut self, c: &mut Client) -> Result<(), String> {
        self.call(|o| o.end_request(c.name, RequestEndReason::Cancelled));
        c.over = true;
        let request_slot = c.request_slot.take().ok_or("it left before")?;
        let _was_there = self.with_owner_and_slots(|o, s| o.remove_request(s, request_slot));
        self.settle()
    }

    /// The pages of who left or is over come back now, and not with the next record.
    fn settle(&mut self) -> Result<(), String> {
        why(self.request_results_out())?;
        self.count();
        Ok(())
    }

    /// Runs `cs` to their ends, prompts by `n` tokens a record.
    pub fn whole(&mut self, cs: &mut [Client], n: u32) -> Result<(), String> {
        for record in 0.. {
            if cs.iter().all(|c| c.over) {
                break;
            }
            self.record(cs, n)
                .map_err(|e| format!("record {record}: {e}"))?;
        }
        self.settle()
    }

    /// Ends the session.
    pub fn close(mut self) {
        assert!(
            self.owner.take().expect("the session").close().0.is_ok(),
            "the close"
        );
    }
}

/// **Opens `of` with library `L` and rule `R` on the CPU backend, and gives `run` the session.**
/// Every check of the engine at the start runs, on made-up kernels.
pub fn with_session<L, R, I, J: 'static>(of: Small<'_>, run: impl FnOnce(Live<'_, L, R>))
where
    L: SessionLibrary + NamesKernels<Kernels = made_up::Kernels>,
    R: StepRule<L::Ops>,
    L::Decodes: DecodeAt<L::Ops, R, I>,
    Host: HostKernelIn<CpuBackend, L::Ops, L::Codecs, J>,
{
    with_stores_numbered(of, false, run);
}

/// The same. `whole_first`: the session numbers its stores as a server's start does, those that
/// keep every page first, whatever the order of their tables. Only so there can be a prefix cache
/// beside a store that gives old pages back.
#[allow(dead_code, reason = "some targets ask it")]
pub fn with_stores_numbered<L, R, I, J: 'static>(
    of: Small<'_>,
    whole_first: bool,
    run: impl FnOnce(Live<'_, L, R>),
) where
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    L::Decodes: DecodeAt<L::Ops, R, I>,
    Host: HostKernelIn<CpuBackend, L::Ops, L::Codecs, J>,
{
    with_records_under_way(of, whole_first, 1, run);
}

/// The same, with up to `depth` records under way.
#[allow(dead_code, reason = "some targets ask it")]
pub fn with_records_under_way<L, R, I, J: 'static>(
    of: Small<'_>,
    whole_first: bool,
    depth: usize,
    run: impl FnOnce(Live<'_, L, R>),
) where
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    L::Decodes: DecodeAt<L::Ops, R, I>,
    Host: HostKernelIn<CpuBackend, L::Ops, L::Codecs, J>,
{
    // The stores by their numbers in the session, each by its place in the list.
    let mut order: Vec<usize> = (0..of.stores.len()).collect();
    if whole_first {
        order.sort_by_key(|at| of.stores[*at].back.is_some());
    }
    let role = |f: &dyn Fn(&PlanRole) -> bool| {
        (0..of.plans.plans.len())
            .filter(|q| f(&of.plans.plans[*q].role))
            .collect()
    };
    let load: Vec<usize> = role(&|r| matches!(r, PlanRole::Load));
    let updates =
        |name: &str| role(&|r| matches!(r, PlanRole::Update { table, .. } if table == name));
    let updates: Vec<Vec<usize>> = of.stores.iter().map(|s| updates(&s.table)).collect();
    // A cache's buffer is a region of the pool, and a buffer that outlives a record has one number
    // in every plan.
    let homes = of.plans.plans.iter().flat_map(|p| &p.homes);
    let regions: Vec<(u64, u64)> = homes
        .filter_map(|(_, h, b)| {
            if let Home::Pool(r) = h {
                Some((b.0, *r))
            } else {
                None
            }
        })
        .collect();
    let serving = of
        .plans
        .plans
        .iter()
        .enumerate()
        .filter_map(|(q, p)| match &p.role {
            PlanRole::Serving(class) => Some((q as u32, *class)),
            _ => None,
        });
    let plans = serving.collect();
    let store = origins_of(made_up::origins(&of.plans.deployment).expect("origins"));
    let d = &of.plans.deployment;
    let verified = verify_deployment::<L>(&of.model, &of.plans.deployment, &store)
        .unwrap_or_else(|e| panic!("the plan verifier: {e:?}"));
    let (mut files, mut pins) = (vec![], vec![]);
    for second in [false, true]
        .into_iter()
        .take(if of.apart.is_empty() { 1 } else { 2 })
    {
        let here = |name: &str| of.apart.iter().any(|x| x == name) == second;
        let (header, data) = checkpoint::file_with(&of.model.weights, here, of.weights);
        let digest = file_digest(&[&header[..], &data[..]].concat());
        let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
            panic!("the file does not read")
        };
        files.push(file);
        pins.push(digest);
    }
    let from = Sources {
        load_plan: *load.first().expect("a load plan"),
        files: &files,
        pins: &pins,
        row_shape: &[],
        arguments: &[],
    };
    let row = |host: bool| {
        (0..d.devices.len())
            .find(|x| matches!(d.devices[*x].kind, DeviceKindData::Host) == host)
            .expect("a row") as u64
    };
    let ranges = CpuRanges {
        host_first: 1 << 32,
        host_size: 1 << 28,
        dev_first: 1 << 34,
        dev_size: 1 << 28,
    };
    let openers = vec![AtDevice {
        device_id: row(false),
        home: row(true),
        opener: CpuOpener {
            number: 0,
            table: table(),
            ranges,
        },
    }];
    let devices =
        OpenedDevices::open(&verified, openers).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let kernel = HostKernels {
        first: HostSliceKernel,
        second: FillKernel,
    };
    let startup = VerifiedStartup::open::<I, J>(verified, kernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (homes, places) = place_allocation_ranges(d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let caches = caches_of(d, &mut 0).unwrap_or_else(|e| panic!("the caches: {e:?}"));
    let store_of = |buffer: u64| {
        let region = regions
            .iter()
            .find(|(b, _)| *b == buffer)
            .expect("a cache lies in a region")
            .1;
        let at = of
            .stores
            .iter()
            .position(|s| s.regions.contains(&region))
            .expect("a region lies in a store");
        order
            .iter()
            .position(|x| *x == at)
            .expect("each store has a number")
    };
    let cells = of.page_rows as usize;
    let shape = |at: &usize| {
        let (at, s) = (*at, &of.stores[*at]);
        let (units, (rows, width)) = (s.pages as u32, s.size);
        StoreShape {
            units,
            reserved_pages: 0,
            parts: 1,
            rows,
            width,
            cells,
            table: Some(at),
            pass_rows: false,
        }
    };
    let sizes = |(s, plans): (&Store, Vec<usize>)| TableSizes {
        plans,
        page_count: s.pages as u32,
        size: s.size,
    };
    let longest = |s: &Store| s.size.1.min(s.pages as usize) * cells;
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        // A model that keeps nothing has no store, so no text is too long for one.
        max_request_tokens: of
            .stores
            .iter()
            .filter(|s| s.back.is_none())
            .map(longest)
            .min()
            .unwrap_or(LONGEST) as u64,
        live: LIVE,
        queue: 64,
        sizes: PathSizes {
            side_by_side_tokens: 0,
            homes,
            allocation_homes: places,
            limit: 1 << 30,
            tables: of.stores.iter().zip(updates).map(sizes).collect(),
            stores: (
                order.iter().map(shape).collect(),
                caches.iter().map(|c| store_of(c.layout.pool.0)).collect(),
            ),
            depth,
            host_cache: None,
        },
        salt: 3,
        request_slots: of.request_slots as usize,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        // Nothing is asked of a store after the end of the list, so one that is not told is the
        // first of those.
        retained_steps_by_store: order
            .iter()
            .map(|at| &of.stores[*at])
            .take_while(|s| s.told)
            .map(|s| s.back)
            .collect(),
    };
    let Ok(cache) = RadixConfig::try_new(cells, 4) else {
        panic!("the policy's sizes")
    };
    // The seal comes from the devices' own right.
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let (owner, front, _asked): (Execution<'_, L, R>, _, _) =
        Execution::open(startup, files, devices, cache, options, seal)
            .unwrap_or_else(|e| panic!("the session: {}", refused(&e.0)));
    let shape = owner.shape().expect("a session that runs");
    let edges = follows(&shape.edges, owner.links());
    let words = (u32::MAX, owner.max_request_tokens() as usize);
    let request_slots = ServedActiveRequests::new(
        depth,
        of.request_slots.into(),
        of.request_slots,
        edges,
        owner.links(),
        cells as u32,
        words,
    )
    .expect("request slots");
    let spare = |store: usize| {
        owner
            .free_page_count(store)
            .expect("the request slots have the pages")
    };
    let (pages, held) = (
        (0..of.stores.len()).map(spare).collect(),
        vec![(0, 0); of.stores.len()],
    );
    run(Live {
        owner: Some(owner),
        request_slots,
        front,
        plans,
        cells: cells as u32,
        pages,
        held,
        stays: None,
    });
}
