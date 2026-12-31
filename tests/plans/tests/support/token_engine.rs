//! **The paged plans of a small language model on the simulated device** ([`Engine`]): its weights
//! loaded, its records written by checked code ([`TokenBlocks`]) and run launch by launch, and the
//! token chosen after each request's last row. No session.
#![allow(dead_code, reason = "each test target uses part of the support")]
use crate::records::{TokenBlocks, TokenRows};
use crate::support::{floats, Machine};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{run_lengths, PlanRole};
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::StoredTensor;

/// Block-table entries a request.
pub(crate) const ENTRIES: usize = 16;

/// The block table's rows.
pub(crate) const TABLE_ROWS: u64 = 32;

/// The rows of one request in a record.
pub(crate) struct Part<'a> {
    /// Its pages, the first places' first.
    pub(crate) pages: &'a [i32],
    /// Its places before the record.
    pub(crate) start: usize,
    pub(crate) tokens: &'a [u32],
}

/// What an allocation of a plan holds, the same words in every plan. The plans number their
/// allocations differently, but the layers' regions of the pool come first and alike in all.
fn memory_of(plans: &ReadPlans, plan: usize, alloc: usize) -> String {
    let buffers = &plans.deployment.plans[plan].frame.buffers;
    let held = plans.plans[plan]
        .homes
        .iter()
        .find(|(_, _, b)| buffers[b.0 as usize].alloc == alloc as u64);
    match held.map(|(_, home, _)| home) {
        Some(Home::Pool(_)) => format!("pages.{alloc}"),
        home => format!("{home:?}"),
    }
}

/// A deployment's memory on the simulated device, and what writes its records.
pub(crate) struct Engine<'a> {
    plans: &'a ReadPlans,
    /// The pages of the pool.
    pages: i64,
    pub(crate) blocks: TokenBlocks<'a>,
    pub(crate) device: Machine<'a>,
}

impl<'a> Engine<'a> {
    /// The engine of `plans` with `weights` loaded. `keep`: every run is kept from the load on
    /// (`Machine::keep`); `apart`: each device's memory is numbered from a range of its own.
    pub(crate) fn with(
        plans: &'a ReadPlans,
        weights: &[StoredTensor],
        keep: bool,
        apart: bool,
    ) -> Engine<'a> {
        let pages = plans.deployment.plans[0].frame.params[0].1;
        let params = vec![pages, 0, 0, 0, TABLE_ROWS as i64];
        let mut e = Engine {
            plans,
            pages,
            blocks: TokenBlocks::open(plans, pages as u32).expect("the plans' records are known"),
            device: Machine::new_at(
                &plans.deployment,
                params,
                |p, a| memory_of(plans, p, a),
                apart,
            ),
        };
        e.device.keep = keep;
        // The first record loads the weights from the host's images.
        let load = e.plan_for(&PlanRole::Load);
        for w in weights {
            let image = e
                .buffer(load, &Home::WholeWeight(w.node, 0))
                .expect("a weight of the plan");
            e.device.write(load, image, &floats(&w.values));
        }
        e.device.run(load);
        e
    }

    fn plan_for(&self, role: &PlanRole) -> usize {
        self.plans
            .plans
            .iter()
            .position(|p| p.role == *role)
            .expect("a plan of this role")
    }

    /// Stores `pages`, the block-table entries of the next record's requests, in the table on the
    /// device: a record of its own, of the shortest run that has their rows. The run's other rows
    /// get page 0.
    pub(crate) fn table(&mut self, pages: &[i32]) {
        let rows = pages.len().div_ceil(ENTRIES) as u64;
        let rows = run_lengths(TABLE_ROWS)
            .into_iter()
            .find(|l| *l >= rows)
            .expect("no more rows than the table has");
        let run = || "table".to_string();
        let update = self.plan_for(&PlanRole::Update { table: run(), rows });
        let table = Home::Inbox(Box::new(Home::Run {
            table: run(),
            tokens: rows,
        }));
        let mut pages = pages.to_vec();
        pages.resize(rows as usize * ENTRIES, 0);
        let bytes: Vec<u8> = pages.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.device.write(
            update,
            self.buffer(update, &table).expect("the run's words"),
            &bytes,
        );
        self.device.params = vec![self.pages, 0, 0, 0, TABLE_ROWS as i64];
        self.device.run(update);
    }

    /// The buffer that holds `home` in `plan`.
    pub(crate) fn buffer(&self, plan: usize, home: &Home) -> Option<BufferIx> {
        self.plans.plans[plan]
            .homes
            .iter()
            .find(|(_, h, _)| h == home)
            .map(|(_, _, b)| *b)
    }

    /// Runs one record; the token chosen after the last row of each part that has rows.
    pub(crate) fn record(&mut self, plan: usize, parts: &[Part<'_>]) -> Vec<u32> {
        self.record_with(plan, parts, |_| ())
    }

    /// [`Engine::record`], after `change` has changed what its inboxes hold.
    pub(crate) fn record_with(
        &mut self,
        plan: usize,
        parts: &[Part<'_>],
        change: impl FnOnce(&mut Vec<(BufferIx, Vec<u8>)>),
    ) -> Vec<u32> {
        let PlanRole::Serving(class) = self.plans.plans[plan].role else {
            panic!("plan {plan} runs no steps")
        };
        let rows = parts.iter().map(|p| p.tokens.len()).sum::<usize>();
        assert!(rows as u64 <= class.tokens && parts.len() as u64 <= class.requests);
        let page = |p: &i32| u32::try_from(*p).expect("a page");
        let pages: Vec<Vec<u32>> = parts
            .iter()
            .map(|p| p.pages.iter().map(page).collect())
            .collect();
        let requests: Vec<TokenRows<'_>> = parts
            .iter()
            .zip(&pages)
            .map(|(p, pages)| TokenRows {
                pages,
                old: p.start,
                tokens: p.tokens,
            })
            .collect();
        // Settings of zeros ask for greedy decoding.
        let mut inboxes = self
            .blocks
            .inboxes(plan, &requests, &[0; 7])
            .expect("the record fits its plan");
        change(&mut inboxes);
        let row = |p: &Part<'_>| {
            (0..ENTRIES)
                .map(|i| p.pages.get(i).copied().unwrap_or(0))
                .collect::<Vec<i32>>()
        };
        let table: Vec<i32> = parts.iter().flat_map(row).collect();
        // Each part's last row emits.
        let emitting = parts.iter().filter(|p| !p.tokens.is_empty()).count();
        self.table(&table);
        self.device.params = vec![
            self.pages,
            rows as i64,
            parts.len() as i64,
            emitting as i64,
            TABLE_ROWS as i64,
        ];
        for (inbox, bytes) in &inboxes {
            self.device.write_at(plan, *inbox, 0, bytes);
        }
        self.device.run(plan);
        let output = self.plans.deployment.reference_graph.stages[0].outputs[0];
        let chosen = self
            .buffer(plan, &Home::Outbox(output))
            .expect("the host gets the chosen tokens");
        (0..emitting)
            .map(|p| u32::try_from(self.device.word(plan, chosen, p)).expect("a token id"))
            .collect()
    }
}
