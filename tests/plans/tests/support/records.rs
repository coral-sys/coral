//! A plan opened as a session opens it ([`PlanRecords`]), and the inbox block that a session writes
//! for one of its records. [`TokenBlocks`] does it for every serving plan of a model of tokens: a
//! test that runs plans on a simulated device says which requests a record has, and gets the bytes
//! of each inbox. Test code: it calls verified functions whose conditions only proofs check.
#![allow(dead_code, reason = "each test target uses part of the support")]
use coral_runtime_execution::session::control::FedToken;
use coral_runtime_execution::session::opened_plans::{open_params, buffer_part::buffer_part_param_of};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::elems::Elems;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::opened::{open_plan, OpenedPlan};
use coral_runtime_table_checks::staged_facts::kept_block::kept::ColumnEnds;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::kept_block::step::{
    BlockBuilderFault, CloseBlockInputs, BlockBuilder,
};
use coral_plan_dataflow::block_table::NoTable;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_runtime_table_checks::staged_facts::kept_block::plugin_table::PluginBlockTable;
use coral_runtime_table_checks::staged_facts::last_record::build_one_request_record;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_build::build_written_record;
use coral_runtime_table_checks::staged_facts::record_check::{LentLists, InvocationPlaces, BatchPages};
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_group::{
    StepInvocationsFault, CheckedStep, TableState,
};
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_leaves::{leaf_places, LeafInputs};
use coral_runtime_table_checks::staged_facts::record_open::open_places_of;
use coral_runtime_table_checks::staged_facts::record_params::InvocationParams;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_uploads::{
    open_uploads, BlockUpload, BlockUploads,
};
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_runtime_table_checks::staged_facts::written::rows_give::{PageMarks, StepFault};
use coral_runtime_table_checks::staged_facts::record_check::CheckedBlock;
use coral_runtime_table_checks::staged_facts::FactScratch;
use coral_runtime_table_checks::staged_facts::record_writer::{
    open_block_writer, LeafWriteSpec, PlanBlockWriter,
};
use coral_spec::model::value::WordKindData;
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32, U8};
use coral_planner_lm::plan::PlanRole;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_graph_ir::list;
use coral_plan_ir::plugin::library::formats;
use coral_test_plans::read::ReadPlans;
use std::cell::RefCell;
use vstd::prelude::Ghost;

#[path = "numbers.rs"]
mod numbers;
pub use numbers::most_of;

type Codecs = list![Bf16, F32, I32, I64, U32, U8];

/// The rows of the block table, on each of these deployments.
pub const TABLE_ROWS: usize = 32;
/// The client leaves of a model of tokens: the token, its place in the request, and the request's
/// sampling settings.
pub const TOKEN: u64 = 0;
/// See [`TOKEN`].
pub const PLACE: u64 = 1;
/// See [`TOKEN`]. Only a step that gives an output has them.
pub const SETTINGS: u64 = 2;

/// Fed tokens that the host has read.
pub const KNOWN: &[FedToken<'static>] = &[FedToken::Known(&[7, 0, 0, 0])];

/// How the deployment's keys count: one for all its plans.
///
/// # Errors
/// What refused the deployment.
pub fn key_parts(d: &DeploymentData) -> Result<KeyParts, String> {
    let (names, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).map_err(|e| format!("{e:?}"))?;
    Ok(check_key_forms(d, &names, &t, &mut 0)
        .map_err(|e| format!("{e:?}"))?
        .parts)
}

/// The block table of a pool of `pool` pages. A record may put all of them in one row.
pub fn table(pool: u32) -> TableState {
    TableState::open(
        BlockTable::open(pool, TABLE_ROWS, pool as usize)
            .into_iter()
            .collect(),
    )
}

/// The block of the token rows `g`, whose tokens are all there: opened and closed in one, as a
/// session goes that did not open it ahead. `home`: the plan's place.
///
/// # Errors
/// Why the step does not meet the plan.
pub fn in_one(
    side: &mut BlockBuilder<NoWriter, NoTable>,
    w: &PlanBlockWriter,
    g: &CheckedStep<'_>,
    marks: &mut PageMarks,
    home: usize,
) -> Result<CheckedBlock, StepFault> {
    let InvocationKeys::Tokens(batch) = g.keys else {
        return Err(StepFault::NoStep);
    };
    let open = side.open_block(w, g, marks)?;
    let uploads = BlockUploads {
        contracts: g.uploads.contracts,
        list: g.uploads.list,
    };
    let came = CloseBlockInputs {
        places: g.places,
        batch,
        token_ids: g.leaves.late,
        fed: g.fed,
        uploads,
    };
    side.close_block(
        w,
        open,
        &came,
        home,
        Ghost::assume_new(),
        Ghost::assume_new(),
    )
}

/// The block goes back to its side, from a record that was sent or does not go.
pub fn back(
    side: &mut BlockBuilder<NoWriter, NoTable>,
    (bytes, lent): (Vec<u8>, Option<(usize, ColumnEnds)>),
) {
    let (_, ends) = lent.expect("a batch's block is its plan's own");
    side.return_block(bytes, ends);
}

/// The numbers of the rows of a record, a run a row and input, out of a list of single values: what
/// a session borrows from the requests, a test owns.
pub struct OwnRuns(Vec<OwnRun>);

/// One of them.
enum OwnRun {
    Words(Vec<u32>),
    /// Numbers of 32 bits, some of them under 0.
    Text(Vec<u8>),
    /// The same at each step.
    Same(Vec<u32>),
    /// The elements of one value, a byte each.
    Value(Vec<u8>),
    /// The list lacks a value of it: the tokens of this row are still on their way, or no step of
    /// it has one.
    Absent,
}

impl OwnRun {
    fn lent(&self) -> RequestInputWords<'_> {
        match self {
            OwnRun::Words(w) => RequestInputWords::Words(w),
            OwnRun::Text(b) => RequestInputWords::Text(b, WordKindData::I32),
            OwnRun::Same(w) => RequestInputWords::Same(w),
            OwnRun::Value(b) => RequestInputWords::Value(b, WordKindData::U8),
            OwnRun::Absent => RequestInputWords::Words(&[]),
        }
    }
}

impl OwnRuns {
    /// By row of `batch` and input of `inputs`.
    pub fn of(batch: &Batch, inputs: &[LeafWriteSpec], values: &[LeafValue]) -> OwnRuns {
        let run = |(r, x): (&BatchEntry, &LeafWriteSpec)| {
            let (from, many) = if x.picked_only {
                r.outputs()
            } else {
                (0, r.count)
            };
            let at = |s: usize| {
                values
                    .iter()
                    .find(|v| v.step == s && v.node.base.0 == x.node.base.0)
            };
            let found: Option<Vec<Vec<i64>>> = (0..many)
                .map(|i| at(r.first + from + i).map(|v| v.elems.to_vec()))
                .collect();
            let Some(found) = found else {
                return OwnRun::Absent;
            };
            let whole = |ws: &[i64]| {
                ws.iter()
                    .map(|w| u32::try_from(*w))
                    .collect::<Result<Vec<_>, _>>()
            };
            if x.elem_count > 7 {
                let byte = |w: &i64| u8::try_from(*w).expect("a byte");
                return found.first().map_or(OwnRun::Absent, |v| {
                    OwnRun::Value(v.iter().map(byte).collect())
                });
            }
            if x.elem_count != 1 {
                assert!(
                    found.windows(2).all(|w| w[0] == w[1]),
                    "an input of several numbers is the same at each step"
                );
                return found
                    .first()
                    .map_or(OwnRun::Absent, |v| OwnRun::Same(whole(v).expect("words")));
            }
            let words = found.concat();
            whole(&words).map_or_else(
                |_| {
                    let four = |w: &i64| {
                        i32::try_from(*w)
                            .expect("a number of 32 bits")
                            .to_le_bytes()
                    };
                    OwnRun::Text(words.iter().flat_map(four).collect())
                },
                OwnRun::Words,
            )
        };
        OwnRuns(
            batch
                .requests
                .iter()
                .flat_map(|r| inputs.iter().map(move |x| run((r, x))))
                .collect(),
        )
    }

    /// The runs, lent.
    pub fn lent(&self) -> Vec<RequestInputWords<'_>> {
        self.0.iter().map(OwnRun::lent).collect()
    }
}

/// The value of leaf `node` at step `step`, one number in place as the session has it.
pub fn value(step: usize, node: u64, elems: Vec<i64>) -> LeafValue {
    LeafValue {
        step,
        node: NodeIdData {
            base: NodeIx(node),
            sub: 0,
        },
        elems: if let [x] = elems[..] {
            Elems::one(x)
        } else {
            Elems::List(elems)
        },
    }
}

/// The pages of each of `rows` batch entries, none for an empty one.
pub fn listed(rows: usize, pages: &[Vec<u32>]) -> BatchPages<'_> {
    let mut all = BatchPages::whole(LentLists::new());
    pages.iter().for_each(|p| all.units.push_list(p));
    (pages.len()..rows).for_each(|_| all.units.push_list(&[]));
    all
}

/// One plan, opened as a session opens it.
pub struct PlanRecords<'a> {
    /// Its place in the deployment.
    pub q: usize,
    /// Where its inboxes and tables lie in a record's block.
    pub places: InvocationPlaces,
    /// The uploads that take its block to the GPUs.
    pub uploads: Vec<BlockUpload>,
    /// The deployment's contracts, whose events state the uploads' facts.
    pub contracts: &'a [ContractData],
    /// Its parameters.
    pub params: InvocationParams,
    /// The least and largest value of each.
    pub ranges: &'a [(i64, i64)],
    /// Its entry facts.
    pub entry: &'a [AssertData],
    /// What those say of client leaves.
    pub leaves: OpenedPlan,
    /// Where each leaf is read.
    pub at: Vec<(u64, usize)>,
    /// How its block is written. Nothing changes it once a record was built.
    pub writer: PlanBlockWriter,
    /// The plan's side with the block of its last record, from the first record on.
    kept: RefCell<Option<(BlockBuilder<NoWriter, NoTable>, PageMarks)>>,
}

/// What a record gives besides its rows.
#[derive(Clone, Copy)]
pub struct Given<'a> {
    /// The pages of each batched request.
    pub pages: &'a BatchPages<'a>,
    /// The leaves' values.
    pub values: &'a [LeafValue],
    /// The fed tokens.
    pub fed: &'a [FedToken<'a>],
    /// The rows' parents on the GPU and the kept steps, for a plan with a feed table.
    pub feed: Option<TokenFeed<'a>>,
}

impl<'a> PlanRecords<'a> {
    /// Plan `q` of `d`, for records of kind `kind`.
    ///
    /// # Errors
    /// What refused the plan.
    pub fn open(
        d: &'a DeploymentData,
        keys: &KeyParts,
        q: usize,
        kind: InvocationKind,
    ) -> Result<PlanRecords<'a>, String> {
        // A record that computes a value gives no output, and its plan is not asked for one, as the
        // engine opens it (`opened_plans`).
        let gives = !matches!(kind, InvocationKind::TakesValue);
        let places = open_places_of(d, q, gives, &mut CopyChains::of_plan(d, q), &mut 0)
            .map_err(|e| format!("{e:?}"))?;
        let uploads = open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0)
            .map_err(|e| format!("{e:?}"))?;
        let buffer_part = buffer_part_param_of(d)
            .map_err(|(q, x)| format!("fact {x} of plan {q} names another buffer part"))?;
        let params = open_params(&d.plans[q], keys, &places, kind, buffer_part)
            .map_err(|e| format!("{e:?}"))?;
        let fs = formats::<(), Codecs>(d).ok_or("a codec row with no format")?;
        let entry = d.plans[q].entry.as_slice();
        let leaves = open_plan(entry, &d.reference_graph, &fs, Ghost::assume_new())
            .map_err(|x| format!("entry fact {x}"))?;
        let writer = open_block_writer(d, q, &places, &leaves).map_err(|e| format!("{e:?}"))?;
        let at = leaf_places(entry, &leaves);
        let ranges = d.plans[q].frame.params.as_slice();
        Ok(PlanRecords {
            q,
            places,
            uploads,
            contracts: &d.contracts,
            params: params.ok_or("a plan of steps")?,
            ranges,
            entry,
            leaves,
            at,
            writer,
            kept: RefCell::new(None),
        })
    }

    /// The step of `keys` and `g`, as the checks take it.
    fn with<R>(
        &self,
        keys: &InvocationKeys<'_>,
        g: &Given<'_>,
        run: impl FnOnce(&CheckedStep<'_>) -> R,
    ) -> R {
        self.within(self.ranges, keys, g, run)
    }

    /// The same, for a plan whose parameters have these ranges.
    pub fn within<R>(
        &self,
        ranges: &[(i64, i64)],
        keys: &InvocationKeys<'_>,
        g: &Given<'_>,
        run: impl FnOnce(&CheckedStep<'_>) -> R,
    ) -> R {
        let runs = match keys {
            InvocationKeys::Tokens(batch) => OwnRuns::of(batch, &self.writer.leaves_plan, g.values),
            InvocationKeys::Last(_) => OwnRuns(vec![]),
        };
        let most = match keys {
            InvocationKeys::Tokens(batch) => most_of(batch),
            InvocationKeys::Last(_) => BatchNumbers::none(),
        };
        let leaves = LeafInputs {
            facts: self.entry,
            opened: &self.leaves,
            at: &self.at,
            runs: &runs.lent(),
            late: &[],
            values: g.values,
            env: Ghost::assume_new(),
            cx: Ghost::assume_new(),
        };
        // The sizes of the owner's store, as the plan was made for it. A session has them of its
        // request slots, with the proof that the rows' cells are their own.
        let table = self
            .places
            .cells
            .first()
            .map(|c| (c.at.cells, c.at.window.is_some()));
        let (cells, leave) = table.unwrap_or((1, false));
        let sizes = OwnedPages {
            cells,
            pages: 1,
            pages_may_leave: leave,
        };
        // A plan without a store of pages, as a value's is, is given none.
        let stores = usize::from(table.is_some());
        run(&CheckedStep {
            places: &self.places,
            params: &self.params,
            ranges,
            leaves: &leaves,
            uploads: BlockUploads {
                contracts: self.contracts,
                list: &self.uploads,
            },
            fed: g.fed,
            feed: g.feed,
            links: Ghost::assume_new(),
            keys,
            buffer_part: 0,
            pages: &std::slice::from_ref(g.pages)[..stores],
            words: &UnitWordsByStore::new(),
            aux_inputs: &[],
            owned: OwnedStores {
                pages: &[sizes][..stores],
                units: 0,
            },
            most,
        })
    }

    /// What a session keeps of the plan to write its blocks, or why it refuses the plan.
    ///
    /// # Errors
    /// A table that no column says, or a fact that a block does not meet as it is written.
    pub fn side(&self) -> Result<BlockBuilder<NoWriter, NoTable>, BlockBuilderFault> {
        let names = (&self.params.names, self.ranges.len(), [].as_slice());
        let uploads = BlockUploads {
            contracts: self.contracts,
            list: &self.uploads,
        };
        BlockBuilder::open(
            &self.writer,
            &self.places,
            &self.leaves,
            self.entry,
            names,
            &self.at,
            (&uploads, None, None::<PluginBlockTable<NoTable>>),
        )
    }

    /// `run` with the plan's side, opened at the first record and kept from one to the next, as a
    /// session keeps it.
    fn with_side<R>(
        &self,
        run: impl FnOnce(&mut BlockBuilder<NoWriter, NoTable>, &mut PageMarks) -> R,
    ) -> R {
        let mut kept = self.kept.borrow_mut();
        let open = || {
            (
                self.side()
                    .unwrap_or_else(|e| panic!("plan {} is not written: {e:?}", self.q)),
                PageMarks::new(),
            )
        };
        let (side, marks) = kept.get_or_insert_with(open);
        run(side, marks)
    }

    /// The plan has the block that its batches are written in: no refused step and no record keeps
    /// it.
    pub fn has_block(&self) -> bool {
        self.with_side(|side, _| side.is_home())
    }

    /// The step as a session makes it: a batch of token rows is written into the plan's own block,
    /// which is its side's again after it, a record of one request into `memory`, and read back.
    ///
    /// # Errors
    /// Why it is refused, and the memory with the bytes that are there then.
    pub fn build(
        &self,
        keys: &InvocationKeys<'_>,
        g: &Given<'_>,
        memory: Vec<u8>,
        table_state: &TableState,
    ) -> Result<(), (StepInvocationsFault, Vec<u8>)> {
        self.with(keys, g, |rows| match keys {
            InvocationKeys::Tokens(_) => self.with_side(|side, marks| {
                let made =
                    build_written_record(rows, &self.writer, side, marks, self.q, table_state);
                made.map(|c| back(side, c.into_block()))
                    .map_err(|e| (e, memory))
            }),
            InvocationKeys::Last(_) => build_one_request_record(
                rows,
                &self.writer,
                memory,
                table_state,
                &mut FactScratch::new(),
            )
            .map(|_| ()),
        })
    }

    /// The bytes of the step's block, which [`PlanRecords::build`] accepts. A record of one request
    /// gives its bytes to a submission alone, and a refused one gives them back: so it is built
    /// once more for a plan whose parameters have no value at all, which refuses it after its block
    /// was written.
    ///
    /// # Errors
    /// Why the step is refused.
    pub fn written(
        &self,
        keys: &InvocationKeys<'_>,
        g: &Given<'_>,
        table_state: &TableState,
    ) -> Result<Vec<u8>, StepInvocationsFault> {
        self.build(keys, g, vec![], table_state).map_err(|e| e.0)?;
        if let InvocationKeys::Tokens(_) = keys {
            let block = |side: &mut BlockBuilder<NoWriter, NoTable>, marks: &mut PageMarks| {
                self.with(keys, g, |rows| {
                    in_one(side, &self.writer, rows, marks, self.q).map(|c| {
                        let block = c.bytes().to_vec();
                        back(side, c.into_bytes());
                        block
                    })
                })
            };
            return self.with_side(block).map_err(StepInvocationsFault::Unmet);
        }
        let nothing = vec![(1, 0); self.ranges.len()];
        let again = |rows: &CheckedStep<'_>| {
            build_one_request_record(
                rows,
                &self.writer,
                vec![],
                table_state,
                &mut FactScratch::new(),
            )
        };
        match self.within(&nothing, keys, g, again) {
            Err((StepInvocationsFault::Range(_), block)) => Ok(block),
            Err((e, _)) => Err(e),
            Ok(_) => Err(StepInvocationsFault::Range(0)),
        }
    }

    /// Each inbox of the plan, with its bytes in `block`.
    pub fn inboxes<'b>(&'b self, block: &'b [u8]) -> impl Iterator<Item = (BufferIx, &'b [u8])> {
        self.places
            .parts
            .iter()
            .map(|p| (p.buffer, &block[p.start..p.end]))
    }
}

/// One request's rows in a record of tokens. Its last row gives an output.
#[derive(Clone, Copy, Debug)]
pub struct TokenRows<'a> {
    /// Its pages, the first places' first.
    pub pages: &'a [u32],
    /// Its places before the record.
    pub old: usize,
    /// Its new tokens. A request without one keeps its row.
    pub tokens: &'a [u32],
}

/// Every serving plan of a model of tokens, opened.
pub struct TokenBlocks<'a> {
    /// Per plan, with the batched requests it has room for. `None`: it runs no steps.
    plans: Vec<Option<(PlanRecords<'a>, usize)>>,
    table_state: TableState,
}

impl<'a> TokenBlocks<'a> {
    /// The plans of `p`, over a pool of `pool` pages.
    ///
    /// # Errors
    /// The plan that was refused, and why.
    pub fn open(p: &'a ReadPlans, pool: u32) -> Result<TokenBlocks<'a>, String> {
        let keys = key_parts(&p.deployment)?;
        let open = |(q, role): (usize, &PlanRole)| match role {
            PlanRole::Serving(class) => {
                let rows = usize::try_from(class.requests).map_err(|e| format!("plan {q}: {e}"))?;
                let o = PlanRecords::open(&p.deployment, &keys, q, InvocationKind::Tokens);
                o.map(|o| Some((o, rows)))
                    .map_err(|e| format!("plan {q}: {e}"))
            }
            _ => Ok(None),
        };
        let plans = p
            .plans
            .iter()
            .map(|o| &o.role)
            .enumerate()
            .map(open)
            .collect::<Result<_, _>>()?;
        Ok(TokenBlocks {
            plans,
            table_state: table(pool),
        })
    }

    /// The inboxes of the record of plan `q` with the requests `parts`, each step that gives an
    /// output with the settings `settings`: each buffer and its bytes.
    ///
    /// # Errors
    /// Why the record is refused.
    pub fn inboxes(
        &self,
        q: usize,
        parts: &[TokenRows<'_>],
        settings: &[i64],
    ) -> Result<Vec<(BufferIx, Vec<u8>)>, String> {
        let rows = parts.iter().map(|p| p.tokens.len()).sum();
        self.fed_inboxes(
            q,
            parts,
            settings,
            TokenFeed {
                ups: &vec![None; rows],
                prev: &[],
            },
        )
    }

    /// The same, where some token rows take their token from the last picks on the device, as
    /// `feed` says. A plan without a feed table has no such rows, and nothing of `feed` is written
    /// for it.
    ///
    /// # Errors
    /// Why the record is refused.
    pub fn fed_inboxes(
        &self,
        q: usize,
        parts: &[TokenRows<'_>],
        settings: &[i64],
        feed: TokenFeed<'_>,
    ) -> Result<Vec<(BufferIx, Vec<u8>)>, String> {
        let (o, rows) = self
            .plans
            .get(q)
            .and_then(Option::as_ref)
            .ok_or(format!("plan {q} runs no steps"))?;
        let (mut batch, mut values) = (
            Batch {
                requests: vec![],
                load: Ghost::assume_new(),
                held: Ghost::assume_new(),
            },
            vec![],
        );
        let mut first = 1;
        for p in parts {
            let count = p.tokens.len();
            let gives = OutputSteps::last(count, count > 0);
            batch.requests.push(BatchEntry {
                first,
                count,
                old: p.old,
                gives,
                way: None,
                chain: Ghost::assume_new(),
            });
            for (i, t) in p.tokens.iter().enumerate() {
                values.push(value(first + i, TOKEN, vec![i64::from(*t)]));
                values.push(value(first + i, PLACE, vec![(p.old + i) as i64]));
                if i + 1 == count {
                    values.push(value(first + i, SETTINGS, settings.to_vec()));
                }
            }
            first += count;
        }
        let lists: Vec<_> = parts.iter().map(|p| p.pages.to_vec()).collect();
        let pages = listed(*rows, &lists);
        let g = Given {
            pages: &pages,
            values: &values,
            fed: KNOWN,
            feed: o.places.feed.map(|_| feed),
        };
        let block = o.written(&InvocationKeys::Tokens(&batch), &g, &self.table_state);
        let block = block.map_err(|e| format!("plan {q}: {e:?}"))?;
        Ok(o.inboxes(&block)
            .map(|(b, bytes)| (b, bytes.to_vec()))
            .collect())
    }
}
