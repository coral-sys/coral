//! **What a unit may be asked by besides its first event's facts, for the check of its binding**
//! (`static_bindings::MoreFacts`). Two kinds:
//!
//! - The facts of its later events that hold where it starts (`start_facts::later_facts`). A unit
//!   on several GPUs has one event a GPU at least, and what an event asks speaks of its own GPU
//!   alone; so the facts about the second GPU's tables stand at the second event.
//! - **That the tables of two GPUs hold the same words** (`card_rows::same_tables`), for the tables
//!   that a mirrored port compares in its guards. No event can ask it, for none may speak of two
//!   GPUs. The units before left it: the tables were copied from one block. Where the plan does not
//!   show it the unit is refused by a cause of its own (`TABLES_APART`).
//!
//! The words of a pin have to be known to an event of the unit itself, so of the two kinds the
//! first alone counts for them (`MoreAsked::known`).
//!
//! The contract that asks for all of them behind the unit's own is a copy of the unit's, with the
//! first event's list made longer. It is made term by term, each with the meaning of its original
//! (`longer_contract`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    non_shorthand_field_patterns,
    reason = "Verus has no vec! literal, and it writes out the fields of a pattern"
)]
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::start_facts::*;
use crate::longer_contract::{add_copies, with_first_facts};
use coral_plan_analysis::start_facts::later_facts;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::card_rows::same_tables::find_same_facts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::same_tables::{is_same_fact, lemma_same_fact_holds};
use coral_plan_dataflow::fact_spans::{build_card_spans, FactSpans};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::fact_spans::spans_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::reach_values::mem_at;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_src::contracts_named;
#[cfg(verus_keep_ghost)]
use coral_plan_units::more_facts::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::static_bindings::lemma_unit_den;
use coral_plan_units::static_bindings::{MoreAsked, MoreFacts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;

verus! {

/// Why a unit is refused whose mirrored port compares two tables that the plan does not fill alike;
/// the values are the two buffers.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TABLES_APART: &'static str =
    "a mirrored port compares the tables of two devices, and the units before it are not shown to have filled both from one block";

/// What each unit of a deployment may be asked by.
pub struct AskedOfUnits<'a> {
    /// The deployment.
    pub d: &'a DeploymentData,
    /// For each plan where its facts hold and what its units copy; none where no mirrored port of
    /// it finds its members in tables.
    pub copies: Vec<Option<FactSpans>>,
}

impl<'a> AskedOfUnits<'a> {
    /// The facts of a deployment whose events name buffers of their own devices alone. `hands` ask
    /// the plans for theirs.
    pub fn of_deployment<H: CheckExecutor<'a>>(
        d: &'a DeploymentData,
        hands: &H,
        steps: &mut u64,
    ) -> (r: Result<AskedOfUnits<'a>, Refusal>)
        requires
            events_touch_own_devices(d.den()),
        ensures
            r matches Ok(more) ==> more.ready() && more.of() == *d,
    {
        let question = PlanCopies { d };
        let ghost asked = question;
        let copies = hands.every(question, d.plans.len(), steps)?;
        proof {
            reveal(all_answered);
            assert forall|q: int| 0 <= q < copies@.len() implies copies_stand(
                *d,
                q,
                #[trigger] copies@[q],
            ) by {
                assert(asked.answered(q, copies@[q]));
            }
        }
        Ok(AskedOfUnits { d, copies })
    }
}

/// `copies_stand`, asked of each plan: its answer is what the plan's units copy. No plan is refused
/// by it.
struct PlanCopies<'a> {
    d: &'a DeploymentData,
}

impl PerPartCheck for PlanCopies<'_> {
    type Output = Option<FactSpans>;

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        events_touch_own_devices(self.d.den())
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: Option<FactSpans>) -> bool {
        copies_stand(*self.d, p, yes)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<Option<FactSpans>, Refusal>) {
        if compares_tables(self.d, p) {
            Ok(Some(build_card_spans(self.d, p, steps)))
        } else {
            Ok(None)
        }
    }
}

/// The copies of plan `q` are those of a plan whose units name contracts.
// verus-lint: allow(no-new-open-spec): two conditions of one plan
pub open spec fn copies_stand(d: DeploymentData, q: int, x: Option<FactSpans>) -> bool {
    x matches Some(y) ==> contracts_named(d, q) && spans_ok(d, q, y)
}

/// Whether some mirrored port of the plan has a pinned coordinate, and every unit names a contract.
fn compares_tables(d: &DeploymentData, q: usize) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> contracts_named(*d, q as int),
{
    let mut some = false;
    for u in 0..d.plans[q].units.len()
        invariant
            q < d.plans@.len(),
            forall|i: int|
                0 <= i < u ==> (#[trigger] d.plans@[q as int].units@[i]).contract.0
                    < d.contracts@.len(),
    {
        let c = d.plans[q].units[u].contract.0;
        if c >= d.contracts.len() as u64 {
            return false;
        }
        let k = &d.contracts[c as usize];
        let mut p: usize = 0;
        while p < k.inputs.len()
            decreases k.inputs@.len() - p,
        {
            if k.inputs[p].mirror.is_some() && k.inputs[p].pin.is_some() {
                some = true;
            }
            p += 1;
        }
    }
    proof {
        reveal(contracts_named);
    }
    some
}

impl MoreFacts for AskedOfUnits<'_> {
    open spec fn of(&self) -> DeploymentData {
        *self.d
    }

    open spec fn ready(&self) -> bool {
        events_touch_own_devices(self.d.den()) && self.copies@.len() == self.d.plans@.len()
            && forall|q: int|
            0 <= q < self.copies@.len() ==> copies_stand(*self.d, q, #[trigger] self.copies@[q])
    }

    fn more(&self, q: usize, u: usize, steps: &mut u64) -> (r: Result<Option<MoreAsked>, Refusal>) {
        let d = self.d;
        let c = d.plans[q].units[u].contract.0;
        let n = d.contracts.len();
        assert(c < n);
        let k = &d.contracts[c as usize];
        if k.events.is_empty() {
            return Ok(None);
        }
        let later = later_facts(k, steps);
        let same = match self.same_facts(q, u, steps) {
            Ok(same) => same,
            Err((a, b)) => {
                let site = Site {
                    plan: Some(q as u64),
                    unit: Some(UnitIx(u as u64)),
                    contract: Some(ContractIx(c)),
                    ..Site::none()
                };
                let mut values: Vec<i64> = Vec::new();
                values.push(a as i64);
                values.push(b as i64);
                return Err(
                    Refusal::Failed { rule: Rule::Bindings, cause: TABLES_APART, site, values },
                );
            },
        };
        if later.is_empty() && same.is_empty() {
            return Ok(None);
        }
        let own = &k.events[0].int_pre;
        let Some(known) = joined(own, &later) else {
            return Ok(None);
        };
        let Some(asks) = joined(&known, &same) else {
            return Ok(None);
        };
        let Some(y) = with_first_facts(k, asks) else {
            return Ok(None);
        };
        let ghost more = asserts_den(later@) + asserts_den(same@);
        proof {
            let (dd, mine) = (d.den(), asserts_den(k.events@[0].int_pre@));
            let (a, b) = (asserts_den(later@), asserts_den(same@));
            lemma_unit_den(*d, q as int, u as int);
            lemma_first_asks(*k);
            lemma_all_first(k.den(), mine, a);
            lemma_first_events_there(dd, q as nat, u as int, a);
            lemma_first_events_there(dd, q as nat, u as int, mine + a);
            lemma_there_both(dd, q as nat, u as int, a, b);
            lemma_asked_by_first(k.den(), mine + a);
            assert((mine + a) + b =~= mine + (a + b));
            reveal(MoreAsked::stands);
        }
        Ok(Some(MoreAsked { k: y, more: Ghost(more), known }))
    }
}

impl AskedOfUnits<'_> {
    /// That the tables which the unit's mirrored ports compare hold the same words; or two that are
    /// not shown to.
    fn same_facts(&self, q: usize, u: usize, steps: &mut u64) -> (r: Result<
        Vec<AssertData>,
        (u64, u64),
    >)
        requires
            self.ready() && q < self.d.plans@.len() && u < self.d.plans@[q as int].units@.len(),
        ensures
            r matches Ok(fs) ==> there(self.d.den(), q as nat, u as int, asserts_den(fs@)),
    {
        let ghost (dd, n) = (self.d.den(), q as nat);
        let Some(x) = &self.copies[q] else {
            let none: Vec<AssertData> = Vec::new();
            proof {
                assert(copies_stand(*self.d, q as int, self.copies@[q as int]));
                lemma_all_there(dd, n, u as int, none@);
            }
            return Ok(none);
        };
        assert(copies_stand(*self.d, q as int, self.copies@[q as int]));
        let fs = find_same_facts(self.d, q, u, x, steps)?;
        proof {
            lemma_all_there(dd, n, u as int, fs@);
        }
        Ok(fs)
    }
}

/// Facts of this kind hold where the unit starts.
proof fn lemma_all_there(d: Deployment, q: nat, u: int, fs: Seq<AssertData>)
    requires
        forall|i: int| 0 <= i < fs.len() ==> is_same_fact(d, q, u, (#[trigger] fs[i]).den()),
    ensures
        there(d, q, u, asserts_den(fs)),
{
    assert forall|st: PlanInvocation|
        #![trigger invocation_shape_ok(d, st)]
        st.plan == q && 0 <= u < st.units.len() && invocation_shape_ok(d, st) && invocation_args_ok(
            d,
            st,
        ) && int_entry_holds(d, st) && events_physical_ok(d, st) && events_int_pre(
            d,
            st,
        ) implies ints_hold(asserts_den(fs), entry(st.units[u]), st.args) by {
        assert forall|i: int| 0 <= i < asserts_den(fs).len() implies !(asserts_den(fs)[i] is Stores)
            && holds(
            no_codecs(),
            entry(st.units[u]),
            st.args,
            IMap::empty(),
            #[trigger] asserts_den(fs)[i],
            IMap::empty(),
        ) by {
            let f = fs[i].den();
            assert(is_same_fact(d, q, u, f));
            lemma_same_fact_holds(d, st, u, f);
            assert(mem_at(st, u) == entry(st.units[u])) by {
                reveal(mem_at);
            }
        }
    }
    reveal(there);
}

/// Copies of the facts of both lists, one list behind the other.
fn joined(a: &Vec<AssertData>, b: &Vec<AssertData>) -> (r: Option<Vec<AssertData>>)
    ensures
        r matches Some(x) ==> asserts_den(x@) == asserts_den(a@) + asserts_den(b@),
{
    let mut x: Vec<AssertData> = Vec::new();
    if !add_copies(a, &mut x) || !add_copies(b, &mut x) {
        return None;
    }
    assert(asserts_den(x@) =~= asserts_den(a@) + asserts_den(b@));
    Some(x)
}

/// Two such lists are one.
proof fn lemma_all_first(k: KernelContract, a: Seq<MemAssert>, b: Seq<MemAssert>)
    requires
        of_first_events(k, a) && of_first_events(k, b),
    ensures
        of_first_events(k, a + b),
{
    reveal(of_first_events);
    let fs = a + b;
    assert forall|x: int| 0 <= x < fs.len() implies asks_first(k, #[trigger] fs[x]) by {
        if x < a.len() {
            assert(fs[x] == a[x]);
        } else {
            assert(fs[x] == b[x - a.len()]);
        }
    }
}

/// Such facts are asked by events of the contract.
proof fn lemma_asked_by_first(k: KernelContract, fs: Seq<MemAssert>)
    requires
        of_first_events(k, fs),
    ensures
        asked_by(k, fs),
{
    reveal(of_first_events);
    reveal(asked_by);
    assert forall|x: int| 0 <= x < fs.len() implies asks(k, #[trigger] fs[x]) by {
        assert(asks_first(k, fs[x]));
        reveal(asks_first);
        reveal(asks);
    }
}

} // verus!
