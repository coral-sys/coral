//! The H100's two kernels that carry a request's state from step to step, through the plan
//! verifier's `verify_contract`: the gated delta step and the short convolution, with the rows of
//! the store named by words that the host uploads for each record. A launch reads and writes the
//! rows of the live requests, so the check needs both ends of the range of their words. Each end
//! taken out has the store refused; said of the live requests alone it is enough. And the words
//! themselves: rows that a record may name pass the facts, and each wrong one is refused by them.
use crate::mi210_verify_contract::deployment;
use coral_kernel_h100::contracts::rows::recurrent_step::{conv_step, gated_delta_step};
use coral_test_plans::contracts::contract_of;
use coral_plan_ir::ids::{PlanIx, UnitIx};
use coral_plan_ir::refusal::Refusal;
use coral_plan_analysis::args::{DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_analysis::contract_check::LEAVES_BUFFER;
use coral_plan_verifier::verify::verify_contract;
use coral_plan_schema::data::{AssertWire, ContractWire, LinearWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_tester_facts::int_facts::ints_ok;
use std::collections::BTreeSet;

/// The lists that name rows of the store, the read ones and the written ones.
const ROW_WORDS: [&str; 2] = ["from", "to"];

/// A contract at a number of captured requests, with the bytes and the name of each buffer.
/// Parameter 0 is the live requests.
struct Step {
    name: &'static str,
    requests: usize,
    /// The rows of the store, row 0 included.
    store: usize,
    contract: ContractWire,
    bytes: Vec<i64>,
    buffers: Vec<&'static str>,
}

/// Row `$nth` of `$of`, a contract's module, at `$n` requests.
macro_rules! step {
    ($of:ident, $n:expr) => {
        step!($of, $n, 0)
    };
    ($of:ident, $n:expr, $nth:literal) => {{
        let variant = $of::variant($nth, ParamIxWire(0), $n).expect("the contract's row");
        let bytes = variant
            .bytes()
            .expect("sizes")
            .into_iter()
            .map(|(_, n, _)| n.expect("a sized buffer") as i64);
        Step {
            name: stringify!($of),
            requests: $n,
            store: variant.STORE,
            contract: variant.contract().expect("a contract"),
            bytes: bytes.collect(),
            buffers: variant
                .buffers()
                .expect("buffers")
                .into_iter()
                .map(|(_, name, _, _)| name)
                .collect(),
        }
    }};
}

/// The two for all heads, then for the half that one of two GPUs has.
fn steps(n: usize) -> [Step; 4] {
    [
        step!(gated_delta_step, n),
        step!(conv_step, n),
        step!(gated_delta_step, n, 1),
        step!(conv_step, n, 1),
    ]
}

impl Step {
    fn buffer(&self, name: &str) -> u64 {
        self.buffers
            .iter()
            .position(|b| *b == name)
            .expect("a buffer of that name") as u64
    }

    /// The check's answer on `contract` in this step's buffers: why it is refused, at which buffer,
    /// and its values.
    fn check(
        &self,
        contract: ContractWire,
    ) -> Result<(), (&'static str, Option<&'static str>, Vec<i64>)> {
        let d = deployment(
            contract_of(contract),
            self.bytes.clone(),
            vec![(1, self.requests as i64)],
        );
        let checked = verify_contract(&d, PlanIx(0), UnitIx(0));
        match checked {
            Ok(_) => Ok(()),
            Err(Refusal::Failed {
                cause,
                site,
                values,
                ..
            }) => Err((
                cause,
                site.buffer.map(|b| self.buffers[b.0 as usize]),
                values,
            )),
            Err(e) => panic!("{}: {e:?}", self.name),
        }
    }

    /// The list of row words that `a` bounds by a number, under no guard, and whether from below:
    /// for the live requests, for those past them, or for all.
    fn end(&self, a: &AssertWire) -> Option<(u64, bool)> {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = a
        else {
            return None;
        };
        let [(sign, word)] = &conclusion.words[..] else {
            return None;
        };
        let named = ROW_WORDS
            .iter()
            .any(|name| self.buffer(name) == word.buffer.0);
        (guards.is_empty() && named).then_some((word.buffer.0, *sign == 1))
    }

    /// Whether `a` says, of the word of every captured request that names a row, and under no
    /// guard, one end of its range in the store.
    fn is_range(&self, a: &AssertWire) -> bool {
        let AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = a
        else {
            return false;
        };
        let [(sign, word)] = &conclusion.words[..] else {
            return false;
        };
        let end = if *sign == 1 { 0 } else { self.store as i64 - 1 };
        let whole = LinearWire {
            constant: self.requests as i64,
            terms: vec![],
            stride_terms: vec![],
        };
        *bounds == [whole]
            && guards.is_empty()
            && conclusion.linear
                == LinearWire {
                    constant: end,
                    terms: vec![],
                    stride_terms: vec![],
                }
            && ROW_WORDS
                .iter()
                .any(|name| self.buffer(name) == word.buffer.0)
    }
}

#[test]
fn both_steps_pass_the_check() {
    for n in [1, 4, 32] {
        for s in steps(n) {
            assert_eq!(
                s.check(s.contract.clone()),
                Ok(()),
                "{} at {n} requests",
                s.name
            );
        }
    }
}

#[test]
fn each_end_of_a_rows_range_is_needed_and_the_live_requests_are_enough() {
    for s in steps(4) {
        let mut found = 0;
        for (e, event) in s.contract.events.iter().enumerate() {
            let ends: BTreeSet<_> = event
                .int_pre
                .iter()
                .filter(|a| s.is_range(a))
                .filter_map(|a| s.end(a))
                .collect();
            for end in &ends {
                let mut c = s.contract.clone();
                c.events[e].int_pre.retain(|a| s.end(a) != Some(*end));
                let (cause, buffer, _) = s.check(c).expect_err("a range with one end");
                assert_eq!(
                    (cause, buffer),
                    (LEAVES_BUFFER, Some("state")),
                    "{}: launch {e} without {end:?}",
                    s.name
                );
            }
            found += ends.len();
        }
        // The first launch is given both lists, the second the written rows.
        let ranges = 3;
        assert_eq!(found, 2 * ranges, "{}: two ends of {ranges} ranges", s.name);
        let (mut c, mut cut) = (s.contract.clone(), 0);
        for a in c
            .events
            .iter_mut()
            .flat_map(|e| &mut e.int_pre)
            .filter(|a| s.is_range(a))
        {
            if let AssertWire::AllHold { bounds, .. } = a {
                *bounds = vec![LinearWire {
                    constant: 0,
                    terms: vec![(1, VarWire::Param(ParamIxWire(0)))],
                    stride_terms: vec![],
                }];
                cut += 1;
            }
        }
        assert_eq!(
            (s.check(c), cut),
            (Ok(()), 2 * ranges),
            "{}: the ranges of the live requests alone",
            s.name
        );
    }
}

/// The words of four captured requests.
type Words = [i64; 4];

/// The contract's integer facts on these words with three live requests: whether all launches'
/// facts hold.
fn facts_hold(s: &Step, words: &[(&str, Words)]) -> bool {
    let base: Vec<_> = (0..s.bytes.len() as u64)
        .map(|b| DeviceAddr {
            device: 0,
            offset: b << 40,
        })
        .collect();
    let mut m = ByteMemory::empty();
    for (name, all) in words {
        let bytes = all.iter().flat_map(|w| (*w as i32).to_le_bytes()).collect();
        m.replace(base[s.buffer(name) as usize], bytes);
    }
    let args = RealArgs {
        ints: vec![3],
        base,
    };
    contract_of(s.contract.clone())
        .events
        .iter()
        .all(|e| ints_ok(&e.int_pre, &m, &args).is_ok())
}

#[test]
fn a_wrong_row_is_refused_by_the_facts_on_the_words() {
    for s in steps(4) {
        let (from, to, has, end) = ([2, 6, 4, 0], [1, 3, 5, 0], [1, 1, 1, 0], s.store as i64);
        let holds = |from: Words, to: Words, has: Words| {
            facts_hold(&s, &[("from", from), ("to", to), ("has", has)])
        };
        assert!(holds(from, to, has), "{}: right words", s.name);
        assert!(
            holds(to, to, has),
            "{}: each request works in place",
            s.name
        );
        assert!(
            holds(to, to, [1, 0, 1, 0]),
            "{}: a request's first step",
            s.name
        );
        assert!(
            holds([2, 2, 4, 0], to, has),
            "{}: two requests start from one kept state",
            s.name
        );
        assert!(
            holds([1, 6, 5, 0], to, has),
            "{}: some work in place, one takes over another row",
            s.name
        );
        assert!(
            holds([2, end - 1, 4, 0], [1, 3, end - 2, 0], has),
            "{}: the last rows of the store",
            s.name
        );
        for (why, from, to, has) in [
            ("a live request writes row 0", from, [1, 0, 5, 0], has),
            ("a live request names row 0 to read", [2, 0, 4, 0], to, has),
            ("two requests write one row", from, [1, 3, 3, 0], has),
            (
                "two requests work on one row",
                [1, 3, 3, 0],
                [1, 3, 3, 0],
                has,
            ),
            (
                "a request reads the row that another writes, above its own",
                [2, 5, 4, 0],
                to,
                has,
            ),
            (
                "a request reads the row that another writes, below its own",
                [2, 1, 4, 0],
                to,
                has,
            ),
            (
                "the lists are exchanged for two that start from one state",
                to,
                [2, 2, 4, 0],
                has,
            ),
            ("a row past the store is read", [2, end, 4, 0], to, has),
            ("a row past the store is written", from, [1, 3, end, 0], has),
            ("a row before the store is read", [2, -1, 4, 0], to, has),
            (
                "a request past the live ones reads a row",
                [2, 6, 4, 8],
                to,
                has,
            ),
            (
                "a request past the live ones writes a row",
                from,
                [1, 3, 5, 7],
                has,
            ),
            ("a word beside 0 and 1", from, to, [1, 2, 1, 0]),
        ] {
            assert!(!holds(from, to, has), "{}: {why}", s.name);
        }
    }
}

/// **Where both lists are one, the facts say what a request that keeps one row needs, no more and
/// no less**: of the live requests each has a row of the store other than row 0, and no two have
/// the same; the others name row 0. Asked of every list over the edges of the store.
#[test]
fn one_list_for_both_rows_is_a_request_that_works_in_place() {
    for s in steps(4) {
        let end = s.store as i64;
        let edges = [-1, 0, 1, 2, end - 1, end];
        let mut held = 0;
        for i in 0..edges.len().pow(4) {
            let unit: Words =
                std::array::from_fn(|k| edges[i / edges.len().pow(k as u32) % edges.len()]);
            let live = &unit[..3];
            let right = live.iter().all(|u| (1..end).contains(u))
                && live.iter().enumerate().all(|(k, u)| !live[..k].contains(u))
                && unit[3] == 0;
            assert_eq!(
                facts_hold(&s, &[("from", unit), ("to", unit), ("has", [1, 0, 1, 0])]),
                right,
                "{}: {unit:?}",
                s.name
            );
            held += usize::from(right);
        }
        assert_eq!(held, 6, "{}: the orders of three rows", s.name);
    }
}
