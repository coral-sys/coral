//! The contracts of a prompt taken in chunks, through the plan verifier's `verify_contract`: the
//! convolution and the gated delta rule over runs of rows, on an H100. It asks that every launch
//! stays in its buffers, that no two write one place, that the facts name every row of the store,
//! and that a row's operand goes on from the row before it.
use crate::mi210_verify_contract::deployment;
use coral_kernel_h100::contracts::rows::recurrent_runs as h100;
use coral_test_plans::contracts::contract_of;
use coral_plan_ir::ids::{PlanIx, UnitIx};
use coral_plan_analysis::args::{DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_verifier::verify::verify_contract;
use coral_plan_schema::data::ContractWire;
use coral_plan_schema::ids::ParamIxWire;
use coral_tester_facts::int_facts::ints_ok;

/// A contract at a number of captured rows and requests, with the length of its store, and the
/// bytes and the name of each buffer.
struct SizedContract {
    name: &'static str,
    recurrent_states: i64,
    contract: ContractWire,
    bytes: Vec<i64>,
    buffers: Vec<&'static str>,
}

/// Row `$nth` of `$on::$of`, a contract's module, at `$rows` rows and `$requests` requests.
/// Parameter 0 is the live rows, 1 the live requests.
macro_rules! runs {
    ($on:ident::$of:ident, $rows:expr, $requests:expr) => {
        runs!($on::$of, 0, $rows, $requests)
    };
    ($on:ident::$of:ident, $nth:expr, $rows:expr, $requests:expr) => {{
        let variant = $on::$of::variant($nth, ParamIxWire(0), $rows, ParamIxWire(1), $requests)
            .expect("a row of the contract");
        let bytes = variant
            .bytes()
            .expect("sizes")
            .into_iter()
            .map(|(_, n, _)| n.expect("a sized buffer") as i64);
        SizedContract {
            name: concat!(stringify!($on), " ", stringify!($of)),
            recurrent_states: variant.STORE as i64,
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

/// The two contracts.
fn all(rows: usize, requests: usize) -> [SizedContract; 2] {
    [
        runs!(h100::conv_runs_step, rows, requests),
        runs!(h100::gated_delta_prompt, rows, requests),
    ]
}

#[test]
fn the_runs_contracts_pass_the_check() {
    let mut refused = Vec::new();
    let sizes = [(256, 4), (1, 1), (64, 32), (2048, 32)];
    let wide = [
        runs!(h100::conv_runs_step, 1, 4096, 32),
        runs!(h100::gated_delta_prompt, 0, 4096, 32),
    ];
    let of_all = sizes.map(|(rows, requests)| (rows, requests, Vec::from(all(rows, requests))));
    for (rows, requests, contracts) in of_all.into_iter().chain([(4096, 32, Vec::from(wide))]) {
        for r in contracts {
            let d = deployment(
                contract_of(r.contract),
                r.bytes,
                vec![(1, rows as i64), (1, requests as i64)],
            );
            if let Err(e) = verify_contract(&d, PlanIx(0), UnitIx(0)) {
                refused.push(format!(
                    "{} at {rows} rows of {requests} requests: {e:?}; buffers {:?}",
                    r.name, r.buffers
                ));
            }
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// The words that the host uploads for a step: 200 of 256 rows, three live requests of four with
/// runs of 1, 100 and 99 rows. Request 1 has no state yet, request 2 works in place, and request 0
/// starts from a row that stays whole.
#[derive(Clone)]
struct Words {
    starts: Vec<i64>,
    from: Vec<i64>,
    to: Vec<i64>,
    has: Vec<i64>,
    /// Where each run's blocks begin in the list, and the list: the run and the place in it.
    first: Vec<i64>,
    list: Vec<(i64, i64)>,
}

/// The right words, with the runs cut into blocks of `block` rows. A place of the list that names
/// none has -1 twice, or where `after`, run 0 and the block after its last.
fn right(starts: Vec<i64>, block: i64, places: usize, after: bool) -> Words {
    let (mut first, mut list) = (vec![0], vec![]);
    for r in 0..4 {
        let blocks = (starts[r + 1] - starts[r] + block - 1) / block;
        list.extend((0..blocks).map(|b| (r as i64, b)));
        first.push(list.len() as i64);
    }
    list.resize(places, if after { (0, first[1]) } else { (-1, -1) });
    let (from, to) = (vec![7, 3, 32, 0], vec![2, 3, 32, 0]);
    Words {
        starts,
        from,
        to,
        has: vec![1, 0, 1, 0],
        first,
        list,
    }
}

/// One word table as the host fills it: its name, its place among the contract's buffers, and its
/// bytes.
struct Table {
    name: &'static str,
    place: usize,
    bytes: Vec<u8>,
}

impl SizedContract {
    /// Whether the host lists the blocks of the runs for it. FlashInfer's rule on the H100 finds
    /// them by the runs' starts alone.
    fn listed(&self) -> bool {
        self.buffers.contains(&"batch")
    }

    /// The word tables that the host fills with `w`.
    fn tables(&self, w: &Words) -> Vec<Table> {
        let (runs, places): (Vec<i64>, Vec<i64>) = w.list.iter().copied().unzip();
        let all = [
            ("starts", w.starts.clone()),
            ("from", w.from.clone()),
            ("to", w.to.clone()),
            ("has", w.has.clone()),
            ("blocks_from", w.first.clone()),
            ("batch", runs),
            ("chunk", places),
        ];
        let mut out = vec![];
        for (name, words) in all {
            let Some(place) = self.buffers.iter().position(|x| *x == name) else {
                continue;
            };
            let width = self.bytes[place] as usize / words.len();
            assert_eq!(
                width * words.len(),
                self.bytes[place] as usize,
                "{}: {name}",
                self.name
            );
            let bytes = words
                .iter()
                .flat_map(|x| x.to_le_bytes()[..width].to_vec())
                .collect();
            out.push(Table { name, place, bytes });
        }
        assert!(
            out.len() >= 4,
            "{}: {} of its word buffers are known here",
            self.name,
            out.len()
        );
        out
    }

    /// Whether all launches' facts hold on `w`.
    fn holds(&self, w: &Words) -> bool {
        let base: Vec<_> = (0..self.bytes.len() as u64)
            .map(|b| DeviceAddr {
                device: 0,
                offset: b << 40,
            })
            .collect();
        let mut m = ByteMemory::empty();
        for t in self.tables(w) {
            m.replace(base[t.place], t.bytes);
        }
        let args = RealArgs {
            ints: vec![w.starts[4], 3],
            base,
        };
        contract_of(self.contract.clone())
            .events
            .iter()
            .all(|e| ints_ok(&e.int_pre, &m, &args).is_ok())
    }
}

/// The convolution cuts runs into blocks of 8 rows; of the gated delta rule's nobody asks the host.
fn cut(r: &SizedContract, starts: Vec<i64>) -> Words {
    let conv = r.name.ends_with("conv_runs_step");
    if conv {
        right(starts, 8, 288, false)
    } else {
        right(starts, 64, 64, true)
    }
}

/// All lists of `n` numbers in `from..to`.
fn every(n: usize, from: i64, to: i64) -> impl Iterator<Item = Vec<i64>> {
    let base = to - from;
    (0..base.pow(n as u32)).map(move |k| {
        (0..n as u32)
            .map(|i| from + k / base.pow(i) % base)
            .collect()
    })
}

/// **The facts about the block lists take what the plain rule takes**: "place `begins[r] + c`, if
/// it lies before `begins[r + 1]`, holds run `r` and block `c`", asked of every place, run and
/// block. The contracts leave the block out, since it is the place less `begins[r]`: a check walks
/// them at every step. Here every table of begins of 2 runs and every list of 3 places.
#[test]
fn a_list_is_right_by_place_and_run_alone() {
    const PLACES: i64 = 3;
    let (mut lists, mut right) = (0, 0);
    for begins in every(3, 0, 5) {
        let runs = [(begins[0], begins[1]), (begins[1], begins[2])];
        for run in every(PLACES as usize, -1, 3) {
            for block in every(PLACES as usize, -1, 4) {
                let holds = |b: i64, r: usize, c: i64| {
                    run[b as usize] == r as i64 && block[b as usize] == c
                };
                let by_block = runs.iter().enumerate().all(|(r, (from, to))| {
                    (0..PLACES)
                        .all(|b| (0..PLACES).all(|c| b != from + c || b >= *to || holds(b, r, c)))
                });
                let by_place = runs.iter().enumerate().all(|(r, (from, to))| {
                    (0..PLACES).all(|b| b < *from || b >= *to || holds(b, r, b - from))
                });
                assert_eq!(by_block, by_place, "{begins:?} {run:?} {block:?}");
                (lists, right) = (lists + 1, right + usize::from(by_block));
            }
        }
    }
    assert!(right > 0 && right < lists, "{right} of {lists}");
}

/// Each word of a place that is used is pinned: another run or another block there is refused, by
/// the contracts' own facts.
#[test]
fn each_used_place_holds_its_run_and_its_block() {
    let listed: Vec<SizedContract> = all(256, 4)
        .into_iter()
        .filter(SizedContract::listed)
        .collect();
    assert_eq!(listed.len(), 1);
    for r in listed {
        let good = cut(&r, vec![0, 1, 101, 200, 200]);
        for place in 0..good.first[4] as usize {
            for (run, block) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let mut w = good.clone();
                w.list[place] = (w.list[place].0 + run, w.list[place].1 + block);
                assert!(
                    !r.holds(&w),
                    "{}: place {place} holds {:?}",
                    r.name,
                    w.list[place]
                );
            }
        }
    }
}

/// Both layers of a model keep their states in stores of the same requests, and a store has one
/// buffer for a name. So a name that the two contracts of a device share is one table, with the
/// same bytes for the same runs.
#[test]
fn a_name_in_both_contracts_is_one_table() {
    for pair in all(256, 4).chunks(2) {
        let [conv, delta] = pair else {
            panic!("two contracts of a device")
        };
        let runs = vec![0, 1, 101, 200, 200];
        let (blocks, chunks) = (cut(conv, runs.clone()), cut(delta, runs));
        assert!(conv.holds(&blocks) && delta.holds(&chunks));
        let own = delta.tables(&chunks);
        let mut shared = vec![];
        for t in conv.tables(&blocks) {
            if let Some(same) = own.iter().find(|x| x.name == t.name) {
                assert!(
                    t.bytes == same.bytes,
                    "`{}` is one table in {} and another in {}",
                    t.name,
                    conv.name,
                    delta.name
                );
                shared.push(t.name);
            }
        }
        assert_eq!(
            shared,
            ["starts", "from", "to", "has"],
            "{} and {}",
            conv.name,
            delta.name
        );
    }
}

/// What a plant does to the words; the number is how many places of the list are used.
type Plant = fn(&mut Words, usize);

#[test]
fn a_wrong_word_is_refused_by_the_facts() {
    for r in all(256, 4) {
        let good = cut(&r, vec![0, 1, 101, 200, 200]);
        assert!(r.holds(&good), "{}: right words", r.name);
        let used = good.first[4] as usize;
        let mut plants: Vec<(&str, Plant)> = vec![
            ("a row in no run", |w, _| {
                w.starts = vec![0, 1, 101, 199, 200]
            }),
            ("the runs begin after row 0", |w, _| w.starts[0] = 1),
            ("a run ends before it begins", |w, _| {
                w.starts = vec![0, 101, 1, 200, 200]
            }),
            ("a request reads the row that another writes", |w, _| {
                w.from[0] = 3
            }),
            ("two requests write one row", |w, _| w.to[1] = 2),
            ("a live request writes row 0", |w, _| w.to[0] = 0),
            ("a live request names row 0 to read", |w, _| w.from[0] = 0),
            ("a request past the live ones writes a row", |w, _| {
                w.to[3] = 9
            }),
            ("a request past the live ones reads a row", |w, _| {
                w.from[3] = 9
            }),
            ("the largest number as the written row", |w, _| {
                w.to[0] = i64::from(i32::MAX)
            }),
            ("the largest number as the read row", |w, _| {
                w.from[0] = i64::from(i32::MAX)
            }),
            ("-1 as the written row", |w, _| w.to[0] = -1),
            ("-1 as the read row", |w, _| w.from[0] = -1),
            ("a flag that is no flag", |w, _| w.has[0] = 2),
        ];
        let of_the_list: [(&str, Plant); 3] = [
            ("a run's last block is left out", |w, used| {
                w.list[used - 1] = w.list[used]
            }),
            ("two places name one block", |w, _| w.list[2] = w.list[1]),
            ("a place that is not used names a block", |w, used| {
                w.list[used] = (2, 0)
            }),
        ];
        plants.extend(of_the_list.into_iter().filter(|_| r.listed()));
        for (why, plant) in plants {
            let mut w = good.clone();
            plant(&mut w, used);
            assert!(!r.holds(&w), "{}: {why}", r.name);
        }
        // The place after the last state may not be named, to write or to read; the last may, by
        // the request that works in place.
        for (from, to) in [(0, r.recurrent_states), (r.recurrent_states, 0)] {
            let mut w = good.clone();
            (w.from[0], w.to[0]) = (w.from[0].max(from), w.to[0].max(to));
            assert!(
                !r.holds(&w),
                "{}: request 0 reads {} and writes {}",
                r.name,
                w.from[0],
                w.to[0]
            );
        }
        let mut w = good.clone();
        (w.from[2], w.to[2]) = (r.recurrent_states - 1, r.recurrent_states - 1);
        assert!(r.holds(&w), "{}: the last state", r.name);
    }
}

/// Every other word is right: the list names each block, and the runs follow one another. But
/// request 0 is live and has no row, so no row would leave its state.
#[test]
fn a_live_request_without_a_row_is_refused() {
    for r in all(256, 4) {
        assert!(!r.holds(&cut(&r, vec![0, 0, 100, 200, 200])), "{}", r.name);
    }
}

/// How far a right kernel may drift from the exact run was measured on up to 4,096 rows, so the
/// gated delta rule takes no larger step.
#[test]
fn a_step_longer_than_was_measured_is_refused() {
    for (rows, good) in [(4096, true), (4097, false)] {
        let of = |r: &SizedContract| r.name.ends_with("gated_delta_prompt");
        let r = all(rows, 4).into_iter().find(of).expect("the rule");
        assert_eq!(
            r.holds(&cut(&r, vec![0, 1, 101, 200, 200])),
            good,
            "{} at {rows} rows",
            r.name
        );
    }
}

/// **The convolution's list is long enough for the fullest step of a class, and that of row 0 not
/// for 4,096 rows**: 32 requests whose last blocks hold one row each, and all other rows in whole
/// blocks.
#[test]
fn a_step_of_4096_rows_has_a_list_of_its_own() {
    let most = |rows: usize| (rows - 32) / 8 + 32;
    let places = |r: SizedContract| {
        let at = r
            .buffers
            .iter()
            .position(|x| *x == "batch")
            .expect("a list");
        (r.bytes[at] / 4) as usize
    };
    for (rows, nth) in [(64, 0), (512, 0), (2048, 0), (4096, 1)] {
        assert!(
            most(rows) <= places(runs!(h100::conv_runs_step, nth, rows, 32)),
            "{rows} rows"
        );
    }
    assert!(most(4096) > places(runs!(h100::conv_runs_step, 0, 4096, 32)));
}
