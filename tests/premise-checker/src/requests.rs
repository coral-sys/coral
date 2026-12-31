//! The premises that join a run to its requests. Three accounts of one run meet here: what each
//! client sent and got (the test's own), the engine's step table (read from the session's handle
//! after each record), and the leaf values and bytes that the engine handed the device (the batches
//! and the uploads). Plain-Rust copies, as in `mirrors`: they find a false premise on a real run
//! and prove nothing.
//!
//! A request's steps are its chain on the input edge. A step takes in the client's row at its
//! position while its position is inside the input; after that, the row the engine fed it, if any
//! (a refinement round takes in none).
use crate::batches::{LaidBatch, RecordSeen};
use crate::mirrors::Digest;
use coral_collections::ragged::Ragged;
use std::collections::{BTreeMap, HashMap, HashSet};

/// One step, as the engine's step table has it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepSeen {
    /// Its number in the run.
    pub number: usize,
    /// Its parent on the input edge.
    pub parent: Option<usize>,
    /// Its request.
    pub req: u64,
    /// The steps before it on its chain.
    pub position: usize,
    /// The row the engine fed it.
    pub fed: Option<Vec<u8>>,
}

/// One accepted record's steps.
#[derive(Clone, Debug, Default)]
pub struct AcceptedSeen {
    /// The place of its batch among those laid out.
    pub batch: usize,
    /// Its steps, in the order of the batch's rows.
    pub steps: Vec<StepSeen>,
}

/// One output given to its client.
#[derive(Clone, Debug, Default)]
pub struct DeliveredSeen {
    /// The request it was given to.
    pub req: u64,
    /// The step that gave it.
    pub step: usize,
    /// Its bytes, as the client's stream carries them.
    pub bytes: Vec<u8>,
    /// Every record up to its own had finished.
    pub finished: bool,
}

/// One client: what it sent, and what it got.
#[derive(Clone, Debug)]
pub struct ClientSeen {
    /// The rows it sent.
    pub input: Ragged<u8>,
    /// The bytes that its request-wide leaf must have at each of its steps, if the rule has one.
    pub settings: Option<Vec<u8>>,
    /// The bytes of each chunk it got.
    pub got: Ragged<u8>,
}

impl ClientSeen {
    /// The row it sent for position `x` of its request, if that is inside its input.
    fn sent(&self, x: usize) -> Option<&[u8]> {
        self.input.iter().nth(x)
    }
}

/// Where the rule and the plans keep what these premises read.
#[derive(Clone, Debug, Default)]
pub struct LeafPlaces {
    /// The input leaf's node.
    pub input: u64,
    /// The leaf whose value is the step's position (`ByPlace`), if the rule has one.
    pub place: Option<u64>,
    /// The leaf whose value is the request's own (`ByRequestLocal`), if the rule has one.
    pub request: Option<u64>,
    /// By plan, the input leaf's first byte in the block.
    pub in_block: BTreeMap<usize, usize>,
    /// A first output step takes in the input's last row (a token rule), or comes after it.
    pub input_first: bool,
}

/// What the mirrors of this module read.
#[derive(Clone, Debug, Default)]
pub struct RequestRun {
    /// The accepted records, in order.
    pub accepted: Vec<AcceptedSeen>,
    /// Every batch laid out.
    pub batches: Vec<LaidBatch>,
    /// The run's records, from its recording.
    pub records: Vec<RecordSeen>,
    /// The outputs given, in order.
    pub delivered: Vec<DeliveredSeen>,
    /// The clients, by request.
    pub clients: BTreeMap<u64, ClientSeen>,
    /// The leaves.
    pub leaves: LeafPlaces,
    /// The rule streams a request's last output only (a refined block), not each one.
    pub streams_last: bool,
}

/// How often a run gave these premises something to judge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestsSeen {
    /// Requests with a step.
    pub requests: usize,
    /// Steps that take in a client's row.
    pub client: usize,
    /// Steps that take in a fed row.
    pub fed: usize,
    /// Steps that take in none.
    pub bare: usize,
    /// Steps on a request's chain that another request ran.
    pub shared: usize,
    /// Outputs delivered.
    pub delivered: usize,
    /// Requests whose client got fewer outputs than another (it left, or the run stopped).
    pub short: usize,
}

type Values = HashMap<(usize, u64), Vec<u8>>;

impl RequestRun {
    fn steps(&self) -> impl Iterator<Item = &StepSeen> {
        self.accepted.iter().flat_map(|a| &a.steps)
    }

    fn table(&self) -> HashMap<usize, &StepSeen> {
        self.steps().map(|s| (s.number, s)).collect()
    }

    /// The value handed over for each step and leaf node. `Err`: a record's steps are not its
    /// batch's.
    fn values(&self) -> Result<Values, String> {
        let mut out = HashMap::new();
        for (k, a) in self.accepted.iter().enumerate() {
            let b = self
                .batches
                .get(a.batch)
                .ok_or(format!("accepted record {k} has no batch"))?;
            let at: Vec<(usize, usize)> = b
                .rows
                .iter()
                .enumerate()
                .flat_map(|(s, w)| (0..w.steps).map(move |i| (s, i)))
                .collect();
            if at.len() != a.steps.len() {
                return Err(format!(
                    "accepted record {k}: {} steps, and its batch has {}",
                    a.steps.len(),
                    at.len()
                ));
            }
            for ((s, i), step) in at.into_iter().zip(&a.steps) {
                let w = &b.rows[s];
                if step.position as u64 != w.before + i as u64 {
                    return Err(format!(
                        "accepted record {k} row {s}: {step:?} is not the batch's position {}",
                        w.before + i as u64
                    ));
                }
                for l in &w.leaves {
                    if let Some(row) = l.values.iter().nth(i) {
                        out.insert((step.number, l.node), row.to_vec());
                    }
                }
            }
        }
        Ok(out)
    }

    fn client(&self, q: u64) -> Result<&ClientSeen, String> {
        self.clients
            .get(&q)
            .ok_or(format!("request {q} is no client's"))
    }

    /// The row that step `s` must take in: the client's at its position, else the fed one.
    fn row(&self, s: &StepSeen) -> Result<Option<Vec<u8>>, String> {
        let c = self.client(s.req)?;
        Ok(c.sent(s.position)
            .map(<[u8]>::to_vec)
            .or_else(|| s.fed.clone()))
    }

    /// Step `s`'s chain on the input edge, from its first step.
    fn chain<'t>(
        &self,
        t: &HashMap<usize, &'t StepSeen>,
        s: &'t StepSeen,
    ) -> Result<Vec<&'t StepSeen>, String> {
        let mut out = vec![s];
        while out[out.len() - 1].position > 0 {
            let x = out[out.len() - 1];
            let p = x
                .parent
                .and_then(|p| t.get(&p))
                .filter(|p| p.position + 1 == x.position && p.number < x.number);
            out.push(p.ok_or(format!(
                "step {} (request {}, position {}) has no parent before it in the table: {:?}",
                x.number, x.req, x.position, x.parent
            ))?);
        }
        out.reverse();
        Ok(out)
    }

    /// What the run gave to judge.
    pub fn seen(&self) -> RequestsSeen {
        let mut n = RequestsSeen {
            delivered: self.delivered.len(),
            ..RequestsSeen::default()
        };
        let (t, mut reqs, mut shared) = (self.table(), HashSet::new(), HashSet::new());
        for s in self.steps() {
            reqs.insert(s.req);
            let inside = self
                .clients
                .get(&s.req)
                .is_some_and(|c| s.position < c.input.rows());
            *(if inside {
                &mut n.client
            } else if s.fed.is_some() {
                &mut n.fed
            } else {
                &mut n.bare
            }) += 1;
            let of = self.chain(&t, s).unwrap_or_default();
            shared.extend(
                of.into_iter()
                    .filter(|x| x.req != s.req)
                    .map(|x| (s.req, x.number)),
            );
        }
        let most = self
            .clients
            .values()
            .map(|c| c.got.rows())
            .max()
            .unwrap_or(0);
        (n.requests, n.shared) = (reqs.len(), shared.len());
        n.short = self
            .clients
            .values()
            .filter(|c| c.got.rows() < most)
            .count();
        n
    }
}

/// `run_agrees`: a step has a value at the input leaf exactly when it takes in a row, and the value
/// is that row: the client's own, or the fed one, which the engine fed exactly past the input.
fn agrees(r: &RequestRun) -> Result<(), String> {
    let v = r.values()?;
    for s in r.steps() {
        let (row, has) = (r.row(s)?, v.get(&(s.number, r.leaves.input)));
        if has != row.as_ref() {
            return Err(format!(
                "step {} (request {}, position {}) was handed {has:?}, and takes in {row:?}",
                s.number, s.req, s.position
            ));
        }
        if s.fed.is_some() && s.position < r.client(s.req)?.input.rows() {
            return Err(format!(
                "step {} (request {}) is inside the input and was fed",
                s.number, s.req
            ));
        }
    }
    Ok(())
}

/// `fed_at_input`, the part a run shows: a fed row is a step's of the table, handed over at the
/// input leaf, and is what the request was given last: the output delivered at the step's parent.
fn fed(r: &RequestRun) -> Result<(), String> {
    let v = r.values()?;
    let given: HashMap<usize, &DeliveredSeen> = r.delivered.iter().map(|d| (d.step, d)).collect();
    for s in r.steps() {
        let Some(row) = &s.fed else { continue };
        if v.get(&(s.number, r.leaves.input)) != Some(row) {
            return Err(format!(
                "step {} (request {}): its fed row is not at the input leaf",
                s.number, s.req
            ));
        }
        // An output and a row may be integers of two widths: they are compared as numbers.
        let from = s
            .parent
            .and_then(|p| given.get(&p))
            .filter(|d| d.req == s.req && number(&d.bytes) == number(row));
        if from.is_none() {
            return Err(format!(
                "step {} (request {}) was fed {row:?}, which its parent's output is not",
                s.number, s.req
            ));
        }
    }
    Ok(())
}

/// A little-endian integer without its leading zero bytes.
fn number(b: &[u8]) -> &[u8] {
    &b[..b.iter().rposition(|x| *x != 0).map_or(0, |i| i + 1)]
}

/// `arrivals_hold`, the part an upload shows: the bytes at the input leaf's place in what a record
/// uploaded are the rows its steps take in, in order.
fn arrivals(r: &RequestRun) -> Result<(), String> {
    let of: HashMap<usize, &AcceptedSeen> = r.accepted.iter().map(|a| (a.batch, a)).collect();
    for (k, x) in r.records.iter().enumerate() {
        let (Some(b), Some(at)) = (&x.batch, x.laid) else {
            continue;
        };
        // A record that failed half way was never accepted, so its steps are not in the table.
        let Some(a) = of.get(&at) else { continue };
        let rows = a
            .steps
            .iter()
            .map(|s| r.row(s))
            .collect::<Result<Vec<_>, _>>()?;
        let want: Vec<u8> = rows.into_iter().flatten().flatten().collect();
        let Some(first) = r.leaves.in_block.get(&x.plan) else {
            if want.is_empty() {
                continue;
            }
            return Err(format!(
                "record {k} (plan {}): its plan has no place for the rows it takes in",
                x.plan
            ));
        };
        let end = first + want.len();
        let covers = |u: &[u8]| {
            (0..=b.block.len().saturating_sub(u.len())).any(|p| {
                p <= *first
                    && end <= p + u.len()
                    && b.block[p..p + u.len()] == u[..]
                    && u[first - p..end - p] == want[..]
            })
        };
        if !x.uploads.iter().any(covers) {
            return Err(format!(
                "record {k} (plan {}): no upload has the rows its steps take in at the input leaf's place",
                x.plan
            ));
        }
    }
    Ok(())
}

/// `leaves_ok`: at each of a request's own steps, the leaf by place is the position (as a number:
/// the plan's codec sets its width) and the leaf by request is, byte for byte, that request's.
fn leaves(r: &RequestRun) -> Result<(), String> {
    let v = r.values()?;
    for s in r.steps() {
        let c = r.client(s.req)?;
        let at = |n: u64| v.get(&(s.number, n)).map(|b| b.as_slice());
        let place = (s.position as u64).to_le_bytes();
        if let Some(n) = r
            .leaves
            .place
            .filter(|n| at(*n).map(number) != Some(number(&place)))
        {
            return Err(format!(
                "step {} (request {}) is at position {}, and leaf {n} is {:?}",
                s.number,
                s.req,
                s.position,
                at(n)
            ));
        }
        if let (Some(n), Some(want)) = (r.leaves.request, &c.settings) {
            if at(n) != Some(want) {
                return Err(format!(
                    "step {} (request {}): leaf {n} is {:?}, and the request's is {want:?}",
                    s.number,
                    s.req,
                    at(n)
                ));
            }
        }
    }
    Ok(())
}

/// `request_map_ok`: a step is in one request; the chain of each step of a request took in exactly
/// the first rows of that request's input, all of them for a step past it; and a step of another
/// request on that chain holds a client's row.
fn mapped(r: &RequestRun) -> Result<(), String> {
    let t = r.table();
    if t.len() != r.steps().count() {
        return Err("two steps have one number".to_string());
    }
    for s in r.steps() {
        let own = r.client(s.req)?;
        for x in r.chain(&t, s)? {
            let sent = own.sent(x.position);
            if sent.is_some() && r.row(x)?.as_deref() != sent {
                return Err(format!(
                    "step {} of request {}: its chain took in another row at position {} (step {})",
                    s.number, s.req, x.position, x.number
                ));
            }
            let client_row = x.position < r.client(x.req)?.input.rows();
            if x.req != s.req && !(client_row && sent.is_some()) {
                return Err(format!(
                    "step {} of request {} goes on from step {} of request {}, which holds no client's row",
                    s.number, s.req, x.number, x.req
                ));
            }
        }
    }
    Ok(())
}

/// `steps_owned`: each output was given to the request whose step gave it, a step that ends its
/// input or comes after it; and each client got exactly the outputs given to its request, in order.
fn owned(r: &RequestRun) -> Result<(), String> {
    let t = r.table();
    let mut given: BTreeMap<u64, Vec<&Vec<u8>>> = BTreeMap::new();
    for d in &r.delivered {
        let s = t.get(&d.step).ok_or(format!(
            "an output of step {}, which the table does not have",
            d.step
        ))?;
        let first = r.client(d.req)?.input.rows() - usize::from(r.leaves.input_first);
        if s.req != d.req || s.position < first {
            return Err(format!(
                "request {} was given the output of step {} (request {}, position {})",
                d.req, d.step, s.req, s.position
            ));
        }
        given.entry(d.req).or_default().push(&d.bytes);
    }
    for (q, c) in &r.clients {
        let all = given.remove(q).unwrap_or_default();
        let sent = if r.streams_last {
            all.split_at(all.len().saturating_sub(1)).1
        } else {
            &all[..]
        };
        // An output and a chunk may be integers of two widths: they are compared as numbers. A
        // client that left, or whose run stopped, may have got only the first ones.
        if c.got.rows() > sent.len() || c.got.iter().zip(sent).any(|(a, b)| number(a) != number(b))
        {
            return Err(format!(
                "the client of request {q} got {:?}, and its request was given {sent:?}",
                c.got
            ));
        }
    }
    Ok(())
}

/// `delivered_upto`: an output is given only once every record up to its step's had finished.
fn delivered(r: &RequestRun) -> Result<(), String> {
    match r.delivered.iter().find(|d| !d.finished) {
        Some(d) => Err(format!(
            "request {} was given the output of step {} before its record finished",
            d.req, d.step
        )),
        None => Ok(()),
    }
}

/// A copy of one premise about a run's requests.
pub struct RequestMirror {
    /// The definition's name.
    pub name: &'static str,
    /// Its file, from the workspace root.
    pub file: &'static str,
    /// Its text when it was copied.
    pub digest: Digest,
    /// What of it the copy does not evaluate.
    pub not_evaluated: &'static str,
    /// The copy: `Err` names the first counterexample.
    pub check: fn(&RequestRun) -> Result<(), String>,
}

/// The mirrors of the requests.
pub const REQUEST_MIRRORS: &[RequestMirror] = &[
    RequestMirror {
        name: "run_matches_log_inputs",
        file: "runtime/session-tables/src/lineage/requests.rs",
        digest: Digest::Main(0xf791_df87_a545_5993),
        not_evaluated: "the run's own ingress (ghost): the leaf values of the batch's rows (`RowSeen::leaves`) stand in; the steps of a record that failed half way; the word of a row that stands for a value (no recorded run has one)",
        check: agrees,
    },
    RequestMirror {
        name: "fed_at_input",
        file: "runtime/execution/src/session/fed_ingress.rs",
        digest: Digest::Main(0xdfce_42b5_c097_236d),
        not_evaluated: "engine_fed (ghost): the step table's fed rows stand in for it",
        check: fed,
    },
    RequestMirror {
        name: "arrivals_hold",
        file: "runtime/execution/src/session/fed_ingress.rs",
        digest: Digest::Main(0x1da8_77d9_42ce_22f1),
        not_evaluated: "device memory at the record's start: only the uploaded bytes; a record that failed half way; other leaves than the input",
        check: arrivals,
    },
    RequestMirror {
        name: "leaves_ok",
        file: "runtime/plugin/src/plugin/request_map.rs",
        digest: Digest::Main(0x3178_44f8_ba46_38d2),
        not_evaluated: "that no input node lacks a mark: only the leaf by place and the leaf by request are asked; the leaf by place at the steps of other requests on the chain: only a request's own steps are asked; the run's own ingress (ghost): the leaf values of the batch's rows (`RowSeen::leaves`) stand in",
        check: leaves,
    },
    RequestMirror {
        name: "request_map_ok",
        file: "runtime/plugin/src/plugin/request_map.rs",
        digest: Digest::Main(0xb843_1aa7_0d61_aed2),
        not_evaluated: "stages, and the parents on the edges other than the input edge; where a request's input ends and its outputs begin (first_out, last_input) and what a request may read of its own (reads_own): positions stand in; a step off the chain that holds no client's row; that what is computed together stays on its request's input (each step of a recorded run is computed alone); the load step that a value's step read (no recorded run has a value)",
        check: mapped,
    },
    RequestMirror {
        name: "steps_owned",
        file: "runtime/plugin/src/plugin/step_rule.rs",
        digest: Digest::Main(0xe8f7_d151_27ea_7266),
        not_evaluated: "the request's own steps (`own`, ghost): a step's request number and its position stand in. It asks more in one place: the client's own stream",
        check: owned,
    },
    RequestMirror {
        name: "delivered_upto",
        file: "runtime/execution/src/session/premises.rs",
        digest: Digest::Main(0x6bc7_0dcf_5d98_f7bb),
        not_evaluated: "whether the device had finished: the session's own word for it is taken",
        check: delivered,
    },
];

/// Every mirror of the requests: each one's name and verdict.
pub fn evaluate_requests(r: &RequestRun) -> Vec<(&'static str, Result<(), String>)> {
    REQUEST_MIRRORS
        .iter()
        .map(|m| (m.name, (m.check)(r)))
        .collect()
}
