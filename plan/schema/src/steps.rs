//! **What each step plan of a deployment asks of its GPUs, and in which order**, as one line with a
//! hash: what a list of replay evidence names a plan by. The hash is over a text of named fields in
//! a form of its own, with a list's length before the list, so that a name in Rust is not in it.
//! Each type is taken apart with no `..`: a field that is added does not compile until somebody
//! says whether a captured graph depends on it.
use crate::data::{
    AffineWire, AllocWire, ArgWire, BufferWire, ContractWire, DeploymentWire, EventWire, FrameWire,
    LaunchWire, LinearWire, PlanWire, UnitWire, VarWire, WordKindWire, WordWire,
};
use std::fmt::Display;
use std::panic::resume_unwind;
use std::thread;

/// The text under the hash: words with a space after each.
struct Text(String);

impl Text {
    fn put(&mut self, word: impl Display) {
        self.0 += &format!("{word} ");
    }

    fn named(&mut self, name: &str, value: impl Display) {
        self.put(name);
        self.put(value);
    }

    /// `name`, the length of `list`, and each of its elements as `each` writes it.
    fn list<T>(&mut self, name: &str, list: &[T], each: impl Fn(&mut Self, &T)) {
        self.named(name, list.len());
        list.iter().for_each(|x| each(self, x));
    }

    fn option(&mut self, name: &str, value: Option<u64>) {
        match value {
            Some(x) => self.named(name, x),
            None => self.named(name, "none"),
        }
    }

    fn linear(&mut self, x: &LinearWire) {
        let LinearWire {
            constant,
            terms,
            stride_terms,
        } = x;
        self.named("linear", constant);
        self.list("terms", terms, |t, (k, v)| {
            t.put(k);
            match v {
                VarWire::Dim(i) => t.named("dim", i),
                VarWire::Param(p) => t.named("param", p.0),
                VarWire::ItemDiv(k) => t.named("item-div", k),
                VarWire::ItemMod(k) => t.named("item-mod", k),
            }
        });
        self.list("stride-terms", stride_terms, |t, (a, b)| {
            t.put(format!("{a} {b}"))
        });
    }

    fn affine(&mut self, x: &AffineWire) {
        let AffineWire { linear, words } = x;
        self.linear(linear);
        self.list(
            "words",
            words,
            |t,
             (
                k,
                WordWire {
                    buffer,
                    index,
                    kind,
                },
            )| {
                t.put(k);
                t.named("buffer", buffer.0);
                t.put(match kind {
                    WordKindWire::U8 => "u8",
                    WordKindWire::U32 => "u32",
                    WordKindWire::I32 => "i32",
                    WordKindWire::U64 => "u64",
                    WordKindWire::I64 => "i64",
                });
                t.linear(index);
            },
        );
    }

    fn arg(&mut self, x: &ArgWire) {
        match x {
            ArgWire::Ptr { buffer, offset } => {
                self.named("ptr", buffer.0);
                self.affine(offset);
            }
            ArgWire::Scalar { value, width } => {
                self.named("scalar", width);
                self.affine(value);
            }
            ArgWire::Null => self.put("null"),
        }
    }

    fn launch(&mut self, x: &LaunchWire) {
        let LaunchWire {
            kernel,
            rank,
            device,
            digest,
            grid,
            block,
            peer,
            args,
            comm,
        } = x;
        self.named("kernel", kernel);
        self.named("rank", rank);
        self.named("device", device);
        self.named(
            "code",
            digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        );
        self.list("grid", grid, Self::affine);
        self.list("block", block, Self::affine);
        self.option("peer", *peer);
        self.list("args", args, Self::arg);
        self.option("comm", *comm);
    }

    fn frame(&mut self, x: &FrameWire) {
        let FrameWire {
            params,
            allocs,
            buffers,
        } = x;
        self.list("params", params, |t, (lo, hi)| t.put(format!("{lo} {hi}")));
        self.list("allocs", allocs, |t, AllocWire { device, tiles }| {
            t.named("device", device);
            t.list("tiles", tiles, Self::linear);
        });
        self.list(
            "buffers",
            buffers,
            |t,
             BufferWire {
                 alloc,
                 first,
                 count,
             }| { t.put(format!("{alloc} {first} {count}")) },
        );
    }

    /// All of `p` that a captured graph is made of: the frame, which places its buffers; whether it
    /// is captured, over how many streams; each unit's stream and the units that it waits for; each
    /// event's predecessors, and its launches whole, those of the host too, as they end a captured
    /// stretch. What the plan and its contracts promise is not in it, nor the hints of the checks.
    fn plan(&mut self, contracts: &[ContractWire], p: &PlanWire) {
        self.frame(&p.frame);
        self.work(contracts, p);
    }

    /// The same without the frame, so it says nothing of the number of pages.
    fn work(&mut self, contracts: &[ContractWire], p: &PlanWire) {
        let PlanWire {
            units,
            streams,
            entry: _,
            exit: _,
            exit_srcs: _,
            frame: _,
            captured,
            hints: _,
        } = p;
        match captured {
            Some(fixed) => self.list("captured", fixed, |t, p| t.put(p.0)),
            None => self.named("captured", "none"),
        }
        self.named("streams", streams);
        self.list(
            "units",
            units,
            |t,
             UnitWire {
                 contract,
                 binding: _,
                 stream,
                 waits,
                 int_srcs: _,
             }| {
                t.named("stream", stream.0);
                t.list("waits", waits, |t, u| t.put(u.0));
                let events = usize::try_from(contract.0)
                    .ok()
                    .and_then(|c| contracts.get(c))
                    .map_or(&[][..], |c| &c.events);
                t.list("events", events, |t, e| {
                    let EventWire {
                        launches,
                        preds,
                        reads: _,
                        writes: _,
                        int_pre: _,
                        int_post: _,
                    } = e;
                    t.list("preds", preds, |t, p| t.put(p));
                    t.list("launches", launches, Self::launch);
                });
            },
        );
    }
}

/// The launches of `p` on a GPU, copies too. Device 0 is the host.
fn on_a_gpu(contracts: &[ContractWire], p: &PlanWire) -> usize {
    let of = p
        .units
        .iter()
        .filter_map(|u| contracts.get(usize::try_from(u.contract.0).ok()?));
    of.flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .filter(|l| l.device >= 1)
        .count()
}

/// A step plan as replay evidence names it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlanLine {
    /// `<requests> <steps> <launches> <SHA-256>`: `launches` counts those on a GPU, and the hash is
    /// over all that a captured graph of the plan is made of.
    pub line: String,
    /// The plan says that it is captured, so its records are replays of its graphs, one a GPU where
    /// every launch can be captured. The others run launch by launch, and have no replay to
    /// compare.
    pub captured: bool,
}

/// A plan that runs a step, with the most requests and steps of its record.
type StepPlan<'a> = (&'a PlanWire, (u64, u64));

/// The plans of `d` that run a step, each with its size of `sizes`, in order.
fn step_plans<'a>(
    d: &'a DeploymentWire,
    sizes: &[Option<(u64, u64)>],
) -> Result<Vec<StepPlan<'a>>, String> {
    if sizes.len() != d.plans.len() {
        return Err(format!(
            "{} plans, and sizes for {}",
            d.plans.len(),
            sizes.len()
        ));
    }
    let mut out = vec![];
    for (at, (p, size)) in d.plans.iter().zip(sizes).enumerate() {
        match size {
            Some(size) => out.push((p, *size)),
            None if p.captured.is_some() => {
                return Err(format!(
                    "plan {at} is captured, and is not said to run a step"
                ))
            }
            None => {}
        }
    }
    Ok(out)
}

fn hash_of(text: &Text, sha256: fn(&[u8]) -> [u8; 32]) -> String {
    sha256(text.0.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// **The line of each step plan of `d`**, in order. `sizes` has the most requests and steps of a
/// record for each plan, and `None` for one that runs no step.
///
/// # Errors
/// `sizes` is not one for each plan, or gives none for a plan that is captured: that plan would be
/// in no line, and nobody would ask for its replays.
pub fn lines(
    d: &DeploymentWire,
    sizes: &[Option<(u64, u64)>],
    sha256: fn(&[u8]) -> [u8; 32],
) -> Result<Vec<PlanLine>, String> {
    let line = |(p, (requests, steps)): StepPlan<'_>| {
        let mut text = Text("step-plan 1 ".to_string());
        text.plan(&d.contracts, p);
        let line = format!(
            "{requests} {steps} {} {}",
            on_a_gpu(&d.contracts, p),
            hash_of(&text, sha256)
        );
        PlanLine {
            line,
            captured: p.captured.is_some(),
        }
    };
    Ok(step_plans(d, sizes)?.into_iter().map(line).collect())
}

/// **One digest of all step plans of `d`**, in a line: `step set of <n> sizes <requests>x<steps>
/// ..: SHA-256 <digest>`. A server and the tester of its kernels print it, so that the logs of two
/// runs tell whether they were of one set of step sizes. It is over each plan in order: its size,
/// and the hash of what it runs, that is all that its [`lines`] hash is over but the frame. So it
/// is one for every number of pages, which stands in a line of its own.
///
/// # Errors
/// Those of [`lines`].
pub fn set_line(
    d: &DeploymentWire,
    sizes: &[Option<(u64, u64)>],
    sha256: fn(&[u8]) -> [u8; 32],
) -> Result<String, String> {
    let plans = step_plans(d, sizes)?;
    // A thread for each plan: the texts of a large model's plans take seconds one behind the other.
    let hash = |(p, _): &StepPlan<'_>| {
        let mut work = Text("step-work 1 ".to_string());
        work.work(&d.contracts, p);
        hash_of(&work, sha256)
    };
    let hashes: Vec<String> = thread::scope(|s| {
        let asked: Vec<_> = plans.iter().map(|x| s.spawn(move || hash(x))).collect();
        asked
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|panic| resume_unwind(panic)))
            .collect()
    });
    let mut set = Text("step-set 1 ".to_string());
    let hashed: Vec<_> = plans.iter().zip(&hashes).collect();
    set.list("plans", &hashed, |t, ((_, (requests, steps)), hash)| {
        t.put(format!("{requests} {steps} {hash}"));
    });
    let sizes: String = plans
        .iter()
        .map(|(_, (requests, steps))| format!(" {requests}x{steps}"))
        .collect();
    Ok(format!(
        "step set of {} sizes{sizes}: SHA-256 {}",
        plans.len(),
        hash_of(&set, sha256)
    ))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic, reason = "tests")]
mod tests {
    use super::*;
    use crate::data::{GraphWire, HistoryWire, PolicyWire};
    use crate::ids::{BufferIxWire, ParamIxWire};

    /// **The text of a launch, word for word**: it has no name of Rust's in it, so a field or a
    /// case that is renamed leaves it, and each hash, as it is. What another value of each field
    /// does to a plan's line is tested on the served plans (tests/plans).
    #[test]
    fn a_launch_is_written_in_a_form_of_its_own() {
        let linear = |constant, terms| LinearWire {
            constant,
            terms,
            stride_terms: vec![(2, 3)],
        };
        let word = WordWire {
            buffer: BufferIxWire(6),
            index: linear(0, vec![]),
            kind: WordKindWire::U32,
        };
        let grid = AffineWire {
            linear: linear(-4, vec![(8, VarWire::Param(ParamIxWire(1)))]),
            words: vec![(5, word)],
        };
        let mut t = Text(String::new());
        t.launch(&LaunchWire {
            kernel: 1,
            rank: 0,
            device: 2,
            digest: vec![0xab, 0x0c],
            grid: vec![grid],
            block: vec![],
            peer: None,
            args: vec![ArgWire::Null, ArgWire::Null],
            comm: Some(7),
        });
        let grid =
            "linear -4 terms 1 8 param 1 stride-terms 1 2 3 words 1 5 buffer 6 u32 linear 0 terms 0 stride-terms 1 2 3";
        let want =
            format!("kernel 1 rank 0 device 2 code ab0c grid 1 {grid} block 0 peer none args 2 null null comm 7 ");
        assert_eq!(t.0, want);
    }

    /// **Which plans are captured is read from the plans**, and one that is captured is in a line
    /// or refused: without a size it would be neither listed nor asked for. A plan with the same
    /// launches that is not captured has another hash.
    #[test]
    fn a_line_says_whether_its_plan_is_captured_and_none_is_left_out() {
        let plan = |captured: Option<Vec<ParamIxWire>>| PlanWire {
            units: vec![],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameWire {
                params: vec![],
                allocs: vec![],
                buffers: vec![],
            },
            captured,
            hints: vec![],
        };
        let hist = HistoryWire {
            pad: None,
            padded: vec![],
        };
        let g1 = GraphWire {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            hist,
        };
        let d = DeploymentWire {
            policy: PolicyWire {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: g1,
            cert: vec![],
            contracts: vec![],
            plans: vec![plan(Some(vec![])), plan(None), plan(None)],
        };
        // Another text, another first byte: enough to tell two texts of one length and their order
        // apart.
        let sum = |bytes: &[u8]| {
            [bytes
                .iter()
                .fold(7u8, |h, b| h.wrapping_mul(31).wrapping_add(*b)); 32]
        };
        let (one, eight) = (Some((1, 1)), Some((8, 64)));
        let got = lines(&d, &[one, eight, None], sum).expect("a size for each step plan");
        let [a, b] = got.as_slice() else {
            panic!("two step plans: {got:?}")
        };
        assert!(
            a.captured
                && a.line.starts_with("1 1 0 ")
                && !b.captured
                && b.line.starts_with("8 64 0 "),
            "{got:?}"
        );
        assert_ne!(
            a.line.split(' ').nth(3),
            b.line.split(' ').nth(3),
            "captured or not is in the hash"
        );
        let hidden = lines(&d, &[None, eight, None], sum);
        assert_eq!(
            hidden,
            Err("plan 0 is captured, and is not said to run a step".to_string())
        );
        assert_eq!(
            lines(&d, &[one, eight], sum),
            Err("3 plans, and sizes for 2".to_string())
        );

        // **The set's one digest**: another when a plan is left out, moved, of another size or of
        // other work, and the same for another frame.
        let set = |d: &DeploymentWire, sizes: &[_]| {
            set_line(d, sizes, sum).expect("a size for each step plan")
        };
        let whole = set(&d, &[one, eight, None]);
        assert!(
            whole.starts_with("step set of 2 sizes 1x1 8x64: SHA-256 "),
            "{whole}"
        );
        let digest = |line: &str| line.rsplit(' ').next().map(str::to_string);
        let mut wide = d.clone();
        wide.plans[0].frame.params = vec![(0, 4096)];
        assert_ne!(
            lines(&wide, &[one, eight, None], sum),
            Ok(got.clone()),
            "a plan's own hash has the frame"
        );
        assert_eq!(set(&wide, &[one, eight, None]), whole, "the set's has not");
        let mut moved = d.clone();
        moved.plans.swap(0, 1);
        let mut streams = d.clone();
        streams.plans[1].streams = 2;
        for (d, sizes) in [
            (&d, [one, None, None]),
            (&d, [one, Some((8, 65)), None]),
            (&moved, [eight, one, None]),
            (&streams, [one, eight, None]),
        ] {
            assert_ne!(digest(&set(d, &sizes)), digest(&whole), "{sizes:?}");
        }
        assert_eq!(
            set_line(&d, &[None, eight, None], sum),
            hidden.map(|_| String::new())
        );
    }
}
