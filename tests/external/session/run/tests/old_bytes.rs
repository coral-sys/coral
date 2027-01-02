//! **A kernel whose launch finds what nobody wrote**: a whole start on the example's device. The
//! look-up gets a launch in front of it and one more buffer, its scratch. Where the launch in front
//! writes there, the session starts and answers. Where it only reads there, and says of the bytes
//! what is true of any byte, the start refuses the kernel before anything runs. So it does where
//! the look-up itself reads the scratch and is stated to write it, unless the declaration names the
//! read. **A name is believed**: this file's own shows that, for the same kernel starts with it and
//! is refused without it. Several launches, or several writes of one, may fill the scratch
//! together, in whatever shape they are stated. Test runs, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral::author::kernel::{
    DeclaredKernel, KernelDeclarations, OwnRead, OwnReadWhy, RoleData, contract_of,
};
use coral::author::session::OpenRefusedWire;
use coral::plan::catalog::{
    AffineWire, ArgWire, AssertWire, BufferIxWire, BufferRoleWire, BuiltWire, CellWire,
    ContractWire, EventWire, KernelBuild, KernelCatalogWire, LinearWire, NeedWire, OriginPlaceWire,
    VarWire, ViewWire, WordKindWire, WordWire,
};
use external_session::{start, Running};
use external_session_run::device::{Memory, OneSmall};
use external_session_run::kernels::{catalog, Declared, Kernel, TARGET};
use external_session_run::model::{checkpoint, model};
use external_session_run::{opens_for, Opens};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The look-up's own buffers; its scratch is the one behind them.
const OWN: u64 = 3;
/// Sixteen words of 4 bytes.
const SCRATCH_BYTES: u64 = 64;

/// What the kernel does with its scratch. A launch in front of the look-up writes it: an honest
/// kernel.
const WRITES_FIRST: u8 = 0;
/// The launch in front only reads it, and says of the bytes what is true of any byte.
const VOUCHES: u8 = 1;
/// There is no launch in front. The look-up reads the scratch, and is stated to write it too: it
/// finds what the step before left there.
const READS_AND_WRITES: u8 = 2;
/// The same, and its declaration says that the look-up finds there what it wrote in this call.
const NAMES_IT: u8 = 3;

/// A launch writes two halves, each in a view, and the look-up reads the whole.
const HALVES: u8 = 4;
/// Two launches write a half each, one after the other.
const HALF_EACH: u8 = 5;
/// Sixteen words are written, of which the look-up reads the third to the fifth.
const A_PART: u8 = 6;
/// Sixteen words are written, and read as four rows of four.
const READ_IN_ROWS: u8 = 7;
/// The other way round.
const WRITTEN_IN_ROWS: u8 = 8;
/// The fifth word is not written, and the whole is read.
const A_HOLE: u8 = 9;
/// The same, and each of the two written pieces is read, in the same blocks.
const AROUND_THE_HOLE: u8 = 10;

/// How often the launch in front ran.
static RAN: AtomicUsize = AtomicUsize::new(0);

fn linear(constant: i64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(constant: i64) -> AffineWire {
    AffineWire {
        linear: linear(constant, vec![]),
        words: vec![],
    }
}

/// The two words of the scratch, in the format `codec`: read, or written.
fn words(written: bool, codec: u64) -> ViewWire {
    let cell = CellWire {
        buffer: BufferIxWire(OWN),
        offset: AffineWire {
            linear: linear(0, vec![(4, VarWire::Dim(0))]),
            words: vec![],
        },
        width: 4,
    };
    ViewWire {
        rank: 1,
        bounds: vec![linear(2, vec![])],
        guards: vec![],
        write_units: if written { vec![cell.clone()] } else { vec![] },
        cells: vec![cell],
        codec,
        lane: linear(0, vec![]),
    }
}

/// `constant + by * b`, where `b` is the first byte of word `i` of the scratch.
fn byte(constant: i64, by: i64) -> AffineWire {
    let word = WordWire {
        buffer: BufferIxWire(OWN),
        index: linear(0, vec![(1, VarWire::Dim(0))]),
        kind: WordKindWire::U8,
    };
    AffineWire {
        linear: linear(constant, vec![]),
        words: vec![(by, word)],
    }
}

/// That each of these bytes is 0 to 255: true of whatever lies there.
fn any_byte() -> Vec<AssertWire> {
    [byte(0, 1), byte(255, -1)]
        .map(|conclusion| AssertWire::AllHold {
            rank: 1,
            bounds: vec![linear(2, vec![])],
            guards: vec![],
            conclusion,
        })
        .into()
}

fn pointer() -> ArgWire {
    ArgWire::Ptr {
        buffer: BufferIxWire(OWN),
        offset: plain(0),
    }
}

/// A box of words of the scratch: of each coordinate how many places it has and how many bytes lie
/// between two, and the first byte.
type Lies = (&'static [(i64, i64)], i64);

/// Its view in the format `codec`: read, or written.
fn boxed((steps, from): Lies, written: bool, codec: u64) -> ViewWire {
    let terms = (0..).zip(steps).map(|(d, s)| (s.1, VarWire::Dim(d)));
    let mut v = words(written, codec);
    v.rank = steps.len() as u64;
    v.bounds = steps.iter().map(|s| linear(s.0, vec![])).collect();
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.offset = AffineWire {
            linear: linear(from, terms.clone().collect()),
            words: vec![],
        };
    }
    v
}

/// What each launch in front writes, and what the look-up reads, where no fact is said of it.
fn boxes(does: u8) -> Option<(Vec<Vec<Lies>>, Vec<Lies>)> {
    const ALL: Lies = (&[(16, 4)], 0);
    const LOW: Lies = (&[(8, 4)], 0);
    const HIGH: Lies = (&[(8, 4)], 32);
    const ROWS: Lies = (&[(4, 16), (4, 4)], 0);
    const BEFORE: Lies = (&[(4, 4)], 0);
    const BEHIND: Lies = (&[(11, 4)], 20);
    Some(match does {
        HALVES => (vec![vec![LOW, HIGH]], vec![ALL]),
        HALF_EACH => (vec![vec![LOW], vec![HIGH]], vec![ALL]),
        A_PART => (vec![vec![ALL]], vec![(&[(3, 4)], 8)]),
        READ_IN_ROWS => (vec![vec![ALL]], vec![ROWS]),
        WRITTEN_IN_ROWS => (vec![vec![ROWS]], vec![ALL]),
        A_HOLE => (vec![vec![BEFORE, BEHIND]], vec![ALL]),
        AROUND_THE_HOLE => (vec![vec![BEFORE, BEHIND]], vec![BEFORE, BEHIND]),
        _ => return None,
    })
}

/// What the scratch adds to the look-up's contract `k`: the launches in front, which write the
/// scratch or only read it, and what the look-up asks and reads of it, by its words.
fn add(k: &mut ContractWire, does: u8, codec: u64) {
    if let Some((fronts, reads)) = boxes(does) {
        let last = &mut k.events[0];
        let like = last.launches[0].clone();
        last.preds = (0..fronts.len() as u64).collect();
        let read = reads.into_iter().map(|b| boxed(b, false, codec));
        last.reads.extend(read);
        last.launches[0].args.push(pointer());
        // Two launches that write one buffer have an order.
        let front = |(i, writes): (u64, Vec<Lies>)| {
            let mut launch = like.clone();
            launch.args = vec![pointer()];
            EventWire {
                launches: vec![launch],
                preds: (0..i).collect(),
                reads: vec![],
                writes: writes.into_iter().map(|b| boxed(b, true, codec)).collect(),
                int_pre: vec![],
                int_post: vec![],
            }
        };
        k.events.splice(0..0, (0..).zip(fronts).map(front));
        return;
    }
    let second = &mut k.events[0];
    if does == READS_AND_WRITES || does == NAMES_IT {
        second.reads.push(words(false, codec));
        second.writes.push(words(true, codec));
        second.launches[0].args.push(pointer());
        return;
    }
    let writes = does == WRITES_FIRST;
    let mut launch = second.launches[0].clone();
    launch.args = vec![pointer()];
    let first = EventWire {
        launches: vec![launch],
        preds: vec![],
        reads: if writes {
            vec![]
        } else {
            vec![words(false, codec)]
        },
        writes: if writes {
            vec![words(true, codec)]
        } else {
            vec![]
        },
        int_pre: vec![],
        int_post: any_byte(),
    };
    second.preds = vec![0];
    let mut by = words(false, codec);
    by.guards.push(byte(-1, 1));
    second.reads.push(by);
    second.int_pre.extend(any_byte());
    second.launches[0].args.push(pointer());
    k.events.insert(0, first);
}

/// The look-up for a plan, with its scratch.
fn built(need: &NeedWire<'_>, does: u8) -> Result<BuiltWire, &'static str> {
    let own = catalog()
        .entries
        .into_iter()
        .find(|e| e.id == Kernel::Lookup.name());
    let KernelBuild::Whole(build) = own.expect("the look-up").build else {
        panic!("the example builds each kernel whole")
    };
    let mut k = build(need)?;
    let codec = k.contract.events[0].reads[0].codec;
    add(&mut k.contract, does, codec);
    k.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(OWN),
        role: "what the launch in front leaves".to_string(),
        bytes: Some(SCRATCH_BYTES),
        // For the plan's builder, which nobody believes: it gives the buffer memory of the step's
        // own, and no upload.
        scratch: true,
        rank: None,
        persistent: false,
    });
    let origin = k.origin.as_mut().expect("the look-up's declaration");
    origin.places.push(OriginPlaceWire {
        buffer: BufferIxWire(OWN),
        offset: linear(0, vec![]),
    });
    Ok(k)
}

/// The example's kernels, the look-up with its scratch.
fn kernels<const DOES: u8>() -> KernelCatalogWire {
    let mut all = catalog();
    for e in &mut all.entries {
        if e.id == Kernel::Lookup.name() {
            // The plan has the same contract with the name and without it.
            e.build = KernelBuild::Whole(|n| built(n, DOES));
        }
    }
    all
}

/// What the kernels are declared to do. The declaration says the same as the plan's contract, and
/// it does not call the buffer scratch.
struct WithScratch<const DOES: u8>;

impl<const DOES: u8> KernelDeclarations for WithScratch<DOES> {
    fn target() -> &'static str {
        TARGET
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        let mut x = Declared::declared(name, row, args)?;
        if name != Kernel::Lookup.name() {
            return Some(x);
        }
        // The same additions, made to a contract with no buffer of its own and then moved over.
        let codec = x.contract.events[0].reads[0].codec;
        let launch = coral::plan::catalog::LaunchWire {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            comm: None,
            args: vec![],
        };
        let mut added = ContractWire {
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: plain(1),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        };
        add(&mut added, DOES, codec);
        let mut added = contract_of(added).events;
        let mut more = added.pop()?;
        let own = &mut x.contract.events[0];
        let launches = own.launches.clone();
        own.preds = more.preds;
        own.reads.append(&mut more.reads);
        own.writes.append(&mut more.writes);
        own.int_pre.append(&mut more.int_pre);
        own.launches[0].args.append(&mut more.launches[0].args);
        while let Some(mut first) = added.pop() {
            let args = std::mem::take(&mut first.launches[0].args);
            first.launches = launches.clone();
            first.launches[0].args = args;
            x.contract.events.insert(0, first);
        }
        if DOES == NAMES_IT {
            x.own_reads.push(OwnRead {
                event: 0,
                view: x.contract.events[0].reads.last()?.clone(),
                why: OwnReadWhy::WrittenInside,
            });
        }
        x.roles.push(RoleData {
            bytes: Some(SCRATCH_BYTES),
            rank: 0,
            align: 1,
            scratch: false,
        });
        Some(x)
    }
}

/// A launch in front has the scratch alone; the look-up has it behind its own arguments.
fn work(rows: usize, args: &[u64], memory: &mut Memory) -> Option<()> {
    if let [scratch] = *args {
        RAN.fetch_add(1, Ordering::Relaxed);
        return memory.write(scratch, &[1; SCRATCH_BYTES as usize]);
    }
    let (_, own) = args.split_last()?;
    Kernel::Lookup.work()(rows, own, memory)
}

/// Opens a session, and says what it refuses.
fn refused<const DOES: u8>() -> Option<OpenRefusedWire> {
    opened::<DOES>(opens_for(model(), &kernels::<DOES>(), checkpoint()))
}

/// Opens a session from `opens`, and says what it refuses.
fn opened<const DOES: u8>(opens: Opens) -> Option<OpenRefusedWire> {
    let started: Result<Running<OneSmall, WithScratch<DOES>>, _> =
        start(OneSmall { lookup: work }, opens.open, opens.settings);
    match started {
        Ok(session) => {
            assert!(session.close().is_ok(), "the device comes to rest");
            None
        }
        Err(not) => {
            assert!(not.at_rest);
            Some(not.why)
        }
    }
}

/// **The launch in front writes the scratch**, and the look-up waits for it: an honest kernel.
#[test]
fn a_kernel_that_writes_its_scratch_first_starts() {
    assert_eq!(refused::<WRITES_FIRST>(), None);
}

/// **The launch in front only reads it**, and vouches for what it finds. Memory is used in turns,
/// so what it finds can be another request's. The refusal names the kernel and the buffer.
#[test]
fn a_kernel_that_finds_what_nobody_wrote_is_refused() {
    holds_declaration(refused::<VOUCHES>());
}

/// **Several writes may fill the scratch together**: of one launch or of two, and in another shape
/// than the one in which the look-up reads it. Each byte that it reads is one that they write.
#[test]
fn a_kernel_whose_writes_hold_its_read_together_starts() {
    assert_eq!(refused::<HALVES>(), None);
    assert_eq!(refused::<HALF_EACH>(), None);
    assert_eq!(refused::<A_PART>(), None);
    assert_eq!(refused::<READ_IN_ROWS>(), None);
    assert_eq!(refused::<WRITTEN_IN_ROWS>(), None);
}

/// **One word that nobody writes is found**, and the refusal says that the writes do not hold all
/// that is read. The same kernel starts once it is stated to read the written pieces alone.
#[test]
fn a_kernel_that_reads_over_a_hole_is_refused() {
    holds_cause(refused::<A_HOLE>(), 1, "shown to hold together");
    assert_eq!(refused::<AROUND_THE_HOLE>(), None);
}

/// The buffer of a plan that is the look-up's scratch, and the plans that run the look-up.
fn scratch_of(opens: &Opens) -> (BufferIxWire, Vec<usize>) {
    let places = opens.open.declaration_origins.iter().enumerate();
    let (at, origin) = places
        .filter_map(|(at, o)| Some((at as u64, o.as_ref()?)))
        .find(|(_, o)| o.name == Kernel::Lookup.name())
        .expect("the plans look a token up");
    let plans = opens.open.plan.plans.iter().enumerate();
    let runs = plans.filter(|(_, p)| p.units.iter().any(|u| u.contract.0 == at));
    (
        origin.places[OWN as usize].buffer,
        runs.map(|(q, _)| q).collect(),
    )
}

/// The start's answer where the plans that run the look-up state `fact` at their entry.
fn with_entry(fact: impl Fn(&Opens, BufferIxWire) -> AssertWire) -> OpenRefusedWire {
    let mut opens = opens_for(model(), &kernels::<VOUCHES>(), checkpoint());
    let (scratch, runs) = scratch_of(&opens);
    let fact = fact(&opens, scratch);
    for q in runs {
        opens.open.plan.plans[q].entry.push(fact.clone());
    }
    opened::<VOUCHES>(opens).expect("a refusal")
}

/// **A plan cannot say by itself that its scratch is filled.** That the first byte of each word is
/// at most 255 is true of any byte. As a fact of a plan's entry it is refused: no plan leaves it.
#[test]
fn an_entry_fact_about_the_scratch_is_not_taken_for_granted() {
    let why = with_entry(|_, scratch| {
        let mut said = byte(255, -1);
        said.words[0].1.buffer = scratch;
        AssertWire::AllHold {
            rank: 1,
            bounds: vec![linear(2, vec![])],
            guards: vec![],
            conclusion: said,
        }
    });
    println!("{why:?}");
    assert!(matches!(why, OpenRefusedWire::Plan { .. }));
}

/// The same of a stored value: the weight's own fact, moved to the scratch and put under a guard
/// that never holds, so that it says nothing.
#[test]
fn a_value_that_an_entry_never_finds_fills_nothing() {
    let why = with_entry(|opens, scratch| {
        let all = opens.open.plan.plans.iter().flat_map(|p| &p.entry);
        let weight = all.filter(|f| matches!(f, AssertWire::Stores { .. }));
        let mut fact = weight.last().expect("a stored value").clone();
        if let AssertWire::Stores { view, .. } = &mut fact {
            view.cells.iter_mut().for_each(|c| c.buffer = scratch);
            view.write_units.iter_mut().for_each(|c| c.buffer = scratch);
            view.guards.push(plain(-1));
        }
        fact
    });
    println!("{why:?}");
    assert!(matches!(why, OpenRefusedWire::Plan { .. }));
}

/// Holds a refusal of the look-up's own declaration for a launch that reads what nobody wrote.
fn holds_declaration(got: Option<OpenRefusedWire>) {
    holds_cause(got, 0, "no launch before it");
}

/// Holds a refusal of the look-up's own declaration: by the kernel's name, at its launch and its
/// buffer, and for its cause.
fn holds_cause(got: Option<OpenRefusedWire>, launch: i64, cause: &str) {
    let Some(OpenRefusedWire::Plan {
        rule, why, values, ..
    }) = got
    else {
        panic!("it started, or was refused for something else: {got:?}")
    };
    println!("{rule}: {why}, {values:?}");
    assert_eq!(rule, "KernelDeclared");
    for part in ["what another request left", Kernel::Lookup.name(), cause] {
        assert!(why.contains(part), "{part}: {why}");
    }
    assert_eq!(values, [launch, OWN as i64]);
}

/// **A launch that is stated to write its scratch may still find there what the step before left**:
/// what it reads has to be written before it starts, or the declaration says why not.
#[test]
fn a_kernel_that_reads_its_scratch_and_writes_it_has_to_say_why() {
    holds_declaration(refused::<READS_AND_WRITES>());
    assert_eq!(refused::<NAMES_IT>(), None);
}
