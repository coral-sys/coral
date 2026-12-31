//! The judge against a pretend GPU that keeps its promises, and against one that breaks each of
//! them.
use super::rounds::{self, Case, Memories, Move, Said, Side, PLANTED};
use super::{line, names, parse, CASES};
use std::time::Duration;

/// What the pretend GPU does wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lie {
    None,
    /// As NVIDIA's one call for many copies: a long list of mixed sizes loses its last pieces,
    /// without an error. One of a single size is right.
    MixedLists,
    /// Every 300th copy writes one byte behind its end.
    Behind,
    /// Every 300th copy moves its last byte not at all.
    LastByte,
    /// Streams do not wait for one another: what the first stream has comes at the end.
    NoWait,
    /// One call for a page's pieces leaves out the last slice of a list.
    SliceLost,
    /// Such a call takes a distance over 3 stores for one of 3.
    SliceNear,
    /// Host memory that was allocated again still shows its bytes of before to the first copy.
    Anew,
}

struct Pretend {
    lie: Lie,
    gpu: Vec<u8>,
    host: Vec<u8>,
    before: Option<Vec<u8>>,
    count: u64,
    late: Vec<Move>,
}

impl Pretend {
    fn new(lie: Lie, half: usize) -> Self {
        Pretend {
            lie,
            gpu: vec![0; half],
            host: vec![0; 2 * half],
            before: None,
            count: 0,
            late: Vec::new(),
        }
    }
    fn copy(&mut self, m: &Move) {
        self.count += 1;
        let source = match m.from.0 {
            Side::Gpu => &self.gpu,
            Side::Host => self.before.as_ref().unwrap_or(&self.host),
        };
        let hit = self.count.is_multiple_of(300);
        let n = m.n - usize::from(hit && self.lie == Lie::LastByte);
        let bytes = source[m.from.1..m.from.1 + n].to_vec();
        let to = match m.to.0 {
            Side::Gpu => &mut self.gpu,
            Side::Host => &mut self.host,
        };
        to[m.to.1..m.to.1 + n].copy_from_slice(&bytes);
        if hit && self.lie == Lie::Behind && m.to.1 + n < to.len() {
            to[m.to.1 + n] ^= 0xff;
        }
        self.before = None;
    }
}

impl Memories for Pretend {
    fn renew(&mut self) -> Result<(), String> {
        let new = vec![0; self.host.len()];
        let old = std::mem::replace(&mut self.host, new);
        self.before = (self.lie == Lie::Anew).then_some(old);
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.host[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn one(&mut self, stream: u32, m: &Move) -> Result<(), String> {
        if self.lie == Lie::NoWait && stream == 0 {
            self.late.push(*m);
        } else {
            self.copy(m);
        }
        Ok(())
    }
    fn list(&mut self, stream: u32, moves: &[Move]) -> Result<(), String> {
        let mixed = moves.iter().any(|m| m.n != moves[0].n);
        let lost = if self.lie == Lie::MixedLists && mixed && moves.len() > 512 {
            3
        } else {
            usize::from(self.lie == Lie::SliceLost)
        };
        moves[..moves.len() - lost].iter().try_for_each(|m| {
            let mut m = *m;
            if self.lie == Lie::SliceNear && m.to.0 == Side::Gpu {
                m.to.1 %= 3 * self.gpu.len() / 11;
            }
            self.one(stream, &m)
        })
    }
    fn behind(&mut self, _: u32) -> Result<(), String> {
        Ok(())
    }
    fn settle(&mut self) -> Result<(), String> {
        for m in std::mem::take(&mut self.late) {
            self.copy(&m);
        }
        Ok(())
    }
    fn look(&mut self, side: Side, out: &mut [u8]) -> Result<(), String> {
        out.copy_from_slice(match side {
            Side::Gpu => &self.gpu,
            Side::Host => &self.host,
        });
        Ok(())
    }
}

/// `name`'s case, its pieces a 64th of the size so that a test takes no second.
fn small(name: &str) -> Case {
    let c = CASES.iter().find(|c| c.name == name).expect(name);
    let mix: Vec<usize> = c.mix.iter().map(|n| n.div_ceil(64)).collect();
    Case {
        mix: mix.leak(),
        ..*c
    }
}

fn said(lie: Lie, name: &str, rounds: u64) -> Said {
    let c = small(name);
    let mut p = Pretend::new(lie, c.half());
    rounds::run(&mut p, c, 7, Duration::from_secs(600), rounds).expect(name)
}

#[test]
fn an_honest_gpu_passes_every_case_and_every_planted_fault_is_named() {
    for c in CASES {
        let s = said(Lie::None, c.name, 2);
        let all = PLANTED * c.plants().len() as u64;
        assert_eq!(
            (s.rounds, s.wrong, s.planted, s.caught),
            (2, 0, all, all),
            "{}",
            c.name
        );
        assert!(s.pass() && line(c.name, &s).contains("PASS: 2 rounds"));
    }
}

#[test]
fn each_broken_promise_is_seen() {
    for (lie, name) in [
        (Lie::MixedLists, "up-8k-24k"),
        (Lie::MixedLists, "down-8k-24k"),
        (Lie::MixedLists, "up-wide"),
        (Lie::Behind, "up-64k"),
        (Lie::Behind, "down-64k"),
        (Lie::Behind, "on-the-gpu"),
        (Lie::LastByte, "up-8k-24k-each"),
        (Lie::LastByte, "any"),
        (Lie::NoWait, "among"),
        (Lie::NoWait, "among-few"),
        (Lie::SliceLost, "rows-up-128k"),
        (Lie::SliceLost, "rows-down-32k"),
        (Lie::SliceNear, "rows-up-far"),
        (Lie::Anew, "pinned-anew"),
    ] {
        let s = said(lie, name, 12);
        assert!(
            s.wrong > 0 && s.first.is_some() && !s.pass(),
            "{lie:?} {name}: {s:?}"
        );
    }
}

/// The fault that was not seen for a day: a list of one size alone would have missed it here too.
#[test]
fn a_list_of_one_size_does_not_show_what_a_mixed_one_does() {
    assert_eq!(said(Lie::MixedLists, "up-64k", 6).wrong, 0);
    let s = said(Lie::MixedLists, "up-8k-24k", 6);
    assert_eq!(s.wrong, 6);
    let first = s.first.expect("words");
    assert!(first.contains("round 1: 3 of 1546 copies wrong"), "{first}");
}

#[test]
fn a_case_without_rounds_or_with_an_unnamed_fault_does_not_pass() {
    let good = Said {
        rounds: 1,
        planted: 1,
        caught: 1,
        ..Said::default()
    };
    assert!(good.pass());
    for bad in [
        Said {
            rounds: 0,
            ..good.clone()
        },
        Said {
            caught: 0,
            ..good.clone()
        },
        Said {
            planted: 0,
            caught: 0,
            ..good.clone()
        },
        Said {
            wrong: 1,
            ..good.clone()
        },
    ] {
        assert!(!bad.pass(), "{bad:?}");
    }
}

#[test]
fn the_command_line() {
    let words = |s: &str| parse(s.split_whitespace().map(str::to_owned));
    let c = "0123456789012345678901234567890123456789";
    let good = format!("--vendor cuda --repo r --objects o --root c --commit {c}");
    let o = words(&good).expect("the plain line");
    assert_eq!((o.cuda, o.seconds, o.case), (true, 25, None));
    assert!(words(&format!("{good} --case among --seconds 3")).is_ok());
    for bad in ["--case none", "--seconds 0", "--vendor other", "--dry-run"] {
        assert!(words(&format!("{good} {bad}")).is_err(), "{bad}");
    }
    let mut all: Vec<_> = names().collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), names().count());
}
