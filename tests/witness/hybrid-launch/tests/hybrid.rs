//! The example run on a queue that keeps what it was sent, and on one that refuses.
use coral_witness_hybrid_launch::{example_run, LaunchQueue, SendError};

/// Keeps each upload (buffer, first word, words) and counts the launches.
struct KeptWords {
    uploads: Vec<(u64, u64, Vec<u32>)>,
    launches: usize,
}

impl LaunchQueue for KeptWords {
    fn upload(&mut self, buffer: u64, first: u64, words: &[u32]) {
        self.uploads.push((buffer, first, words.to_vec()));
    }

    fn send(&mut self) -> Result<(), SendError> {
        self.launches += 1;
        Ok(())
    }
}

/// Refuses every launch.
struct Refusing {
    asked: usize,
}

impl LaunchQueue for Refusing {
    fn upload(&mut self, _buffer: u64, _first: u64, _words: &[u32]) {}

    fn send(&mut self) -> Result<(), SendError> {
        self.asked += 1;
        Err(SendError::Refused)
    }
}

#[test]
fn both_stores_go_out_in_each_launch() {
    let mut q = KeptWords {
        uploads: Vec::new(),
        launches: 0,
    };
    assert_eq!(example_run(&mut q), Ok(()));
    assert_eq!(q.launches, 3);
    // Each launch uploads the paged tables (buffer 1: length, added, three pages) and the recurrent
    // ones (buffer 2: length, added, unit).
    assert_eq!(
        q.uploads,
        vec![
            (1, 0, vec![0, 3, 0, 1, 2]),
            (2, 0, vec![0, 3, 0]),
            (1, 0, vec![3, 3, 0, 1, 2]),
            (2, 0, vec![3, 3, 0]),
            (1, 0, vec![6, 2, 0, 1, 2]),
            (1, 5, vec![4, 2, 0, 3, 0]),
            (2, 0, vec![6, 2, 0]),
        ]
    );
}

#[test]
fn a_refused_send_ends_the_run() {
    let mut q = Refusing { asked: 0 };
    assert_eq!(example_run(&mut q), Err(SendError::Refused));
    assert_eq!(q.asked, 1);
}
