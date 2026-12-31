//! **Reads a checkpoint's weight files beside the rest of a start** ([`WeightReader`]): a start
//! builds its plans and reads some hundred gigabytes, and neither needs the other. Nothing here
//! decides whether a file is right: the checked startup sums the bytes that this hands over.
//!
//! All files are read at once, in pieces, by as many threads as the process has, [`READERS`] at
//! most ([`weight_files`]): a checkpoint of a few long files is read as fast as one of many.
use crate::files::{after_header, at, length};
use coral_plan_schema::open::WeightBytes;
use coral_server_command::FileRead;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, spawn, JoinHandle};

/// The most threads that read at once. An NVMe disk gave as much to eight as to four, a fifth less
/// to sixteen, and to thirty-two a third of that.
const READERS: usize = 8;
/// The bytes that one thread takes at a time, and between two looks at whether somebody still waits
/// for them.
const PIECE: usize = 1 << 25;

/// A weight file to read: its path, its name and its pin.
pub(crate) type Asked = (PathBuf, String, [u8; 32]);
/// The files, or the refusal of the first that cannot be read.
type Read = Result<Vec<WeightBytes>, String>;

/// A piece of a file: which file it is of, where in the file it begins, and where its bytes go.
struct Piece<'a> {
    of: usize,
    from: u64,
    to: &'a mut [u8],
}

/// **The checkpoint file at `path`, with its pin `digest`**, split behind the header, whose length
/// the first 8 bytes give. Refused: a file shorter than those say.
///
/// # Errors
/// The file cannot be read, by its path.
pub fn weight_file(path: &Path, name: &str, digest: [u8; 32]) -> Result<WeightBytes, String> {
    let one = [(path.to_path_buf(), name.to_string(), digest)];
    let mut read = weight_files(&one, |_| (), &AtomicBool::new(false))?;
    read.pop().ok_or("no file was asked for".to_string())
}

/// The files `asked`, in their order, each as [`weight_file`] gives it. `done` is called with each
/// once it was read whole. Once `stopped` says so, or a piece could not be read, no further one is
/// begun.
fn weight_files(asked: &[Asked], done: FileRead, stopped: &AtomicBool) -> Read {
    let mut opened: Vec<(File, u64)> = vec![];
    let mut read: Vec<WeightBytes> = vec![];
    for (path, name, digest) in asked {
        let (file, header, rest) = after_header(path)?;
        opened.push((file, header.len() as u64));
        read.push(WeightBytes {
            name: name.clone(),
            header,
            // The system gives these pages when a piece is written into them.
            data: vec![0; length(path, rest)?],
            digest: *digest,
        });
    }
    // The pieces of each file that are not read yet. A file without any is read already.
    let left: Vec<_> = read
        .iter()
        .map(|w| AtomicUsize::new(w.data.len().div_ceil(PIECE)))
        .collect();
    for ((file, _), _) in opened
        .iter()
        .zip(&left)
        .filter(|(_, n)| n.load(Ordering::Relaxed) == 0)
    {
        done(file);
    }
    let pieces = read
        .iter_mut()
        .zip(&opened)
        .enumerate()
        .flat_map(|(of, (w, (_, header)))| {
            (0u64..)
                .zip(w.data.chunks_mut(PIECE))
                .map(move |(k, to)| Piece {
                    of,
                    from: header + k * PIECE as u64,
                    to,
                })
        });
    let queue = Mutex::new(pieces);
    // Of the files that could not be read, the first in the order asked, and why.
    let refused: Mutex<Option<(usize, String)>> = Mutex::new(None);
    let ended = AtomicBool::new(false);
    let next = || queue.lock().unwrap_or_else(PoisonError::into_inner).next();
    let read_pieces = || {
        while !stopped.load(Ordering::Relaxed) && !ended.load(Ordering::Relaxed) {
            let Some(Piece { of, from, to }) = next() else {
                return;
            };
            let file = &opened[of].0;
            if let Err(e) = file.read_exact_at(to, from) {
                let mut first = refused.lock().unwrap_or_else(PoisonError::into_inner);
                if first.as_ref().is_none_or(|(at, _)| of < *at) {
                    *first = Some((of, at(&asked[of].0)(e)));
                }
                ended.store(true, Ordering::Relaxed);
            } else if left[of].fetch_sub(1, Ordering::AcqRel) == 1 {
                done(file);
            }
        }
    };
    let readers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(READERS);
    thread::scope(|s| {
        let all: Vec<_> = (0..readers).map(|_| s.spawn(read_pieces)).collect();
        // Joined one by one: the scope by itself waits only for the closures, not for the threads.
        for reader in all {
            reader
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    });
    if let Some((_, why)) = refused.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(why);
    }
    if left.iter().any(|n| n.load(Ordering::Acquire) > 0) {
        return Err("nobody waits for the weights any more".to_string());
    }
    Ok(read)
}

/// **The weight files on their way into memory**, each with its pin, read by threads of their own.
/// A start that is refused meanwhile drops this value: no further piece is begun, and no thread is
/// left.
pub(crate) struct WeightReader {
    stopped: Arc<AtomicBool>,
    thread: Option<JoinHandle<Read>>,
}

impl WeightReader {
    /// Begins to read `files`. `done` is called with each once it was read to its end.
    pub(crate) fn begin(files: Vec<Asked>, done: FileRead) -> WeightReader {
        let stopped = Arc::new(AtomicBool::new(false));
        let seen = stopped.clone();
        let thread = spawn(move || weight_files(&files, done, &seen));
        WeightReader {
            stopped,
            thread: Some(thread),
        }
    }

    /// The files in the order given, once all are read.
    ///
    /// # Errors
    /// The refusal of the first file in that order that cannot be read, by its path.
    pub(crate) fn read(mut self) -> Read {
        let thread = self.thread.take().ok_or("the weights were read before")?;
        thread
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }
}

impl Drop for WeightReader {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            // What it read, or why it did not, is of a start that is refused for another reason.
            let _unread = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{at, weight_file, Asked, WeightReader, PIECE};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    /// The files read to their end since [`ENDED`] was set to 0. One test at a time counts.
    static ENDED: AtomicUsize = AtomicUsize::new(0);
    static ALONE: Mutex<()> = Mutex::new(());

    fn ended(_: &std::fs::File) {
        ENDED.fetch_add(1, Ordering::SeqCst);
    }

    /// `count` files of a header of two bytes and `len` zeros behind it, in a folder of their own.
    fn made(name: &str, count: usize, len: u64) -> (PathBuf, Vec<Asked>) {
        let at = std::env::temp_dir().join(format!("coral-weights-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&at).unwrap();
        let one = |i: usize| {
            let path = at.join(format!("{i}.safetensors"));
            let mut head = 2u64.to_le_bytes().to_vec();
            head.extend_from_slice(b"{}");
            std::fs::write(&path, head).unwrap();
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_len(10 + len).unwrap();
            (path, format!("{i}"), [u8::try_from(i).unwrap(); 32])
        };
        let files = (0..count).map(one).collect();
        (at, files)
    }

    #[test]
    fn the_files_come_whole_in_the_order_asked() {
        let _one = ALONE.lock();
        let (at, files) = made("whole", 20, 3);
        ENDED.store(0, Ordering::SeqCst);
        let read = WeightReader::begin(files, ended).read().unwrap();
        for (i, w) in read.iter().enumerate() {
            assert_eq!(
                (w.name.clone(), w.digest, w.data.len()),
                (format!("{i}"), [u8::try_from(i).unwrap(); 32], 3)
            );
        }
        assert_eq!((read.len(), ENDED.load(Ordering::SeqCst)), (20, 20));
        std::fs::remove_dir_all(at).unwrap();
    }

    #[test]
    fn a_file_that_is_not_there_is_refused_by_its_path() {
        let _one = ALONE.lock();
        let (at, mut files) = made("missing", 3, 3);
        files[1].0 = at.join("nobody");
        let why = WeightReader::begin(files, ended)
            .read()
            .map(|_| ())
            .unwrap_err();
        assert!(why.contains("nobody"), "{why}");
        std::fs::remove_dir_all(at).unwrap();
    }

    /// A start that is refused drops the reader: of files that take long none comes to its end, and
    /// no thread reads on.
    #[test]
    fn a_dropped_reader_ends_before_its_files_do() {
        let _one = ALONE.lock();
        let (at, files) = made("dropped", 2, 1 << 32);
        ENDED.store(0, Ordering::SeqCst);
        drop(WeightReader::begin(files, ended));
        assert_eq!(ENDED.load(Ordering::SeqCst), 0);
        std::fs::remove_dir_all(at).unwrap();
    }

    /// A file is split where its first word says. One whose header would be longer than the file,
    /// or that is shorter than the word, is refused.
    #[test]
    fn a_checkpoint_file_is_cut_after_its_header() -> Result<(), String> {
        let path =
            std::env::temp_dir().join(format!("coral-serve-boot-weight-{}", std::process::id()));
        let cut = |bytes: &[u8]| {
            std::fs::write(&path, bytes).map_err(at(&path))?;
            weight_file(&path, "w", [7; 32]).map(|w| (w.name, w.header, w.data, w.digest))
        };
        let file = [&3u64.to_le_bytes()[..], b"{ }", b"data"].concat();
        assert_eq!(
            cut(&file),
            Ok((
                "w".to_string(),
                file[..11].to_vec(),
                b"data".to_vec(),
                [7; 32]
            ))
        );
        assert_eq!(cut(&file[..11]).map(|w| w.2), Ok(vec![]), "no data");
        assert!(cut(&file[..10]).is_err_and(|e| e.contains("longer than the file")));
        assert!(cut(&u64::MAX.to_le_bytes()).is_err_and(|e| e.contains("longer than the file")));
        assert!(cut(&file[..7]).is_err());
        std::fs::remove_file(&path).map_err(at(&path))
    }

    /// Files longer than a piece, each byte its own by its place: every one comes home to its
    /// place, whichever thread read it. Each file is told of once.
    #[test]
    fn long_files_come_whole_from_their_pieces() {
        let _one = ALONE.lock();
        let (at, files) = made("long", 3, 0);
        ENDED.store(0, Ordering::SeqCst);
        let word = |file: usize, k: usize| ((file as u64) << 40 | k as u64).to_le_bytes();
        let long = |file: usize| -> Vec<u8> {
            let words = (2 * PIECE + 8 * file) / 8;
            (0..words).flat_map(|k| word(file, k)).collect()
        };
        for (i, (path, ..)) in files.iter().enumerate() {
            let head = std::fs::read(path).unwrap();
            std::fs::write(path, [head, long(i)].concat()).unwrap();
        }
        let read = WeightReader::begin(files, ended).read().unwrap();
        for (i, w) in read.iter().enumerate() {
            assert!(w.data == long(i), "file {i}");
        }
        assert_eq!(ENDED.load(Ordering::SeqCst), 3);
        std::fs::remove_dir_all(at).unwrap();
    }

    /// A file that is cut short once it was opened is refused by its path, and not told of.
    #[test]
    fn a_file_shorter_than_it_said_is_refused() {
        let _one = ALONE.lock();
        ENDED.store(0, Ordering::SeqCst);
        let (at, files) = made("short", 1, 0);
        let mut head = 90u64.to_le_bytes().to_vec();
        head.extend_from_slice(b"{}");
        std::fs::write(&files[0].0, head).unwrap();
        let why = WeightReader::begin(files, ended)
            .read()
            .map(|_| ())
            .unwrap_err();
        assert!(why.contains("0.safetensors"), "{why}");
        assert_eq!(ENDED.load(Ordering::SeqCst), 0);
        std::fs::remove_dir_all(at).unwrap();
    }
}
