//! **Does the binding work on a real plugin?** One line for each step with its time: `ok`, `NO` for
//! one that failed, `--` for one that only tells what the plugin does. After a failure all goes on
//! that does not need what the step was to give. The end is `SMOKE OK`, or the list of what failed
//! and an exit code of 1.
//!
//! It is a test of the crate, for it makes the binding's own calls, past the list of `library.rs`,
//! and no build of the library has it. It wants a device, so it runs by hand alone. Its words stand
//! in one variable:
//!
//! ```text
//! cargo test --release --no-run --lib -p coral-driver-pjrt     the program is what this names
//! CORAL_PJRT_SMOKE="<full path of the plugin> <its SHA-256, or -> [<chips, or 0 for all> [open | rows]]" \
//!     <the program> --exact smoke::on_a_real_plugin --ignored --nocapture
//! ```
//!
//! Start the program itself: `cargo test` sets `LD_LIBRARY_PATH`, which the opening refuses. The
//! harness has a thread of its own, so the opening allows two here, and one everywhere else. With
//! `open` it ends before the first execution. With `rows` it asks another thing and nothing else:
//! which replica each row of a program's devices is.
use crate::client::{replicas_on, Executable, Plugin, PjrtClient};
use crate::exec::{Buffer, DeviceInputs, PjrtEvent, PjrtReading, Started};
use crate::{BufferType, PjrtError};
use coral_tcb::digest::sha256;
use std::cell::RefCell;
use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

type Outcome<T> = Result<T, Box<dyn Error>>;

/// No step takes as long as this.
const LIMIT: Duration = Duration::from_secs(60);
/// The side of the slow step's matrices.
const SIDE: usize = 2048;
/// How often the slow step moves its columns.
const MOVES: usize = 400;

/// Each chip adds its two inputs, and the chips add up what they have.
fn sum_program(chips: usize) -> String {
    let group: Vec<String> = (0..chips).map(|c| c.to_string()).collect();
    format!(
        r#"module @sum {{
  func.func public @main(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {{
    %own = stablehlo.add %a, %b : tensor<4xi32>
    %all = "stablehlo.all_reduce"(%own) <{{replica_groups = dense<[[{}]]> : tensor<1x{chips}xi64>}}> ({{
    ^bb0(%x: tensor<i32>, %y: tensor<i32>):
      %z = stablehlo.add %x, %y : tensor<i32>
      stablehlo.return %z : tensor<i32>
    }}) : (tensor<4xi32>) -> tensor<4xi32>
    return %all : tensor<4xi32>
  }}
}}"#,
        group.join(", ")
    )
}

/// The state is donated. Its columns are moved `MOVES` times by a matrix that the program does not
/// know, which takes the chip many milliseconds, and `%add` is added to each element.
fn slow_program() -> String {
    format!(
        r#"module @slow {{
  func.func public @main(%state: tensor<{SIDE}x{SIDE}xf32> {{tf.aliasing_output = 0 : i32}}, %move: tensor<{SIDE}x{SIDE}xf32>, %add: tensor<f32>) -> tensor<{SIDE}x{SIDE}xf32> {{
    %none = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %last = stablehlo.constant dense<{MOVES}> : tensor<i32>
    %r:2 = stablehlo.while(%i = %none, %s = %state) : tensor<i32>, tensor<{SIDE}x{SIDE}xf32>
      cond {{
        %go = stablehlo.compare LT, %i, %last : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %go : tensor<i1>
      }} do {{
        %t = stablehlo.dot_general %s, %move, contracting_dims = [1] x [0] : (tensor<{SIDE}x{SIDE}xf32>, tensor<{SIDE}x{SIDE}xf32>) -> tensor<{SIDE}x{SIDE}xf32>
        %j = stablehlo.add %i, %one : tensor<i32>
        stablehlo.return %j, %t : tensor<i32>, tensor<{SIDE}x{SIDE}xf32>
      }}
    %wide = stablehlo.broadcast_in_dim %add, dims = [] : (tensor<f32>) -> tensor<{SIDE}x{SIDE}xf32>
    %out = stablehlo.add %r#1, %wide : tensor<{SIDE}x{SIDE}xf32>
    return %out : tensor<{SIDE}x{SIDE}xf32>
  }}
}}"#
    )
}

/// Each chip gives its number with the number of its own replica added.
const WHO: &str = r"module @who {
  func.func public @main(%own: tensor<i32>) -> tensor<i32> {
    %r = stablehlo.replica_id : tensor<ui32>
    %s = stablehlo.convert %r : (tensor<ui32>) -> tensor<i32>
    %out = stablehlo.add %own, %s : tensor<i32>
    return %out : tensor<i32>
  }
}";

/// A step failed whose result the next ones need. Its failure is in the list already.
struct Stopped;

/// The steps so far.
#[derive(Default)]
struct Smoke {
    /// Each step that failed, with the reason.
    failed: RefCell<Vec<String>>,
}

impl Smoke {
    fn line(&self, mark: &str, began: Instant, words: &str) {
        let ms = began.elapsed().as_secs_f64() * 1e3;
        println!("{mark} {ms:10.3} ms  {words}");
    }

    /// Runs one step whose result the next ones need. `run` gives it and its words.
    fn step<T>(
        &self,
        name: &str,
        run: impl FnOnce() -> Outcome<(T, String)>,
    ) -> Result<T, Stopped> {
        let began = Instant::now();
        match run() {
            Ok((made, words)) => {
                self.line("ok", began, &format!("{name}: {words}"));
                Ok(made)
            }
            Err(why) => {
                let failure = format!("{name}: {why}").replace('\n', " ");
                self.line("NO", began, &failure);
                self.failed.borrow_mut().push(failure);
                Err(Stopped)
            }
        }
    }

    /// Runs one step that nothing after it needs.
    fn test(&self, name: &str, run: impl FnOnce() -> Outcome<String>) {
        // Its failure is in the list, and the rest goes on.
        let (Ok(()) | Err(Stopped)) = self.step(name, || Ok(((), run()?)));
    }

    /// Tells what the plugin does where nothing is promised. It cannot fail the run.
    fn tell(&self, name: &str, run: impl FnOnce() -> Outcome<String>) {
        let began = Instant::now();
        let said = run().unwrap_or_else(|why| format!("an error: {why}"));
        self.line("--", began, &format!("{name}: {}", said.replace('\n', " ")));
    }

    /// The last words. Whether all went well.
    fn end(&self) -> (bool, String) {
        let failed = self.failed.borrow();
        if failed.is_empty() {
            return (true, "SMOKE OK".into());
        }
        let list: String = failed.iter().map(|f| format!("\n  {f}")).collect();
        (false, format!("SMOKE FAILED at {}:{list}", failed.len()))
    }
}

fn check(holds: bool, what: &str) -> Outcome<()> {
    if holds {
        Ok(())
    } else {
        Err(format!("this does not hold: {what}").into())
    }
}

/// The error of a call that had to fail, by a word of its reason.
fn refused<T>(call: Result<T, PjrtError>, word: &str) -> Outcome<String> {
    match call {
        Ok(_) => Err("it was not refused".into()),
        Err(why) if why.message.contains(word) => {
            let line = why.to_string().replace('\n', " ");
            Ok(line.chars().take(200).collect())
        }
        Err(why) => Err(format!("refused, but for another reason: {why}").into()),
    }
}

fn over(event: PjrtEvent) -> Outcome<()> {
    check(event.wait(LIMIT)?, "it ends within a minute")?;
    Ok(event.destroy()?)
}

fn all_over(events: Vec<PjrtEvent>) -> Outcome<()> {
    events.into_iter().try_for_each(over)
}

fn read(buffer: &Buffer) -> Outcome<Vec<u8>> {
    let (reading, copied) = buffer.read()?;
    over(copied)?;
    bytes_of(reading)
}

/// What a read-back brought. Its event has ended.
fn bytes_of(reading: PjrtReading) -> Outcome<Vec<u8>> {
    Ok(reading.into_bytes()?)
}

fn whole(values: impl IntoIterator<Item = i32>) -> Arc<Vec<u8>> {
    Arc::new(values.into_iter().flat_map(i32::to_le_bytes).collect())
}

fn fractions(values: impl IntoIterator<Item = f32>) -> Arc<Vec<u8>> {
    Arc::new(values.into_iter().flat_map(f32::to_le_bytes).collect())
}

/// The slow step's state at the start: whole numbers under 200, which the chip's narrow products
/// keep.
fn state_at(chip: usize, row: usize, column: usize) -> f32 {
    let value = (row * 7 + column * 3 + chip * 11) % 200;
    f32::from(u8::try_from(value).unwrap_or(0))
}

/// The state after `steps` steps that added `added` in all.
fn state_after(chip: usize, steps: usize, added: f32) -> Arc<Vec<u8>> {
    let moved = (steps * MOVES) % SIDE;
    fractions((0..SIDE * SIDE).map(|at| {
        let (row, column) = (at / SIDE, at % SIDE);
        state_at(chip, row, (column + SIDE - moved) % SIDE) + added
    }))
}

/// The buffers of one chip.
fn gets<'a>(buffers: &[&'a Buffer]) -> DeviceInputs<'a> {
    DeviceInputs {
        buffers: buffers.to_vec(),
    }
}

/// The one output of each chip.
fn only_outputs(started: Started) -> Outcome<(Vec<Buffer>, Vec<PjrtEvent>)> {
    let mut buffers = Vec::new();
    for mut chip in started.outputs {
        check(chip.buffers.len() == 1, "a chip gives one output")?;
        buffers.extend(chip.buffers.pop());
    }
    Ok((buffers, started.done))
}

fn destroy_all(buffers: impl IntoIterator<Item = Buffer>) -> Outcome<()> {
    for buffer in buffers {
        buffer.destroy()?;
    }
    Ok(())
}

/// What the plugin does with `argument` in the place of a program's second one, on chip 0.
fn with_another(
    program: &Executable,
    inputs: &[DeviceInputs<'_>],
    argument: &Buffer,
) -> Outcome<String> {
    let mut wrong: Vec<DeviceInputs<'_>> = inputs.iter().map(|own| gets(&own.buffers)).collect();
    wrong[0].buffers[1] = argument;
    let started = match program.execute(&wrong, &[]) {
        Ok(started) => started,
        Err(why) => return Ok(format!("refused: {why}")),
    };
    let (outputs, done) = only_outputs(started)?;
    all_over(done)?;
    let given = read(&outputs[0])?;
    destroy_all(outputs)?;
    Ok(format!("TAKEN, and chip 0 gave the bytes {given:?}"))
}

/// The sum of all chips, some times over, and what must be refused in between.
fn sums(
    smoke: &Smoke,
    client: &PjrtClient,
    program: &Executable,
    chips: usize,
) -> Result<(), Stopped> {
    let four = |chip, values: [i32; 4]| {
        Buffer::from_host(client, chip, whole(values), BufferType::S32, &[4])
    };
    let (first, second, expected) = smoke.step("two small inputs to each chip", || {
        let count = i32::try_from(chips)?;
        let mut first = Vec::new();
        let mut second = Vec::new();
        for (chip, number) in (0..chips).zip(0..) {
            first.push(four(chip, [number, 10, -number, 1_000_000])?);
            second.push(four(chip, [1, number, 2, 3])?);
        }
        let numbers = count * (count - 1) / 2;
        let expected = whole([
            numbers + count,
            10 * count + numbers,
            2 * count - numbers,
            1_000_003 * count,
        ]);
        Ok(((first, second, expected), format!("{} buffers", 2 * chips)))
    })?;
    let inputs: Vec<DeviceInputs<'_>> = first
        .iter()
        .zip(&second)
        .map(|(a, b)| gets(&[a, b]))
        .collect();
    let once = || -> Outcome<()> {
        let (outputs, done) = only_outputs(program.execute(&inputs, &[])?)?;
        for output in &outputs {
            check(
                read(output)?[..] == expected[..],
                "each chip has the sum of all",
            )?;
        }
        all_over(done)?;
        destroy_all(outputs)
    };
    smoke.test("the sum over all chips, 50 times", || {
        let mut times = Vec::new();
        for _ in 0..50 {
            let began = Instant::now();
            once()?;
            times.push(began.elapsed());
        }
        times.sort();
        let (median, longest) = (times[25], times[49]);
        Ok(format!(
            "each right; median {median:?}, longest {longest:?}"
        ))
    });
    // The plugin may compare no more than the sizes on the chip: the caller compares what the
    // arrays are.
    smoke.tell("an argument of another length", || {
        let long = Buffer::from_host(client, 0, whole(0..8), BufferType::S32, &[8])?;
        let said = with_another(program, &inputs, &long)?;
        long.destroy()?;
        Ok(said)
    });
    smoke.tell("an argument of another type", || {
        let ones = fractions([1.0; 4]);
        let other = Buffer::from_host(client, 0, ones, BufferType::F32, &[4])?;
        let said = with_another(program, &inputs, &other)?;
        other.destroy()?;
        Ok(said)
    });
    smoke.test("an argument too few is refused", || {
        let few: Vec<DeviceInputs<'_>> = first.iter().map(|a| gets(&[a])).collect();
        refused(program.execute(&few, &[]), "")
    });
    smoke.test("the sum after the wrong arguments", || {
        once()?;
        Ok("right".into())
    });
    drop(inputs);
    smoke.test("free the small buffers", || {
        destroy_all(first.into_iter().chain(second))?;
        Ok("all".into())
    });
    Ok(())
}

/// Checks that `bytes` are the state of `chip` after `steps` steps that added `added` in all.
fn check_state(bytes: &[u8], chip: usize, steps: usize, added: f32) -> Outcome<()> {
    let what = format!("the state of chip {chip} after {steps} steps");
    check(bytes[..] == state_after(chip, steps, added)[..], &what)
}

/// The kept input, donation, two steps in flight, and a read that is open when its buffer is
/// donated.
fn slow_steps(
    smoke: &Smoke,
    client: &PjrtClient,
    program: &Executable,
    chips: usize,
) -> Result<(), Stopped> {
    let float =
        |chip, bytes, dims: &[i64]| Buffer::from_host(client, chip, bytes, BufferType::F32, dims);
    // `fixed`: the matrix, and the numbers that the first, the second and the third step add.
    let (state, fixed) = smoke.step("a state and a matrix to each chip", || {
        let side = i64::try_from(SIDE)?;
        // Column c goes to column c + 1.
        let shift = fractions((0..SIDE * SIDE).map(|at| {
            let to = (at / SIDE + 1) % SIDE;
            f32::from(u8::from(at % SIDE == to))
        }));
        let mut state = Vec::new();
        let mut fixed: Vec<[Buffer; 4]> = Vec::new();
        for chip in 0..chips {
            state.push(float(chip, state_after(chip, 0, 0.0), &[side, side])?);
            let number = |n| float(chip, fractions([n]), &[]);
            let shift = float(chip, shift.clone(), &[side, side])?;
            fixed.push([shift, number(1.0)?, number(2.0)?, number(4.0)?]);
        }
        let words = format!("{} MB", chips * SIDE * SIDE * 8 / 1_000_000);
        Ok(((state, fixed), words))
    })?;
    // Begins the step of number `turn` on `state`.
    let begin = |state: &[Buffer], turn: usize, keep: &[i64]| {
        let each = state.iter().zip(&fixed);
        let inputs: Vec<DeviceInputs<'_>> =
            each.map(|(s, f)| gets(&[s, &f[0], &f[turn]])).collect();
        program.execute(&inputs, keep)
    };

    smoke.test("a slow step with its input kept", || {
        let (outputs, done) = only_outputs(begin(&state, 1, &[0])?)?;
        all_over(done)?;
        for input in &state {
            check(!input.is_deleted()?, "the kept input is still there")?;
        }
        for (chip, output) in outputs.iter().enumerate() {
            check_state(&read(output)?, chip, 1, 1.0)?;
        }
        destroy_all(outputs)?;
        Ok("right, and the input is still there".into())
    });
    let (second, first_done) = smoke.step("the first of two steps is begun", || {
        let begun = only_outputs(begin(&state, 1, &[])?)?;
        Ok((begun, "it takes the state for good".into()))
    })?;
    let (third, second_done) = smoke.step("the second takes the first's results", || {
        let begun = only_outputs(begin(&second, 2, &[])?)?;
        Ok((begun, "begun".into()))
    })?;
    smoke.test("the first still runs when the second is begun", || {
        let mut running = 0;
        for event in &first_done {
            running += usize::from(!event.ready()?);
        }
        check(running > 0, "it runs on some chip")?;
        Ok(format!("on {running} of {chips} chips"))
    });
    smoke.test("both are over", || {
        all_over(first_done)?;
        all_over(second_done)?;
        Ok("on every chip".into())
    });
    smoke.test("the donated states are gone", || {
        for input in state.iter().chain(&second) {
            check(input.is_deleted()?, "a donated input is gone")?;
        }
        Ok("both, on every chip".into())
    });
    smoke.test("a donated state is refused", || {
        refused(begin(&state, 1, &[]), "")
    });
    let open = smoke.step("reads of the state begin", || {
        let open: Vec<_> = third.iter().map(Buffer::read).collect::<Result<_, _>>()?;
        Ok((open, format!("{chips} reads")))
    })?;
    let (last, third_done) = smoke.step("a step takes the state while it is read", || {
        let mut copying = 0;
        for (_, copied) in &open {
            copying += usize::from(!copied.ready()?);
        }
        let begun = only_outputs(begin(&third, 3, &[])?)?;
        let words = format!("{copying} of {chips} reads were open just before");
        Ok((begun, words))
    })?;
    smoke.test("the open reads give the state from before", || {
        for (chip, (reading, copied)) in open.into_iter().enumerate() {
            over(copied)?;
            check_state(&bytes_of(reading)?, chip, 2, 3.0)?;
        }
        Ok(format!("{} numbers on each chip", SIDE * SIDE))
    });
    smoke.test("the last state is right on every chip", || {
        all_over(third_done)?;
        for (chip, output) in last.iter().enumerate() {
            check_state(&read(output)?, chip, 3, 7.0)?;
        }
        Ok("after three steps".into())
    });
    smoke.test("free the states", || {
        destroy_all([state, second, third, last].into_iter().flatten())?;
        destroy_all(fixed.into_iter().flatten())?;
        Ok("all".into())
    });
    Ok(())
}

/// **Which replica each row of a program's devices is**, as the plugin says it and as the program
/// itself does, for the chips `ids` in this order.
fn rows(smoke: &Smoke, client: &PjrtClient, ids: &[i32]) -> Result<(), Stopped> {
    let program = smoke.step(&format!("compile who on the chips {ids:?}"), || {
        let made = client.compile(WHO.as_bytes(), &replicas_on(ids))?;
        let again = client.load(&made.serialize()?)?;
        made.destroy()?;
        Ok((again, "and load it from its bytes".into()))
    })?;
    let places = smoke.step("the rows' chips", || {
        let places = program.devices()?;
        let words = format!("at the client's places {places:?}");
        Ok((places, words))
    })?;
    let told = smoke.step("the rows' replicas, as the plugin says", || {
        let told = program.logical_ids()?;
        for (row, id) in told.iter().enumerate() {
            println!(
                "   row {row}: replica {}, partition {}",
                id.replica, id.partition
            );
        }
        check(told.len() == ids.len(), "there is one for each row")?;
        Ok((told, format!("{} of them", ids.len())))
    })?;
    smoke.test("the program gives the same replica on each row", || {
        let mut given = Vec::new();
        for (row, place) in places.iter().enumerate() {
            let own = whole([1000 * i32::try_from(row)?]);
            given.push(Buffer::from_host(
                client,
                *place,
                own,
                BufferType::S32,
                &[],
            )?);
        }
        let inputs: Vec<DeviceInputs<'_>> = given.iter().map(|own| gets(&[own])).collect();
        let (outputs, done) = only_outputs(program.execute(&inputs, &[])?)?;
        all_over(done)?;
        for (row, output) in outputs.iter().enumerate() {
            let want = whole([1000 * i32::try_from(row)? + told[row].replica]);
            let have = read(output)?;
            check(
                have == *want,
                &format!("row {row} gives {want:?}, and not {have:?}"),
            )?;
        }
        destroy_all(outputs)?;
        destroy_all(given)?;
        Ok("each row got its own argument, and is the replica that the plugin says".into())
    });
    smoke.tell("row c is replica c of partition 0", || {
        let right = told.iter().enumerate();
        let other =
            right.filter(|(row, id)| usize::try_from(id.replica) != Ok(*row) || id.partition != 0);
        Ok(match other.count() {
            0 => "for every row".into(),
            n => format!("NOT for {n} rows"),
        })
    });
    smoke.test("unload who", || {
        program.destroy()?;
        Ok("done".into())
    });
    Ok(())
}

fn digest_of(words: &str) -> Outcome<Option<[u8; 32]>> {
    if words == "-" {
        return Ok(None);
    }
    let mut digest = [0; 32];
    check(
        words.len() == 64 && words.is_ascii(),
        "a digest has 64 digits",
    )?;
    for (at, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&words[2 * at..2 * at + 2], 16)?;
    }
    Ok(Some(digest))
}

/// What the command line asks.
struct Asked {
    path: PathBuf,
    digest: Option<[u8; 32]>,
    /// 0: all.
    chips: usize,
    open_only: bool,
    /// Only [`rows`].
    rows_only: bool,
}

fn asked() -> Outcome<Asked> {
    let said = std::env::var("CORAL_PJRT_SMOKE").unwrap_or_default();
    let words: Vec<&str> = said.split_whitespace().collect();
    let [path, digest, more @ ..] = words.as_slice() else {
        return Err(
            "CORAL_PJRT_SMOKE is to be: <plugin> <sha256 or -> [<chips, or 0 for all> [open | rows]]"
                .into(),
        );
    };
    Ok(Asked {
        path: PathBuf::from(path),
        digest: digest_of(digest)?,
        chips: more.first().map_or(Ok(0), |n| n.parse())?,
        open_only: more.get(1).is_some_and(|word| *word == "open"),
        rows_only: more.get(1).is_some_and(|word| *word == "rows"),
    })
}

/// Compiles `text` for the devices `ids`, takes it through its bytes, and gives the one loaded from
/// them.
fn prepare(
    smoke: &Smoke,
    client: &PjrtClient,
    name: &str,
    text: &str,
    ids: &[i32],
) -> Result<Executable, Stopped> {
    let made = smoke.step(&format!("compile {name}"), || {
        let made = client.compile(text.as_bytes(), &replicas_on(ids))?;
        let words = format!("{} chips, gives {:?}", ids.len(), made.outputs()?);
        Ok((made, words))
    })?;
    smoke.test(&format!("the chips of {name}"), || {
        let places: Vec<usize> = (0..ids.len()).collect();
        check(made.devices()? == places, "they are in the order asked")?;
        Ok("in the order asked".into())
    });
    smoke.test(&format!("the optimized program of {name}"), || {
        let (format, code) = made.optimized()?;
        check(!code.is_empty(), "it has bytes")?;
        Ok(format!("{} bytes of {format}", code.len()))
    });
    let saved = smoke.step(&format!("serialize {name}"), || {
        let saved = made.serialize()?;
        let words = format!("{} bytes", saved.len());
        Ok((saved, words))
    })?;
    smoke.test(&format!("half of {name} is refused"), || {
        refused(client.load(&saved[..saved.len() / 2]), "")
    });
    let again = smoke.step(&format!("load {name}"), || {
        Ok((client.load(&saved)?, "from its bytes".into()))
    })?;
    smoke.test(&format!("the loaded {name} is the same"), || {
        check(again.outputs()? == made.outputs()?, "it gives the same")?;
        check(
            again.devices()? == made.devices()?,
            "it runs on the same chips",
        )?;
        Ok("in what it gives and in its chips".into())
    });
    smoke.test(&format!("unload the {name} that was compiled"), || {
        made.destroy()?;
        Ok("the loaded one is used from here".into())
    });
    Ok(again)
}

/// The chips of the machine that this runs on.
const ON: &str = "tpu:v5e";

/// What runs on the chips, for one program.
type Trial = fn(&Smoke, &PjrtClient, &Executable, usize) -> Result<(), Stopped>;

fn run(smoke: &Smoke) -> Result<(), Stopped> {
    let asked = smoke.step("the command line", || Ok((asked()?, "read".into())))?;
    let library = smoke.step("read the library", || {
        let library = std::fs::read(&asked.path)?;
        let words = format!("{} bytes", library.len());
        Ok((library, words))
    })?;
    if asked.digest.is_some() {
        smoke.test("another digest is refused", || {
            refused(
                Plugin::open_under_the_harness(&library, &[0; 32], ON),
                "not the pin",
            )
        });
    }
    // Without a digest in the words the bytes stand under their own.
    let digest = asked.digest.unwrap_or_else(|| sha256(&library));
    let plugin = smoke.step("open", || {
        let plugin = Plugin::open_under_the_harness(&library, &digest, ON)?;
        let (major, minor) = plugin.api_version();
        let words = format!("PJRT C API {major}.{minor}, from a sealed file in memory");
        Ok((plugin, words))
    })?;
    let client = smoke.step("client", || {
        Ok((PjrtClient::create(plugin, &[])?, "made".into()))
    })?;
    smoke.test("platform", || {
        let (name, version) = client.platform()?;
        Ok(format!("{name}, {}", version.replace('\n', ", ")))
    });
    // Whatever stops in here, the client is closed.
    let (Ok(()) | Err(Stopped)) = on_client(smoke, &client, &asked);
    smoke.test("close", || {
        client.close()?;
        Ok("the client".into())
    });
    Ok(())
}

fn on_client(smoke: &Smoke, client: &PjrtClient, asked: &Asked) -> Result<(), Stopped> {
    let ids = smoke.step("devices", || {
        let devices = client.devices()?;
        for d in &devices {
            println!("   at {} id {} {}: {}", d.at, d.id, d.kind, d.description);
        }
        let chips = if asked.chips == 0 {
            devices.len()
        } else {
            asked.chips
        };
        let enough = chips > 0 && chips <= devices.len();
        check(enough, "there are that many chips")?;
        let ids: Vec<i32> = devices.iter().take(chips).map(|d| d.id).collect();
        Ok((ids, format!("{chips} of {}", devices.len())))
    })?;
    if asked.rows_only {
        let back: Vec<i32> = ids.iter().rev().copied().collect();
        // What stops one does not stop the others.
        for run in [rows(smoke, client, &ids), rows(smoke, client, &back)] {
            let (Ok(()) | Err(Stopped)) = run;
        }
        return Ok(());
    }
    smoke.test("a program with a wrong type is refused", || {
        let wrong = "module { func.func public @main(%x: tensor<4xf32>) -> tensor<5xf32> { return %x : tensor<4xf32> } }";
        refused(client.compile(wrong.as_bytes(), &replicas_on(&ids)), "")
    });
    let both: [(&str, String, Trial); 2] = [
        ("sum", sum_program(ids.len()), sums),
        ("slow", slow_program(), slow_steps),
    ];
    // What stops one program does not stop the other.
    for (name, text, trial) in both {
        let Ok(program) = prepare(smoke, client, name, &text, &ids) else {
            continue;
        };
        smoke.test("the second look at what is loaded", || {
            check(client.looked_twice.load(Ordering::Relaxed), "it was made")?;
            let objects = coral_driver_ffi::loaded_ids();
            let names: Vec<&str> = objects.iter().map(|o| o.0.as_str()).collect();
            Ok(format!("{} objects: {}", names.len(), names.join(" ")))
        });
        if !asked.open_only {
            let (Ok(()) | Err(Stopped)) = trial(smoke, client, &program, ids.len());
        }
        smoke.test(&format!("unload {name}"), || {
            program.destroy()?;
            Ok("the loaded one".into())
        });
    }
    Ok(())
}

/// The program.
#[test]
#[ignore = "by hand, on a machine with the plugin's devices"]
fn on_a_real_plugin() {
    let smoke = Smoke::default();
    // What went wrong is in its list.
    let (Ok(()) | Err(Stopped)) = run(&smoke);
    let (well, words) = smoke.end();
    println!("{words}");
    assert!(well, "a step of the smoke test failed");
}

mod tests {
    use super::*;

    #[test]
    fn a_failure_is_in_the_list_and_the_rest_goes_on() {
        let smoke = Smoke::default();
        smoke.test("one", || Ok("fine".into()));
        smoke.tell("two", || Err("the plugin's own way".into()));
        assert_eq!(smoke.end(), (true, "SMOKE OK".into()));

        let made = smoke.step("three", || Ok((3, "made".into())));
        assert!(made.is_ok_and(|n| n == 3));
        assert!(smoke.step::<()>("four", || Err("not made".into())).is_err());
        smoke.test("five", || {
            check(false, "it is so")?;
            Ok("not said".into())
        });
        smoke.test("six", || Ok("still run".into()));
        let list = "SMOKE FAILED at 2:\n  four: not made\n  five: this does not hold: it is so";
        assert_eq!(smoke.end(), (false, list.into()));
    }

    #[test]
    fn what_had_to_be_refused_and_was_not_is_a_failure() {
        assert!(refused(Ok(()), "").is_err());
        let other = || Err::<(), _>(PjrtError::refused("another reason"));
        assert!(refused(other(), "SHA-256").is_err());
        assert!(refused(other(), "reason").is_ok());
    }

    /// The state that the program should leave, reckoned by the slow program's own words on a row.
    #[test]
    fn a_step_moves_each_column_by_its_moves() {
        let start = state_after(1, 0, 0.0);
        let after = state_after(1, 1, 1.0);
        let at = |bytes: &[u8], column: usize| {
            let own = &bytes[4 * column..4 * column + 4];
            f32::from_le_bytes([own[0], own[1], own[2], own[3]])
        };
        assert_eq!(at(&after, MOVES), at(&start, 0) + 1.0);
        assert_eq!(at(&after, 0), at(&start, SIDE - MOVES) + 1.0);
        assert_ne!(after, state_after(1, 2, 1.0));
    }
}
