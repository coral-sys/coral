# coral-compiled-plants

## Role

Small runs of a device that runs compiled programs, a few bytes and one or two launches each, against the statements of `coral-backend-compiled-model`. Each rule has a run that
keeps it, so that the rule can be true, and a run that breaks that rule alone and is refused.

## Trust

Nothing is trusted here, and no code that ships uses this crate. A case says that a definition refuses a fault; it says nothing of a program that runs on a chip.

## Entry points

- `bytes`: memory, views and arguments that the cases are built from.
- `example`: **`example_run`**, one run of two steps at which the engine kept its duties and the six assumptions about the device are asked and true. Its head says what each part is there for.
  **`example_told`** (`example/told.rs`): the same run meets all that `theorem_told_device` asks, from the list of its driver's calls and a program of which the trusted sentence is true.
  **`a_read_gives_what_was_put`** (`example/slots.rs`): what is believed of a slot that the host reads, true of one log and false of two others.
  **`the_believed_together`** (`example/together.rs`): that run with the host's read, of which the five formulas of what is believed are true together, each with a case; its table says what refuses each. No session is shown to have such a run.
- `hosted`: one run whose host fills a slot with a weight and reads a slot that a read-back filled. **`all_ten_hold`** (`hosted/green.rs`): the ten assumptions and what they ask first, shown each from its own words.
  **`a_run_without_its_weight_is_refused`** (`hosted/red.rs`): the same run, begun without the weight in the host's memory, does not meet the assumption about that memory.
- `exact`: a copy through whole numbers is told apart from one through 16-bit floats.
- `unnamed_word`: a copied row that a word of a table picks, where the event does not name the table: why what is believed of copies asks that the event reads such words.
- `unbounded_pages`: a store whose contract does not bound the pages: why what is believed of a program (`program_right`) speaks of the arguments that a plan allows, and of no others.
- `declared`: that sentence (`program_right`) true of a small store of keys and values, false of a program that writes one byte more, and a new result over an argument refused.
- `small`: the device and the arrays of the cases.
- `kept_rules`: a run for each rule that keeps it.
- `faults`, `pages`: a run for each rule that breaks it, and its twin that is taken.
- `open`: the faults that the definitions take.
- `calls`: a call of each kind, for the four predicates of the model's `keeps_events`.
- `held`: what the backend holds at a launch, against the memory.
- `queue`: two launches on one queue as a run of a plan, for what is asked of a history.
- `values`: wrong reads, which the bytes half of the rules takes and the values half of a contract refuses.
