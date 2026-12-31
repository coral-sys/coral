# external-engine

## Role

The external engine of tests/external (see its README.md): a root with its own policy and frontend over Coral's session and
the external plugin's step rule, operator and number format.

Its frontend, `Console`, sends one request and reads the whole answer: `whole_answer` sleeps while nothing is there, and is woken by the engine.
Its module `countdown` is an engine of a third party that implements Coral's `Engine` trait, with no session of Coral's; that such an engine answers over HTTP is tested in `tests/fake-driver/tests/foreign_engine/`.
Its module `own_executor` has an `Executor` and a `Controller` of its own, makes Coral's standard engine of the two by `coral_runtime_executor::runtime`, runs and closes it by the trait `Engine` alone, and proves whose close it is, before an iteration and after one.
A planted fault there takes the executor closed after an iteration for the one given in; Verus refuses it, since a controller may change the executor.

## Trust

None: test code outside the claim.

## Entry points

`src/lib.rs`; `src/main.rs` is its program.
