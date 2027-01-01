# coral-backend-compiled-driver

## Role
What a device that runs compiled programs is to Coral: the trait `ProgramDriver`, which the crate of such a device implements, with the types of its calls and what each call promises.
A promise speaks of the list of the calls that the driver got (`coral_backend_compiled_model::calls`). An array lies on one chip, and a value that is cut over the chips is one array for each chip.
Nothing here decides anything, and no vendor is named.

## Trust
No `assume` and no `external_body`, and nothing here is believed. `coral-plan-ir` (`program_types`) tells Verus the fields of the plan's types. A driver of this trait proves its promises (`std/backends/pjrt`), and what they rest on is said beside each: the library's header, a measurement, or nothing yet.

## Entry points
- `driver::ProgramDriver`: the calls and their promises
- `arrays`: what an array is, and the arguments and results of a program
- `refusal::DriverError`: why a call failed, as data; its `Display` has the words
