# coral-backend-compiled-model

## Role
The model of a device that runs compiled programs, where a program is a kernel: one unit of a plan, one launch. Memory is arrays laid over ranges. A program run is an event of its contract. What
a history of calls did is a device trace, and it meets the assumptions about the device. The backend of such a device states its invariant with it. Proofs alone: nothing here runs.

## Trust
No `assume`, no trusted item. What a theorem here asks for and does not show itself is a named predicate (`keeps_events`). `std/backends/compiled-skeleton` shows three of the four from the session; the fourth, that each program kept to its event, follows from the device's story and the sentence that is believed of a program (`told::theorem_programs`).

## Entry points
- `laid::mem_of`: memory as arrays laid over ranges
- `program::program_ok` and `theorem_program_event`: what is believed of one program run, and that it keeps to its contract event
- `history::theorem_device_assumptions`: what such a device did, written down as a trace, meets the assumptions about the device
- `calls` and `story`: the list of the calls that the driver got, and the story of the log, which is right by that list alone
- `declared::program_right`: what is believed of a declared program, for the arguments that its plan allows; `exact::copies_right`: that it hands on whole numbers exactly, and `exact::copies_checked`, the fact of the data that it does so nowhere else
- `known`: what is believed of a session over such a device: the evidence of an end, and what the host reads out of a slot
- `whole::theorem_told_device`: a device that keeps its story meets the assumptions about the device
- `keeps_events`: what a history has to keep, one named predicate each
