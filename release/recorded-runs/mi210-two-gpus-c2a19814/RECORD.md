# Recorded run of the MI210 server at c2a1981495de

**UNVERIFIED test build.** A checker evaluates conditions on the server's own calls; none of them is one of the claim's trusted assumptions. A recording can show that a condition is false. It proves nothing, and it is evidence for no kernel, receipt, trust row or release.

**The release cut for two MI210s.** This is the commit whose code the release runs: branch release/m1-two-gpu starts at it and adds texts alone. One run whose list of requests takes every step plan for two GPUs.

- Served commit: `c2a1981495de8a278ebfa089aec8f5c38adcf71d`
- Recorded build: that commit plus the recorder, `8303d9c614a84328010dd4621b7305b6755770ae`. It is not the build that is served.
- `diff_recorded.sh` passes the pair. SHA-256 of the diff `37c31ed1893e6daf3aa4015e4c4549da63efe70c6fb7a16a48df5c7bc9aa5b5e`, of the recorder’s own code `4696358111717651257a121454d00dd2704091db6b40a3ed491d06259c56cf02`
- The recorder’s code: read by m1-rec-reader, a reader of another model family: this very code
- Binary of the recorded build: SHA-256 `dae7ca564c1afe06ec3bea4c7f4757f1da2aa7e7a5fdda6e1be2799e974bc343`
- Receipts: the served commit's own
- Asked to start without the test flag, this build answers: coral serve mi210: refused: this build is not verified (0 stand-ins, 0 open proof items, built for tests with --cfg coral_record_calls); --unverified-test-build serves with it for tests and lists them

| GPUs | node | job | server ended with | records on each GPU | conditions refused | false edits refused | recordings that are no whole run, refused |
|---|---|---|---|---|---|---|---|
| 2 | mi2104x | 628259 | 0 | 898, 898 | none | 3 of 3 | 16 of 16 |

## What was not evaluated

- 2 GPU(s), GPU 1: no record asked waits_named; in part only: submissions_at_most_once, logs_ordered, buffers_given, slots_kept, fences_forward, host_buffers_ordered, host_buffer_one_writer, writes_miss, uploads_staged, records_complete, seen_upto, replays_match, replay_ok, run_is_built; not at all: none
- 2 GPU(s), GPU 2: no record asked waits_named, host_buffers_ordered, host_buffer_one_writer, writes_miss; in part only: submissions_at_most_once, logs_ordered, buffers_given, slots_kept, fences_forward, uploads_staged, records_complete, seen_upto, replays_match, replay_ok, run_is_built; not at all: none

The reasons are in `record.json`.

## The receipts

- 2 GPU(s): the server opened with the committed receipts, those that this commit was reviewed with

## The replay evidence

- 2 GPU(s), the server's own line: replay evidence: 24 of 24 step plans for 2 GPUs of hip:gfx90a compared as whole replays (list 47d093b35ac87422fe22ad84ea8508a60e43f9f328e38af0a7c4e3833355bcb5)

## Which step plans the run used, and how often

- 2 GPU(s): 24 of 24 step plans, as requests x steps, with the records of each: 1 x 1 (253), 2 x 2 (109), 4 x 4 (61), 8 x 8 (42), 12 x 12 (24), 16 x 16 (109), 24 x 24 (22), 32 x 32 (30), 32 x 64 (22), 32 x 128 (10), 1 x 256 (3), 32 x 256 (3), 1 x 384 (4), 32 x 384 (4), 1 x 512 (3), 32 x 512 (5), 1 x 768 (3), 32 x 768 (3), 1 x 1024 (3), 32 x 1024 (3), 1 x 1536 (3), 32 x 1536 (3), 1 x 2048 (6), 32 x 2048 (7).
- 2 GPU(s): every step plan of the commit was used.
- 2 GPU(s), the server's own line: prompt mix: off.
- 2 GPU(s): this run was made for every step plan: it used all of them.

## What it does not say

- One run on each number of GPUs named above, of one fixed list of requests. Another order of arrival, another load or another prompt was not seen.
- It is the served commit with a recorder built in, held by the server's own lock as a test build. The served binary itself was not recorded.
- A condition that holds here held of these records. Nothing is proved by it, nothing is said of the trusted assumptions, and nothing of a kernel's numbers.

## Not in the recording

- What the driver was given. The recorder sits above the vendor layer: it shows what the server asked for, not that each call was passed on to the driver. Waits of the GPU on an earlier event that the server asked for: 2 GPU(s), GPU 1: 0; 2 GPU(s), GPU 2: 0. With none asked for, the run says nothing of whether such a wait works.
- What the opening does before the recorder starts: it finds the GPUs, opens the driver and the libraries, and loads the kernels and the matrix products.
- The join of the GPUs, and four calls at the close: a slot given back, a graph destroyed, the collectives ended, and what the drivers do as they are dropped.
- The bytes of the load's uploads, the weights: 2 GPU(s), GPU 1: 8,590,467,072 bytes were not compared; 2 GPU(s), GPU 2: 8,590,467,072 bytes were not compared. The checkpoint's pins are for them.
- All calls stay in memory until the close. A server that is killed leaves no recording, and the judge refuses a run without one.
- An upload's bytes are those that the host wrote into its slot, not read back from the GPU. A graph is recorded by its events, not read back from the driver.

## Beside the rehearsal of the same scenario

- 2 GPU(s): temperature 0.77 is in 32 uploads to device 1
- 2 GPU(s): top_p 0.93 is in 32 uploads to device 1
- 2 GPU(s): proved_mi210_x2 as expected

## Words

- 2 GPU(s): asked alone, the reply left the reference's words at word 13 for prompt 0, where the reference's own two best words are 0.009 apart: a near tie.
- 2 GPU(s): asked alone, the reply left the reference's words at word 31 for prompt 2, where the reference's own two best words are 0.022 apart: a near tie.
- 2 GPU(s): the same 16 prompts were sent three times. 6 of the 32 later replies differ from the first ones; the later waves take most of their input from the prefix cache, so they run other plans in other batches. The judge says nothing of words; m1-lv-serve's PREFIX-MARGINS.md measured such changes as ties of a rounding step.

## SHA-256 of the parts

- 2 GPU(s), recording device-1.jsonl: `5c6d085b0a1a06dd0e3983b835f83ec654aa6de8bedf6a9e1af300ba1ea348a0`
- 2 GPU(s), recording device-2.jsonl: `b1c2a2abbc734bc8c810671978ac300c8812af0149bd618f18f03805d5669298`
- 2 GPU(s), opened with, as the server printed it: the reference model: 668ba2f0e094b74004870b8833fa0b632c8dafc596f5100b0b6389b14a407849
- 2 GPU(s), opened with, as the server printed it: receipt keys: 63869bfa1b7b604188b5e82ca104f77e4add1bff44bcdff6caa57ad75eceb137
- 2 GPU(s), opened with, as the server printed it: receipt records: 82185250ff262e5429841f6d58b63f1994bf4c6454917139ce31c87fcb55a1ab
- 2 GPU(s), opened with, as the server printed it: this build's list of reviewed receipts, 439 lines: 02a96085abe968fefbb18f3d28adf10b3a50db791deec701433af37e0a2f27fc
- 2 GPU(s), opened with, as the server printed it: kernel manifests: 9e5d567a8ab6b51b961e05818b7bd1499daa8c64028c1bacc2d7241eb0a4cdee
- 2 GPU(s), opened with, as the server printed it: pick manifests: 57ee0bdc990e7d5c240ad6b631a689c4186054bb4ca9d917e2512367ea6222e0
- 2 GPU(s), opened with, as the server printed it: ROCm closure: 79f55bf711b68319bf66557725d521e3d9eedd2ac3bcda35b4126c19ab051601
- 2 GPU(s), opened with, as the server printed it: hipBLASLt: 8c4e3458e04d5cc14c7ddcb80200d70422c4647f25e410799928b9bc8e265ec7
- 2 GPU(s), opened with, as the server printed it: collective library: edb2ba7589737167b58725b51fd9c42ca6ef39015b47c13c9cb298343f6bcac1
- 2 GPU(s), opened with, as the server printed it: a checkpoint file: f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b
- 2 GPU(s), opened with, as the server printed it: a checkpoint file: c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0
- 2 GPU(s), opened with, as the server printed it: a checkpoint file: d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383
- 2 GPU(s), opened with, as the server printed it: a checkpoint file: e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d
- 2 GPU(s), opened with, as the server printed it: a checkpoint file: 41c63d690529dd7469bd94a2087218d29915ac63f2f22d2f0f945c33cc851554
- `Cargo.lock` of the recorded build, the third-party versions: `7c01b1f8e8649a2fcd75cc20dcc886a86ababe47ee2f84ebe635a8cd9ef6507a`. Built from the lock kept with the plain run, `59bd00f1efaa35c12ffb1b9df0266bbe55004691b5acd6ef2bcd0a91c27c4865`: 130 crates of others in the kept lock, 130 in this one; only there: []; only here: []
- judge: `b1ce3f2893ebf30360e0c11d03cf56e746f994fe40b87518f30ec1b095f9487a`
- `scenario_all.py`, as it was at the run: `a08d45638e83d2f8b309e052e8f8bae359e30db46c1eb6a44c1f4d29f2d918f9`
- `diff_recorded.sh`, as it was at the run: `e5e7d993791689e968d19a673949bc1d511c6408de4feb35348f0c604feecdc6`

## Time

- STEP recorder on top, diff checked, pushed: 20 s (19:18:41)
- STEP build: 255 s (19:22:56)
- STEP files: 33 s (19:23:34)
- STEP upload and submit: 15 s (19:23:49)
- STEP 2 GPU(s) ran and fetched: 504 s from the start
- STEP 2 GPU(s) judged: 42 s
- STEP 2 GPU(s) false edits: 107 s
- STEP all, from the commit's name: 658 s (19:29:19)
- 2 GPU(s), on the node: start to answer 99.8 s
- 2 GPU(s), on the node: scenario 26.9 s
- 2 GPU(s), on the node: stop, close and write the recording 5.5 s
- 2 GPU(s), on the node: gzip 1.7 s
