# external-session-cached

## Role

The session of `..` with Coral's prefix cache: `coral_std::policies::RadixCache`, feature `policy-prefix-cache`, stands where `NoReuse` stands there. A request goes on from the whole pages of its beginning that an earlier request filled.

Its only packages of Coral's are `coral-sdk` and `coral-std`. A server needs three things for it: the policy's name and `RadixConfig` when the session starts (`src/lib.rs`), a store of pages in the settings, and `with_prefix_cache` on Coral's scheduler (`run/src/lib.rs`). Without the last one nothing is reused.

## Proved

By Verus, of `start`: what `external_session::start` promises. Coral's release claim stands behind all that the session gives out, whatever pages a request went on from.

## Tested

`run/tests/reuse.rs`, by the scheduler's own count of prompt tokens that nobody ran again. The tokens are each time those of a session under `NoReuse` and of a plain loop.

- Two requests with the same first two pages: the second reuses both.
- Two requests with other first pages and the same second page: nothing is reused.
- Of six equal tokens the one whole page is reused, and also after the request that filled it has ended.
- Two planted faults: a scheduler that does not look for beginnings, and a beginning that is taken for another one.

## Trust

None: test code outside the claim.

## Entry points

`start` (`src/lib.rs`); `run` (`run/src/lib.rs`).
