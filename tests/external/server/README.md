# external-server

## Role

The external server program of tests/external (see its README.md): one `Application` with a card of its own, which serves Llama 3.1 through the shared
boot, and a `main` that hands it to `coral_server_command::run`. The card is made up and opens nothing, and the target says so among its stand-ins (parts of a build that are not real).

## Trust

None: test code outside the claim.

## Entry points

`src/main.rs`.
