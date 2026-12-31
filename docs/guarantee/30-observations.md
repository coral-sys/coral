## 3. What a client observes

### 3.1 The event stream

The claim is stated over one sequence of events, the log, at the engine's
boundary (requirement 3). Its alphabet:

| Event | Origin | Meaning |
| --- | --- | --- |
| `Recv(id, q)` | client | request `q` is received under identifier `id` |
| `CancelIn(id)` | client or server | request `id` is cancelled: its client asked or is gone, or the server cancelled it |
| `StopIn(id, k)` | text frontend | the frontend found stop string `k` in request `id`'s text (untrusted: the claim only allows the end `Done(StopText(k))` after it) |
| `ShutdownIn` | operator | the operator asks the engine to stop |
| `Tok(id, t)` | engine | output `t` (a token, a token block or a tensor) is sent to request `id` |
| `End(id, why)` | engine | request `id`'s stream ends, with cause `why` |
| `Fault` | engine | the run stops (a single request's failure is an `End` with cause fail, 4.3). Why it stopped (a reported platform error, a failed run-time check, a selection with no allowed token, a timeout) is in the engine's record, not in the event |

A received request `q` fixes everything the statement reads about it: its
prompt `p` (token ids and placed items), decoding parameters `θ`, seed (the
client's, or one drawn at receive), and any reference parameters
(section 7.7). Inputs are logged, so every condition that 4.3 puts on the cause
of an end can be checked in the log itself (requirement 3).

The names in the table are this section's notation, not code. The event stream is
generic over the output type; for text, outputs are token ids. Tokenization, detokenization, text-level stop strings
and wire framing are outside the boundary (section 6); the adapter that frames the bytes is trusted under IO (5.1).

### 3.2 The log as an observation

The log only grows: an observation at a later time extends every earlier
one. The statement is therefore a property of every finite prefix (requirement 3).

What reaches a client is a prefix of the log's events for its request, in
log order, each at most once (transport faithfulness). This is part of the
claim: a deployment proves it, or names it as an open premise. It makes the
log the client's view, so a property of the log is a property of what each
client received.

An engine that runs several processes or nodes has one log per claim. A
composed deployment's log is defined in section 7.5.
