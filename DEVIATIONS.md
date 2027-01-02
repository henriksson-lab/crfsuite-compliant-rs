# Port deviations

- Format: 1
- Upstream: CRFsuite 0.12, commit a2a154772798
- Audited: 2027-01-02, 7 rounds
- Not covered: language bindings, optional native libraries and vendor hash implementations

### CRFSUITE-D001: Reproducible shuffling
- Reason: determinism
- Output: order
- Upstream: uses the platform C random number generator seeded with zero
- Here: uses ChaCha12Rng with seed zero unless --seed selects another value

Shuffled training and group splits can produce different weights and predictions.

### CRFSUITE-D002: Console output
- Reason: portability
- Output: formatting
- Upstream: prints additional banners and timing information
- Here: prints shorter diagnostics and omits some progress preambles

### CRFSUITE-D003: Unicode labels and attributes
- Reason: portability
- Output: content
- Upstream: reads byte strings
- Here: preserves UTF-8 fields and maps each byte of a non-UTF-8 field to the corresponding Unicode code point

Arbitrary legacy byte strings cannot always round-trip through the string API. Use UTF-8 for interoperable model dictionaries.

### CRFSUITE-D004: Checked library calls
- Reason: api
- Output: none
- Upstream: uses C status codes and mutable caller-owned buffers
- Here: encoder construction, training, tagging and serialization return Result

A failed tagger set clears the current inference state. The tagger validates referenced features when scoring the instance.

### CRFSUITE-D005: Exponential functions and precision
- Reason: precision
- Output: numeric
- Upstream: uses the platform exponential function or a compile-time SSE approximation
- Here: uses the platform exponential by default and offers the scalar approximation via sse-exp

The tagger switches to log-space inference for extreme score ranges. Ordinary scores retain the scaled forward and backward recurrence.

### CRFSUITE-D006: Saving trained models
- Reason: safety
- Output: none
- Upstream: writes to the requested file directly
- Here: stages a model in the destination directory and replaces the file after syncing it

The CLI refuses output paths that refer to training files and refuses symlinks or special files as destinations. A replacement gets the staged file's permissions.

### CRFSUITE-D007: Missing training data
- Reason: safety
- Output: none
- Upstream: without file arguments, training ignores standard input and proceeds with an empty dataset
- Here: reports an empty training set and leaves the requested model unchanged

Supply a dash as a filename to train from standard input.
