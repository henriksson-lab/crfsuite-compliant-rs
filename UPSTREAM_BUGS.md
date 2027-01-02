# Upstream bugs

- Format: 1
- Upstream: CRFsuite 0.12, commit a2a154772798
- Audited: 2027-01-02, 7 rounds
- Not covered: language bindings, optional native libraries and vendor hash implementations

### CRFSUITE-B001: Saving a model can return an uninitialized error code
- Type: uninitialized
- Effect: false-success
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/crf/src/crf1d_encode.c:503-552 and 691, crf1de_save_model
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed
- Old ID: Bug 1

The first two allocation failures and writer creation failure jump to cleanup before ret is set. The caller can mistake failure for success. Rust propagates errors from model construction and file output.

### CRFSUITE-B002: Dictionary strings leak on a model write error
- Type: resource
- Effect: resource-exhaustion
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/crf/src/crf1d_encode.c:605-634, crf1de_save_model
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed
- Old ID: Bug 2

When a label or attribute write fails, control jumps past the free callback for the string returned by dictionary_to_string. The Rust encoder borrows its strings.

### CRFSUITE-B003: CQDB loses its original buffers on failed growth
- Type: resource
- Effect: resource-exhaustion
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/cqdb/src/cqdb.c:211 and 230, cqdb_writer_put
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed
- Old ID: Bug 3

The allocator result replaces the only owning pointer before the error check. The original bucket or backward index buffer leaks if reallocation fails. The Rust writer keeps both arrays in owned vectors.

### CRFSUITE-B004: Log name construction assumes successful allocation
- Type: resource
- Effect: crash
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: frontend/learn.c:75-81, mystrcat
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed
- Old ID: Bug 4

A failed reallocation loses the original pointer and passes a null destination to strcat. The Rust CLI uses owned strings.

### CRFSUITE-B005: The final IWA item can leave parsing stuck at EOF
- Type: logic
- Effect: hang
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: possible
- Evidence: read
- Location: frontend/iwa.c:211-269, iwa_read
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed

After an item without a final newline, the EOF switch does not finish the item state. The port ends the last item and sequence when input ends.

### CRFSUITE-B006: CQDB lookup may not terminate on a damaged table
- Type: validation
- Effect: hang
- Trigger: malformed-file
- Input: database
- Severity: medium
- Security: possible
- Evidence: read
- Location: lib/cqdb/src/cqdb.c:538-562, cqdb_to_id
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed

Lookup relies on finding a matching record or an unused bucket. The port bounds probing by the number of buckets.

### CRFSUITE-B007: Viterbi decoding invalidates cached forward probabilities
- Type: logic
- Effect: wrong-result
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/crf/src/crf1d_context.c:466-518, crf1dc_viterbi and lib/crf/src/crf1d_tag.c:123-134, crf1dt_set_level
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed

Decoding reuses the forward matrix while the tagger still considers the forward and backward probabilities current. A marginal query following a marginal query and a decode can return the wrong value. Rust keeps separate rolling score rows for Viterbi.

### CRFSUITE-B008: An IWA stream read error appears as ordinary EOF
- Type: error-handling
- Effect: false-success
- Trigger: environment
- Input: local
- Severity: medium
- Security: no
- Evidence: read
- Location: frontend/iwa.c:129-140, peek_char
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed

The refill operation maps a zero read count to EOF without checking the stream error flag. The Rust parser returns an I/O error to the caller.

### CRFSUITE-B009: Finite scores can overflow before probability normalization
- Type: numeric
- Effect: wrong-result
- Trigger: rare-valid-input
- Input: user
- Severity: medium
- Security: no
- Evidence: read
- Location: lib/crf/src/crf1d_context.c:169-217, crf1dc_exp_state and crf1dc_alpha_score
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: partial

Exponentiation occurs before row scaling. Large positive or negative scores can give an infinite or zero row sum. The port uses log-space inference for large scores in the tagger. Training retains a separate scaled recurrence.

### CRFSUITE-B010: Empty training reports success after solver failure
- Type: error-handling
- Effect: false-success
- Trigger: malformed-file
- Input: user
- Severity: medium
- Security: no
- Evidence: reproduced
- Location: lib/crf/src/train_lbfgs.c:303-332, crfsuite_train_lbfgs
- Upstream: found in a2a154772798; latest checked: a2a154772798 (2027-01-02); reported: unknown
- Port: fixed

On an empty training file L-BFGS logged invalid dimension error -1020. The frontend nevertheless exited successfully. The port rejects an empty training set. A nonempty dataset whose features are all filtered out is a separate case.
