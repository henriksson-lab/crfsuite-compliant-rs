# crfsuite-compliant-rs

A pure Rust implementation of [CRFsuite](http://www.chokkan.org/software/crfsuite/) — Conditional Random Fields for labeling sequential data.

This is a Rust port of Naoaki Okazaki's CRFsuite 0.12 [chokkan/crfsuite](https://github.com/chokkan/crfsuite), commit [`a2a1547`](https://github.com/chokkan/crfsuite/commit/a2a1547727985e3aff6a35cffe073f57f0223e9d).

* 2027-01-02: Added checked training and tagging APIs, preserved cached marginals during Viterbi decoding, and fixed UTF-8 input and model I/O. See [upstream issues](UPSTREAM_BUGS.md) and [port differences](DEVIATIONS.md).
* 2026-08-01: CI added. randomness handled better
* 2026-05-23: Updated dependency, speed improvements and general audit. speed now on par, benchmarks hopefully more fair
* 2026-04-27: Translation now passes tests. Ready for use but be vigilant to bugs

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Features

- **1st-order linear-chain CRF** with dyad (state + transition) features
- **5 training algorithms**: L-BFGS, L2-SGD, Averaged Perceptron, Passive-Aggressive, AROW
- **Binary-compatible** with C CRFsuite model files: models trained by either implementation can be used by the other on covered fixtures
- Conformance tests compare CLI behavior, model dumps, tagging output, parsing, and selected training paths against the original C implementation

## Installation

```bash
# As a library
cargo add crfsuite-compliant-rs

# As a CLI tool
cargo install crfsuite-compliant-rs
```

## Library usage

Add to your `Cargo.toml`:

```toml
[dependencies]
crfsuite-compliant-rs = { git = "https://github.com/henriksson-lab/crfsuite-compliant-rs", default-features = false }
```

(Use `default-features = false` to omit CLI dependencies.)

### Cargo features

The default feature set includes the CLI. For library-only use, disable default features:

```toml
crfsuite-compliant-rs = { git = "https://github.com/henriksson-lab/crfsuite-compliant-rs", default-features = false }
```

The optional `sse-exp` feature makes `vecexp` use the experimental CRFsuite `USE_SSE` polynomial approximation instead of the default platform `exp` implementation:

```bash
cargo install crfsuite-compliant-rs --features sse-exp
cargo test --features sse-exp
```

For library use:

```toml
crfsuite-compliant-rs = { git = "https://github.com/henriksson-lab/crfsuite-compliant-rs", default-features = false, features = ["sse-exp"] }
```

### Migrating to 0.5

The CLI now requires Rust 1.85 for its temporary-file dependency. Handle `Result` from encoder construction, training, model writing, `CqdbWriter::put` and tagger operations. `Dataset::get` now returns `Option`, and `veccopy` returns the number of elements copied. `Crf1dTagger::new` and inference methods return `TagError` on invalid models, sequences or queries. `num_items()` still returns a count. After a failed `set`, set a valid instance before querying the tagger again.

Read encoder metadata through `num_labels()`, `num_attributes()`, `num_features()`, `features()`, `attr_refs()`, `label_refs()` and `context()`. Low-level context operations now report invalid dimensions and paths through `Result`. Context row lookups and indexed `EncodedBatch` accessors return `Option`.

### Training a model

```rust
use crfsuite_compliant_rs::crf1d::encode::Crf1dEncoder;
use crfsuite_compliant_rs::quark::Quark;
use crfsuite_compliant_rs::train;
use crfsuite_compliant_rs::types::{Attribute, Item, Instance};

// Build training data
let mut labels = Quark::new();
let mut attrs = Quark::new();

let mut instance = Instance::new();
instance.items.push(Item {
    contents: vec![
        Attribute { aid: attrs.get("w=the"), value: 1.0 },
        Attribute { aid: attrs.get("pos=DT"), value: 1.0 },
    ],
});
instance.labels.push(labels.get("B-NP"));

instance.items.push(Item {
    contents: vec![
        Attribute { aid: attrs.get("w=cat"), value: 1.0 },
        Attribute { aid: attrs.get("pos=NN"), value: 1.0 },
    ],
});
instance.labels.push(labels.get("I-NP"));

let instances = vec![instance];

// Initialize encoder and train
let mut encoder = Crf1dEncoder::new(
    &instances,
    labels.num(),    // num_labels
    attrs.num(),     // num_attrs
    0.0,             // min_freq
    false, false,    // possible_states, possible_transitions
).unwrap();

let mut log = train::stdout_logger();
let weights = train::lbfgs::train_lbfgs(
    &mut encoder, &instances,
    0.0, 1.0,           // c1 (L1), c2 (L2)
    100, 6,              // max_iterations, num_memories
    1e-5, 10, 1e-5,      // epsilon, period, delta
    "MoreThuente", 20,   // linesearch, max_linesearch
    &mut log, None,      // no holdout callback
).unwrap();

// Save model
let label_strings: Vec<String> = (0..labels.num())
    .map(|i| labels.to_string(i as i32).unwrap().to_string())
    .collect();
let attr_strings: Vec<String> = (0..attrs.num())
    .map(|i| attrs.to_string(i as i32).unwrap().to_string())
    .collect();
let model_bytes = encoder.save_model(&weights, &label_strings, &attr_strings).unwrap();
std::fs::write("model.bin", &model_bytes).unwrap();
```

### Loading a model and tagging

```rust
use crfsuite_compliant_rs::model::ModelReader;
use crfsuite_compliant_rs::crf1d::tag::Crf1dTagger;
use crfsuite_compliant_rs::types::{Attribute, Item, Instance};

// Load model
let data = std::fs::read("model.bin").unwrap();
let model = ModelReader::open(&data).unwrap();
let mut tagger = Crf1dTagger::new(&model).unwrap();

// Omit features absent from the model dictionary.
let mut inst = Instance::new();
for names in [["w=the", "pos=DT"], ["w=cat", "pos=NN"]] {
    let contents = names.into_iter()
        .filter_map(|name| model.to_aid(name))
        .map(|aid| Attribute { aid, value: 1.0 })
        .collect();
    inst.items.push(Item { contents });
}

tagger.set(&inst).unwrap();
let (labels, score) = tagger.viterbi().unwrap();
println!("Score {score}");
for (t, label_id) in labels.iter().enumerate() {
    let label = model.to_label(*label_id).unwrap_or("?");
    println!("Item {}: {}", t, label);
}
```

## CLI usage

Training requires at least one non-empty sequence. Specify `-` as an input file to read from standard input.

### Training

```bash
# Train with L-BFGS (default)
crfsuite-compliant-rs learn -a lbfgs -m model.bin train.txt

# Train with other algorithms
crfsuite-compliant-rs learn -a l2sgd -m model.bin train.txt
crfsuite-compliant-rs learn -a ap -m model.bin train.txt       # averaged perceptron
crfsuite-compliant-rs learn -a pa -m model.bin train.txt       # passive-aggressive
crfsuite-compliant-rs learn -a arow -m model.bin train.txt

# Set algorithm parameters
crfsuite-compliant-rs learn -a lbfgs -p c2=0.1 -p max_iterations=200 -m model.bin train.txt

# Set deterministic shuffle seed for split and online-trainer shuffles
crfsuite-compliant-rs learn -a ap --seed=42 -m model.bin train.txt
```

### Tagging

```bash
# Basic tagging
crfsuite-compliant-rs tag -m model.bin test.txt

# With reference labels and evaluation
crfsuite-compliant-rs tag -m model.bin -t test.txt

# With probability scores
crfsuite-compliant-rs tag -m model.bin -p test.txt

# With marginal probabilities
crfsuite-compliant-rs tag -m model.bin -i test.txt      # predicted label marginal
crfsuite-compliant-rs tag -m model.bin -l test.txt      # all label marginals
```

### Model inspection

```bash
crfsuite-compliant-rs dump model.bin
```

## Data format

Input uses the IWA (Item With Attributes) format — tab-separated fields, one item per line, blank lines between sequences:

```
LABEL1	attr1:value1	attr2:value2	attr3
LABEL2	attr1:value1	attr4

LABEL1	attr2:value2	attr5:0.5
LABEL3	attr1:value1
```

- First field is the label
- Remaining fields are `attribute:value` pairs (value defaults to 1.0 if omitted)
- Blank lines separate sequences
- `\:` and `\\` escape colons and backslashes in attribute names

## Performance

Original benchmark baseline: the vendored CRFsuite source is commit
`a2a154772798` (`git describe`: `0.12-111-ga2a1547`).

The previous README table used a synthetic fixture and single-run shell timings, so it is not a benchmark claim. For speed and RSS comparisons against original CRFSuite, use the reproducible benchmark harness instead:

```sh
python3 scripts/prepare_conll2000_iwa.py --out-dir .tmp/conll2000
cargo build --release
python3 scripts/bench_original_rss.py \
  --train .tmp/conll2000/train.iwa \
  --test .tmp/conll2000/test.iwa \
  --runs 3 \
  --algos lbfgs,ap,pa,arow,l2sgd \
  --out-dir benchmarks/conll2000-original-rss
```

The harness prepares real CoNLL-2000 chunking data in CRFSuite IWA format, measures both binaries with `/usr/bin/time -v`, records max RSS, dataset hashes, commands, and output hashes, and compares tag/dump output on a C-trained model. It requires parseable `/usr/bin/time -v` elapsed/RSS output instead of falling back to Python wall-clock timing, and alternates C/Rust execution order across repeated runs to reduce cache/order bias. It refuses `test_data/bench_10k.txt` unless `--allow-synthetic` is passed.

Measured 2027-01-02 on a shared Xeon Gold 6138 with the 0.5.0 release build, CRFsuite `a2a154772798` and CoNLL-2000 IWA data (211,727 training items and 47,377 test items). The table reports one run per task. The command above uses three for repeatability.

For this run, the harness timed each C and Rust training pair concurrently on separate pinned logical CPUs. Training jobs shared the host with other work. Tagging and model dumps ran serially on one pinned CPU using the same C-trained L-BFGS model. These measurements are indicative. Small differences can reflect system load, and randomized trainers use different shuffle streams.

Time and RSS ratios divide Rust by C. Lower values favor Rust.

| Task | C wall s | Rust wall s | Time ratio | C RSS MiB | Rust RSS MiB | RSS ratio |
|---|---:|---:|---:|---:|---:|---:|
| Train L-BFGS | 198.350 | 197.730 | 1.00x | 202.2 | 234.6 | 1.16x |
| Train AP | 71.390 | 60.220 | 0.84x | 153.8 | 150.2 | 0.98x |
| Train PA | 78.370 | 75.070 | 0.96x | 153.8 | 152.4 | 0.99x |
| Train AROW | 69.620 | 66.450 | 0.95x | 153.8 | 146.5 | 0.95x |
| Train L2SGD | 462.440 | 408.970 | 0.88x | 153.8 | 185.2 | 1.20x |
| Tag plain | 0.840 | 0.850 | 1.01x | 37.2 | 31.6 | 0.85x |
| Tag `-p -i` | 1.000 | 1.090 | 1.09x | 37.5 | 31.6 | 0.84x |
| Tag `-l` | 1.730 | 1.390 | 0.80x | 37.5 | 31.6 | 0.84x |
| Tag `-t -q` | 0.930 | 0.830 | 0.89x | 37.5 | 31.6 | 0.84x |
| Dump | 0.570 | 0.440 | 0.77x | 36.9 | 31.2 | 0.85x |

Output parity was byte-identical for tag plain, `-p -i`, `-l`, and dump. For `tag -t -q`, the only difference was the self-reported elapsed-time line, which the harness normalizes because timing is measured externally.

## Project structure

```
src/
  lib.rs             Library root
  types.rs           Attribute, Item, Instance types
  model.rs           Binary model reader
  model_writer.rs    Binary model writer
  dump.rs            Human-readable model dump
  quark.rs           String-to-ID dictionary
  vecmath.rs         Vector math with exact SSE2 exp() polynomial
  dataset.rs         Dataset with shuffle
  cqdb/              Constant Quark Database (model string lookup)
  crf1d/
    context.rs       Forward-backward algorithm, Viterbi decoding
    encode.rs        Training encoder (gradient computation)
    feature.rs       Feature extraction
    tag.rs           Tagger (inference)
  train/             Training algorithms (lbfgs, l2sgd, ap, pa, arow)
  bin/crfsuite-compliant-rs/   CLI binary, shared CLI metadata, learn data loading/training, and C-compatible parameter metadata
tests/               Conformance tests vs original C implementation
```

## Testing

```bash
# Run all tests
cargo test

# Lint all targets with warnings denied
cargo clippy --all-targets -- -D warnings
```

### C/Rust conformance tests

The conformance tests run automatically as part of `cargo test`. Tests that need
the original C executable skip themselves when the binary is not present at
`crfsuite/frontend/.libs/crfsuite`.

To run the full conformance suite, keep a local checkout of the original
CRFsuite source at `crfsuite/` and build it first:

```bash
(cd crfsuite && ./autogen.sh && ./configure && make)
cargo test --test conformance
```

The test harness sets `LD_LIBRARY_PATH` to `crfsuite/lib/crf/.libs` for C
commands, so no shell-level environment variable is normally required. If you run
the C binary manually, use:

```bash
LD_LIBRARY_PATH=crfsuite/lib/crf/.libs crfsuite/frontend/.libs/crfsuite --help
```

The conformance suite verifies:

- Tag output identity for labels, scores, probabilities, and marginals.
- Dump output identity for C and Rust models.
- Cross-implementation use: selected C-trained models can be tagged by Rust, and selected Rust-trained models can be tagged by C.
- Parser edge cases for IWA escaping, `@weight`, CRLF input, empty fields, and C-compatible `atoi`/`atof` behavior.
- CLI failures for selected missing files, malformed models, unknown parameters, and top-level command errors.


### Known deviations from C

See [DEVIATIONS.md](DEVIATIONS.md) for randomness, CLI behavior, numerical precision and API differences. [UPSTREAM_BUGS.md](UPSTREAM_BUGS.md) lists fixes that affect parity.

## License

This is a port of CRFsuite by Naoaki Okazaki, licensed under the modified BSD license. But it really has a mix of licenses so please see upstream for more details.

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029
