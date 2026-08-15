# crfsuite-compliant-rs

A pure Rust implementation of [CRFsuite](http://www.chokkan.org/software/crfsuite/) — Conditional Random Fields for labeling sequential data.

This is a Rust port of Naoaki Okazaki's CRFsuite 0.12 [chokkan/crfsuite](https://github.com/chokkan/crfsuite), commit [`a2a1547`](https://github.com/chokkan/crfsuite/commit/a2a1547727985e3aff6a35cffe073f57f0223e9d).

* 2026-08-01: CI added. randomness handled better
* 2026-05-23: Updated dependency, speed improvements and general audit. speed now on par, benchmarks hopefully more fair
* 2026-04-27: Translation now passes tests. Ready for use but be vigilant to bugs

## This is an LLM-mediated faithful (hopefully) translation, not the original code! 

Most users should probably first see if the existing original code works for them, unless they have reason otherwise. The original source
may have newer features and it has had more love in terms of fixing bugs. In fact, we aim to replicate bugs if they are present, for the
sake of reproducibility! (but then we might have added a few more in the process)

There are however cases when you might prefer this Rust version. We generally agree with [this manifesto](https://rewrites.bio/) but more specifically:
* We have had many issues with ensuring that our software works using existing containers (Docker, PodMan, Singularity). One size does not fit all and it eats our resources trying to keep up with every way of delivering software
* Common package managers do not work well. It was great when we had a few Linux distributions with stable procedures, but now there are just too many ecosystems (Homebrew, Conda). Conda has an NP-complete resolver which does not scale. Homebrew is only so-stable. And our dependencies in Python still break. These can no longer be considered professional serious options. Meanwhile, Cargo enables multiple versions of packages to be available, even within the same program(!)
* The future is the web. We deploy software in the web browser, and until now that has meant Javascript. This is a language where even the == operator is broken. Typescript is one step up, but a game changer is the ability to compile Rust code into webassembly, enabling performance and sharing of code with the backend. Translating code to Rust enables new ways of deployment and running code in the browser has especial benefits for science - researchers do not have deep pockets to run servers, so pushing compute to the user enables deployment that otherwise would be impossible
* Old CLI-based utilities are bad for the environment(!). A large amount of compute resources are spent creating and communicating via small files, which we can bypass by using code as libraries. Even better, we can avoid frequent reloading of databases by hoisting this stage, with up to 100x speedups in some cases. Less compute means faster compute and less electricity wasted
* LLM-mediated translations may actually be safer to use than the original code. This article shows that [running the same code on different operating systems can give somewhat different answers](https://doi.org/10.1038/nbt.3820). This is a gap that Rust+Cargo can reduce. Typesafe interfaces also reduce coding mistakes and error handling, as opposed to typical command-line scripting

But:

* **This approach should still be considered experimental**. The LLM technology is immature and has sharp corners. But there are opportunities to reap, and the genie is not going back into the bottle. This translation is as much aimed to learn how to improve the technology and get feedback on the results.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug reports to the original developers**. Use our Github issues page instead.
* **Do not trust the benchmarks on this page**. They are used to help evaluate the translation. If you want improved performance, you generally have to use this code as a library, and use the additional tricks it offers. We generally accept performance losses in order to reduce our dependency issues
* **Check the original Github pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information
* **If you are the author of the original code and wish to move to Rust, you can obtain ownership of this repository and crate**. Until then, our commitment is to offer an as-faithful-as-possible translation of a snapshot of your code. If we find serious bugs, we will report them to you. Otherwise we will just replicate them, to ensure comparability across studies that claim to use package XYZ v.666. Think of this like a fancy Ubuntu .deb-package of your software - that is how we treat it

This blurb might be out of date. Go to [this page](https://github.com/henriksson-lab/rustification) for the latest information and further information about how we approach translation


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
crfsuite-compliant-rs = { version = "0.4", default-features = false }
```

(Use `default-features = false` to avoid pulling in `clap` when you only need the library.)

### Cargo features

The default feature set includes the CLI. For library-only use, disable default features:

```toml
crfsuite-compliant-rs = { version = "0.4", default-features = false }
```

The optional `sse-exp` feature makes `vecexp` use the experimental CRFsuite `USE_SSE` polynomial approximation instead of the default platform `exp` implementation:

```bash
cargo install crfsuite-compliant-rs --features sse-exp
cargo test --features sse-exp
```

For library use:

```toml
crfsuite-compliant-rs = { version = "0.4", default-features = false, features = ["sse-exp"] }
```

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
);

let mut log = train::stdout_logger();
let weights = train::lbfgs::train_lbfgs(
    &mut encoder, &instances,
    0.0, 1.0,           // c1 (L1), c2 (L2)
    100, 6,              // max_iterations, num_memories
    1e-5, 10, 1e-5,      // epsilon, period, delta
    "MoreThuente", 20,   // linesearch, max_linesearch
    &mut log,
);

// Save model
let label_strings: Vec<String> = (0..labels.num())
    .map(|i| labels.to_string(i as i32).unwrap().to_string())
    .collect();
let attr_strings: Vec<String> = (0..attrs.num())
    .map(|i| attrs.to_string(i as i32).unwrap().to_string())
    .collect();
let model_bytes = encoder.save_model(&weights, &label_strings, &attr_strings);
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
let mut tagger = Crf1dTagger::new(&model);

// Build an instance to tag
let mut inst = Instance::new();
inst.items.push(Item {
    contents: vec![
        Attribute { aid: model.to_aid("w=the").unwrap_or(-1), value: 1.0 },
        Attribute { aid: model.to_aid("pos=DT").unwrap_or(-1), value: 1.0 },
    ],
});
inst.labels.push(0); // placeholder

inst.items.push(Item {
    contents: vec![
        Attribute { aid: model.to_aid("w=cat").unwrap_or(-1), value: 1.0 },
        Attribute { aid: model.to_aid("pos=NN").unwrap_or(-1), value: 1.0 },
    ],
});
inst.labels.push(0);

// Tag
tagger.set(&inst);
let (labels, score) = tagger.viterbi();
for (t, label_id) in labels.iter().enumerate() {
    let label = model.to_label(*label_id).unwrap_or("?");
    println!("Item {}: {}", t, label);
}
```

## CLI usage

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

Current local single-run CoNLL-2000 IWA measurements (`211727` training items, `47377` test items) produced:

Latest rustification roll-up rerun: 2026-07-14 at Rust repo commit
`cd957ff282f3a993ac68ad81d1016eaeb72c92c4`, generated by
`scripts/bench_original_rss.py` into `/tmp/pres_rustification_crf_bench` using
the public NLTK CoNLL-2000 archive prepared by `scripts/prepare_conll2000_iwa.py`.
The raw rows are tracked in `pres_rustification/benchmarks/crf.tsv`; the
roll-up uses C/Rust wall-time speedup and Rust/C RSS ratio, reporting mean
speedup 1.22x and mean RSS ratio 0.95 across 10 paired train/tag/dump tasks.
Tag and dump parity checks were byte-identical after the harness's documented
normalization of the `tag -t -q` elapsed-time line.

Ratios are Rust divided by C; values above `1.00x` mean Rust is slower or uses more memory.

| Task | C wall s | Rust wall s | Time ratio | C RSS MiB | Rust RSS MiB | RSS ratio |
|---|---:|---:|---:|---:|---:|---:|
| Train L-BFGS | 90.630 | 86.640 | 0.96x | 202.2 | 234.3 | 1.16x |
| Train AP | 31.520 | 22.710 | 0.72x | 153.4 | 149.6 | 0.98x |
| Train PA | 32.130 | 25.110 | 0.78x | 153.4 | 152.4 | 0.99x |
| Train AROW | 30.250 | 21.980 | 0.73x | 153.4 | 146.5 | 0.96x |
| Train L2SGD | 219.060 | 213.680 | 0.98x | 153.8 | 185.1 | 1.20x |
| Tag plain | 0.340 | 0.300 | 0.88x | 37.2 | 31.6 | 0.85x |
| Tag `-p -i` | 0.400 | 0.380 | 0.95x | 37.5 | 31.6 | 0.84x |
| Tag `-l` | 0.690 | 0.530 | 0.77x | 37.5 | 31.6 | 0.84x |
| Tag `-t -q` | 0.340 | 0.310 | 0.91x | 37.2 | 31.6 | 0.85x |
| Dump | 0.240 | 0.190 | 0.79x | 36.9 | 30.9 | 0.84x |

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

- A final non-empty IWA line without a trailing newline is handled gracefully instead of preserving C's hang/wait behavior.
- CLI chrome is intentionally quieter in Rust. The conformance tests normalize C-only banners and training progress preambles when the semantic result is stderr, exit status, or parameter output.
- `learn -g` and online trainer shuffles use a Rust `ChaCha12Rng` seeded with `0` by default; pass `--seed=N` to choose a different seed. Shuffled training is reproducible across supported Rust targets for the same crate versions. This intentionally differs from the original C code's platform C `srand(0)`/`rand()` stream; models that depend on shuffled instance order are not expected to be byte-identical to C solely because of RNG order.
- Top-level help, subcommand help, and selected command errors are matched by conformance tests, while broader C banner/progress chrome remains intentionally quieter.

## License

This is a port of CRFsuite by Naoaki Okazaki, licensed under the modified BSD license. But it really has a mix of licenses so please see upstream for more details.

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029
