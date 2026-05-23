//! Pure Rust CRF1d tagger — replaces crf1d_tag.c
//!
//! Given a ModelReader, creates a tagger that can tag sequences.

use crate::crf1d::context::{Crf1dContext, CTXF_MARGINALS, CTXF_VITERBI, RF_STATE};
use crate::model::ModelReader;
use crate::types::Instance;

const LEVEL_NONE: i32 = 0;
const LEVEL_SET: i32 = 1;
const LEVEL_ALPHABETA: i32 = 2;

pub struct Crf1dTagger<'a> {
    model: &'a ModelReader<'a>,
    ctx: Crf1dContext,
    num_labels: usize,
    level: i32,
}

#[inline]
fn validate_attribute_id(aid: i32, num_attrs: usize) -> i32 {
    assert!(
        aid >= 0,
        "invalid CRF attribute id {aid}: ids must be non-negative"
    );
    assert!(
        (aid as usize) < num_attrs,
        "invalid CRF attribute id {aid}: model has {num_attrs} attributes"
    );
    aid
}

impl<'a> Crf1dTagger<'a> {
    pub fn new(model: &'a ModelReader<'a>) -> Self {
        let num_labels = model.num_labels() as usize;
        let mut ctx = Crf1dContext::new(CTXF_VITERBI | CTXF_MARGINALS, num_labels, 0);

        // Set transition scores from model
        ctx.set_num_items(0);
        Self::set_transition_scores(&mut ctx, model, num_labels);
        ctx.exp_transition();

        Crf1dTagger {
            model,
            ctx,
            num_labels,
            level: LEVEL_NONE,
        }
    }

    fn set_transition_scores(ctx: &mut Crf1dContext, model: &ModelReader, num_labels: usize) {
        for i in 0..num_labels {
            let refs = model.get_labelref(i as i32);
            let trans_start = i * num_labels;
            for fid in refs {
                if let Some(f) = model.get_feature(fid) {
                    ctx.trans[trans_start + f.dst as usize] = f.weight;
                }
            }
        }
    }

    fn set_state_scores(&mut self, inst: &Instance) {
        let l = self.num_labels;
        let t_max = inst.num_items();

        for t in 0..t_max {
            let item = &inst.items[t];
            let state_start = t * l;
            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.model.num_attrs() as usize);
                let refs = self.model.get_attrref(aid);
                let value = attr.value;
                for fid in refs {
                    if let Some(f) = self.model.get_feature(fid) {
                        self.ctx.state[state_start + f.dst as usize] += f.weight * value;
                    }
                }
            }
        }
    }

    fn ensure_level(&mut self, level: i32) {
        self.require_set_non_empty("inference");
        if level <= LEVEL_ALPHABETA && self.level < LEVEL_ALPHABETA {
            self.ctx.exp_state();
            self.ctx.alpha_score();
            self.ctx.beta_score();
        }
        self.level = level;
    }

    fn require_set_non_empty(&self, operation: &str) {
        assert!(
            self.level != LEVEL_NONE && self.ctx.num_items > 0,
            "{operation} requires a non-empty instance; zero-length CRF1d sequences are undefined in the C context"
        );
    }

    /// Set an instance on the tagger. Must be called before viterbi/score/etc.
    pub fn set(&mut self, inst: &Instance) {
        let t = inst.num_items();
        assert!(
            t > 0,
            "set requires at least one item; zero-length CRF1d sequences are undefined in the C context"
        );
        self.ctx.set_num_items(t);
        self.ctx.reset(RF_STATE);
        self.set_state_scores(inst);
        self.level = LEVEL_SET;
    }

    /// Set an instance after sorting each item's attributes by id.
    ///
    /// CRFsuite's scoring is a floating-point accumulation over item
    /// attributes, so callers that build `Item::contents` from unordered
    /// containers can otherwise get last-bit drift. This leaves `set()`
    /// unchanged for CLI/C conformance paths that must preserve input order.
    pub fn set_canonical(&mut self, inst: &Instance) {
        let mut canonical = inst.clone();
        for item in &mut canonical.items {
            item.contents.sort_by_key(|attr| attr.aid);
        }
        self.set(&canonical);
    }

    /// Run Viterbi decoding. Returns (labels, score).
    pub fn viterbi(&mut self) -> (Vec<i32>, f64) {
        self.require_set_non_empty("viterbi");
        let n = self.ctx.num_items;
        let mut labels = vec![0i32; n];
        let score = self.ctx.viterbi(&mut labels);
        (labels, score)
    }

    /// Run Viterbi decoding into a caller-owned label buffer.
    pub fn viterbi_into(&mut self, labels: &mut Vec<i32>) -> f64 {
        self.require_set_non_empty("viterbi");
        labels.resize(self.ctx.num_items, 0);
        self.ctx.viterbi(labels)
    }

    /// Compute score of a label path.
    pub fn score(&self, path: &[i32]) -> f64 {
        self.require_set_non_empty("score");
        self.ctx.score(path)
    }

    /// Get log of the partition function. Requires alpha computation.
    pub fn lognorm(&mut self) -> f64 {
        self.ensure_level(LEVEL_ALPHABETA);
        self.ctx.lognorm()
    }

    /// Get marginal probability P(y_t = l | x). Requires alpha+beta.
    pub fn marginal_point(&mut self, label: i32, t: i32) -> f64 {
        self.require_set_non_empty("marginal_point");
        self.ensure_level(LEVEL_ALPHABETA);
        self.ctx.marginal_point(label as usize, t as usize)
    }

    /// Get marginal probability of a partial path. Requires alpha+beta.
    pub fn marginal_path(&mut self, path: &[i32], begin: i32, end: i32) -> f64 {
        self.require_set_non_empty("marginal_path");
        self.ensure_level(LEVEL_ALPHABETA);
        self.ctx.marginal_path(path, begin as usize, end as usize)
    }

    pub fn num_items(&self) -> usize {
        self.ctx.num_items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crf1d::feature::{Feature, FeatureRefs, FT_STATE};
    use crate::model_writer;
    use crate::types::{Attribute, Item};

    fn empty_feature_model() -> Vec<u8> {
        model_writer::write_model(
            &[],
            &[],
            &["A".to_string(), "B".to_string()],
            &[],
            &[FeatureRefs::default(), FeatureRefs::default()],
            &[],
        )
    }

    fn tiny_model_bytes() -> Vec<u8> {
        model_writer::write_model(
            &[Feature {
                ftype: FT_STATE,
                src: 0,
                dst: 0,
                freq: 1.0,
            }],
            &[1.0],
            &["L".to_string()],
            &["a".to_string()],
            &[FeatureRefs::default()],
            &[FeatureRefs { fids: vec![0] }],
        )
    }

    fn instance_with_attribute(aid: i32) -> Instance {
        Instance {
            items: vec![Item {
                contents: vec![Attribute { aid, value: 1.0 }],
            }],
            labels: vec![0],
            weight: 1.0,
            group: 0,
        }
    }

    #[test]
    #[should_panic(expected = "set requires at least one item")]
    fn set_rejects_zero_length_instance() {
        let bytes = empty_feature_model();
        let model = ModelReader::open(&bytes).expect("model should open");
        let mut tagger = Crf1dTagger::new(&model);

        tagger.set(&Instance::default());
    }

    #[test]
    #[should_panic(expected = "viterbi requires a non-empty instance")]
    fn viterbi_rejects_unset_tagger() {
        let bytes = empty_feature_model();
        let model = ModelReader::open(&bytes).expect("model should open");
        let mut tagger = Crf1dTagger::new(&model);

        tagger.viterbi();
    }

    #[test]
    #[should_panic(expected = "ids must be non-negative")]
    fn set_rejects_negative_attribute_id() {
        let bytes = tiny_model_bytes();
        let model = ModelReader::open(&bytes).unwrap();
        let mut tagger = Crf1dTagger::new(&model);

        tagger.set(&instance_with_attribute(-1));
    }

    #[test]
    #[should_panic(expected = "model has 1 attributes")]
    fn set_rejects_out_of_range_attribute_id() {
        let bytes = tiny_model_bytes();
        let model = ModelReader::open(&bytes).unwrap();
        let mut tagger = Crf1dTagger::new(&model);

        tagger.set(&instance_with_attribute(1));
    }
}
