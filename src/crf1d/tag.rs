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
    wide_transitions: bool,
    log_domain: bool,
}

/// Errors returned by the public tagging interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagError {
    InvalidModel,
    InvalidFeature,
    EmptyInstance,
    NotSet,
    InvalidPath,
    InvalidPosition,
    InvalidScore,
    SizeOverflow,
}

impl std::fmt::Display for TagError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidModel => "Invalid CRF model or feature reference",
            Self::InvalidFeature => "Attribute id outside the model dictionary or non-finite value",
            Self::EmptyInstance => "Tagging requires at least one item",
            Self::NotSet => "Set a valid instance before inference",
            Self::InvalidPath => "Invalid CRF path, range or label",
            Self::InvalidPosition => "Label or position outside the current CRF lattice",
            Self::InvalidScore => "Non-finite CRF score or probability",
            Self::SizeOverflow => "CRF dimensions exceed addressable memory",
        })
    }
}
impl std::error::Error for TagError {}

fn finite(value: f64) -> Result<f64, TagError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TagError::InvalidScore)
    }
}

fn check_matrix(rows: usize, cols: usize) -> Result<(), TagError> {
    super::context::matrix_fits(rows, cols)
        .then_some(())
        .ok_or(TagError::SizeOverflow)
}

impl<'a> Crf1dTagger<'a> {
    /// Build a tagger, rejecting empty label dictionaries or invalid transitions.
    pub fn new(model: &'a ModelReader<'a>) -> Result<Self, TagError> {
        let num_labels = model.num_labels() as usize;
        if num_labels == 0 {
            return Err(TagError::InvalidModel);
        }
        check_matrix(num_labels, num_labels)?;
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI | CTXF_MARGINALS, num_labels, 0);
        let mut wide_transitions = false;
        for i in 0..num_labels {
            for fid in model
                .checked_labelref(i as i32)
                .ok_or(TagError::InvalidModel)?
            {
                let f = model.get_feature(fid).ok_or(TagError::InvalidModel)?;
                if f.ftype != 1
                    || f.src as usize != i
                    || f.dst as usize >= num_labels
                    || !f.weight.is_finite()
                {
                    return Err(TagError::InvalidModel);
                }
                wide_transitions |= f.weight.abs() > 100.;
                ctx.trans[i * num_labels + f.dst as usize] = f.weight;
            }
        }
        if !wide_transitions {
            ctx.exp_transition_validated();
        }
        Ok(Self {
            model,
            ctx,
            num_labels,
            level: LEVEL_NONE,
            wide_transitions,
            log_domain: false,
        })
    }

    fn ensure_probabilities(&mut self) -> Result<(), TagError> {
        self.require_set()?;
        if self.level == LEVEL_SET {
            if self.log_domain {
                self.log_forward_backward()?;
            } else {
                self.ctx.exp_state_validated();
                self.ctx.alpha_score_validated();
                self.ctx.beta_score_validated();
            }
            self.level = LEVEL_ALPHABETA;
        }
        Ok(())
    }

    fn require_set(&self) -> Result<(), TagError> {
        if self.level == LEVEL_NONE {
            Err(TagError::NotSet)
        } else {
            Ok(())
        }
    }

    /// Set an instance. A failed operation clears the previous inference state.
    pub fn set(&mut self, inst: &Instance) -> Result<(), TagError> {
        self.level = LEVEL_NONE;
        let t = inst.num_items();
        if t == 0 {
            return Err(TagError::EmptyInstance);
        }
        let l = self.num_labels;
        check_matrix(t, l)?;
        self.ctx.set_num_items_validated(t);
        self.ctx.reset(RF_STATE);
        self.log_domain = self.wide_transitions;
        for (i, item) in inst.items.iter().enumerate() {
            for attr in &item.contents {
                if attr.aid < 0
                    || attr.aid as u32 >= self.model.num_attrs()
                    || !attr.value.is_finite()
                {
                    return Err(TagError::InvalidFeature);
                }
                for fid in self
                    .model
                    .checked_attrref(attr.aid)
                    .ok_or(TagError::InvalidModel)?
                {
                    let f = self.model.get_feature(fid).ok_or(TagError::InvalidModel)?;
                    if f.ftype != 0 || f.src != attr.aid as u32 || f.dst as usize >= l {
                        return Err(TagError::InvalidModel);
                    }
                    let v = &mut self.ctx.state[i * l + f.dst as usize];
                    *v = finite(*v + f.weight * attr.value)?;
                    self.log_domain |= v.abs() > 100.;
                }
            }
        }
        self.level = LEVEL_SET;
        Ok(())
    }

    /// Sort attributes by ID for reproducible accumulation from unordered inputs.
    pub fn set_canonical(&mut self, inst: &Instance) -> Result<(), TagError> {
        let mut sorted = inst.clone();
        for item in &mut sorted.items {
            item.contents.sort_by_key(|attr| attr.aid);
        }
        self.set(&sorted)
    }

    pub fn viterbi(&mut self) -> Result<(Vec<i32>, f64), TagError> {
        let mut labels = Vec::new();
        let score = self.viterbi_into(&mut labels)?;
        Ok((labels, score))
    }

    pub fn viterbi_into(&mut self, labels: &mut Vec<i32>) -> Result<f64, TagError> {
        self.require_set()?;
        labels.resize(self.ctx.num_items, 0);
        finite(self.ctx.viterbi_validated(labels))
    }

    fn validate_path(&self, path: &[i32], begin: usize, end: usize) -> Result<(), TagError> {
        self.require_set()?;
        if begin >= end
            || end > self.ctx.num_items
            || path.len() < end
            || path[begin..end]
                .iter()
                .any(|&v| v as usize >= self.num_labels)
        {
            return Err(TagError::InvalidPath);
        }
        Ok(())
    }

    pub fn score(&self, path: &[i32]) -> Result<f64, TagError> {
        self.validate_path(path, 0, self.ctx.num_items)?;
        finite(self.ctx.score_validated(path))
    }

    pub fn lognorm(&mut self) -> Result<f64, TagError> {
        self.ensure_probabilities()?;
        finite(self.ctx.lognorm())
    }

    pub fn marginal_point(&mut self, label: i32, t: i32) -> Result<f64, TagError> {
        self.require_set()?;
        if label as usize >= self.num_labels || t as usize >= self.ctx.num_items {
            return Err(TagError::InvalidPosition);
        }
        self.ensure_probabilities()?;
        if self.log_domain {
            let i = t as usize * self.num_labels + label as usize;
            return finite(
                (self.ctx.alpha_score[i] + self.ctx.beta_score[i] - self.ctx.log_norm).exp(),
            );
        }
        finite(
            self.ctx
                .marginal_point_validated(label as usize, t as usize),
        )
    }

    /// Probability of labels in the half-open interval [begin,end) of a path.
    pub fn marginal_path(&mut self, path: &[i32], begin: i32, end: i32) -> Result<f64, TagError> {
        let (begin, end) = (begin as usize, end as usize);
        self.validate_path(path, begin, end)?;
        self.ensure_probabilities()?;
        if self.log_domain {
            let l = self.num_labels;
            let mut s = self.ctx.alpha_score[begin * l + path[begin] as usize];
            for i in begin + 1..end {
                let j = path[i] as usize;
                s += self.ctx.trans[path[i - 1] as usize * l + j] + self.ctx.state[i * l + j];
            }
            return finite(
                (s + self.ctx.beta_score[(end - 1) * l + path[end - 1] as usize]
                    - self.ctx.log_norm)
                    .exp(),
            );
        }
        finite(self.ctx.marginal_path_validated(path, begin, end))
    }

    pub fn num_items(&self) -> usize {
        if self.level == LEVEL_NONE {
            0
        } else {
            self.ctx.num_items
        }
    }

    // Large finite logits can overflow or underflow before scaling. Use a
    // stable log-sum-exp recurrence only for those instances.
    fn log_forward_backward(&mut self) -> Result<(), TagError> {
        let c = &mut self.ctx;
        let l = self.num_labels;
        let sum = |a: f64, b: f64| a.max(b) + (-(a - b).abs()).exp().ln_1p();
        c.alpha_score[..l].copy_from_slice(&c.state[..l]);
        for t in 1..c.num_items {
            let k = t * l;
            for j in 0..l {
                let z = (0..l)
                    .map(|i| c.alpha_score[k - l + i] + c.trans[i * l + j])
                    .fold(f64::NEG_INFINITY, sum);
                c.alpha_score[k + j] = finite(z + c.state[k + j])?;
            }
        }
        let last = (c.num_items - 1) * l;
        c.log_norm = finite(
            c.alpha_score[last..last + l]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, sum),
        )?;
        c.beta_score[last..last + l].fill(0.);
        for t in (0..c.num_items - 1).rev() {
            let k = t * l;
            for i in 0..l {
                c.beta_score[k + i] = finite(
                    (0..l)
                        .map(|j| c.trans[i * l + j] + c.state[k + l + j] + c.beta_score[k + l + j])
                        .fold(f64::NEG_INFINITY, sum),
                )?;
            }
        }
        Ok(())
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
        .unwrap()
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
        .unwrap()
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
    fn viterbi_preserves_cached_marginals() {
        let bytes = empty_feature_model();
        let model = ModelReader::open(&bytes).unwrap();
        let mut tagger = Crf1dTagger::new(&model).unwrap();
        let mut instance = instance_with_attribute(0);
        instance.items[0].contents.clear();
        instance.items.push(instance.items[0].clone());
        instance.labels.push(0);
        tagger.set(&instance).unwrap();
        assert_eq!(tagger.marginal_point(0, 0).unwrap(), 0.5);
        assert_eq!(tagger.viterbi().unwrap().0, [0, 0]);
        assert_eq!(tagger.marginal_point(0, 0).unwrap(), 0.5);
        assert_eq!(tagger.marginal_point(1, 1).unwrap(), 0.5);
    }

    #[test]
    fn set_rejects_zero_length_instance() {
        let bytes = empty_feature_model();
        let model = ModelReader::open(&bytes).expect("model should open");
        let mut tagger = Crf1dTagger::new(&model).unwrap();

        assert!(tagger.set(&Instance::default()).is_err());
    }

    #[test]
    fn viterbi_rejects_unset_tagger() {
        let bytes = empty_feature_model();
        let model = ModelReader::open(&bytes).expect("model should open");
        let mut tagger = Crf1dTagger::new(&model).unwrap();

        assert!(tagger.viterbi().is_err());
    }

    #[test]
    fn set_rejects_negative_attribute_id() {
        let bytes = tiny_model_bytes();
        let model = ModelReader::open(&bytes).unwrap();
        let mut tagger = Crf1dTagger::new(&model).unwrap();

        assert!(tagger.set(&instance_with_attribute(-1)).is_err());
    }

    #[test]
    fn set_rejects_out_of_range_attribute_id() {
        let bytes = tiny_model_bytes();
        let model = ModelReader::open(&bytes).unwrap();
        let mut tagger = Crf1dTagger::new(&model).unwrap();

        assert!(tagger.set(&instance_with_attribute(1)).is_err());
    }

    #[test]
    fn rejects_bad_ranges_and_handles_wide_scores() {
        let bytes = tiny_model_bytes();
        let model = ModelReader::open(&bytes).unwrap();
        let mut tagger = Crf1dTagger::new(&model).unwrap();
        let mut inst = instance_with_attribute(0);
        inst.items.push(inst.items[0].clone());
        for x in [1000., -1000.] {
            inst.items[0].contents[0].value = x;
            tagger.set(&inst).unwrap();
            assert_eq!(tagger.lognorm().unwrap(), x + 1.);
            assert_eq!(tagger.marginal_point(0, 0).unwrap(), 1.);
            assert_eq!(tagger.marginal_path(&[0, 0], 0, 2).unwrap(), 1.);
            assert!(tagger.marginal_point(-1, 0).is_err());
            assert!(tagger.marginal_path(&[0], 0, 2).is_err());
            assert!(tagger.score(&[1, 0]).is_err());
        }
    }
}
