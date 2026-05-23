//! CRF1d encoder for training (replaces crf1d_encode.c).
//!
//! Connects features, context, and model writer for training algorithms.

use crate::crf1d::context::{Crf1dContext, CTXF_MARGINALS, CTXF_VITERBI, RF_STATE, RF_TRANS};
use crate::crf1d::feature::{self, Feature, FeatureRefs};
use crate::model_writer;
use crate::types::Instance;

pub struct Crf1dEncoder {
    pub num_labels: usize,
    pub num_attributes: usize,
    pub num_features: usize,
    pub features: Vec<Feature>,
    pub attr_refs: Vec<FeatureRefs>,  // attribute → state feature IDs
    pub label_refs: Vec<FeatureRefs>, // label → transition feature IDs
    pub ctx: Crf1dContext,
    weights: Vec<f64>,
    scale: f64,
    // Precomputed feature dst for fast indexing (avoids struct field access in hot loops)
    feature_dst: Vec<u32>,
    transition_fids: Vec<Vec<u32>>,
    attr_ref_offsets: Vec<usize>,
    attr_ref_fids: Vec<u32>,
    label_ref_offsets: Vec<usize>,
    label_ref_fids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct EncodedItemFeature {
    pub fid: u32,
    pub dst: u32,
    pub value: f64,
}

#[derive(Debug, Clone)]
pub struct EncodedInstance {
    pub items: Vec<Vec<EncodedItemFeature>>,
    pub labels: Vec<i32>,
    pub weight: f64,
}

#[derive(Debug, Clone)]
pub struct EncodedBatch {
    attr_ids: Vec<u32>,
    attr_values: Vec<f64>,
    item_attr_offsets: Vec<u32>,
    instance_item_offsets: Vec<u32>,
    labels: Vec<i32>,
    label_offsets: Vec<u32>,
    weights: Vec<f64>,
}

impl EncodedBatch {
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    #[inline]
    pub fn num_items(&self, instance_index: usize) -> usize {
        (self.instance_item_offsets[instance_index + 1]
            - self.instance_item_offsets[instance_index]) as usize
    }

    #[inline]
    pub fn labels(&self, instance_index: usize) -> &[i32] {
        let start = self.label_offsets[instance_index] as usize;
        let end = self.label_offsets[instance_index + 1] as usize;
        &self.labels[start..end]
    }

    #[inline]
    pub fn weight(&self, instance_index: usize) -> f64 {
        self.weights[instance_index]
    }
}

#[inline]
fn validate_attribute_id(aid: i32, num_attrs: usize) -> usize {
    assert!(
        aid >= 0,
        "invalid CRF attribute id {aid}: ids must be non-negative"
    );
    let aid = aid as usize;
    assert!(
        aid < num_attrs,
        "invalid CRF attribute id {aid}: model has {num_attrs} attributes"
    );
    aid
}

fn validate_instance_attribute_ids(inst: &Instance, num_attrs: usize) {
    for item in &inst.items {
        for attr in &item.contents {
            validate_attribute_id(attr.aid, num_attrs);
        }
    }
}

impl Crf1dEncoder {
    /// Initialize the encoder from training data.
    pub fn new(
        instances: &[Instance],
        num_labels: usize,
        num_attrs: usize,
        min_freq: f64,
        possible_states: bool,
        possible_transitions: bool,
    ) -> Self {
        for inst in instances {
            validate_instance_attribute_ids(inst, num_attrs);
        }

        // Find maximum sequence length
        let max_t = instances
            .iter()
            .map(|inst| inst.num_items())
            .max()
            .unwrap_or(0);

        // Generate features
        let features = feature::generate_features(
            instances,
            num_labels,
            num_attrs,
            min_freq,
            possible_states,
            possible_transitions,
        );
        let num_features = features.len();

        // Build reference arrays
        let (attr_refs, label_refs) = feature::init_references(&features, num_attrs, num_labels);
        let (attr_ref_offsets, attr_ref_fids) = flatten_refs(&attr_refs);
        let (label_ref_offsets, label_ref_fids) = flatten_refs(&label_refs);

        // Create CRF context
        let ctx = Crf1dContext::new(CTXF_MARGINALS | CTXF_VITERBI, num_labels, max_t);

        // Precompute feature dst array
        let feature_dst: Vec<u32> = features.iter().map(|f| f.dst as u32).collect();
        let mut transition_fids = vec![Vec::new(); num_labels * num_labels];
        for (fid, feature) in features.iter().enumerate() {
            if feature.ftype == feature::FT_TRANS
                && 0 <= feature.src
                && 0 <= feature.dst
                && (feature.src as usize) < num_labels
                && (feature.dst as usize) < num_labels
            {
                transition_fids[feature.src as usize * num_labels + feature.dst as usize]
                    .push(fid as u32);
            }
        }

        Crf1dEncoder {
            num_labels,
            num_attributes: num_attrs,
            num_features,
            features,
            attr_refs,
            label_refs,
            ctx,
            weights: Vec::new(),
            scale: 1.0,
            feature_dst,
            transition_fids,
            attr_ref_offsets,
            attr_ref_fids,
            label_ref_offsets,
            label_ref_fids,
        }
    }

    /// Encode instances for trainer hot loops after the feature set is fixed.
    pub fn encode_instances(&self, instances: &[Instance]) -> Vec<EncodedInstance> {
        instances
            .iter()
            .map(|inst| self.encode_instance(inst))
            .collect()
    }

    /// Encode instances into a single contiguous batch for full-dataset trainers.
    pub fn encode_batch(&self, instances: &[Instance]) -> EncodedBatch {
        let total_items: usize = instances.iter().map(Instance::num_items).sum();
        let total_labels: usize = instances.iter().map(|inst| inst.labels.len()).sum();
        let total_attrs: usize = instances
            .iter()
            .flat_map(|inst| &inst.items)
            .map(|item| item.contents.len())
            .sum();
        let mut attr_ids = Vec::with_capacity(total_attrs);
        let mut attr_values = Vec::with_capacity(total_attrs);
        let mut item_attr_offsets = Vec::with_capacity(total_items + 1);
        let mut instance_item_offsets = Vec::with_capacity(instances.len() + 1);
        let mut labels = Vec::with_capacity(total_labels);
        let mut label_offsets = Vec::with_capacity(instances.len() + 1);
        let mut weights = Vec::with_capacity(instances.len());

        item_attr_offsets.push(0);
        instance_item_offsets.push(0);
        label_offsets.push(0);

        for inst in instances {
            Self::require_non_empty_instance(inst, "encode_batch");
            for item in &inst.items {
                for attr in &item.contents {
                    let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                    attr_ids.push(aid as u32);
                    attr_values.push(attr.value);
                }
                item_attr_offsets.push(usize_to_u32(attr_ids.len(), "encoded attribute count"));
            }
            instance_item_offsets.push(usize_to_u32(
                item_attr_offsets.len() - 1,
                "encoded item count",
            ));
            labels.extend_from_slice(&inst.labels);
            label_offsets.push(usize_to_u32(labels.len(), "encoded label count"));
            weights.push(inst.weight);
        }

        EncodedBatch {
            attr_ids,
            attr_values,
            item_attr_offsets,
            instance_item_offsets,
            labels,
            label_offsets,
            weights,
        }
    }

    fn encode_instance(&self, inst: &Instance) -> EncodedInstance {
        Self::require_non_empty_instance(inst, "encode_instance");
        let mut items = Vec::with_capacity(inst.num_items());
        for item in &inst.items {
            let mut encoded = Vec::new();
            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                for &fid in &self.attr_refs[aid].fids {
                    encoded.push(EncodedItemFeature {
                        fid: fid as u32,
                        dst: self.feature_dst[fid as usize],
                        value: attr.value,
                    });
                }
            }
            items.push(encoded);
        }
        EncodedInstance {
            items,
            labels: inst.labels.clone(),
            weight: inst.weight,
        }
    }

    fn require_non_empty_instance(inst: &Instance, operation: &str) {
        assert!(
            inst.num_items() > 0,
            "{operation} requires at least one item; zero-length CRF1d sequences are undefined in the C context"
        );
    }

    fn require_non_empty_encoded_instance(inst: &EncodedInstance, operation: &str) {
        assert!(
            !inst.items.is_empty(),
            "{operation} requires at least one item; zero-length CRF1d sequences are undefined in the C context"
        );
    }

    fn require_non_empty_encoded_batch_instance(
        instances: &EncodedBatch,
        instance_index: usize,
        operation: &str,
    ) {
        assert!(
            instances.num_items(instance_index) > 0,
            "{operation} requires at least one item; zero-length CRF1d sequences are undefined in the C context"
        );
    }

    /// Set weights and compute transition scores.
    pub fn set_weights(&mut self, w: &[f64], scale: f64) {
        // Copy weights only if different length (reuse buffer)
        self.weights.resize(w.len(), 0.0);
        self.weights.copy_from_slice(w);
        self.scale = scale;
        self.ctx.reset(RF_TRANS);
        self.transition_score_from_stored();
    }

    /// Set transition and state scores for one instance without copying weights.
    pub fn set_weights_and_instance(&mut self, inst: &Instance, w: &[f64], scale: f64) {
        Self::require_non_empty_instance(inst, "set_weights_and_instance");
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, scale);
        self.ctx.set_num_items(inst.num_items());
        self.ctx.reset(RF_STATE);
        self.state_score(inst, w, scale);
    }

    /// Set transition scores from borrowed weights without copying them.
    pub fn set_transitions_from_weights(&mut self, w: &[f64], scale: f64) {
        self.ctx.reset_scores(RF_TRANS);
        self.transition_score(w, scale);
    }

    /// Set one instance's state scores from borrowed weights without copying them.
    pub fn set_instance_from_weights(&mut self, inst: &Instance, w: &[f64], scale: f64) {
        Self::require_non_empty_instance(inst, "set_instance_from_weights");
        self.ctx.set_num_items(inst.num_items());
        self.ctx.reset(RF_STATE);
        self.state_score(inst, w, scale);
    }

    /// Set one already-validated training instance's state scores.
    pub(crate) fn set_training_instance_from_weights(
        &mut self,
        inst: &Instance,
        w: &[f64],
        scale: f64,
    ) {
        Self::require_non_empty_instance(inst, "set_training_instance_from_weights");
        self.ctx.set_num_items(inst.num_items());
        self.ctx.reset_scores(RF_STATE);
        self.state_score_training(inst, w, scale);
    }

    /// Set one pre-encoded instance's state scores from borrowed weights.
    pub fn set_encoded_instance_from_weights(
        &mut self,
        inst: &EncodedInstance,
        w: &[f64],
        scale: f64,
    ) {
        Self::require_non_empty_encoded_instance(inst, "set_encoded_instance_from_weights");
        self.ctx.set_num_items(inst.items.len());
        self.ctx.reset(RF_STATE);
        self.state_score_encoded(inst, w, scale);
    }

    /// Set an instance and compute state scores.
    pub fn set_instance(&mut self, inst: &Instance) {
        Self::require_non_empty_instance(inst, "set_instance");
        let t = inst.num_items();
        self.ctx.set_num_items(t);
        self.ctx.reset(RF_STATE);
        self.state_score_from_stored(inst);
    }

    fn transition_score_from_stored(&mut self) {
        let l = self.num_labels;
        let scale = self.scale;
        for i in 0..l {
            let trans_start = i * l;
            for &fid in &self.label_refs[i].fids {
                let dst = self.feature_dst[fid as usize] as usize;
                self.ctx.trans[trans_start + dst] = self.weights[fid as usize] * scale;
            }
        }
    }

    fn state_score_from_stored(&mut self, inst: &Instance) {
        let l = self.num_labels;
        let scale = self.scale;
        for t in 0..inst.num_items() {
            let item = &inst.items[t];
            let state_start = t * l;
            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                let value = attr.value;
                for &fid in &self.attr_refs[aid].fids {
                    let dst = self.feature_dst[fid as usize] as usize;
                    self.ctx.state[state_start + dst] += self.weights[fid as usize] * value * scale;
                }
            }
        }
    }

    /// Compute state scores from feature weights for an instance.
    fn state_score(&mut self, inst: &Instance, w: &[f64], scale: f64) {
        let l = self.num_labels;
        for t in 0..inst.num_items() {
            let item = &inst.items[t];
            let state_start = t * l;
            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                let vs = attr.value * scale;
                for &fid in &self.attr_refs[aid].fids {
                    let dst = self.feature_dst[fid as usize] as usize;
                    self.ctx.state[state_start + dst] += w[fid as usize] * vs;
                }
            }
        }
    }

    fn state_score_training(&mut self, inst: &Instance, w: &[f64], scale: f64) {
        let l = self.num_labels;
        if scale == 1.0 {
            for t in 0..inst.num_items() {
                let item = &inst.items[t];
                let state_start = t * l;
                for attr in &item.contents {
                    let aid = attr.aid as usize;
                    let value = attr.value;
                    let start = self.attr_ref_offsets[aid];
                    let end = self.attr_ref_offsets[aid + 1];
                    for &fid in &self.attr_ref_fids[start..end] {
                        let fidx = fid as usize;
                        let dst = self.feature_dst[fidx] as usize;
                        self.ctx.state[state_start + dst] += w[fidx] * value;
                    }
                }
            }
        } else {
            for t in 0..inst.num_items() {
                let item = &inst.items[t];
                let state_start = t * l;
                for attr in &item.contents {
                    let aid = attr.aid as usize;
                    let vs = attr.value * scale;
                    let start = self.attr_ref_offsets[aid];
                    let end = self.attr_ref_offsets[aid + 1];
                    for &fid in &self.attr_ref_fids[start..end] {
                        let fidx = fid as usize;
                        let dst = self.feature_dst[fidx] as usize;
                        self.ctx.state[state_start + dst] += w[fidx] * vs;
                    }
                }
            }
        }
    }

    fn state_score_encoded(&mut self, inst: &EncodedInstance, w: &[f64], scale: f64) {
        let l = self.num_labels;
        for (t, item) in inst.items.iter().enumerate() {
            let state_start = t * l;
            for feature in item {
                self.ctx.state[state_start + feature.dst as usize] +=
                    w[feature.fid as usize] * feature.value * scale;
            }
        }
    }

    fn state_score_batch_encoded(
        &mut self,
        instances: &EncodedBatch,
        instance_index: usize,
        w: &[f64],
        scale: f64,
    ) {
        let l = self.num_labels;
        let item_start = instances.instance_item_offsets[instance_index] as usize;
        let item_end = instances.instance_item_offsets[instance_index + 1] as usize;
        let item_attr_offsets = &instances.item_attr_offsets;
        let attr_ids = &instances.attr_ids;
        let attr_values = &instances.attr_values;
        let attr_ref_offsets = &self.attr_ref_offsets;
        let attr_ref_fids = &self.attr_ref_fids;
        let feature_dst = &self.feature_dst;
        let state = &mut self.ctx.state;

        if scale == 1.0 {
            for item_index in item_start..item_end {
                let state_start = (item_index - item_start) * l;
                let attr_start = item_attr_offsets[item_index] as usize;
                let attr_end = item_attr_offsets[item_index + 1] as usize;
                for index in attr_start..attr_end {
                    let aid = attr_ids[index] as usize;
                    let value = attr_values[index];
                    let start = attr_ref_offsets[aid];
                    let end = attr_ref_offsets[aid + 1];
                    for &fid in &attr_ref_fids[start..end] {
                        let fidx = fid as usize;
                        unsafe {
                            // Encoded batches are built from validated feature refs; the
                            // destination is within this item's label-width state row.
                            let dst = *feature_dst.get_unchecked(fidx) as usize;
                            *state.get_unchecked_mut(state_start + dst) +=
                                *w.get_unchecked(fidx) * value;
                        }
                    }
                }
            }
            return;
        }

        for item_index in item_start..item_end {
            let state_start = (item_index - item_start) * l;
            let attr_start = item_attr_offsets[item_index] as usize;
            let attr_end = item_attr_offsets[item_index + 1] as usize;
            #[allow(clippy::needless_range_loop)]
            for index in attr_start..attr_end {
                let aid = attr_ids[index] as usize;
                let value = attr_values[index] * scale;
                let start = attr_ref_offsets[aid];
                let end = attr_ref_offsets[aid + 1];
                for &fid in &attr_ref_fids[start..end] {
                    let fidx = fid as usize;
                    unsafe {
                        let dst = *feature_dst.get_unchecked(fidx) as usize;
                        *state.get_unchecked_mut(state_start + dst) +=
                            *w.get_unchecked(fidx) * value;
                    }
                }
            }
        }
    }

    /// Compute transition scores from feature weights (instance-independent).
    fn transition_score(&mut self, w: &[f64], scale: f64) {
        let l = self.num_labels;
        if scale == 1.0 {
            for i in 0..l {
                let trans_start = i * l;
                let start = self.label_ref_offsets[i];
                let end = self.label_ref_offsets[i + 1];
                for &fid in &self.label_ref_fids[start..end] {
                    let fidx = fid as usize;
                    let dst = self.feature_dst[fidx] as usize;
                    self.ctx.trans[trans_start + dst] = w[fidx];
                }
            }
        } else {
            for i in 0..l {
                let trans_start = i * l;
                let start = self.label_ref_offsets[i];
                let end = self.label_ref_offsets[i + 1];
                for &fid in &self.label_ref_fids[start..end] {
                    let fidx = fid as usize;
                    let dst = self.feature_dst[fidx] as usize;
                    self.ctx.trans[trans_start + dst] = w[fidx] * scale;
                }
            }
        }
    }

    /// Accumulate model expectations into gradient array.
    fn model_expectation(&self, inst: &Instance, g: &mut [f64], weight: f64) {
        let l = self.num_labels;
        let t_max = inst.num_items();

        // State feature expectations
        for t in 0..t_max {
            let item = &inst.items[t];
            let mexp_start = t * l;
            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                let value = attr.value;
                let vw = value * weight;
                for &fid in &self.attr_refs[aid].fids {
                    let dst = self.feature_dst[fid as usize] as usize;
                    g[fid as usize] += self.ctx.mexp_state[mexp_start + dst] * vw;
                }
            }
        }

        // Transition feature expectations
        for i in 0..l {
            let mexp_start = i * l;
            for &fid in &self.label_refs[i].fids {
                let dst = self.feature_dst[fid as usize] as usize;
                g[fid as usize] += self.ctx.mexp_trans[mexp_start + dst] * weight;
            }
        }
    }

    fn model_expectation_encoded(&self, inst: &EncodedInstance, g: &mut [f64], weight: f64) {
        let l = self.num_labels;

        for (t, item) in inst.items.iter().enumerate() {
            let mexp_start = t * l;
            for feature in item {
                g[feature.fid as usize] +=
                    self.ctx.mexp_state[mexp_start + feature.dst as usize] * feature.value * weight;
            }
        }

        for i in 0..l {
            let mexp_start = i * l;
            for &fid in &self.label_refs[i].fids {
                let dst = self.feature_dst[fid as usize] as usize;
                g[fid as usize] += self.ctx.mexp_trans[mexp_start + dst] * weight;
            }
        }
    }

    fn model_expectation_batch_encoded(
        &self,
        instances: &EncodedBatch,
        instance_index: usize,
        g: &mut [f64],
        weight: f64,
    ) {
        let l = self.num_labels;
        let item_start = instances.instance_item_offsets[instance_index] as usize;
        let item_end = instances.instance_item_offsets[instance_index + 1] as usize;
        let item_attr_offsets = &instances.item_attr_offsets;
        let attr_ids = &instances.attr_ids;
        let attr_values = &instances.attr_values;
        let attr_ref_offsets = &self.attr_ref_offsets;
        let attr_ref_fids = &self.attr_ref_fids;
        let feature_dst = &self.feature_dst;
        let mexp_state = &self.ctx.mexp_state;
        let mexp_trans = &self.ctx.mexp_trans;

        for item_index in item_start..item_end {
            let mexp_start = (item_index - item_start) * l;
            let attr_start = item_attr_offsets[item_index] as usize;
            let attr_end = item_attr_offsets[item_index + 1] as usize;
            for index in attr_start..attr_end {
                let aid = attr_ids[index] as usize;
                let value = attr_values[index] * weight;
                let start = attr_ref_offsets[aid];
                let end = attr_ref_offsets[aid + 1];
                for &fid in &attr_ref_fids[start..end] {
                    let fidx = fid as usize;
                    unsafe {
                        let dst = *feature_dst.get_unchecked(fidx) as usize;
                        *g.get_unchecked_mut(fidx) +=
                            *mexp_state.get_unchecked(mexp_start + dst) * value;
                    }
                }
            }
        }

        for i in 0..l {
            let mexp_start = i * l;
            let start = self.label_ref_offsets[i];
            let end = self.label_ref_offsets[i + 1];
            for &fid in &self.label_ref_fids[start..end] {
                let fidx = fid as usize;
                unsafe {
                    let dst = *feature_dst.get_unchecked(fidx) as usize;
                    *g.get_unchecked_mut(fidx) +=
                        *mexp_trans.get_unchecked(mexp_start + dst) * weight;
                }
            }
        }
    }

    /// Compute negative log-likelihood and gradients for the entire dataset.
    ///
    /// Returns the objective (negative log-likelihood).
    /// `w`: current weights, `g`: output gradient array (same length as w).
    pub fn objective_and_gradients_batch(
        &mut self,
        instances: &[Instance],
        w: &[f64],
        g: &mut [f64],
    ) -> f64 {
        let encoded = self.encode_instances(instances);
        self.objective_and_gradients_batch_encoded(&encoded, w, g)
    }

    pub fn objective_and_gradients_batch_encoded(
        &mut self,
        instances: &[EncodedInstance],
        w: &[f64],
        g: &mut [f64],
    ) -> f64 {
        let k = self.num_features;

        // Initialize gradients with negative observation expectations
        #[allow(clippy::needless_range_loop)]
        for i in 0..k {
            g[i] = -self.features[i].freq;
        }

        // Set transition scores (instance-independent)
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, 1.0);
        self.ctx.exp_transition();

        let mut logl = 0.0f64;

        for inst in instances {
            let t_max = inst.items.len();
            Self::require_non_empty_encoded_instance(inst, "objective_and_gradients_batch_encoded");

            // Set up instance
            self.ctx.set_num_items(t_max);
            self.ctx.reset(RF_STATE);
            self.state_score_encoded(inst, w, 1.0);

            // Forward-backward
            self.ctx.exp_state();
            self.ctx.alpha_score();
            self.ctx.beta_score();
            self.ctx.marginals();

            // Compute log P(y|x) = score(y) - log_norm
            let score = self.ctx.score(&inst.labels);
            let lognorm = self.ctx.lognorm();
            let logp = score - lognorm;

            logl += logp * inst.weight;

            // Accumulate model expectations
            self.model_expectation_encoded(inst, g, inst.weight);
        }

        -logl // negative log-likelihood (we minimize this)
    }

    pub fn objective_and_gradients_batch_encoded_flat(
        &mut self,
        instances: &EncodedBatch,
        w: &[f64],
        g: &mut [f64],
    ) -> f64 {
        let k = self.num_features;

        // Initialize gradients with negative observation expectations
        #[allow(clippy::needless_range_loop)]
        for i in 0..k {
            g[i] = -self.features[i].freq;
        }

        // Set transition scores (instance-independent)
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, 1.0);
        self.ctx.exp_transition();

        let mut logl = 0.0f64;

        for instance_index in 0..instances.len() {
            let t_max = instances.num_items(instance_index);
            Self::require_non_empty_encoded_batch_instance(
                instances,
                instance_index,
                "objective_and_gradients_batch_encoded_flat",
            );

            // Set up instance
            self.ctx.set_num_items(t_max);
            self.ctx.reset(RF_STATE);
            self.state_score_batch_encoded(instances, instance_index, w, 1.0);

            // Forward-backward
            self.ctx.exp_state();
            self.ctx.alpha_score();
            self.ctx.beta_score();
            self.ctx.marginals();

            // Compute log P(y|x) = score(y) - log_norm
            let score = self.ctx.score(instances.labels(instance_index));
            let lognorm = self.ctx.lognorm();
            let logp = score - lognorm;
            let weight = instances.weight(instance_index);

            logl += logp * weight;

            // Accumulate model expectations
            self.model_expectation_batch_encoded(instances, instance_index, g, weight);
        }

        -logl // negative log-likelihood (we minimize this)
    }

    /// Compute one instance's negative log-likelihood and apply the online
    /// CRFsuite update: observed features are added and model expectations are
    /// subtracted from `w`, both scaled by `gain * inst.weight`.
    pub fn objective_and_gradients_online(
        &mut self,
        inst: &Instance,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> f64 {
        Self::require_non_empty_instance(inst, "objective_and_gradients_online");
        self.set_weights_and_instance(inst, w, scale);
        self.ctx.exp_state();
        self.ctx.exp_transition();
        self.ctx.alpha_score();
        self.ctx.beta_score();
        self.ctx.marginals();

        let scaled_gain = gain * inst.weight;
        self.observation_expectation(inst, w, scaled_gain);
        self.model_expectation(inst, w, -scaled_gain);
        (-self.ctx.score(&inst.labels) + self.ctx.lognorm()) * inst.weight
    }

    pub fn objective_and_gradients_online_encoded(
        &mut self,
        inst: &EncodedInstance,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> f64 {
        Self::require_non_empty_encoded_instance(inst, "objective_and_gradients_online_encoded");
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, scale);
        self.set_encoded_instance_from_weights(inst, w, scale);
        self.ctx.exp_state();
        self.ctx.exp_transition();
        self.ctx.alpha_score();
        self.ctx.beta_score();
        self.ctx.marginals();

        let scaled_gain = gain * inst.weight;
        self.features_on_path_encoded(inst, &inst.labels, |fid, val| {
            w[fid as usize] += val * scaled_gain;
        });
        self.model_expectation_encoded(inst, w, -scaled_gain);
        (-self.ctx.score(&inst.labels) + self.ctx.lognorm()) * inst.weight
    }

    pub fn objective_and_gradients_online_encoded_flat(
        &mut self,
        instances: &EncodedBatch,
        instance_index: usize,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> f64 {
        Self::require_non_empty_encoded_batch_instance(
            instances,
            instance_index,
            "objective_and_gradients_online_encoded_flat",
        );
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, scale);
        let t_max = instances.num_items(instance_index);
        self.ctx.set_num_items(t_max);
        self.ctx.reset(RF_STATE);
        self.state_score_batch_encoded(instances, instance_index, w, scale);
        self.ctx.exp_state();
        self.ctx.exp_transition();
        self.ctx.alpha_score();
        self.ctx.beta_score();
        self.ctx.marginals();

        let labels = instances.labels(instance_index);
        let weight = instances.weight(instance_index);
        let scaled_gain = gain * weight;
        self.features_on_path_batch_encoded(instances, instance_index, labels, |fid, val| {
            w[fid as usize] += val * scaled_gain;
        });
        self.model_expectation_batch_encoded(instances, instance_index, w, -scaled_gain);
        (-self.ctx.score(labels) + self.ctx.lognorm()) * weight
    }

    /// Run Viterbi on the current instance. Returns (labels, score).
    pub fn viterbi(&mut self, labels: &mut [i32]) -> f64 {
        self.ctx.viterbi(labels)
    }

    /// Score a path on the current instance.
    pub fn score(&self, path: &[i32]) -> f64 {
        self.ctx.score(path)
    }

    /// Partition factor for the current instance.
    pub fn partition_factor(&self) -> f64 {
        self.ctx.lognorm()
    }

    /// Accumulate observation expectations (features on gold path).
    pub fn observation_expectation(&self, inst: &Instance, w: &mut [f64], scale: f64) {
        let t_max = inst.num_items();

        for t in 0..t_max {
            let item = &inst.items[t];
            let gold_label = inst.labels[t] as usize;

            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                for &fid in &self.attr_refs[aid].fids {
                    let f = &self.features[fid as usize];
                    if f.dst as usize == gold_label {
                        w[fid as usize] += attr.value * scale;
                    }
                }
            }

            if t > 0 {
                let prev_label = inst.labels[t - 1] as usize;
                if prev_label < self.label_refs.len() {
                    for &fid in &self.label_refs[prev_label].fids {
                        let f = &self.features[fid as usize];
                        if f.dst as usize == gold_label {
                            w[fid as usize] += scale;
                        }
                    }
                }
            }
        }
    }

    /// Accumulate model expectations into a gradient array (alternative signature for L2-SGD).
    pub fn model_expectation_into(&self, inst: &Instance, g: &mut [f64], weight: f64) {
        self.model_expectation(inst, g, weight);
    }

    /// Enumerate features on a given path (for online algorithms).
    pub fn features_on_path<F>(&self, inst: &Instance, path: &[i32], mut callback: F)
    where
        F: FnMut(i32, f64),
    {
        let t_max = inst.num_items();

        for t in 0..t_max {
            let item = &inst.items[t];
            let label = path[t] as usize;

            for attr in &item.contents {
                let aid = validate_attribute_id(attr.aid, self.attr_refs.len());
                for &fid in &self.attr_refs[aid].fids {
                    let f = &self.features[fid as usize];
                    if f.dst as usize == label {
                        callback(fid, attr.value);
                    }
                }
            }

            if t > 0 {
                let prev_label = path[t - 1] as usize;
                if prev_label < self.label_refs.len() {
                    for &fid in &self.label_refs[prev_label].fids {
                        let f = &self.features[fid as usize];
                        if f.dst as usize == label {
                            callback(fid, 1.0);
                        }
                    }
                }
            }
        }
    }

    /// Enumerate path features for already-validated training data.
    pub(crate) fn features_on_training_path<F>(
        &self,
        inst: &Instance,
        path: &[i32],
        mut callback: F,
    ) where
        F: FnMut(i32, f64),
    {
        let t_max = inst.num_items();

        for t in 0..t_max {
            let item = &inst.items[t];
            let label = path[t] as usize;

            for attr in &item.contents {
                let aid = attr.aid as usize;
                let start = self.attr_ref_offsets[aid];
                let end = self.attr_ref_offsets[aid + 1];
                for &fid in &self.attr_ref_fids[start..end] {
                    if self.feature_dst[fid as usize] as usize == label {
                        callback(fid as i32, attr.value);
                    }
                }
            }

            if t > 0 {
                let prev_label = path[t - 1] as usize;
                if prev_label < self.num_labels {
                    let start = self.label_ref_offsets[prev_label];
                    let end = self.label_ref_offsets[prev_label + 1];
                    for &fid in &self.label_ref_fids[start..end] {
                        if self.feature_dst[fid as usize] as usize == label {
                            callback(fid as i32, 1.0);
                        }
                    }
                }
            }
        }
    }

    /// Enumerate features on a path using a pre-encoded instance.
    pub fn features_on_path_encoded<F>(&self, inst: &EncodedInstance, path: &[i32], mut callback: F)
    where
        F: FnMut(i32, f64),
    {
        let l = self.num_labels;
        for (t, item) in inst.items.iter().enumerate() {
            let label = path[t] as usize;

            for feature in item {
                if feature.dst as usize == label {
                    callback(feature.fid as i32, feature.value);
                }
            }

            if t > 0 {
                let prev_label = path[t - 1] as usize;
                if prev_label < l {
                    let index = prev_label * l + label;
                    for &fid in &self.transition_fids[index] {
                        callback(fid as i32, 1.0);
                    }
                }
            }
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn features_on_path_batch_encoded<F>(
        &self,
        instances: &EncodedBatch,
        instance_index: usize,
        path: &[i32],
        mut callback: F,
    ) where
        F: FnMut(i32, f64),
    {
        let l = self.num_labels;
        let item_start = instances.instance_item_offsets[instance_index] as usize;
        let item_end = instances.instance_item_offsets[instance_index + 1] as usize;
        let item_attr_offsets = &instances.item_attr_offsets;
        let attr_ids = &instances.attr_ids;
        let attr_values = &instances.attr_values;
        let attr_ref_offsets = &self.attr_ref_offsets;
        let attr_ref_fids = &self.attr_ref_fids;
        let feature_dst = &self.feature_dst;
        let transition_fids = &self.transition_fids;

        for item_index in item_start..item_end {
            let t = item_index - item_start;
            let label = path[t] as usize;

            let attr_start = item_attr_offsets[item_index] as usize;
            let attr_end = item_attr_offsets[item_index + 1] as usize;
            for index in attr_start..attr_end {
                let aid = attr_ids[index] as usize;
                let start = attr_ref_offsets[aid];
                let end = attr_ref_offsets[aid + 1];
                for &fid in &attr_ref_fids[start..end] {
                    let fidx = fid as usize;
                    unsafe {
                        if *feature_dst.get_unchecked(fidx) as usize == label {
                            callback(fid as i32, *attr_values.get_unchecked(index));
                        }
                    }
                }
            }

            if t > 0 {
                let prev_label = path[t - 1] as usize;
                if prev_label < l {
                    let index = prev_label * l + label;
                    for &fid in &transition_fids[index] {
                        callback(fid as i32, 1.0);
                    }
                }
            }
        }
    }

    /// Save the model to bytes.
    pub fn save_model(
        &self,
        w: &[f64],
        label_strings: &[String],
        attr_strings: &[String],
    ) -> Vec<u8> {
        model_writer::write_model(
            &self.features,
            w,
            label_strings,
            attr_strings,
            &self.label_refs,
            &self.attr_refs,
        )
    }
}

fn flatten_refs(refs: &[FeatureRefs]) -> (Vec<usize>, Vec<u32>) {
    let mut offsets = Vec::with_capacity(refs.len() + 1);
    let total = refs.iter().map(|r| r.fids.len()).sum();
    let mut fids = Vec::with_capacity(total);
    offsets.push(0);
    for refs in refs {
        fids.extend(refs.fids.iter().map(|&fid| fid as u32));
        offsets.push(fids.len());
    }
    (offsets, fids)
}

fn usize_to_u32(value: usize, what: &str) -> u32 {
    u32::try_from(value).unwrap_or_else(|_| panic!("{what} exceeds u32 range"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Attribute, Instance, Item};

    fn tiny_instance() -> Instance {
        Instance {
            items: vec![
                Item {
                    contents: vec![Attribute { aid: 0, value: 1.0 }],
                },
                Item {
                    contents: vec![Attribute { aid: 1, value: 1.0 }],
                },
            ],
            labels: vec![0, 1],
            weight: 1.0,
            group: 0,
        }
    }

    fn one_item_instance(aid: i32) -> Instance {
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
    fn objective_and_gradients_match_hand_computed_fixture() {
        let instances = vec![tiny_instance()];
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false);
        let weights = vec![0.0; encoder.num_features];
        let mut gradient = vec![0.0; encoder.num_features];

        let objective = encoder.objective_and_gradients_batch(&instances, &weights, &mut gradient);

        assert_eq!(encoder.num_features, 3);
        assert_eq!(
            encoder
                .features
                .iter()
                .map(|f| (f.ftype, f.src, f.dst, f.freq))
                .collect::<Vec<_>>(),
            vec![(0, 0, 0, 1.0), (0, 1, 1, 1.0), (1, 0, 1, 1.0)]
        );
        assert!((objective - 4.0f64.ln()).abs() <= f64::EPSILON);
        assert_eq!(gradient, vec![-0.5, -0.5, -0.75]);
    }

    #[test]
    fn objective_and_gradients_apply_instance_weight_like_c() {
        let mut inst = tiny_instance();
        inst.weight = 2.0;
        let instances = vec![inst];
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false);
        let weights = vec![0.0; encoder.num_features];
        let mut gradient = vec![0.0; encoder.num_features];

        let objective = encoder.objective_and_gradients_batch(&instances, &weights, &mut gradient);

        assert!((objective - 2.0 * 4.0f64.ln()).abs() <= f64::EPSILON);
        assert_eq!(gradient, vec![-1.0, -1.0, -1.5]);
    }

    #[test]
    fn flat_batch_matches_nested_encoded_objective_and_gradients() {
        let instances = vec![tiny_instance()];
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false);
        let nested = encoder.encode_instances(&instances);
        let flat = encoder.encode_batch(&instances);
        let weights = vec![0.25; encoder.num_features];
        let mut nested_gradient = vec![0.0; encoder.num_features];
        let mut flat_gradient = vec![0.0; encoder.num_features];

        let nested_objective =
            encoder.objective_and_gradients_batch_encoded(&nested, &weights, &mut nested_gradient);
        let flat_objective =
            encoder.objective_and_gradients_batch_encoded_flat(&flat, &weights, &mut flat_gradient);

        assert!((nested_objective - flat_objective).abs() <= f64::EPSILON);
        assert_eq!(nested_gradient, flat_gradient);
    }

    #[test]
    fn flat_batch_matches_nested_encoded_online_update() {
        let instances = vec![tiny_instance()];
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false);
        let nested = encoder.encode_instances(&instances);
        let flat = encoder.encode_batch(&instances);
        let mut nested_weights = vec![0.1; encoder.num_features];
        let mut flat_weights = nested_weights.clone();

        let nested_objective = encoder.objective_and_gradients_online_encoded(
            &nested[0],
            &mut nested_weights,
            0.9,
            0.2,
        );
        let flat_objective = encoder.objective_and_gradients_online_encoded_flat(
            &flat,
            0,
            &mut flat_weights,
            0.9,
            0.2,
        );

        assert!((nested_objective - flat_objective).abs() <= f64::EPSILON);
        assert_eq!(nested_weights, flat_weights);
    }

    #[test]
    #[should_panic(expected = "ids must be non-negative")]
    fn new_rejects_negative_attribute_id() {
        let instances = vec![one_item_instance(-1)];

        let _ = Crf1dEncoder::new(&instances, 1, 1, 0.0, false, false);
    }

    #[test]
    #[should_panic(expected = "model has 1 attributes")]
    fn set_instance_rejects_out_of_range_attribute_id() {
        let instances = vec![one_item_instance(0)];
        let mut encoder = Crf1dEncoder::new(&instances, 1, 1, 0.0, false, false);

        encoder.set_instance(&one_item_instance(1));
    }

    #[test]
    fn encoded_path_enumerates_duplicate_transition_refs() {
        let mut encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false);
        encoder.features = vec![
            Feature {
                ftype: feature::FT_TRANS,
                src: 0,
                dst: 1,
                freq: 1.0,
            },
            Feature {
                ftype: feature::FT_TRANS,
                src: 0,
                dst: 1,
                freq: 1.0,
            },
        ];
        encoder.feature_dst = encoder.features.iter().map(|f| f.dst as u32).collect();
        encoder.label_refs = vec![FeatureRefs { fids: vec![0, 1] }, FeatureRefs::default()];
        encoder.transition_fids = vec![Vec::new(); 4];
        encoder.transition_fids[1] = vec![0, 1];

        let inst = EncodedInstance {
            items: vec![Vec::new(), Vec::new()],
            labels: vec![0, 1],
            weight: 1.0,
        };
        let mut seen = Vec::new();
        encoder.features_on_path_encoded(&inst, &[0, 1], |fid, value| {
            seen.push((fid, value));
        });

        assert_eq!(seen, vec![(0, 1.0), (1, 1.0)]);
    }

    #[test]
    #[should_panic(expected = "objective_and_gradients_batch_encoded requires at least one item")]
    fn encoded_batch_rejects_zero_length_instance() {
        let mut encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false);
        let inst = EncodedInstance {
            items: Vec::new(),
            labels: Vec::new(),
            weight: 1.0,
        };
        let weights = vec![0.0; encoder.num_features];
        let mut gradient = vec![0.0; encoder.num_features];

        encoder.objective_and_gradients_batch_encoded(&[inst], &weights, &mut gradient);
    }

    #[test]
    #[should_panic(expected = "encode_batch requires at least one item")]
    fn flat_encode_batch_rejects_zero_length_instance() {
        let encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false);

        encoder.encode_batch(&[Instance::default()]);
    }

    #[test]
    #[should_panic(expected = "set_instance requires at least one item")]
    fn set_instance_rejects_zero_length_instance() {
        let mut encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false);
        encoder.set_instance(&Instance::default());
    }
}
