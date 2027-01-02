//! CRF1d encoder for training (replaces crf1d_encode.c).
//!
//! Connects features, context, and model writer for training algorithms.

use crate::crf1d::context::{Crf1dContext, CTXF_MARGINALS, CTXF_VITERBI, RF_STATE, RF_TRANS};
use crate::crf1d::feature::{self, Feature, FeatureRefs};
use crate::model_writer;
use crate::types::Instance;

pub struct Crf1dEncoder {
    pub(crate) num_labels: usize,
    pub(crate) num_attributes: usize,
    pub(crate) num_features: usize,
    features: Vec<Feature>,
    attr_refs: Vec<FeatureRefs>,  // attribute → state feature IDs
    label_refs: Vec<FeatureRefs>, // label → transition feature IDs
    ctx: Crf1dContext,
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
    num_labels: usize,
    num_attributes: usize,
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
    pub fn num_items(&self, instance_index: usize) -> Option<usize> {
        (instance_index < self.len()).then(|| self.num_items_validated(instance_index))
    }

    #[inline]
    fn num_items_validated(&self, instance_index: usize) -> usize {
        (self.instance_item_offsets[instance_index + 1]
            - self.instance_item_offsets[instance_index]) as usize
    }

    #[inline]
    pub fn labels(&self, instance_index: usize) -> Option<&[i32]> {
        (instance_index < self.len()).then(|| self.labels_validated(instance_index))
    }

    #[inline]
    fn labels_validated(&self, instance_index: usize) -> &[i32] {
        let start = self.label_offsets[instance_index] as usize;
        let end = self.label_offsets[instance_index + 1] as usize;
        &self.labels[start..end]
    }

    #[inline]
    pub fn weight(&self, instance_index: usize) -> Option<f64> {
        (instance_index < self.len()).then(|| self.weight_validated(instance_index))
    }

    #[inline]
    fn weight_validated(&self, instance_index: usize) -> f64 {
        self.weights[instance_index]
    }
}

fn validate_path(path: &[i32], n: usize, labels: usize) -> Result<(), &'static str> {
    if n == 0 || path.len() != n || path.iter().any(|&v| v < 0 || v as usize >= labels) {
        return Err("expected one in-range label for each item of a nonempty sequence");
    }
    Ok(())
}

fn validate_observations(inst: &Instance, labels: usize, attrs: usize) -> Result<(), &'static str> {
    if inst.items.is_empty() || !super::context::matrix_fits(inst.items.len(), labels) {
        return Err("invalid observation dimensions");
    }
    for attr in inst.items.iter().flat_map(|item| &item.contents) {
        if attr.aid as usize >= attrs || !attr.value.is_finite() {
            return Err("invalid attribute ID or value");
        }
    }
    Ok(())
}

pub(crate) fn validate_instances(
    instances: &[Instance],
    labels: usize,
    attrs: usize,
) -> Result<(), &'static str> {
    if labels == 0 || !super::context::matrix_fits(labels, labels) || attrs > i32::MAX as usize {
        return Err("invalid CRF dimensions");
    }
    for inst in instances {
        validate_path(&inst.labels, inst.items.len(), labels)?;
        validate_observations(inst, labels, attrs)?;
        if !inst.weight.is_finite() {
            return Err("non-finite instance weight");
        }
    }
    Ok(())
}

impl Crf1dEncoder {
    pub fn num_labels(&self) -> usize {
        self.num_labels
    }
    pub fn num_attributes(&self) -> usize {
        self.num_attributes
    }
    pub fn num_features(&self) -> usize {
        self.num_features
    }
    pub fn features(&self) -> &[Feature] {
        &self.features
    }
    pub fn attr_refs(&self) -> &[FeatureRefs] {
        &self.attr_refs
    }
    pub fn label_refs(&self) -> &[FeatureRefs] {
        &self.label_refs
    }
    pub fn context(&self) -> &Crf1dContext {
        &self.ctx
    }

    pub(crate) fn validate_training(&self, instances: &[Instance]) -> Result<(), &'static str> {
        if instances.is_empty() {
            return Err("empty training set");
        }
        validate_instances(instances, self.num_labels, self.num_attributes)
    }

    fn validate_weights(&self, w: &[f64]) -> Result<(), &'static str> {
        if w.len() != self.num_features || w.iter().any(|v| !v.is_finite()) {
            return Err("invalid feature weights");
        }
        Ok(())
    }

    fn validate_encoded(&self, inst: &EncodedInstance) -> Result<(), &'static str> {
        validate_path(&inst.labels, inst.items.len(), self.num_labels)?;
        if !inst.weight.is_finite()
            || !super::context::matrix_fits(inst.items.len(), self.num_labels)
            || inst.items.iter().flatten().any(|f| {
                self.feature_dst.get(f.fid as usize) != Some(&f.dst) || !f.value.is_finite()
            })
        {
            return Err("invalid encoded feature or weight");
        }
        Ok(())
    }

    fn validate_batch(&self, batch: &EncodedBatch) -> Result<(), &'static str> {
        if batch.num_labels != self.num_labels || batch.num_attributes != self.num_attributes {
            return Err("batch does not fit encoder dimensions");
        }
        Ok(())
    }

    /// Initialize the encoder from training data.
    pub fn new(
        instances: &[Instance],
        num_labels: usize,
        num_attrs: usize,
        min_freq: f64,
        possible_states: bool,
        possible_transitions: bool,
    ) -> Result<Self, &'static str> {
        if !min_freq.is_finite() {
            return Err("invalid minimum feature frequency");
        }
        validate_instances(instances, num_labels, num_attrs)?;

        // Find maximum sequence length
        let max_t = instances
            .iter()
            .map(|inst| inst.num_items())
            .max()
            .unwrap_or(0);

        // Generate features
        let features = feature::generate_features_validated(
            instances,
            num_labels,
            num_attrs,
            min_freq,
            possible_states,
            possible_transitions,
        );
        let num_features = features.len();
        if num_features > i32::MAX as usize || features.iter().any(|f| !f.freq.is_finite()) {
            return Err("invalid feature count or frequency");
        }

        // Build reference arrays
        let (attr_refs, label_refs) = feature::init_references(&features, num_attrs, num_labels);
        let (attr_ref_offsets, attr_ref_fids) = flatten_refs(&attr_refs);
        let (label_ref_offsets, label_ref_fids) = flatten_refs(&label_refs);

        // Create CRF context
        let ctx = Crf1dContext::new_validated(CTXF_MARGINALS | CTXF_VITERBI, num_labels, max_t);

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

        Ok(Crf1dEncoder {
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
        })
    }

    /// Encode instances for trainer hot loops after the feature set is fixed.
    pub fn encode_instances(
        &self,
        instances: &[Instance],
    ) -> Result<Vec<EncodedInstance>, &'static str> {
        validate_instances(instances, self.num_labels, self.num_attributes)?;
        Ok(self.encode_instances_validated(instances))
    }

    pub(crate) fn encode_instances_validated(
        &self,
        instances: &[Instance],
    ) -> Vec<EncodedInstance> {
        instances
            .iter()
            .map(|inst| self.encode_instance(inst))
            .collect()
    }

    /// Encode instances into a single contiguous batch for full-dataset trainers.
    pub fn encode_batch(&self, instances: &[Instance]) -> Result<EncodedBatch, &'static str> {
        validate_instances(instances, self.num_labels, self.num_attributes)?;
        self.encode_batch_validated(instances)
    }

    pub(crate) fn encode_batch_validated(
        &self,
        instances: &[Instance],
    ) -> Result<EncodedBatch, &'static str> {
        let total_items: usize = instances.iter().map(Instance::num_items).sum();

        let total_attrs: usize = instances
            .iter()
            .flat_map(|inst| &inst.items)
            .map(|item| item.contents.len())
            .sum();
        // Each instance has one label per item. These totals bound every
        // offset pushed below, including the final sentinel.
        u32::try_from(total_items).map_err(|_| "too many items")?;
        u32::try_from(total_attrs).map_err(|_| "too many attributes")?;
        let mut attr_ids = Vec::with_capacity(total_attrs);
        let mut attr_values = Vec::with_capacity(total_attrs);
        let mut item_attr_offsets = Vec::with_capacity(total_items + 1);
        let mut instance_item_offsets = Vec::with_capacity(instances.len() + 1);
        let mut labels = Vec::with_capacity(total_items);
        let mut label_offsets = Vec::with_capacity(instances.len() + 1);
        let mut weights = Vec::with_capacity(instances.len());

        item_attr_offsets.push(0);
        instance_item_offsets.push(0);
        label_offsets.push(0);

        for inst in instances {
            for item in &inst.items {
                for attr in &item.contents {
                    let aid = attr.aid as usize;
                    attr_ids.push(aid as u32);
                    attr_values.push(attr.value);
                }
                item_attr_offsets.push(attr_ids.len() as u32);
            }
            instance_item_offsets.push((item_attr_offsets.len() - 1) as u32);
            labels.extend_from_slice(&inst.labels);
            label_offsets.push(labels.len() as u32);
            weights.push(inst.weight);
        }

        Ok(EncodedBatch {
            num_labels: self.num_labels,
            num_attributes: self.num_attributes,
            attr_ids,
            attr_values,
            item_attr_offsets,
            instance_item_offsets,
            labels,
            label_offsets,
            weights,
        })
    }

    fn encode_instance(&self, inst: &Instance) -> EncodedInstance {
        let mut items = Vec::with_capacity(inst.num_items());
        for item in &inst.items {
            let mut encoded = Vec::new();
            for attr in &item.contents {
                let aid = attr.aid as usize;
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

    /// Set weights and compute transition scores.
    pub fn set_weights(&mut self, w: &[f64], scale: f64) -> Result<(), &'static str> {
        self.validate_weights(w)?;
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        self.set_weights_validated(w, scale);
        Ok(())
    }

    pub(crate) fn set_weights_validated(&mut self, w: &[f64], scale: f64) {
        // Copy weights only if different length (reuse buffer)
        self.weights.resize(w.len(), 0.0);
        self.weights.copy_from_slice(w);
        self.scale = scale;
        self.ctx.reset(RF_TRANS);
        self.transition_score_from_stored();
    }

    /// Set transition and state scores for one instance without copying weights.
    pub fn set_weights_and_instance(
        &mut self,
        inst: &Instance,
        w: &[f64],
        scale: f64,
    ) -> Result<(), &'static str> {
        validate_observations(inst, self.num_labels, self.num_attributes)?;
        self.validate_weights(w)?;
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        self.set_weights_and_instance_validated(inst, w, scale);
        Ok(())
    }

    pub(crate) fn set_weights_and_instance_validated(
        &mut self,
        inst: &Instance,
        w: &[f64],
        scale: f64,
    ) {
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, scale);
        self.ctx.set_num_items_validated(inst.num_items());
        self.ctx.reset(RF_STATE);
        self.state_score(inst, w, scale);
    }

    /// Set transition scores from borrowed weights without copying them.
    pub fn set_transitions_from_weights(
        &mut self,
        w: &[f64],
        scale: f64,
    ) -> Result<(), &'static str> {
        self.validate_weights(w)?;
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        self.set_transitions_from_weights_validated(w, scale);
        Ok(())
    }

    pub(crate) fn set_transitions_from_weights_validated(&mut self, w: &[f64], scale: f64) {
        self.ctx.reset_scores(RF_TRANS);
        self.transition_score(w, scale);
    }

    /// Set one instance's state scores from borrowed weights without copying them.
    pub fn set_instance_from_weights(
        &mut self,
        inst: &Instance,
        w: &[f64],
        scale: f64,
    ) -> Result<(), &'static str> {
        validate_observations(inst, self.num_labels, self.num_attributes)?;
        self.validate_weights(w)?;
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        self.set_instance_from_weights_validated(inst, w, scale);
        Ok(())
    }

    pub(crate) fn set_instance_from_weights_validated(
        &mut self,
        inst: &Instance,
        w: &[f64],
        scale: f64,
    ) {
        self.ctx.set_num_items_validated(inst.num_items());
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
        self.ctx.set_num_items_validated(inst.num_items());
        self.ctx.reset_scores(RF_STATE);
        self.state_score_training(inst, w, scale);
    }

    /// Set one pre-encoded instance's state scores from borrowed weights.
    pub fn set_encoded_instance_from_weights(
        &mut self,
        inst: &EncodedInstance,
        w: &[f64],
        scale: f64,
    ) -> Result<(), &'static str> {
        self.validate_encoded(inst)?;
        self.validate_weights(w)?;
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        self.set_encoded_instance_from_weights_validated(inst, w, scale);
        Ok(())
    }

    pub(crate) fn set_encoded_instance_from_weights_validated(
        &mut self,
        inst: &EncodedInstance,
        w: &[f64],
        scale: f64,
    ) {
        self.ctx.set_num_items_validated(inst.items.len());
        self.ctx.reset(RF_STATE);
        self.state_score_encoded(inst, w, scale);
    }

    /// Set an instance and compute state scores.
    pub fn set_instance(&mut self, inst: &Instance) -> Result<(), &'static str> {
        validate_observations(inst, self.num_labels, self.num_attributes)?;
        self.validate_weights(&self.weights)?;
        self.set_instance_validated(inst);
        Ok(())
    }

    pub(crate) fn set_instance_validated(&mut self, inst: &Instance) {
        let t = inst.num_items();
        self.ctx.set_num_items_validated(t);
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
        for (t, item) in inst.items.iter().enumerate() {
            let state_start = t * l;
            for attr in &item.contents {
                let aid = attr.aid as usize;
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
        for (t, item) in inst.items.iter().enumerate() {
            let state_start = t * l;
            for attr in &item.contents {
                let aid = attr.aid as usize;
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
            for (t, item) in inst.items.iter().enumerate() {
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
            for (t, item) in inst.items.iter().enumerate() {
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
                        // Encoded batches are built from validated feature refs; the
                        // destination is within this item's label-width state row.
                        let dst = feature_dst[fidx] as usize;
                        state[state_start + dst] += w[fidx] * value;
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
                    let dst = feature_dst[fidx] as usize;
                    state[state_start + dst] += w[fidx] * value;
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

        // State feature expectations
        for (t, item) in inst.items.iter().enumerate() {
            let mexp_start = t * l;
            for attr in &item.contents {
                let aid = attr.aid as usize;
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
                    let dst = feature_dst[fidx] as usize;
                    g[fidx] += mexp_state[mexp_start + dst] * value;
                }
            }
        }

        for i in 0..l {
            let mexp_start = i * l;
            let start = self.label_ref_offsets[i];
            let end = self.label_ref_offsets[i + 1];
            for &fid in &self.label_ref_fids[start..end] {
                let fidx = fid as usize;
                let dst = feature_dst[fidx] as usize;
                g[fidx] += mexp_trans[mexp_start + dst] * weight;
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
    ) -> Result<f64, &'static str> {
        validate_instances(instances, self.num_labels, self.num_attributes)?;
        self.validate_weights(w)?;
        if g.len() != self.num_features {
            return Err("invalid gradient length");
        }
        Ok(self.objective_and_gradients_batch_validated(instances, w, g))
    }

    pub(crate) fn objective_and_gradients_batch_validated(
        &mut self,
        instances: &[Instance],
        w: &[f64],
        g: &mut [f64],
    ) -> f64 {
        let encoded = self.encode_instances_validated(instances);
        self.objective_and_gradients_batch_encoded_validated(&encoded, w, g)
    }

    pub fn objective_and_gradients_batch_encoded(
        &mut self,
        instances: &[EncodedInstance],
        w: &[f64],
        g: &mut [f64],
    ) -> Result<f64, &'static str> {
        for inst in instances {
            self.validate_encoded(inst)?;
        }
        self.validate_weights(w)?;
        if g.len() != self.num_features {
            return Err("invalid gradient length");
        }
        Ok(self.objective_and_gradients_batch_encoded_validated(instances, w, g))
    }

    pub(crate) fn objective_and_gradients_batch_encoded_validated(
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
        self.ctx.exp_transition_validated();

        let mut logl = 0.0f64;

        for inst in instances {
            let t_max = inst.items.len();

            // Set up instance
            self.ctx.set_num_items_validated(t_max);
            self.ctx.reset(RF_STATE);
            self.state_score_encoded(inst, w, 1.0);

            // Forward-backward
            self.ctx.exp_state_validated();
            self.ctx.alpha_score_validated();
            self.ctx.beta_score_validated();
            self.ctx.marginals_validated();

            // Compute log P(y|x) = score_validated(y) - log_norm
            let score = self.ctx.score_validated(&inst.labels);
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
    ) -> Result<f64, &'static str> {
        self.validate_batch(instances)?;
        self.validate_weights(w)?;
        if g.len() != self.num_features {
            return Err("invalid gradient length");
        }
        Ok(self.objective_and_gradients_batch_encoded_flat_validated(instances, w, g))
    }

    pub(crate) fn objective_and_gradients_batch_encoded_flat_validated(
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
        self.ctx.exp_transition_validated();

        let mut logl = 0.0f64;

        for instance_index in 0..instances.len() {
            let t_max = instances.num_items_validated(instance_index);

            // Set up instance
            self.ctx.set_num_items_validated(t_max);
            self.ctx.reset(RF_STATE);
            self.state_score_batch_encoded(instances, instance_index, w, 1.0);

            // Forward-backward
            self.ctx.exp_state_validated();
            self.ctx.alpha_score_validated();
            self.ctx.beta_score_validated();
            self.ctx.marginals_validated();

            // Compute log P(y|x) = score_validated(y) - log_norm
            let score = self
                .ctx
                .score_validated(instances.labels_validated(instance_index));
            let lognorm = self.ctx.lognorm();
            let logp = score - lognorm;
            let weight = instances.weight_validated(instance_index);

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
    ) -> Result<f64, &'static str> {
        validate_instances(
            std::slice::from_ref(inst),
            self.num_labels,
            self.num_attributes,
        )?;
        self.validate_weights(w)?;
        if !gain.is_finite() {
            return Err("non-finite gain");
        }
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        Ok(self.objective_and_gradients_online_validated(inst, w, scale, gain))
    }

    pub(crate) fn objective_and_gradients_online_validated(
        &mut self,
        inst: &Instance,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> f64 {
        self.set_weights_and_instance_validated(inst, w, scale);
        self.ctx.exp_state_validated();
        self.ctx.exp_transition_validated();
        self.ctx.alpha_score_validated();
        self.ctx.beta_score_validated();
        self.ctx.marginals_validated();

        let scaled_gain = gain * inst.weight;
        self.observation_expectation_validated(inst, w, scaled_gain);
        self.model_expectation(inst, w, -scaled_gain);
        (-self.ctx.score_validated(&inst.labels) + self.ctx.lognorm()) * inst.weight
    }

    pub fn objective_and_gradients_online_encoded(
        &mut self,
        inst: &EncodedInstance,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> Result<f64, &'static str> {
        self.validate_encoded(inst)?;
        self.validate_weights(w)?;
        if !gain.is_finite() {
            return Err("non-finite gain");
        }
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        Ok(self.objective_and_gradients_online_encoded_validated(inst, w, scale, gain))
    }

    pub(crate) fn objective_and_gradients_online_encoded_validated(
        &mut self,
        inst: &EncodedInstance,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> f64 {
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, scale);
        self.set_encoded_instance_from_weights_validated(inst, w, scale);
        self.ctx.exp_state_validated();
        self.ctx.exp_transition_validated();
        self.ctx.alpha_score_validated();
        self.ctx.beta_score_validated();
        self.ctx.marginals_validated();

        let scaled_gain = gain * inst.weight;
        self.features_on_path_encoded_validated(inst, &inst.labels, |fid, val| {
            w[fid as usize] += val * scaled_gain;
        });
        self.model_expectation_encoded(inst, w, -scaled_gain);
        (-self.ctx.score_validated(&inst.labels) + self.ctx.lognorm()) * inst.weight
    }

    pub fn objective_and_gradients_online_encoded_flat(
        &mut self,
        instances: &EncodedBatch,
        instance_index: usize,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> Result<f64, &'static str> {
        self.validate_batch(instances)?;
        if instance_index >= instances.len() {
            return Err("invalid batch index");
        }
        self.validate_weights(w)?;
        if !gain.is_finite() {
            return Err("non-finite gain");
        }
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        Ok(self.objective_and_gradients_online_encoded_flat_validated(
            instances,
            instance_index,
            w,
            scale,
            gain,
        ))
    }

    pub(crate) fn objective_and_gradients_online_encoded_flat_validated(
        &mut self,
        instances: &EncodedBatch,
        instance_index: usize,
        w: &mut [f64],
        scale: f64,
        gain: f64,
    ) -> f64 {
        self.ctx.reset(RF_TRANS);
        self.transition_score(w, scale);
        let t_max = instances.num_items_validated(instance_index);
        self.ctx.set_num_items_validated(t_max);
        self.ctx.reset(RF_STATE);
        self.state_score_batch_encoded(instances, instance_index, w, scale);
        self.ctx.exp_state_validated();
        self.ctx.exp_transition_validated();
        self.ctx.alpha_score_validated();
        self.ctx.beta_score_validated();
        self.ctx.marginals_validated();

        let labels = instances.labels_validated(instance_index);
        let weight = instances.weight_validated(instance_index);
        let scaled_gain = gain * weight;
        self.features_on_path_batch_encoded(instances, instance_index, labels, |fid, val| {
            w[fid as usize] += val * scaled_gain;
        });
        self.model_expectation_batch_encoded(instances, instance_index, w, -scaled_gain);
        (-self.ctx.score_validated(labels) + self.ctx.lognorm()) * weight
    }

    /// Run Viterbi on the current instance. Returns (labels, score).
    pub fn viterbi(&mut self, labels: &mut [i32]) -> Result<f64, &'static str> {
        if self.ctx.num_items == 0 || labels.len() != self.ctx.num_items {
            return Err("invalid output length");
        }
        self.ctx.viterbi(labels)
    }

    pub(crate) fn viterbi_validated(&mut self, labels: &mut [i32]) -> f64 {
        self.ctx.viterbi_validated(labels)
    }

    /// Score a path on the current instance.
    pub fn score(&self, path: &[i32]) -> Result<f64, &'static str> {
        validate_path(path, self.ctx.num_items, self.num_labels)?;
        self.ctx.score(path)
    }

    pub(crate) fn score_validated(&self, path: &[i32]) -> f64 {
        self.ctx.score_validated(path)
    }

    /// Partition factor for the current instance.
    pub fn partition_factor(&self) -> f64 {
        self.ctx.lognorm()
    }

    /// Accumulate observation expectations (features on gold path).
    pub fn observation_expectation(
        &self,
        inst: &Instance,
        w: &mut [f64],
        scale: f64,
    ) -> Result<(), &'static str> {
        validate_instances(
            std::slice::from_ref(inst),
            self.num_labels,
            self.num_attributes,
        )?;
        self.validate_weights(w)?;
        if !scale.is_finite() {
            return Err("non-finite scale");
        }
        self.observation_expectation_validated(inst, w, scale);
        Ok(())
    }

    pub(crate) fn observation_expectation_validated(
        &self,
        inst: &Instance,
        w: &mut [f64],
        scale: f64,
    ) {
        let t_max = inst.num_items();

        for t in 0..t_max {
            let item = &inst.items[t];
            let gold_label = inst.labels[t] as usize;

            for attr in &item.contents {
                let aid = attr.aid as usize;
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
    pub fn model_expectation_into(
        &self,
        inst: &Instance,
        g: &mut [f64],
        weight: f64,
    ) -> Result<(), &'static str> {
        validate_observations(inst, self.num_labels, self.num_attributes)?;
        if g.len() != self.num_features {
            return Err("invalid gradient length");
        }
        if inst.num_items() != self.ctx.num_items {
            return Err("incompatible context length");
        }
        if !weight.is_finite() {
            return Err("non-finite weight");
        }
        self.model_expectation_into_validated(inst, g, weight);
        Ok(())
    }

    pub(crate) fn model_expectation_into_validated(
        &self,
        inst: &Instance,
        g: &mut [f64],
        weight: f64,
    ) {
        self.model_expectation(inst, g, weight);
    }

    /// Enumerate features on a given path (for online algorithms).
    pub fn features_on_path<F>(
        &self,
        inst: &Instance,
        path: &[i32],
        callback: F,
    ) -> Result<(), &'static str>
    where
        F: FnMut(i32, f64),
    {
        validate_observations(inst, self.num_labels, self.num_attributes)?;
        validate_path(path, inst.items.len(), self.num_labels)?;
        self.features_on_path_validated(inst, path, callback);
        Ok(())
    }

    pub(crate) fn features_on_path_validated<F>(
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
    pub fn features_on_path_encoded<F>(
        &self,
        inst: &EncodedInstance,
        path: &[i32],
        callback: F,
    ) -> Result<(), &'static str>
    where
        F: FnMut(i32, f64),
    {
        self.validate_encoded(inst)?;
        validate_path(path, inst.items.len(), self.num_labels)?;
        self.features_on_path_encoded_validated(inst, path, callback);
        Ok(())
    }

    pub(crate) fn features_on_path_encoded_validated<F>(
        &self,
        inst: &EncodedInstance,
        path: &[i32],
        mut callback: F,
    ) where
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
                    if feature_dst[fidx] as usize == label {
                        callback(fid as i32, attr_values[index]);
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
    ) -> Result<Vec<u8>, &'static str> {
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
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false).unwrap();
        let weights = vec![0.0; encoder.num_features];
        let mut gradient = vec![0.0; encoder.num_features];

        let objective = encoder
            .objective_and_gradients_batch(&instances, &weights, &mut gradient)
            .unwrap();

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
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false).unwrap();
        let weights = vec![0.0; encoder.num_features];
        let mut gradient = vec![0.0; encoder.num_features];

        let objective = encoder
            .objective_and_gradients_batch(&instances, &weights, &mut gradient)
            .unwrap();

        assert!((objective - 2.0 * 4.0f64.ln()).abs() <= f64::EPSILON);
        assert_eq!(gradient, vec![-1.0, -1.0, -1.5]);
    }

    #[test]
    fn flat_batch_matches_nested_encoded_objective_and_gradients() {
        let instances = vec![tiny_instance()];
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false).unwrap();
        let nested = encoder.encode_instances(&instances).unwrap();
        let flat = encoder.encode_batch(&instances).unwrap();
        let weights = vec![0.25; encoder.num_features];
        let mut nested_gradient = vec![0.0; encoder.num_features];
        let mut flat_gradient = vec![0.0; encoder.num_features];

        let nested_objective = encoder
            .objective_and_gradients_batch_encoded(&nested, &weights, &mut nested_gradient)
            .unwrap();
        let flat_objective = encoder
            .objective_and_gradients_batch_encoded_flat(&flat, &weights, &mut flat_gradient)
            .unwrap();

        assert!((nested_objective - flat_objective).abs() <= f64::EPSILON);
        assert_eq!(nested_gradient, flat_gradient);
    }

    #[test]
    fn flat_batch_matches_nested_encoded_online_update() {
        let instances = vec![tiny_instance()];
        let mut encoder = Crf1dEncoder::new(&instances, 2, 2, 0.0, false, false).unwrap();
        let nested = encoder.encode_instances(&instances).unwrap();
        let flat = encoder.encode_batch(&instances).unwrap();
        let mut nested_weights = vec![0.1; encoder.num_features];
        let mut flat_weights = nested_weights.clone();

        let nested_objective = encoder
            .objective_and_gradients_online_encoded(&nested[0], &mut nested_weights, 0.9, 0.2)
            .unwrap();
        let flat_objective = encoder
            .objective_and_gradients_online_encoded_flat(&flat, 0, &mut flat_weights, 0.9, 0.2)
            .unwrap();

        assert!((nested_objective - flat_objective).abs() <= f64::EPSILON);
        assert_eq!(nested_weights, flat_weights);
    }

    #[test]
    fn new_rejects_negative_attribute_id() {
        let instances = vec![one_item_instance(-1)];

        assert!(Crf1dEncoder::new(&instances, 1, 1, 0.0, false, false).is_err());
    }

    #[test]
    fn set_instance_rejects_out_of_range_attribute_id() {
        let instances = vec![one_item_instance(0)];
        let mut encoder = Crf1dEncoder::new(&instances, 1, 1, 0.0, false, false).unwrap();

        assert!(encoder.set_instance(&one_item_instance(1)).is_err());
    }

    #[test]
    fn encoded_path_enumerates_duplicate_transition_refs() {
        let mut encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false).unwrap();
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
        encoder
            .features_on_path_encoded(&inst, &[0, 1], |fid, value| {
                seen.push((fid, value));
            })
            .unwrap();

        assert_eq!(seen, vec![(0, 1.0), (1, 1.0)]);
    }

    #[test]
    fn encoded_batch_rejects_zero_length_instance() {
        let mut encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false).unwrap();
        let inst = EncodedInstance {
            items: Vec::new(),
            labels: Vec::new(),
            weight: 1.0,
        };
        let weights = vec![0.0; encoder.num_features];
        let mut gradient = vec![0.0; encoder.num_features];

        assert!(encoder
            .objective_and_gradients_batch_encoded(&[inst], &weights, &mut gradient)
            .is_err());
    }

    #[test]
    fn flat_encode_batch_rejects_zero_length_instance() {
        let encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false).unwrap();

        assert!(encoder.encode_batch(&[Instance::default()]).is_err());
    }

    #[test]
    fn set_instance_rejects_zero_length_instance() {
        let mut encoder = Crf1dEncoder::new(&[], 2, 0, 0.0, false, false).unwrap();
        assert!(encoder.set_instance(&Instance::default()).is_err());
    }

    #[test]
    fn invalid_inputs_do_not_mutate_the_gradient_or_context() {
        let inst = tiny_instance();
        let data = std::slice::from_ref(&inst);
        let mut enc = Crf1dEncoder::new(data, 2, 2, 0., false, false).unwrap();
        let weights = vec![0.; enc.num_features()];
        let mut short = vec![7.; weights.len() - 1];
        assert!(enc
            .objective_and_gradients_batch(data, &weights, &mut short)
            .is_err());
        assert!(short.iter().all(|v| *v == 7.));
        assert!(enc.set_instance(&inst).is_err());
        enc.set_weights_and_instance(&inst, &weights, 1.).unwrap();
        assert!(enc.viterbi(&mut [0]).is_err());
        assert!(enc.score(&[-1, 0]).is_err());
        assert_eq!(enc.score(&[0, 1]).unwrap(), 0.);
        let batch = enc.encode_batch(data).unwrap();
        assert_eq!(batch.labels(0), Some(&[0, 1][..]));
        assert!(batch.labels(usize::MAX).is_none());
        assert!(batch.weight(1).is_none());
        assert!(batch.num_items(1).is_none());
        assert!(enc
            .objective_and_gradients_online_encoded_flat(&batch, 1, &mut weights.clone(), 1., 0.1)
            .is_err());
        let mut other = Crf1dEncoder::new(&[], 1, 1, 0., false, false).unwrap();
        assert!(other
            .objective_and_gradients_batch_encoded_flat(&batch, &[], &mut [])
            .is_err());
    }

    #[test]
    fn accepts_unlabelled_items_for_decoding() {
        let mut inst = tiny_instance();
        let mut enc =
            Crf1dEncoder::new(std::slice::from_ref(&inst), 2, 2, 0., false, false).unwrap();
        inst.labels.clear();
        let weights = vec![0.; enc.num_features()];
        enc.set_weights_and_instance(&inst, &weights, 1.).unwrap();
        assert_eq!(enc.viterbi(&mut [0; 2]).unwrap(), 0.);
        enc.features_on_path(&inst, &[0, 1], |_, _| {}).unwrap();
        assert!(enc.encode_batch(&[inst]).is_err());
    }

    #[test]
    fn invalid_training_sequences_are_rejected() {
        let mut inst = tiny_instance();
        inst.labels.pop();
        assert!(Crf1dEncoder::new(&[inst], 2, 2, 0., false, false).is_err());
        let mut inst = tiny_instance();
        inst.weight = f64::NAN;
        assert!(Crf1dEncoder::new(&[inst], 2, 2, 0., false, false).is_err());
        assert!(Crf1dEncoder::new(&[], usize::MAX, 0, 0., false, false).is_err());
    }
}
