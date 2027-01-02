//! Feature extraction for CRF1d training (replaces crf1d_feature.c).
//!
//! Features are (type, src, dst) tuples with accumulated frequencies.
//! Uses unique-key aggregation plus final sort for deterministic ordering
//! (same lexicographic order as C's rumavl).

use crate::types::Instance;
use std::collections::hash_map::Entry;
use std::collections::HashMap;

pub const FT_STATE: i32 = 0;
pub const FT_TRANS: i32 = 1;

#[derive(Debug, Clone)]
pub struct Feature {
    pub ftype: i32,
    pub src: i32,
    pub dst: i32,
    pub freq: f64,
}

/// Feature reference: list of feature IDs associated with an attribute or label.
#[derive(Debug, Clone, Default)]
pub struct FeatureRefs {
    pub fids: Vec<i32>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct FeatureKey {
    ftype: i32,
    src: i32,
    dst: i32,
}

impl FeatureKey {
    fn new(ftype: i32, src: i32, dst: i32) -> Self {
        Self { ftype, src, dst }
    }
}

/// Generate features from training data.
///
/// Returns a vector of features with deterministic ordering by (type, src, dst).
pub fn generate_features(
    instances: &[Instance],
    num_labels: usize,
    num_attrs: usize,
    min_freq: f64,
    connect_all_attrs: bool,
    connect_all_edges: bool,
) -> Result<Vec<Feature>, &'static str> {
    super::encode::validate_instances(instances, num_labels, num_attrs)?;
    if !min_freq.is_finite() {
        return Err("invalid frequency threshold");
    }
    let features = generate_features_validated(
        instances,
        num_labels,
        num_attrs,
        min_freq,
        connect_all_attrs,
        connect_all_edges,
    );
    if features.iter().any(|f| !f.freq.is_finite()) {
        return Err("non-finite frequency");
    }
    Ok(features)
}

pub(crate) fn generate_features_validated(
    instances: &[Instance],
    num_labels: usize,
    _num_attrs: usize,
    min_freq: f64,
    connect_all_attrs: bool,
    connect_all_edges: bool,
) -> Vec<Feature> {
    let mut feature_map: HashMap<FeatureKey, f64> = HashMap::new();
    let keep_zero_freq_features = min_freq <= 0.0;

    for inst in instances {
        let t_max = inst.num_items();
        let weight = inst.weight;

        for t in 0..t_max {
            let label = inst.labels[t];
            let item = &inst.items[t];

            // State features: (FT_STATE, attr_id, label_id)
            for attr in &item.contents {
                add_feature_freq(
                    &mut feature_map,
                    FeatureKey::new(FT_STATE, attr.aid, label),
                    weight * attr.value,
                );
            }

            // Transition features: (FT_TRANS, prev_label, cur_label)
            if t > 0 {
                let prev_label = inst.labels[t - 1];
                add_feature_freq(
                    &mut feature_map,
                    FeatureKey::new(FT_TRANS, prev_label, label),
                    weight,
                );
            }
        }
    }

    // Optional: connect observed attributes to all labels (zero-freq state features).
    // CRFsuite adds these while visiting item contents, so attributes that only
    // exist in held-out data or dictionaries are not forced into the feature set.
    if connect_all_attrs && keep_zero_freq_features {
        let mut observed_attrs: Vec<i32> = feature_map
            .keys()
            .filter_map(|key| (key.ftype == FT_STATE).then_some(key.src))
            .collect();
        observed_attrs.sort_unstable();
        observed_attrs.dedup();

        for aid in observed_attrs {
            for lid in 0..num_labels as i32 {
                feature_map
                    .entry(FeatureKey::new(FT_STATE, aid, lid))
                    .or_insert(0.0);
            }
        }
    }

    // Optional: connect all label pairs (zero-freq transition features)
    if connect_all_edges && keep_zero_freq_features {
        for i in 0..num_labels as i32 {
            for j in 0..num_labels as i32 {
                feature_map
                    .entry(FeatureKey::new(FT_TRANS, i, j))
                    .or_insert(0.0);
            }
        }
    }

    map_to_sorted_features(feature_map, min_freq)
}

fn add_feature_freq(feature_map: &mut HashMap<FeatureKey, f64>, key: FeatureKey, freq: f64) {
    match feature_map.entry(key) {
        Entry::Vacant(entry) => {
            entry.insert(freq);
        }
        Entry::Occupied(mut entry) => {
            *entry.get_mut() += freq;
        }
    }
}

fn map_to_sorted_features(feature_map: HashMap<FeatureKey, f64>, min_freq: f64) -> Vec<Feature> {
    let mut features: Vec<Feature> = feature_map
        .into_iter()
        .filter(|(_, freq)| *freq >= min_freq)
        .map(|(key, freq)| Feature {
            ftype: key.ftype,
            src: key.src,
            dst: key.dst,
            freq,
        })
        .collect();
    features.sort_by_key(|feature| (feature.ftype, feature.src, feature.dst));
    features
}

/// Build reference arrays mapping attributes→features and labels→features.
///
/// Returns (attr_refs[num_attrs], label_refs[num_labels]).
pub fn init_references(
    features: &[Feature],
    num_attrs: usize,
    num_labels: usize,
) -> (Vec<FeatureRefs>, Vec<FeatureRefs>) {
    let mut attr_refs: Vec<FeatureRefs> = (0..num_attrs).map(|_| FeatureRefs::default()).collect();
    let mut label_refs: Vec<FeatureRefs> =
        (0..num_labels).map(|_| FeatureRefs::default()).collect();

    for (fid, f) in features.iter().enumerate() {
        match f.ftype {
            FT_STATE if (f.src as usize) < num_attrs => {
                attr_refs[f.src as usize].fids.push(fid as i32);
            }
            FT_TRANS if (f.src as usize) < num_labels => {
                label_refs[f.src as usize].fids.push(fid as i32);
            }
            _ => {}
        }
    }

    (attr_refs, label_refs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Attribute, Instance, Item};

    fn make_instance(items: Vec<Vec<(i32, f64)>>, labels: Vec<i32>) -> Instance {
        Instance {
            items: items
                .into_iter()
                .map(|attrs| Item {
                    contents: attrs
                        .into_iter()
                        .map(|(aid, val)| Attribute { aid, value: val })
                        .collect(),
                })
                .collect(),
            labels,
            weight: 1.0,
            group: 0,
        }
    }

    #[test]
    fn test_generate_basic() {
        let instances = vec![make_instance(
            vec![vec![(0, 1.0), (1, 1.0)], vec![(2, 1.0)]],
            vec![0, 1],
        )];
        let features = generate_features(&instances, 2, 3, 0.0, false, false).unwrap();

        // Should have state features: (0,0,0), (0,1,0), (0,2,1)
        // And transition feature: (1,0,1)
        assert_eq!(features.len(), 4);

        // Features are ordered by (type, src, dst)
        assert_eq!(
            (features[0].ftype, features[0].src, features[0].dst),
            (0, 0, 0)
        );
        assert_eq!(
            (features[1].ftype, features[1].src, features[1].dst),
            (0, 1, 0)
        );
        assert_eq!(
            (features[2].ftype, features[2].src, features[2].dst),
            (0, 2, 1)
        );
        assert_eq!(
            (features[3].ftype, features[3].src, features[3].dst),
            (1, 0, 1)
        );
    }

    #[test]
    fn test_possible_states_only_use_observed_attributes() {
        let instances = vec![make_instance(vec![vec![(0, 1.0)]], vec![0])];
        let features = generate_features(&instances, 2, 2, 0.0, true, false).unwrap();
        let keys: Vec<_> = features
            .iter()
            .map(|f| (f.ftype, f.src, f.dst, f.freq))
            .collect();

        assert_eq!(keys, vec![(FT_STATE, 0, 0, 1.0), (FT_STATE, 0, 1, 0.0)]);
    }

    #[test]
    fn first_feature_frequency_preserves_negative_zero_bits() {
        let instances = vec![make_instance(vec![vec![(0, -0.0)]], vec![0])];
        let features = generate_features(&instances, 1, 1, -1.0, false, false).unwrap();

        assert_eq!(features.len(), 1);
        assert_eq!(features[0].freq.to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn possible_states_do_not_overwrite_negative_zero_frequency() {
        let instances = vec![make_instance(vec![vec![(0, -0.0)]], vec![0])];
        let features = generate_features(&instances, 2, 1, -1.0, true, false).unwrap();

        assert_eq!(features.len(), 2);
        assert_eq!(
            (features[0].ftype, features[0].src, features[0].dst),
            (FT_STATE, 0, 0)
        );
        assert_eq!(features[0].freq.to_bits(), (-0.0f64).to_bits());
        assert_eq!(
            (
                features[1].ftype,
                features[1].src,
                features[1].dst,
                features[1].freq
            ),
            (FT_STATE, 0, 1, 0.0)
        );
    }

    #[test]
    fn test_init_references() {
        let features = vec![
            Feature {
                ftype: FT_STATE,
                src: 0,
                dst: 0,
                freq: 1.0,
            },
            Feature {
                ftype: FT_STATE,
                src: 0,
                dst: 1,
                freq: 1.0,
            },
            Feature {
                ftype: FT_STATE,
                src: 1,
                dst: 0,
                freq: 1.0,
            },
            Feature {
                ftype: FT_TRANS,
                src: 0,
                dst: 1,
                freq: 1.0,
            },
        ];
        let (attr_refs, label_refs) = init_references(&features, 2, 2);

        assert_eq!(attr_refs[0].fids, vec![0, 1]); // features 0,1 have src=0
        assert_eq!(attr_refs[1].fids, vec![2]); // feature 2 has src=1
        assert_eq!(label_refs[0].fids, vec![3]); // transition from label 0
        assert!(label_refs[1].fids.is_empty());
    }
}
