//! CRF1d binary model writer. Produces byte-identical files to the C implementation.

use crate::cqdb::CqdbWriter;
use crate::crf1d::feature::{Feature, FeatureRefs, FT_STATE, FT_TRANS};

const HEADER_SIZE: usize = 48;
const CHUNK_HEADER_SIZE: usize = 12;
const CQDB_NUM_TABLES: usize = 256;
const CQDB_OFFSET_DATA: usize = 24 + CQDB_NUM_TABLES * 8;
const FEATURE_RECORD_SIZE: usize = 20;

fn write_u32(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn write_f64(buf: &mut Vec<u8>, val: f64) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn align4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

/// Write a complete CRF1d model file.
///
/// Parameters:
/// - `features`: all generated features
/// - `weights`: weight for each feature (same length as features)
/// - `label_strings`: label ID → string
/// - `attr_strings`: attribute ID → string
/// - `label_refs`: for each label, list of transition feature IDs
/// - `attr_refs`: for each attribute, list of state feature IDs
pub fn write_model(
    features: &[Feature],
    weights: &[f64],
    label_strings: &[String],
    attr_strings: &[String],
    label_refs: &[FeatureRefs],
    attr_refs: &[FeatureRefs],
) -> Result<Vec<u8>, &'static str> {
    if features.len() != weights.len() {
        return Err("Each feature needs one weight");
    }
    if [features.len(), label_strings.len(), attr_strings.len()]
        .into_iter()
        .any(|n| n > i32::MAX as usize)
    {
        return Err("CRF id exceeds i32 range");
    }
    for feature in features {
        let sources = match feature.ftype {
            FT_STATE => attr_strings.len(),
            FT_TRANS => label_strings.len(),
            _ => return Err("Unknown feature type"),
        };
        if feature.src as usize >= sources || feature.dst as usize >= label_strings.len() {
            return Err("Invalid feature endpoint");
        }
    }
    let mut referenced = vec![false; features.len()];
    for (refs, kind) in [(attr_refs, FT_STATE), (label_refs, FT_TRANS)] {
        for (source, row) in refs.iter().enumerate() {
            for &id in &row.fids {
                let feature = features.get(id as usize).ok_or("Unknown feature id")?;
                if feature.ftype != kind
                    || feature.src as usize != source
                    || referenced[id as usize]
                {
                    return Err("Inconsistent feature reference");
                }
                referenced[id as usize] = true;
            }
        }
    }
    if referenced
        .iter()
        .zip(weights)
        .any(|(&seen, &w)| !seen && w != 0.0)
    {
        return Err("Missing active feature reference");
    }
    drop(referenced);
    let num_labels = label_strings.len();
    let num_attrs_orig = attr_strings.len();
    let num_features_orig = features.len();

    // Build feature map and attribute map (prune zero-weight features)
    let mut fmap: Vec<i32> = vec![-1; num_features_orig];
    let mut amap: Vec<i32> = vec![-1; num_attrs_orig];
    let mut j = 0i32; // active feature count
    let mut b = 0i32; // active attribute count

    for (k, w) in weights.iter().enumerate() {
        if *w != 0.0 {
            fmap[k] = j;
            j += 1;
            if features[k].ftype == FT_STATE {
                let src = features[k].src as usize;
                if src < num_attrs_orig && amap[src] < 0 {
                    amap[src] = b;
                    b += 1;
                }
            }
        }
    }

    let active_features = j as usize;
    let active_attrs = b as usize;

    let estimated_size = estimate_model_size(ModelSizeInputs {
        active_features,
        label_strings,
        attr_strings,
        fmap: &fmap,
        amap: &amap,
        label_refs,
        attr_refs,
        num_labels,
        num_attrs_orig,
        active_attrs,
    });
    if estimated_size > u32::MAX as usize || estimated_size > isize::MAX as usize {
        return Err("Model is too large for CRFsuite");
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(estimated_size)
        .map_err(|_| "Cannot allocate CRF model")?;
    buf.resize(HEADER_SIZE, 0);

    // ── Features chunk ──────────────────────────────────────────────────
    let off_features = buf.len() as u32;

    // Reserve chunk header (12 bytes), will backfill
    let feat_chunk_start = buf.len();
    buf.resize(feat_chunk_start + CHUNK_HEADER_SIZE, 0);

    let mut feat_count = 0u32;
    for (k, w) in weights.iter().enumerate() {
        if *w != 0.0 {
            let f = &features[k];
            let src = if f.ftype == FT_STATE {
                amap[f.src as usize]
            } else {
                f.src
            };
            write_u32(&mut buf, f.ftype as u32);
            write_u32(&mut buf, src as u32);
            write_u32(&mut buf, f.dst as u32);
            write_f64(&mut buf, *w);
            feat_count += 1;
        }
    }

    // Backfill feature chunk header
    let feat_chunk_size = (buf.len() - feat_chunk_start) as u32;
    buf[feat_chunk_start..feat_chunk_start + 4].copy_from_slice(b"FEAT");
    buf[feat_chunk_start + 4..feat_chunk_start + 8].copy_from_slice(&feat_chunk_size.to_le_bytes());
    buf[feat_chunk_start + 8..feat_chunk_start + 12].copy_from_slice(&feat_count.to_le_bytes());

    // ── Labels CQDB ─────────────────────────────────────────────────────
    let off_labels = buf.len() as u32;
    {
        let mut cqdb = CqdbWriter::new(0);
        for (lid, s) in label_strings.iter().enumerate() {
            cqdb.put(s, lid as i32)?;
        }
        buf.extend_from_slice(&cqdb.close());
    }

    // ── Attrs CQDB (only active) ────────────────────────────────────────
    let off_attrs = buf.len() as u32;
    {
        let mut cqdb = CqdbWriter::new(0);
        for (a, s) in attr_strings.iter().enumerate() {
            if amap[a] >= 0 {
                cqdb.put(s, amap[a])?;
            }
        }
        buf.extend_from_slice(&cqdb.close());
    }

    // ── Label refs (LFRF) ───────────────────────────────────────────────
    align4(&mut buf);
    let off_labelrefs = buf.len() as u32;
    write_featureref_chunk(&mut buf, b"LFRF", label_refs, &fmap, num_labels);

    // ── Attr refs (AFRF) ────────────────────────────────────────────────
    align4(&mut buf);
    let off_attrrefs = buf.len() as u32;
    write_attrref_chunk(&mut buf, b"AFRF", attr_refs, &fmap, &amap, num_attrs_orig);

    drop(fmap);
    drop(amap);

    // ── Write header ────────────────────────────────────────────────────
    let total_size = buf.len() as u32;
    buf[0..4].copy_from_slice(b"lCRF");
    buf[4..8].copy_from_slice(&total_size.to_le_bytes());
    buf[8..12].copy_from_slice(b"FOMC");
    buf[12..16].copy_from_slice(&100u32.to_le_bytes()); // version
    buf[16..20].copy_from_slice(&0u32.to_le_bytes()); // num_features (always 0 in header)
    buf[20..24].copy_from_slice(&(num_labels as u32).to_le_bytes());
    buf[24..28].copy_from_slice(&(active_attrs as u32).to_le_bytes());
    buf[28..32].copy_from_slice(&off_features.to_le_bytes());
    buf[32..36].copy_from_slice(&off_labels.to_le_bytes());
    buf[36..40].copy_from_slice(&off_attrs.to_le_bytes());
    buf[40..44].copy_from_slice(&off_labelrefs.to_le_bytes());
    buf[44..48].copy_from_slice(&off_attrrefs.to_le_bytes());

    debug_assert_eq!(buf.len(), estimated_size);
    Ok(buf)
}

struct ModelSizeInputs<'a> {
    active_features: usize,
    label_strings: &'a [String],
    attr_strings: &'a [String],
    fmap: &'a [i32],
    amap: &'a [i32],
    label_refs: &'a [FeatureRefs],
    attr_refs: &'a [FeatureRefs],
    num_labels: usize,
    num_attrs_orig: usize,
    active_attrs: usize,
}

fn estimate_model_size(input: ModelSizeInputs<'_>) -> usize {
    let labels_size = estimate_cqdb_size(
        input.label_strings.iter().map(String::as_str),
        input.num_labels,
    );
    let attrs_size = estimate_cqdb_size(
        input
            .attr_strings
            .iter()
            .enumerate()
            .filter_map(|(a, s)| (input.amap[a] >= 0).then_some(s.as_str())),
        input.active_attrs,
    );
    let features_size = CHUNK_HEADER_SIZE + input.active_features * FEATURE_RECORD_SIZE;
    let labelrefs_size =
        estimate_featureref_chunk_size(input.label_refs, input.fmap, input.num_labels, true);
    let attrrefs_size = estimate_attrref_chunk_size(
        input.attr_refs,
        input.fmap,
        input.amap,
        input.num_attrs_orig,
        input.active_attrs,
    );

    let mut size = HEADER_SIZE
        .saturating_add(features_size)
        .saturating_add(labels_size)
        .saturating_add(attrs_size);
    size = align4_len(size);
    size = size.saturating_add(labelrefs_size);
    size = align4_len(size);
    size.saturating_add(attrrefs_size)
}

fn estimate_cqdb_size<'a>(strings: impl Iterator<Item = &'a str>, bwd_num: usize) -> usize {
    // Two 8-byte buckets per key regardless of hash distribution.
    let mut size = CQDB_OFFSET_DATA.saturating_add(bwd_num.saturating_mul(4));
    for s in strings {
        size = size.saturating_add(s.len()).saturating_add(9 + 16);
    }
    size
}

fn estimate_featureref_chunk_size(
    refs: &[FeatureRefs],
    fmap: &[i32],
    num_entries: usize,
    label_refs: bool,
) -> usize {
    let offset_count = if label_refs {
        num_entries + 2
    } else {
        num_entries
    };
    let mut size = CHUNK_HEADER_SIZE + 4 * offset_count;
    for i in 0..num_entries {
        let fids = refs.get(i).map_or(&[][..], |refs| refs.fids.as_slice());
        size = size.saturating_add(active_refs_size(fids, fmap));
    }
    size
}

fn estimate_attrref_chunk_size(
    refs: &[FeatureRefs],
    fmap: &[i32],
    amap: &[i32],
    num_attrs_orig: usize,
    active_attrs: usize,
) -> usize {
    let mut size = CHUNK_HEADER_SIZE + 4 * active_attrs;
    for (a, &mapped) in amap.iter().enumerate().take(num_attrs_orig) {
        if mapped >= 0 {
            let fids = refs.get(a).map_or(&[][..], |refs| refs.fids.as_slice());
            size = size.saturating_add(active_refs_size(fids, fmap));
        }
    }
    size
}

fn active_refs_size(fids: &[i32], fmap: &[i32]) -> usize {
    4 + fids.iter().filter(|&&fid| fmap[fid as usize] >= 0).count() * 4
}

fn align4_len(len: usize) -> usize {
    len.saturating_add(3) & !3
}

/// Write a feature reference chunk (LFRF or AFRF for label refs).
fn write_featureref_chunk(
    buf: &mut Vec<u8>,
    chunk_id: &[u8; 4],
    refs: &[FeatureRefs],
    fmap: &[i32],
    num_entries: usize,
) {
    let chunk_start = buf.len();
    // CRFsuite's encoder passes L+2 here, even though the model header stores L labels.
    let offset_count = if chunk_id == b"LFRF" {
        num_entries + 2
    } else {
        num_entries
    };

    // Reserve chunk header (12 bytes) + offset array
    let header_and_offsets_size = CHUNK_HEADER_SIZE + 4 * offset_count;
    buf.resize(chunk_start + header_and_offsets_size, 0);

    // Write data for each ref, recording offsets
    for i in 0..num_entries {
        let offset = buf.len() as u32;
        let pos = chunk_start + CHUNK_HEADER_SIZE + i * 4;
        buf[pos..pos + 4].copy_from_slice(&offset.to_le_bytes());

        let fids = refs.get(i).map_or(&[][..], |refs| refs.fids.as_slice());
        write_active_refs(buf, fids, fmap);
    }

    // Backfill chunk header
    let chunk_size = (buf.len() - chunk_start) as u32;
    buf[chunk_start..chunk_start + 4].copy_from_slice(chunk_id);
    buf[chunk_start + 4..chunk_start + 8].copy_from_slice(&chunk_size.to_le_bytes());
    buf[chunk_start + 8..chunk_start + 12].copy_from_slice(&(offset_count as u32).to_le_bytes());
}

/// Write an attribute feature reference chunk (AFRF), only for active attributes.
fn write_attrref_chunk(
    buf: &mut Vec<u8>,
    chunk_id: &[u8; 4],
    refs: &[FeatureRefs],
    fmap: &[i32],
    amap: &[i32],
    num_attrs_orig: usize,
) {
    // Count active attributes
    let active_attrs: usize = amap.iter().filter(|&&m| m >= 0).count();
    let chunk_start = buf.len();
    let header_and_offsets_size = CHUNK_HEADER_SIZE + 4 * active_attrs;
    buf.resize(chunk_start + header_and_offsets_size, 0);

    for (a, &mapped) in amap.iter().enumerate().take(num_attrs_orig) {
        if mapped >= 0 {
            let offset = buf.len() as u32;
            let mapped_aid = mapped as usize;
            let pos = chunk_start + CHUNK_HEADER_SIZE + mapped_aid * 4;
            buf[pos..pos + 4].copy_from_slice(&offset.to_le_bytes());

            let fids = refs.get(a).map_or(&[][..], |refs| refs.fids.as_slice());
            write_active_refs(buf, fids, fmap);
        }
    }

    // Backfill chunk header
    let chunk_size = (buf.len() - chunk_start) as u32;
    buf[chunk_start..chunk_start + 4].copy_from_slice(chunk_id);
    buf[chunk_start + 4..chunk_start + 8].copy_from_slice(&chunk_size.to_le_bytes());
    buf[chunk_start + 8..chunk_start + 12].copy_from_slice(&(active_attrs as u32).to_le_bytes());
}

fn write_active_refs(buf: &mut Vec<u8>, fids: &[i32], fmap: &[i32]) {
    let active_count = fids.iter().filter(|&&fid| fmap[fid as usize] >= 0).count();
    write_u32(buf, active_count as u32);

    for &fid in fids {
        let mapped = fmap[fid as usize];
        if mapped >= 0 {
            write_u32(buf, mapped as u32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn writer_reports_inconsistent_weights_and_endpoints() {
        let labels = vec!["A".into()];
        let fs = vec![Feature {
            ftype: FT_TRANS,
            src: 0,
            dst: 1,
            freq: 1.,
        }];
        assert!(write_model(&fs, &[], &labels, &[], &[], &[]).is_err());
        assert!(write_model(&fs, &[1.], &labels, &[], &[], &[]).is_err());
    }
}
