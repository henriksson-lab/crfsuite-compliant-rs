//! CRF1d binary model reader (and later, writer).
//!
//! Model file layout:
//!   [0..48]     Header (magic "lCRF", type "FOMC", version 100, counts, offsets)
//!   [off_features..]  Features chunk: "FEAT" header (12 bytes) + features (20 bytes each)
//!   [off_labels..]    Label CQDB chunk
//!   [off_attrs..]     Attribute CQDB chunk
//!   [off_labelrefs..] Label feature refs: "LFRF" header (12 bytes) + offset array + packed fid arrays
//!   [off_attrrefs..]  Attribute feature refs: "AFRF" header (12 bytes) + offset array + packed fid arrays

use crate::cqdb::CqdbReader;

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u32_checked(buf: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(buf.get(off..off + 4)?.try_into().ok()?))
}

fn read_f64(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

const HEADER_SIZE: usize = 48;
const CHUNK_HEADER_SIZE: usize = 12; // chunk_id(4) + size(4) + num(4)
const FEATURE_SIZE: usize = 20; // type(4) + src(4) + dst(4) + weight(8)

fn valid_chunk_header(buf: &[u8], off: usize, id: &[u8; 4]) -> bool {
    buf.get(off..off + 4) == Some(id.as_slice()) && off + CHUNK_HEADER_SIZE <= buf.len()
}

#[derive(Debug, Clone, Copy)]
pub struct Feature {
    pub ftype: u32, // 0 = state, 1 = transition
    pub src: u32,
    pub dst: u32,
    pub weight: f64,
}

pub struct ModelReader<'a> {
    buffer: &'a [u8],
    num_features: u32,
    num_labels: u32,
    num_attrs: u32,
    off_features: u32,
    off_labels: u32,
    off_attrs: u32,
    off_labelrefs: u32,
    off_attrrefs: u32,
    labels: CqdbReader<'a>,
    attrs: CqdbReader<'a>,
}

#[derive(Clone, Copy, Debug)]
pub struct FeatureRefIter<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> FeatureRefIter<'a> {
    fn empty() -> Self {
        FeatureRefIter { bytes: &[], pos: 0 }
    }

    fn new(bytes: &'a [u8]) -> Self {
        FeatureRefIter { bytes, pos: 0 }
    }

    pub fn len(&self) -> usize {
        (self.bytes.len() - self.pos) / 4
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Iterator for FeatureRefIter<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        let fid = read_u32_checked(self.bytes, self.pos)?;
        self.pos += 4;
        Some(fid)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl ExactSizeIterator for FeatureRefIter<'_> {}

impl<'a> ModelReader<'a> {
    pub fn open(buffer: &'a [u8]) -> Option<Self> {
        if buffer.len() < HEADER_SIZE {
            return None;
        }
        if &buffer[0..4] != b"lCRF" {
            return None;
        }
        // type should be "FOMC"
        if &buffer[8..12] != b"FOMC" {
            return None;
        }

        let _size = read_u32_checked(buffer, 4)?;
        let _version = read_u32_checked(buffer, 12)?;
        let num_labels = read_u32_checked(buffer, 20)?;
        let num_attrs = read_u32_checked(buffer, 24)?;
        let off_features = read_u32_checked(buffer, 28)?;
        if !valid_chunk_header(buffer, off_features as usize, b"FEAT") {
            return None;
        }
        // num_features is in the FEAT chunk header, not the file header
        let num_features = read_u32_checked(buffer, off_features as usize + 8)?;
        let off_labels = read_u32_checked(buffer, 32)?;
        let off_attrs = read_u32_checked(buffer, 36)?;
        let off_labelrefs = read_u32_checked(buffer, 40)?;
        let off_attrrefs = read_u32_checked(buffer, 44)?;
        if off_labels as usize >= buffer.len()
            || off_attrs as usize >= buffer.len()
            || !valid_chunk_header(buffer, off_labelrefs as usize, b"LFRF")
            || !valid_chunk_header(buffer, off_attrrefs as usize, b"AFRF")
        {
            return None;
        }

        let feature_bytes =
            CHUNK_HEADER_SIZE.checked_add(FEATURE_SIZE.checked_mul(num_features as usize)?)?;
        if (off_features as usize).checked_add(feature_bytes)? > buffer.len() {
            return None;
        }

        // Open CQDBs — pass remaining buffer from offset (C does this)
        let labels = CqdbReader::open(&buffer[off_labels as usize..])?;
        let attrs = CqdbReader::open(&buffer[off_attrs as usize..])?;

        let reader = ModelReader {
            buffer,
            num_features,
            num_labels,
            num_attrs,
            off_features,
            off_labels,
            off_attrs,
            off_labelrefs,
            off_attrrefs,
            labels,
            attrs,
        };

        Some(reader)
    }

    pub fn num_features(&self) -> u32 {
        self.num_features
    }
    pub fn num_labels(&self) -> u32 {
        self.num_labels
    }
    pub fn num_attrs(&self) -> u32 {
        self.num_attrs
    }

    pub fn to_label(&self, lid: i32) -> Option<&str> {
        self.labels.to_string(lid)
    }

    pub fn to_attr(&self, aid: i32) -> Option<&str> {
        self.attrs.to_string(aid)
    }

    pub fn to_lid(&self, s: &str) -> Option<i32> {
        self.labels.to_id(s)
    }

    pub fn to_aid(&self, s: &str) -> Option<i32> {
        self.attrs.to_id(s)
    }

    /// Get a feature by ID.
    #[inline]
    pub fn get_feature(&self, fid: u32) -> Option<Feature> {
        self.get_feature_from_buffer(fid)
    }

    /// Get a feature by ID from the model buffer.
    pub fn get_feature_from_buffer(&self, fid: u32) -> Option<Feature> {
        if fid >= self.num_features {
            return None;
        }
        let offset = (self.off_features as usize)
            .checked_add(CHUNK_HEADER_SIZE)?
            .checked_add(FEATURE_SIZE.checked_mul(fid as usize)?)?;
        if offset + FEATURE_SIZE > self.buffer.len() {
            return None;
        }
        Some(Feature {
            ftype: read_u32(self.buffer, offset),
            src: read_u32(self.buffer, offset + 4),
            dst: read_u32(self.buffer, offset + 8),
            weight: read_f64(self.buffer, offset + 12),
        })
    }

    /// Get feature IDs associated with a label (transition features from this label).
    pub fn get_labelref(&self, lid: i32) -> FeatureRefIter<'a> {
        if lid < 0 || lid as u32 >= self.num_labels {
            return FeatureRefIter::empty();
        }
        self.read_featureref(self.off_labelrefs, lid as u32)
    }

    /// Get feature IDs associated with an attribute (state features for this attribute).
    pub fn get_attrref(&self, aid: i32) -> FeatureRefIter<'a> {
        if aid < 0 || aid as u32 >= self.num_attrs {
            return FeatureRefIter::empty();
        }
        self.read_featureref(self.off_attrrefs, aid as u32)
    }

    fn read_featureref(&self, chunk_offset: u32, index: u32) -> FeatureRefIter<'a> {
        let base = chunk_offset as usize;
        let num_offsets = match read_u32_checked(self.buffer, base + 8) {
            Some(num_offsets) => num_offsets,
            None => return FeatureRefIter::empty(),
        };
        if index >= num_offsets {
            return FeatureRefIter::empty();
        }

        // Skip chunk header (12 bytes), then read the absolute record offset.
        let offset_delta = match 4usize.checked_mul(index as usize) {
            Some(offset_delta) => offset_delta,
            None => return FeatureRefIter::empty(),
        };
        let offset_pos = match (base + CHUNK_HEADER_SIZE).checked_add(offset_delta) {
            Some(offset_pos) => offset_pos,
            None => return FeatureRefIter::empty(),
        };
        let data_offset = match read_u32_checked(self.buffer, offset_pos) {
            Some(data_offset) => data_offset as usize,
            None => return FeatureRefIter::empty(),
        };
        let num = match read_u32_checked(self.buffer, data_offset) {
            Some(num) => num as usize,
            None => return FeatureRefIter::empty(),
        };
        let data_start = match data_offset.checked_add(4) {
            Some(data_start) => data_start,
            None => return FeatureRefIter::empty(),
        };
        let fid_bytes = match 4usize.checked_mul(num) {
            Some(fid_bytes) => fid_bytes,
            None => return FeatureRefIter::empty(),
        };
        let data_end = match data_start.checked_add(fid_bytes) {
            Some(data_end) => data_end,
            None => return FeatureRefIter::empty(),
        };
        if data_end > self.buffer.len() {
            return FeatureRefIter::empty();
        }
        FeatureRefIter::new(&self.buffer[data_start..data_end])
    }

    // ── Header fields for dump ──────────────────────────────────────────

    pub fn header_size(&self) -> u32 {
        read_u32(self.buffer, 4)
    }
    pub fn header_version(&self) -> u32 {
        read_u32(self.buffer, 12)
    }
    pub fn header_num_features(&self) -> u32 {
        read_u32(self.buffer, 16)
    }
    pub fn off_features(&self) -> u32 {
        self.off_features
    }
    pub fn off_labels(&self) -> u32 {
        self.off_labels
    }
    pub fn off_attrs(&self) -> u32 {
        self.off_attrs
    }
    pub fn off_labelrefs(&self) -> u32 {
        self.off_labelrefs
    }
    pub fn off_attrrefs(&self) -> u32 {
        self.off_attrrefs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_bytes() -> Vec<u8> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        std::fs::read(root.join("test_data/model_c.bin")).expect("model_c.bin not found")
    }

    fn write_u32(buf: &mut [u8], off: usize, value: u32) {
        buf[off..off + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn test_model_reader_open() {
        let data = model_bytes();
        let model = ModelReader::open(&data).expect("failed to open model");
        assert_eq!(model.num_labels(), 4);
        assert!(model.num_attrs() > 0);
        assert!(model.num_features() > 0);
    }

    #[test]
    fn test_model_reader_rejects_malformed_offsets() {
        let data = model_bytes();
        for (off, value) in [
            (28, u32::MAX),
            (32, u32::MAX),
            (36, u32::MAX),
            (40, u32::MAX),
            (44, u32::MAX),
        ] {
            let mut bad = data.clone();
            write_u32(&mut bad, off, value);
            assert!(
                ModelReader::open(&bad).is_none(),
                "offset {} should be rejected",
                off
            );
        }
    }

    #[test]
    fn test_model_reader_rejects_bad_magic_type_and_truncated_header() {
        let data = model_bytes();

        assert!(ModelReader::open(&[]).is_none());
        assert!(ModelReader::open(&data[..HEADER_SIZE - 1]).is_none());

        let mut bad = data.clone();
        bad[0..4].copy_from_slice(b"NOPE");
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        bad[8..12].copy_from_slice(b"NOPE");
        assert!(ModelReader::open(&bad).is_none());
    }

    #[test]
    fn test_model_reader_rejects_unknown_chunks_and_truncated_features() {
        let data = model_bytes();

        let mut bad = data.clone();
        let off_features = read_u32(&bad, 28) as usize;
        bad[off_features..off_features + 4].copy_from_slice(b"NOPE");
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        let off_labelrefs = read_u32(&bad, 40) as usize;
        bad[off_labelrefs..off_labelrefs + 4].copy_from_slice(b"NOPE");
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        let off_attrrefs = read_u32(&bad, 44) as usize;
        bad[off_attrrefs..off_attrrefs + 4].copy_from_slice(b"NOPE");
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        let off_features = read_u32(&bad, 28);
        bad.truncate(off_features as usize + CHUNK_HEADER_SIZE + FEATURE_SIZE - 1);
        assert!(ModelReader::open(&bad).is_none());
    }

    #[test]
    fn test_model_reader_rejects_invalid_cqdb_sections() {
        let data = model_bytes();

        let mut bad = data.clone();
        let off_labels = read_u32(&bad, 32) as usize;
        bad[off_labels..off_labels + 4].copy_from_slice(b"NOPE");
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        let off_attrs = read_u32(&bad, 36) as usize;
        bad[off_attrs + 12..off_attrs + 16].copy_from_slice(&0u32.to_le_bytes());
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        let off_labels = read_u32(&bad, 32) as usize;
        bad.truncate(off_labels + 24);
        assert!(ModelReader::open(&bad).is_none());
    }

    #[test]
    fn test_model_reader_rejects_truncated_ref_chunk_headers() {
        let data = model_bytes();

        let mut bad = data.clone();
        let off_labelrefs = read_u32(&bad, 40) as usize;
        bad.truncate(off_labelrefs + CHUNK_HEADER_SIZE - 1);
        assert!(ModelReader::open(&bad).is_none());

        let mut bad = data.clone();
        let off_attrrefs = read_u32(&bad, 44) as usize;
        bad.truncate(off_attrrefs + CHUNK_HEADER_SIZE - 1);
        assert!(ModelReader::open(&bad).is_none());
    }

    #[test]
    fn test_model_reader_labels() {
        let data = model_bytes();
        let model = ModelReader::open(&data).unwrap();
        // Check known labels
        let expected = ["B-NP", "I-NP", "B-VP", "B-PP"];
        for (i, label) in expected.iter().enumerate() {
            assert_eq!(model.to_label(i as i32), Some(*label));
            assert_eq!(model.to_lid(label), Some(i as i32));
        }
    }

    #[test]
    fn test_model_reader_features() {
        let data = model_bytes();
        let model = ModelReader::open(&data).unwrap();
        // Read first feature
        let f = model.get_feature(0).expect("feature 0");
        assert!(f.ftype <= 1);
        assert!(f.weight.is_finite());
    }

    #[test]
    fn test_model_reader_labelrefs() {
        let data = model_bytes();
        let model = ModelReader::open(&data).unwrap();
        // Each label should have some transition features
        for lid in 0..model.num_labels() as i32 {
            let _refs = model.get_labelref(lid);
        }
    }

    #[test]
    fn test_model_reader_attrrefs() {
        let data = model_bytes();
        let model = ModelReader::open(&data).unwrap();
        for aid in 0..model.num_attrs().min(5) as i32 {
            let refs = model.get_attrref(aid);
            assert!(!refs.is_empty(), "attr {} should have features", aid);
            for fid in refs {
                let f = model.get_feature(fid).unwrap();
                assert_eq!(f.ftype, 0, "attr ref should point to state features");
                assert_eq!(
                    f.src, aid as u32,
                    "state feature src should be the attribute"
                );
            }
        }
    }
}
