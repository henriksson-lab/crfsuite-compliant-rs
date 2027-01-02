//! CRF1d context: forward-backward algorithm, Viterbi decoding, marginal computation.
//!
//! Matrices use row-major `[t * L + l]` indexing where:
//!   t = time position (0..T)
//!   l = label index (0..L)

use crate::vecmath::*;

pub const CTXF_VITERBI: i32 = 0x01;
pub const CTXF_MARGINALS: i32 = 0x02;

pub const RF_STATE: i32 = 0x01;
pub const RF_TRANS: i32 = 0x02;

pub struct Crf1dContext {
    pub(crate) flag: i32,
    pub(crate) num_labels: usize,
    pub(crate) num_items: usize,
    cap_items: usize,
    viterbi_row: Vec<f64>,

    // Score matrices [T * L] or [L * L]
    pub(crate) state: Vec<f64>, // [T][L] state scores (log domain)
    pub(crate) trans: Vec<f64>, // [L][L] transition scores (log domain)

    // Forward-backward
    pub(crate) alpha_score: Vec<f64>,  // [T][L]
    pub(crate) beta_score: Vec<f64>,   // [T][L]
    pub(crate) scale_factor: Vec<f64>, // [T]
    row: Vec<f64>,                     // [L] scratch

    // Viterbi
    pub(crate) backward_edge: Vec<i32>, // [T][L]

    // Marginals (exponentiated)
    pub(crate) exp_state: Vec<f64>,  // [T][L]
    pub(crate) exp_trans: Vec<f64>,  // [L][L]
    pub(crate) mexp_state: Vec<f64>, // [T][L] model expectations
    pub(crate) mexp_trans: Vec<f64>, // [L][L] model expectations

    pub(crate) log_norm: f64,
}

fn finite(value: f64) -> Result<f64, &'static str> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err("non-finite CRF result")
    }
}

pub(crate) fn matrix_fits(rows: usize, columns: usize) -> bool {
    rows.checked_mul(columns).is_some_and(|n| {
        n <= i32::MAX as usize && n <= isize::MAX as usize / std::mem::size_of::<f64>()
    })
}

impl Crf1dContext {
    /// Allocate a context after checking every matrix dimension used by the kernels.
    pub fn new(flag: i32, num_labels: usize, cap_items: usize) -> Result<Self, &'static str> {
        if num_labels == 0
            || !matrix_fits(num_labels, num_labels)
            || !matrix_fits(cap_items, num_labels)
        {
            return Err("invalid context dimensions");
        }
        Ok(Self::new_validated(flag, num_labels, cap_items))
    }

    pub fn set_num_items(&mut self, t: usize) -> Result<(), &'static str> {
        if !matrix_fits(t, self.num_labels) {
            return Err("invalid sequence length");
        }
        self.set_num_items_validated(t);
        Ok(())
    }

    pub fn state_score(&self, t: usize) -> Option<&[f64]> {
        (t < self.num_items).then(|| self.state_score_validated(t))
    }
    pub fn state_score_mut(&mut self, t: usize) -> Option<&mut [f64]> {
        (t < self.num_items).then(|| self.state_score_mut_validated(t))
    }
    pub fn trans_score(&self, label: usize) -> Option<&[f64]> {
        (label < self.num_labels).then(|| self.trans_score_validated(label))
    }

    fn require_marginals(&self) -> Result<(), &'static str> {
        if self.flag & CTXF_MARGINALS == 0 {
            return Err("marginal buffers disabled");
        }
        Ok(())
    }

    pub fn exp_state(&mut self) -> Result<(), &'static str> {
        self.require_marginals()?;
        self.exp_state_validated();
        Ok(())
    }
    pub fn exp_transition(&mut self) -> Result<(), &'static str> {
        self.require_marginals()?;
        self.exp_transition_validated();
        Ok(())
    }
    pub fn alpha_score(&mut self) -> Result<(), &'static str> {
        self.require_marginals()?;
        if self.num_items == 0 {
            return Err("empty sequence");
        }
        self.alpha_score_validated();
        Ok(())
    }
    pub fn beta_score(&mut self) -> Result<(), &'static str> {
        self.require_marginals()?;
        if self.num_items == 0 {
            return Err("empty sequence");
        }
        self.beta_score_validated();
        Ok(())
    }
    pub fn marginals(&mut self) -> Result<(), &'static str> {
        self.require_marginals()?;
        if self.num_items == 0 {
            return Err("empty sequence");
        }
        self.marginals_validated();
        Ok(())
    }
    pub fn marginal_point(&self, label: usize, t: usize) -> Result<f64, &'static str> {
        self.require_marginals()?;
        if label >= self.num_labels || t >= self.num_items {
            return Err("invalid marginal index");
        }
        finite(self.marginal_point_validated(label, t))
    }
    pub fn marginal_path(
        &self,
        path: &[i32],
        begin: usize,
        end: usize,
    ) -> Result<f64, &'static str> {
        self.require_marginals()?;
        if begin >= end
            || end > self.num_items
            || end > path.len()
            || path[begin..end]
                .iter()
                .any(|&v| v as usize >= self.num_labels)
        {
            return Err("invalid marginal path");
        }
        finite(self.marginal_path_validated(path, begin, end))
    }
    pub fn score(&self, labels: &[i32]) -> Result<f64, &'static str> {
        if self.num_items == 0
            || labels.len() < self.num_items
            || labels[..self.num_items]
                .iter()
                .any(|&v| v as usize >= self.num_labels)
        {
            return Err("invalid path");
        }
        finite(self.score_validated(labels))
    }
    pub fn viterbi(&mut self, labels: &mut [i32]) -> Result<f64, &'static str> {
        if self.num_items == 0 || labels.len() < self.num_items {
            return Err("invalid output length");
        }
        finite(self.viterbi_validated(labels))
    }

    pub(crate) fn new_validated(flag: i32, num_labels: usize, cap_items: usize) -> Self {
        let l = num_labels;
        let mut ctx = Crf1dContext {
            flag,
            num_labels: l,
            num_items: 0,
            cap_items: 0,
            viterbi_row: Vec::new(),
            state: Vec::new(),
            trans: vec![0.0; l * l],
            alpha_score: Vec::new(),
            beta_score: Vec::new(),
            scale_factor: Vec::new(),
            row: Vec::new(),
            backward_edge: Vec::new(),
            exp_state: Vec::new(),
            exp_trans: if flag & CTXF_MARGINALS != 0 {
                vec![0.0; l * l]
            } else {
                Vec::new()
            },
            mexp_state: Vec::new(),
            mexp_trans: if flag & CTXF_MARGINALS != 0 {
                vec![0.0; l * l]
            } else {
                Vec::new()
            },
            log_norm: 0.0,
        };
        if cap_items > 0 {
            ctx.set_num_items_validated(cap_items);
        }
        ctx.num_items = 0;
        ctx
    }

    pub(crate) fn set_num_items_validated(&mut self, t: usize) {
        self.num_items = t;
        if self.cap_items >= t {
            return;
        }
        let l = self.num_labels;
        self.state = vec![0.0; t * l];
        self.alpha_score = vec![0.0; t * l];
        self.beta_score = vec![0.0; t * l];
        self.scale_factor = vec![0.0; t];
        self.row = vec![0.0; l];

        if self.flag & CTXF_VITERBI != 0 {
            self.backward_edge = vec![0i32; t * l];
        }
        if self.flag & CTXF_MARGINALS != 0 {
            self.exp_state = vec![0.0; t * l];
            self.mexp_state = vec![0.0; t * l];
        }
        self.cap_items = t;
    }

    fn require_non_empty(&self, operation: &str) {
        assert!(
            self.num_items > 0,
            "{operation} requires at least one item; zero-length CRF1d sequences are undefined in the C context"
        );
    }

    pub fn reset(&mut self, flag: i32) {
        let t = self.num_items;
        let l = self.num_labels;
        if flag & RF_STATE != 0 {
            veczero(&mut self.state[..t * l]);
        }
        if flag & RF_TRANS != 0 {
            veczero(&mut self.trans[..l * l]);
        }
        if self.flag & CTXF_MARGINALS != 0 {
            veczero(&mut self.mexp_state[..t * l]);
            veczero(&mut self.mexp_trans[..l * l]);
            self.log_norm = 0.0;
        }
    }

    pub(crate) fn reset_scores(&mut self, flag: i32) {
        let t = self.num_items;
        let l = self.num_labels;
        if flag & RF_STATE != 0 {
            veczero(&mut self.state[..t * l]);
        }
        if flag & RF_TRANS != 0 {
            veczero(&mut self.trans[..l * l]);
        }
    }

    pub(crate) fn exp_state_validated(&mut self) {
        let n = self.num_items * self.num_labels;
        veccopy(&mut self.exp_state[..n], &self.state[..n]);
        vecexp(&mut self.exp_state[..n]);
    }

    pub(crate) fn exp_transition_validated(&mut self) {
        let n = self.num_labels * self.num_labels;
        veccopy(&mut self.exp_trans[..n], &self.trans[..n]);
        vecexp(&mut self.exp_trans[..n]);
    }

    // ── Row accessors ───────────────────────────────────────────────────

    #[inline]
    fn beta_mut(&mut self, t: usize) -> &mut [f64] {
        let l = self.num_labels;
        &mut self.beta_score[t * l..(t + 1) * l]
    }

    #[inline]
    pub(crate) fn state_score_validated(&self, t: usize) -> &[f64] {
        let l = self.num_labels;
        &self.state[t * l..(t + 1) * l]
    }

    #[inline]
    pub(crate) fn state_score_mut_validated(&mut self, t: usize) -> &mut [f64] {
        let l = self.num_labels;
        &mut self.state[t * l..(t + 1) * l]
    }

    #[inline]
    pub(crate) fn trans_score_validated(&self, i: usize) -> &[f64] {
        let l = self.num_labels;
        &self.trans[i * l..(i + 1) * l]
    }

    #[inline]
    fn exp_trans_row(&self, i: usize) -> &[f64] {
        let l = self.num_labels;
        &self.exp_trans[i * l..(i + 1) * l]
    }

    // ── Forward algorithm (alpha scores) ────────────────────────────────

    pub(crate) fn alpha_score_validated(&mut self) {
        self.require_non_empty("alpha_score");
        let t_max = self.num_items;
        let l = self.num_labels;

        // t=0: alpha[0][j] = exp_state[0][j], then scale
        {
            let (alpha_part, _) = self.alpha_score.split_at_mut(l);
            alpha_part.copy_from_slice(&self.exp_state[..l]);
            let sum: f64 = alpha_part.iter().sum();
            self.scale_factor[0] = if sum != 0.0 { 1.0 / sum } else { 1.0 };
            let s = self.scale_factor[0];
            for v in alpha_part.iter_mut() {
                *v *= s;
            }
        }

        // t=1..T-1: alpha[t][j] = exp_state[t][j] * sum_i(alpha[t-1][i] * exp_trans[i][j])
        for t in 1..t_max {
            let prev_start = (t - 1) * l;
            let cur_start = t * l;

            // cur = 0
            self.alpha_score[cur_start..cur_start + l].fill(0.0);

            // cur += alpha[t-1][i] * exp_trans[i][*]  (matrix-vector product)
            for i in 0..l {
                let prev_i = self.alpha_score[prev_start + i];
                let trans = &self.exp_trans[i * l..(i + 1) * l];
                let cur = &mut self.alpha_score[cur_start..cur_start + l];
                vecaadd(cur, prev_i, trans);
            }

            // cur *= exp_state[t]
            {
                let (left, right) = self.alpha_score.split_at_mut(cur_start);
                let _ = left; // unused
                let cur = &mut right[..l];
                vecmul(cur, &self.exp_state[cur_start..cur_start + l]);
            }

            // Scale
            let sum: f64 = self.alpha_score[cur_start..cur_start + l].iter().sum();
            self.scale_factor[t] = if sum != 0.0 { 1.0 / sum } else { 1.0 };
            let s = self.scale_factor[t];
            vecscale(&mut self.alpha_score[cur_start..cur_start + l], s);
        }

        // log_norm = -sum(log(scale_factor[t]))
        self.log_norm = -self.scale_factor[..t_max]
            .iter()
            .map(|s| s.ln())
            .sum::<f64>();
    }

    // ── Backward algorithm (beta scores) ────────────────────────────────

    pub(crate) fn beta_score_validated(&mut self) {
        self.require_non_empty("beta_score");
        let t_max = self.num_items;
        let l = self.num_labels;

        // t=T-1: beta[T-1][i] = scale[T-1]
        {
            let s = self.scale_factor[t_max - 1];
            let beta = self.beta_mut(t_max - 1);
            vecset(beta, s);
        }

        // t=T-2 down to 0
        for t in (0..t_max - 1).rev() {
            // row[j] = exp_state[t+1][j] * beta[t+1][j]
            let next_start = (t + 1) * l;
            for j in 0..l {
                self.row[j] = self.exp_state[next_start + j] * self.beta_score[next_start + j];
            }

            // beta[t][i] = scale[t] * sum_j(exp_trans[i][j] * row[j])
            let s = self.scale_factor[t];
            let cur_start = t * l;
            for i in 0..l {
                let trans_row = self.exp_trans_row(i);
                let mut dot = 0.0f64;
                #[allow(clippy::needless_range_loop)]
                for j in 0..l {
                    dot += trans_row[j] * self.row[j];
                }
                self.beta_score[cur_start + i] = dot * s;
            }
        }
    }

    // ── Marginal probabilities ──────────────────────────────────────────

    pub(crate) fn marginals_validated(&mut self) {
        self.require_non_empty("marginals");
        let t_max = self.num_items;
        let l = self.num_labels;

        // State marginals: p(t,i) = alpha[t][i] * beta[t][i] / scale[t]
        for t in 0..t_max {
            let start = t * l;
            let inv_scale = 1.0 / self.scale_factor[t];
            for j in 0..l {
                self.mexp_state[start + j] =
                    self.alpha_score[start + j] * self.beta_score[start + j] * inv_scale;
            }
        }

        // Transition marginals: sum over t of alpha[t][i] * exp_trans[i][j] * exp_state[t+1][j] * beta[t+1][j]
        for t in 0..t_max - 1 {
            let next_start = (t + 1) * l;

            // row[j] = exp_state[t+1][j] * beta[t+1][j]
            for j in 0..l {
                self.row[j] = self.exp_state[next_start + j] * self.beta_score[next_start + j];
            }

            let alpha_start = t * l;
            for i in 0..l {
                let fwd_i = self.alpha_score[alpha_start + i];
                let trans_start = i * l;
                let mexp_start = i * l;
                for j in 0..l {
                    self.mexp_trans[mexp_start + j] +=
                        fwd_i * self.exp_trans[trans_start + j] * self.row[j];
                }
            }
        }
    }

    pub(crate) fn marginal_point_validated(&self, label: usize, t: usize) -> f64 {
        self.require_non_empty("marginal_point");
        let l = self.num_labels;
        let start = t * l;
        self.alpha_score[start + label] * self.beta_score[start + label] / self.scale_factor[t]
    }

    pub(crate) fn marginal_path_validated(&self, path: &[i32], begin: usize, end: usize) -> f64 {
        self.require_non_empty("marginal_path");
        assert!(begin < end, "marginal_path requires a non-empty path range");
        assert!(
            end <= self.num_items && path.len() >= end,
            "marginal_path range must fit the current instance and path"
        );
        let l = self.num_labels;
        let fwd_start = begin * l;
        let bwd_start = (end - 1) * l;

        let mut prob = self.alpha_score[fwd_start + path[begin] as usize]
            * self.beta_score[bwd_start + path[end - 1] as usize]
            / self.scale_factor[begin];

        for t in begin..end - 1 {
            let state_start = (t + 1) * l;
            let next_label = path[t + 1] as usize;
            let cur_label = path[t] as usize;
            let trans_row = self.exp_trans_row(cur_label);
            prob *= trans_row[next_label]
                * self.exp_state[state_start + next_label]
                * self.scale_factor[t];
        }

        prob
    }

    // ── Score a path (log domain) ───────────────────────────────────────

    pub(crate) fn score_validated(&self, labels: &[i32]) -> f64 {
        self.require_non_empty("score");
        let t_max = self.num_items;
        assert!(
            labels.len() >= t_max,
            "score path must contain at least one label per item"
        );

        let mut i = labels[0] as usize;
        let state0 = self.state_score_validated(0);
        let mut ret = state0[i];

        #[allow(clippy::needless_range_loop)]
        for t in 1..t_max {
            let j = labels[t] as usize;
            let trans_row = self.trans_score_validated(i);
            let state_t = self.state_score_validated(t);
            ret += trans_row[j];
            ret += state_t[j];
            i = j;
        }
        ret
    }

    pub fn lognorm(&self) -> f64 {
        self.log_norm
    }

    // ── Viterbi decoding (log domain) ───────────────────────────────────

    pub(crate) fn viterbi_validated(&mut self, labels: &mut [i32]) -> f64 {
        self.require_non_empty("viterbi");
        let t_max = self.num_items;
        let l = self.num_labels;
        assert!(
            labels.len() >= t_max,
            "viterbi output buffer must contain at least one label per item"
        );

        #[cfg(feature = "tracehash")]
        let mut th = {
            let mut th = tracehash::th_call!("crf1dc_viterbi");
            th.input_usize(t_max);
            th.input_usize(l);
            th.input_value(&self.state[..t_max * l]);
            th.input_value(&self.trans[..l * l]);
            th
        };

        // Viterbi must not overwrite forward probabilities that a tagger
        // has already cached. Only two score rows are needed for decoding.
        if self.backward_edge.len() < t_max * l {
            self.backward_edge.resize(t_max * l, 0);
        }
        self.viterbi_row.resize(l, 0.);
        self.row.copy_from_slice(&self.state[..l]);
        let mut previous = &mut self.row;
        let mut current = &mut self.viterbi_row;
        for t in 1..t_max {
            let start = t * l;
            let back = &mut self.backward_edge[start..start + l];
            current.fill(f64::MIN);
            back.fill(0);
            for (i, &prev) in previous.iter().enumerate() {
                let transition = &self.trans[i * l..(i + 1) * l];
                for j in 0..l {
                    let score = prev + transition[j];
                    if current[j] < score {
                        current[j] = score;
                        back[j] = i as i32;
                    }
                }
            }
            for (v, state) in current.iter_mut().zip(&self.state[start..start + l]) {
                *v += state;
            }
            std::mem::swap(&mut previous, &mut current);
        }
        // Find best final label
        let mut max_score = f64::MIN;
        labels[t_max - 1] = 0;
        for (i, &score) in previous.iter().enumerate() {
            if max_score < score {
                max_score = score;
                labels[t_max - 1] = i as i32;
            }
        }

        // Backtrack
        for t in (0..t_max - 1).rev() {
            let back_start = (t + 1) * l;
            labels[t] = self.backward_edge[back_start + labels[t + 1] as usize];
        }

        #[cfg(feature = "tracehash")]
        {
            th.output_value(&labels[..t_max]);
            th.output_f64(max_score);
            th.finish();
        }

        max_score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_viterbi_simple() {
        // 2 labels, 2 items
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI, 2, 2);
        ctx.set_num_items_validated(2);

        // State scores: item 0 prefers label 0, item 1 prefers label 1
        ctx.state[0] = 2.0;
        ctx.state[1] = 0.0; // t=0: [2, 0]
        ctx.state[2] = 0.0;
        ctx.state[3] = 2.0; // t=1: [0, 2]

        // Transition: 0→1 is good (1.0), others neutral (0.0)
        ctx.trans[0] = 0.0;
        ctx.trans[1] = 1.0; // from 0: [0→0, 0→1]
        ctx.trans[2] = 0.0;
        ctx.trans[3] = 0.0; // from 1: [1→0, 1→1]

        let mut labels = vec![0i32; 2];
        let score = ctx.viterbi_validated(&mut labels);

        // Best path: 0 → 1 (score = 2.0 + 1.0 + 2.0 = 5.0)
        assert_eq!(labels, vec![0, 1]);
        assert_eq!(score, 5.0);
    }

    #[test]
    fn test_forward_backward_normalization() {
        // After forward-backward, marginals at each position should sum to ~1.0
        let l = 3;
        let t = 4;
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI | CTXF_MARGINALS, l, t);
        ctx.set_num_items_validated(t);

        // Set some state/trans scores
        for (i, score) in ctx.state.iter_mut().take(t * l).enumerate() {
            *score = (i as f64) * 0.3 - 1.0;
        }
        for (i, score) in ctx.trans.iter_mut().take(l * l).enumerate() {
            *score = (i as f64) * 0.2 - 0.5;
        }

        ctx.exp_state_validated();
        ctx.exp_transition_validated();
        ctx.alpha_score_validated();
        ctx.beta_score_validated();
        ctx.marginals_validated();

        // Check marginals sum to ~1 at each position
        for pos in 0..t {
            let sum: f64 = (0..l).map(|j| ctx.marginal_point_validated(j, pos)).sum();
            assert!(
                (sum - 1.0).abs() < 1e-10,
                "marginals at t={} sum to {} instead of 1.0",
                pos,
                sum
            );
        }
    }

    #[test]
    fn test_score_matches_viterbi() {
        let l = 3;
        let t = 3;
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI | CTXF_MARGINALS, l, t);
        ctx.set_num_items_validated(t);

        for (i, score) in ctx.state.iter_mut().take(t * l).enumerate() {
            *score = (i as f64) * 0.5 - 2.0;
        }
        for (i, score) in ctx.trans.iter_mut().take(l * l).enumerate() {
            *score = (i as f64) * 0.3 - 1.0;
        }

        let mut labels = vec![0i32; t];
        let viterbi_score = ctx.viterbi_validated(&mut labels);

        // Score the viterbi path
        let path_score = ctx.score_validated(&labels);
        assert!(
            (viterbi_score - path_score).abs() < 1e-10,
            "viterbi score {} != path score {}",
            viterbi_score,
            path_score
        );
    }

    #[test]
    fn test_single_item_forward_backward_matches_c_scaling() {
        let l = 3;
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI | CTXF_MARGINALS, l, 1);
        ctx.set_num_items_validated(1);
        ctx.state[0] = -1.0;
        ctx.state[1] = 0.0;
        ctx.state[2] = 1.0;

        ctx.exp_state_validated();
        let z: f64 = ctx.exp_state[..l].iter().sum();
        ctx.alpha_score_validated();
        ctx.beta_score_validated();
        ctx.marginals_validated();

        assert_eq!(ctx.scale_factor[0], 1.0 / z);
        assert_eq!(ctx.beta_score, vec![ctx.scale_factor[0]; l]);
        for j in 0..l {
            assert!((ctx.mexp_state[j] - ctx.alpha_score[j]).abs() <= f64::EPSILON);
        }
        assert!(ctx.mexp_trans.iter().all(|v| *v == 0.0));
        assert!((ctx.log_norm - z.ln()).abs() <= f64::EPSILON);
    }

    #[test]
    fn test_forward_backward_all_underflow_matches_c_scaling() {
        let l = 2;
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI | CTXF_MARGINALS, l, 1);
        ctx.set_num_items_validated(1);
        ctx.state[0] = -1000.0;
        ctx.state[1] = -1000.0;

        ctx.exp_state_validated();
        ctx.alpha_score_validated();
        ctx.beta_score_validated();
        ctx.marginals_validated();

        assert_eq!(ctx.exp_state[..l], [0.0, 0.0]);
        assert_eq!(ctx.scale_factor[0], 1.0);
        assert_eq!(ctx.alpha_score[..l], [0.0, 0.0]);
        assert_eq!(ctx.beta_score[..l], [1.0, 1.0]);
        assert_eq!(ctx.mexp_state[..l], [0.0, 0.0]);
        assert_eq!(ctx.log_norm, -0.0);
    }

    #[test]
    fn test_viterbi_tie_breaks_to_lowest_label_like_c() {
        let l = 3;
        let t = 2;
        let mut ctx = Crf1dContext::new_validated(CTXF_VITERBI, l, t);
        ctx.set_num_items_validated(t);

        let mut labels = vec![-1; t];
        let score = ctx.viterbi_validated(&mut labels);

        assert_eq!(score, 0.0);
        assert_eq!(labels, vec![0, 0]);
    }

    #[test]
    fn rejects_bad_dimensions_and_indices() {
        assert!(Crf1dContext::new(CTXF_MARGINALS, usize::MAX, 1).is_err());
        let mut ctx = Crf1dContext::new(CTXF_VITERBI, 2, 0).unwrap();
        assert!(ctx.set_num_items(usize::MAX).is_err());
        assert!(ctx.viterbi(&mut []).is_err());
        ctx.set_num_items(1).unwrap();
        assert!(ctx.alpha_score().is_err());
        assert!(ctx.exp_transition().is_err());
        assert!(ctx.state_score(1).is_none());
        assert!(ctx.score(&[-1]).is_err());
        assert!(ctx.viterbi(&mut []).is_err());
        let mut ctx = Crf1dContext::new(CTXF_MARGINALS, 2, 0).unwrap();
        assert!(ctx.alpha_score().is_err());
        ctx.set_num_items(1).unwrap();
        assert!(ctx.marginal_path(&[3], 0, 1).is_err());
        assert!(ctx.marginal_point(2, 0).is_err());
    }
}
