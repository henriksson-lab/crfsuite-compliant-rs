//! Deterministic Rust RNG wrapper for trainer dataset shuffling.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;

pub const DEFAULT_SEED: u64 = 0;

pub struct TrainerRng {
    inner: ChaCha12Rng,
}

impl TrainerRng {
    pub fn seeded(seed: u64) -> Self {
        Self {
            inner: ChaCha12Rng::seed_from_u64(seed),
        }
    }

    #[inline]
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        let n = values.len();
        for i in 0..n {
            let j = self.inner.gen_range(0..n);
            values.swap(i, j);
        }
    }
}

impl Default for TrainerRng {
    fn default() -> Self {
        Self::seeded(DEFAULT_SEED)
    }
}
