//! Dataset wrapper with permutation array for shuffling and train/test splits.

use crate::rng::TrainerRng;
use crate::types::Instance;

pub struct Dataset<'a> {
    pub data: &'a [Instance],
    pub perm: Vec<usize>,
    rng: TrainerRng,
}

impl<'a> Dataset<'a> {
    /// Create training set: all instances whose group != holdout.
    pub fn init_trainset(data: &'a [Instance], holdout: i32) -> Self {
        let perm: Vec<usize> = data
            .iter()
            .enumerate()
            .filter(|(_, inst)| holdout < 0 || inst.group != holdout)
            .map(|(i, _)| i)
            .collect();
        Dataset {
            data,
            perm,
            rng: TrainerRng::default(),
        }
    }

    /// Create test set: all instances whose group == holdout.
    pub fn init_testset(data: &'a [Instance], holdout: i32) -> Self {
        let perm: Vec<usize> = data
            .iter()
            .enumerate()
            .filter(|(_, inst)| inst.group == holdout)
            .map(|(i, _)| i)
            .collect();
        Dataset {
            data,
            perm,
            rng: TrainerRng::default(),
        }
    }

    pub fn num_instances(&self) -> usize {
        self.perm.len()
    }

    pub fn get(&self, i: usize) -> Option<&Instance> {
        self.data.get(*self.perm.get(i)?)
    }

    /// CRFsuite-style swap shuffle using a deterministic Rust RNG.
    pub fn shuffle(&mut self) {
        self.rng.shuffle(&mut self.perm);
    }
}
