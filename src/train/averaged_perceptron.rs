//! Averaged Perceptron training.

use crate::crf1d::encode::Crf1dEncoder;
use crate::rng::TrainerRng;
use crate::train::{HoldoutFn, LogFn};

pub fn train_averaged_perceptron(
    encoder: &mut Crf1dEncoder,
    instances: &[crate::types::Instance],
    max_iterations: i32,
    epsilon: f64,
    log: &mut LogFn,
    mut holdout: Option<&mut HoldoutFn<'_>>,
    rng: &mut TrainerRng,
) -> Result<Vec<f64>, &'static str> {
    use crate::train::nonnegative;
    encoder.validate_training(instances)?;
    if max_iterations <= 0 || !nonnegative(&[epsilon]) {
        return Err("invalid averaged_perceptron training parameters");
    }
    let k = encoder.num_features;
    let n = instances.len();
    let mut w = vec![0.0f64; k];
    let mut ws = vec![0.0f64; k];
    let mut c = 1u64;
    let mut holdout_weights = holdout.as_ref().map(|_| vec![0.0f64; k]);

    let max_t = instances.iter().map(|i| i.num_items()).max().unwrap_or(0);
    let mut pred = vec![0i32; max_t];
    let mut transitions_dirty = true;
    let mut order: Vec<usize> = (0..n).collect();

    (log)("Averaged perceptron\n");
    (log)(&format!("max_iterations: {}\n", max_iterations));
    (log)(&format!("epsilon: {:.6}\n\n", epsilon));

    for epoch in 1..=max_iterations {
        rng.shuffle(&mut order);

        let mut sum_loss = 0.0f64;

        for &inst_idx in &order {
            let inst = &instances[inst_idx];
            if transitions_dirty {
                encoder.set_transitions_from_weights_validated(&w, 1.0);
                transitions_dirty = false;
            }
            encoder.set_training_instance_from_weights(inst, &w, 1.0);

            let t_max = inst.num_items();
            encoder.viterbi_validated(&mut pred[..t_max]);

            if pred[..t_max] != inst.labels[..] {
                let d = pred[..t_max]
                    .iter()
                    .zip(inst.labels.iter())
                    .filter(|(p, g)| p != g)
                    .count();

                let cf = c as f64;
                encoder.features_on_training_path(inst, &inst.labels, |fid, val| {
                    let v = inst.weight * val;
                    w[fid as usize] += v;
                    ws[fid as usize] += cf * v;
                });

                encoder.features_on_training_path(inst, &pred[..t_max], |fid, val| {
                    let v = inst.weight * val;
                    w[fid as usize] -= v;
                    ws[fid as usize] -= cf * v;
                });

                transitions_dirty = true;
                sum_loss += d as f64 / t_max as f64 * inst.weight;
            }

            c += 1;
        }

        let avg_loss = sum_loss / n as f64;
        let inv_c = 1.0 / c as f64;
        let feature_norm = if let Some(wa) = holdout_weights.as_deref_mut() {
            let mut norm2 = 0.0;
            for i in 0..k {
                let value = w[i] - inv_c * ws[i];
                wa[i] = value;
                norm2 += value * value;
            }
            norm2.sqrt()
        } else {
            w.iter()
                .zip(&ws)
                .map(|(&weight, &sum)| {
                    let value = weight - inv_c * sum;
                    value * value
                })
                .sum::<f64>()
                .sqrt()
        };
        (log)(&format!("***** Iteration #{} *****\n", epoch));
        (log)(&format!("Loss: {:.6}\n", sum_loss));
        (log)(&format!("Feature norm: {:.6}\n", feature_norm));
        (log)("Seconds required for this iteration: 0.000\n");

        if let Some(eval) = holdout.as_deref_mut() {
            let wa = holdout_weights
                .as_deref()
                .ok_or("missing holdout weights")?;
            eval(encoder, wa, log);
            transitions_dirty = true;
        }

        (log)("\n");

        if avg_loss < epsilon {
            (log)("Terminated with the stopping criterion\n\n");
            break;
        }
    }

    (log)("Total seconds required for training: 0.000\n\n");

    let inv_c = 1.0 / c as f64;
    for i in 0..k {
        ws[i] = w[i] - inv_c * ws[i];
    }

    crate::train::finish(ws)
}
