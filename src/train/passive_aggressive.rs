//! Passive-Aggressive training (PA, PA-I, PA-II variants).

use crate::crf1d::encode::Crf1dEncoder;
use crate::rng::TrainerRng;
use crate::train::{HoldoutFn, LogFn};

#[derive(Clone, Copy)]
struct SparseDeltaEntry {
    idx: usize,
    value: f64,
    order: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn train_passive_aggressive(
    encoder: &mut Crf1dEncoder,
    instances: &[crate::types::Instance],
    pa_type: i32,
    c: f64,
    error_sensitive: bool,
    averaging: bool,
    max_iterations: i32,
    epsilon: f64,
    log: &mut LogFn,
    mut holdout: Option<&mut HoldoutFn<'_>>,
    rng: &mut TrainerRng,
) -> Result<Vec<f64>, &'static str> {
    use crate::train::nonnegative;
    encoder.validate_training(instances)?;
    if max_iterations <= 0
        || !(0..=2).contains(&pa_type)
        || (pa_type != 0 && c <= 0.)
        || !nonnegative(&[epsilon, c])
    {
        return Err("invalid passive_aggressive training parameters");
    }
    let k = encoder.num_features;
    let n = instances.len();
    let mut w = vec![0.0f64; k];
    let mut ws = vec![0.0f64; k];
    let mut wa = vec![0.0f64; k];
    let mut u = 1u64;

    let max_t = instances.iter().map(|i| i.num_items()).max().unwrap_or(0);
    let mut pred = vec![0i32; max_t];
    let mut delta_entries: Vec<SparseDeltaEntry> = Vec::with_capacity(1024);
    let mut active_deltas: Vec<SparseDeltaEntry> = Vec::with_capacity(1024);
    let mut transitions_dirty = true;
    let mut order: Vec<usize> = (0..n).collect();

    (log)("Passive Aggressive\n");
    (log)(&format!("type: {}\n", pa_type));
    (log)(&format!("c: {:.6}\n", c));
    (log)(&format!("error_sensitive: {}\n", error_sensitive as i32));
    (log)(&format!("averaging: {}\n", averaging as i32));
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
            let sv = encoder.viterbi_validated(&mut pred[..t_max]);
            let d = pred[..t_max]
                .iter()
                .zip(inst.labels.iter())
                .filter(|(p, g)| p != g)
                .count();

            if d > 0 {
                let d = d as f64;
                let sc = encoder.score_validated(&inst.labels);
                let cost = if error_sensitive {
                    (sv - sc) + d.sqrt()
                } else {
                    (sv - sc) + 1.0
                };

                delta_entries.clear();
                encoder.features_on_training_path(inst, &inst.labels, |fid, val| {
                    delta_entries.push(SparseDeltaEntry {
                        idx: fid as usize,
                        value: val,
                        order: delta_entries.len(),
                    });
                });
                encoder.features_on_training_path(inst, &pred[..t_max], |fid, val| {
                    delta_entries.push(SparseDeltaEntry {
                        idx: fid as usize,
                        value: -val,
                        order: delta_entries.len(),
                    });
                });

                delta_entries.sort_by_key(|entry| entry.idx);
                active_deltas.clear();
                for entry in &delta_entries {
                    if let Some(last) = active_deltas.last_mut() {
                        if last.idx == entry.idx {
                            last.value += entry.value;
                            continue;
                        }
                    }
                    active_deltas.push(*entry);
                }
                active_deltas.sort_by_key(|entry| entry.order);

                let norm2: f64 = active_deltas
                    .iter()
                    .map(|entry| entry.value * entry.value)
                    .sum();

                let tau = if norm2 == 0.0 {
                    0.0
                } else {
                    match pa_type {
                        1 => (cost / norm2).min(c),
                        2 => cost / (norm2 + 0.5 / c),
                        _ => cost / norm2,
                    }
                };

                let tw = tau * inst.weight;
                for entry in &active_deltas {
                    if entry.value != 0.0 {
                        w[entry.idx] += tw * entry.value;
                        ws[entry.idx] += tw * u as f64 * entry.value;
                    }
                }

                transitions_dirty = true;
                sum_loss += cost * inst.weight;
            }

            u += 1;
        }

        if averaging {
            let inv_u = 1.0 / u as f64;
            for i in 0..k {
                wa[i] = w[i] - inv_u * ws[i];
            }
        } else {
            wa.copy_from_slice(&w);
        }

        let feature_norm = w.iter().map(|value| value * value).sum::<f64>().sqrt();
        (log)(&format!("***** Iteration #{} *****\n", epoch));
        (log)(&format!("Loss: {:.6}\n", sum_loss));
        (log)(&format!("Feature norm: {:.6}\n", feature_norm));
        (log)("Seconds required for this iteration: 0.000\n");

        if let Some(eval) = holdout.as_deref_mut() {
            eval(encoder, &wa, log);
            transitions_dirty = true;
        }

        (log)("\n");

        if (sum_loss / n as f64) < epsilon {
            (log)("Terminated with the stopping criterion\n\n");
            break;
        }
    }

    (log)("Total seconds required for training: 0.000\n\n");

    crate::train::finish(wa)
}
