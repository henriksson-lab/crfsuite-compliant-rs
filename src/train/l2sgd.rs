//! L2-regularized stochastic gradient descent.

use std::fmt::Write;

use crate::crf1d::encode::{Crf1dEncoder, EncodedBatch};
use crate::rng::TrainerRng;
use crate::train::{HoldoutFn, LogFn};
use crate::types::Instance;

pub struct L2SgdOptions {
    pub c2: f64,
    pub max_iterations: i32,
    pub period: i32,
    pub delta: f64,
    pub calibration_eta: f64,
    pub calibration_rate: f64,
    pub calibration_samples: i32,
    pub calibration_candidates: i32,
    pub calibration_max_trials: i32,
}

pub fn train_l2sgd(
    encoder: &mut Crf1dEncoder,
    instances: &[Instance],
    options: &L2SgdOptions,
    log: &mut LogFn,
    holdout: Option<&mut HoldoutFn<'_>>,
    rng: &mut TrainerRng,
) -> Result<Vec<f64>, &'static str> {
    use crate::train::nonnegative;
    encoder.validate_training(instances)?;
    if options.max_iterations <= 0
        || options.period <= 0
        || options.c2 <= 0.
        || options.calibration_eta <= 0.
        || options.calibration_rate <= 1.
        || options.calibration_samples <= 0
        || options.calibration_candidates <= 0
        || options.calibration_max_trials <= 0
        || !nonnegative(&[
            options.c2,
            options.delta,
            options.calibration_eta,
            options.calibration_rate,
        ])
    {
        return Err("invalid l2sgd training parameters");
    }
    let k = encoder.num_features;
    let n = instances.len();
    let lambda = 2.0 * options.c2 / n as f64;
    let mut w = vec![0.0f64; k];
    let mut perm: Vec<usize> = (0..n).collect();
    let encoded_instances = encoder.encode_batch_validated(instances)?;

    (log)("Stochastic Gradient Descent (SGD)\n");
    (log)(&format!("c2: {:.6}\n", options.c2));
    (log)(&format!("max_iterations: {}\n", options.max_iterations));
    (log)(&format!("period: {}\n", options.period));
    (log)(&format!("delta: {:.6}\n\n", options.delta));

    let t0 = l2sgd_calibration(
        encoder,
        &encoded_instances,
        &mut perm,
        &mut w,
        lambda,
        options,
        log,
        rng,
    );
    if !t0.is_finite() || t0 <= 0.0 {
        return Err("invalid calibrated step size");
    }
    let loss = l2sgd_epochs(
        encoder,
        &encoded_instances,
        &mut perm,
        &mut w,
        n,
        t0,
        lambda,
        options.max_iterations,
        options.period,
        options.delta,
        log,
        holdout,
        rng,
    );

    if !loss.is_finite() || loss == f64::MAX {
        return Err("SGD produced no finite solution");
    }
    (log)(&format!("Loss: {}\n", format_c_loss(loss)));
    (log)("Total seconds required for training: 0.000\n\n");

    crate::train::finish(w)
}

#[allow(clippy::too_many_arguments)]
fn l2sgd_epochs(
    encoder: &mut Crf1dEncoder,
    instances: &EncodedBatch,
    perm: &mut [usize],
    w: &mut [f64],
    n: usize,
    t0: f64,
    lambda: f64,
    num_epochs: i32,
    period: i32,
    epsilon: f64,
    log: &mut LogFn,
    mut holdout: Option<&mut HoldoutFn<'_>>,
    rng: &mut TrainerRng,
) -> f64 {
    let k = encoder.num_features;
    let mut t = 0.0f64;
    let mut decay = 1.0f64;
    let mut best_sum_loss = f64::MAX;
    let mut best_w = Vec::new();
    let period = period.max(1).min(num_epochs) as usize;
    let mut pf = vec![0.0f64; period];
    let mut stopped = false;

    w.fill(0.0);

    for epoch in 1..=num_epochs {
        (log)(&format!("***** Epoch #{} *****\n", epoch));
        rng.shuffle(perm);

        let mut sum_loss = 0.0f64;
        for &idx in perm.iter().take(n) {
            let eta = 1.0 / (lambda * (t0 + t));
            decay *= 1.0 - eta * lambda;
            let gain = eta / decay;
            let loss = encoder.objective_and_gradients_online_encoded_flat_validated(
                instances, idx, w, decay, gain,
            );
            sum_loss += loss;
            t += 1.0;
        }

        for value in w.iter_mut() {
            *value *= decay;
        }
        decay = 1.0;

        let norm2 = w.iter().map(|value| value * value).sum::<f64>();
        sum_loss += 0.5 * lambda * norm2 * n as f64;

        if sum_loss.is_finite() && sum_loss < best_sum_loss {
            best_sum_loss = sum_loss;
            if best_w.is_empty() {
                best_w.resize(k, 0.0);
            }
            best_w.copy_from_slice(w);
        }

        let improvement = if period < epoch as usize {
            (pf[(epoch as usize - 1) % period] - sum_loss) / sum_loss
        } else {
            epsilon
        };
        pf[(epoch as usize - 1) % period] = sum_loss;

        let eta = 1.0 / (lambda * (t0 + t - 1.0));
        let mut message = String::with_capacity(192);
        message.push_str("Loss: ");
        push_c_loss(&mut message, sum_loss);
        message.push('\n');
        if period < epoch as usize {
            message.push_str("Improvement ratio: ");
            push_c_loss(&mut message, improvement);
            message.push('\n');
        }
        message.push_str("Feature L2-norm: ");
        push_c_loss(&mut message, norm2.sqrt());
        message.push_str("\nLearning rate (eta): ");
        push_c_loss(&mut message, eta);
        let _ = write!(
            message,
            "\nTotal number of feature updates: {:.0}\nSeconds required for this iteration: 0.000\n",
            t
        );
        (log)(&message);
        if let Some(eval) = holdout.as_deref_mut() {
            eval(encoder, w, log);
        }
        (log)("\n");

        if improvement < epsilon {
            stopped = true;
            break;
        }
    }

    if stopped {
        (log)("SGD terminated with the stopping criteria\n");
    } else {
        (log)("SGD terminated with the maximum number of iterations\n");
    }
    if best_sum_loss < f64::MAX {
        w.copy_from_slice(&best_w);
    }

    best_sum_loss
}

fn l2sgd_calibration_epoch(
    encoder: &mut Crf1dEncoder,
    instances: &EncodedBatch,
    perm: &[usize],
    w: &mut [f64],
    n: usize,
    t0: f64,
    lambda: f64,
) -> f64 {
    let mut t = 0.0f64;
    let mut decay = 1.0f64;
    let mut sum_loss = 0.0f64;

    w.fill(0.0);

    for &idx in perm.iter().take(n) {
        let eta = 1.0 / (lambda * (t0 + t));
        decay *= 1.0 - eta * lambda;
        let gain = eta / decay;
        let loss = encoder
            .objective_and_gradients_online_encoded_flat_validated(instances, idx, w, decay, gain);
        sum_loss += loss;
        t += 1.0;
    }

    for value in w.iter_mut() {
        *value *= decay;
    }

    let norm2 = w.iter().map(|value| value * value).sum::<f64>();
    sum_loss + 0.5 * lambda * norm2 * n as f64
}

#[allow(clippy::too_many_arguments)]
fn l2sgd_calibration(
    encoder: &mut Crf1dEncoder,
    instances: &EncodedBatch,
    perm: &mut [usize],
    w: &mut [f64],
    lambda: f64,
    options: &L2SgdOptions,
    log: &mut LogFn,
    rng: &mut TrainerRng,
) -> f64 {
    let mut dec = false;
    let mut trials = 1;
    let mut num = options.calibration_candidates;
    let mut eta = options.calibration_eta;
    let mut best_eta = options.calibration_eta;
    let mut best_loss = f64::MAX;
    let init_eta = options.calibration_eta;
    let rate = options.calibration_rate;
    let samples = instances
        .len()
        .min(options.calibration_samples.max(0) as usize);

    (log)("Calibrating the learning rate (eta)\n");
    (log)(&format!("calibration.eta: {:.6}\n", eta));
    (log)(&format!("calibration.rate: {:.6}\n", rate));
    (log)(&format!("calibration.samples: {}\n", samples));
    (log)(&format!(
        "calibration.candidates: {}\n",
        options.calibration_candidates
    ));
    (log)(&format!(
        "calibration.max_trials: {}\n",
        options.calibration_max_trials
    ));

    rng.shuffle(perm);
    w.fill(0.0);

    let mut init_loss = 0.0;
    for &idx in perm.iter().take(samples) {
        init_loss += encoder
            .objective_and_gradients_online_encoded_flat_validated(instances, idx, w, 1.0, 0.0);
    }
    (log)(&format!("Initial loss: {:.6}\n", init_loss));

    while num > 0 || !dec {
        (log)(&format!("Trial #{} (eta = {:.6}): ", trials, eta));
        let loss = l2sgd_calibration_epoch(
            encoder,
            instances,
            perm,
            w,
            samples,
            1.0 / (lambda * eta),
            lambda,
        );

        let ok = loss.is_finite() && loss < init_loss;
        if ok {
            (log)(&format!("{}\n", format_c_loss(loss)));
            num -= 1;
        } else {
            (log)(&format!("{} (worse)\n", format_c_loss(loss)));
        }

        if loss.is_finite() && loss < best_loss {
            best_loss = loss;
            best_eta = eta;
        }

        if !dec {
            if ok && 0 < num {
                eta *= rate;
            } else {
                dec = true;
                num = options.calibration_candidates;
                eta = init_eta / rate;
            }
        } else {
            eta /= rate;
        }

        trials += 1;
        if options.calibration_max_trials <= trials {
            break;
        }
    }

    (log)(&format!("Best learning rate (eta): {:.6}\n", best_eta));
    (log)("Seconds required: 0.000\n\n");

    1.0 / (lambda * best_eta)
}

fn format_c_loss(value: f64) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else if value == f64::NEG_INFINITY {
        "-inf".to_string()
    } else if value == f64::INFINITY {
        "inf".to_string()
    } else {
        format!("{value:.6}")
    }
}

fn push_c_loss(output: &mut String, value: f64) {
    if value.is_nan() {
        output.push_str("nan");
    } else if value == f64::NEG_INFINITY {
        output.push_str("-inf");
    } else if value == f64::INFINITY {
        output.push_str("inf");
    } else {
        let _ = write!(output, "{value:.6}");
    }
}
