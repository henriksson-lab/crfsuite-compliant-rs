pub mod arow;
pub mod averaged_perceptron;
pub mod l2sgd;
pub mod lbfgs;
pub mod passive_aggressive;

/// Logging callback type for training progress.
pub type LogFn = Box<dyn FnMut(&str)>;

/// Optional callback for per-epoch holdout evaluation.
pub type HoldoutFn<'a> =
    dyn FnMut(&mut crate::crf1d::encode::Crf1dEncoder, &[f64], &mut LogFn) + 'a;

/// Convenience: no-op logger.
pub fn noop_logger() -> LogFn {
    Box::new(|_| {})
}

/// Logger that prints to stdout.
pub fn stdout_logger() -> LogFn {
    Box::new(|msg| {
        use std::io::Write;
        let _ = std::io::stdout().lock().write_all(msg.as_bytes());
    })
}

fn nonnegative(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite() && *v >= 0.0)
}

fn finish(weights: Vec<f64>) -> Result<Vec<f64>, &'static str> {
    if weights.iter().all(|w| w.is_finite()) {
        Ok(weights)
    } else {
        Err("non-finite trained weights")
    }
}
