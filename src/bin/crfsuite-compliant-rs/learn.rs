use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::{cell::Cell, rc::Rc};

use crfsuite_compliant_rs::rng::TrainerRng;
use crfsuite_compliant_rs::train;

use crate::cli_meta::DEFAULT_MODEL_TYPE;
use crate::learn_data::load_training_data;
use crate::learn_params::{
    is_known_algorithm, log_help_params, normalize_algorithm, validate_params,
};
use crate::learn_train::{train_once, TrainOnce};

#[allow(dead_code)]
pub struct LearnArgs {
    pub model_type: String,
    pub algorithm: String,
    pub model_path: String,
    pub log_to_file: bool,
    pub logbase: String,
    pub param_strings: Vec<String>,
    pub params: Vec<(String, String)>,
    pub split: i32,
    pub holdout: i32,
    pub cross_validate: bool,
    pub seed: u64,
    pub help_params: bool,
    pub input_files: Vec<String>,
}

pub fn run_learn(args: LearnArgs) -> Result<(), Box<dyn std::error::Error>> {
    if args.model_type != DEFAULT_MODEL_TYPE {
        return Err(format!("Unknown graphical model: {}", args.model_type).into());
    }

    let algorithm = normalize_algorithm(&args.algorithm);
    if !is_known_algorithm(algorithm) {
        return Err(format!("Unknown algorithm: {}", args.algorithm).into());
    }

    let output = (!args.model_path.is_empty() && !args.help_params && !args.cross_validate)
        .then(|| Path::new(&args.model_path));
    if let Some(path) = output {
        check_destination(path, &args.input_files)?;
    }
    let error = Rc::new(Cell::new(None));
    let mut log = create_logger(&args, algorithm, output, error.clone())?;
    if args.help_params {
        log_help_params(algorithm, &mut log);
        return error.take().map_or(Ok(()), |e| Err(e.into()));
    }
    validate_params(algorithm, &args.params)?;

    let mut rng = TrainerRng::seeded(args.seed);
    let data = load_training_data(&args.input_files, args.split, &mut rng)?;

    if data.instances.is_empty() {
        return Err("empty training set".into());
    }

    if args.cross_validate {
        for holdout in 0..data.groups {
            (log)(&format!(
                "===== Cross validation ({}/{}) =====\n",
                holdout + 1,
                data.groups
            ));
            train_once(
                TrainOnce {
                    algorithm,
                    params: &args.params,
                    instances: &data.instances,
                    holdout,
                    num_labels: data.num_labels,
                    num_attrs: data.num_attrs,
                    label_strings: &data.label_strings,
                    attr_strings: &data.attr_strings,
                    model_path: "",
                },
                &mut log,
                &mut rng,
            )?;
            (log)("\n");
        }
    } else {
        train_once(
            TrainOnce {
                algorithm,
                params: &args.params,
                instances: &data.instances,
                holdout: args.holdout,
                num_labels: data.num_labels,
                num_attrs: data.num_attrs,
                label_strings: &data.label_strings,
                attr_strings: &data.attr_strings,
                model_path: &args.model_path,
            },
            &mut log,
            &mut rng,
        )?;
    }

    error.take().map_or(Ok(()), |e| Err(e.into()))
}

fn create_logger(
    args: &LearnArgs,
    algorithm: &str,
    output: Option<&Path>,
    error: Rc<Cell<Option<io::Error>>>,
) -> Result<train::LogFn, Box<dyn std::error::Error>> {
    let mut writer: Box<dyn Write> = if args.log_to_file {
        let mut path = format!("{}_{}", args.logbase, algorithm);
        for param in &args.param_strings {
            path.push('_');
            path.push_str(param);
        }
        let path = Path::new(&path);
        check_destination(path, &args.input_files)?;
        if let Some(model) = output {
            if normalized(model)? == normalized(path)?
                || (model.try_exists()?
                    && path.try_exists()?
                    && same_file::is_same_file(model, path)?)
            {
                return Err("Log and model paths must differ".into());
            }
        }
        Box::new(io::BufWriter::new(File::create(path)?))
    } else {
        Box::new(io::stdout())
    };
    let mut failed = false;
    Ok(Box::new(move |msg| {
        if !failed {
            if let Err(e) = writer
                .write_all(msg.as_bytes())
                .and_then(|_| writer.flush())
            {
                failed = true;
                error.set(Some(e));
            }
        }
    }))
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}
fn normalized(path: &Path) -> io::Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("Expected an output file"))?;
    Ok(parent(path).canonicalize()?.join(name))
}

fn check_destination(path: &Path, inputs: &[String]) -> io::Result<()> {
    let meta = match path.symlink_metadata() {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if !meta.is_file() || meta.permissions().readonly() {
        return Err(io::Error::other(format!(
            "Expected writable regular file: {path:?}"
        )));
    }
    for source in inputs.iter().filter(|f| *f != "-") {
        if same_file::is_same_file(path, source)? {
            return Err(io::Error::other(format!(
                "Output {path:?} aliases input {source:?}"
            )));
        }
    }
    Ok(())
}

pub(super) fn save_model_file(destination: &str, bytes: &[u8]) -> io::Result<()> {
    let path = Path::new(destination);
    check_destination(path, &[])?;
    let mut file = tempfile::NamedTempFile::new_in(parent(path))?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn model_and_inputs_must_be_distinct() -> io::Result<()> {
        let d = tempfile::tempdir()?;
        let source = d.path().join("input");
        let alias = d.path().join("alias");
        std::fs::write(&source, b"data")?;
        std::fs::hard_link(&source, &alias)?;
        assert!(check_destination(&alias, &[source.to_string_lossy().to_string()]).is_err());
        let target = d.path().join("model");
        std::fs::write(&target, b"previous")?;
        save_model_file(target.to_str().unwrap(), b"new")?;
        assert_eq!(std::fs::read(target)?, b"new");
        Ok(())
    }
}
