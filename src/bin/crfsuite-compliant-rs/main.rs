use std::io::Write;
mod cli_dump;
mod cli_meta;
mod iwa;
mod learn;
mod learn_data;
mod learn_params;
mod learn_train;
mod tag;

enum Commands {
    Learn {
        model_type: String,
        algorithm: String,
        model_path: String,
        log_to_file: bool,
        logbase: String,
        params: Vec<String>,
        split: String,
        holdout: Option<String>,
        cross_validate: bool,
        seed: String,
        help_params: bool,
        command_help: bool,
        files: Vec<String>,
    },
    Tag {
        model_path: String,
        test: bool,
        reference: bool,
        probability: bool,
        marginal: bool,
        marginal_all: bool,
        quiet: bool,
        command_help: bool,
        file: Option<String>,
    },
    Dump {
        model: Option<String>,
    },
    External(Vec<String>),
}

fn main() {
    let args: Vec<String> = std::env::args_os()
        .map(|arg| {
            arg.into_string()
                .unwrap_or_else(|_| return_error("Arguments must be valid UTF-8".into()))
        })
        .collect();
    let program = args
        .first()
        .cloned()
        .unwrap_or_else(|| cli_meta::APP_NAME.to_string());

    let command = parse_cli(&program, &args);

    let result = match command {
        None => Err(cli_meta::NO_COMMAND_ERROR.into()),
        Some(Commands::Learn {
            model_type,
            algorithm,
            model_path,
            log_to_file,
            logbase,
            params,
            split,
            holdout,
            cross_validate,
            seed,
            help_params,
            command_help,
            files,
        }) => {
            if command_help {
                if model_type != cli_meta::DEFAULT_MODEL_TYPE {
                    return_error(format!("Unknown graphical model: {model_type}"));
                }
                let normalized = learn_params::normalize_algorithm(&algorithm);
                if !learn_params::is_known_algorithm(normalized) {
                    return_error(format!("Unknown algorithm: {algorithm}"));
                }
                write_help(&cli_meta::learn_help(&program));
                std::process::exit(0);
            }

            let parsed_params: Vec<(String, String)> = params
                .iter()
                .filter_map(|p| {
                    let mut parts = p.splitn(2, '=');
                    let name = parts.next()?.to_string();
                    let value = parts.next().unwrap_or("").to_string();
                    Some((name, value))
                })
                .collect();

            learn::run_learn(learn::LearnArgs {
                model_type,
                algorithm,
                model_path,
                log_to_file,
                logbase,
                param_strings: params,
                params: parsed_params,
                split: iwa::atoi(&split),
                holdout: holdout
                    .as_deref()
                    .map(|value| iwa::atoi(value).saturating_sub(1))
                    .unwrap_or(-1),
                cross_validate,
                seed: parse_seed(&seed),
                help_params,
                input_files: files,
            })
        }
        Some(Commands::Tag {
            model_path,
            test,
            reference,
            probability,
            marginal,
            marginal_all,
            quiet,
            command_help,
            file,
        }) => {
            if command_help {
                write_help(&cli_meta::tag_help(&program));
                std::process::exit(0);
            }
            tag::run_tag(tag::TagArgs {
                model_path,
                test,
                reference,
                probability,
                marginal,
                marginal_all,
                quiet,
                input_file: file,
            })
        }
        Some(Commands::Dump { model }) => {
            cli_dump::run_dump(cli_dump::DumpArgs { model_path: model })
        }
        Some(Commands::External(args)) => {
            Err(format!("Unrecognized command ({}) specified.", args[0]).into())
        }
    };

    if let Err(e) = result {
        let _ = writeln!(std::io::stderr().lock(), "ERROR: {}", e);
        std::process::exit(1);
    }
}

fn parse_cli(program: &str, args: &[String]) -> Option<Commands> {
    let first = args.get(1)?;

    if first == "-h" || first == "--help" {
        write_help(&cli_meta::top_level_help(program));
        std::process::exit(0);
    }

    if first.starts_with('-') {
        let _ = writeln!(std::io::stderr().lock(), "Unrecognized option {first}");
        std::process::exit(1);
    }

    Some(match first.as_str() {
        "learn" => parse_learn(args),
        "tag" => parse_tag(args),
        "dump" => parse_dump(program, args),
        _ => Commands::External(vec![first.clone()]),
    })
}

fn parse_learn(args: &[String]) -> Commands {
    let mut model_type = cli_meta::DEFAULT_MODEL_TYPE.to_string();
    let mut algorithm = cli_meta::DEFAULT_LEARN_ALGORITHM.to_string();
    let mut model_path = String::new();
    let mut log_to_file = false;
    let mut logbase = cli_meta::DEFAULT_LOGBASE.to_string();
    let mut params = Vec::new();
    let mut split = "0".to_string();
    let mut holdout = None;
    let mut cross_validate = false;
    let mut seed = crfsuite_compliant_rs::rng::DEFAULT_SEED.to_string();
    let mut help_params = false;
    let mut command_help = false;
    let mut files = Vec::new();
    let mut i = 2;

    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            files.extend(args[i + 1..].iter().cloned());
            break;
        }
        if !is_option_operand(arg) {
            files.extend(args[i..].iter().cloned());
            break;
        }
        if let Some((name, value)) = split_long_option(arg) {
            match name {
                "type" => model_type = long_value(name, value, args, &mut i),
                "algorithm" => algorithm = long_value(name, value, args, &mut i),
                "model" => model_path = long_value(name, value, args, &mut i),
                "log-to-file" => reject_long_value(name, value, &mut log_to_file),
                "logbase" => logbase = long_value(name, value, args, &mut i),
                "set" => params.push(long_value(name, value, args, &mut i)),
                "split" => split = long_value(name, value, args, &mut i),
                "holdout" => holdout = Some(long_value(name, value, args, &mut i)),
                "cross-validate" => reject_long_value(name, value, &mut cross_validate),
                "seed" => seed = long_value(name, value, args, &mut i),
                "help" => reject_long_value(name, value, &mut command_help),
                cli_meta::HELP_PARAMS_LONG | cli_meta::HELP_PARAMS_ALIAS => {
                    reject_long_value(name, value, &mut help_params)
                }
                _ => unrecognized_option(arg),
            }
            i += 1;
            continue;
        }

        let mut chars = arg[1..].char_indices().peekable();
        while let Some((offset, ch)) = chars.next() {
            match ch {
                't' => {
                    model_type = short_value(arg, offset, args, &mut i);
                    break;
                }
                'a' => {
                    algorithm = short_value(arg, offset, args, &mut i);
                    break;
                }
                'm' => {
                    model_path = short_value(arg, offset, args, &mut i);
                    break;
                }
                'l' => log_to_file = true,
                'L' => {
                    logbase = short_value(arg, offset, args, &mut i);
                    break;
                }
                'p' => {
                    params.push(short_value(arg, offset, args, &mut i));
                    break;
                }
                'g' => {
                    split = short_value(arg, offset, args, &mut i);
                    break;
                }
                'e' => {
                    holdout = Some(short_value(arg, offset, args, &mut i));
                    break;
                }
                'x' => cross_validate = true,
                'h' => command_help = true,
                'H' => help_params = true,
                _ => unrecognized_option(&format!("-{ch}")),
            }
            if chars.peek().is_none() {
                break;
            }
        }
        i += 1;
    }

    Commands::Learn {
        model_type,
        algorithm,
        model_path,
        log_to_file,
        logbase,
        params,
        split,
        holdout,
        cross_validate,
        seed,
        help_params,
        command_help,
        files,
    }
}

fn parse_tag(args: &[String]) -> Commands {
    let mut model_path = String::new();
    let mut test = false;
    let mut reference = false;
    let mut probability = false;
    let mut marginal = false;
    let mut marginal_all = false;
    let mut quiet = false;
    let mut command_help = false;
    let mut file = None;
    let mut i = 2;

    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            file = args.get(i + 1).cloned();
            break;
        }
        if !is_option_operand(arg) {
            file = Some(arg.clone());
            break;
        }
        if let Some((name, value)) = split_long_option(arg) {
            match name {
                "model" => model_path = long_value(name, value, args, &mut i),
                "test" => reject_long_value(name, value, &mut test),
                "reference" => reject_long_value(name, value, &mut reference),
                "probability" => reject_long_value(name, value, &mut probability),
                "marginal" => reject_long_value(name, value, &mut marginal),
                "marginal-all" => reject_long_value(name, value, &mut marginal_all),
                "quiet" => reject_long_value(name, value, &mut quiet),
                "help" => reject_long_value(name, value, &mut command_help),
                _ => unrecognized_option(arg),
            }
            i += 1;
            continue;
        }

        for (offset, ch) in arg[1..].char_indices() {
            match ch {
                'm' => {
                    model_path = short_value(arg, offset, args, &mut i);
                    break;
                }
                't' => test = true,
                'r' => reference = true,
                'p' => probability = true,
                'i' => marginal = true,
                'l' => marginal_all = true,
                'q' => quiet = true,
                'h' => command_help = true,
                _ => unrecognized_option(&format!("-{ch}")),
            }
        }
        i += 1;
    }

    Commands::Tag {
        model_path,
        test,
        reference,
        probability,
        marginal,
        marginal_all,
        quiet,
        command_help,
        file,
    }
}

fn parse_dump(program: &str, args: &[String]) -> Commands {
    let mut command_help = false;
    let mut i = 2;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            if command_help {
                write_help(&cli_meta::dump_help(program));
                std::process::exit(0);
            }
            return Commands::Dump {
                model: args.get(i + 1).cloned(),
            };
        }
        if !is_option_operand(arg) {
            if command_help {
                write_help(&cli_meta::dump_help(program));
                std::process::exit(0);
            }
            return Commands::Dump {
                model: Some(arg.clone()),
            };
        }
        match arg.as_str() {
            "-h" | "--help" => command_help = true,
            _ => unrecognized_option(arg),
        }
        i += 1;
    }
    if command_help {
        write_help(&cli_meta::dump_help(program));
        std::process::exit(0);
    }
    Commands::Dump { model: None }
}

fn is_option_operand(arg: &str) -> bool {
    arg.len() > 1 && arg.starts_with('-')
}

fn split_long_option(arg: &str) -> Option<(&str, Option<&str>)> {
    let long = arg.strip_prefix("--")?;
    let (name, value) = long
        .split_once('=')
        .map_or((long, None), |(n, v)| (n, Some(v)));
    Some((name, value))
}

fn long_value(name: &str, value: Option<&str>, args: &[String], index: &mut usize) -> String {
    if let Some(value) = value {
        return value.to_string();
    }
    *index += 1;
    args.get(*index)
        .cloned()
        .unwrap_or_else(|| missing_option_value(&format!("--{name}")))
}

fn short_value(arg: &str, offset: usize, args: &[String], index: &mut usize) -> String {
    let value_start = offset + 2;
    if value_start < arg.len() {
        return arg[value_start..].to_string();
    }
    *index += 1;
    args.get(*index)
        .cloned()
        .unwrap_or_else(|| missing_option_value(&format!("-{}", &arg[offset + 1..offset + 2])))
}

fn reject_long_value(name: &str, value: Option<&str>, flag: &mut bool) {
    if value.is_some() {
        unrecognized_option(&format!("--{name}"));
    }
    *flag = true;
}

fn missing_option_value(option: &str) -> ! {
    let _ = writeln!(
        std::io::stderr().lock(),
        "Option {option} requires an argument"
    );
    std::process::exit(1);
}

fn unrecognized_option(option: &str) -> ! {
    let _ = writeln!(std::io::stderr().lock(), "Unrecognized option {option}");
    std::process::exit(1);
}

fn parse_seed(value: &str) -> u64 {
    value.parse::<u64>().unwrap_or_else(|_| {
        let _ = writeln!(std::io::stderr().lock(), "Invalid seed: {value}");
        std::process::exit(1);
    })
}

fn return_error(message: String) -> ! {
    let _ = writeln!(std::io::stderr().lock(), "ERROR: {message}");
    std::process::exit(1);
}

fn write_help(help: &str) {
    let mut stdout = std::io::stdout().lock();
    if let Err(e) = stdout
        .write_all(help.as_bytes())
        .and_then(|_| stdout.flush())
    {
        return_error(e.to_string());
    }
}
