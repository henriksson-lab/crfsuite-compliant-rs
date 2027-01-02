use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::time::Instant;

use crfsuite_compliant_rs::crf1d::tag::Crf1dTagger;
use crfsuite_compliant_rs::model::ModelReader;
use crfsuite_compliant_rs::types::{Attribute, Instance, Item};

use crate::iwa::{atof, IwaReader, TokenType};

pub struct TagArgs {
    pub model_path: String,
    pub test: bool,
    pub reference: bool,
    pub probability: bool,
    pub marginal: bool,
    pub marginal_all: bool,
    pub quiet: bool,
    pub input_file: Option<String>,
}

pub fn run_tag(args: TagArgs) -> Result<(), Box<dyn std::error::Error>> {
    let mut fpo = io::BufWriter::new(io::stdout());

    let model_data = std::fs::read(&args.model_path).unwrap_or_else(|_| std::process::exit(3));
    let model = ModelReader::open(&model_data).unwrap_or_else(|| std::process::exit(3));
    let mut tagger = Crf1dTagger::new(&model)?;

    let num_labels = model.num_labels() as i32;

    let mut eval_correct = vec![0u64; num_labels as usize];
    let mut eval_model = vec![0u64; num_labels as usize];
    let mut eval_obs = vec![0u64; num_labels as usize];
    let mut item_correct = 0u64;
    let mut item_total = 0u64;
    let mut inst_correct_count = 0u64;
    let mut inst_total = 0u64;

    let input: Box<dyn BufRead> = match &args.input_file {
        Some(path) if path == "-" => Box::new(BufReader::new(io::stdin())),
        Some(path) => {
            let file = File::open(path).map_err(|_| {
                format!("failed to open the stream for the input data,\n  {}", path)
            })?;
            Box::new(BufReader::new(file))
        }
        None => Box::new(BufReader::new(io::stdin())),
    };

    let start = Instant::now();
    let mut num_instances = 0u64;

    let mut iwa = IwaReader::new(input);
    let mut inst = Instance::new();
    let mut current_item = Item {
        contents: Vec::new(),
    };
    let mut ref_labels: Vec<i32> = Vec::new();
    let mut output_labels: Vec<i32> = Vec::new();
    let mut current_label: i32 = -1;
    let mut is_first_field = true;

    loop {
        let token = iwa.read()?;
        match token.token_type {
            TokenType::Boi => {
                current_label = -1;
                is_first_field = true;
                current_item.contents.clear();
            }
            TokenType::Item => {
                if is_first_field {
                    is_first_field = false;
                    current_label = model.to_lid(&token.attr).unwrap_or(num_labels);
                } else {
                    let aid = model.to_aid(&token.attr).unwrap_or(-1);
                    if aid >= 0 {
                        let value = if token.value.is_empty() {
                            1.0
                        } else {
                            atof(&token.value)
                        };
                        current_item.contents.push(Attribute { aid, value });
                    }
                }
            }
            TokenType::Eoi => {
                ref_labels.push(current_label);
                inst.items.push(Item {
                    contents: std::mem::take(&mut current_item.contents),
                });
                inst.labels.push(current_label);
            }
            TokenType::None | TokenType::Eof => {
                if !inst.items.is_empty() {
                    let n = inst.num_items();
                    num_instances += 1;

                    tagger.set(&inst)?;
                    let score = tagger.viterbi_into(&mut output_labels)?;

                    if !args.quiet {
                        if args.probability {
                            let lognorm = tagger.lognorm()?;
                            writeln!(fpo, "@score\t{:.6}\t{:.6}", score, lognorm)?;
                            writeln!(fpo, "@probability\t{:.6}", (score - lognorm).exp())?;
                        }

                        for t in 0..n {
                            if args.reference && t < ref_labels.len() {
                                let ref_label = model.to_label(ref_labels[t]).unwrap_or("(null)");
                                write!(fpo, "{}\t", ref_label)?;
                            }

                            let pred_label = model.to_label(output_labels[t]).unwrap_or("?");
                            write!(fpo, "{}", pred_label)?;

                            if args.marginal {
                                let prob = tagger.marginal_point(output_labels[t], t as i32)?;
                                write!(fpo, ":{:.6}", prob)?;
                            }

                            if args.marginal_all {
                                for l in 0..num_labels {
                                    let prob = tagger.marginal_point(l, t as i32)?;
                                    let lname = model.to_label(l).unwrap_or("?");
                                    write!(fpo, "\t{}:{:.6}", lname, prob)?;
                                }
                            }

                            writeln!(fpo)?;
                        }
                        writeln!(fpo)?;
                    }

                    if args.test && ref_labels.len() == n {
                        let mut all_correct = true;
                        let mut invalid_label = false;
                        for t in 0..n {
                            let pred = output_labels[t];
                            let gold = ref_labels[t];
                            if pred >= num_labels || gold >= num_labels {
                                invalid_label = true;
                                break;
                            }
                            if pred >= 0 && (pred as usize) < eval_model.len() {
                                eval_model[pred as usize] += 1;
                            }
                            if gold >= 0 && (gold as usize) < eval_obs.len() {
                                eval_obs[gold as usize] += 1;
                            }
                            item_total += 1;
                            if pred == gold {
                                item_correct += 1;
                                if pred >= 0 && (pred as usize) < eval_correct.len() {
                                    eval_correct[pred as usize] += 1;
                                }
                            } else {
                                all_correct = false;
                            }
                        }
                        if !invalid_label {
                            inst_total += 1;
                            if all_correct {
                                inst_correct_count += 1;
                            }
                        }
                    }

                    inst.items.clear();
                    inst.labels.clear();
                    ref_labels.clear();
                }

                if token.token_type == TokenType::Eof {
                    break;
                }
            }
        }
    }

    if args.test {
        writeln!(
            fpo,
            "Performance by label (#match, #model, #ref) (precision, recall, F1):"
        )?;
        let mut macro_p = 0.0f64;
        let mut macro_r = 0.0f64;
        let mut macro_f = 0.0f64;

        for l in 0..num_labels as usize {
            let lname = model.to_label(l as i32).unwrap_or("?");
            let c = eval_correct[l] as f64;
            let m = eval_model[l] as f64;
            let o = eval_obs[l] as f64;
            let p = if m > 0.0 { c / m } else { 0.0 };
            let r = if o > 0.0 { c / o } else { 0.0 };
            let f = if p + r > 0.0 {
                2.0 * p * r / (p + r)
            } else {
                0.0
            };
            macro_p += p;
            macro_r += r;
            macro_f += f;

            if eval_obs[l] == 0 {
                writeln!(
                    fpo,
                    "    {}: ({}, {}, {}) (******, ******, ******)",
                    lname, eval_correct[l], eval_model[l], eval_obs[l]
                )?;
            } else {
                writeln!(
                    fpo,
                    "    {}: ({}, {}, {}) ({:.4}, {:.4}, {:.4})",
                    lname, eval_correct[l], eval_model[l], eval_obs[l], p, r, f
                )?;
            }
        }

        let nl = num_labels as f64;
        writeln!(
            fpo,
            "Macro-average precision, recall, F1: ({:.6}, {:.6}, {:.6})",
            macro_p / nl,
            macro_r / nl,
            macro_f / nl
        )?;
        let item_acc = if item_total > 0 {
            item_correct as f64 / item_total as f64
        } else {
            0.0
        };
        writeln!(
            fpo,
            "Item accuracy: {} / {} ({:.4})",
            item_correct, item_total, item_acc
        )?;
        let inst_acc = if inst_total > 0 {
            inst_correct_count as f64 / inst_total as f64
        } else {
            0.0
        };
        writeln!(
            fpo,
            "Instance accuracy: {} / {} ({:.4})",
            inst_correct_count, inst_total, inst_acc
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        writeln!(
            fpo,
            "Elapsed time: {:.6} [sec] ({:.1} [instance/sec])",
            elapsed,
            num_instances as f64 / elapsed
        )?;
    }

    fpo.flush()?;
    Ok(())
}
