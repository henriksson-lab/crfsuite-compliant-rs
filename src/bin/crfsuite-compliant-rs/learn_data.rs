use std::fs::File;
use std::io::{self, BufReader};
use std::os::raw::{c_int, c_uint};

use crfsuite_compliant_rs::quark::Quark;
use crfsuite_compliant_rs::types::{Attribute, Instance, Item};

use crate::iwa::{atof, IwaReader, TokenType};

unsafe extern "C" {
    fn srand(seed: c_uint);
    fn rand() -> c_int;
}

pub struct LoadedData {
    pub instances: Vec<Instance>,
    pub num_labels: usize,
    pub num_attrs: usize,
    pub label_strings: Vec<String>,
    pub attr_strings: Vec<String>,
    pub groups: i32,
}

pub fn load_training_data(
    input_files: &[String],
    split: i32,
) -> Result<LoadedData, Box<dyn std::error::Error>> {
    let mut label_quark = Quark::new();
    let mut attr_quark = Quark::new();
    let mut instances: Vec<Instance> = Vec::new();
    let mut last_instance_len = 0usize;
    let mut last_item_len = 0usize;

    for (fi, filename) in input_files.iter().enumerate() {
        let group = if split > 0 { 0 } else { fi as i32 };
        let input: Box<dyn io::BufRead> = if filename == "-" {
            Box::new(BufReader::new(io::stdin()))
        } else {
            let file = File::open(filename)
                .map_err(|_| format!("Failed to open the data set: {}", filename))?;
            Box::new(BufReader::new(file))
        };

        let mut iwa = IwaReader::new(input);
        let mut inst = Instance::with_capacity(last_instance_len);
        inst.group = group;
        let mut current_item = Item::with_capacity(last_item_len);
        let mut label_id: i32 = -1;
        let mut is_first_field = true;

        loop {
            let token = iwa.read();
            match token.token_type {
                TokenType::Boi => {
                    label_id = -1;
                    is_first_field = true;
                    current_item.contents.clear();
                }
                TokenType::Item => {
                    if is_first_field {
                        if token.attr.starts_with('@') {
                            if token.attr == "@weight" {
                                inst.weight = atof(&token.value);
                            } else {
                                return Err(
                                    format!("unrecognized declaration: {}", token.attr).into()
                                );
                            }
                            label_id = -1;
                        } else {
                            is_first_field = false;
                            label_id = label_quark.get(&token.attr);
                        }
                    } else {
                        let aid = attr_quark.get(&token.attr);
                        let value = if token.value.is_empty() {
                            1.0
                        } else {
                            atof(&token.value)
                        };
                        current_item.contents.push(Attribute { aid, value });
                    }
                }
                TokenType::Eoi => {
                    if label_id >= 0 {
                        last_item_len = current_item.contents.len();
                        current_item.shrink_to_fit();
                        inst.items.push(std::mem::replace(
                            &mut current_item,
                            Item::with_capacity(last_item_len),
                        ));
                        inst.labels.push(label_id);
                    }
                }
                TokenType::None | TokenType::Eof => {
                    if !inst.items.is_empty() {
                        last_instance_len = inst.items.len();
                        inst.shrink_to_fit();
                        let mut next = Instance::with_capacity(last_instance_len);
                        next.group = group;
                        instances.push(std::mem::replace(&mut inst, next));
                    }
                    if token.token_type == TokenType::Eof {
                        break;
                    }
                }
            }
        }
    }

    if split > 0 {
        let n = instances.len();
        unsafe {
            srand(0);
        }
        for i in 0..n {
            let j = unsafe { rand() as usize } % n;
            instances.swap(i, j);
        }
        for (i, inst) in instances.iter_mut().enumerate() {
            inst.group = i as i32 % split;
        }
    }

    let num_labels = label_quark.num();
    let num_attrs = attr_quark.num();
    instances = instances.into_boxed_slice().into_vec();
    let label_strings = label_quark.into_strings();
    let attr_strings = attr_quark.into_strings();
    let groups = if split > 0 {
        split
    } else {
        input_files.len() as i32
    };

    Ok(LoadedData {
        instances,
        num_labels,
        num_attrs,
        label_strings,
        attr_strings,
        groups,
    })
}

#[cfg(test)]
mod tests {
    use super::load_training_data;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn load_training_data_compacts_parsed_instances() {
        let path = temp_data_path();
        fs::write(
            &path,
            b"L0\ta0:1\ta1:2\ta2:3\nL1\ta0:1\n\nL0\ta2:1\ta3:1\n\n",
        )
        .expect("write temp training data");

        let data = load_training_data(&[path.to_string_lossy().into_owned()], -1)
            .expect("load training data");
        let _ = fs::remove_file(&path);

        assert_eq!(data.instances.len(), 2);
        assert_eq!(data.instances.capacity(), data.instances.len());
        for inst in &data.instances {
            assert_eq!(inst.items.capacity(), inst.items.len());
            assert_eq!(inst.labels.capacity(), inst.labels.len());
            for item in &inst.items {
                assert_eq!(item.contents.capacity(), item.contents.len());
            }
        }
    }

    fn temp_data_path() -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time before epoch")
            .as_nanos();
        path.push(format!(
            "crfsuite_learn_data_{}_{}.txt",
            std::process::id(),
            nanos
        ));
        path
    }
}
