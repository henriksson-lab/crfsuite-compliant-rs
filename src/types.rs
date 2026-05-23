//! Pure Rust data types for CRFsuite sequences.

#[derive(Debug, Clone)]
pub struct Attribute {
    pub aid: i32,
    pub value: f64,
}

#[derive(Debug, Clone)]
pub struct Item {
    pub contents: Vec<Attribute>,
}

impl Item {
    pub fn new() -> Self {
        Item {
            contents: Vec::new(),
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Item {
            contents: Vec::with_capacity(capacity),
        }
    }

    pub fn shrink_to_fit(&mut self) {
        compact_vec(&mut self.contents);
    }
}

impl Default for Item {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct Instance {
    pub items: Vec<Item>,
    pub labels: Vec<i32>,
    pub weight: f64,
    pub group: i32,
}

impl Default for Instance {
    fn default() -> Self {
        Instance {
            items: Vec::new(),
            labels: Vec::new(),
            weight: 1.0,
            group: 0,
        }
    }
}

impl Instance {
    pub fn new() -> Self {
        Instance {
            items: Vec::new(),
            labels: Vec::new(),
            weight: 1.0,
            group: 0,
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Instance {
            items: Vec::with_capacity(capacity),
            labels: Vec::with_capacity(capacity),
            weight: 1.0,
            group: 0,
        }
    }

    pub fn num_items(&self) -> usize {
        self.items.len()
    }

    pub fn shrink_to_fit(&mut self) {
        for item in &mut self.items {
            item.shrink_to_fit();
        }
        compact_vec(&mut self.items);
        compact_vec(&mut self.labels);
    }
}

fn compact_vec<T>(vec: &mut Vec<T>) {
    if vec.capacity() != vec.len() {
        *vec = std::mem::take(vec).into_boxed_slice().into_vec();
    }
}
