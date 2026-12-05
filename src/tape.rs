use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::Error;

static ORDER: AtomicU64 = AtomicU64::new(1);

pub(crate) type Backward = Box<dyn FnMut(&[f32]) + Send>;

/// One node in the reverse-mode graph.
///
/// Leaves and intermediate values both carry a node. A node created later has
/// a higher `order` than its parents, so walking reachable nodes from high
/// order to low order runs each closure after every consumer has added its
/// gradient.
pub(crate) struct History {
    order: u64,
    grad: Mutex<Option<Vec<f32>>>,
    backward: Mutex<Option<Backward>>,
    parents: Vec<Arc<History>>,
    consumed: AtomicBool,
}

impl History {
    pub(crate) fn leaf() -> Arc<Self> {
        Arc::new(Self {
            order: ORDER.fetch_add(1, Ordering::Relaxed),
            grad: Mutex::new(None),
            backward: Mutex::new(None),
            parents: Vec::new(),
            consumed: AtomicBool::new(false),
        })
    }

    pub(crate) fn op(parents: Vec<Arc<History>>, backward: Backward) -> Arc<Self> {
        Arc::new(Self {
            order: ORDER.fetch_add(1, Ordering::Relaxed),
            grad: Mutex::new(None),
            backward: Mutex::new(Some(backward)),
            parents,
            consumed: AtomicBool::new(false),
        })
    }

    pub(crate) fn acc(&self, grad: &[f32]) {
        let mut slot = self.grad.lock().expect("grad lock");
        match &mut *slot {
            Some(buf) => {
                assert_eq!(buf.len(), grad.len(), "gradient length changed");
                for (kept, value) in buf.iter_mut().zip(grad) {
                    *kept += *value;
                }
            }
            None => *slot = Some(grad.to_vec()),
        }
    }

    pub(crate) fn grad(&self) -> Option<Vec<f32>> {
        self.grad.lock().expect("grad lock").clone()
    }

    pub(crate) fn zero(&self) {
        *self.grad.lock().expect("grad lock") = None;
    }

    pub(crate) fn backward(self: &Arc<Self>) -> Result<(), Error> {
        if self.consumed.swap(true, Ordering::Relaxed) {
            return Err(Error::new(
                "backward already ran for this value; run the forward pass again",
            ));
        }
        let mut seen = HashSet::new();
        let mut pending = vec![Arc::clone(self)];
        let mut nodes = Vec::new();
        while let Some(node) = pending.pop() {
            let ptr = Arc::as_ptr(&node) as usize;
            if !seen.insert(ptr) {
                continue;
            }
            pending.extend(node.parents.iter().cloned());
            nodes.push(node);
        }
        nodes.sort_by_key(|node| std::cmp::Reverse(node.order));
        self.acc(&[1.0]);
        for node in nodes {
            let grad = node.grad();
            let Some(grad) = grad else {
                continue;
            };
            let backward = node.backward.lock().expect("backward lock").take();
            if let Some(mut backward) = backward {
                backward(&grad);
            }
        }
        Ok(())
    }
}
