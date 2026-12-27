//! A byte-level context model that learns from the file alone: a second expert for long files, where the statistics of
//! the file itself outweigh the shared prior.
//!
//! A trie of all contexts up to `order` bytes. The distribution is built from order 0 upwards, each order discounting
//! its counts and passing the freed mass to the order below (interpolated smoothing):
//!     p_k(s) = (max(c_k(s) - d, 0) + (a + d q_k) p_{k-1}(s)) / (n_k + a)
//! with c_k(s) the count of s after the order-k context, n_k their sum, q_k the number of distinct symbols, and
//! p_{-1} = 1/256. Only additions, multiplications and divisions of f32 in a fixed order: the same on every machine.

use crate::ckpt::{Reader, Snapshot};

const NIL: u32 = 0;
const DISCOUNT: f32 = 0.8; // this and the strength were chosen on validation files
const STRENGTH: f32 = 1.0;
const INC: u16 = 8;
const LIMIT: u16 = 4000; // counts of a context are halved beyond this, so that the model follows changes

/// A context (the path from the root) with the number of times it has been seen after its parent.
#[derive(Clone, Copy, Default)]
struct Node {
    child: u32,
    next: u32,
    count: u16,
    sym: u8,
}

impl Snapshot for Node {
    fn save(&self, out: &mut Vec<u8>) {
        self.child.save(out);
        self.next.save(out);
        self.count.save(out);
        self.sym.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.child.load(r);
        self.next.load(r);
        self.count.load(r);
        self.sym.load(r);
    }
}

pub struct Ppm {
    /// count taken off every seen symbol, and the extra mass passed to the order below
    pub discount: f32,
    pub strength: f32,
    order: usize,
    max_nodes: usize,
    /// node 0 is unused, node 1 is the empty context
    nodes: Vec<Node>,
    /// the nodes of the last 0, 1, ... bytes
    ctx: Vec<u32>,
    /// length of the longest context seen before, at the last `predict`
    pub deepest: usize,
}

impl Ppm {
    /// `max_nodes` bounds the memory (12 bytes each); the model starts over when it is reached.
    pub fn new(order: usize, max_nodes: usize) -> Ppm {
        let mut p = Ppm { discount: DISCOUNT, strength: STRENGTH, order, max_nodes: max_nodes.max(1 << 16), nodes: Vec::new(), ctx: Vec::new(), deepest: 0 };
        p.clear();
        p
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.resize(2, Node::default());
        self.ctx.clear();
        self.ctx.push(1);
    }

    /// The probabilities of the next byte.
    pub fn predict(&mut self, out: &mut [f32; 256]) {
        out.fill(1.0 / 256.0);
        self.deepest = 0;
        for (k, &c) in self.ctx.iter().enumerate() {
            let (mut n, mut q) = (0u32, 0u32);
            let mut i = self.nodes[c as usize].child;
            while i != NIL {
                n += self.nodes[i as usize].count as u32;
                q += 1;
                i = self.nodes[i as usize].next;
            }
            if q == 0 {
                break; // a context never followed by anything: the longer ones have not been either
            }
            self.deepest = k;
            let total = n as f32 / INC as f32;
            let pass = self.strength + self.discount * q as f32;
            let inv = 1.0 / (total + self.strength);
            let keep = pass * inv;
            out.iter_mut().for_each(|p| *p *= keep);
            let mut i = self.nodes[c as usize].child;
            while i != NIL {
                let v = &self.nodes[i as usize];
                out[v.sym as usize] += (v.count as f32 / INC as f32 - self.discount).max(0.0) * inv;
                i = v.next;
            }
        }
    }

    /// The child of `parent` for `sym`, counted once more if `count`; it moves to the front of its list.
    fn visit(&mut self, parent: u32, sym: u8, add: u16) -> u32 {
        let (mut prev, mut i) = (NIL, self.nodes[parent as usize].child);
        while i != NIL && self.nodes[i as usize].sym != sym {
            prev = i;
            i = self.nodes[i as usize].next;
        }
        if i == NIL {
            i = self.nodes.len() as u32;
            let next = self.nodes[parent as usize].child;
            self.nodes.push(Node { child: NIL, next, count: 0, sym });
            self.nodes[parent as usize].child = i;
        } else if prev != NIL {
            self.nodes[prev as usize].next = self.nodes[i as usize].next;
            self.nodes[i as usize].next = self.nodes[parent as usize].child;
            self.nodes[parent as usize].child = i;
        }
        self.nodes[i as usize].count += add;
        if self.nodes[i as usize].count > LIMIT {
            let mut j = self.nodes[parent as usize].child;
            while j != NIL {
                let v = &mut self.nodes[j as usize];
                v.count = v.count.div_ceil(2);
                j = v.next;
            }
        }
        i
    }

    pub fn update(&mut self, sym: u8) {
        if self.nodes.len() + self.order + 2 >= self.max_nodes {
            self.clear();
        }
        // update exclusion: orders below the highest one that had seen the symbol are counted less
        let mut found = 0;
        for k in (0..self.ctx.len()).rev() {
            let mut i = self.nodes[self.ctx[k] as usize].child;
            while i != NIL && self.nodes[i as usize].sym != sym {
                i = self.nodes[i as usize].next;
            }
            if i != NIL {
                found = k;
                break;
            }
        }
        let depth = self.ctx.len();
        let mut new = vec![1u32];
        for k in 0..depth {
            let add = if k >= found { INC } else { 1 };
            let child = self.visit(self.ctx[k], sym, add);
            if k < self.order {
                new.push(child);
            }
        }
        self.ctx = new;
    }
}

impl Snapshot for Ppm {
    fn save(&self, out: &mut Vec<u8>) {
        self.nodes.save(out);
        self.ctx.save(out);
        self.deepest.save(out);
    }
    fn load(&mut self, r: &mut Reader) {
        self.nodes.load(r);
        self.ctx.load(r);
        self.deepest.load(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_the_file_and_stays_a_distribution() {
        let data = b"abracadabra, abracadabra and abracadabra again. ".repeat(40);
        for max_nodes in [1 << 16, 1 << 20] {
            let mut m = Ppm::new(6, max_nodes);
            let mut p = [0f32; 256];
            let mut bits = 0f64;
            for &b in &data {
                m.predict(&mut p);
                let sum: f32 = p.iter().sum();
                assert!((sum - 1.0).abs() < 1e-3 && p.iter().all(|&v| v > 0.0), "sum {sum}");
                bits -= (p[b as usize] as f64).log2();
                m.update(b);
            }
            assert!(bits / (data.len() as f64) < 0.7, "{} bits per byte", bits / data.len() as f64);
        }
    }
}
