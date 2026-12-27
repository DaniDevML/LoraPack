//! What the adapter search, online adaptation and the coder need from a base model: a fixed part that turns the history
//! into a record for the next byte, and an adaptable part (three matrices with optional LoRA adapters) that turns the
//! record into logits.
//!
//! For the MLP the fixed part is the predictors and the record is the input tokens: the whole network is adaptable.
//! For the integer recurrent model (rec.rs) the fixed part is everything up to the last channel mix, computed with
//! integers, and the adaptable part is that channel mix and the output layer. Nothing after them feeds the recurrent
//! state, so an adapter there needs no back-propagation through time.

use crate::ckpt::{Ckpt, Snapshot};
use crate::model::{backward_from_forward, forward, make_tokens, Base, Lora, Scratch};
use crate::pred::{Predictors, NP};

pub trait Net: Sync {
    /// element of the per-byte record
    type Elem: Copy + Default + Send + Sync;
    /// state of the fixed part while a file is read from start to end
    type Trunk: Snapshot;
    /// buffers of the adaptable part
    type Work;

    /// elements per record
    fn rec_len(&self) -> usize;
    /// (inputs, outputs) of the three adapted layers
    fn lora_dims(&self) -> [(usize, usize); 3];
    fn fingerprint(&self) -> u32;
    /// a fresh state for a file of `n` bytes
    fn trunk(&self, n: usize) -> Self::Trunk;
    /// the record for the byte after `hist`; call once per position, in order, each followed by `push`
    fn step(&self, tr: &mut Self::Trunk, hist: &[u8], rec: &mut [Self::Elem]);
    /// `hist` now includes the byte just coded
    fn push(&self, tr: &mut Self::Trunk, hist: &[u8]);
    fn work(&self, rank: usize) -> Self::Work;
    /// logits in nats
    fn forward<'a>(&self, lora: Option<&Lora>, rec: &[Self::Elem], w: &'a mut Self::Work) -> &'a [f32];
    /// Adds the adapter gradient for `target`, after `forward` with the same `lora` and `rec`; returns the loss (nats).
    fn backward(&self, lora: &Lora, rec: &[Self::Elem], target: usize, w: &mut Self::Work, g: &mut [f32]) -> f32;
    /// the whole output file of the model without adapters
    fn base_file(&self, data: &[u8], recs: &[Self::Elem]) -> Vec<u8>;
    /// `base_file` of a long file, with checkpoints and without records; None if the checkpoint stopped the run
    fn base_file_ck(&self, data: &[u8], ck: &mut Ckpt) -> Option<Vec<u8>>;
    /// decodes the container modes that only this model writes; None if the checkpoint stopped the run
    fn decode_base_file(&self, _file: &[u8], _ck: Option<&mut Ckpt>) -> Result<Option<Vec<u8>>, String> {
        Err("unknown mode".into())
    }
}

/// The records of every position of `data`, back to back.
pub fn records<N: Net>(net: &N, data: &[u8]) -> Vec<N::Elem> {
    let width = net.rec_len();
    let mut out = vec![N::Elem::default(); data.len() * width];
    let mut tr = net.trunk(data.len());
    for t in 0..data.len() {
        net.step(&mut tr, &data[..t], &mut out[t * width..(t + 1) * width]);
        net.push(&mut tr, &data[..t + 1]);
    }
    out
}

impl Net for Base {
    type Elem = u16;
    type Trunk = Predictors;
    type Work = Scratch;

    fn rec_len(&self) -> usize {
        self.cfg.slots()
    }
    fn lora_dims(&self) -> [(usize, usize); 3] {
        self.cfg.dims()
    }
    fn fingerprint(&self) -> u32 {
        Base::fingerprint(self)
    }
    fn trunk(&self, n: usize) -> Predictors {
        Predictors::new(n)
    }
    fn step(&self, tr: &mut Predictors, hist: &[u8], rec: &mut [u16]) {
        let mut feats = [0u16; NP];
        tr.predict(hist, &mut feats);
        make_tokens(hist, hist.len(), self.cfg.k, &feats, rec);
    }
    fn push(&self, tr: &mut Predictors, hist: &[u8]) {
        tr.update(hist);
    }
    fn work(&self, rank: usize) -> Scratch {
        Scratch::new(self.cfg, rank)
    }
    fn forward<'a>(&self, lora: Option<&Lora>, rec: &[u16], w: &'a mut Scratch) -> &'a [f32] {
        forward(self, lora, rec, w);
        &w.lg
    }
    fn backward(&self, lora: &Lora, rec: &[u16], target: usize, w: &mut Scratch, g: &mut [f32]) -> f32 {
        backward_from_forward(self, Some(lora), rec, target, w, None, Some(g))
    }
    fn base_file(&self, data: &[u8], recs: &[u16]) -> Vec<u8> {
        let payload = crate::codec::encode_stream(self, crate::codec::Adapt::None, data, Some(recs));
        crate::codec::pack(Base::fingerprint(self), data, None, &payload)
    }
    fn base_file_ck(&self, data: &[u8], ck: &mut Ckpt) -> Option<Vec<u8>> {
        let payload = crate::codec::encode_stream_ck(self, crate::codec::Adapt::None, data, None, Some(ck))?;
        Some(crate::codec::pack(Base::fingerprint(self), data, None, &payload))
    }
}
