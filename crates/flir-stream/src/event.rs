// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! The unacknowledged frame stream (protocol [`PROTO_EVENTS`]).
//!
//! ```text
//! manager ──event FRAME_EVENT (Piece, no ack, several per frame)──►  gauge
//! gauge   ──event RX_EVENT    (RxReport, one per frame shown)────►  manager
//! ```
//!
//! What it changes from the acked [`Chunk`](crate::Chunk) stream, and why:
//!
//! * **No ack per piece.** A 512² frame is a dozen pieces, and an acked
//!   command for each was a dozen round trips through the sim's JavaScript
//!   relay per frame. A piece here is a fire-and-forget event, and the gauge
//!   answers once per frame it completes ([`RxReport`]), which is all the
//!   sender needs to keep a bounded number of frames in flight.
//! * **Each row picks its own predictor**, one of [`Filter`]: the pixel to
//!   the left, the pixel above, the same pixel of the previous frame, or the
//!   previous frame's left gradient. A parked or slowly moving scene packs to
//!   a fraction of what a left difference alone makes of it.
//! * **A frame that predicts from the previous one names it** ([`Piece::base`]),
//!   and the receiver refuses it unless that is the frame it holds, asking
//!   for a key frame instead ([`RxReport::key`]). So a lost or skipped frame
//!   costs a few frames of picture, never a corrupt one.
//! * **Nothing is allocated per frame** on either side once the buffers have
//!   grown: the receiver decodes each piece's base64 straight into place and
//!   inflates into a buffer it keeps.
//!
//! The transport is ordered and lossless while it is up (a WebSocket, then
//! CommBus), so key frames are sent on demand, not on a timer.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use miniz_oxide::DataFormat;
use miniz_oxide::deflate::core::{CompressorOxide, TDEFLFlush, TDEFLStatus, compress};
use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::inflate::core::{DecompressorOxide, decompress, inflate_flags};
use serde::{Deserialize, Serialize};

use crate::{CHUNK_CHARS, Frame, MAX_CHUNKS, MAX_SIZE, RESTART_GAP};

/// Manager → gauge, fire-and-forget: one [`Piece`].
pub const FRAME_EVENT: &str = "flir.frame";
/// Gauge → manager, fire-and-forget: an [`RxReport`].
pub const RX_EVENT: &str = "flir.rx";
/// [`StateReport::proto`](crate::StateReport::proto) of a gauge that takes
/// [`FRAME_EVENT`] and answers with [`RX_EVENT`].
pub const PROTO_EVENTS: u32 = 2;

/// Packed bytes per piece: what [`CHUNK_CHARS`] of base64 carry, the size
/// the CommBus hop is proven at.
pub const PIECE_BYTES: usize = CHUNK_CHARS / 4 * 3;
/// Most packed bytes a frame may claim: a [`MAX_SIZE`] square that does not
/// compress at all, with room for deflate's framing.
pub const MAX_PACKED_BYTES: usize = (MAX_SIZE as usize) * (MAX_SIZE as usize + 1) + 64 * 1024;

/// How a row is predicted. The byte before each row of the packed picture.
/// Arithmetic is modulo 256, like PNG's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Filter {
    /// The pixel to the left (0 before the first).
    Left = 0,
    /// The pixel above (0 above the first row).
    Up = 1,
    /// The same pixel of the base frame.
    Prev = 2,
    /// The pixel to the left, plus what the base frame did between those
    /// two pixels: a brightness step across the whole picture costs nothing.
    PrevLeft = 3,
}

impl Filter {
    const KEY: [Filter; 2] = [Filter::Left, Filter::Up];
    const ALL: [Filter; 4] = [Filter::Left, Filter::Up, Filter::Prev, Filter::PrevLeft];

    fn from_byte(b: u8) -> Option<Filter> {
        Filter::ALL.into_iter().find(|f| *f as u8 == b)
    }

    /// `cur`'s row as residuals into `out`. `above` and `prev` are the row
    /// above and the base frame's row (zeros where there is none).
    fn apply(self, cur: &[u8], above: &[u8], prev: &[u8], out: &mut [u8]) {
        match self {
            Filter::Left => {
                let mut left = 0u8;
                for (o, &v) in out.iter_mut().zip(cur) {
                    *o = v.wrapping_sub(left);
                    left = v;
                }
            }
            Filter::Up => {
                for ((o, &v), &a) in out.iter_mut().zip(cur).zip(above) {
                    *o = v.wrapping_sub(a);
                }
            }
            Filter::Prev => {
                for ((o, &v), &p) in out.iter_mut().zip(cur).zip(prev) {
                    *o = v.wrapping_sub(p);
                }
            }
            Filter::PrevLeft => {
                let mut left = 0u8;
                for ((o, &v), &p) in out.iter_mut().zip(cur).zip(prev) {
                    let d = v.wrapping_sub(p);
                    *o = d.wrapping_sub(left);
                    left = d;
                }
            }
        }
    }

    /// The inverse of [`apply`](Self::apply): `res` back into `out`.
    fn undo(self, res: &[u8], above: &[u8], prev: &[u8], out: &mut [u8]) {
        match self {
            Filter::Left => {
                let mut left = 0u8;
                for (o, &r) in out.iter_mut().zip(res) {
                    left = left.wrapping_add(r);
                    *o = left;
                }
            }
            Filter::Up => {
                for ((o, &r), &a) in out.iter_mut().zip(res).zip(above) {
                    *o = r.wrapping_add(a);
                }
            }
            Filter::Prev => {
                for ((o, &r), &p) in out.iter_mut().zip(res).zip(prev) {
                    *o = r.wrapping_add(p);
                }
            }
            Filter::PrevLeft => {
                let mut left = 0u8;
                for ((o, &r), &p) in out.iter_mut().zip(res).zip(prev) {
                    left = left.wrapping_add(r);
                    *o = left.wrapping_add(p);
                }
            }
        }
    }
}

/// What a row of residuals costs to pack, near enough: the sum of their
/// magnitudes (PNG's heuristic).
fn cost(res: &[u8]) -> u32 {
    res.iter()
        .map(|&r| u32::from((r as i8).unsigned_abs()))
        .sum()
}

// ---------------------------------------------------------------------------
// Wire
// ---------------------------------------------------------------------------

/// One piece of a frame, as the [`FRAME_EVENT`] payload. Every piece carries
/// the frame's header, so any piece can start a frame. The keys are single
/// letters: a frame is a dozen of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Piece<'a> {
    /// The frame's number, never 0.
    #[serde(rename = "s")]
    pub seq: u64,
    /// The frame this one predicts from, or 0 for a key frame, which needs
    /// none.
    #[serde(rename = "b", default)]
    pub base: u64,
    #[serde(rename = "w")]
    pub w: u32,
    #[serde(rename = "h")]
    pub h: u32,
    /// Pieces in the frame.
    #[serde(rename = "n")]
    pub total: u32,
    #[serde(rename = "i")]
    pub idx: u32,
    /// The whole frame's packed bytes.
    #[serde(rename = "l")]
    pub len: u32,
    /// Where this piece's bytes start in them.
    #[serde(rename = "o")]
    pub offset: u32,
    /// The sensor noise to add where the picture is shown
    /// ([`Grain::strength`](crate::Grain::strength)); 0, and left out, for
    /// none.
    #[serde(rename = "z", default, skip_serializing_if = "is_zero")]
    pub grain: u16,
    /// This piece's bytes, base64.
    #[serde(rename = "d", borrow)]
    pub data: &'a str,
}

fn is_zero(v: &u16) -> bool {
    *v == 0
}

impl<'a> Piece<'a> {
    /// A piece out of a parsed message, its text borrowed in place (from a
    /// `&serde_json::Value`, say): what a receiver calls, without needing
    /// serde's traits in scope.
    pub fn read<D: serde::Deserializer<'a>>(from: D) -> Result<Self, D::Error> {
        Self::deserialize(from)
    }
}

/// The gauge's answer to a frame.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RxReport {
    /// The newest frame it has completed (0 for none yet).
    pub seq: u64,
    /// It cannot show what it is being sent without a key frame.
    #[serde(default)]
    pub key: bool,
    /// The [`StateReport::source`](crate::StateReport::source) it reports
    /// under.
    #[serde(default)]
    pub source: String,
}

// ---------------------------------------------------------------------------
// Sender
// ---------------------------------------------------------------------------

/// A packed frame, borrowed from the [`Encoder`] that made it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packed<'a> {
    pub seq: u64,
    /// 0 for a key frame.
    pub base: u64,
    pub w: u32,
    pub h: u32,
    /// [`Piece::grain`]: 0 as packed, for the sender to set.
    pub grain: u16,
    pub bytes: &'a [u8],
}

impl Packed<'_> {
    /// The piece size actually used for a wanted one: a multiple of three
    /// bytes (so every piece's base64 stands alone), grown if the frame
    /// would otherwise need more than [`MAX_CHUNKS`] pieces.
    fn piece_bytes(&self, wanted: usize) -> usize {
        let fit = self.bytes.len().div_ceil(MAX_CHUNKS as usize);
        wanted.max(fit).max(3).div_ceil(3) * 3
    }

    /// How many pieces [`for_each_piece`](Self::for_each_piece) makes.
    pub fn piece_count(&self, piece_bytes: usize) -> u32 {
        self.bytes
            .len()
            .div_ceil(self.piece_bytes(piece_bytes))
            .max(1) as u32
    }

    /// Cuts the frame into pieces of about `piece_bytes` packed bytes and
    /// hands each to `f`, in order.
    pub fn for_each_piece(&self, piece_bytes: usize, mut f: impl FnMut(Piece<'_>)) {
        let size = self.piece_bytes(piece_bytes);
        let total = self.piece_count(piece_bytes);
        let mut b64 = String::with_capacity(size / 3 * 4 + 4);
        let mut emit = |idx: usize, bytes: &[u8]| {
            b64.clear();
            B64.encode_string(bytes, &mut b64);
            f(Piece {
                seq: self.seq,
                base: self.base,
                w: self.w,
                h: self.h,
                total,
                idx: idx as u32,
                len: self.bytes.len() as u32,
                offset: (idx * size) as u32,
                grain: self.grain,
                data: &b64,
            });
        };
        if self.bytes.is_empty() {
            emit(0, &[]);
        }
        for (idx, bytes) in self.bytes.chunks(size).enumerate() {
            emit(idx, bytes);
        }
    }
}

/// Packs a stream of frames, each against the one before it.
///
/// The frame it predicts from is the last one [`encode`](Self::encode)
/// returned, so every packed frame must be SENT, in order. A frame that was
/// packed and then not sent is repaired with [`reset`](Self::reset), which
/// makes the next one a key frame.
#[derive(Default)]
pub struct Encoder {
    /// The last frame packed, as the receiver holds it (quantised).
    reference: Vec<u8>,
    ref_seq: u64,
    ref_w: u32,
    ref_h: u32,
    /// The frame being packed, quantised.
    cur: Vec<u8>,
    /// A row of zeros: what is above the first row, and a key frame's base.
    zeros: Vec<u8>,
    /// One candidate row of residuals.
    trial: Vec<u8>,
    /// The filtered picture: each row's filter byte, then its residuals.
    rows: Vec<u8>,
    packed: Vec<u8>,
    deflate: Box<CompressorOxide>,
}

impl Encoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget the previous frame: the next one packed is a key frame.
    pub fn reset(&mut self) {
        self.ref_seq = 0;
    }

    /// Pack `frame`. `quant` > 1 rounds every value to a multiple of it
    /// first (as [`encode`](crate::encode) does); `level` is deflate's 0–10;
    /// `key` forces a frame that needs no other. `None` for a frame that
    /// cannot go on the wire (no pixels, too large, `seq` 0 or not above the
    /// last one's), which also forgets the previous frame.
    pub fn encode(&mut self, frame: &Frame, quant: u8, level: u8, key: bool) -> Option<Packed<'_>> {
        let (w, h) = (frame.width as usize, frame.height as usize);
        let valid = frame.seq != 0
            && (1..=MAX_SIZE).contains(&frame.width)
            && (1..=MAX_SIZE).contains(&frame.height)
            && frame.data.len() == w * h
            && (self.ref_seq == 0 || frame.seq > self.ref_seq);
        if !valid {
            self.reset();
            return None;
        }
        let key = key
            || self.ref_seq == 0
            || self.ref_w != frame.width
            || self.ref_h != frame.height
            || self.reference.len() != w * h;

        // Quantise, by table.
        let q = u16::from(quant.max(1));
        self.cur.clear();
        if q > 1 {
            let mut table = [0u8; 256];
            for (v, t) in table.iter_mut().enumerate() {
                *t = ((v as u16 + q / 2) / q * q).min(255) as u8;
            }
            self.cur
                .extend(frame.data.iter().map(|&v| table[usize::from(v)]));
        } else {
            self.cur.extend_from_slice(&frame.data);
        }

        // Filter: each row with whichever predictor leaves the least.
        self.zeros.clear();
        self.zeros.resize(w, 0);
        self.trial.clear();
        self.trial.resize(w, 0);
        self.rows.clear();
        self.rows.resize(h * (w + 1), 0);
        let filters: &[Filter] = if key { &Filter::KEY } else { &Filter::ALL };
        for (y, out) in self.rows.chunks_exact_mut(w + 1).enumerate() {
            let cur = &self.cur[y * w..(y + 1) * w];
            let above = if y == 0 {
                &self.zeros[..]
            } else {
                &self.cur[(y - 1) * w..y * w]
            };
            let prev = if key {
                &self.zeros[..]
            } else {
                &self.reference[y * w..(y + 1) * w]
            };
            let mut best = u32::MAX;
            for &f in filters {
                f.apply(cur, above, prev, &mut self.trial);
                let c = cost(&self.trial);
                if c < best {
                    best = c;
                    out[0] = f as u8;
                    out[1..].copy_from_slice(&self.trial);
                }
            }
        }

        if !deflate(&mut self.deflate, level, &self.rows, &mut self.packed) {
            self.reset();
            return None;
        }
        let base = if key { 0 } else { self.ref_seq };
        std::mem::swap(&mut self.reference, &mut self.cur);
        self.ref_seq = frame.seq;
        self.ref_w = frame.width;
        self.ref_h = frame.height;
        Some(Packed {
            seq: frame.seq,
            base,
            w: frame.width,
            h: frame.height,
            grain: 0,
            bytes: &self.packed,
        })
    }
}

/// Raw deflate of `input` into `out` (replaced), reusing the compressor.
/// False if the compressor reports anything but progress, which it does not
/// for a well-formed call.
fn deflate(c: &mut CompressorOxide, level: u8, mut input: &[u8], out: &mut Vec<u8>) -> bool {
    c.reset();
    c.set_format_and_level(DataFormat::Raw, level.min(10));
    // The buffer is kept at its largest; `len` is what this frame filled.
    if out.len() < 4096 {
        out.resize(4096, 0);
    }
    out.resize(out.capacity(), 0);
    let mut len = 0;
    loop {
        let (status, read, written) = compress(c, input, &mut out[len..], TDEFLFlush::Finish);
        len += written;
        match status {
            TDEFLStatus::Done => {
                out.truncate(len);
                return true;
            }
            TDEFLStatus::Okay if read <= input.len() => {
                input = &input[read..];
                if out.len() - len < 64 {
                    out.resize(out.len() * 2, 0);
                }
            }
            _ => return false,
        }
    }
}

// ---------------------------------------------------------------------------
// Receiver
// ---------------------------------------------------------------------------

/// Why a piece or a frame was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// A piece count or index outside the limits.
    Pieces,
    /// A picture size outside the limits.
    Size,
    /// A packed length or offset outside the limits.
    Length,
    /// A frame number of 0, or a base that is not below it.
    Number,
    /// A piece whose header differs from its frame's first piece.
    Header,
    /// Base64 that does not decode, or does not fit where it says it goes.
    Base64,
    /// Pieces that do not add up to the frame's packed length.
    Incomplete,
    /// Packed bytes that do not inflate to the picture's size.
    Inflate,
    /// A row with a predictor this decoder does not know.
    Filter,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Refusal::Pieces => "piece count or index out of range",
            Refusal::Size => "picture size out of range",
            Refusal::Length => "packed length or offset out of range",
            Refusal::Number => "frame number or base out of order",
            Refusal::Header => "frame header changed mid-frame",
            Refusal::Base64 => "bad base64",
            Refusal::Incomplete => "pieces do not add up to the frame",
            Refusal::Inflate => "packed bytes do not inflate to the picture",
            Refusal::Filter => "unknown row filter",
        })
    }
}

/// What a piece did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Push {
    /// Taken; its frame is not complete yet.
    Pending,
    /// Dropped: a piece of a frame already finished or superseded, or one
    /// this decoder already has.
    Stale,
    /// A frame completed: [`Decoder::picture`] is new.
    Frame,
    /// A frame completed that predicts from a frame this decoder does not
    /// hold. The picture is unchanged; [`Decoder::needs_key`] is set.
    NeedsKey,
    /// The piece, and its frame, were refused. [`Decoder::needs_key`] is set.
    Refused(Refusal),
}

/// The picture a [`Decoder`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Picture<'a> {
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    /// The sensor noise to add as it is shown ([`Piece::grain`]).
    pub grain: u16,
    /// 8-bit gray, row-major.
    pub data: &'a [u8],
}

/// Collects pieces back into pictures. Keeps one frame in progress, the
/// newest `seq` seen, and never goes backwards except across a sender
/// restart ([`RESTART_GAP`]). Its memory is bounded by the limits whatever
/// it is sent.
pub struct Decoder {
    // The frame in progress.
    seq: u64,
    base: u64,
    w: u32,
    h: u32,
    total: u32,
    len: usize,
    grain: u16,
    /// One bit per piece taken.
    taken: [u64; (MAX_CHUNKS as usize).div_ceil(64)],
    have: u32,
    filled: usize,
    packed: Vec<u8>,
    /// The inflated rows: filter byte, then residuals.
    rows: Vec<u8>,
    inflate: Box<DecompressorOxide>,

    // The picture: `front` is shown, `back` is what the next one is built in.
    front: Vec<u8>,
    back: Vec<u8>,
    front_seq: u64,
    front_w: u32,
    front_h: u32,
    front_grain: u16,

    /// The newest frame finished, shown or not.
    last_done: u64,
    needs_key: bool,
}

impl Default for Decoder {
    fn default() -> Self {
        Decoder {
            seq: 0,
            base: 0,
            w: 0,
            h: 0,
            total: 0,
            len: 0,
            grain: 0,
            taken: [0; (MAX_CHUNKS as usize).div_ceil(64)],
            have: 0,
            filled: 0,
            packed: Vec::new(),
            rows: Vec::new(),
            inflate: Box::default(),
            front: Vec::new(),
            back: Vec::new(),
            front_seq: 0,
            front_w: 0,
            front_h: 0,
            front_grain: 0,
            last_done: 0,
            needs_key: false,
        }
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// The newest picture, if any frame has decoded.
    pub fn picture(&self) -> Option<Picture<'_>> {
        (self.front_seq != 0).then_some(Picture {
            seq: self.front_seq,
            width: self.front_w,
            height: self.front_h,
            grain: self.front_grain,
            data: &self.front,
        })
    }

    /// The newest frame finished, shown or not (0 for none): what an
    /// [`RxReport`] carries.
    pub fn last_done(&self) -> u64 {
        self.last_done
    }

    /// The sender must be asked for a key frame: the frames arriving predict
    /// from one this decoder does not hold. Cleared by the next frame shown.
    pub fn needs_key(&self) -> bool {
        self.needs_key
    }

    /// Stop following the stream (the display is not showing it): whatever
    /// is in progress is dropped and the next frame shown must be a key
    /// frame. The picture is kept.
    pub fn pause(&mut self) {
        self.seq = 0;
        self.last_done = 0;
        self.front_seq = 0;
        self.needs_key = false;
    }

    /// Feed one piece.
    pub fn push(&mut self, p: &Piece<'_>) -> Push {
        if p.total == 0 || p.total > MAX_CHUNKS || p.idx >= p.total {
            return Push::Refused(Refusal::Pieces);
        }
        if p.w == 0 || p.h == 0 || p.w > MAX_SIZE || p.h > MAX_SIZE {
            return Push::Refused(Refusal::Size);
        }
        let (len, offset) = (p.len as usize, p.offset as usize);
        if len > MAX_PACKED_BYTES || offset > len {
            return Push::Refused(Refusal::Length);
        }
        if p.seq == 0 || p.base >= p.seq {
            return Push::Refused(Refusal::Number);
        }
        let newest = self.last_done.max(self.seq);
        if p.seq.saturating_add(RESTART_GAP) < newest {
            // The sender restarted and counts from below us: start over.
            self.seq = 0;
            self.last_done = 0;
            self.front_seq = 0;
        } else if p.seq <= self.last_done || p.seq < self.seq {
            return Push::Stale;
        }
        if p.seq != self.seq {
            self.seq = p.seq;
            self.base = p.base;
            self.w = p.w;
            self.h = p.h;
            self.total = p.total;
            self.len = len;
            self.grain = p.grain;
            self.taken = [0; (MAX_CHUNKS as usize).div_ceil(64)];
            self.have = 0;
            self.filled = 0;
            self.packed.clear();
            self.packed.resize(len, 0);
        } else if p.base != self.base
            || p.w != self.w
            || p.h != self.h
            || p.total != self.total
            || len != self.len
            || p.grain != self.grain
        {
            return self.refuse(Refusal::Header);
        }
        let (word, bit) = ((p.idx / 64) as usize, 1u64 << (p.idx % 64));
        if self.taken[word] & bit != 0 {
            return Push::Stale;
        }
        // Straight into place. `decode_slice` writes nothing past what the
        // text decodes to, and refuses text that would not fit.
        match B64.decode_slice(p.data, &mut self.packed[offset..]) {
            Ok(n) => self.filled += n,
            Err(_) => return self.refuse(Refusal::Base64),
        }
        self.taken[word] |= bit;
        self.have += 1;
        if self.have < self.total {
            return Push::Pending;
        }
        self.last_done = self.seq;
        if self.filled != self.len {
            return self.refuse(Refusal::Incomplete);
        }
        if self.base != 0
            && (self.base != self.front_seq || self.w != self.front_w || self.h != self.front_h)
        {
            self.needs_key = true;
            return Push::NeedsKey;
        }
        match self.unpack() {
            Ok(()) => {
                std::mem::swap(&mut self.front, &mut self.back);
                self.front_seq = self.seq;
                self.front_w = self.w;
                self.front_h = self.h;
                self.front_grain = self.grain;
                self.needs_key = false;
                Push::Frame
            }
            Err(why) => self.refuse(why),
        }
    }

    /// The frame in progress is finished, unshown.
    fn refuse(&mut self, why: Refusal) -> Push {
        self.last_done = self.last_done.max(self.seq);
        self.needs_key = true;
        Push::Refused(why)
    }

    /// Inflates and unfilters the completed frame into `back`.
    fn unpack(&mut self) -> Result<(), Refusal> {
        let (w, h) = (self.w as usize, self.h as usize);
        self.rows.clear();
        self.rows.resize(h * (w + 1), 0);
        self.inflate.init();
        let (status, _, written) = decompress(
            &mut self.inflate,
            &self.packed,
            &mut self.rows,
            0,
            inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
        );
        if status != TINFLStatus::Done || written != self.rows.len() {
            return Err(Refusal::Inflate);
        }
        self.back.clear();
        self.back.resize(w * h, 0);
        // A key frame's base and the first row's `above` are never read
        // (the filters that read them take zeros), so the front picture
        // stands in for a base whatever its size.
        let zeros: &[u8] = &[];
        for (y, row) in self.rows.chunks_exact(w + 1).enumerate() {
            let filter = Filter::from_byte(row[0]).ok_or(Refusal::Filter)?;
            let (done, rest) = self.back.split_at_mut(y * w);
            let out = &mut rest[..w];
            let above = if y == 0 { zeros } else { &done[(y - 1) * w..] };
            let prev = if self.base == 0 {
                zeros
            } else {
                &self.front[y * w..(y + 1) * w]
            };
            let needs = match filter {
                Filter::Left => true,
                Filter::Up => y > 0,
                Filter::Prev | Filter::PrevLeft => self.base != 0,
            };
            if needs {
                filter.undo(&row[1..], above, prev, out);
            } else {
                // Predicted from nothing: the residuals are the pixels (a
                // key frame cannot name the base, so refuse those).
                if matches!(filter, Filter::Prev | Filter::PrevLeft) {
                    return Err(Refusal::Filter);
                }
                out.copy_from_slice(&row[1..]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(seq: u64, n: u32, shift: u32) -> Frame {
        Frame {
            seq,
            width: n,
            height: n,
            data: (0..n * n)
                .map(|i| {
                    // A gradient with grain, so it does not pack to nothing.
                    let grain = (i + shift).wrapping_mul(2_654_435_761) >> 29;
                    (((i % n) + shift) * 3 + (i / n) * 2 + grain) as u8
                })
                .collect(),
        }
    }

    /// Sends `frame` through `dec`, piece by piece, returning the last
    /// thing a piece did.
    fn send(enc: &mut Encoder, dec: &mut Decoder, f: &Frame, quant: u8, key: bool) -> Push {
        let packed = enc.encode(f, quant, 3, key).unwrap();
        let mut last = Push::Pending;
        packed.for_each_piece(300, |p| last = dec.push(&p));
        last
    }

    #[test]
    fn a_chain_of_frames_round_trips_exactly() {
        let (mut enc, mut dec) = (Encoder::new(), Decoder::new());
        for (i, shift) in [0u32, 0, 1, 5, 40, 40, 2].into_iter().enumerate() {
            let f = frame(10 + i as u64, 96, shift);
            assert_eq!(send(&mut enc, &mut dec, &f, 1, false), Push::Frame);
            let pic = dec.picture().unwrap();
            assert_eq!((pic.seq, pic.width, pic.height), (f.seq, 96, 96));
            assert_eq!(pic.data, &f.data[..], "frame {i}");
        }
        assert_eq!(dec.last_done(), 16);
        assert!(!dec.needs_key());
    }

    /// Every predictor is exercised by a picture built for it, and inverts.
    #[test]
    fn every_filter_inverts() {
        let w = 64usize;
        let cur: Vec<u8> = (0..w).map(|x| (x * 37 % 251) as u8).collect();
        let above: Vec<u8> = (0..w).map(|x| (x * 11 % 199) as u8).collect();
        let prev: Vec<u8> = (0..w).map(|x| (x * 5 % 241) as u8).collect();
        for f in Filter::ALL {
            let (mut res, mut back) = (vec![0u8; w], vec![0u8; w]);
            f.apply(&cur, &above, &prev, &mut res);
            f.undo(&res, &above, &prev, &mut back);
            assert_eq!(back, cur, "{f:?}");
            assert_eq!(Filter::from_byte(f as u8), Some(f));
        }
        assert_eq!(Filter::from_byte(4), None);
    }

    #[test]
    fn a_still_scene_packs_to_almost_nothing_after_its_key_frame() {
        let mut enc = Encoder::new();
        let f = frame(1, 128, 3);
        let key = enc.encode(&f, 4, 3, false).unwrap();
        assert_eq!(key.base, 0, "the first frame needs no other");
        let key_len = key.bytes.len();
        let again = enc.encode(&Frame { seq: 2, ..f }, 4, 3, false).unwrap();
        assert_eq!(again.base, 1);
        assert!(
            again.bytes.len() * 10 < key_len,
            "{} against {key_len}",
            again.bytes.len()
        );
    }

    /// A whole-picture brightness step (the AGC moving) is what the
    /// previous-frame gradient filter is for.
    #[test]
    fn a_brightness_step_packs_far_smaller_than_a_key_frame() {
        let mut enc = Encoder::new();
        let f = frame(1, 128, 3);
        let key_len = enc.encode(&f, 1, 3, false).unwrap().bytes.len();
        let brighter = Frame {
            seq: 2,
            data: f.data.iter().map(|v| v.wrapping_add(3)).collect(),
            ..f
        };
        let step = enc.encode(&brighter, 1, 3, false).unwrap();
        assert!(step.bytes.len() * 5 < key_len);
    }

    #[test]
    fn quantisation_is_bounded_and_survives_the_chain() {
        let (mut enc, mut dec) = (Encoder::new(), Decoder::new());
        for seq in 1..=4u64 {
            let f = frame(seq, 64, seq as u32 * 2);
            assert_eq!(send(&mut enc, &mut dec, &f, 4, false), Push::Frame);
            let pic = dec.picture().unwrap();
            assert!(
                pic.data
                    .iter()
                    .zip(&f.data)
                    .all(|(a, b)| (i16::from(*a) - i16::from(*b)).abs() <= 3),
                "frame {seq} drifted"
            );
        }
    }

    /// A frame predicting from one the decoder never had is not shown, and
    /// the key frame it asks for repairs the picture.
    #[test]
    fn a_missed_frame_asks_for_a_key_and_a_key_repairs() {
        let (mut enc, mut dec) = (Encoder::new(), Decoder::new());
        let a = frame(1, 64, 0);
        assert_eq!(send(&mut enc, &mut dec, &a, 1, false), Push::Frame);
        // Frame 2 is packed and lost.
        enc.encode(&frame(2, 64, 1), 1, 3, false).unwrap();
        let c = frame(3, 64, 2);
        assert_eq!(send(&mut enc, &mut dec, &c, 1, false), Push::NeedsKey);
        assert!(dec.needs_key());
        assert_eq!(dec.picture().unwrap().data, &a.data[..], "picture kept");
        assert_eq!(dec.last_done(), 3);
        let d = frame(4, 64, 3);
        assert_eq!(send(&mut enc, &mut dec, &d, 1, true), Push::Frame);
        assert!(!dec.needs_key());
        assert_eq!(dec.picture().unwrap().data, &d.data[..]);
    }

    #[test]
    fn a_paused_decoder_needs_a_key_to_resume() {
        let (mut enc, mut dec) = (Encoder::new(), Decoder::new());
        assert_eq!(
            send(&mut enc, &mut dec, &frame(1, 32, 0), 1, false),
            Push::Frame
        );
        dec.pause();
        assert!(dec.picture().is_none() && !dec.needs_key());
        assert_eq!(
            send(&mut enc, &mut dec, &frame(2, 32, 1), 1, false),
            Push::NeedsKey
        );
        assert_eq!(
            send(&mut enc, &mut dec, &frame(3, 32, 2), 1, true),
            Push::Frame
        );
    }

    #[test]
    fn a_size_change_is_a_key_frame() {
        let (mut enc, mut dec) = (Encoder::new(), Decoder::new());
        assert_eq!(
            send(&mut enc, &mut dec, &frame(1, 32, 0), 1, false),
            Push::Frame
        );
        let big = frame(2, 48, 0);
        assert_eq!(enc.encode(&big, 1, 3, false).unwrap().base, 0);
        enc.reset();
        assert_eq!(send(&mut enc, &mut dec, &big, 1, false), Push::Frame);
        assert_eq!(dec.picture().unwrap().data, &big.data[..]);
    }

    #[test]
    fn pieces_may_arrive_in_any_order_and_twice() {
        let mut enc = Encoder::new();
        let f = frame(5, 64, 9);
        let packed = enc.encode(&f, 1, 3, false).unwrap();
        let mut pieces = Vec::new();
        packed.for_each_piece(100, |p| pieces.push(serde_json::to_value(p).unwrap()));
        assert!(pieces.len() > 4);
        assert_eq!(pieces.len() as u32, packed.piece_count(100));
        pieces.reverse();
        let mut dec = Decoder::new();
        let n = pieces.len();
        for (i, v) in pieces.iter().enumerate() {
            let piece = Piece::deserialize(v).unwrap();
            if i == 0 {
                assert_eq!(dec.push(&piece), Push::Pending);
                assert_eq!(dec.push(&piece), Push::Stale, "a repeat");
            } else if i + 1 < n {
                assert_eq!(dec.push(&piece), Push::Pending);
            } else {
                assert_eq!(dec.push(&piece), Push::Frame);
            }
        }
        assert_eq!(dec.picture().unwrap().data, &f.data[..]);
    }

    #[test]
    fn a_newer_frame_supersedes_and_stragglers_are_dropped() {
        let (mut enc, mut dec) = (Encoder::new(), Decoder::new());
        let a = enc.encode(&frame(10, 64, 0), 1, 3, true).unwrap();
        let mut pieces = Vec::new();
        a.for_each_piece(200, |p| pieces.push(serde_json::to_value(p).unwrap()));
        assert!(pieces.len() > 2);
        let first = Piece::deserialize(&pieces[0]).unwrap();
        assert_eq!(dec.push(&first), Push::Pending);
        let b = frame(11, 64, 1);
        assert_eq!(send(&mut enc, &mut dec, &b, 1, true), Push::Frame);
        for v in &pieces[1..] {
            assert_eq!(dec.push(&Piece::deserialize(v).unwrap()), Push::Stale);
        }
        assert_eq!(dec.picture().unwrap().seq, 11);
    }

    #[test]
    fn a_restarted_sender_is_accepted() {
        let mut dec = Decoder::new();
        let big = frame(1_000_000, 32, 0);
        assert_eq!(
            send(&mut Encoder::new(), &mut dec, &big, 1, false),
            Push::Frame
        );
        let small = frame(5, 32, 4);
        assert_eq!(
            send(&mut Encoder::new(), &mut dec, &small, 1, false),
            Push::Frame
        );
        assert_eq!(dec.picture().unwrap().data, &small.data[..]);
    }

    #[test]
    fn garbage_is_refused_within_the_limits() {
        let ok = Piece {
            seq: 1,
            base: 0,
            w: 8,
            h: 8,
            total: 1,
            idx: 0,
            len: 4,
            offset: 0,
            grain: 0,
            data: "AAAAAA==",
        };
        let mut dec = Decoder::new();
        for (bad, why) in [
            (
                Piece {
                    total: 1_000_000,
                    ..ok
                },
                Refusal::Pieces,
            ),
            (Piece { idx: 1, ..ok }, Refusal::Pieces),
            (Piece { w: 50_000, ..ok }, Refusal::Size),
            (Piece { h: 0, ..ok }, Refusal::Size),
            (
                Piece {
                    len: u32::MAX,
                    ..ok
                },
                Refusal::Length,
            ),
            (Piece { offset: 5, ..ok }, Refusal::Length),
            (Piece { seq: 0, ..ok }, Refusal::Number),
            (Piece { base: 1, ..ok }, Refusal::Number),
        ] {
            assert_eq!(dec.push(&bad), Push::Refused(why), "{bad:?}");
        }
        // Text that decodes to more than the frame says it has.
        assert_eq!(
            dec.push(&Piece {
                data: "AAAAAAAAAAAA",
                ..ok
            }),
            Push::Refused(Refusal::Base64)
        );
        // Not base64 at all.
        assert_eq!(
            dec.push(&Piece {
                seq: 2,
                data: "!!!!",
                ..ok
            }),
            Push::Refused(Refusal::Base64)
        );
        // Too few bytes for the frame.
        assert_eq!(
            dec.push(&Piece {
                seq: 3,
                data: "AAA=",
                ..ok
            }),
            Push::Refused(Refusal::Incomplete)
        );
        // The right length, and not deflate.
        assert_eq!(
            dec.push(&Piece { seq: 4, ..ok }),
            Push::Refused(Refusal::Inflate)
        );
        assert!(dec.needs_key() && dec.picture().is_none());
        assert_eq!(dec.last_done(), 4);
    }

    /// A key frame whose rows claim a previous-frame filter, and a row with
    /// an unknown one, are refused, not read out of bounds.
    #[test]
    fn a_filter_the_frame_cannot_use_is_refused() {
        for filter in [Filter::Prev as u8, Filter::PrevLeft as u8, 9] {
            let (w, h) = (8usize, 4usize);
            let mut rows = vec![0u8; h * (w + 1)];
            rows[w + 1] = filter;
            let packed = miniz_oxide::deflate::compress_to_vec(&rows, 3);
            let data = B64.encode(&packed);
            let piece = Piece {
                seq: 1,
                base: 0,
                w: w as u32,
                h: h as u32,
                total: 1,
                idx: 0,
                len: packed.len() as u32,
                offset: 0,
                grain: 0,
                data: &data,
            };
            assert_eq!(
                Decoder::new().push(&piece),
                Push::Refused(Refusal::Filter),
                "filter {filter}"
            );
        }
    }

    #[test]
    fn a_header_that_changes_mid_frame_is_refused() {
        let mut enc = Encoder::new();
        let packed = enc.encode(&frame(7, 64, 0), 1, 3, false).unwrap();
        let mut dec = Decoder::new();
        let mut seen = Vec::new();
        packed.for_each_piece(100, |p| {
            let p = if p.idx == 1 { Piece { w: 32, ..p } } else { p };
            seen.push(dec.push(&p));
        });
        assert_eq!(seen[0], Push::Pending);
        assert_eq!(seen[1], Push::Refused(Refusal::Header));
        assert!(seen[2..].iter().all(|p| *p == Push::Stale));
    }

    #[test]
    fn a_frame_the_wire_cannot_carry_is_not_packed() {
        let mut enc = Encoder::new();
        assert!(enc.encode(&frame(0, 8, 0), 1, 3, false).is_none(), "seq 0");
        let short = Frame {
            data: vec![0; 5],
            ..frame(1, 8, 0)
        };
        assert!(enc.encode(&short, 1, 3, false).is_none());
        assert!(enc.encode(&frame(5, 8, 0), 1, 3, false).is_some());
        assert!(
            enc.encode(&frame(5, 8, 0), 1, 3, false).is_none(),
            "not above"
        );
        // ... and the next one is a key frame again.
        assert_eq!(enc.encode(&frame(6, 8, 0), 1, 3, false).unwrap().base, 0);
    }

    /// More pieces than the limit allows are never made: the pieces grow.
    #[test]
    fn a_large_frame_stays_inside_the_piece_limit() {
        let bytes = vec![7u8; 10_000];
        let packed = Packed {
            seq: 1,
            base: 0,
            w: 1,
            h: 1,
            grain: 0,
            bytes: &bytes,
        };
        assert!(packed.piece_count(3) <= MAX_CHUNKS);
        let (mut n, mut total) = (0u32, 0usize);
        packed.for_each_piece(3, |p| {
            assert_eq!(p.offset as usize, total);
            total += B64.decode(p.data).unwrap().len();
            n += 1;
        });
        assert_eq!((n, total), (packed.piece_count(3), 10_000));
    }

    #[test]
    fn json_shapes_are_stable_and_a_piece_borrows_its_text() {
        let mut enc = Encoder::new();
        let packed = enc.encode(&frame(9, 8, 0), 1, 3, false).unwrap();
        let mut values = Vec::new();
        packed.for_each_piece(PIECE_BYTES, |p| {
            values.push(serde_json::to_value(p).unwrap())
        });
        let v = &values[0];
        for key in ["s", "b", "w", "h", "n", "i", "l", "o", "d"] {
            assert!(v.get(key).is_some(), "{key}");
        }
        assert_eq!(v.as_object().unwrap().len(), 9, "no grain, no key for it");
        assert_eq!((v["s"].as_u64(), v["b"].as_u64()), (Some(9), Some(0)));
        // The gauge reads a piece out of the bridge's parsed JSON in place.
        let piece = Piece::read(v).unwrap();
        assert_eq!(piece.data.as_ptr(), v["d"].as_str().unwrap().as_ptr());
        assert_eq!(Decoder::new().push(&piece), Push::Frame);

        // Grain rides the header to the picture.
        let grainy = Packed {
            grain: 71,
            ..packed
        };
        let mut dec = Decoder::new();
        grainy.for_each_piece(PIECE_BYTES, |p| {
            let v = serde_json::to_value(p).unwrap();
            assert_eq!(v["z"], 71);
            assert_eq!(dec.push(&Piece::deserialize(&v).unwrap()), Push::Frame);
        });
        assert_eq!(dec.picture().unwrap().grain, 71);

        let rx: RxReport = serde_json::from_str(r#"{"seq":4}"#).unwrap();
        assert_eq!((rx.seq, rx.key, rx.source.as_str()), (4, false, ""));
        assert_eq!(
            serde_json::to_value(RxReport {
                seq: 4,
                key: true,
                source: "fo".into()
            })
            .unwrap(),
            serde_json::json!({"seq": 4, "key": true, "source": "fo"})
        );
        assert_eq!((FRAME_EVENT, RX_EVENT), ("flir.frame", "flir.rx"));
    }
}
