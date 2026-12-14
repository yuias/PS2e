//! Pixel pipeline: triangle/sprite rasterization, texture sampling,
//! alpha blending and the frame-buffer write path.
//!
//! [`Gs`] decodes a primitive into geometry plus a [`PixelPipe`] and queues
//! it in a [`Batch`]; a flush hands scanlines to [`Painter`]s, which own
//! nothing but references: the shared [`Canvas`] and CLUT, the pipe, and a
//! per-thread [`Scratch`]. A flush runs the whole queue on the worker pool
//! in two-row bands (rows `2k, 2k+1` share the 32-bit column layout's cache
//! lines): every lane walks all queued primitives in order but only touches
//! its own rows, so no two threads write the same pixel and each pixel sees
//! its primitives in program order — results are bit-identical to a serial
//! pass. Batching amortizes the pool dispatch over many primitives, which
//! is what makes the small-triangle rushes (the OSD boot towers) parallel.
//! The batch is flushed before anything else reads or writes VRAM (IMAGE
//! transfers, local copies, CLUT decodes, scanout) and a primitive whose
//! texture may alias what the queue wrote flushes first; one that samples
//! its *own* target runs inline, since it would otherwise depend on thread
//! timing.

use super::*;

/// Sprite-row bilinear weight classes, pixels each: nearest, copy (both
/// weights 0), constant-wx row, constant 2-tap vertical, constant 4-tap,
/// varying wx. Temporary tuning aid for the profile report.
#[cfg(feature = "profile")]
pub static BIL_CLASSES: [core::sync::atomic::AtomicU64; 6] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 6];

/// Texels decoded into the row cache, by texture PSM: how much decode
/// traffic the fills cause on top of `tex_samples`.
#[cfg(feature = "profile")]
pub static FILL_TEXELS: [core::sync::atomic::AtomicU64; 64] =
    [const { core::sync::atomic::AtomicU64::new(0) }; 64];

/// Interpolated per-pixel attributes.
#[derive(Clone, Copy)]
struct Frag {
    r: u32,
    g: u32,
    b: u32,
    a: u32,
    z: u32,
    /// Texel coordinates in 1/256 texel, as UV addresses them or through
    /// the STQ divide.
    u: i32,
    v: i32,
    /// Fog value (see [`Vertex::f`]).
    f: u32,
}

/// Fraction bits of an attribute plane (see [`Planes`]).
const FRAC: u32 = 30;

/// Fraction bits of a texel coordinate stepped in fixed point: 1/256 texel
/// with [`FRAC`] more bits.
const TEXEL: u32 = FRAC + 8;

/// Attributes a plane carries, in this order: R, G, B, A, F, Z, and the
/// UV texel coordinates in 1/256 texel.
const PLANES: usize = 8;
const P_F: usize = 4;
const P_Z: usize = 5;
const P_U: usize = 6;
const P_V: usize = 7;

/// A vertex's attributes in plane order.
fn plane_attrs(v: &Vertex) -> [i64; PLANES] {
    [v.r as i64, v.g as i64, v.b as i64, v.a as i64, v.f as i64, v.z as i64, v.u as i64 * 16, v.v as i64 * 16]
}

/// `ceil(n * 2^FRAC / d)` for `d > 0`, reduced to 64 bits.
///
/// Rounding up keeps a value that is exactly an integer — a texel boundary
/// on a sprite, a flat colour — exactly that integer however many rounded
/// steps are summed into it: the sum only ever overshoots, by at most one
/// unit per term. Flooring would leave it a hair below and `>> FRAC` would
/// land on the integer before.
fn fixed_div(n: i128, d: i128) -> i64 {
    (n * (1i128 << FRAC) + d - 1).div_euclid(d) as i64
}

/// Triangle attributes as planes in fixed point: at pixel
/// `(minx + n, miny + k)` an attribute is `(origin + dy*k + dx*n) >> FRAC`.
///
/// Every term is the ceiling of an exact i128 value reduced mod 2^64 and
/// the sums wrap, so the result is the i128 sum mod 2^64. That sum is at
/// most `1 + n + k` units (2^-17 at a 4096-pixel extent) above the exact
/// plane value, which at a covered pixel lies in the vertices' range — at
/// most 2^62 for Z — so it fits and the wrapped sum is the true one,
/// however far out an origin at the bounding box corner or a sliver's
/// slope lands. The overshoot is below the finest step a sprite or an
/// axis-aligned quad can have (1/2^16 of a unit), so it only moves values
/// of general triangles that sit just under an integer. Stepping along a row and evaluating
/// the closed form are the same integer sums, so every loop sees the same
/// value at the same pixel.
#[derive(Clone, Copy)]
struct Planes<const N: usize = PLANES> {
    origin: [i64; N],
    dx: [i64; N],
    dy: [i64; N],
}

impl<const N: usize> Planes<N> {
    /// Planes through the attributes `va` of the vertices (wound positive,
    /// `area` > 0), with the edge functions `w` at the origin pixel's
    /// sample and their per-pixel steps `ex`, `ey` as in [`TriGeom`].
    fn tri(va: [[i64; N]; 3], area: i64, w: [i64; 3], ex: [i64; 3], ey: [i64; 3]) -> Self {
        let sum = |k: [i64; 3], i: usize| -> i128 { (0..3).map(|j| k[j] as i128 * va[j][i] as i128).sum() };
        let area = area as i128;
        let mut p = Planes { origin: [0; N], dx: [0; N], dy: [0; N] };
        for i in 0..N {
            p.origin[i] = fixed_div(sum(w, i), area);
            p.dx[i] = fixed_div(sum(ex, i), area);
            p.dy[i] = fixed_div(sum(ey, i), area);
        }
        p
    }

    /// The attributes at the first pixel of row `k`.
    #[inline(always)]
    fn row(&self, k: i64) -> [i64; N] {
        let mut acc = self.origin;
        for i in 0..N {
            acc[i] = acc[i].wrapping_add(self.dy[i].wrapping_mul(k));
        }
        acc
    }
}

/// Step fixed-point attributes `n` pixels along a row.
#[inline(always)]
fn plane_step<const N: usize>(acc: &mut [i64; N], d: &[i64; N], n: i64) {
    for i in 0..N {
        acc[i] = acc[i].wrapping_add(d[i].wrapping_mul(n));
    }
}

/// An 8-bit attribute out of fixed point. The rounded slopes can leave an
/// edge pixel a unit outside the vertices' range, hence the clamp.
#[inline(always)]
fn plane_u8(acc: i64) -> u32 {
    (acc >> FRAC).clamp(0, 255) as u32
}

#[inline(always)]
fn plane_z(acc: i64) -> u32 {
    (acc >> FRAC).clamp(0, u32::MAX as i64) as u32
}

#[inline(always)]
fn plane_uv(acc: i64) -> i32 {
    (acc >> FRAC).clamp(-UV_LIMIT as i64, UV_LIMIT as i64) as i32
}

/// The fragment at `acc`, texel coordinates as UV addresses them.
#[inline(always)]
fn plane_frag(acc: &[i64; PLANES]) -> Frag {
    Frag {
        r: plane_u8(acc[0]),
        g: plane_u8(acc[1]),
        b: plane_u8(acc[2]),
        a: plane_u8(acc[3]),
        f: plane_u8(acc[P_F]),
        z: plane_z(acc[P_Z]),
        u: plane_uv(acc[P_U]),
        v: plane_uv(acc[P_V]),
    }
}

/// S, T and Q of a primitive quantized to integers, one exponent per
/// attribute shared by its vertices (value = mantissa * 2^-e), so that
/// they interpolate as planes and divide in integers. The largest
/// magnitude lands in [2^29, 2^30]: an f32 keeps 24 bits, so a vertex
/// value within 2^6 of the largest is exact and the rest lose bits below
/// 2^-30 of the largest, rounded half away from zero. Non-finite values
/// read as 0. Works on the bits: it runs for every STQ primitive.
fn quant<const N: usize>(v: [f32; N]) -> ([i64; N], i32) {
    // |x| as significand * 2^p, and floor(log2 |x|).
    let split = |x: f32| -> (i64, i32, i32) {
        let b = x.to_bits() & 0x7FFF_FFFF;
        let ex = (b >> 23) as i32;
        if ex == 0 {
            (b as i64, -149, 31 - b.leading_zeros() as i32 - 149)
        } else {
            ((b & 0x7F_FFFF | 0x80_0000) as i64, ex - 150, ex - 127)
        }
    };
    let top = v.iter().filter(|x| x.is_finite() && **x != 0.0).map(|x| split(*x).2).max();
    let Some(top) = top else {
        return ([0; N], 0);
    };
    let e = 29 - top;
    let fix = |x: f32| -> i64 {
        if !x.is_finite() {
            return 0;
        }
        let (sig, p, _) = split(x);
        let sh = p + e;
        let mag = if sh >= 0 {
            sig << sh
        } else if sh > -40 {
            (sig + (1 << (-sh - 1))) >> -sh
        } else {
            0
        };
        if x < 0.0 { -mag } else { mag }
    };
    (v.map(fix), e)
}

/// `x * 2^sh` for `sh >= 0` while it stays below 2^126 in magnitude.
#[inline(always)]
fn shl_i128(x: i128, sh: i32) -> Option<i128> {
    if x == 0 || (sh as u32) + 2 <= x.unsigned_abs().leading_zeros() { Some(x << sh) } else { None }
}

/// `floor(n * 2^sh / d)` for `d > 0`, saturated at [`UV_LIMIT`].
#[inline(always)]
fn uv_div(n: i128, d: i128, sh: i32) -> i32 {
    let lim = UV_LIMIT as i128;
    // A hardware 64-bit divide whenever both sides fit; same quotient.
    let div = |n: i128, d: i128| -> i128 {
        match (i64::try_from(n), i64::try_from(d)) {
            (Ok(n), Ok(d)) => n.div_euclid(d) as i128,
            _ => n.div_euclid(d),
        }
    };
    let q = if sh >= 0 {
        match shl_i128(n, sh) {
            Some(n) => div(n, d),
            // Past 2^126 over a divisor below 2^62: far beyond the limit.
            None => n.signum() * lim,
        }
    } else {
        match shl_i128(d, -sh) {
            Some(d) => div(n, d),
            // A divisor past 2^126 over |n| below 2^80.
            None => -((n < 0) as i128),
        }
    };
    q.clamp(-lim, lim) as i32
}

/// Fraction bits S and Q drop before the per-pixel divide, so that it
/// fits in 64 bits: 2^-14 of a mantissa unit, 2^-44 of the largest value.
const STQ_DROP: u32 = 16;

/// The texel coordinate `floor(S * size * 256 / Q)` in 1/256 texel of S
/// and Q in fixed point ([`FRAC`] bits over their [`quant`] exponents),
/// less [`STQ_DROP`] bits. Q = 0 reads as 1.0, as a Q under 1e-9 did in
/// float; so does a Q that drops to 0.
#[inline(always)]
fn stq_coord(s: i64, q: i64, es: i32, eq: i32, size: u32) -> i32 {
    let (s, q) = if q < 0 { (s.wrapping_neg(), q.wrapping_neg()) } else { (s, q) };
    let (s, q) = (s >> STQ_DROP, q >> STQ_DROP);
    let a = eq - es;
    // Every pixel addressed by STQ comes through here: stay in 64 bits
    // while the numerator fits (floor(floor(n / 2^b) / q) = floor(n / (2^b q))).
    if q != 0 && size <= 1 << 10 && s.unsigned_abs() < 1 << 44 {
        let n = s * (size as i64 * 256);
        let num = if a >= 0 {
            if a + 2 > n.unsigned_abs().leading_zeros() as i32 && n != 0 {
                None
            } else {
                Some(n << a.min(62))
            }
        } else {
            Some(n >> (-a).min(63))
        };
        if let Some(num) = num {
            return num.div_euclid(q).clamp(-UV_LIMIT as i64, UV_LIMIT as i64) as i32;
        }
    }
    let n = s as i128 * (size as i128 * 256);
    if q == 0 {
        return uv_div(n, 1, -(es + (FRAC - STQ_DROP) as i32));
    }
    uv_div(n, q as i128, a)
}

/// Both texel coordinates of S, T, Q in fixed point with exponents `exp`.
#[inline(always)]
fn stq_coords(stq: &[i64; 3], exp: [i32; 3], ti: &TexInfo) -> (i32, i32) {
    (stq_coord(stq[0], stq[2], exp[0], exp[2], ti.tw), stq_coord(stq[1], stq[2], exp[1], exp[2], ti.th))
}

/// The texel coordinate `(num + dnum * k) * size * 256 * 2^sh / den`
/// (`den != 0`), linear in `k`, as a plane: its value at `k = 0` and its
/// step, 1/256 texel with [`FRAC`] fraction bits, each rounded up as in
/// [`fixed_div`] so a coordinate on a texel boundary stays on it. Over
/// `lo..=hi` the plane is what [`plane_uv`] reads; where the coordinate
/// leaves [`UV_LIMIT`] there, the plane runs between the saturated values
/// at the two ends instead.
fn stq_line(num: i128, dnum: i128, den: i128, sh: i32, size: u32, lo: i64, hi: i64) -> (i64, i64) {
    let (num, dnum, den) = if den < 0 { (-num, -dnum, -den) } else { (num, dnum, den) };
    let scale = size as i128 * 256;
    let (num, dnum) = (num * scale, dnum * scale);
    let exact = || -> Option<(i128, i128)> {
        let ceil = |n: i128| -> Option<i128> {
            let sh = sh + FRAC as i32;
            let (n, d) = if sh >= 0 { (shl_i128(n, sh)?, den) } else { (n, shl_i128(den, -sh)?) };
            Some((n + d - 1).div_euclid(d))
        };
        let (o, d) = (ceil(num)?, ceil(dnum)?);
        let lim = ((UV_LIMIT - 1) as i128) << FRAC;
        for k in [lo, hi] {
            if d.checked_mul(k as i128)?.checked_add(o)?.abs() > lim {
                return None;
            }
        }
        Some((o, d))
    };
    if let Some((o, d)) = exact() {
        return (o as i64, d as i64);
    }
    let end = |k: i64| uv_div(num + dnum * k as i128, den, sh) as i64;
    let (a, b) = (end(lo), end(hi));
    let d = if hi > lo { fixed_div((b - a) as i128, (hi - lo) as i128) } else { 0 };
    ((a << FRAC).wrapping_sub(d.wrapping_mul(lo)), d)
}

/// How a span addresses the texture.
#[derive(Clone, Copy)]
enum SpanUv {
    /// U and V linear along the span — UV addressing, or STQ with Q
    /// constant along it: at the current pixel and their steps, 1/256
    /// texel with [`FRAC`] fraction bits.
    Linear { u: i64, du: i64, v: i64, dv: i64 },
    /// STQ with Q varying: S, T, Q at the current pixel and their steps,
    /// divided per pixel.
    Divide { stq: [i64; 3], d: [i64; 3], exp: [i32; 3] },
}

impl SpanUv {
    /// STQ at the first pixel of a span of `span + 1` pixels, with steps
    /// `d` and exponents `exp`.
    fn stq(stq: [i64; 3], d: &[i64; 3], exp: [i32; 3], span: i64, ti: &TexInfo) -> Self {
        if d[2] != 0 {
            return SpanUv::Divide { stq, d: *d, exp };
        }
        // The same numbers stq_coord divides, with Q = 0 as 1.0.
        let [es, et, eq] = exp;
        let (den, su, sv) = if stq[2] == 0 {
            (1, -es - FRAC as i32, -et - FRAC as i32)
        } else {
            (stq[2] as i128, eq - es, eq - et)
        };
        let (u, du) = stq_line(stq[0] as i128, d[0] as i128, den, su, ti.tw, 0, span);
        let (v, dv) = stq_line(stq[1] as i128, d[1] as i128, den, sv, ti.th, 0, span);
        SpanUv::Linear { u, du, v, dv }
    }

    #[inline(always)]
    fn uv(&self, ti: &TexInfo) -> (i32, i32) {
        match self {
            SpanUv::Linear { u, v, .. } => (plane_uv(*u), plane_uv(*v)),
            SpanUv::Divide { stq, exp, .. } => stq_coords(stq, *exp, ti),
        }
    }

    #[inline(always)]
    fn step(&mut self, n: i64) {
        match self {
            SpanUv::Linear { u, du, v, dv } => {
                *u = u.wrapping_add(du.wrapping_mul(n));
                *v = v.wrapping_add(dv.wrapping_mul(n));
            }
            SpanUv::Divide { stq, d, .. } => plane_step(stq, d, n),
        }
    }
}

/// Per-thread rasterization state.
pub(super) struct Scratch {
    /// Decoded texture rows (see `Painter::fill_tex_row`).
    tex_rows: [TexRow; 2],
    /// Prefiltered texel run for constant-weight bilinear sprite rows.
    filtered: Vec<u32>,
    pixels: u64,
    tex_samples: [u64; 64],
}

impl Default for Scratch {
    fn default() -> Self {
        Self { tex_rows: Default::default(), filtered: Vec::new(), pixels: 0, tex_samples: [0; 64] }
    }
}

/// The software rasterizer's own state, next to what it shares with the
/// rest of [`Gs`] (local memory, the CLUT unit, the statistics).
#[derive(Serialize, Deserialize)]
pub(super) struct SoftRaster {
    /// Internal-2x overlay: a 4x-size shadow of local memory in the same
    /// page/block layout at doubled coordinates (`bp*4, bw*2, x*2, y*2`).
    /// Primitives are rasterized into it at true 2x, transfers land as 2x2
    /// duplicates, and scanout reads it instead of local memory. Local
    /// memory stays the source of truth for everything the emulated
    /// software can observe.
    overlay: Option<Canvas>,
    /// Scratch for the GS thread and for the worker-pool bands (empty
    /// pool = never split).
    #[serde(skip)]
    scratch: Scratch,
    #[serde(skip, default = "lane_pool")]
    pub(super) pool: Vec<Scratch>,
    /// Decoded primitives queued for one parallel pass.
    #[serde(skip)]
    batch: Batch,
    /// Decoded palettes, one block per setup the queue still needs. A
    /// single block would have to be rewritten whenever the palette
    /// changed, and every rewrite would have to flush the queue that
    /// references it — which a mission second asks for a million times.
    /// Not state: a load starts with it empty.
    #[serde(skip)]
    clut: ClutPool,
    /// Draw everything through the per-pixel pipeline, bypassing the
    /// specialised row loops, which must give the same pixels.
    #[serde(skip)]
    pub(super) generic_only: bool,
}

impl Default for SoftRaster {
    fn default() -> Self {
        Self {
            overlay: None,
            scratch: Scratch::default(),
            pool: lane_pool(),
            batch: Batch::default(),
            clut: ClutPool::default(),
            generic_only: false,
        }
    }
}

/// Per-lane scratch, as a fresh rasterizer builds it (a state load
/// restores it rather than carrying it).
fn lane_pool() -> Vec<Scratch> {
    if cfg!(feature = "threads") {
        (0..PARALLEL_LANES).map(|_| Scratch::default()).collect()
    } else {
        Vec::new()
    }
}

/// Rows a task handles: `py` in `start..end` with `(py >> 1) % lanes ==
/// lane` — two-row bands so a 32-bit column pair never straddles tasks.
#[derive(Clone, Copy)]
struct Rows {
    start: i32,
    end: i32,
    lane: usize,
    lanes: usize,
}

impl Rows {
    fn all(start: i32, end: i32) -> Self {
        Self { start, end, lane: 0, lanes: 1 }
    }
    fn iter(self) -> impl Iterator<Item = i32> {
        (self.start..self.end).filter(move |py| self.lanes == 1 || ((py >> 1) as usize) % self.lanes == self.lane)
    }
}

/// Decoded palettes for the primitives a batch holds.
///
/// A queued primitive names a block here rather than carrying its own copy,
/// so switching palette mid-batch costs a block instead of a flush. Blocks
/// stay live until the batch is drawn; `reset` then frees them all at once.
pub(super) struct ClutPool {
    /// `SLOTS` blocks of 512 entries. 512 because a 4-bit texture's CSA
    /// selects a 16-entry window anywhere in the CLUT.
    data: Vec<u32>,
    /// Lookup key per block, or `u64::MAX` for one that may not be reused
    /// (its palette's memory has changed since it was decoded).
    keys: Vec<u64>,
    used: usize,
}

/// Blocks a single batch may use before it has to be drawn. A mission frame
/// alternates a few dozen palettes; this is well clear of that at 512 KiB.
const CLUT_SLOTS: usize = 128;
const CLUT_ENTRIES: usize = 512;

impl Default for ClutPool {
    fn default() -> Self {
        Self {
            data: vec![0; CLUT_SLOTS * CLUT_ENTRIES],
            keys: vec![u64::MAX; CLUT_SLOTS],
            used: 0,
        }
    }
}

impl ClutPool {
    /// The block starting at `off`, as the pixel paths index it.
    #[inline(always)]
    fn block(&self, off: usize) -> &[u32] {
        &self.data[off..off + CLUT_ENTRIES]
    }

    /// Forget every block. Called once the batch referencing them is drawn.
    fn reset(&mut self) {
        self.used = 0;
        self.keys.fill(u64::MAX);
    }

    /// Stop handing out matches without disturbing blocks in use: their
    /// palettes' memory has changed, so a later primitive wanting the same
    /// setup has to decode it again into a block of its own.
    fn forget_keys(&mut self) {
        self.keys[..self.used].fill(u64::MAX);
    }

    fn find(&self, key: u64) -> Option<usize> {
        self.keys[..self.used].iter().position(|&k| k == key).map(|i| i * CLUT_ENTRIES)
    }

    fn alloc(&mut self, key: u64) -> Option<usize> {
        if self.used == CLUT_SLOTS {
            return None;
        }
        let slot = self.used;
        self.used += 1;
        self.keys[slot] = key;
        Some(slot * CLUT_ENTRIES)
    }
}

/// Pixels a batch must cover before its flush is split across threads.
pub(super) const PARALLEL_MIN_PIXELS: i64 = 4096;
/// Bands (tasks) a flush is cut into.
pub(super) const PARALLEL_LANES: usize = 14;
/// Pixel estimate that triggers a batch flush on its own.
const BATCH_MAX_PIXELS: i64 = 1 << 20;

/// A primitive as the vertex kick hands it over: vertices only, before any
/// rasterizer setup.
#[derive(Clone, Copy)]
enum Shape {
    Line { a: Vertex, b: Vertex, gouraud: bool },
    Sprite { v0: Vertex, v1: Vertex },
    /// Wound positive.
    Tri { a: Vertex, b: Vertex, c: Vertex },
}

impl Shape {
    /// The same shape in the overlay's doubled coordinate space.
    fn scaled(self) -> Self {
        let s = SoftRaster::scale_vertex;
        match self {
            Shape::Line { a, b, gouraud } => Shape::Line { a: s(a), b: s(b), gouraud },
            Shape::Sprite { v0, v1 } => Shape::Sprite { v0: s(v0), v1: s(v1) },
            Shape::Tri { a, b, c } => Shape::Tri { a: s(a), b: s(b), c: s(c) },
        }
    }
}

/// Queued primitive geometry (decoded, self-contained).
enum Prim {
    Tri(TriGeom),
    Sprite(SpriteGeom),
    Line(LineGeom),
}

struct Queued {
    pipe: PixelPipe,
    prim: Prim,
    start: i32,
    end: i32,
    /// Internal-2x twin: drawn into the overlay canvas in 2x coordinates.
    hi: bool,
}

/// Primitives decoded and queued for one parallel rasterization pass.
#[derive(Default)]
pub(super) struct Batch {
    queued: Vec<Queued>,
    /// Bounding-box pixel estimate of the queue.
    px: i64,
    /// Merged block ranges the queue writes (frame and Z), for the
    /// read-after-write flush test, each tagged with the buffer that wrote
    /// it (see [`Write`]).
    writes: Vec<Write>,
    /// Merged block ranges the queue samples as texture, for the
    /// write-after-read flush test.
    reads: Vec<(u32, u32)>,
}

/// A block range the queue writes, and the buffer whose addressing produced
/// it. A parallel flush bands rows by `py` alone, so two buffers that share
/// memory at different bases put one pixel in two different bands: the
/// lanes then write it in an order nobody controls. Ranges that overlap
/// under different `(base, bw)` therefore cannot share a batch.
struct Write {
    start: u32,
    end: u32,
    base: u32,
    bw: u32,
}

impl Batch {
    fn note_write(&mut self, r: std::ops::Range<u32>, base: u32, bw: u32) {
        for w in self.writes.iter_mut() {
            if w.base == base && w.bw == bw && r.start <= w.end && w.start <= r.end {
                w.start = w.start.min(r.start);
                w.end = w.end.max(r.end);
                return;
            }
        }
        self.writes.push(Write { start: r.start, end: r.end, base, bw });
    }

    fn note_read(&mut self, r: std::ops::Range<u32>) {
        for t in self.reads.iter_mut() {
            if r.start <= t.1 && t.0 <= r.end {
                t.0 = t.0.min(r.start);
                t.1 = t.1.max(r.end);
                return;
            }
        }
        self.reads.push((r.start, r.end));
    }

    /// Would this read see memory the queue already wrote?
    fn after_write(&self, r: &std::ops::Range<u32>) -> bool {
        self.writes.iter().any(|w| r.start < w.end && w.start < r.end)
    }

    /// Would this write disturb memory the queue already sampled? A lane
    /// replays the whole queue for its own rows, so a later primitive's
    /// write reaches an earlier primitive's read as soon as the two land in
    /// different bands — the batch has to be split between them.
    fn before_read(&self, r: &std::ops::Range<u32>) -> bool {
        self.reads.iter().any(|t| r.start < t.1 && t.0 < r.end)
    }

    /// Would this write land on memory the queue already writes through a
    /// different row mapping?
    fn aliases(&self, r: &std::ops::Range<u32>, base: u32, bw: u32) -> bool {
        self.writes
            .iter()
            .any(|w| (w.base != base || w.bw != bw) && r.start < w.end && w.start < r.end)
    }
}

/// Line geometry: the DDA re-derives everything else per step.
struct LineGeom {
    a: Vertex,
    b: Vertex,
    gouraud: bool,
    steps: i32,
}

/// Sprite geometry needed per scanline.
#[derive(Clone, Copy)]
struct SpriteGeom {
    /// Texel u at pixel column 0 and its per-column step, and v at pixel
    /// row 0 and its per-row step: 1/256 texel with FRAC more bits. STQ
    /// is linear too, Q being the second vertex's for the whole sprite.
    u_org: i64,
    u_dx: i64,
    v_org: i64,
    v_dy: i64,
    pxa: i32,
    pxb: i32,
    v1: Vertex,
}

/// Triangle geometry needed per scanline.
#[derive(Clone, Copy)]
struct TriGeom {
    minx: i32,
    maxx: i32,
    miny: i32,
    /// Edge functions at the top-left sample and their per-pixel steps.
    w0: i64,
    w1: i64,
    w2: i64,
    dx: [i64; 3],
    dy: [i64; 3],
    /// R, G, B, A, F, Z and UV in fixed point.
    planes: Planes,
    /// S, T and Q in fixed point over their [`quant`] exponents `stq_exp`
    /// (zero unless the triangle addresses by STQ).
    stq: Planes<3>,
    stq_exp: [i32; 3],
}

impl Gs {
    pub(super) fn draw_point(&mut self) {
        let _p = crate::prof::scope(crate::prof::Slot::GsDraw);
        let v = self.vq[0];
        let env = self.draw_env();
        let (raster, mut host) = self.raster_host();
        raster.draw_point(&mut host, env, v);
        self.prims_drawn += 1;
    }

    /// Rasterize a line with a pixel-step DDA over the major axis. As on
    /// hardware the end point's pixel is not drawn, so the joints of a
    /// strip land exactly once — the PS2 logo's additive wireframe counts
    /// on that. Attributes interpolate (or stick to the second vertex's
    /// colour when shading is flat), and pixels go through the generic
    /// per-pixel pipeline.
    pub(super) fn draw_line(&mut self) {
        let _p = crate::prof::scope(crate::prof::Slot::GsDraw);
        self.log_target(self.prim, "line", 2);
        let (a, b) = (self.vq[0], self.vq[1]);
        let env = self.draw_env();
        tracing::trace!(target: "ps2_core::gs::line",
            v0 = format_args!("({},{},z={:#x})", a.x as f32 / 16.0, a.y as f32 / 16.0, a.z),
            v1 = format_args!("({},{})", b.x as f32 / 16.0, b.y as f32 / 16.0),
            rgba = format_args!("{},{},{},{}", b.r, b.g, b.b, b.a),
            prim = format_args!("{:#x}", self.prim),
            fbp = (self.ctx[((self.prim >> 9) & 1) as usize].frame & 0x1FF) * 32,
            "line");
        let gouraud = self.prim & 8 != 0;
        let (raster, mut host) = self.raster_host();
        if raster.draw(&mut host, env, Shape::Line { a, b, gouraud }) {
            self.prims_drawn += 1;
        }
    }

    pub(super) fn draw_sprite(&mut self) {
        let _p = crate::prof::scope(crate::prof::Slot::GsDraw);
        let v0 = self.vq[0];
        let v1 = self.vq[1];
        let (x0, x1) = (v0.x.min(v1.x), v0.x.max(v1.x));
        let (y0, y1) = (v0.y.min(v1.y), v0.y.max(v1.y));
        // 12.4 in, pixels out: draw [x0, x1) rounding up from the left, so
        // a pixel is covered when its own coordinate is inside the sprite.
        let px0 = (x0 + 15) >> 4;
        let px1 = (x1 + 15) >> 4;
        let py0 = (y0 + 15) >> 4;
        let py1 = (y1 + 15) >> 4;
        let attrs = self.attrs();
        let tme = attrs & (1 << 4) != 0;
        self.prims_drawn += 1;
        if tme {
            self.prims_textured += 1;
        }
        self.log_target(attrs, "sprite", 2);
        if px1 - px0 <= 24 && py1 - py0 <= 24 {
            self.log_small_prim("sprite", attrs, px1 - px0, py1 - py0, &v0, &v1);
        }
        let env = self.draw_env();
        let (raster, mut host) = self.raster_host();
        raster.draw(&mut host, env, Shape::Sprite { v0, v1 });
    }

    pub(super) fn draw_triangle(&mut self, i0: usize, i1: usize, i2: usize) {
        let _p = crate::prof::scope(crate::prof::Slot::GsDraw);
        let (v0, v1, v2) = (self.vq[i0], self.vq[i1], self.vq[i2]);
        self.prims_drawn += 1;
        let attrs = self.attrs();
        if attrs & (1 << 4) != 0 {
            self.prims_textured += 1;
        }
        self.log_target(attrs, "triangle", 3);
        // 12.4 edge functions; area in 8.8.
        let area = edge(v0.x, v0.y, v1.x, v1.y, v2.x, v2.y);
        if area == 0 {
            return;
        }
        let (a, b, c) = if area < 0 {
            (v0, v2, v1)
        } else {
            (v0, v1, v2)
        };
        let minx = (a.x.min(b.x).min(c.x) >> 4).max(0);
        let maxx = ((a.x.max(b.x).max(c.x) + 15) >> 4).min(4095);
        let miny = (a.y.min(b.y).min(c.y) >> 4).max(0);
        let maxy = ((a.y.max(b.y).max(c.y) + 15) >> 4).min(4095);
        if maxx - minx <= 24 && maxy - miny <= 24 {
            self.log_small_prim("triangle", attrs, maxx - minx, maxy - miny, &a, &b);
        }
        let env = self.draw_env();
        let (raster, mut host) = self.raster_host();
        raster.draw(&mut host, env, Shape::Tri { a, b, c });
    }

    /// Bring-up aid: describe each distinct render-target setup once.
    fn log_target(&mut self, attrs: u64, kind: &str, n: usize) {
        let ctx = self.ctx[((attrs >> 9) & 1) as usize];
        let key = ctx.frame ^ ctx.zbuf.rotate_left(13) ^ ctx.test.rotate_left(29) ^ ctx.scissor.rotate_left(43) ^ 0x5A5A;
        if self.seen_targets.len() >= 4096 && !self.seen_targets.contains_key(&key) {
            return;
        }
        let count = self.seen_targets.entry(key).or_insert(0);
        if *count >= 4 {
            return;
        }
        *count += 1;
        let xy = |v: &Vertex| format!("({},{},z={:#x})", v.x as f32 / 16.0, v.y as f32 / 16.0, v.z);
        let verts: Vec<String> = self.vq[..n].iter().map(xy).collect();
        tracing::debug!(target: "ps2_core::gs::target",
            kind,
            verts = verts.join(" "),
            prim = format_args!("{:#x}", attrs),
            tex0 = format_args!("{:#x}", ctx.tex0),
            fbp = (ctx.frame & 0x1FF) * 32,
            fbw = (ctx.frame >> 16) & 0x3F,
            fpsm = format_args!("{:#04x}", (ctx.frame >> 24) & 0x3F),
            fbmsk = format_args!("{:#010x}", ctx.frame >> 32),
            zbp = (ctx.zbuf & 0x1FF) * 32,
            zpsm = format_args!("{:#04x}", (ctx.zbuf >> 24) & 0xF),
            zmsk = (ctx.zbuf >> 32) & 1,
            test = format_args!("{:#x}", ctx.test),
            scissor = format_args!("{}..{} x {}..{}", ctx.scissor & 0x7FF, (ctx.scissor >> 16) & 0x7FF, (ctx.scissor >> 32) & 0x7FF, (ctx.scissor >> 48) & 0x7FF),
            xyoff = format_args!("{},{}", (ctx.xyoffset & 0xFFFF) >> 4, ((ctx.xyoffset >> 32) & 0xFFFF) >> 4),
            "render target");
    }

    /// Bring-up aid: describe small primitives (particles, glyphs) once per
    /// distinct texture/blend setup.
    fn log_small_prim(&mut self, kind: &str, attrs: u64, w: i32, h: i32, v0: &Vertex, v1: &Vertex) {
        let ctx = self.ctx[((attrs >> 9) & 1) as usize];
        let key = ctx.tex0 ^ (attrs << 1) ^ ctx.alpha.rotate_left(17) ^ ctx.test.rotate_left(40);
        if self.seen_tex0.len() >= 4096 || !self.seen_tex0.insert(key) {
            return;
        }
        tracing::debug!(target: "ps2_core::gs::small",
            kind, w, h,
            tme = (attrs >> 4) & 1,
            abe = (attrs >> 6) & 1,
            fst = (attrs >> 8) & 1,
            tex0 = format_args!("{:#018x}", ctx.tex0),
            alpha = format_args!("{:#x}", ctx.alpha),
            test = format_args!("{:#x}", ctx.test),
            rgba0 = format_args!("{},{},{},{}", v0.r, v0.g, v0.b, v0.a),
            rgba1 = format_args!("{},{},{},{}", v1.r, v1.g, v1.b, v1.a),
            uv0 = format_args!("{},{}", v0.u as f32 / 16.0, v0.v as f32 / 16.0),
            uv1 = format_args!("{},{}", v1.u as f32 / 16.0, v1.v as f32 / 16.0),
            st0 = format_args!("{},{},{}", v0.s, v0.t, v0.q),
            "small prim");
    }

    /// TEX1's mipmap level for this primitive, and the filter that goes
    /// with it.
    ///
    /// Only the fixed-LOD form is modelled. `LCM = 1` makes the LOD the K
    /// field outright, so the level is constant over the primitive and can
    /// be folded into [`TexInfo`] instead of costing anything per pixel --
    /// which is how every mipmapped draw seen so far picks its distance
    /// ring. `LCM = 0` derives the LOD from Q per pixel; nothing needs it
    /// yet, so it stays at level 0.
    fn mip_select(ctx: &Context) -> (u32, bool) {
        let tex1 = ctx.tex1;
        let mmag = (tex1 >> 5) & 1 != 0;
        let mxl = ((tex1 >> 2) & 7) as i32;
        let mmin = ((tex1 >> 6) & 7) as u32;
        // Without a mipmap chain MMAG decides for every sample, as it did
        // before levels existed: minification alone is not modelled.
        if mxl == 0 || mmin < 2 {
            return (0, mmag);
        }
        if tex1 & 1 == 0 {
            warn_once(&MIP_LCM, "TEX1 LCM=0 (LOD computed from Q) is not modelled; sampling level 0");
            return (0, mmag);
        }
        if tex1 & (1 << 9) == 0 {
            warn_once(&MIP_MTBA, "TEX1 MTBA=0 (explicit MIPTBP1/2 bases) is not modelled; sampling level 0");
            return (0, mmag);
        }
        // K is signed 12-bit in 1/16 LOD units. The MIPMAP_NEAREST filters
        // round to a level; the MIPMAP_LINEAR ones blend two, and taking
        // the lower of the pair is the approximation here.
        let k = ((((tex1 >> 32) & 0xFFF) as i32) << 20) >> 20;
        let level = if mmin == 2 || mmin == 4 { (k + 8) >> 4 } else { k >> 4 };
        if mmin == 3 || mmin == 5 {
            warn_once(&MIP_BLEND, "TEX1 MMIN blends two levels; sampling the lower one");
        }
        let level = level.clamp(0, mxl) as u32;
        // MMAG applies where the texture is magnified, which for a fixed
        // LOD means level 0; below it the MMIN filter decides.
        (level, if level == 0 { mmag } else { matches!(mmin, 1 | 4 | 5) })
    }

    /// Decode the drawing environment for the current context once per
    /// primitive; the per-pixel path only reads it.
    fn draw_env(&self) -> DrawEnv {
        let attrs = self.attrs();
        let ctx = self.ctx[((attrs >> 9) & 1) as usize];
        let test = ctx.test;
        let (level, bilinear) = Self::mip_select(&ctx);
        let tex = TexInfo::new(&ctx, self.texa, level);
        DrawEnv {
            kind: (self.prim & 7) as u8,
            scx0: (ctx.scissor & 0x7FF) as i32,
            scx1: ((ctx.scissor >> 16) & 0x7FF) as i32,
            scy0: ((ctx.scissor >> 32) & 0x7FF) as i32,
            scy1: ((ctx.scissor >> 48) & 0x7FF) as i32,
            tme: attrs & (1 << 4) != 0,
            fst: attrs & (1 << 8) != 0,
            abe: attrs & (1 << 6) != 0,
            fge: attrs & (1 << 5) != 0,
            fogcol: (self.fogcol & 0xFF_FFFF) as u32,
            tfx: ((ctx.tex0 >> 35) & 3) as u8,
            tcc: ctx.tex0 & (1 << 34) != 0,
            bilinear,
            tex,
            ate: test & 1 != 0,
            atst: ((test >> 1) & 7) as u8,
            aref: ((test >> 4) & 0xFF) as u32,
            afail: ((test >> 12) & 3) as u8,
            zte: test & (1 << 16) != 0,
            ztst: ((test >> 17) & 3) as u8,
            zbp: ((ctx.zbuf & 0x1FF) * 32) as u32,
            zmsk: ctx.zbuf & (1 << 32) != 0,
            // Z buffer depth: PSMZ32 keeps 32 bits, PSMZ24 24, PSMZ16(S) 16;
            // the upper bits of the stored word belong to whatever else
            // shares the memory (Amagami parks 8-bit textures over its Z24
            // buffer).
            zmask: match (ctx.zbuf >> 24) & 0xF {
                0x0 => u32::MAX,
                0x1 => 0x00FF_FFFF,
                _ => 0xFFFF,
            },
            fbp: ((ctx.frame & 0x1FF) * 32) as u32,
            fbw: ((ctx.frame >> 16) & 0x3F) as u32,
            fb24: ((ctx.frame >> 24) & 0x3F) as u32 == PSMCT24,
            fbmsk: (ctx.frame >> 32) as u32,
            blend_a: (ctx.alpha & 3) as u8,
            blend_b: ((ctx.alpha >> 2) & 3) as u8,
            blend_c: ((ctx.alpha >> 4) & 3) as u8,
            blend_d: ((ctx.alpha >> 6) & 3) as u8,
            blend_fix: ((ctx.alpha >> 32) & 0xFF) as u32,
        }
    }
}

/// What [`SoftRaster`] borrows from the rest of [`Gs`] for one call: local
/// memory it draws into and samples, the CLUT unit palettes are decoded
/// from, and the statistics it counts into.
pub(super) struct Host<'a> {
    pub(super) canvas: &'a Canvas,
    pub(super) clut_unit: &'a mut clut::Unit,
    pub(super) pixels_shaded: &'a mut u64,
    pub(super) prims_split: &'a mut u64,
    pub(super) tex_psm_hist: &'a mut [u64; 64],
}

impl Gs {
    /// The rasterizer, split off from what it borrows.
    fn raster_host(&mut self) -> (&mut SoftRaster, Host<'_>) {
        let host = Host {
            canvas: &self.canvas,
            clut_unit: &mut self.clut_unit,
            pixels_shaded: &mut self.pixels_shaded,
            prims_split: &mut self.prims_split,
            tex_psm_hist: &mut self.tex_psm_hist,
        };
        (&mut self.raster, host)
    }

    pub(super) fn flush_batch(&mut self) {
        let (raster, mut host) = self.raster_host();
        raster.flush_batch(&mut host);
    }

    pub(super) fn clut_write(&mut self, tex0: u64) {
        let (raster, mut host) = self.raster_host();
        raster.clut_write(&mut host, tex0);
    }

    pub(super) fn clut_memory_changing(&mut self) {
        let (raster, mut host) = self.raster_host();
        raster.clut_memory_changing(&mut host);
    }
}

impl SoftRaster {
    pub(super) fn internal_2x(&self) -> bool {
        self.overlay.is_some()
    }

    /// Allocate or drop the overlay. A new one starts black and fills in
    /// as buffers are redrawn or uploaded; the queue must already be empty.
    pub(super) fn set_internal_2x(&mut self, on: bool) {
        self.overlay = on.then(|| Canvas::with_size(4 * VRAM_SIZE));
    }

    /// The buffer scanout reads and its scale: the overlay at 2x when it
    /// is on, else local memory.
    pub(super) fn scanout<'a>(&'a self, canvas: &'a Canvas) -> (&'a Canvas, u32) {
        match &self.overlay {
            Some(ov) => (ov, 2),
            None => (canvas, 1),
        }
    }

    /// Repeat a transfer's write of pixel `(x, y)` as its 2x2 duplicate in
    /// the overlay. `write` is the writer that landed it in local memory,
    /// taking `(buffer, bp, bw, x, y)`.
    #[inline]
    pub(super) fn mirror_pixel(&self, bp: u32, bw: u32, x: u32, y: u32, write: impl Fn(&Canvas, u32, u32, u32, u32)) {
        if let Some(ov) = &self.overlay {
            for d in 0..4u32 {
                write(ov, bp * 4, bw * 2, 2 * x + (d & 1), 2 * y + (d >> 1));
            }
        }
    }

    /// Mirror a just-written rect of local memory into the overlay as 2x2
    /// duplicates (IMAGE uploads and local copies; `psm` names the
    /// destination format).
    pub(super) fn mirror_upload_rect(&self, canvas: &Canvas, bp: u32, bw: u32, psm: u32, x0: u32, y0: u32, w: u32, h: u32) {
        let Some(ov) = &self.overlay else { return };
        let (bp2, bw2) = (bp * 4, bw * 2);
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let dup = |f: &dyn Fn(u32, u32)| {
                    for d in 0..4u32 {
                        f(2 * x + (d & 1), 2 * y + (d >> 1));
                    }
                };
                match psm {
                    PSMCT32 | PSMCT24 => {
                        let v = canvas.read_psmct32(bp, bw, x, y);
                        dup(&|xx, yy| ov.write_psmct32(bp2, bw2, xx, yy, v));
                    }
                    PSMZ32 | PSMZ24 => {
                        let v = canvas.read_psmz32(bp, bw, x, y);
                        dup(&|xx, yy| ov.write_psmz32(bp2, bw2, xx, yy, v));
                    }
                    PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => {
                        let v = canvas.read_psmct16(bp, bw, x, y, psm);
                        dup(&|xx, yy| ov.write_psmct16(bp2, bw2, xx, yy, psm, v));
                    }
                    PSMT8 => {
                        let v = canvas.read_psmt8(bp, bw, x, y);
                        dup(&|xx, yy| ov.write_psmt8(bp2, bw2, xx, yy, v));
                    }
                    PSMT4 => {
                        let v = canvas.read_psmt4(bp, bw, x, y);
                        dup(&|xx, yy| ov.write_psmt4(bp2, bw2, xx, yy, v));
                    }
                    _ => return,
                }
            }
        }
    }

    /// Draw a point under `env`. Points are rare: it is shaded in place,
    /// after the queue, so it keeps its order with it.
    fn draw_point(&mut self, host: &mut Host, env: DrawEnv, v: Vertex) {
        let pipe = self.pixel_pipe(host, env);
        let mut frag = plane_frag(&plane_attrs(&v).map(|a| a << FRAC));
        if pipe.tme && !pipe.fst {
            let ([s], es) = quant([v.s]);
            let ([t], et) = quant([v.t]);
            let ([q], eq) = quant([v.q]);
            (frag.u, frag.v) = stq_coords(&[s << FRAC, t << FRAC, q << FRAC], [es, et, eq], &pipe.tex);
        }
        let (px, py) = (v.x >> 4, v.y >> 4);
        if px >= pipe.scx0 && px <= pipe.scx1 && py >= pipe.scy0 && py <= pipe.scy1 {
            self.flush_batch(host);
            let mut p = Painter {
                canvas: host.canvas,
                tex: host.canvas,
                clut: self.clut.block(pipe.clut_off as usize),
                pipe: &pipe,
                scratch: &mut self.scratch,
            };
            let texel = if pipe.tme { p.sample(&frag) } else { 0 };
            let row = Row::new(&pipe, py as u32);
            p.shade_row_px(&row, px as u32, frag, texel);
            self.mirror_rect(host, &pipe, px, px, py, py + 1);
        }
        self.merge_scratch(host);
    }

    /// Queue `shape` drawn under `env`, plus its internal-2x twin when the
    /// overlay is on. `false` = clipped away, nothing queued.
    fn draw(&mut self, host: &mut Host, env: DrawEnv, shape: Shape) -> bool {
        let pipe = self.pixel_pipe(host, env);
        let Some((prim, start, end, px, tex_v)) = Self::setup(&pipe, shape) else {
            return false;
        };
        let twin = self.scaled_pipe(&pipe).map(|p2| (p2, pipe.clone()));
        let queued = self.enqueue(host, pipe, prim, start, end, px, tex_v);
        if let Some((p2, pipe)) = twin {
            if !queued {
                self.mirror_rect(host, &pipe, pipe.scx0, pipe.scx1, start, end);
            } else if let Some((g2, s2, e2, px2, _)) = Self::setup(&p2, shape.scaled()) {
                self.enqueue_hi(host, p2, g2, s2, e2, px2);
            }
        }
        true
    }

    /// This rasterizer's pipe for a primitive drawn under `env`: the
    /// palette block, and the loop selection the row code reads.
    fn pixel_pipe(&mut self, host: &mut Host, env: DrawEnv) -> PixelPipe {
        let clut_off = if env.tme && env.tex.clut_bits != 0 { self.refresh_clut(host, &env.tex) } else { 0 };
        let z_touched = env.zte && !(env.ztst == 1 && env.zmsk);
        // Fogging is only implemented on the generic per-pixel path.
        let loops = env.fbmsk == 0 && !env.fge && !self.generic_only;
        let fast = loops && env.tme && env.tfx == 0;
        let fast_decal = loops && env.tme && env.tfx == 1;
        // Z may be written (ALWAYS) but never tested; the alpha test on a
        // flat colour is decided once per row by the loop itself.
        let flat_fill = loops && !env.tme && (!z_touched || env.ztst == 1);
        PixelPipe { env, z_touched, clut_off, fast, fast_decal, flat_fill }
    }

    /// Rasterizer geometry for `shape` under `pipe`: the queued primitive,
    /// its row range and pixel estimate, and the texel rows it samples
    /// (see [`SoftRaster::enqueue`]). `None` = nothing to draw.
    fn setup(pipe: &PixelPipe, shape: Shape) -> Option<(Prim, i32, i32, i64, Option<(f32, f32)>)> {
        match shape {
            Shape::Line { a, b, gouraud } => {
                Self::line_prim(pipe, a, b, gouraud).map(|(g, s, e, px)| (Prim::Line(g), s, e, px, None))
            }
            Shape::Sprite { v0, v1 } => {
                let (g, s, e, px, tex_v) = Self::sprite_prim(pipe, v0, v1);
                Some((Prim::Sprite(g), s, e, px, Some(tex_v)))
            }
            Shape::Tri { a, b, c } => {
                Self::tri_prim(pipe, a, b, c).map(|(g, s, e, px, tex_v)| (Prim::Tri(g), s, e, px, Some(tex_v)))
            }
        }
    }

    /// Line geometry and its row/pixel extent for [`SoftRaster::enqueue`].
    fn line_prim(pipe: &PixelPipe, a: Vertex, b: Vertex, gouraud: bool) -> Option<(LineGeom, i32, i32, i64)> {
        // One step per pixel of the major axis (12.4 in), rounded.
        let steps = ((b.x - a.x).abs().max((b.y - a.y).abs()) + 8) >> 4;
        if steps <= 0 {
            return None;
        }
        let start = (a.y.min(b.y) >> 4).max(pipe.scy0);
        let end = ((((a.y.max(b.y) + 15) >> 4) + 1).min(pipe.scy1 + 1)).max(start);
        Some((LineGeom { a, b, gouraud, steps }, start, end, steps as i64))
    }

    /// Sprite geometry and its row/pixel extent for [`SoftRaster::enqueue`].
    fn sprite_prim(pipe: &PixelPipe, v0: Vertex, v1: Vertex) -> (SpriteGeom, i32, i32, i64, (f32, f32)) {
        let (x0, x1) = (v0.x.min(v1.x), v0.x.max(v1.x));
        let (y0, y1) = (v0.y.min(v1.y), v0.y.max(v1.y));
        // 12.4 in, pixels out: draw [x0, x1) rounding up from the left, so
        // a pixel is covered when its own coordinate is inside the sprite.
        let px0 = (x0 + 15) >> 4;
        let px1 = (x1 + 15) >> 4;
        let py0 = (y0 + 15) >> 4;
        let py1 = (y1 + 15) >> 4;
        // Texture coords run left-to-right / top-to-bottom regardless of
        // vertex order; color is flat from the second vertex.
        let (u0, u1, s0, s1) = if v0.x <= v1.x {
            (v0.u, v1.u, v0.s, v1.s)
        } else {
            (v1.u, v0.u, v1.s, v0.s)
        };
        let (tv0, tv1, t0, t1) = if v0.y <= v1.y {
            (v0.v, v1.v, v0.t, v1.t)
        } else {
            (v1.v, v0.v, v1.t, v0.t)
        };
        let (wid, hei) = ((x1 - x0).max(1) as i128, (y1 - y0).max(1) as i128);
        let (pxa, pxb) = (px0.max(pipe.scx0), px_clip(px1).min(pipe.scx1 + 1));
        let (rya, ryb) = (py0.max(pipe.scy0), px_clip(py1).min(pipe.scy1 + 1));
        let ((u_org, u_dx), (v_org, v_dy)) = if !pipe.tme || pipe.fst {
            // u = 16 * (u0 + (u1 - u0) * (16 * px - x0) / wid) in 1/256
            // texel, and v likewise down the rows.
            (
                (fixed_div(16 * (u0 as i128 * wid - (u1 - u0) as i128 * x0 as i128), wid), fixed_div(256 * (u1 - u0) as i128, wid)),
                (fixed_div(16 * (tv0 as i128 * hei - (tv1 - tv0) as i128 * y0 as i128), hei), fixed_div(256 * (tv1 - tv0) as i128, hei)),
            )
        } else {
            // S at column px is (s0 * wid + (s1 - s0) * (16 * px - x0)) / wid
            // in mantissa units, over Q; T likewise down the rows.
            let ([s0, s1], es) = quant([s0, s1]);
            let ([t0, t1], et) = quant([t0, t1]);
            let ([q], eq) = quant([v1.q]);
            let line = |a: i64, b: i64, e: i32, org: i32, len: i128, size: u32, lo: i32, hi: i32| {
                let (num, dnum) = (a as i128 * len - (b - a) as i128 * org as i128, 16 * (b - a) as i128);
                let (den, sh) = if q == 0 { (len, -e) } else { (q as i128 * len, eq - e) };
                stq_line(num, dnum, den, sh, size, lo as i64, hi.max(lo) as i64)
            };
            (line(s0, s1, es, x0, wid, pipe.tex.tw, pxa, pxb - 1), line(t0, t1, et, y0, hei, pipe.tex.th, rya, ryb - 1))
        };
        let geom = SpriteGeom { u_org, u_dx, v_org, v_dy, pxa, pxb, v1 };
        let th = pipe.tex.th as f32;
        let tex_v = if pipe.fst {
            (tv0.min(tv1) as f32 / 16.0, tv0.max(tv1) as f32 / 16.0)
        } else {
            let q = if v1.q.abs() < 1e-9 { 1.0 } else { v1.q };
            let (a, b) = (t0 / q * th, t1 / q * th);
            (a.min(b), a.max(b))
        };
        let px = (ryb - rya).max(0) as i64 * (pxb - pxa).max(0) as i64;
        (geom, rya, ryb, px, tex_v)
    }

    /// Triangle geometry and its row/pixel extent for [`SoftRaster::enqueue`];
    /// `a, b, c` are already wound positive. `None` = clipped out.
    fn tri_prim(pipe: &PixelPipe, a: Vertex, b: Vertex, c: Vertex) -> Option<(TriGeom, i32, i32, i64, (f32, f32))> {
        let area = edge(a.x, a.y, b.x, b.y, c.x, c.y);
        let minx = (a.x.min(b.x).min(c.x) >> 4).max(0).max(pipe.scx0);
        let maxx = (((a.x.max(b.x).max(c.x)) + 15) >> 4).min(4095).min(pipe.scx1);
        let miny = (a.y.min(b.y).min(c.y) >> 4).max(0).max(pipe.scy0);
        let maxy = (((a.y.max(b.y).max(c.y)) + 15) >> 4).min(4095).min(pipe.scy1);
        if minx > maxx || miny > maxy {
            return None;
        }
        // Edge functions are affine in (sx, sy): evaluate at the top-left
        // sample once and step by whole pixels (16 units) — exact in i64.
        let (sx0, sy0) = ((minx << 4) + 8, (miny << 4) + 8);
        let w = [edge(b.x, b.y, c.x, c.y, sx0, sy0), edge(c.x, c.y, a.x, a.y, sx0, sy0), edge(a.x, a.y, b.x, b.y, sx0, sy0)];
        let dx = [-(c.y - b.y) as i64 * 16, -(a.y - c.y) as i64 * 16, -(b.y - a.y) as i64 * 16];
        let dy = [(c.x - b.x) as i64 * 16, (a.x - c.x) as i64 * 16, (b.x - a.x) as i64 * 16];
        let (stq, stq_exp) = if pipe.tme && !pipe.fst {
            let ([s0, s1, s2], es) = quant([a.s, b.s, c.s]);
            let ([t0, t1, t2], et) = quant([a.t, b.t, c.t]);
            let ([q0, q1, q2], eq) = quant([a.q, b.q, c.q]);
            (Planes::tri([[s0, t0, q0], [s1, t1, q1], [s2, t2, q2]], area, w, dx, dy), [es, et, eq])
        } else {
            (Planes { origin: [0; 3], dx: [0; 3], dy: [0; 3] }, [0; 3])
        };
        let geom = TriGeom {
            minx,
            maxx,
            miny,
            w0: w[0],
            w1: w[1],
            w2: w[2],
            dx,
            dy,
            planes: Planes::tri([&a, &b, &c].map(plane_attrs), area, w, dx, dy),
            stq,
            stq_exp,
        };
        let th = pipe.tex.th as f32;
        let tex_v = if pipe.fst {
            let vs = [a.v, b.v, c.v];
            (*vs.iter().min().unwrap() as f32 / 16.0, *vs.iter().max().unwrap() as f32 / 16.0)
        } else {
            let tv = |v: &Vertex| v.t / if v.q.abs() < 1e-9 { 1.0 } else { v.q } * th;
            let (ta, tb, tc) = (tv(&a), tv(&b), tv(&c));
            (ta.min(tb).min(tc), ta.max(tb).max(tc))
        };
        let px = (maxy - miny + 1) as i64 * (maxx - minx + 1) as i64;
        Some((geom, miny, maxy + 1, px, tex_v))
    }

    /// Fold the main scratch's counters into the statistics.
    fn merge_scratch(&mut self, host: &mut Host) {
        *host.pixels_shaded += std::mem::take(&mut self.scratch.pixels);
        for (h, s) in host.tex_psm_hist.iter_mut().zip(self.scratch.tex_samples.iter_mut()) {
            *h += std::mem::take(s);
        }
    }

    /// Texel rows one page of `psm` holds, and the block distance between
    /// consecutive rows of pages. Mirrors the arithmetic in `layout`'s
    /// `addr*`: getting this wrong under-states where a texture lives and
    /// lets a read-after-write hazard through.
    fn tex_page_geom(psm: u32, tbw: u32) -> (u32, u32) {
        let bw = tbw.max(1);
        match psm {
            // 128x64 texel pages, addressed with half the declared width.
            PSMT8 => (64, (bw >> 1) * 32),
            // 128x128 texel pages, likewise.
            PSMT4 => (128, (bw >> 1) * 32),
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => (64, bw * 32),
            // 32-bit pages, including the ones packed into their alpha.
            _ => (32, bw * 32),
        }
    }

    /// Block range the texture may be sampled from (conservative): `tex_v`
    /// is the texel row range the primitive samples (`None` = unknown,
    /// assume the whole declared height). `None` result = untextured.
    fn tex_blocks(pipe: &PixelPipe, tex_v: Option<(f32, f32)>) -> Option<std::ops::Range<u32>> {
        if !pipe.tme {
            return None;
        }
        let ti = &pipe.tex;
        // REGION_CLAMP and REGION_REPEAT map a sample to a row `wrap` picks
        // from MINV/MAXV, which can sit past the declared height — so they
        // neither trust the sampled range nor stop at `th`.
        let (v_lo, v_hi) = match (ti.wmt, tex_v) {
            // Sampled range plus one for the bilinear tap, when it cannot wrap.
            (0 | 1, Some((lo, hi))) if lo >= 0.0 && hi + 1.0 < ti.th as f32 => {
                (lo as u32, hi as u32 + 1)
            }
            (2, _) => (0, ti.th.max(ti.maxv.max(ti.minv).max(0) as u32 + 1)),
            (3, _) => (0, ti.th.max((ti.minv | ti.maxv).max(0) as u32 + 1)),
            _ => (0, ti.th),
        };
        let (page_rows, stride) = Self::tex_page_geom(ti.psm, ti.tbw);
        // A single-page-wide buffer has a zero stride; it still spans a page.
        let span = stride.max(32);
        Some(ti.tbp + (v_lo / page_rows) * stride..ti.tbp + (v_hi / page_rows) * stride + span)
    }

    /// Block ranges a primitive covering rows `0..rows` writes: frame and Z
    /// buffer, `None` where fully masked. Only written buffers can feed
    /// back into a texture.
    fn written_blocks(pipe: &PixelPipe, rows: i32) -> (Option<std::ops::Range<u32>>, Option<std::ops::Range<u32>>) {
        let target_pages = ((rows.max(0) as u32).div_ceil(32)) * pipe.fbw.max(1);
        let fb = (pipe.fbmsk != u32::MAX).then(|| pipe.fbp..pipe.fbp + target_pages * 32);
        let zb = (pipe.zte && !pipe.zmsk).then(|| pipe.zbp..pipe.zbp + target_pages * 32);
        (fb, zb)
    }

    /// Queue a decoded primitive, flushing first when it would read what
    /// the queue wrote, when it would write what the queue read, or when it
    /// would write memory the queue already writes through a different
    /// buffer base. The lanes of a parallel flush are cut by row, so each
    /// of the three would otherwise resolve in whatever order the lanes
    /// happened to run.
    ///
    /// A primitive sampling its own target runs inline — its result depends
    /// on draw order within itself — and `false` is returned so the caller
    /// mirrors the 1x result into the overlay instead of queueing a 2x twin.
    fn enqueue(&mut self, host: &mut Host, pipe: PixelPipe, prim: Prim, start: i32, end: i32, px: i64, tex_v: Option<(f32, f32)>) -> bool {
        let tex = Self::tex_blocks(&pipe, tex_v);
        let (fb, zb) = Self::written_blocks(&pipe, end);
        let targets = [(&fb, pipe.fbp), (&zb, pipe.zbp)];
        if targets.iter().any(|(w, base)| {
            w.as_ref().is_some_and(|w| self.batch.aliases(w, *base, pipe.fbw))
        }) {
            self.flush_batch(host);
        }
        if let Some(t) = &tex {
            if self.batch.after_write(t) {
                self.flush_batch(host);
            }
            let overlaps = |w: &Option<std::ops::Range<u32>>| {
                w.as_ref().is_some_and(|w| t.start < w.end && w.start < t.end)
            };
            if overlaps(&fb) || overlaps(&zb) {
                self.flush_batch(host);
                let mut p = Painter {
                    canvas: host.canvas,
                    tex: host.canvas,
                    clut: self.clut.block(pipe.clut_off as usize),
                    pipe: &pipe,
                    scratch: &mut self.scratch,
                };
                Self::run_prim(&mut p, &prim, Rows::all(start, end));
                self.merge_scratch(host);
                return false;
            }
        }
        if targets.iter().any(|(w, _)| w.as_ref().is_some_and(|w| self.batch.before_read(w))) {
            self.flush_batch(host);
        }
        if let Some(t) = tex {
            self.batch.note_read(t);
        }
        for (r, base) in [(fb, pipe.fbp), (zb, pipe.zbp)] {
            if let Some(r) = r {
                self.batch.note_write(r, base, pipe.fbw);
            }
        }
        self.batch.px += px;
        self.batch.queued.push(Queued { pipe, prim, start, end, hi: false });
        if self.batch.px >= BATCH_MAX_PIXELS {
            self.flush_batch(host);
        }
        true
    }

    /// Queue the internal-2x twin of a primitive just queued at 1x. It
    /// shares the queue (order among twins matches the 1x order) but skips
    /// the dependency checks — those were decided by its 1x sibling.
    fn enqueue_hi(&mut self, host: &mut Host, pipe: PixelPipe, prim: Prim, start: i32, end: i32, px: i64) {
        self.batch.px += px;
        self.batch.queued.push(Queued { pipe, prim, start, end, hi: true });
        if self.batch.px >= BATCH_MAX_PIXELS {
            self.flush_batch(host);
        }
    }

    /// Internal-2x: the drawing environment re-addressed in the overlay's
    /// doubled coordinate space (`None` when the overlay is off). Texture
    /// fields stay in 1x space — sampling reads local memory.
    fn scaled_pipe(&self, pipe: &PixelPipe) -> Option<PixelPipe> {
        self.overlay.as_ref()?;
        let mut p = pipe.clone();
        let e = &mut p.env;
        e.scx0 *= 2;
        e.scy0 *= 2;
        e.scx1 = e.scx1 * 2 + 1;
        e.scy1 = e.scy1 * 2 + 1;
        e.fbp *= 4;
        e.zbp *= 4;
        e.fbw *= 2;
        Some(p)
    }

    /// A vertex in the overlay's doubled 12.4 coordinate space.
    fn scale_vertex(v: Vertex) -> Vertex {
        Vertex { x: v.x << 1, y: v.y << 1, ..v }
    }

    /// Copy pixels `x0..=x1` of rows `y0..y1` of the pipe's frame (and
    /// written Z) from local memory into the overlay as 2x2 duplicates —
    /// for primitives whose 2x twin cannot be rasterized because they
    /// sample their own target.
    fn mirror_rect(&self, host: &Host, pipe: &PixelPipe, x0: i32, x1: i32, y0: i32, y1: i32) {
        let Some(ov) = &self.overlay else { return };
        let write_z = pipe.zte && !pipe.zmsk;
        for y in y0.max(0)..y1 {
            for x in x0.max(0)..=x1 {
                let (x, y) = (x as u32, y as u32);
                if pipe.fbmsk != u32::MAX {
                    let v = host.canvas.read_psmct32(pipe.fbp, pipe.fbw, x, y);
                    for d in 0..4u32 {
                        ov.write_psmct32(pipe.fbp * 4, pipe.fbw * 2, 2 * x + (d & 1), 2 * y + (d >> 1), v);
                    }
                }
                if write_z {
                    let z = host.canvas.read_psmz32(pipe.zbp, pipe.fbw, x, y);
                    for d in 0..4u32 {
                        ov.write_psmz32(pipe.zbp * 4, pipe.fbw * 2, 2 * x + (d & 1), 2 * y + (d >> 1), z);
                    }
                }
            }
        }
    }

    fn run_prim(p: &mut Painter, prim: &Prim, rows: Rows) {
        match prim {
            Prim::Tri(g) => p.tri_rows(g, rows),
            Prim::Sprite(g) => p.sprite_rows(g, rows),
            Prim::Line(g) => p.line_rows(g, rows),
        }
    }

    /// Rasterize the queued primitives: across the worker pool in two-row
    /// bands when there is enough work, else serially. Each lane replays
    /// the whole queue in order restricted to its own rows. That matches
    /// the serial answer only because `enqueue` refuses to queue a
    /// primitive whose reads or writes cross another queued primitive's: a
    /// lane reaches a later primitive's write long before another lane
    /// reaches an earlier primitive's read of the same memory.
    fn flush_batch(&mut self, host: &mut Host) {
        if self.batch.queued.is_empty() {
            return;
        }
        // A primitive queued after a recorded CLUT load may write the
        // memory that load reads; the load came first, so read it now.
        if host.clut_unit.pending() && self.batch.writes.iter().any(|w| host.clut_unit.pending_in(&(w.start..w.end))) {
            Self::materialise_clut(host);
        }
        let queued = std::mem::take(&mut self.batch.queued);
        let px = std::mem::take(&mut self.batch.px);
        self.batch.writes.clear();
        self.batch.reads.clear();
        #[cfg(feature = "threads")]
        if px >= PARALLEL_MIN_PIXELS && self.pool.len() >= PARALLEL_LANES {
            *host.prims_split += queued.len() as u64;
            let canvas = host.canvas;
            let overlay = self.overlay.as_ref();
            let clut = &self.clut;
            let q = &queued;
            let _p = crate::prof::scope(crate::prof::Slot::GsJoin);
            rayon::scope(|s| {
                for (lane, scratch) in self.pool.iter_mut().take(PARALLEL_LANES).enumerate() {
                    s.spawn(move |_| {
                        for item in q {
                            let fb = if item.hi { overlay.unwrap_or(canvas) } else { canvas };
                            let mut p = Painter { canvas: fb, tex: canvas, clut: clut.block(item.pipe.clut_off as usize), pipe: &item.pipe, scratch };
                            let rows = Rows { start: item.start, end: item.end, lane, lanes: PARALLEL_LANES };
                            Self::run_prim(&mut p, &item.prim, rows);
                        }
                    });
                }
            });
            for s in self.pool.iter_mut() {
                *host.pixels_shaded += std::mem::take(&mut s.pixels);
                for (h, n) in host.tex_psm_hist.iter_mut().zip(s.tex_samples.iter_mut()) {
                    *h += std::mem::take(n);
                }
            }
            self.clut.reset();
            self.batch.queued = {
                let mut v = queued;
                v.clear();
                v
            };
            return;
        }
        let _ = px;
        for item in &queued {
            let fb = if item.hi { self.overlay.as_ref().unwrap_or(host.canvas) } else { host.canvas };
            let mut p = Painter {
                canvas: fb,
                tex: host.canvas,
                clut: self.clut.block(item.pipe.clut_off as usize),
                pipe: &item.pipe,
                scratch: &mut self.scratch,
            };
            Self::run_prim(&mut p, &item.prim, Rows::all(item.start, item.end));
        }
        self.merge_scratch(host);
        self.clut.reset();
        self.batch.queued = {
            let mut v = queued;
            v.clear();
            v
        };
    }

    /// A TEX0/TEX2 write: record the CLUT load its CLD asks for.
    fn clut_write(&mut self, host: &mut Host, tex0: u64) {
        let load = match host.clut_unit.request(tex0) {
            clut::Request::Load(l) => l,
            clut::Request::None => return,
        };
        // The load reads its memory as of now, so queued drawing into it
        // lands first.
        if self.batch.after_write(&load.blocks()) {
            self.flush_batch(host);
        }
        if host.clut_unit.full() {
            Self::materialise_clut(host);
        }
        host.clut_unit.record(load);
    }

    /// Local memory is about to change: settle every recorded load's
    /// bytes first, and stop matching palettes decoded from that memory.
    fn clut_memory_changing(&mut self, host: &mut Host) {
        Self::materialise_clut(host);
        self.clut.forget_keys();
    }

    fn materialise_clut(host: &mut Host) {
        let canvas = host.canvas;
        host.clut_unit.materialise(|l, e| clut_raw(canvas, l, e));
    }

    /// Make sure a decoded block exists for this palette setup and return
    /// its offset. The CSA window is part of the key, so a block only ever
    /// holds entries one texture actually reads.
    fn refresh_clut(&mut self, host: &mut Host, ti: &TexInfo) -> u32 {
        let entries = if ti.clut_bits == 8 { 256 } else { 16 };
        let view = clut::View { cpsm: ((ti.tex0 >> 51) & 0xF) as u8, first: ti.clut_base as u16, count: entries as u16 };
        let source = match host.clut_unit.source(&view) {
            clut::Source::Mixed => {
                Self::materialise_clut(host);
                clut::Source::Buffer
            }
            s => s,
        };
        let key = match source {
            clut::Source::Load(l) => l.key_bits() | (ti.clut_view_bits() << 29),
            _ => (1 << 63) | (host.clut_unit.epoch() as u64) | (ti.clut_view_bits() << 32),
        };
        if let Some(off) = self.clut.find(key) {
            return off as u32;
        }
        let off = match self.clut.alloc(key) {
            Some(off) => off,
            None => {
                // Out of blocks: drawing the batch frees every one of them.
                self.flush_batch(host);
                self.clut.alloc(key).expect("a drawn batch frees the pool")
            }
        };
        for e in ti.clut_base..ti.clut_base + entries {
            let raw = match source {
                clut::Source::Load(l) => clut_raw(host.canvas, &l, e as u32),
                _ => host.clut_unit.entry(view.cpsm, e),
            };
            self.clut.data[off + e] = if view.cpsm == 0 { raw } else { expand16(raw as u16, ti.texa) };
        }
        off as u32
    }
}

/// Raw palette entry `e` (index plus CSA offset) of a load's image in
/// local memory: a 32-bit word, or a 16-bit pixel in the low half.
fn clut_raw(canvas: &Canvas, l: &clut::Load, e: u32) -> u32 {
    let (x, y) = if l.csm == 0 {
        // CSM1 packs the CLUT as a 16x16 image whose entries sit in
        // 8x2-entry tiles — equivalently, a linear 16x16 layout with
        // bits 3 and 4 of the entry number swapped.
        let e = (e & 0xE7) | ((e & 0x08) << 1) | ((e & 0x10) >> 1);
        (e & 0xF, e >> 4)
    } else {
        // CSM2: linear row (TEXCLUT offset/width not modelled).
        (e & 0xFF, e >> 8)
    };
    let cbp = l.cbp as u32;
    if l.cpsm == 0 {
        canvas.read_psmct32(cbp, 1, x, y)
    } else {
        canvas.read_psmct16(cbp, 1, x, y, if l.cpsm == 0xA { PSMCT16S } else { PSMCT16 }) as u32
    }
}

/// Scanline rasterizer over shared VRAM with per-thread scratch.
struct Painter<'a> {
    /// Frame/Z target: local memory, or the internal-2x overlay.
    canvas: &'a Canvas,
    /// Texture source: always the real local memory.
    tex: &'a Canvas,
    clut: &'a [u32],
    pipe: &'a PixelPipe,
    scratch: &'a mut Scratch,
}

impl Painter<'_> {
    fn sprite_rows(&mut self, g: &SpriteGeom, rows: Rows) {
        let pipe = self.pipe;
        // Rows decoded for an earlier primitive may have been drawn over
        // since; only reuse within this sprite (a sprite that samples what
        // its own earlier rows wrote is the accepted deviation).
        self.scratch.tex_rows[0].key.0 = u64::MAX;
        self.scratch.tex_rows[1].key.0 = u64::MAX;
        let (v1, pxa, pxb) = (g.v1, g.pxa, g.pxb);
        // Texel-space u for a pixel column, in fixed point (TEXEL fraction
        // bits). A pixel is sampled at its own coordinate, not half a pixel
        // into it: that is the point the coverage rule above rounds up to,
        // and interpolating anywhere else drifts the texture off a sprite
        // whose edge does not sit on a pixel boundary.
        let u_fixed = |px: i32| g.u_org.wrapping_add(g.u_dx.wrapping_mul(px as i64));
        let u_at = |px: i32| -> i32 { plane_uv(u_fixed(px)) };
        for py in rows.iter() {
            let frag = Frag {
                r: v1.r as u32,
                g: v1.g as u32,
                b: v1.b as u32,
                a: v1.a as u32,
                z: v1.z,
                u: 0,
                v: plane_uv(g.v_org.wrapping_add(g.v_dy.wrapping_mul(py as i64))),
                f: v1.f as u32,
            };
            let row = Row::new(pipe, py as u32);
            if pipe.tme && pxb > pxa {
                // v is constant along the row: decode the one or two
                // texture rows the row samples once, then blend from them.
                let v = frag.v;
                let (ua, ub) = (u_at(pxa), u_at(pxb - 1));
                let (ulo, uhi) = (ua.min(ub), ua.max(ub));
                let (y_row, wy, u_lo, u_hi) = if pipe.bilinear {
                    let (y_row, wy) = bilinear_tap(v);
                    (y_row, wy, bilinear_tap(ulo).0, bilinear_tap(uhi).0 + 1)
                } else {
                    (v >> 8, 0, ulo >> 8, uhi >> 8)
                };
                if u_hi - u_lo < 4096 {
                    self.fill_tex_row(0, y_row, u_lo, u_hi);
                    if pipe.bilinear {
                        self.fill_tex_row(1, y_row + 1, u_lo, u_hi);
                    }
                    let [row0, row1] = std::mem::take(&mut self.scratch.tex_rows);
                    if (pipe.fast || pipe.fast_decal) && pxb - pxa >= 2 {
                        let (ua, du) = (u_fixed(pxa), g.u_dx);
                        let args = FastRow { row: &row, pxa, pxb, frag: &frag, row0: &row0.data, row1: &row1.data, u_lo, wy, ua, du, z: frag.z };
                        match (pipe.fast_decal, pipe.bilinear, pipe.abe, pipe.ate) {
                            (false, false, false, false) => self.fast_sprite_row::<false, false, false, false>(&args),
                            (false, false, false, true) => self.fast_sprite_row::<false, false, false, true>(&args),
                            (false, false, true, false) => self.fast_sprite_row::<false, false, true, false>(&args),
                            (false, false, true, true) => self.fast_sprite_row::<false, false, true, true>(&args),
                            (false, true, false, false) => self.fast_sprite_row::<false, true, false, false>(&args),
                            (false, true, false, true) => self.fast_sprite_row::<false, true, false, true>(&args),
                            (false, true, true, false) => self.fast_sprite_row::<false, true, true, false>(&args),
                            (false, true, true, true) => self.fast_sprite_row::<false, true, true, true>(&args),
                            (true, false, false, false) => self.fast_sprite_row::<true, false, false, false>(&args),
                            (true, false, false, true) => self.fast_sprite_row::<true, false, false, true>(&args),
                            (true, false, true, false) => self.fast_sprite_row::<true, false, true, false>(&args),
                            (true, false, true, true) => self.fast_sprite_row::<true, false, true, true>(&args),
                            (true, true, false, false) => self.fast_sprite_row::<true, true, false, false>(&args),
                            (true, true, false, true) => self.fast_sprite_row::<true, true, false, true>(&args),
                            (true, true, true, false) => self.fast_sprite_row::<true, true, true, false>(&args),
                            (true, true, true, true) => self.fast_sprite_row::<true, true, true, true>(&args),
                        }
                        self.scratch.tex_rows = [row0, row1];
                        continue;
                    }
                    let _p = crate::prof::scope(crate::prof::Slot::GsGeneric);
                    for px in pxa..pxb {
                        let u = u_at(px);
                        let texel = if pipe.bilinear {
                            let (x0, wx) = bilinear_tap(u);
                            let i = (x0 - u_lo) as usize;
                            if wx | wy == 0 {
                                row0.data[i]
                            } else {
                                bilerp_rgba(row0.data[i], row0.data[i + 1], row1.data[i], row1.data[i + 1], wx, wy)
                            }
                        } else {
                            row0.data[((u >> 8) - u_lo) as usize]
                        };
                        self.shade_row_px(&row, px as u32, frag, texel);
                    }
                    self.scratch.tex_rows = [row0, row1];
                    continue;
                }
            }
            if pipe.flat_fill && pxb > pxa {
                self.flat_sprite_row(&row, pxa, pxb, &frag);
                continue;
            }
            let _p = crate::prof::scope(crate::prof::Slot::GsGeneric);
            for px in pxa..pxb {
                let frag = Frag { u: u_at(px), ..frag };
                let texel = if pipe.tme { self.sample(&frag) } else { 0 };
                self.shade_row_px(&row, px as u32, frag, texel);
            }
        }
    }

    /// Pixel-step DDA over the major axis; as on hardware the end point's
    /// pixel is not drawn, so the joints of a strip land exactly once — the
    /// PS2 logo's additive wireframe counts on that. Attributes interpolate
    /// (or stick to the second vertex's colour when shading is flat) and
    /// pixels go through the generic per-pixel pipeline. Every lane walks
    /// the full DDA and plots only its own rows, keeping values identical
    /// to a serial pass.
    fn line_rows(&mut self, g: &LineGeom, rows: Rows) {
        let pipe = self.pipe;
        let (a, b) = (g.a, g.b);
        // Pixel i sits at a + (b - a) * i / steps, rounded half away from
        // zero; in 12.4 units over 16 * steps that is an exact integer
        // ratio.
        let steps = g.steps as i64;
        let den = 16 * steps;
        let at = |p: i32, q: i32, i: i64| round_div(p as i64 * steps + (q - p) as i64 * i, den) as i32;
        // The attributes step from a's value by (b - a) / steps in fixed
        // point; flat shading holds b's colour and fog.
        let stq_on = pipe.tme && !pipe.fst;
        let (qs, es) = quant([a.s, b.s]);
        let (qt, et) = quant([a.t, b.t]);
        let (qq, eq) = quant([a.q, b.q]);
        let stq_start = [qs[0] << FRAC, qt[0] << FRAC, qq[0] << FRAC];
        let d_stq = [qs, qt, qq].map(|v| fixed_div((v[1] - v[0]) as i128, g.steps as i128));
        let (va, vb) = (plane_attrs(&a), plane_attrs(&b));
        let mut start = va.map(|x| x << FRAC);
        let mut d = [0i64; PLANES];
        for i in 0..PLANES {
            d[i] = fixed_div((vb[i] - va[i]) as i128, g.steps as i128);
        }
        if !g.gouraud {
            for i in 0..=P_F {
                start[i] = vb[i] << FRAC;
                d[i] = 0;
            }
        }
        for i in 0..g.steps {
            let (px, py) = (at(a.x, b.x, i as i64), at(a.y, b.y, i as i64));
            if px < pipe.scx0 || px > pipe.scx1 || py < pipe.scy0 || py > pipe.scy1 {
                continue;
            }
            if rows.lanes > 1 && ((py >> 1) as usize) % rows.lanes != rows.lane {
                continue;
            }
            let mut acc = start;
            plane_step(&mut acc, &d, i as i64);
            let mut frag = plane_frag(&acc);
            if stq_on {
                let mut stq = stq_start;
                plane_step(&mut stq, &d_stq, i as i64);
                (frag.u, frag.v) = stq_coords(&stq, [es, et, eq], &pipe.tex);
            }
            let texel = if pipe.tme { self.sample(&frag) } else { 0 };
            let row = Row::new(pipe, py as u32);
            self.shade_row_px(&row, px as u32, frag, texel);
        }
    }

    fn tri_rows(&mut self, g: &TriGeom, rows: Rows) {
        let pipe = self.pipe;
        self.scratch.tex_rows[0].key.0 = u64::MAX;
        self.scratch.tex_rows[1].key.0 = u64::MAX;
        for py in rows.iter() {
            let k = (py - g.miny) as i64;
            let w = [g.w0 + g.dy[0] * k, g.w1 + g.dy[1] * k, g.w2 + g.dy[2] * k];
            // Covered span: each edge function is affine in x, so the
            // pixels with all three >= 0 form one interval (the same set
            // the per-pixel test would accept).
            let (mut xs, mut xe) = (g.minx, g.maxx);
            for i in 0..3 {
                let d = g.dx[i];
                if d > 0 {
                    // w + d*n >= 0  <=>  n >= ceil(-w / d)
                    let span = (g.maxx - g.minx + 1) as i64;
                    let n = ((-w[i]).div_euclid(d) + ((-w[i]).rem_euclid(d) != 0) as i64).clamp(0, span);
                    xs = xs.max(g.minx + n as i32);
                } else if d < 0 {
                    // w + d*n >= 0  <=>  n <= floor(w / -d)
                    if w[i] < 0 {
                        xe = g.minx - 1;
                    } else {
                        xe = xe.min(g.minx + (w[i] / -d).min((g.maxx - g.minx + 1) as i64) as i32);
                    }
                } else if w[i] < 0 {
                    xe = g.minx - 1;
                }
            }
            if xs > xe {
                continue;
            }
            let row = Row::new(pipe, py as u32);
            let n = (xs - g.minx) as i64;
            let mut acc = g.planes.row(k);
            plane_step(&mut acc, &g.planes.dx, n);
            let stq_on = pipe.tme && !pipe.fst;
            let mut uv = if stq_on {
                let mut stq = g.stq.row(k);
                plane_step(&mut stq, &g.stq.dx, n);
                SpanUv::stq(stq, &g.stq.dx, g.stq_exp, (xe - xs) as i64, &pipe.tex)
            } else {
                SpanUv::Linear { u: acc[P_U], du: g.planes.dx[P_U], v: acc[P_V], dv: g.planes.dx[P_V] }
            };
            if pipe.fast {
                let args = FastTri { row: &row, xs, xe, acc, d: &g.planes.dx, uv };
                if self.sprite_like_tri_row(&args) {
                    continue;
                }
                let div = matches!(uv, SpanUv::Divide { .. });
                match (div, pipe.bilinear, pipe.abe, pipe.ate) {
                    (false, false, false, false) => self.fast_tri_row::<false, false, false, false>(&args),
                    (false, false, false, true) => self.fast_tri_row::<false, false, false, true>(&args),
                    (false, false, true, false) => self.fast_tri_row::<false, false, true, false>(&args),
                    (false, false, true, true) => self.fast_tri_row::<false, false, true, true>(&args),
                    (false, true, false, false) => self.fast_tri_row::<false, true, false, false>(&args),
                    (false, true, false, true) => self.fast_tri_row::<false, true, false, true>(&args),
                    (false, true, true, false) => self.fast_tri_row::<false, true, true, false>(&args),
                    (false, true, true, true) => self.fast_tri_row::<false, true, true, true>(&args),
                    (true, false, false, false) => self.fast_tri_row::<true, false, false, false>(&args),
                    (true, false, false, true) => self.fast_tri_row::<true, false, false, true>(&args),
                    (true, false, true, false) => self.fast_tri_row::<true, false, true, false>(&args),
                    (true, false, true, true) => self.fast_tri_row::<true, false, true, true>(&args),
                    (true, true, false, false) => self.fast_tri_row::<true, true, false, false>(&args),
                    (true, true, false, true) => self.fast_tri_row::<true, true, false, true>(&args),
                    (true, true, true, false) => self.fast_tri_row::<true, true, true, false>(&args),
                    (true, true, true, true) => self.fast_tri_row::<true, true, true, true>(&args),
                }
                continue;
            }
            let _p = crate::prof::scope(crate::prof::Slot::GsGeneric);
            for px in xs..=xe {
                let mut frag = plane_frag(&acc);
                plane_step(&mut acc, &g.planes.dx, 1);
                // A span that does not address by STQ never pays the divide.
                if stq_on {
                    (frag.u, frag.v) = uv.uv(&pipe.tex);
                    uv.step(1);
                }
                let texel = if pipe.tme { self.sample_cached(&frag) } else { 0 };
                self.shade_row_px(&row, px as u32, frag, texel);
            }
        }
    }

    /// A triangle span with a flat colour, constant texture row and
    /// linear u — an axis-aligned quad drawn as triangles, the common 2D
    /// case — is a sprite row: decode its texture row(s) once and run
    /// [`Painter::fast_sprite_row`]. Returns false when the span does not
    /// qualify.
    fn sprite_like_tri_row(&mut self, a: &FastTri) -> bool {
        let pipe = self.pipe;
        let d = a.d;
        let SpanUv::Linear { u: ua, du, .. } = a.uv else {
            return false;
        };
        if d[..4] != [0; 4] || (pipe.z_touched && d[P_Z] != 0) {
            return false;
        }
        let mut end = a.uv;
        end.step((a.xe - a.xs) as i64);
        let ((u_a, v_a), (u_b, v_b)) = (a.uv.uv(&pipe.tex), end.uv(&pipe.tex));
        let (ulo, uhi) = (u_a.min(u_b), u_a.max(u_b));
        // The texture row(s) must be the same at both ends (v is monotonic
        // along the span, so then everywhere between).
        let (y_row, wy, u_lo, u_hi) = if pipe.bilinear {
            let ((ra, wa), (rb, wb)) = (bilinear_tap(v_a), bilinear_tap(v_b));
            if ra != rb || wa != wb {
                return false;
            }
            (ra, wa, bilinear_tap(ulo).0, bilinear_tap(uhi).0 + 1)
        } else {
            if v_a >> 8 != v_b >> 8 {
                return false;
            }
            (v_a >> 8, 0, ulo >> 8, uhi >> 8)
        };
        if u_hi - u_lo >= 4096 {
            return false;
        }
        self.fill_tex_row(0, y_row, u_lo, u_hi);
        if pipe.bilinear {
            self.fill_tex_row(1, y_row + 1, u_lo, u_hi);
        }
        let [row0, row1] = std::mem::take(&mut self.scratch.tex_rows);
        let frag = plane_frag(&a.acc);
        let args = FastRow {
            row: a.row,
            pxa: a.xs,
            pxb: a.xe + 1,
            frag: &frag,
            row0: &row0.data,
            row1: &row1.data,
            u_lo,
            wy,
            ua,
            du,
            z: frag.z,
        };
        match (pipe.bilinear, pipe.abe, pipe.ate) {
            (false, false, false) => self.fast_sprite_row::<false, false, false, false>(&args),
            (false, false, true) => self.fast_sprite_row::<false, false, false, true>(&args),
            (false, true, false) => self.fast_sprite_row::<false, false, true, false>(&args),
            (false, true, true) => self.fast_sprite_row::<false, false, true, true>(&args),
            (true, false, false) => self.fast_sprite_row::<false, true, false, false>(&args),
            (true, false, true) => self.fast_sprite_row::<false, true, false, true>(&args),
            (true, true, false) => self.fast_sprite_row::<false, true, true, false>(&args),
            (true, true, true) => self.fast_sprite_row::<false, true, true, true>(&args),
        }
        self.scratch.tex_rows = [row0, row1];
        true
    }

    /// Textured MODULATE triangle span for `PixelPipe::fast` setups: the
    /// attributes step incrementally along the row, texels come through the
    /// row cache, and the filter / alpha test / blend are compile-time
    /// choices (see [`Painter::fast_sprite_row`]). `DIV` is whether the span
    /// divides STQ per pixel ([`SpanUv::Divide`]).
    #[inline(never)]
    fn fast_tri_row<const DIV: bool, const BIL: bool, const ABE: bool, const ATE: bool>(&mut self, a: &FastTri) {
        let _p = crate::prof::scope(crate::prof::Slot::GsFastTri);
        let pipe = self.pipe;
        let row = a.row;
        let y = row.y;
        let n = (a.xe - a.xs + 1) as u64;
        self.scratch.pixels += n;
        self.scratch.tex_samples[pipe.tex.psm as usize] += n;
        #[cfg(feature = "profile")]
        {
            let k = pipe.profile_key(false);
            crate::prof::count_pixels(k, n);
        }
        let tcc = pipe.tcc;
        let (atst, aref, afail) = (pipe.atst, pipe.aref, pipe.afail);
        let blend = Blend::new(pipe);
        let canvas = self.canvas;
        let fb24 = pipe.fb24;
        let ztest = ZTest::new(pipe);
        let d = a.d;
        let mut acc = a.acc;
        let (mut lin, dlin, mut stq, dstq, exp) = match a.uv {
            SpanUv::Linear { u, du, v, dv } => ([u, v], [du, dv], [0; 3], [0; 3], [0; 3]),
            SpanUv::Divide { stq, d, exp } => ([0; 2], [0; 2], stq, d, exp),
        };
        let tf = TexFetch::new(&pipe.tex);
        // The decoded-row cache pays off when the span stays on one or two
        // texture rows and is magnified (it decodes each texel once); a
        // mapping that walks v along the row, or a minified one that skips
        // texels, would refill the 32-texel chunks every few pixels, so
        // those sample VRAM directly.
        let direct = {
            let span = (a.xe - a.xs) as i64;
            let mut end = a.uv;
            end.step(span);
            let (us, vs) = a.uv.uv(&pipe.tex);
            let (ue, ve) = end.uv(&pipe.tex);
            (ve as i64 - vs as i64).abs() >= 256 || (ue as i64 - us as i64).abs() > 256 * (2 * span + 8)
        };
        for px in a.xs..=a.xe {
            let (u, v) = if DIV {
                let uv = stq_coords(&stq, exp, &pipe.tex);
                plane_step(&mut stq, &dstq, 1);
                uv
            } else {
                let uv = (plane_uv(lin[0]), plane_uv(lin[1]));
                plane_step(&mut lin, &dlin, 1);
                uv
            };
            let texel = if direct {
                if BIL { self.sample_bilinear_direct(tf, u, v) } else { self.texel(u >> 8, v >> 8) }
            } else if BIL {
                self.sample_bilinear_cached(u, v)
            } else {
                self.cached_texel(0, u >> 8, v >> 8)
            };
            let (cr, cg, cb, ca) = (plane_u8(acc[0]), plane_u8(acc[1]), plane_u8(acc[2]), plane_u8(acc[3]));
            let z = plane_z(acc[P_Z]) & pipe.zmask;
            plane_step(&mut acc, d, 1);
            let ta = texel >> 24;
            let a8 = if tcc { ((ta * ca) >> 7).min(255) } else { ca };
            let (mut write_z, mut keep_dst_alpha) = (true, false);
            if ATE {
                let pass = match atst {
                    0 => false,
                    1 => true,
                    2 => a8 < aref,
                    3 => a8 <= aref,
                    4 => a8 == aref,
                    5 => a8 >= aref,
                    6 => a8 > aref,
                    _ => a8 != aref,
                };
                if !pass {
                    match afail {
                        0 => continue, // KEEP
                        2 => {
                            // ZB_ONLY: the pixel still updates Z.
                            ztest.pass(canvas, row, px as u32, z);
                            continue;
                        }
                        1 => write_z = false,
                        _ => {
                            write_z = false;
                            keep_dst_alpha = true;
                        }
                    }
                }
            }
            if ztest.on {
                let zok = if write_z {
                    ztest.pass(canvas, row, px as u32, z)
                } else {
                    ztest.test(canvas, row, px as u32, z)
                };
                if !zok {
                    continue;
                }
            }
            let mut out = Modulate::new(cr, cg, cb, ca, tcc).apply(texel);
            let fb_off = (row.fb_base + layout::col_off32(y, px as u32, false)) & canvas.mask();
            let dst = if ABE || fb24 || keep_dst_alpha { canvas.rd32(fb_off) } else { 0 };
            if ABE {
                out = blend.apply(out, dst, a8);
            }
            if fb24 || keep_dst_alpha {
                // PSMCT24 frame, or RGB_ONLY: the alpha byte belongs to
                // whatever shares the word.
                out = (out & 0xFF_FFFF) | (dst & 0xFF00_0000);
            }
            canvas.wr32(fb_off, out);
        }
    }

    /// Bilinear texel at `(u, v)` (1/256 texel) through the row cache
    /// (the bilinear half of [`Painter::sample_cached`]).
    #[inline(always)]
    fn sample_bilinear_cached(&mut self, u: i32, v: i32) -> u32 {
        let pipe = self.pipe;
        let ti = &pipe.tex;
        let (x0, fx) = bilinear_tap(u);
        let (y0, fy) = bilinear_tap(v);
        if fx | fy == 0 {
            return self.cached_texel(0, x0, y0);
        }
        // Common case: both rows cached and the 2x2 footprint inside them.
        let (r0, r1) = (&self.scratch.tex_rows[0], &self.scratch.tex_rows[1]);
        if r0.key == (ti.tex0, y0)
            && r1.key == (ti.tex0, y0 + 1)
            && x0 >= r0.u_lo
            && x0 + 1 < r0.u_lo + r0.data.len() as i32
            && x0 >= r1.u_lo
            && x0 + 1 < r1.u_lo + r1.data.len() as i32
        {
            let (i0, i1) = ((x0 - r0.u_lo) as usize, (x0 - r1.u_lo) as usize);
            return bilerp_rgba(r0.data[i0], r0.data[i0 + 1], r1.data[i1], r1.data[i1 + 1], fx, fy);
        }
        let t00 = self.cached_texel(0, x0, y0);
        let t10 = self.cached_texel(0, x0 + 1, y0);
        let t01 = self.cached_texel(1, x0, y0 + 1);
        let t11 = self.cached_texel(1, x0 + 1, y0 + 1);
        bilerp_rgba(t00, t10, t01, t11, fx, fy)
    }

    /// Make `tex_rows[slot]` hold texels `u_lo..=u_hi` of texture row `y`
    /// (wrapped/clamped like any sample); reuses the previous contents when
    /// they already cover the request.
    fn fill_tex_row(&mut self, slot: usize, y: i32, u_lo: i32, u_hi: i32) {
        let _p = crate::prof::scope(crate::prof::Slot::GsTexFill);
        let ti = &self.pipe.tex;
        let key = (ti.tex0, y);
        let covers = |row: &TexRow| {
            row.key == key && row.u_lo == u_lo && row.u_lo + row.data.len() as i32 > u_hi
        };
        if covers(&self.scratch.tex_rows[slot]) {
            return;
        }
        // The other slot may hold this very row (the previous output row's
        // second tap row becomes this row's first).
        if covers(&self.scratch.tex_rows[slot ^ 1]) {
            self.scratch.tex_rows.swap(0, 1);
            return;
        }
        let mut row = std::mem::take(&mut self.scratch.tex_rows[slot]);
        row.key = key;
        row.u_lo = u_lo;
        row.data.clear();
        row.data.reserve((u_hi - u_lo + 1) as usize);
        let v = wrap(y, ti.wmt, ti.th as i32, ti.minv, ti.maxv) as u32;
        let (tex, tm) = (self.tex, self.tex.mask());
        // The row's texture line is fixed: address it as base + column
        // table for the formats the fast paths matter for.
        match ti.psm {
            PSMT8 => {
                let base = layout::row_base8(ti.tbp, ti.tbw, v);
                for u in u_lo..=u_hi {
                    let u = wrap(u, ti.wms, ti.tw as i32, ti.minu, ti.maxu) as u32;
                    let idx = tex.rd8((base + layout::col_off8(v, u)) & tm);
                    row.data.push(self.clut[idx as usize]);
                }
            }
            PSMCT32 | PSMCT24 | PSMT8H | PSMT4HL | PSMT4HH => {
                let base = layout::row_base32(ti.tbp, ti.tbw, v, false);
                if matches!(ti.psm, PSMCT32 | PSMCT24) && wrap_identity(u_lo, u_hi, ti) {
                    // No wrapping in the span: an even x and its neighbour
                    // share one aligned 8-byte column pair, so most of the
                    // row moves as u64 loads with the mask/alpha applied
                    // branchlessly (CT32: keep all, CT24: substitute TA0).
                    let (m, or) = if ti.psm == PSMCT32 {
                        (u32::MAX, 0)
                    } else {
                        (0xFF_FFFF, ((ti.texa & 0xFF) as u32) << 24)
                    };
                    let at = |u: u32| (base + layout::col_off32(v, u, false)) & tm;
                    let mut u = u_lo as u32;
                    if u & 1 != 0 {
                        row.data.push((tex.rd32(at(u)) & m) | or);
                        u += 1;
                    }
                    while (u + 1) as i32 <= u_hi {
                        let pair = tex.rd64(at(u));
                        row.data.push((pair as u32 & m) | or);
                        row.data.push(((pair >> 32) as u32 & m) | or);
                        u += 2;
                    }
                    if u as i32 <= u_hi {
                        row.data.push((tex.rd32(at(u)) & m) | or);
                    }
                } else {
                    for u in u_lo..=u_hi {
                        let u = wrap(u, ti.wms, ti.tw as i32, ti.minu, ti.maxu) as u32;
                        let px = tex.rd32((base + layout::col_off32(v, u, false)) & tm);
                        row.data.push(match ti.psm {
                            PSMCT32 => px,
                            PSMCT24 => (px & 0xFF_FFFF) | (((ti.texa & 0xFF) as u32) << 24),
                            PSMT8H => self.clut[(px >> 24) as usize],
                            PSMT4HL => self.clut[((px >> 24) & 0xF) as usize + ti.clut_base],
                            _ => self.clut[(px >> 28) as usize + ti.clut_base],
                        });
                    }
                }
            }
            PSMCT16 | PSMCT16S => {
                let s = ti.psm == PSMCT16S;
                let base = layout::row_base16(ti.tbp, ti.tbw, v);
                let at =
                    |u: u32| (base + layout::col_off16(v, u, s, false)) & tm;
                if wrap_identity(u_lo, u_hi, ti) {
                    for u in u_lo..=u_hi {
                        row.data.push(expand16(tex.rd16(at(u as u32)), ti.texa));
                    }
                } else {
                    for u in u_lo..=u_hi {
                        let u = wrap(u, ti.wms, ti.tw as i32, ti.minu, ti.maxu) as u32;
                        row.data.push(expand16(tex.rd16(at(u)), ti.texa));
                    }
                }
            }
            _ => {
                for u in u_lo..=u_hi {
                    row.data.push(self.texel(u, y));
                }
            }
        }
        #[cfg(feature = "profile")]
        FILL_TEXELS[(ti.psm & 63) as usize]
            .fetch_add(row.data.len() as u64, core::sync::atomic::Ordering::Relaxed);
        self.scratch.tex_rows[slot] = row;
    }

    /// [`Painter::sample`] through the decoded-row cache: texels come from
    /// `tex_rows`, refilled in 32-texel chunks around a miss. Same texels
    /// and weights as the direct path.
    fn sample_cached(&mut self, frag: &Frag) -> u32 {
        let pipe = self.pipe;
        let (u, v) = (frag.u, frag.v);
        if !pipe.bilinear {
            return self.cached_texel(0, u >> 8, v >> 8);
        }
        self.sample_bilinear_cached(u, v)
    }

    #[inline(always)]
    fn cached_texel(&mut self, slot: usize, u: i32, y: i32) -> u32 {
        let row = &self.scratch.tex_rows[slot];
        if row.key == (self.pipe.tex.tex0, y) && u >= row.u_lo && u < row.u_lo + row.data.len() as i32 {
            return row.data[(u - row.u_lo) as usize];
        }
        self.fill_tex_row(slot, y, u - 8, u + 23);
        self.scratch.tex_rows[slot].data[8]
    }

    /// Constant-colour sprite row (`PixelPipe::flat_fill`): the alpha test
    /// is evaluated once, then the colour (and Z when ZTE ALWAYS writes it)
    /// is stored two pixels at a time — a 32-bit column holds pixel pairs
    /// (x even, x+1) in adjacent words. Blending or a 24-bit frame read
    /// the destination per pixel instead. Same results as
    /// [`Painter::shade_row_px`].
    #[inline(never)]
    fn flat_sprite_row(&mut self, row: &Row, pxa: i32, pxb: i32, frag: &Frag) {
        let _p = crate::prof::scope(crate::prof::Slot::GsFlat);
        let pipe = self.pipe;
        let y = row.y;
        let n = (pxb - pxa) as u64;
        self.scratch.pixels += n;
        #[cfg(feature = "profile")]
        {
            let k = pipe.profile_key(false);
            crate::prof::count_pixels(k, n);
        }
        let (r, g, b, a) = (frag.r, frag.g, frag.b, frag.a);
        // The colour is constant, so the alpha test decides the whole row;
        // AFAIL picks what a failing row still updates, as in
        // `shade_row_px`.
        let (mut write_fb, mut alpha_z, mut keep_dst_alpha) = (true, true, false);
        if pipe.ate {
            let aref = pipe.aref;
            let pass = match pipe.atst {
                0 => false,
                1 => true,
                2 => a < aref,
                3 => a <= aref,
                4 => a == aref,
                5 => a >= aref,
                6 => a > aref,
                _ => a != aref,
            };
            if !pass {
                match pipe.afail {
                    0 => return,
                    1 => alpha_z = false,
                    2 => write_fb = false,
                    _ => {
                        alpha_z = false;
                        keep_dst_alpha = true;
                    }
                }
            }
        }
        let out = r | (g << 8) | (b << 16) | (a.min(255) << 24);
        let write_z = pipe.zte && !pipe.zmsk && alpha_z;
        let z = frag.z & pipe.zmask;
        let z_merge = pipe.zmask != u32::MAX;
        let canvas = self.canvas;
        let m = canvas.mask();
        let fb_at = |x: i32| (row.fb_base + layout::col_off32(y, x as u32, false)) & m;
        let z_at = |x: i32| (row.z_base + layout::col_off32(y, x as u32, true)) & m;
        let put_z = |x: i32| {
            let o = z_at(x);
            if z_merge {
                canvas.wr32(o, (canvas.rd32(o) & !pipe.zmask) | z);
            } else {
                canvas.wr32(o, z);
            }
        };
        if !write_fb {
            if write_z {
                for px in pxa..pxb {
                    put_z(px);
                }
            }
            return;
        }
        if pipe.abe || pipe.fb24 || keep_dst_alpha {
            // Destination-dependent: blend the constant colour per pixel.
            let blend = Blend::new(pipe);
            for px in pxa..pxb {
                let o = fb_at(px);
                let dst = canvas.rd32(o);
                let mut v = out;
                if pipe.abe {
                    v = blend.apply(out, dst, a);
                }
                if pipe.fb24 || keep_dst_alpha {
                    v = (v & 0xFF_FFFF) | (dst & 0xFF00_0000);
                }
                canvas.wr32(o, v);
                if write_z {
                    put_z(px);
                }
            }
            return;
        }
        let mut px = pxa;
        if px & 1 != 0 {
            canvas.wr32(fb_at(px), out);
            if write_z {
                put_z(px);
            }
            px += 1;
        }
        let pair = u64::from(out) | (u64::from(out) << 32);
        let zpair = u64::from(z) | (u64::from(z) << 32);
        while px + 1 < pxb {
            // Even x: its pair partner sits in the next word (unless the
            // pair straddles the end of VRAM).
            let o = fb_at(px);
            if o + 8 <= canvas.size() {
                canvas.wr64(o, pair);
            } else {
                canvas.wr32(o, out);
                canvas.wr32(fb_at(px + 1), out);
            }
            if write_z {
                let zo = z_at(px);
                if z_merge || zo + 8 > canvas.size() {
                    put_z(px);
                    put_z(px + 1);
                } else {
                    canvas.wr64(zo, zpair);
                }
            }
            px += 2;
        }
        if px < pxb {
            canvas.wr32(fb_at(px), out);
            if write_z {
                put_z(px);
            }
        }
    }

    /// The textured sprite row loop for `PixelPipe::fast` setups: u is
    /// stepped in fixed point, the Z / frame-mask / 24-bit paths are gone,
    /// the filter, alpha test and blend are compile-time choices and the
    /// colour modulation runs on SSE2 lanes. Same results as
    /// [`Painter::shade_row_px`], which reads the same fixed-point u.
    #[inline(never)]
    fn fast_sprite_row<const DEC: bool, const BIL: bool, const ABE: bool, const ATE: bool>(&mut self, a: &FastRow) {
        let _p = crate::prof::scope(crate::prof::Slot::GsFastSprite);
        let pipe = self.pipe;
        let n = (a.pxb - a.pxa) as u64;
        self.scratch.pixels += n;
        self.scratch.tex_samples[pipe.tex.psm as usize] += n;
        #[cfg(feature = "profile")]
        {
            let frag = a.frag;
            let neutral = frag.r == 128 && frag.g == 128 && frag.b == 128 && frag.a == 128;
            let k = pipe.profile_key(neutral);
            crate::prof::count_pixels(k, n);
            let cls = if !BIL {
                0
            } else {
                let wx0 = (((a.ua - (1i64 << (TEXEL - 1))) >> FRAC) & 0xFF) as u32;
                if a.du & ((1i64 << TEXEL) - 1) != 0 {
                    5
                } else if wx0 == 0 && a.wy == 0 {
                    1
                } else if a.wy == 0 {
                    2
                } else if wx0 == 0 {
                    3
                } else {
                    4
                }
            };
            BIL_CLASSES[cls].fetch_add(n, core::sync::atomic::Ordering::Relaxed);
        }
        if BIL && a.du & ((1i64 << TEXEL) - 1) == 0 {
            // An integral texel step keeps the filter weights constant
            // across the row (the OSD's half-texel blur copies): filter
            // the texel run once, then the nearest loop reads it 1:1.
            let wx = (((a.ua - (1i64 << (TEXEL - 1))) >> FRAC) & 0xFF) as u32;
            let mut filtered = core::mem::take(&mut self.scratch.filtered);
            Self::prefilter_const(&mut filtered, a, wx);
            let fa = FastRow { row0: &filtered, row1: &filtered, u_lo: 0, ua: 0, du: 1i64 << TEXEL, wy: 0, ..*a };
            self.sprite_row_px::<DEC, false, ABE, ATE>(&fa);
            self.scratch.filtered = filtered;
            return;
        }
        self.sprite_row_px::<DEC, BIL, ABE, ATE>(a);
    }

    /// Fill `dst` with the row's filtered texels for a constant-weight
    /// bilinear sprite row: per pixel the taps move by the integral `du`
    /// while `wx`/`wy` stay fixed. The in-bounds run with a step of one is
    /// done two pixels per SSE2/NEON vector with exactly the operation
    /// order of [`bilerp_sse2`]/[`bilerp_neon`], so the results stay
    /// bit-identical to the per-pixel path.
    fn prefilter_const(dst: &mut Vec<u32>, a: &FastRow, wx: u32) {
        let count = (a.pxb - a.pxa).max(0) as usize;
        dst.clear();
        dst.reserve(count);
        let last0 = a.row0.len().saturating_sub(2) as i64;
        let step = a.du >> TEXEL;
        let i0 = ((a.ua - (1i64 << (TEXEL - 1))) >> TEXEL) - a.u_lo as i64;
        let clamp = |k: usize| (i0 + step * k as i64).clamp(0, last0) as usize;
        if wx | a.wy == 0 {
            // Both weights zero: the filter is a plain texel fetch.
            for k in 0..count {
                dst.push(a.row0[clamp(k)]);
            }
            return;
        }
        if step != 1 {
            for k in 0..count {
                let i = clamp(k);
                dst.push(bilerp_rgba(a.row0[i], a.row0[i + 1], a.row1[i], a.row1[i + 1], wx, a.wy));
            }
            return;
        }
        // Step one: clamping only trims the ends, the middle indexes are
        // `i0 + k` and contiguous.
        let k_lo = (-i0).clamp(0, count as i64) as usize;
        let k_hi = (last0 - i0 + 1).clamp(k_lo as i64, count as i64) as usize;
        for k in 0..k_lo {
            let i = clamp(k);
            dst.push(bilerp_rgba(a.row0[i], a.row0[i + 1], a.row1[i], a.row1[i + 1], wx, a.wy));
        }
        let mut k = k_lo;
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            let (wxl, wxr) = (256 - wx, wx);
            let (wyl, wyr) = (256 - a.wy, a.wy);
            // SAFETY: SSE2 baseline; all loads stay in bounds (pixel k+1
            // reads texels up to i0+k+2 <= last0+1).
            unsafe {
                let zero = _mm_setzero_si128();
                let (wxl, wxr) = (_mm_set1_epi16(wxl as i16), _mm_set1_epi16(wxr as i16));
                let (wyl, wyr) = (_mm_set1_epi16(wyl as i16), _mm_set1_epi16(wyr as i16));
                let lerp = |l: __m128i, r: __m128i, wl: __m128i, wr: __m128i| {
                    _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(l, wl), _mm_mullo_epi16(r, wr)), 8)
                };
                while k + 1 < k_hi {
                    let i = (i0 + k as i64) as usize;
                    let two = |r: &[u32], at: usize| {
                        _mm_unpacklo_epi8(_mm_loadl_epi64(r.as_ptr().add(at) as *const __m128i), zero)
                    };
                    let top = lerp(two(a.row0, i), two(a.row0, i + 1), wxl, wxr);
                    let bot = lerp(two(a.row1, i), two(a.row1, i + 1), wxl, wxr);
                    let out = _mm_packus_epi16(lerp(top, bot, wyl, wyr), zero);
                    let mut pair = [0u32; 2];
                    _mm_storel_epi64(pair.as_mut_ptr() as *mut __m128i, out);
                    dst.extend_from_slice(&pair);
                    k += 2;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let (wxl, wxr) = (256 - wx, wx);
            let (wyl, wyr) = (256 - a.wy, a.wy);
            // SAFETY: NEON is aarch64 baseline; all loads stay in bounds
            // (pixel k+1 reads texels up to i0+k+2 <= last0+1).
            unsafe {
                let (wxl, wxr) = (vdupq_n_u16(wxl as u16), vdupq_n_u16(wxr as u16));
                let (wyl, wyr) = (vdupq_n_u16(wyl as u16), vdupq_n_u16(wyr as u16));
                let lerp = |l: uint16x8_t, r: uint16x8_t, wl: uint16x8_t, wr: uint16x8_t| {
                    vshrq_n_u16::<8>(vmlaq_u16(vmulq_u16(l, wl), r, wr))
                };
                while k + 1 < k_hi {
                    let i = (i0 + k as i64) as usize;
                    let two = |r: &[u32], at: usize| vmovl_u8(vld1_u8(r.as_ptr().add(at) as *const u8));
                    let top = lerp(two(a.row0, i), two(a.row0, i + 1), wxl, wxr);
                    let bot = lerp(two(a.row1, i), two(a.row1, i + 1), wxl, wxr);
                    let out = vqmovn_u16(lerp(top, bot, wyl, wyr));
                    let mut pair = [0u32; 2];
                    vst1_u8(pair.as_mut_ptr() as *mut u8, out);
                    dst.extend_from_slice(&pair);
                    k += 2;
                }
            }
        }
        for k in k..k_hi {
            let i = (i0 + k as i64) as usize;
            dst.push(bilerp_rgba(a.row0[i], a.row0[i + 1], a.row1[i], a.row1[i + 1], wx, a.wy));
        }
        for k in k_hi..count {
            let i = clamp(k);
            dst.push(bilerp_rgba(a.row0[i], a.row0[i + 1], a.row1[i], a.row1[i + 1], wx, a.wy));
        }
    }

    /// The pixel half of [`Painter::fast_sprite_row`], after the row's
    /// texel addressing has been decided.
    #[inline(never)]
    fn sprite_row_px<const DEC: bool, const BIL: bool, const ABE: bool, const ATE: bool>(&mut self, a: &FastRow) {
        let pipe = self.pipe;
        let (row, frag) = (a.row, a.frag);
        let y = row.y;
        let (cr, cg, cb, ca) = (frag.r, frag.g, frag.b, frag.a);
        let tcc = pipe.tcc;
        let (atst, aref, afail) = (pipe.atst, pipe.aref, pipe.afail);
        let blend = Blend::new(pipe);
        let canvas = self.canvas;
        let fb24 = pipe.fb24;
        let ztest = ZTest::new(pipe);
        let z = a.z & pipe.zmask;
        let (row0, row1) = (a.row0, a.row1);
        let last0 = row0.len().saturating_sub(if BIL { 2 } else { 1 });
        let mut u = a.ua - if BIL { 1i64 << (TEXEL - 1) } else { 0 };
        let mod_lanes = Modulate::new(cr, cg, cb, ca, tcc);
        let _ = &mod_lanes;
        for px in a.pxa..a.pxb {
            // Texel: floor(u) (nearest) or the four taps around u - 0.5.
            let ix = (u >> TEXEL) as i32;
            let i = ((ix - a.u_lo).max(0) as usize).min(last0);
            let texel = if BIL {
                let wx = ((u >> FRAC) & 0xFF) as u32;
                if wx | a.wy == 0 {
                    row0[i]
                } else {
                    bilerp_rgba(row0[i], row0[i + 1], row1[i], row1[i + 1], wx, a.wy)
                }
            } else {
                row0[i]
            };
            u += a.du;
            let ta = texel >> 24;
            // DECAL takes the texel's alpha as it stands; MODULATE scales
            // the vertex alpha by it, saturating as `Modulate` does.
            let a8 = if DEC {
                if tcc { ta } else { ca }
            } else if tcc {
                ((ta * ca) >> 7).min(255)
            } else {
                ca
            };
            let (mut write_z, mut keep_dst_alpha) = (true, false);
            if ATE {
                let pass = match atst {
                    0 => false,
                    1 => true,
                    2 => a8 < aref,
                    3 => a8 <= aref,
                    4 => a8 == aref,
                    5 => a8 >= aref,
                    6 => a8 > aref,
                    _ => a8 != aref,
                };
                if !pass {
                    match afail {
                        0 => continue, // KEEP
                        2 => {
                            // ZB_ONLY: the pixel still updates Z.
                            ztest.pass(canvas, row, px as u32, z);
                            continue;
                        }
                        1 => write_z = false,
                        _ => {
                            write_z = false;
                            keep_dst_alpha = true;
                        }
                    }
                }
            }
            if ztest.on {
                let zok = if write_z {
                    ztest.pass(canvas, row, px as u32, z)
                } else {
                    ztest.test(canvas, row, px as u32, z)
                };
                if !zok {
                    continue;
                }
            }
            let mut out = if DEC {
                (texel & 0x00FF_FFFF) | (a8 << 24)
            } else {
                mod_lanes.apply(texel)
            };
            let fb_off = (row.fb_base + layout::col_off32(y, px as u32, false)) & canvas.mask();
            let dst = if ABE || fb24 || keep_dst_alpha { canvas.rd32(fb_off) } else { 0 };
            if ABE {
                out = blend.apply(out, dst, a8);
            }
            if fb24 || keep_dst_alpha {
                // PSMCT24 frame, or RGB_ONLY: the alpha byte belongs to
                // whatever shares the word.
                out = (out & 0xFF_FFFF) | (dst & 0xFF00_0000);
            }
            canvas.wr32(fb_off, out);
        }
    }

    /// The pixel pipeline proper: `row` carries the scanline's frame/Z
    /// buffer bases so per-pixel addressing is a table lookup. The caller
    /// has already clipped to the scissor box. Color math is integer, as
    /// on hardware: interpolated colors truncate to 8 bits first.
    #[inline(always)]
    fn shade_row_px(&mut self, row: &Row, x: u32, frag: Frag, texel: u32) {
        let pipe = self.pipe;
        let y = row.y;
        self.scratch.pixels += 1;
        #[cfg(feature = "profile")]
        {
            let neutral = frag.r == 128 && frag.g == 128 && frag.b == 128 && frag.a == 128;
            crate::prof::count_pixel(pipe.profile_key(neutral));
        }

        // Source color: vertex color, optionally combined with a texel.
        let (mut r, mut g, mut b, mut a) = (frag.r, frag.g, frag.b, frag.a);
        if pipe.tme {
            self.scratch.tex_samples[pipe.tex.psm as usize] += 1;
            let (tr, tg, tb, ta) = (texel & 0xFF, (texel >> 8) & 0xFF, (texel >> 16) & 0xFF, texel >> 24);
            match pipe.tfx {
                0 => {
                    // MODULATE
                    r = ((tr * r) >> 7).min(255);
                    g = ((tg * g) >> 7).min(255);
                    b = ((tb * b) >> 7).min(255);
                    if pipe.tcc {
                        a = ((ta * a) >> 7).min(255);
                    }
                }
                1 => {
                    // DECAL
                    r = tr;
                    g = tg;
                    b = tb;
                    if pipe.tcc {
                        a = ta;
                    }
                }
                _ => {
                    // HIGHLIGHT/HIGHLIGHT2: approximate.
                    r = (((tr * r) >> 7) + a).min(255);
                    g = (((tg * g) >> 7) + a).min(255);
                    b = (((tb * b) >> 7) + a).min(255);
                    if pipe.tcc {
                        a = ta;
                    }
                }
            }
        }

        // GS fogging, per the GS User's Manual: the fragment fades to FOGCOL as
        // F falls. Hardware divides by 256, not 255, so F = 0xFF is very
        // slightly short of the unfogged colour.
        if pipe.fge {
            let f = frag.f;
            let fog_r = pipe.fogcol & 0xFF;
            let fog_g = (pipe.fogcol >> 8) & 0xFF;
            let fog_b = (pipe.fogcol >> 16) & 0xFF;
            r = (r * f + fog_r * (0xFF - f)) >> 8;
            g = (g * f + fog_g * (0xFF - f)) >> 8;
            b = (b * f + fog_b * (0xFF - f)) >> 8;
        }

        // Alpha test. AFAIL decides what a failing pixel still updates:
        // FB_ONLY leaves Z alone, ZB_ONLY updates only Z, RGB_ONLY keeps
        // the destination alpha as well as Z.
        let (mut write_z, mut write_fb, mut keep_dst_alpha) = (true, true, false);
        if pipe.ate {
            let aref = pipe.aref;
            let pass = match pipe.atst {
                0 => false,
                1 => true,
                2 => a < aref,
                3 => a <= aref,
                4 => a == aref,
                5 => a >= aref,
                6 => a > aref,
                _ => a != aref,
            };
            if !pass {
                match pipe.afail {
                    0 => return, // KEEP
                    1 => write_z = false,
                    2 => write_fb = false,
                    _ => {
                        write_z = false;
                        keep_dst_alpha = true;
                    }
                }
            }
        }

        // Depth test (linear z buffer, PSMZ32-style storage).
        let zmask = pipe.zmask;
        let z_off = (row.z_base + layout::col_off32(y, x, true)) & self.canvas.mask();
        let fb_off = (row.fb_base + layout::col_off32(y, x, false)) & self.canvas.mask();
        // ZTST ALWAYS with the Z write masked touches nothing: skip the Z
        // read (every in-game sprite of Amagami draws that way).
        if pipe.zte && !(pipe.ztst == 1 && pipe.zmsk) {
            let zcur = self.canvas.rd32(z_off);
            let z = frag.z & zmask;
            let pass = match pipe.ztst {
                0 => false,
                1 => true,
                2 => z >= (zcur & zmask),
                _ => z > (zcur & zmask),
            };
            if !pass {
                return;
            }
            if !pipe.zmsk && write_z {
                self.canvas.wr32(z_off, (zcur & !zmask) | z);
            }
        }
        if !write_fb {
            return;
        }

        // Destination pixel, only when something depends on it.
        let dst = if pipe.abe || pipe.fbmsk != 0 || pipe.fb24 || keep_dst_alpha {
            self.canvas.rd32(fb_off)
        } else {
            0
        };

        if pipe.abe {
            // ALPHA: Cv = ((A - B) * C >> 7) + D, on three 21-bit lanes of a
            // u64 (R at 0, G at 21, B at 42). With the identity
            // floor(((A-B)*C + 128*D) / 128) = ((A-B)*C >> 7) + D and a
            // per-lane bias of 2^16 the lanes stay positive and disjoint;
            // each lane then decodes to (lane >> 7) - 512, clamped to 8 bits.
            let src = spread21(r | (g << 8) | (b << 16));
            let dstc = spread21(dst & 0xFF_FFFF);
            let pick = |k: u8| -> u64 {
                match k {
                    0 => src,
                    1 => dstc,
                    _ => 0,
                }
            };
            let alpha = match pipe.blend_c {
                0 => a as u64,
                1 => (dst >> 24) as u64,
                _ => pipe.blend_fix as u64,
            };
            const BIAS: u64 = (1 << 16) | (1 << (16 + 21)) | (1 << (16 + 42));
            let x = pick(pipe.blend_a) * alpha + pick(pipe.blend_d) * 128 + BIAS
                - pick(pipe.blend_b) * alpha;
            let lane = |sh: u32| -> u32 {
                let v = (((x >> sh) & 0x1F_FFFF) >> 7) as i32 - 512;
                v.clamp(0, 255) as u32
            };
            r = lane(0);
            g = lane(21);
            b = lane(42);
        }

        let out = r | (g << 8) | (b << 16) | (a.min(255) << 24);
        let mut merged = (out & !pipe.fbmsk) | (dst & pipe.fbmsk);
        if keep_dst_alpha {
            merged = (merged & 0xFF_FFFF) | (dst & 0xFF00_0000);
        }
        if pipe.fb24 {
            merged = (merged & 0xFF_FFFF) | (dst & 0xFF00_0000);
        }
        self.canvas.wr32(fb_off, merged);
    }

    /// Texture sample as RGBA8 (nearest or bilinear per TEX1 MMAG).
    #[inline(always)]
    fn sample(&self, frag: &Frag) -> u32 {
        let pipe = self.pipe;
        let (u, v) = (frag.u, frag.v);
        // TEX1 MMAG selects the magnification filter; minification and
        // mipmaps are not modelled, so it decides for every sample.
        if !pipe.bilinear {
            return self.texel(u >> 8, v >> 8);
        }
        self.sample_bilinear_direct(TexFetch::new(&pipe.tex), u, v)
    }

    /// Bilinear texel at `(u, v)` (1/256 texel) straight from VRAM: the
    /// four taps share their wrapped coordinates and row bases, and the
    /// common formats address through the column tables.
    #[inline(always)]
    fn sample_bilinear_direct(&self, ti: TexFetch, u: i32, v: i32) -> u32 {
        let (x0, fx) = bilinear_tap(u);
        let (y0, fy) = bilinear_tap(v);
        // Exact texel centres skip the blend.
        if fx | fy == 0 {
            return self.texel(x0, y0);
        }
        let cv = self.tex;
        let u0 = wrap(x0, ti.wms, ti.tw, ti.minu, ti.maxu) as u32;
        let u1 = wrap(x0 + 1, ti.wms, ti.tw, ti.minu, ti.maxu) as u32;
        let v0 = wrap(y0, ti.wmt, ti.th, ti.minv, ti.maxv) as u32;
        let v1 = wrap(y0 + 1, ti.wmt, ti.th, ti.minv, ti.maxv) as u32;
        let (tbp, tbw) = (ti.tbp, ti.tbw);
        let m = cv.mask();
        let [t00, t10, t01, t11] = match ti.psm {
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => {
                let (s, z) = (ti.psm & 8 != 0, ti.psm & 0x30 != 0);
                let (r0, r1) = (layout::row_base16(tbp, tbw, v0), layout::row_base16(tbp, tbw, v1));
                let p = [
                    cv.rd16((r0 + layout::col_off16(v0, u0, s, z)) & m),
                    cv.rd16((r0 + layout::col_off16(v0, u1, s, z)) & m),
                    cv.rd16((r1 + layout::col_off16(v1, u0, s, z)) & m),
                    cv.rd16((r1 + layout::col_off16(v1, u1, s, z)) & m),
                ];
                #[cfg(target_arch = "x86_64")]
                {
                    // SAFETY: SSE2 baseline.
                    return unsafe { bilerp16_sse2(p, ti.texa, fx, fy) };
                }
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: NEON baseline.
                    return unsafe { bilerp16_neon(p, ti.texa, fx, fy) };
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    [expand16(p[0], ti.texa), expand16(p[1], ti.texa), expand16(p[2], ti.texa), expand16(p[3], ti.texa)]
                }
            }
            PSMT8 => {
                let (r0, r1) = (layout::row_base8(tbp, tbw, v0), layout::row_base8(tbp, tbw, v1));
                let clut = self.clut;
                [
                    clut[cv.rd8((r0 + layout::col_off8(v0, u0)) & m) as usize],
                    clut[cv.rd8((r0 + layout::col_off8(v0, u1)) & m) as usize],
                    clut[cv.rd8((r1 + layout::col_off8(v1, u0)) & m) as usize],
                    clut[cv.rd8((r1 + layout::col_off8(v1, u1)) & m) as usize],
                ]
            }
            PSMCT32 => {
                let (r0, r1) = (layout::row_base32(tbp, tbw, v0, false), layout::row_base32(tbp, tbw, v1, false));
                [
                    cv.rd32((r0 + layout::col_off32(v0, u0, false)) & m),
                    cv.rd32((r0 + layout::col_off32(v0, u1, false)) & m),
                    cv.rd32((r1 + layout::col_off32(v1, u0, false)) & m),
                    cv.rd32((r1 + layout::col_off32(v1, u1, false)) & m),
                ]
            }
            _ => [self.texel(x0, y0), self.texel(x0 + 1, y0), self.texel(x0, y0 + 1), self.texel(x0 + 1, y0 + 1)],
        };
        bilerp_rgba(t00, t10, t01, t11, fx, fy)
    }

    /// One RGBA8 texel at integer texel coordinates, after CLAMP wrapping.
    #[inline(always)]
    fn texel(&self, u: i32, v: i32) -> u32 {
        let ti = &self.pipe.tex;
        let cv = self.tex;
        let u = wrap(u, ti.wms, ti.tw as i32, ti.minu, ti.maxu) as u32;
        let v = wrap(v, ti.wmt, ti.th as i32, ti.minv, ti.maxv) as u32;
        let (tbp, tbw) = (ti.tbp, ti.tbw);
        match ti.psm {
            PSMCT32 => cv.read_psmct32(tbp, tbw, u, v),
            PSMCT24 => (cv.read_psmct32(tbp, tbw, u, v) & 0xFF_FFFF) | (((ti.texa & 0xFF) as u32) << 24),
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => {
                expand16(cv.read_psmct16(tbp, tbw, u, v, ti.psm), ti.texa)
            }
            PSMZ32 => cv.read_psmz32(tbp, tbw, u, v),
            PSMZ24 => (cv.read_psmz32(tbp, tbw, u, v) & 0xFF_FFFF) | (((ti.texa & 0xFF) as u32) << 24),
            PSMT8 => self.clut[cv.read_psmt8(tbp, tbw, u, v) as usize],
            PSMT4 => self.clut[cv.read_psmt4(tbp, tbw, u, v) as usize + ti.clut_base],
            PSMT8H => self.clut[(cv.read_psmct32(tbp, tbw, u, v) >> 24) as usize],
            PSMT4HL => {
                self.clut[((cv.read_psmct32(tbp, tbw, u, v) >> 24) & 0xF) as usize + ti.clut_base]
            }
            PSMT4HH => {
                self.clut[(cv.read_psmct32(tbp, tbw, u, v) >> 28) as usize + ti.clut_base]
            }
            _ => 0xFF00_FFFF,
        }
    }
}

/// Per-scanline frame/Z buffer bases (see `layout::row_base32`).
struct Row {
    y: u32,
    fb_base: usize,
    z_base: usize,
}

impl DrawEnv {
    /// Histogram key for the profile report: kind (3 bits), tme, bilinear,
    /// abe, texture psm (6), tfx (2), ate, Z read, Z write, frame mask,
    /// 24-bit frame, neutral vertex colour.
    #[cfg(feature = "profile")]
    fn profile_key(&self, neutral: bool) -> usize {
        let zread = self.zte && !(self.ztst == 1 && self.zmsk);
        let zwrite = self.zte && !self.zmsk;
        (self.kind as usize & 7)
            | ((self.tme as usize) << 3)
            | ((self.bilinear as usize) << 4)
            | ((self.abe as usize) << 5)
            | ((self.tex.psm as usize & 0x3F) << 6)
            | ((self.tfx as usize & 3) << 12)
            | ((self.ate as usize) << 14)
            | ((zread as usize) << 15)
            | ((zwrite as usize) << 16)
            | (((self.fbmsk != 0) as usize) << 17)
            | ((self.fb24 as usize) << 18)
            | ((neutral as usize) << 19)
    }
}

impl Row {
    #[inline(always)]
    fn new(pipe: &PixelPipe, y: u32) -> Self {
        Self {
            y,
            fb_base: layout::row_base32(pipe.fbp, pipe.fbw, y, false),
            z_base: layout::row_base32(pipe.zbp, pipe.fbw, y, true),
        }
    }
}

/// Arguments of [`Painter::fast_sprite_row`].
#[derive(Clone, Copy)]
struct FastRow<'a> {
    row: &'a Row,
    pxa: i32,
    pxb: i32,
    frag: &'a Frag,
    /// Decoded texture rows (the second only for bilinear) and the texel
    /// index their first entry holds.
    row0: &'a [u32],
    row1: &'a [u32],
    u_lo: i32,
    /// Bilinear row weight (1/256).
    wy: u32,
    /// Texel u of the first pixel and its per-pixel step, with [`TEXEL`]
    /// fraction bits.
    ua: i64,
    du: i64,
    /// The sprite's (constant) Z.
    z: u32,
}

/// Arguments of [`Painter::fast_tri_row`]: the span and the attributes at
/// its first pixel plus their per-pixel steps.
struct FastTri<'a> {
    row: &'a Row,
    xs: i32,
    xe: i32,
    /// Fixed-point attributes at the first pixel and their steps.
    acc: [i64; PLANES],
    d: &'a [i64; PLANES],
    /// Texture addressing from the first pixel.
    uv: SpanUv,
}

/// Texture addressing parameters copied out of the pipe for the fast
/// loops, so they live in registers rather than behind the pipe pointer.
#[derive(Clone, Copy)]
struct TexFetch {
    psm: u32,
    tbp: u32,
    tbw: u32,
    tw: i32,
    th: i32,
    wms: u64,
    wmt: u64,
    minu: i32,
    maxu: i32,
    minv: i32,
    maxv: i32,
    texa: u64,
}

impl TexFetch {
    #[inline(always)]
    fn new(ti: &TexInfo) -> Self {
        Self {
            psm: ti.psm,
            tbp: ti.tbp,
            tbw: ti.tbw,
            tw: ti.tw as i32,
            th: ti.th as i32,
            wms: ti.wms,
            wmt: ti.wmt,
            minu: ti.minu,
            maxu: ti.maxu,
            minv: ti.minv,
            maxv: ti.maxv,
            texa: ti.texa,
        }
    }
}

/// ALPHA blending for the fast loops: `Cv = ((A - B) * C >> 7) + D` with
/// the A/B/D sources and the C source decoded once. The SSE2 form pairs
/// each channel's `A - B` with 128 and multiplies against `C` and `D` in
/// one `pmaddwd`, so the 32-bit sum needs no lane bias; `packs`/`packus`
/// clamp to 0..255 like the scalar path.
#[derive(Clone, Copy)]
struct Blend {
    a: u8,
    b: u8,
    c: u8,
    d: u8,
    fix: u32,
}

impl Blend {
    #[inline(always)]
    fn new(pipe: &PixelPipe) -> Self {
        Self { a: pipe.blend_a, b: pipe.blend_b, c: pipe.blend_c, d: pipe.blend_d, fix: pipe.blend_fix }
    }

    /// Blended RGB of `src` over `dst` (both RGBA8); the result keeps the
    /// alpha byte of `src`. `src_a` is the (unsaturated) source alpha.
    #[inline(always)]
    fn apply(self, src: u32, dst: u32, src_a: u32) -> u32 {
        let pick = |k: u8| -> u32 {
            match k {
                0 => src,
                1 => dst,
                _ => 0,
            }
        };
        let alpha = match self.c {
            0 => src_a,
            1 => dst >> 24,
            _ => self.fix,
        };
        let (a, b, d) = (pick(self.a), pick(self.b), pick(self.d));
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 baseline; pure register arithmetic.
            unsafe {
                let zero = _mm_setzero_si128();
                let a16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(a as i32), zero);
                let b16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(b as i32), zero);
                let d16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(d as i32), zero);
                let diff = _mm_sub_epi16(a16, b16);
                // [diff_r, 128, diff_g, 128, ...] . [C, d_r, C, d_g, ...]
                let x = _mm_unpacklo_epi16(diff, _mm_set1_epi16(128));
                let y = _mm_unpacklo_epi16(_mm_set1_epi16(alpha as i16), d16);
                let acc = _mm_srai_epi32(_mm_madd_epi16(x, y), 7);
                let packed = _mm_packus_epi16(_mm_packs_epi32(acc, acc), zero);
                (_mm_cvtsi128_si32(packed) as u32 & 0xFF_FFFF) | (src & 0xFF00_0000)
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            // SAFETY: NEON baseline; pure register arithmetic.
            unsafe {
                let a8 = vreinterpret_u8_u32(vdup_n_u32(a));
                let b8 = vreinterpret_u8_u32(vdup_n_u32(b));
                let d8 = vreinterpret_u8_u32(vdup_n_u32(d));
                let diff = vget_low_s16(vreinterpretq_s16_u16(vsubl_u8(a8, b8)));
                let prod = vmull_s16(diff, vdup_n_s16(alpha as i16));
                let d16 = vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(d8)));
                let acc = vaddw_s16(vshrq_n_s32::<7>(prod), d16);
                let s16 = vqmovn_s32(acc);
                let packed = vqmovun_s16(vcombine_s16(s16, s16));
                (vget_lane_u32::<0>(vreinterpret_u32_u8(packed)) & 0xFF_FFFF) | (src & 0xFF00_0000)
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let lane = |sh: u32| -> u32 {
                let (av, bv, dv) = (((a >> sh) & 0xFF) as i32, ((b >> sh) & 0xFF) as i32, ((d >> sh) & 0xFF) as i32);
                ((((av - bv) * alpha as i32) >> 7) + dv).clamp(0, 255) as u32
            };
            lane(0) | (lane(8) << 8) | (lane(16) << 16) | (src & 0xFF00_0000)
        }
    }
}

/// Per-pixel depth test and write for the fast loops, decoded once.
#[derive(Clone, Copy)]
struct ZTest {
    /// Anything to do at all (`PixelPipe::z_touched`).
    on: bool,
    ztst: u8,
    write: bool,
    zmask: u32,
}

impl ZTest {
    #[inline(always)]
    fn new(pipe: &PixelPipe) -> Self {
        Self { on: pipe.z_touched, ztst: pipe.ztst, write: pipe.zte && !pipe.zmsk, zmask: pipe.zmask }
    }

    /// Test `z` without updating the buffer: an alpha test that failed
    /// with FB_ONLY or RGB_ONLY still gates on Z but must not write it.
    #[inline(always)]
    fn test(self, canvas: &Canvas, row: &Row, x: u32, z: u32) -> bool {
        let z_off = (row.z_base + layout::col_off32(row.y, x, true)) & canvas.mask();
        let zcur = canvas.rd32(z_off);
        match self.ztst {
            0 => false,
            1 => true,
            2 => z >= (zcur & self.zmask),
            _ => z > (zcur & self.zmask),
        }
    }

    /// Test `z` (already masked) against the buffer; writes it when the
    /// pixel passes and writes are enabled. Same as the generic path.
    #[inline(always)]
    fn pass(self, canvas: &Canvas, row: &Row, x: u32, z: u32) -> bool {
        let z_off = (row.z_base + layout::col_off32(row.y, x, true)) & canvas.mask();
        let zcur = canvas.rd32(z_off);
        let pass = match self.ztst {
            0 => false,
            1 => true,
            2 => z >= (zcur & self.zmask),
            _ => z > (zcur & self.zmask),
        };
        if pass && self.write {
            canvas.wr32(z_off, (zcur & !self.zmask) | z);
        }
        pass
    }
}

/// MODULATE colour lanes: `(texel * colour) >> 7` per channel saturated
/// to 255, alpha from the texel (TCC) or the vertex.
#[derive(Clone, Copy)]
struct Modulate {
    #[cfg(target_arch = "x86_64")]
    lanes: core::arch::x86_64::__m128i,
    #[cfg(target_arch = "aarch64")]
    lanes: core::arch::aarch64::uint16x4_t,
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    c: [u32; 4],
    /// Texel alpha stands in for 128 when TCC is off, so one multiply
    /// yields the vertex alpha.
    tex_mask: u32,
    tex_or: u32,
    /// All factors are 128: the multiply is the identity, skip it. Very
    /// common (2D draws leave the vertex colour neutral).
    neutral: bool,
}

impl Modulate {
    #[inline(always)]
    fn new(cr: u32, cg: u32, cb: u32, ca: u32, tcc: bool) -> Self {
        let (tex_mask, tex_or) = if tcc { (u32::MAX, 0) } else { (0x00FF_FFFF, 0x8000_0000) };
        Self {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: SSE2 is x86-64 baseline.
            lanes: unsafe { core::arch::x86_64::_mm_set_epi16(0, 0, 0, 0, ca as i16, cb as i16, cg as i16, cr as i16) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is aarch64 baseline.
            lanes: unsafe {
                let arr = [cr as u16, cg as u16, cb as u16, ca as u16];
                core::arch::aarch64::vld1_u16(arr.as_ptr())
            },
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            c: [cr, cg, cb, ca],
            tex_mask,
            tex_or,
            neutral: cr == 128 && cg == 128 && cb == 128 && ca == 128,
        }
    }

    #[inline(always)]
    fn apply(self, texel: u32) -> u32 {
        let t = (texel & self.tex_mask) | self.tex_or;
        if self.neutral {
            // t * 128 >> 7 == t for every lane, including the substituted
            // 0x80 alpha when TCC is off.
            return t;
        }
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 baseline; 255*255 fits the 16-bit lanes and
            // packus saturates like `.min(255)`.
            unsafe {
                let zero = _mm_setzero_si128();
                let lanes = _mm_unpacklo_epi8(_mm_cvtsi32_si128(t as i32), zero);
                let m = _mm_srli_epi16(_mm_mullo_epi16(lanes, self.lanes), 7);
                _mm_cvtsi128_si32(_mm_packus_epi16(m, m)) as u32
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            // SAFETY: NEON baseline; 255 * 255 fits in u16 and vqmovn_u16
            // saturates to 255 like `.min(255)`.
            unsafe {
                let t8 = vreinterpret_u8_u32(vdup_n_u32(t));
                let t16 = vget_low_u16(vmovl_u8(t8));
                let m = vshr_n_u16::<7>(vmul_u16(t16, self.lanes));
                let packed = vqmovn_u16(vcombine_u16(m, m));
                vget_lane_u32::<0>(vreinterpret_u32_u8(packed))
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let ch = |sh: u32, c: u32| ((((t >> sh) & 0xFF) * c) >> 7).min(255) << sh;
            ch(0, self.c[0]) | ch(8, self.c[1]) | ch(16, self.c[2]) | ch(24, self.c[3])
        }
    }
}

/// A primitive's drawing environment as this rasterizer runs it: the
/// register decode plus what the row loops derive from it once. Reads of
/// the register fields go through `Deref`, so the loops need not care
/// which half a field lives in.
#[derive(Clone)]
struct PixelPipe {
    env: DrawEnv,
    /// The Z buffer is read or written per pixel (ZTE with a real test,
    /// or unmasked writes).
    z_touched: bool,
    /// Offset of this primitive's palette block in [`ClutPool`].
    clut_off: u32,
    /// Textured MODULATE drawing without a frame mask: eligible for the
    /// specialised row loops (`Painter::fast_sprite_row`,
    /// `Painter::fast_tri_row`).
    fast: bool,
    /// As `fast`, but the texture function is DECAL: the texel replaces the
    /// vertex colour instead of scaling it. Sprites only — the triangle
    /// loops still take MODULATE alone.
    fast_decal: bool,
    /// Untextured sprite with a constant colour per row (blended or not)
    /// and no Z test: `Painter::flat_sprite_row`.
    flat_fill: bool,
}

impl std::ops::Deref for PixelPipe {
    type Target = DrawEnv;
    #[inline(always)]
    fn deref(&self) -> &DrawEnv {
        &self.env
    }
}

/// Drawing environment decoded from the registers once per primitive (see
/// `Gs::draw_env`), independent of how it is rasterized.
#[derive(Clone)]
struct DrawEnv {
    /// Primitive kind being drawn (PRIM bits 0-2), for the pixel histogram.
    #[cfg_attr(not(feature = "profile"), allow(dead_code))]
    kind: u8,
    // Scissor, inclusive pixel bounds.
    scx0: i32,
    scx1: i32,
    scy0: i32,
    scy1: i32,
    tme: bool,
    fst: bool,
    abe: bool,
    /// PRIM/PRMODE FGE: fog the fragment towards `fogcol` by its F value.
    fge: bool,
    /// FOGCOL bits 0-23, packed the same way as a frame-buffer pixel.
    fogcol: u32,
    tfx: u8,
    tcc: bool,
    bilinear: bool,
    tex: TexInfo,
    ate: bool,
    atst: u8,
    aref: u32,
    afail: u8,
    zte: bool,
    ztst: u8,
    zbp: u32,
    zmsk: bool,
    zmask: u32,
    fbp: u32,
    fbw: u32,
    fb24: bool,
    fbmsk: u32,
    /// ALPHA register selectors (0 = source, 1 = destination, 2 = zero /
    /// FIX for `blend_c`) and the FIX value.
    blend_a: u8,
    blend_b: u8,
    blend_c: u8,
    blend_d: u8,
    blend_fix: u32,
}

/// TEX0/CLAMP fields decoded once per primitive.
#[derive(Clone)]
struct TexInfo {
    tex0: u64,
    tbp: u32,
    tbw: u32,
    psm: u32,
    tw: u32,
    th: u32,
    wms: u64,
    wmt: u64,
    minu: i32,
    maxu: i32,
    minv: i32,
    maxv: i32,
    texa: u64,
    /// Palette index width (0 for direct-color formats).
    clut_bits: u8,
    /// First CLUT cache entry: CSA offset in 16-entry slots (4-bit only).
    clut_base: usize,
}

/// The TEX0 fields a mipmap level replaces: TBP0, TBW, TW and TH.
const TEX0_GEOMETRY: u64 = 0x0000_0003_FC0F_FFFF;

/// How far MTBA's automatic base advances past a `w` x `h` level, in
/// 256-byte blocks. The paletted formats that live in the upper bits of a
/// 32-bit buffer (PSMT8H, PSMT4HL, PSMT4HH) take that buffer's width.
fn mip_blocks(psm: u32, w: u32, h: u32) -> u32 {
    let bits = match psm {
        PSMT4 => 4,
        PSMT8 => 8,
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => 16,
        _ => 32,
    };
    (w * h * bits / 8 / 256).max(1)
}

impl TexInfo {
    /// `level` is the mipmap level already chosen for the whole primitive
    /// (see [`Gs::mip_select`]); the texture is described as if that level
    /// were the only one.
    fn new(ctx: &Context, texa: u64, level: u32) -> Self {
        let tex0 = ctx.tex0;
        let psm = ((tex0 >> 20) & 0x3F) as u32;
        let clut_bits = match psm {
            PSMT8 | PSMT8H => 8,
            PSMT4 | PSMT4HL | PSMT4HH => 4,
            _ => 0,
        };
        let mut tbp = (tex0 & 0x3FFF) as u32;
        let mut tbw = ((tex0 >> 14) & 0x3F) as u32;
        let mut twl = ((tex0 >> 26) & 0xF).min(10) as u32;
        let mut thl = ((tex0 >> 30) & 0xF).min(10) as u32;
        // TEX1's MTBA: the levels sit end to end after level 0, each
        // halving in both axes and in buffer width. Walking the chain
        // keeps the rule in one place, and it is at most three steps.
        for _ in 0..level {
            tbp += mip_blocks(psm, 1 << twl, 1 << thl);
            tbw = (tbw >> 1).max(1);
            twl = twl.saturating_sub(1);
            thl = thl.saturating_sub(1);
        }
        // The decoded-row and CLUT caches key on this TEX0, so the level
        // has to be visible in it: two draws that differ only in K would
        // otherwise share rows decoded from level 0.
        let tex0 = if level == 0 {
            tex0
        } else {
            (tex0 & !TEX0_GEOMETRY)
                | u64::from(tbp)
                | (u64::from(tbw) << 14)
                | (u64::from(twl) << 26)
                | (u64::from(thl) << 30)
        };
        // CLAMP register: 0 repeat, 1 clamp, 2 region clamp, 3 region repeat.
        // Its region is given in level-0 texels; scaling it down with the
        // level is what the addressing implies, but no title here has been
        // seen to region-clamp a mipmapped texture, so it is unconfirmed.
        Self {
            tex0,
            tbp,
            tbw,
            psm,
            tw: 1u32 << twl,
            th: 1u32 << thl,
            wms: ctx.clamp & 3,
            wmt: (ctx.clamp >> 2) & 3,
            minu: (((ctx.clamp >> 4) & 0x3FF) as i32) >> level,
            maxu: (((ctx.clamp >> 14) & 0x3FF) as i32) >> level,
            minv: (((ctx.clamp >> 24) & 0x3FF) as i32) >> level,
            maxv: (((ctx.clamp >> 34) & 0x3FF) as i32) >> level,
            texa,
            clut_bits,
            clut_base: if clut_bits == 4 { ((tex0 >> 56) & 0x1F) as usize * 16 } else { 0 },
        }
    }

    /// How a decoded block depends on the reader rather than the palette
    /// bytes: entry width, CSA window, index width, and the TEXA fields
    /// that expand 16-bit entries. 24 bits.
    fn clut_view_bits(&self) -> u64 {
        (((self.tex0 >> 51) & 0xF != 0) as u64)
            | (((self.tex0 >> 56) & 0x1F) << 1)
            | (((self.clut_bits == 8) as u64) << 6)
            | ((self.texa & 0xFF) << 7)
            | (((self.texa >> 15) & 1) << 15)
            | (((self.texa >> 32) & 0xFF) << 16)
    }
}

#[inline]
fn edge(x0: i32, y0: i32, x1: i32, y1: i32, x: i32, y: i32) -> i64 {
    (x1 - x0) as i64 * (y - y0) as i64 - (y1 - y0) as i64 * (x - x0) as i64
}

/// Bilinear blend of a 2x2 texel footprint (`t00 t10` top, `t01 t11`
/// bottom) with weights `wx`, `wy` in 1/256: horizontal lerps first, then
/// vertical, each truncating to 8 bits like [`lerp_rgba`].
#[inline(always)]
fn bilerp_rgba(t00: u32, t10: u32, t01: u32, t11: u32, wx: u32, wy: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is part of the x86-64 baseline.
        unsafe { bilerp_sse2(t00, t10, t01, t11, wx, wy) }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { bilerp_neon(t00, t10, t01, t11, wx, wy) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        lerp_rgba(lerp_rgba(t00, t10, wx), lerp_rgba(t01, t11, wx), wy)
    }
}

/// Both rows' four channels in eight 16-bit lanes: 255 * 256 fits, and
/// `mullo` keeps the low 16 bits either way, so the sums are exact.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bilerp_sse2(t00: u32, t10: u32, t01: u32, t11: u32, wx: u32, wy: u32) -> u32 {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 baseline; pure register arithmetic.
    unsafe {
        let zero = _mm_setzero_si128();
        let left = _mm_unpacklo_epi8(_mm_set_epi64x(0, (t00 as i64) | ((t01 as i64) << 32)), zero);
        let right = _mm_unpacklo_epi8(_mm_set_epi64x(0, (t10 as i64) | ((t11 as i64) << 32)), zero);
        let x = _mm_srli_epi16(
            _mm_add_epi16(
                _mm_mullo_epi16(left, _mm_set1_epi16((256 - wx) as i16)),
                _mm_mullo_epi16(right, _mm_set1_epi16(wx as i16)),
            ),
            8,
        );
        let top = x;
        let bottom = _mm_srli_si128(x, 8);
        let y = _mm_srli_epi16(
            _mm_add_epi16(
                _mm_mullo_epi16(top, _mm_set1_epi16((256 - wy) as i16)),
                _mm_mullo_epi16(bottom, _mm_set1_epi16(wy as i16)),
            ),
            8,
        );
        _mm_cvtsi128_si32(_mm_packus_epi16(y, y)) as u32
    }
}

/// Bilinear blend of four 16-bit texels (`p[0] p[1]` top, `p[2] p[3]`
/// bottom), expanding them under TEXA in 16-bit lanes on the way: 5-bit
/// channels scale by 8, alpha is TA1 for set MSBs, TA0 otherwise, and 0
/// for all-zero texels when AEM is on. Same output as `expand16` +
/// [`bilerp_sse2`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bilerp16_sse2(p: [u16; 4], texa: u64, wx: u32, wy: u32) -> u32 {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 baseline; pure register arithmetic.
    unsafe {
        let t = _mm_set_epi16(0, 0, 0, 0, p[3] as i16, p[2] as i16, p[1] as i16, p[0] as i16);
        let m5 = _mm_set1_epi16(0x1F);
        let r = _mm_slli_epi16(_mm_and_si128(t, m5), 3);
        let g = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(t, 5), m5), 3);
        let b = _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(t, 10), m5), 3);
        let ta0 = _mm_set1_epi16((texa & 0xFF) as i16);
        let ta1 = _mm_set1_epi16(((texa >> 32) & 0xFF) as i16);
        let msb = _mm_srai_epi16(t, 15);
        let mut a = _mm_or_si128(_mm_and_si128(msb, ta1), _mm_andnot_si128(msb, ta0));
        if texa & (1 << 15) != 0 {
            // The whole word: a set MSB keeps TA1 even when RGB is zero.
            let zero = _mm_cmpeq_epi16(t, _mm_setzero_si128());
            a = _mm_andnot_si128(zero, a);
        }
        // Channel-major -> pixel-major: [r g b a] per texel, texels 0,1 in
        // `top`, 2,3 in `bottom`.
        let rg = _mm_unpacklo_epi16(r, g);
        let ba = _mm_unpacklo_epi16(b, a);
        let top = _mm_unpacklo_epi32(rg, ba);
        let bottom = _mm_unpackhi_epi32(rg, ba);
        let wxl = _mm_set1_epi16((256 - wx) as i16);
        let wxr = _mm_set1_epi16(wx as i16);
        let hx = |row: __m128i| -> __m128i {
            let left = row;
            let right = _mm_srli_si128(row, 8);
            _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(left, wxl), _mm_mullo_epi16(right, wxr)), 8)
        };
        let (ht, hb) = (hx(top), hx(bottom));
        let y = _mm_srli_epi16(
            _mm_add_epi16(
                _mm_mullo_epi16(ht, _mm_set1_epi16((256 - wy) as i16)),
                _mm_mullo_epi16(hb, _mm_set1_epi16(wy as i16)),
            ),
            8,
        );
        _mm_cvtsi128_si32(_mm_packus_epi16(y, y)) as u32
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bilerp_neon(t00: u32, t10: u32, t01: u32, t11: u32, wx: u32, wy: u32) -> u32 {
    use core::arch::aarch64::*;
    // SAFETY: NEON baseline; pure register arithmetic.
    unsafe {
        let left8 = vreinterpret_u8_u64(vdup_n_u64((t00 as u64) | ((t01 as u64) << 32)));
        let right8 = vreinterpret_u8_u64(vdup_n_u64((t10 as u64) | ((t11 as u64) << 32)));
        let left = vmovl_u8(left8);
        let right = vmovl_u8(right8);
        let x = vshrq_n_u16::<8>(vmlaq_u16(
            vmulq_u16(left, vdupq_n_u16((256 - wx) as u16)),
            right,
            vdupq_n_u16(wx as u16),
        ));
        let y = vshr_n_u16::<8>(vmla_u16(
            vmul_u16(vget_low_u16(x), vdup_n_u16((256 - wy) as u16)),
            vget_high_u16(x),
            vdup_n_u16(wy as u16),
        ));
        let packed = vqmovn_u16(vcombine_u16(y, y));
        vget_lane_u32::<0>(vreinterpret_u32_u8(packed))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bilerp16_neon(p: [u16; 4], texa: u64, wx: u32, wy: u32) -> u32 {
    use core::arch::aarch64::*;
    // SAFETY: NEON baseline; pure register arithmetic.
    unsafe {
        let t = vld1_u16(p.as_ptr());
        let m5 = vdup_n_u16(0x1F);
        let r = vshl_n_u16::<3>(vand_u16(t, m5));
        let g = vshl_n_u16::<3>(vand_u16(vshr_n_u16::<5>(t), m5));
        let b = vshl_n_u16::<3>(vand_u16(vshr_n_u16::<10>(t), m5));
        let ta0 = vdup_n_u16((texa & 0xFF) as u16);
        let ta1 = vdup_n_u16(((texa >> 32) & 0xFF) as u16);
        let msb = vtst_u16(t, vdup_n_u16(0x8000));
        let mut a = vbsl_u16(msb, ta1, ta0);
        if texa & (1 << 15) != 0 {
            let zero = vceq_u16(t, vdup_n_u16(0));
            a = vbic_u16(a, zero);
        }
        // Channel-major [c0 c1 c2 c3] -> pixel-major [r g b a] per texel.
        let rg = vzip_u16(r, g);
        let ba = vzip_u16(b, a);
        let top = vzip_u32(vreinterpret_u32_u16(rg.0), vreinterpret_u32_u16(ba.0));
        let bot = vzip_u32(vreinterpret_u32_u16(rg.1), vreinterpret_u32_u16(ba.1));
        let left = vcombine_u16(vreinterpret_u16_u32(top.0), vreinterpret_u16_u32(bot.0));
        let right = vcombine_u16(vreinterpret_u16_u32(top.1), vreinterpret_u16_u32(bot.1));
        let x = vshrq_n_u16::<8>(vmlaq_u16(
            vmulq_u16(left, vdupq_n_u16((256 - wx) as u16)),
            right,
            vdupq_n_u16(wx as u16),
        ));
        let y = vshr_n_u16::<8>(vmla_u16(
            vmul_u16(vget_low_u16(x), vdup_n_u16((256 - wy) as u16)),
            vget_high_u16(x),
            vdup_n_u16(wy as u16),
        ));
        let packed = vqmovn_u16(vcombine_u16(y, y));
        vget_lane_u32::<0>(vreinterpret_u32_u8(packed))
    }
}

/// Blend two RGBA8 pixels with weight `w` (0..=256) for `b`, all four
/// channels at once: the R/B and G/A pairs each get 16 bits of headroom.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
fn lerp_rgba(a: u32, b: u32, w: u32) -> u32 {
    let inv = 256 - w;
    let rb = ((a & 0x00FF_00FF) * inv + (b & 0x00FF_00FF) * w) >> 8;
    let ga = ((a >> 8) & 0x00FF_00FF) * inv + ((b >> 8) & 0x00FF_00FF) * w;
    (rb & 0x00FF_00FF) | (ga & 0xFF00_FF00)
}

/// RGB8 (R low) into three 21-bit lanes of a u64.
#[inline(always)]
fn spread21(c: u32) -> u64 {
    (c & 0xFF) as u64 | (((c >> 8) & 0xFF) as u64) << 21 | (((c >> 16) & 0xFF) as u64) << 42
}

/// Texel coordinates in 1/256 texel saturate at this. A near-zero Q or a
/// runaway ST sends S/Q * TW far past any texture, and the tap and
/// cache-window arithmetic downstream would wrap around i32 and read an
/// empty row. 2^22 texels is a power of two well above any texture, so
/// REPEAT masks and CLAMP saturate to the same texel they would have
/// without it.
const UV_LIMIT: i32 = 1 << 30;

/// A bilinear footprint from a 1/256-texel coordinate: the top-left tap
/// (half a texel back) and its weight.
#[inline(always)]
fn bilinear_tap(c: i32) -> (i32, u32) {
    let x = c - 128;
    (x >> 8, (x & 0xFF) as u32)
}

/// `n / d` rounded half away from zero, for `d > 0`.
#[inline(always)]
fn round_div(n: i64, d: i64) -> i64 {
    let q = (n.abs() + d / 2) / d;
    if n < 0 { -q } else { q }
}

#[inline]
fn px_clip(v: i32) -> i32 {
    v.clamp(0, 4096)
}

/// Whether [`wrap`] is the identity over the whole span `u_lo..=u_hi`,
/// letting a row fill skip the per-texel wrap.
#[inline]
fn wrap_identity(u_lo: i32, u_hi: i32, ti: &TexInfo) -> bool {
    match ti.wms {
        0 | 1 => u_lo >= 0 && u_hi < ti.tw as i32,
        2 => ti.minu <= ti.maxu && u_lo >= ti.minu && u_hi <= ti.maxu,
        _ => false,
    }
}

#[inline(always)]
fn wrap(c: i32, mode: u64, size: i32, min: i32, max: i32) -> i32 {
    match mode {
        // Texture sizes are powers of two, so REPEAT is a mask.
        0 => c & (size - 1),
        1 => c.clamp(0, size - 1),
        2 => c.clamp(min, max.max(min)),
        _ => (c & min) | max,
    }
}

/// 16-bit -> 32-bit expansion using TEXA.
#[inline]
fn expand16(px: u16, texa: u64) -> u32 {
    let r = ((px & 0x1F) << 3) as u32;
    let g = (((px >> 5) & 0x1F) << 3) as u32;
    let b = (((px >> 10) & 0x1F) << 3) as u32;
    let ta0 = (texa & 0xFF) as u32;
    let ta1 = ((texa >> 32) & 0xFF) as u32;
    let aem = texa & (1 << 15) != 0;
    let a = if px & 0x8000 != 0 {
        ta1
    } else if aem && px & 0x7FFF == 0 {
        0
    } else {
        ta0
    };
    r | (g << 8) | (b << 16) | (a << 24)
}

/// One-shot warnings for the TEX1 forms that are not modelled. A mipmapped
/// draw happens thousands of times a frame, so the first one has to be the
/// only one that speaks.
static MIP_LCM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MIP_MTBA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MIP_BLEND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn warn_once(told: &std::sync::atomic::AtomicBool, what: &str) {
    if !told.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(target: "ps2_core::gs::tex", "{what}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 64-bit shortcut of the per-pixel STQ divide gives what the
    /// 128-bit divide gives, across signs, exponents, saturation and Q = 0.
    #[test]
    fn stq_coords_match_the_plain_divide() {
        let ti = TexInfo::new(&Context { tex0: 10 | (6 << 4), ..Context::default() }, 0, 0);
        let mut seed = 0x0DDB_A11C_AFE5_EED5u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for i in 0..2_000_000u32 {
            // Magnitudes from 0 up to past a 2^30 mantissa in FRAC bits.
            let mut val = || {
                let bits = rnd() % 62;
                let v = (rnd() & ((1u64 << bits) - 1)) as i64;
                if rnd() & 1 == 0 { v } else { -v }
            };
            let stq = [val(), val(), if i % 97 == 0 { 0 } else { val() }];
            let exp = [(rnd() % 80) as i32 - 30, (rnd() % 80) as i32 - 30, (rnd() % 80) as i32 - 30];
            let wide = |s: i64, q: i64, es: i32, eq: i32, size: u32| {
                let (s, q) = if q < 0 { (s.wrapping_neg(), q.wrapping_neg()) } else { (s, q) };
                let (s, q) = (s >> STQ_DROP, q >> STQ_DROP);
                let n = s as i128 * (size as i128 * 256);
                if q == 0 { uv_div(n, 1, -(es + (FRAC - STQ_DROP) as i32)) } else { uv_div(n, q as i128, eq - es) }
            };
            let want = (wide(stq[0], stq[2], exp[0], exp[2], ti.tw), wide(stq[1], stq[2], exp[1], exp[2], ti.th));
            assert_eq!(stq_coords(&stq, exp, &ti), want, "{stq:?} {exp:?}");
        }
    }

    /// Every 16-bit texel, under AEM off and on, next to neighbours that
    /// exercise both alpha levels: the SIMD blend has to stay equal to the
    /// scalar expansion it replaces.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn bilerp16_matches_expand16() {
        let texa = 0x40_0000_0000 | 0x20;
        for aem in [0, 1 << 15] {
            let texa = texa | aem;
            for px in 0..=u16::MAX {
                let p = [px, 0x8000, 0x7FFF, 0x0000];
                for (wx, wy) in [(0, 0), (256, 0), (0, 256), (97, 181)] {
                    let e = p.map(|t| expand16(t, texa));
                    let want = bilerp_rgba(e[0], e[1], e[2], e[3], wx, wy);
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: SSE2 is baseline on x86_64.
                    let got = unsafe { bilerp16_sse2(p, texa, wx, wy) };
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON is baseline on aarch64.
                    let got = unsafe { bilerp16_neon(p, texa, wx, wy) };
                    assert_eq!(got, want, "texel {px:#06x} aem {aem:#x} w ({wx},{wy})");
                }
            }
        }
    }

    /// Ace Combat 5's terrain atlas: 512x512 PSMT8 at block 9216, TBW 8,
    /// with MTBA generating the chain. Each level takes a quarter of the
    /// blocks of the one above, and the four of them end at 10576 -- the
    /// block before the page where the next atlas starts.
    #[test]
    fn mtba_walks_the_terrain_atlas_chain() {
        let ctx = Context {
            tex0: 9216 | (8 << 14) | (0x13 << 20) | (9 << 26) | (9 << 30),
            ..Context::default()
        };
        let levels: Vec<(u32, u32, u32, u32)> = (0..4)
            .map(|l| {
                let t = TexInfo::new(&ctx, 0, l);
                (t.tbp, t.tbw, t.tw, t.th)
            })
            .collect();
        assert_eq!(
            levels,
            vec![
                (9216, 8, 512, 512),
                (10240, 4, 256, 256),
                (10496, 2, 128, 128),
                (10560, 1, 64, 64),
            ]
        );
        // The chain is 1024 + 256 + 64 + 16 blocks long.
        assert_eq!(10560 + mip_blocks(PSMT8, 64, 64), 10576);
    }

    /// A level has to be visible in the TEX0 the row and CLUT caches key
    /// on, or a level-2 draw is served rows decoded from level 0.
    #[test]
    fn each_level_keys_differently() {
        let ctx = Context {
            tex0: 9216 | (8 << 14) | (0x13 << 20) | (9 << 26) | (9 << 30),
            ..Context::default()
        };
        let keys: Vec<u64> = (0..4).map(|l| TexInfo::new(&ctx, 0, l).tex0).collect();
        for i in 0..keys.len() {
            for j in i + 1..keys.len() {
                assert_ne!(keys[i], keys[j], "levels {i} and {j} share a cache key");
            }
        }
        // Only the geometry fields move: the CLUT and PSM halves survive.
        for k in &keys {
            assert_eq!(k & !TEX0_GEOMETRY, ctx.tex0 & !TEX0_GEOMETRY);
        }
    }

    /// The three TEX1 values the mission draws its terrain with: LCM=1,
    /// MXL=3, MMAG and MMIN=4 (LINEAR_MIPMAP_NEAREST), MTBA=1, and K
    /// naming the level outright in 1/16 units.
    #[test]
    fn fixed_lod_picks_the_level_k_names() {
        for (k, level) in [(0u64, 0u32), (16, 1), (32, 2)] {
            let ctx = Context { tex1: 0x32D | (k << 32), ..Context::default() };
            assert_eq!(Gs::mip_select(&ctx), (level, true), "K = {k}");
        }
        // Clamped to MXL, and a negative K magnifies rather than wrapping.
        let over = Context { tex1: 0x32D | (0x100 << 32), ..Context::default() };
        assert_eq!(Gs::mip_select(&over).0, 3);
        let under = Context { tex1: 0x32D | (0xFF0 << 32), ..Context::default() };
        assert_eq!(Gs::mip_select(&under).0, 0);
    }

    /// Without a chain nothing changes: MMAG still decides every sample,
    /// which is what the rasterizer did before levels existed.
    #[test]
    fn no_chain_leaves_the_filter_alone() {
        let linear = Context { tex1: 0x20, ..Context::default() };
        assert_eq!(Gs::mip_select(&linear), (0, true));
        let nearest = Context { tex1: 0, ..Context::default() };
        assert_eq!(Gs::mip_select(&nearest), (0, false));
    }
}
