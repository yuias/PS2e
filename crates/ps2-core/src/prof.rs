//! Coarse subsystem time accounting for the `profile` feature.
//!
//! Sampling profilers need elevation on Windows, so the bring-up loop uses
//! cheap cycle-counter scopes instead (TSC on x86-64, CNTVCT_EL0 on
//! aarch64): `let _g = prof::scope(Slot::X);` charges the time until the
//! guard drops. Scopes nest, and time is always charged to the innermost
//! open scope, so every bucket is *self* time. Without the
//! feature the guard is a ZST and everything compiles to nothing.

#[cfg(feature = "profile")]
use core::sync::atomic::{AtomicU64, Ordering};

/// Accounting buckets. Order matters only for the report.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Slot {
    /// Outside every scope (front-end, screenshots, ...).
    Other,
    /// EE interpreter (fetch/decode/execute, non-DMA bus traffic).
    Ee,
    /// IOP interpreter and IOP-side DMA.
    Iop,
    /// Periodic tick: timers, deferred DMA IRQs.
    Timers,
    /// EE ch1 DMA: VIF1 parsing/unpack.
    Vif1,
    /// EE ch2 DMA: GIF packet decode, GS register writes.
    Gif,
    /// SIF0/SIF1 pumps.
    Sif,
    /// VU1 microprogram execution.
    Vu1,
    /// GS primitive rasterization.
    GsDraw,
    /// GS IMAGE / local-copy transfers.
    GsXfer,
    /// SPU2 voice mixing.
    Spu2,
    /// GS worker thread waiting for commands.
    GsIdle,
    /// Rasterizer row loops: flat fills, the textured sprite and triangle
    /// fast loops, and the generic per-pixel path (self time nested in
    /// GsDraw, which keeps the setup and row decode).
    GsFlat,
    GsFastSprite,
    GsFastTri,
    GsGeneric,
    /// Texture row decode into the row cache (`fill_tex_row`).
    GsTexFill,
    /// Waiting for the worker pool to finish a split primitive.
    GsJoin,
}

#[cfg(feature = "profile")]
const N: usize = 18;
#[cfg(feature = "profile")]
const NAMES: [&str; N] = [
    "other", "EE", "IOP", "timers", "VIF1", "GIF", "SIF", "VU1", "GS draw", "GS xfer", "SPU2",
    "GS idle", "GS flat", "GS sprite", "GS tri", "GS generic", "GS texfill", "GS join",
];

#[cfg(feature = "profile")]
static TICKS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
#[cfg(feature = "profile")]
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
// The open scope is per thread (the GS worker has its own), the buckets
// are shared: percentages are of total CPU time across threads.
#[cfg(feature = "profile")]
thread_local! {
    static CURRENT: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    static LAST: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

#[cfg(feature = "profile")]
#[inline(always)]
fn tsc() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v: u64;
        core::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack, preserves_flags));
        v
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    0
}

/// Charge the time since the last switch to the current slot and make
/// `next` current.
#[cfg(feature = "profile")]
#[inline(always)]
fn switch(next: usize) -> usize {
    let now = tsc();
    let last = LAST.replace(now);
    let cur = CURRENT.replace(next);
    if last != 0 {
        TICKS[cur].fetch_add(now.wrapping_sub(last), Ordering::Relaxed);
    }
    cur
}

/// Open scope; drops back to the enclosing slot.
#[must_use]
pub struct Guard {
    #[cfg(feature = "profile")]
    prev: usize,
}

impl Drop for Guard {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(feature = "profile")]
        switch(self.prev);
    }
}

/// Enter `slot` until the returned guard drops.
#[inline(always)]
pub fn scope(slot: Slot) -> Guard {
    #[cfg(feature = "profile")]
    {
        COUNTS[slot as usize].fetch_add(1, Ordering::Relaxed);
        Guard { prev: switch(slot as usize) }
    }
    #[cfg(not(feature = "profile"))]
    {
        let _ = slot;
        Guard {}
    }
}

/// EE instruction mix (major opcode, plus function for SPECIAL/MMI) and a
/// per-word PC histogram over the 32 MiB of RAM to find hot loops.
#[cfg(feature = "profile")]
static OPS: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
#[cfg(feature = "profile")]
static PCS: std::sync::OnceLock<Vec<AtomicU64>> = std::sync::OnceLock::new();
#[cfg(feature = "profile")]
fn pcs() -> &'static [AtomicU64] {
    PCS.get_or_init(|| (0..(32 << 20) / 4).map(|_| AtomicU64::new(0)).collect())
}

#[cfg(feature = "profile")]
static IOP_PCS: std::sync::OnceLock<Vec<AtomicU64>> = std::sync::OnceLock::new();
#[cfg(feature = "profile")]
fn iop_pcs() -> &'static [AtomicU64] {
    IOP_PCS.get_or_init(|| (0..(2 << 20) / 4).map(|_| AtomicU64::new(0)).collect())
}

/// Record one IOP instruction (RAM addresses only) for the profile report.
#[inline(always)]
pub fn count_iop(pc: u32) {
    #[cfg(feature = "profile")]
    {
        if pc & 0x1FE0_0000 == 0 {
            iop_pcs()[((pc & 0x1F_FFFF) >> 2) as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "profile"))]
    {
        let _ = pc;
    }
}

/// Sub-step timing samples (EE step phases), see `Cpu::step`.
#[cfg(feature = "profile")]
static PARTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "profile")]
static PART_SAMPLES: AtomicU64 = AtomicU64::new(0);

/// Cycle counter now (0 without the feature).
#[inline(always)]
pub fn now() -> u64 {
    #[cfg(feature = "profile")]
    {
        tsc()
    }
    #[cfg(not(feature = "profile"))]
    {
        0
    }
}

/// Add one sampled EE step split into up to four phase durations.
#[inline(always)]
pub fn step_parts(parts: [u64; 4]) {
    #[cfg(feature = "profile")]
    {
        for (i, p) in parts.iter().enumerate() {
            PARTS[i].fetch_add(*p, Ordering::Relaxed);
        }
        PART_SAMPLES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(feature = "profile"))]
    {
        let _ = parts;
    }
}

#[cfg(feature = "profile")]
static PIXELS: [AtomicU64; 1 << 20] = [const { AtomicU64::new(0) }; 1 << 20];

/// Record one shaded pixel under a small setup key.
#[inline(always)]
pub fn count_pixel(key: usize) {
    count_pixels(key, 1);
}

/// Record `n` shaded pixels under a small setup key (one atomic add: the
/// fast row loops count per row, which keeps the histogram from turning
/// into a contended per-pixel RMW across the worker pool).
#[inline(always)]
pub fn count_pixels(key: usize, n: u64) {
    #[cfg(feature = "profile")]
    PIXELS[key & ((1 << 20) - 1)].fetch_add(n, Ordering::Relaxed);
    #[cfg(not(feature = "profile"))]
    let _ = (key, n);
}

/// Record one EE instruction for the profile report.
#[inline(always)]
pub fn count_ee(pc: u32, instr: u32) {
    #[cfg(feature = "profile")]
    {
        let op = instr >> 26;
        // COP0 splits by rs (mfc0/mtc0/bc0); its CO forms (eret, ei/di,
        // the TLB group) land in the unused COP3 slot so they stay apart.
        let key = match op {
            0 | 0x1C => (op << 6) | (instr & 0x3F),
            0x10 => match (instr >> 21) & 0x1F {
                rs @ 0..=0x0F => (op << 6) | rs,
                _ => (0x13 << 6) | (instr & 0x3F),
            },
            _ => op << 6,
        };
        OPS[key as usize].fetch_add(1, Ordering::Relaxed);
        if pc & 0x1E00_0000 == 0 {
            pcs()[((pc & 0x1FF_FFFF) >> 2) as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "profile"))]
    {
        let _ = (pc, instr);
    }
}

/// Human-readable breakdown, or `None` when profiling is compiled out.
pub fn report() -> Option<String> {
    #[cfg(not(feature = "profile"))]
    {
        None
    }
    #[cfg(feature = "profile")]
    {
        switch(CURRENT.get()); // flush the open scope
        let t: Vec<u64> = TICKS.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let c: Vec<u64> = COUNTS.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let total: u64 = t.iter().sum();
        if total == 0 {
            return Some("profile: no samples".into());
        }
        let mut out = String::from("profile (self time):\n");
        for i in 0..N {
            out.push_str(&format!(
                "  {:<8} {:5.1}%  {:>13} scopes  {:>9.1} ticks/scope\n",
                NAMES[i],
                t[i] as f64 * 100.0 / total as f64,
                c[i],
                t[i] as f64 / c[i].max(1) as f64,
            ));
        }
        let mut ops: Vec<(usize, u64)> =
            OPS.iter().enumerate().map(|(k, a)| (k, a.load(Ordering::Relaxed))).filter(|&(_, n)| n > 0).collect();
        let total_ops: u64 = ops.iter().map(|&(_, n)| n).sum::<u64>().max(1);
        ops.sort_by(|a, b| b.1.cmp(&a.1));
        out.push_str(&format!(
            "EE instructions: {} ({:.1} ticks each of EE self time)
",
            total_ops,
            t[Slot::Ee as usize] as f64 / total_ops as f64
        ));
        let n = PART_SAMPLES.load(Ordering::Relaxed).max(1) as f64;
        out.push_str(&format!(
            "EE step phases (ticks, sampled): irq/bookkeeping {:.1}  fetch {:.1}  execute {:.1}  total {:.1}
",
            PARTS[0].load(Ordering::Relaxed) as f64 / n,
            PARTS[1].load(Ordering::Relaxed) as f64 / n,
            PARTS[2].load(Ordering::Relaxed) as f64 / n,
            PARTS[3].load(Ordering::Relaxed) as f64 / n,
        ));
        out.push_str("EE instruction mix (op<<6|funct for SPECIAL/MMI/COP0-CO, op<<6|rs for COP0):
");
        for (k, n) in ops.iter().take(24) {
            out.push_str(&format!("  {:#05x} {:5.1}%
", k, *n as f64 * 100.0 / total_ops as f64));
        }
        let mut pcs: Vec<(usize, u64)> =
            pcs().iter().enumerate().map(|(k, a)| (k, a.load(Ordering::Relaxed))).filter(|&(_, n)| n > 0).collect();
        pcs.sort_by(|a, b| b.1.cmp(&a.1));
        let mut px: Vec<(usize, u64)> =
            PIXELS.iter().enumerate().map(|(k, a)| (k, a.load(Ordering::Relaxed))).filter(|&(_, n)| n > 0).collect();
        let px_total: u64 = px.iter().map(|&(_, n)| n).sum::<u64>().max(1);
        px.sort_by(|a, b| b.1.cmp(&a.1));
        out.push_str("GS pixels by setup (kind, tme, bilinear, abe, psm, tfx, ate, zread, zwrite, fbmsk, fb24, neutral rgba):
");
        for (k, n) in px.iter().take(24) {
            out.push_str(&format!(
                "  kind={} tme={} bil={} abe={} psm={:#04x} tfx={} ate={} zr={} zw={} fbmsk={} fb24={} neutral={} {:5.1}%
",
                k & 7, (k >> 3) & 1, (k >> 4) & 1, (k >> 5) & 1, (k >> 6) & 0x3F,
                (k >> 12) & 3, (k >> 14) & 1, (k >> 15) & 1, (k >> 16) & 1, (k >> 17) & 1, (k >> 18) & 1, (k >> 19) & 1,
                *n as f64 * 100.0 / px_total as f64
            ));
        }
        let bc: Vec<u64> =
            crate::gs::raster::BIL_CLASSES.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let bt = bc.iter().sum::<u64>().max(1) as f64;
        out.push_str(&format!(
            "sprite-row filter classes (% of sprite pixels): nearest {:.1} copy {:.1} const-wx {:.1} vert-2tap {:.1} const-4tap {:.1} varying {:.1}
",
            bc[0] as f64 * 100.0 / bt, bc[1] as f64 * 100.0 / bt, bc[2] as f64 * 100.0 / bt,
            bc[3] as f64 * 100.0 / bt, bc[4] as f64 * 100.0 / bt, bc[5] as f64 * 100.0 / bt,
        ));
        let fills: Vec<String> = crate::gs::raster::FILL_TEXELS
            .iter()
            .enumerate()
            .filter_map(|(k, a)| {
                let n = a.load(Ordering::Relaxed);
                (n > 0).then(|| format!("{k:#04x}:{n}"))
            })
            .collect();
        out.push_str(&format!("row-cache texels decoded per PSM: {}
", fills.join(" ")));
        out.push_str("EE hot words (physical RAM address):
");
        for (k, n) in pcs.iter().take(40) {
            out.push_str(&format!("  {:#09x} {:5.1}%
", k << 2, *n as f64 * 100.0 / total_ops as f64));
        }
        let mut ipcs: Vec<(usize, u64)> =
            iop_pcs().iter().enumerate().map(|(k, a)| (k, a.load(Ordering::Relaxed))).filter(|&(_, n)| n > 0).collect();
        let iop_total: u64 = ipcs.iter().map(|&(_, n)| n).sum::<u64>().max(1);
        ipcs.sort_by(|a, b| b.1.cmp(&a.1));
        out.push_str(&format!("IOP instructions in RAM: {iop_total}; hot words:
"));
        for (k, n) in ipcs.iter().take(24) {
            out.push_str(&format!("  {:#09x} {:5.1}%
", k << 2, *n as f64 * 100.0 / iop_total as f64));
        }
        Some(out)
    }
}
