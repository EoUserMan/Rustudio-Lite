//! Thirty additional runtime optimization policies for low-memory devices.
//! Policies are deterministic, bounded and side-effect free; callers apply them
//! at the actual load, asset, texture and frame boundaries.

use crate::load_safety::{MemorySnapshot, MemoryTier};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeBudget {
    pub tier: MemoryTier,
    pub available_bytes: usize,
    pub parser_bytes: usize,
    pub cache_bytes: usize,
    pub upload_bytes: usize,
    pub max_texture_pixels: u64,
    pub max_mesh_vertices: usize,
    pub workers: usize,
    pub prefetch_jobs: usize,
}

impl RuntimeBudget {
    pub fn from_memory(snapshot: MemorySnapshot) -> Self {
        let s = snapshot.sanitized();
        let tier = s.tier();
        let usable = s.available_bytes.saturating_sub(32 * 1024 * 1024);
        let (parser_pct, cache_pct, texture_pixels, mesh_vertices, workers, prefetch_jobs) =
            match tier {
                MemoryTier::Healthy => (45, 25, 32_000_000, 1_000_000, 2, 3),
                MemoryTier::Constrained => (30, 15, 12_000_000, 300_000, 1, 1),
                MemoryTier::Critical => (15, 5, 3_000_000, 75_000, 1, 0),
            };
        Self {
            tier,
            available_bytes: s.available_bytes,
            parser_bytes: usable.saturating_mul(parser_pct) / 100,
            cache_bytes: usable.saturating_mul(cache_pct) / 100,
            upload_bytes: upload_bytes_per_frame(s.available_bytes, tier),
            max_texture_pixels: texture_pixels,
            max_mesh_vertices: mesh_vertices,
            workers,
            prefetch_jobs,
        }
    }

    /// Conservative admission estimate; this is a guard, not a claim that the
    /// parser is incremental. Roblox DOM memory can exceed source file size.
    pub fn admit_place(&self, file_bytes: usize) -> bool {
        file_bytes > 0 && estimated_place_peak(file_bytes) <= self.parser_bytes
    }

    pub fn allow_compatibility_copy(&self, file_bytes: usize) -> bool {
        file_bytes <= compatibility_copy_limit(self.available_bytes, self.tier)
    }
}

/// 1. Estimate peak DOM memory, including decoded properties and indexing.
pub fn estimated_place_peak(file_bytes: usize) -> usize {
    file_bytes.saturating_mul(5).saturating_add(16 * 1024 * 1024)
}

/// 2. Bound full-buffer compatibility fallbacks on constrained devices.
pub fn compatibility_copy_limit(available: usize, tier: MemoryTier) -> usize {
    let pct = match tier { MemoryTier::Healthy => 35, MemoryTier::Constrained => 18, MemoryTier::Critical => 8 };
    available.saturating_mul(pct) / 100
}

/// 3. Choose a small file probe that never scales with the input file.
pub fn file_probe_bytes() -> usize { 4096 }

/// 4. Keep parser input buffering proportional to headroom.
pub fn parser_read_buffer(available: usize, tier: MemoryTier) -> usize {
    let target = match tier { MemoryTier::Healthy => 1024 * 1024, MemoryTier::Constrained => 256 * 1024, MemoryTier::Critical => 64 * 1024 };
    target.min((available / 128).max(16 * 1024))
}

/// 5. Limit XML compatibility normalization allocations.
pub fn xml_repair_limit(available: usize, tier: MemoryTier) -> usize {
    compatibility_copy_limit(available, tier).min(64 * 1024 * 1024)
}

/// 6. Compute per-frame parser work without unbounded batches.
pub fn parser_items_per_slice(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 1500, MemoryTier::Constrained => 400, MemoryTier::Critical => 80 }
}

/// 7. Yield interval for long parser or indexing loops.
pub fn parser_yield_micros(tier: MemoryTier) -> u64 {
    match tier { MemoryTier::Healthy => 6000, MemoryTier::Constrained => 2500, MemoryTier::Critical => 1000 }
}

/// 8. Bound the number of asset closures waiting in memory.
pub fn asset_queue_capacity(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 8, MemoryTier::Constrained => 3, MemoryTier::Critical => 1 }
}

/// 9. Cap optional asset work while the user is interacting.
pub fn optional_asset_jobs(tier: MemoryTier, interactive: bool) -> usize {
    if interactive || tier == MemoryTier::Critical { 0 }
    else if tier == MemoryTier::Constrained { 1 } else { 3 }
}

/// 10. Determine whether a transient asset failure merits a retry.
pub fn asset_retry_allowed(attempt: u8, tier: MemoryTier) -> bool {
    attempt < if tier == MemoryTier::Critical { 1 } else { 3 }
}

/// 11. Bound the delay between asset retries.
pub fn asset_retry_delay_ms(attempt: u8) -> u64 {
    150u64.saturating_mul(1u64 << attempt.min(6)).min(5000)
}

/// 12. Set a target for trimming unused decoded caches.
pub fn cache_trim_target(cache_bytes: usize, tier: MemoryTier) -> usize {
    cache_bytes.saturating_mul(match tier {
        MemoryTier::Healthy => 85,
        MemoryTier::Constrained => 55,
        MemoryTier::Critical => 25,
    }) / 100
}

/// 13. Decide whether an unreferenced asset should stay cached.
pub fn cache_asset_allowed(referenced: bool, visible: bool, tier: MemoryTier) -> bool {
    referenced || visible || tier == MemoryTier::Healthy
}

/// 14. Bound simultaneous texture decodes.
pub fn texture_decode_jobs(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 2, MemoryTier::Constrained | MemoryTier::Critical => 1 }
}

/// 15. Bound decoded texture bytes before conversion to RGBA.
pub fn texture_decode_bytes(available: usize, tier: MemoryTier) -> usize {
    let pct = match tier { MemoryTier::Healthy => 12, MemoryTier::Constrained => 7, MemoryTier::Critical => 3 };
    available.saturating_mul(pct) / 100
}

/// 16. Set a maximum texture dimension by memory tier.
pub fn texture_dimension(tier: MemoryTier) -> u32 {
    match tier { MemoryTier::Healthy => 8192, MemoryTier::Constrained => 4096, MemoryTier::Critical => 2048 }
}

/// 17. Pick a downsample target for mobile texture previews.
pub fn texture_preview_dimension(tier: MemoryTier) -> u32 {
    match tier { MemoryTier::Healthy => 2048, MemoryTier::Constrained => 1024, MemoryTier::Critical => 512 }
}

/// 18. Bound GPU texture uploads in a single frame.
pub fn upload_bytes_per_frame(available: usize, tier: MemoryTier) -> usize {
    // Do not force a 128 KiB minimum on nearly exhausted devices. The upload
    // budget must shrink all the way to zero with available memory.
    let base = (available / 96).min(8 * 1024 * 1024);
    match tier {
        MemoryTier::Healthy => base,
        MemoryTier::Constrained => base / 2,
        MemoryTier::Critical => base / 8,
    }
}

/// 19. Reject oversized mesh source buffers before parsing.
pub fn mesh_source_limit(available: usize, tier: MemoryTier) -> usize {
    let pct = match tier { MemoryTier::Healthy => 10, MemoryTier::Constrained => 5, MemoryTier::Critical => 2 };
    available.saturating_mul(pct) / 100
}

/// 20. Bound mesh vertices retained per decoded asset.
pub fn mesh_vertices_limit(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 1_000_000, MemoryTier::Constrained => 300_000, MemoryTier::Critical => 75_000 }
}

/// 21. Limit mesh uploads per render submission.
pub fn mesh_upload_items(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 16, MemoryTier::Constrained => 6, MemoryTier::Critical => 2 }
}

/// 22. Bound concurrent prefetch requests.
pub fn prefetch_jobs(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 3, MemoryTier::Constrained => 1, MemoryTier::Critical => 0 }
}

/// 23. Reduce speculative prefetch distance as memory pressure rises.
pub fn prefetch_distance(tier: MemoryTier) -> u8 {
    match tier { MemoryTier::Healthy => 3, MemoryTier::Constrained => 1, MemoryTier::Critical => 0 }
}

/// 24. Set a byte ceiling for speculative prefetch.
pub fn prefetch_bytes(available: usize, tier: MemoryTier) -> usize {
    let pct = match tier { MemoryTier::Healthy => 5, MemoryTier::Constrained => 2, MemoryTier::Critical => 0 };
    available.saturating_mul(pct) / 100
}

/// 25. Admit background work only when it cannot compete with an active load.
pub fn background_jobs(tier: MemoryTier, loading: bool) -> usize {
    if loading { 0 } else { match tier { MemoryTier::Healthy => 2, MemoryTier::Constrained => 1, MemoryTier::Critical => 0 } }
}

/// 26. Reduce optional visual effects under thermal pressure.
pub fn optional_effects_percent(thermal: f32, tier: MemoryTier) -> u8 {
    let t = if thermal.is_finite() { thermal.clamp(0.0, 1.0) } else { 1.0 };
    let memory_cap = match tier { MemoryTier::Healthy => 100.0, MemoryTier::Constrained => 65.0, MemoryTier::Critical => 30.0 };
    (memory_cap * (1.0 - t * 0.7)).round() as u8
}

/// 27. Compute a bounded per-frame work budget from frame time.
pub fn frame_work_items(base: usize, frame_ms: f32, target_ms: f32) -> usize {
    let frame = if frame_ms.is_finite() { frame_ms.max(0.0) } else { target_ms.max(1.0) * 2.0 };
    let target = if target_ms.is_finite() { target_ms.max(1.0) } else { 16.67 };
    (base.max(1) as f32 * (target / frame.max(target * 0.5)).clamp(0.1, 1.0)).floor().max(1.0) as usize
}

/// 28. Trigger cache cleanup only after a meaningful memory reserve is crossed.
pub fn should_trim_heap(available: usize, total: usize) -> bool {
    available < 64 * 1024 * 1024 || (total > 0 && available.saturating_mul(100) / total < 8)
}

/// 29. Sample verbose diagnostics less often on critical devices.
pub fn diagnostic_sample_every(tier: MemoryTier) -> u32 {
    match tier { MemoryTier::Healthy => 1, MemoryTier::Constrained => 4, MemoryTier::Critical => 12 }
}

/// 30. Bound per-frame cleanup work to avoid turning memory recovery into a hitch.
pub fn cleanup_items_per_frame(tier: MemoryTier) -> usize {
    match tier { MemoryTier::Healthy => 256, MemoryTier::Constrained => 96, MemoryTier::Critical => 32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn snap(available: usize) -> MemorySnapshot {
        MemorySnapshot { total_bytes: 2 * 1024 * 1024 * 1024, available_bytes: available }
    }
    #[test]
    fn thirty_runtime_policies_are_bounded_and_monotonic() {
        let healthy = RuntimeBudget::from_memory(snap(1024 * 1024 * 1024));
        let critical = RuntimeBudget::from_memory(snap(32 * 1024 * 1024));
        assert!(healthy.parser_bytes > critical.parser_bytes);
        assert!(healthy.cache_bytes > critical.cache_bytes);
        assert!(healthy.max_texture_pixels > critical.max_texture_pixels);
        assert!(healthy.max_mesh_vertices > critical.max_mesh_vertices);
        assert!(healthy.workers >= critical.workers);
        assert!(!critical.admit_place(25 * 1024 * 1024));
        assert!(healthy.admit_place(25 * 1024 * 1024));
        assert!(!critical.allow_compatibility_copy(25 * 1024 * 1024));
        assert_eq!(file_probe_bytes(), 4096);
        assert!(parser_read_buffer(16 * 1024 * 1024, MemoryTier::Critical) <= 64 * 1024);
        assert!(xml_repair_limit(100 * 1024 * 1024, MemoryTier::Critical) < xml_repair_limit(100 * 1024 * 1024, MemoryTier::Healthy));
        assert!(parser_items_per_slice(MemoryTier::Critical) < parser_items_per_slice(MemoryTier::Healthy));
        assert!(parser_yield_micros(MemoryTier::Critical) < parser_yield_micros(MemoryTier::Healthy));
        assert!(asset_queue_capacity(MemoryTier::Critical) < asset_queue_capacity(MemoryTier::Healthy));
        assert_eq!(optional_asset_jobs(MemoryTier::Critical, false), 0);
        assert!(!asset_retry_allowed(1, MemoryTier::Critical));
        assert!(asset_retry_delay_ms(20) <= 5000);
        assert!(cache_trim_target(1000, MemoryTier::Critical) < cache_trim_target(1000, MemoryTier::Healthy));
        assert_eq!(cache_trim_target(usize::MAX, MemoryTier::Critical), usize::MAX / 4);
        assert_eq!(upload_bytes_per_frame(0, MemoryTier::Critical), 0);
        assert!(upload_bytes_per_frame(1024, MemoryTier.Critical) <= 1024 / 96);
        assert!(!cache_asset_allowed(false, false, MemoryTier::Critical));
        assert_eq!(texture_decode_jobs(MemoryTier::Critical), 1);
        assert!(texture_decode_bytes(1000, MemoryTier::Critical) < texture_decode_bytes(1000, MemoryTier::Healthy));
        assert!(texture_dimension(MemoryTier::Critical) < texture_dimension(MemoryTier::Healthy));
        assert!(texture_preview_dimension(MemoryTier::Critical) < texture_preview_dimension(MemoryTier::Healthy));
        assert!(upload_bytes_per_frame(100_000_000, MemoryTier::Critical) < upload_bytes_per_frame(100_000_000, MemoryTier::Healthy));
        assert!(mesh_source_limit(100_000_000, MemoryTier::Critical) < mesh_source_limit(100_000_000, MemoryTier::Healthy));
        assert!(mesh_vertices_limit(MemoryTier::Critical) < mesh_vertices_limit(MemoryTier::Healthy));
        assert!(mesh_upload_items(MemoryTier::Critical) < mesh_upload_items(MemoryTier::Healthy));
        assert_eq!(prefetch_jobs(MemoryTier::Critical), 0);
        assert_eq!(prefetch_distance(MemoryTier::Critical), 0);
        assert_eq!(prefetch_bytes(100_000_000, MemoryTier::Critical), 0);
        assert_eq!(background_jobs(MemoryTier::Critical, false), 0);
        assert!(optional_effects_percent(1.0, MemoryTier::Critical) <= 10);
        assert!(frame_work_items(100, 100.0, 16.67) < 100);
        assert!(should_trim_heap(32 * 1024 * 1024, 2 * 1024 * 1024 * 1024));
        assert!(diagnostic_sample_every(MemoryTier::Critical) > diagnostic_sample_every(MemoryTier::Healthy));
        assert!(cleanup_items_per_frame(MemoryTier::Critical) < cleanup_items_per_frame(MemoryTier::Healthy));
    }
}
