//! Low-memory loading safeguards and bounded-work policies.
//!
//! These are small deterministic policies intended to be called at real
//! parser, asset, upload and render boundaries. They do not claim to make a
//! parser incremental by themselves; callers must honor the returned limits.
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryTier { Healthy, Constrained, Critical }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemorySnapshot { pub total_bytes: usize, pub available_bytes: usize }
/// Reads Android/Linux memory totals for runtime policy selection.
/// Returns None when procfs is unavailable so callers can keep their existing fallback.
pub fn system_memory_snapshot() -> Option<MemorySnapshot> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total = None;
    let mut available = None;
    for line in contents.lines() {
        let mut fields = line.split_whitespace();
        match fields.next()? {
            "MemTotal:" => total = fields.next()?.parse::<usize>().ok()?.checked_mul(1024),
            "MemAvailable:" => available = fields.next()?.parse::<usize>().ok()?.checked_mul(1024),
            _ => {}
        }
        if total.is_some() && available.is_some() { break; }
    }
    Some(MemorySnapshot { total_bytes: total?, available_bytes: available? }.sanitized())
}

impl MemorySnapshot {
    pub fn sanitized(self) -> Self {
        Self { total_bytes: self.total_bytes.max(1), available_bytes: self.available_bytes.min(self.total_bytes) }
    }
    pub fn tier(self) -> MemoryTier {
        let s=self.sanitized();
        let ratio=s.available_bytes as f64 / s.total_bytes as f64;
        if s.available_bytes < 48*1024*1024 || ratio < 0.06 { MemoryTier::Critical }
        else if s.available_bytes < 160*1024*1024 || ratio < 0.15 { MemoryTier::Constrained }
        else { MemoryTier::Healthy }
    }
}

/// 1. Smart RAM Guardian: reserves memory for the OS and foreground UI.
pub fn memory_reserve(snapshot: MemorySnapshot) -> usize {
    let s=snapshot.sanitized();
    (s.total_bytes/8).clamp(32*1024*1024, 256*1024*1024).min(s.available_bytes)
}

/// 2. Load Batch Planner: sizes object batches from currently available RAM.
pub fn object_batch_size(snapshot: MemorySnapshot, estimated_bytes_per_object: usize) -> usize {
    let s=snapshot.sanitized();
    let usable=s.available_bytes.saturating_sub(memory_reserve(s));
    let per=estimated_bytes_per_object.max(256);
    (usable/ per.max(1) / 4).clamp(64, 8_000)
}

/// 3. Cooperative cancellation for long-running loads.
#[derive(Clone, Default)]
pub struct LoadCancellation(Arc<AtomicBool>);
impl LoadCancellation {
    pub fn cancel(&self) { self.0.store(true, Ordering::Release); }
    pub fn is_cancelled(&self) -> bool { self.0.load(Ordering::Acquire) }
    pub fn check(&self) -> Result<(), &'static str> { if self.is_cancelled(){Err("load cancelled")}else{Ok(())} }
}

/// 4. Parse time slicing: yields when either the item or time budget is spent.
#[derive(Clone, Copy, Debug)]
pub struct ParseSlice { pub max_items: usize, pub max_time: Duration }
impl ParseSlice {
    pub fn for_device(tier: MemoryTier) -> Self {
        match tier {
            MemoryTier::Healthy => Self{max_items:2_000,max_time:Duration::from_millis(6)},
            MemoryTier::Constrained => Self{max_items:500,max_time:Duration::from_millis(3)},
            MemoryTier::Critical => Self{max_items:100,max_time:Duration::from_millis(1)},
        }
    }
}

/// 5. Bounded exponential retry delay for transient asset failures.
pub fn retry_delay(attempt: u8, base: Duration, ceiling: Duration) -> Duration {
    let shift=attempt.min(16) as u32;
    base.saturating_mul(1u32 << shift).min(ceiling)
}

/// 6. Circuit breaker prevents repeatedly retrying a failing asset endpoint.
#[derive(Clone, Debug)]
pub struct FailureCircuit { failures:u8, open_until_ms:u64 }
impl Default for FailureCircuit { fn default()->Self{Self{failures:0,open_until_ms:0}} }
impl FailureCircuit {
    pub fn allow(&self, now_ms:u64)->bool { now_ms>=self.open_until_ms }
    pub fn record_failure(&mut self,now_ms:u64) { self.failures=self.failures.saturating_add(1); if self.failures>=5 {self.open_until_ms=now_ms.saturating_add(30_000);} }
    pub fn record_success(&mut self) {self.failures=0;self.open_until_ms=0;}
}

/// 7. Decompression guard against unexpectedly large decoded payloads.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits { pub max_input:usize, pub max_output:usize, pub max_ratio:usize }
pub fn validate_decode_size(input:usize,output:usize,limits:DecodeLimits)->Result<(), &'static str>{
    if input>limits.max_input {return Err("input exceeds decode limit")}
    if output>limits.max_output {return Err("decoded data exceeds memory limit")}
    if output>input.saturating_mul(limits.max_ratio.max(1)) {return Err("decompression ratio exceeds limit")}
    Ok(())
}

/// 8. Texture dimension guard limits decoded image allocations.
#[derive(Clone, Copy, Debug)]
pub struct TextureLimit { pub max_dimension:u32, pub max_pixels:u64 }
pub fn texture_allowed(width:u32,height:u32,limit:TextureLimit)->bool {
    width>0 && height>0 && width<=limit.max_dimension && height<=limit.max_dimension && (width as u64).saturating_mul(height as u64)<=limit.max_pixels
}

/// 9. Mesh complexity guard before allocating vertex/index buffers.
pub fn mesh_allowed(vertices:u64,indices:u64,max_vertices:u64,max_indices:u64)->bool {
    vertices<=max_vertices && indices<=max_indices && indices<=max_vertices.saturating_mul(6)
}

/// 10. Upload queue budget distinct from CPU decode scheduling.
pub fn upload_budget_bytes(available_ram:usize, tier:MemoryTier)->usize {
    let base=(available_ram/64).clamp(256*1024,8*1024*1024);
    match tier {MemoryTier::Healthy=>base,MemoryTier::Constrained=>base/2,MemoryTier::Critical=>base/8}
}

/// 11. Adaptive file read buffer sizing.
pub fn read_buffer_bytes(snapshot:MemorySnapshot)->usize {
    match snapshot.tier(){MemoryTier::Healthy=>1024*1024,MemoryTier::Constrained=>256*1024,MemoryTier::Critical=>64*1024}
}

/// 12. Background work admission gate.
pub fn background_work_allowed(tier:MemoryTier,interactive_load:bool)->bool {
    !interactive_load && tier==MemoryTier::Healthy
}

/// 13. Prefetch radius shrinks independently of visible/required asset loading.
pub fn prefetch_radius(base:u8,tier:MemoryTier)->u8 {
    match tier {MemoryTier::Healthy=>base,MemoryTier::Constrained=>base.min(1),MemoryTier::Critical=>0}
}

/// 14. Distance-based LOD selection with a pressure override.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum DetailLevel { Full, Medium, Low, Minimal }
pub fn choose_detail(distance:f32,tier:MemoryTier)->DetailLevel {
    if tier==MemoryTier::Critical {DetailLevel::Minimal}
    else if tier==MemoryTier::Constrained {if distance>80.0 {DetailLevel::Minimal}else{DetailLevel::Low}}
    else if distance>300.0 {DetailLevel::Low}
    else if distance>120.0 {DetailLevel::Medium}
    else {DetailLevel::Full}
}

/// 15. Bounded CPU parse work per slice.
pub fn cpu_parse_items(base:usize,cpu_pressure:f32)->usize {
    let p=if cpu_pressure.is_finite(){cpu_pressure.clamp(0.0,1.0)}else{1.0};
    ((base.max(1) as f32)*(1.0-p*0.85)).floor().max(1.0) as usize
}

/// 16. Startup stages can be deferred until the first interactive frame.
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
pub enum LoadStage { RequiredCore, VisibleScene, NearbyAssets, BackgroundAssets, OptionalEffects }
pub fn stage_allowed(stage:LoadStage,tier:MemoryTier)->bool {
    match tier {MemoryTier::Healthy=>true,MemoryTier::Constrained=>stage<=LoadStage::NearbyAssets,MemoryTier::Critical=>stage<=LoadStage::VisibleScene}
}

/// 17. Load checkpoint tracks completed batches without retaining their data.
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct LoadCheckpoint { pub next_item:usize, pub completed_items:usize }
impl LoadCheckpoint { pub fn advance(&mut self,count:usize){self.next_item=self.next_item.saturating_add(count);self.completed_items=self.completed_items.saturating_add(count);} }

/// 18. Progress aggregation avoids divide-by-zero and regressions.
pub fn load_progress(done:u64,total:u64)->f32 {
    if total==0 {1.0} else {(done as f64/total as f64).clamp(0.0,1.0) as f32}
}

/// 19. Duplicate failure suppression for noisy logs.
#[derive(Clone,Debug)]
pub struct FailureDeduper { last_hash:u64, repeats:u32 }
impl Default for FailureDeduper {fn default()->Self{Self{last_hash:0,repeats:0}}}
impl FailureDeduper {
    pub fn record(&mut self,hash:u64)->bool {if hash==self.last_hash {self.repeats=self.repeats.saturating_add(1);false}else{self.last_hash=hash;self.repeats=0;true}}
    pub fn repeats(&self)->u32{self.repeats}
}

/// 20. Crash risk estimate based on observable pressure, not a prediction guarantee.
pub fn load_risk_score(memory_pressure:f32,cpu_pressure:f32,decode_backlog:f32)->u8 {
    let clean=|v:f32| if v.is_finite(){v.clamp(0.0,1.0)}else{1.0};
    ((clean(memory_pressure)*0.55+clean(cpu_pressure)*0.20+clean(decode_backlog)*0.25)*100.0).round() as u8
}

/// 21. Frame-safe resource release threshold.
pub fn should_release_temporary_buffers(tier:MemoryTier,load_finished:bool)->bool {
    load_finished && tier!=MemoryTier::Healthy
}

/// 22. Worker count policy without oversubscribing low-memory phones.
pub fn decode_worker_count(available_parallelism:usize,tier:MemoryTier)->usize {
    let cores=available_parallelism.max(1);
    match tier {MemoryTier::Healthy=>cores.clamp(1,4),MemoryTier::Constrained=>1,MemoryTier::Critical=>1}
}

/// 23. GPU submission batching avoids huge single-frame bursts.
pub fn gpu_submission_count(pending:usize,tier:MemoryTier)->usize {
    let cap=match tier {MemoryTier::Healthy=>64,MemoryTier::Constrained=>16,MemoryTier::Critical=>4};
    pending.min(cap)
}

/// 24. Mesh upload vertex budget per frame.
pub fn mesh_vertex_budget(tier:MemoryTier)->usize {
    match tier {MemoryTier::Healthy=>250_000,MemoryTier::Constrained=>80_000,MemoryTier::Critical=>20_000}
}

/// 25. XML safety limits are passed to a validating reader before DOM decode.
#[derive(Clone,Copy,Debug)]
pub struct XmlLimits { pub max_bytes:usize, pub max_instances:usize, pub max_depth:usize }
pub fn xml_limits(snapshot:MemorySnapshot)->XmlLimits {
    let s=snapshot.sanitized();
    match s.tier(){
        MemoryTier::Healthy=>XmlLimits{max_bytes:512*1024*1024,max_instances:2_000_000,max_depth:512},
        MemoryTier::Constrained=>XmlLimits{max_bytes:64*1024*1024,max_instances:250_000,max_depth:256},
        MemoryTier::Critical=>XmlLimits{max_bytes:16*1024*1024,max_instances:75_000,max_depth:128},
    }
}

/// 26. Place instance guard used before expensive per-instance indexing.
pub fn instance_batch_limit(snapshot:MemorySnapshot)->usize {
    match snapshot.tier(){MemoryTier::Healthy=>10_000,MemoryTier::Constrained=>2_000,MemoryTier::Critical=>500}
}

/// 27. Temporary asset retention policy.
pub fn retain_temporary_asset(tier:MemoryTier,is_referenced:bool)->bool {
    is_referenced || tier==MemoryTier::Healthy
}

/// 28. Load-time upload pause when UI responsiveness is at risk.
pub fn pause_nonessential_uploads(tier:MemoryTier,frame_ms:f32)->bool {
    tier==MemoryTier::Critical || (frame_ms.is_finite() && frame_ms>33.3 && tier==MemoryTier::Constrained)
}

/// 29. Adaptive prefetch byte ceiling.
pub fn prefetch_byte_budget(available_ram:usize,tier:MemoryTier)->usize {
    let b=(available_ram/32).clamp(0,32*1024*1024);
    match tier {MemoryTier::Healthy=>b,MemoryTier::Constrained=>b/4,MemoryTier::Critical=>0}
}

/// 30. Benchmark comparison uses normalized improvement and guards zero baselines.
pub fn benchmark_change_percent(before:f64,after:f64)->Option<f64> {
    if !before.is_finite() || !after.is_finite() || before<=0.0 {None}
    else {Some(((before-after)/before*100.0).clamp(-10_000.0,10_000.0))}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn snapshot(avail:usize)->MemorySnapshot{MemorySnapshot{total_bytes:1024*1024*1024,available_bytes:avail}}
    #[test] fn memory_guard_and_batches_shrink(){assert_eq!(snapshot(24*1024*1024).tier(),MemoryTier::Critical);assert!(object_batch_size(snapshot(64*1024*1024),1024)<object_batch_size(snapshot(512*1024*1024),1024));}
    #[test] fn cancellation_is_shared(){let a=LoadCancellation::default();let b=a.clone();a.cancel();assert!(b.check().is_err());}
    #[test] fn decode_guard_rejects_expansion(){let l=DecodeLimits{max_input:100,max_output:1000,max_ratio:4};assert!(validate_decode_size(10,100,l).is_err());}
    #[test] fn texture_and_mesh_limits_are_checked(){assert!(!texture_allowed(8192,8192,TextureLimit{max_dimension:4096,max_pixels:16_000_000}));assert!(!mesh_allowed(100,900,1000,800));}
    #[test] fn critical_pressure_stops_prefetch_and_background_work(){assert_eq!(prefetch_radius(5,MemoryTier::Critical),0);assert!(!background_work_allowed(MemoryTier::Critical,false));}
    #[test] fn retry_and_circuit_are_bounded(){assert_eq!(retry_delay(40,Duration::from_millis(10),Duration::from_secs(1)),Duration::from_secs(1));let mut c=FailureCircuit::default();for _ in 0..5{c.record_failure(100);}assert!(!c.allow(101));assert!(c.allow(30_100));}
    #[test] fn progress_and_benchmark_are_safe(){assert_eq!(load_progress(5,0),1.0);assert_eq!(benchmark_change_percent(100.0,80.0),Some(20.0));assert!(benchmark_change_percent(0.0,2.0).is_none());}
    #[test] fn detail_and_stage_degrade_with_pressure(){assert_eq!(choose_detail(1.0,MemoryTier::Critical),DetailLevel::Minimal);assert!(!stage_allowed(LoadStage::OptionalEffects,MemoryTier::Constrained));}
}
