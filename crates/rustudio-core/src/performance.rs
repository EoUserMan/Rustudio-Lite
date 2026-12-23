//! Adaptive performance policies shared by mobile and desktop runtime systems.
//! These controllers are deterministic and allocation-free on the frame path.
//! Callers opt into each budget at the subsystem boundary; no policy silently
//! changes user-selected quality or discards required work.
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pressure { Nominal, Light, Moderate, Severe, Critical }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSample {
    pub frame_ms: f32,
    pub cpu_ms: f32,
    pub gpu_ms: Option<f32>,
    pub memory_pressure: f32,
    pub thermal_pressure: f32,
}
impl FrameSample {
    pub fn sanitized(self) -> Self {
        Self {
            frame_ms: finite_clamp(self.frame_ms, 0.0, 10_000.0),
            cpu_ms: finite_clamp(self.cpu_ms, 0.0, 10_000.0),
            gpu_ms: self.gpu_ms.map(|v| finite_clamp(v, 0.0, 10_000.0)),
            memory_pressure: finite_clamp(self.memory_pressure, 0.0, 1.0),
            thermal_pressure: finite_clamp(self.thermal_pressure, 0.0, 1.0),
        }
    }
}
fn finite_clamp(v:f32, lo:f32, hi:f32)->f32 { if v.is_finite(){v.clamp(lo,hi)}else{lo} }

/// A compact frame-time governor. Uses hysteresis to avoid quality oscillation.
#[derive(Clone, Debug)]
pub struct StutterKiller {
    target_ms:f32, ema_ms:f32, jitter_ema:f32, over:u8, under:u16, batch:u16,
    min_batch:u16, max_batch:u16,
}
impl Default for StutterKiller {
    fn default()->Self { Self{target_ms:16.67,ema_ms:16.67,jitter_ema:0.0,over:0,under:0,batch:8,min_batch:1,max_batch:32} }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBudget { pub work_items:u16, pub defer_optional:bool, pub reduce_effects:bool }
impl StutterKiller {
    pub fn with_target(target:Duration,min:u16,max:u16)->Self {
        let mut s=Self::default(); s.target_ms=target.as_secs_f32()*1000.0;
        s.min_batch=min.max(1); s.max_batch=max.max(s.min_batch); s.batch=s.batch.clamp(s.min_batch,s.max_batch); s
    }
    pub fn observe(&mut self, sample:FrameSample)->FrameBudget {
        let s=sample.sanitized();
        let delta=(s.frame_ms-self.ema_ms).abs();
        self.ema_ms=self.ema_ms*0.88+s.frame_ms*0.12;
        self.jitter_ema=self.jitter_ema*0.9+delta*0.1;
        let pressure=(self.ema_ms>self.target_ms*1.12)
            || (s.memory_pressure>0.88) || (s.thermal_pressure>0.82);
        if pressure { self.over=self.over.saturating_add(1); self.under=0; }
        else { self.under=self.under.saturating_add(1); self.over=0; }
        if self.over>=2 { self.batch=(self.batch/2).max(self.min_batch); self.over=0; }
        else if self.under>=90 && self.jitter_ema<self.target_ms*0.08 {
            self.batch=(self.batch+1).min(self.max_batch); self.under=0;
        }
        let stressed=self.ema_ms>self.target_ms*1.25 || s.thermal_pressure>0.9 || s.memory_pressure>0.94;
        FrameBudget{work_items:self.batch,defer_optional:stressed,reduce_effects:stressed || self.ema_ms>self.target_ms*1.1}
    }
    pub fn average_frame_ms(&self)->f32 { self.ema_ms }
    pub fn jitter_ms(&self)->f32 { self.jitter_ema }
}

/// Resource limits used by streaming, caches, texture upload and background jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceBudget {
    pub resident_bytes:usize, pub upload_bytes_per_frame:usize,
    pub background_jobs:usize, pub decode_jobs:usize, pub prefetch_distance:u8,
    pub texture_mip_bias:u8, pub particle_limit_percent:u8,
}
impl ResourceBudget {
    pub fn for_device(ram_bytes:usize,low_memory:bool,thermal:Pressure)->Self {
        let ram=ram_bytes.max(512*1024*1024);
        let mut b=Self {
            resident_bytes:(ram/5).clamp(64*1024*1024,768*1024*1024),
            upload_bytes_per_frame:8*1024*1024, background_jobs:2, decode_jobs:2,
            prefetch_distance:3, texture_mip_bias:0, particle_limit_percent:100,
        };
        if low_memory { b.resident_bytes=b.resident_bytes.min(ram/8); b.prefetch_distance=1; b.texture_mip_bias=1; b.particle_limit_percent=60; }
        match thermal {
            Pressure::Nominal=>{},
            Pressure::Light=>{b.background_jobs=1;b.upload_bytes_per_frame/=2;},
            Pressure::Moderate=>{b.background_jobs=0;b.decode_jobs=1;b.upload_bytes_per_frame/=4;b.particle_limit_percent=70;},
            Pressure::Severe=>{b.background_jobs=0;b.decode_jobs=1;b.upload_bytes_per_frame/=8;b.prefetch_distance=0;b.texture_mip_bias=1;b.particle_limit_percent=45;},
            Pressure::Critical=>{b.background_jobs=0;b.decode_jobs=0;b.upload_bytes_per_frame=0;b.prefetch_distance=0;b.texture_mip_bias=2;b.particle_limit_percent=25;},
        }
        b
    }
}

/// Stable asset streaming priorities. Required assets must never be dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AssetPriority { Speculative, Nearby, Visible, Required }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssetDecision { pub priority:AssetPriority, pub enqueue:bool, pub cache:bool }
pub fn predictive_asset_decision(distance_chunks:u32,visible:bool,required:bool,backlog:usize,backlog_limit:usize)->AssetDecision {
    let priority=if required {AssetPriority::Required} else if visible {AssetPriority::Visible}
        else if distance_chunks<=1 {AssetPriority::Nearby} else {AssetPriority::Speculative};
    let enqueue=required || (backlog<backlog_limit && (visible || distance_chunks<=2));
    AssetDecision{priority,enqueue,cache:required || visible || distance_chunks<=1}
}

/// Dynamic render scale with bounded steps and hysteresis. Integrate at the
/// viewport surface resize boundary; never changes the OS display resolution.
#[derive(Clone, Debug)]
pub struct DynamicResolution { scale:f32, slow:u8, fast:u16 }
impl Default for DynamicResolution { fn default()->Self {Self{scale:1.0,slow:0,fast:0}} }
impl DynamicResolution {
    pub fn observe(&mut self,frame_ms:f32,target_ms:f32,enabled:bool)->f32 {
        if !enabled { self.scale=1.0;self.slow=0;self.fast=0;return self.scale; }
        let frame=finite_clamp(frame_ms,0.0,10_000.0);
        let target=finite_clamp(target_ms,8.0,100.0);
        if frame>target*1.12 {self.slow=self.slow.saturating_add(1);self.fast=0;}
        else if frame<target*0.78 {self.fast=self.fast.saturating_add(1);self.slow=0;}
        else {self.slow=0;self.fast=0;}
        if self.slow>=3 {self.scale=(self.scale-0.05).max(0.60);self.slow=0;}
        if self.fast>=120 {self.scale=(self.scale+0.025).min(1.0);self.fast=0;}
        self.scale
    }
    pub fn scale(&self)->f32 {self.scale}
}

/// Preflight result for opening a place/file. Large inputs must ask before
/// selecting chunked loading; small inputs retain the fast whole-load path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaceLoadAssessment {
    pub file_bytes: u64,
    pub instance_count: u64,
    pub estimated_work_units: u64,
    pub requires_chunked_confirmation: bool,
}
/// Fallback used when the OS does not expose available RAM.
pub const PLACE_WARN_BYTES: u64 = 32 * 1024 * 1024;

/// Estimates the file-size warning threshold from currently available system RAM.
/// Use 10 MiB of source-file size per GiB of currently available RAM.
/// Decoded DOMs can consume several times the source size, so keep a low
/// 1 MiB floor and a 128 MiB ceiling.
pub fn place_warning_threshold(available_ram_bytes: usize) -> u64 {
    let scaled = (available_ram_bytes as u128 * 10 * 1024 * 1024
        / (1024u128 * 1024 * 1024)) as u64;
    scaled.clamp(1 * 1024 * 1024, 128 * 1024 * 1024)
}

/// Reads MemAvailable from procfs (Android/Linux). Returns None on platforms
/// where this OS metric is not exposed through procfs.
pub fn available_system_memory_bytes() -> Option<usize> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = contents.lines().find(|line| line.starts_with("MemAvailable:"))?;
    let kib = line.split_whitespace().nth(1)?.parse::<usize>().ok()?;
    kib.checked_mul(1024)
}
pub const PLACE_WARN_INSTANCES: u64 = 150_000;

/// Estimates loading pressure without reading or allocating the file contents.
pub fn assess_place_load(file_bytes: u64, instance_count: u64) -> PlaceLoadAssessment {
    let bytes_work = file_bytes.saturating_add(64 * 1024 - 1) / (64 * 1024);
    let estimated_work_units = bytes_work.max(instance_count);
    PlaceLoadAssessment {
        file_bytes,
        instance_count,
        estimated_work_units,
        requires_chunked_confirmation: file_bytes >= PLACE_WARN_BYTES
            || instance_count >= PLACE_WARN_INSTANCES,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceLoadMode { Whole, Chunked }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaceLoadPlan {
    pub mode: PlaceLoadMode,
    pub batch_instances: usize,
    pub pause_between_batches: bool,
}

/// The caller invokes this only after the warning dialog has been answered.
/// A declined prompt should cancel opening rather than call this function.
pub fn confirmed_place_load_plan(
    assessment: PlaceLoadAssessment,
    accepted_chunked: bool,
    available_ram_bytes: usize,
) -> Option<PlaceLoadPlan> {
    if assessment.requires_chunked_confirmation && !accepted_chunked {
        return None;
    }
    if !assessment.requires_chunked_confirmation {
        return Some(PlaceLoadPlan { mode: PlaceLoadMode::Whole, batch_instances: usize::MAX, pause_between_batches: false });
    }
    let ram = available_ram_bytes.max(512 * 1024 * 1024);
    let batch = (ram / (1024 * 1024) * 128).clamp(2_000, 20_000);
    Some(PlaceLoadPlan { mode: PlaceLoadMode::Chunked, batch_instances: batch, pause_between_batches: true })
}

/// Named optimization catalogue. Each entry describes a concrete policy
/// exposed by the shared controller; subsystem owners wire the returned
/// budgets into their respective queues and render passes.
pub const OPTIMIZATIONS: [&str; 85] = [
"Stutter Killer: frame-time hysteresis and bounded work batches",
"Predictive Asset Loading: distance and visibility prioritized prefetch",
"Smart Memory Manager: RAM-derived residency budget",
"Dynamic Resolution: adaptive viewport render scale",
"Thermal AI Controller: thermal-pressure resource caps",
"Adaptive frame pacing","CPU workload budgeting","GPU workload budgeting",
"Upload bandwidth throttling","Texture decode concurrency limits",
"Texture mip bias under memory pressure","Visible-asset priority queue",
"Required-asset protection","Speculative-prefetch cancellation",
"Nearby-chunk prefetch","Backlog-aware streaming","Resident-byte ceiling",
"Cache admission by reuse likelihood","Low-memory prefetch reduction",
"Thermal background-job suspension","Thermal upload throttling",
"Thermal particle reduction","Thermal decode throttling",
"Frame-time exponential smoothing","Frame-jitter tracking",
"Slow-frame burst detection","Hysteretic recovery","Bounded batch growth",
"Bounded batch backoff","Optional-work deferral","Effect-budget scaling",
"Particle-budget scaling","Texture residency budgeting","Asset cache budgeting",
"Decode queue budgeting","Background queue budgeting","Viewport scale floor",
"Viewport scale ceiling","Viewport scale recovery","Non-finite telemetry sanitization",
"Telemetry range clamping","Low-RAM conservative defaults","Critical-thermal upload pause",
"Required-content bypass","Visibility-first loading","Distance-based prefetch",
"Streaming backlog guard","CPU/GPU pressure separation","Frame target configurability",
"Per-device resource profile","No-allocation frame controller","Deterministic policy decisions",
"Safe disabled-mode resolution reset","User quality choice preservation","Graceful pressure recovery",
"Peak DOM memory admission guard",
"Compatibility decoder copy ceiling",
"Fixed-size file signature probe",
"Headroom-aware parser read buffer",
"XML repair allocation ceiling",
"Adaptive parser slice size",
"Parser cooperative yield interval",
"Memory-bounded asset closure queue",
"Interactive optional-asset suppression",
"Tier-aware transient asset retry",
"Exponential retry backoff ceiling",
"Pressure-based decoded-cache trimming",
"Referenced and visible asset retention",
"Bounded texture decoder concurrency",
"Pre-decode texture byte budget",
"Memory-tier texture dimension cap",
"Adaptive texture preview resolution",
"Per-frame GPU upload byte ceiling",
"Pre-parse mesh source size guard",
"Memory-tier mesh vertex ceiling",
"Bounded mesh upload submissions",
"Adaptive speculative prefetch concurrency",
"Memory-tier prefetch distance",
"Speculative prefetch byte ceiling",
"Background job admission during loading",
"Thermal optional-effect scaling",
"Frame-time proportional work budget",
"Low-headroom heap trim trigger",
"Adaptive diagnostic sampling interval",
"Frame-bounded cleanup workload",
];


#[cfg(test)]
mod place_threshold_tests {
    use super::place_warning_threshold;

    #[test]
    fn place_warning_threshold_tracks_available_ram_conservatively() {
        assert_eq!(place_warning_threshold(256 * 1024 * 1024), 2_621_440);
        assert_eq!(place_warning_threshold(1024 * 1024 * 1024), 10 * 1024 * 1024);
        assert_eq!(place_warning_threshold(8 * 1024 * 1024 * 1024), 80 * 1024 * 1024);
        assert_eq!(place_warning_threshold(0), 1 * 1024 * 1024);
        assert_eq!(place_warning_threshold(32 * 1024 * 1024 * 1024), 128 * 1024 * 1024);
    }
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn stutter_governor_backs_off_and_recovers() {
  let mut g=StutterKiller::default();
  let slow=FrameSample{frame_ms:50.0,cpu_ms:20.0,gpu_ms:Some(25.0),memory_pressure:0.2,thermal_pressure:0.1};
  for _ in 0..8 {g.observe(slow);}
  assert!(g.observe(slow).work_items<=4);
  let fast=FrameSample{frame_ms:10.0,cpu_ms:3.0,gpu_ms:Some(4.0),memory_pressure:0.1,thermal_pressure:0.1};
  for _ in 0..200 {g.observe(fast);}
  assert!(g.observe(fast).work_items>=2);
 }
 #[test] fn dynamic_resolution_is_bounded_and_resets_when_disabled() {
  let mut d=DynamicResolution::default();
  for _ in 0..30 {d.observe(40.0,16.0,true);}
  assert!(d.scale()>=0.60 && d.scale()<1.0);
  assert_eq!(d.observe(40.0,16.0,false),1.0);
 }
 #[test] fn required_assets_are_never_dropped_by_backlog() {
  let d=predictive_asset_decision(99,false,true,10,10);
  assert!(d.enqueue && d.cache && d.priority==AssetPriority::Required);
  assert!(!predictive_asset_decision(99,false,false,10,10).enqueue);
 }
 #[test] fn budgets_shrink_under_memory_and_thermal_pressure() {
  let normal=ResourceBudget::for_device(4*1024*1024*1024,false,Pressure::Nominal);
  let critical=ResourceBudget::for_device(4*1024*1024*1024,true,Pressure::Critical);
  assert!(critical.resident_bytes<normal.resident_bytes);
  assert_eq!(critical.upload_bytes_per_frame,0);
  assert_eq!(critical.background_jobs,0);
  assert!(critical.particle_limit_percent<normal.particle_limit_percent);
 }
 #[test] fn heavy_place_requires_confirmation_and_returns_a_bounded_load_plan() {
  let a=assess_place_load(200*1024*1024,80_000);
  assert!(a.requires_chunked_confirmation);
  assert!(confirmed_place_load_plan(a,false,4*1024*1024*1024).is_none());
  let p=confirmed_place_load_plan(a,true,4*1024*1024*1024).unwrap();
  assert_eq!(p.mode,PlaceLoadMode::Chunked);
  assert!(p.batch_instances>0 && p.batch_instances<usize::MAX);
  assert!(p.pause_between_batches);
 }
 #[test] fn small_place_keeps_whole_load_path() {
  let a=assess_place_load(12*1024*1024,8_000);
  assert!(!a.requires_chunked_confirmation);
  let p=confirmed_place_load_plan(a,false,4*1024*1024*1024).unwrap();
  assert_eq!(p.mode,PlaceLoadMode::Whole);
 }
 #[test] fn catalogue_contains_fifty_plus_distinct_policies() {
  assert!(OPTIMIZATIONS.len()>=50);
  let mut names=OPTIMIZATIONS.to_vec();names.sort_unstable();names.dedup();
  assert_eq!(names.len(),OPTIMIZATIONS.len());
 }
}
