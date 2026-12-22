//! Keep plugin work, a running playtest, Team Create and MCP calls going on the
//! main thread when the window stops receiving redraws (another workspace,
//! minimized, covered). On macOS, App Nap can still delay event-loop wakeups
//! while the app is hidden.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::{Rc, Weak};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use eframe::{egui, App, CreationContext, EframeWinitApplication, NativeOptions, UserEvent};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::WindowId;

use crate::app::RustudioApp;

#[cfg(any(test, target_os = "android"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AndroidGraphicsPref {
    Automatic,
    OpenGl,
    Vulkan,
}

#[cfg(any(test, target_os = "android"))]
impl AndroidGraphicsPref {
    fn from_graphics_mode(mode: u32) -> Self {
        match mode {
            crate::studio_settings::GRAPHICS_MODE_OPENGL => Self::OpenGl,
            crate::studio_settings::GRAPHICS_MODE_VULKAN => Self::Vulkan,
            _ => Self::Automatic,
        }
    }

    fn prefers_gles(self) -> bool {
        matches!(self, Self::OpenGl)
    }
}

#[cfg(target_os = "android")]
pub(crate) fn android_graphics_startup_path() -> std::path::PathBuf {
    rustudio_core::paths::cache().join(format!(
        "graphics-{}-{}.state",
        std::env::consts::ARCH,
        env!("CARGO_PKG_VERSION"),
    ))
}

#[cfg(target_os = "android")]
pub(crate) fn clear_android_graphics_startup_marker() {
    let _ = std::fs::remove_file(android_graphics_startup_path());
}

// A native driver fault can terminate the process before wgpu returns an
// error to the normal Vulkan <-> GLES fallback. Remember an unfinished launch
// in the app cache, scoped to this ABI and version. If the fallback also fails,
// give the preferred backend another chance. A normal startup on the preferred
// backend leaves no marker.
#[cfg(any(test, target_os = "android"))]
struct GraphicsStartup {
    path: std::path::PathBuf,
    gles: bool,
    fell_back: bool,
}

#[cfg(any(test, target_os = "android"))]
impl GraphicsStartup {
    #[cfg(test)]
    fn begin(path: std::path::PathBuf) -> Self {
        Self::begin_with_pref(path, AndroidGraphicsPref::Automatic)
    }

    fn begin_with_pref(path: std::path::PathBuf, pref: AndroidGraphicsPref) -> Self {
        let previous = std::fs::read_to_string(&path).unwrap_or_default();
        let prev = previous.trim();
        let preferred_gles = pref.prefers_gles();
        let fell_back = if preferred_gles {
            matches!(prev, "starting-gles" | "vulkan-ok")
        } else {
            matches!(prev, "starting-vulkan" | "gles-ok")
        };
        let gles = if fell_back { !preferred_gles } else { preferred_gles };
        let state = if gles { "starting-gles" } else { "starting-vulkan" };
        let _ = std::fs::write(&path, state);
        log::info!(
            target: "rustudio::gpu",
            "Android graphics startup: {state} (pref: {pref:?}, fell_back: {fell_back}, previous: {prev})"
        );
        Self { path, gles, fell_back }
    }

    fn resuming(&self) {
        // Surface recreation can also crash inside a driver. Only arm this
        // marker when foregrounding, never for an ordinary background kill.
        let _ = std::fs::write(&self.path, if self.gles { "starting-gles" } else { "starting-vulkan" });
    }

    fn first_redraw(&self) {
        if self.fell_back {
            let ok = if self.gles { "gles-ok" } else { "vulkan-ok" };
            let _ = std::fs::write(&self.path, ok);
        } else {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// Both eframe and the deadline callback access the app on the event-loop thread.
struct SharedApp(Rc<RefCell<RustudioApp>>);

impl App for SharedApp {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        self.0.borrow_mut().raw_input_hook(ctx, raw);
    }

    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.0.borrow_mut().logic(ctx, frame);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.0.borrow_mut().ui(ui, frame);
    }

    fn on_exit(&mut self) {
        self.0.borrow_mut().on_exit();
    }
}

/// The running loop's proxy, for [`wake`].
static LOOP_PROXY: OnceLock<Mutex<EventLoopProxy<UserEvent>>> = OnceLock::new();

/// Asks for a repaint of `ctx`'s window from any thread, and wakes the event
/// loop even when egui holds the request back. egui forwards a request to the
/// loop only when it is sooner than the one already pending, and a window that
/// gets no redraws (hidden on Wayland) runs no pass to clear the pending one:
/// every request after the first would leave the loop asleep, so work queued
/// for the main thread (MCP calls) would wait until the window showed again.
pub fn wake(ctx: &egui::Context) {
    ctx.request_repaint();
    let Some(proxy) = LOOP_PROXY.get() else { return };
    let root = egui::ViewportId::ROOT;
    let event = UserEvent::RequestRepaint { viewport_id: root, when: Instant::now(), cumulative_pass_nr: ctx.cumulative_pass_nr_for(root) };
    if let Ok(proxy) = proxy.lock() {
        let _ = proxy.send_event(event);
    }
}

pub fn run(
    name: &str,
    mut options: NativeOptions,
    create: impl FnOnce(
        &CreationContext<'_>,
    ) -> Result<Box<RustudioApp>, Box<dyn std::error::Error + Send + Sync>>,
) -> eframe::Result {
    let mut builder = EventLoop::<UserEvent>::with_user_event();
    if let Some(hook) = options.event_loop_builder.take() {
        hook(&mut builder);
    }
    let event_loop = builder.build()?;
    let _ = LOOP_PROXY.set(Mutex::new(event_loop.create_proxy()));
    // Bind our Wayland `wl_data_device` synchronously BEFORE `eframe::create_native`
    // spawns `smithay-clipboard`, so we are always the primary `wl_data_device`
    // (`m_vDevices[0]` on Hyprland) for file drag-and-drop.
    {
        use eframe::egui_wgpu::wgpu::rwh::{HasDisplayHandle, RawDisplayHandle};
        if let Ok(dh) = event_loop.display_handle() {
            if let RawDisplayHandle::Wayland(w) = dh.as_raw() {
                // SAFETY: winit's event loop display stays alive for the lifetime of the process.
                unsafe { crate::wayland_dnd::init_wayland_display(w.display.as_ptr()) };
            }
        }
    }
    // Mailbox doesn't hold frames back to the refresh: pace them ourselves,
    // except on Wayland where egui-wgpu calls window.pre_present_notify() every
    // frame and winit holds RedrawRequested until the compositor's
    // wl_surface.frame callback. A plain timer on top of wl_surface.frame
    // drifts past vblank and drops frames to half rate; with the compositor's
    // presentation clock (present_pacing.rs) the loop instead starts one frame
    // a refresh at a phase locked to its vblanks (`vblank_slot`).
    let wayland = is_wayland(&event_loop);
    crate::present_pacing::install();
    let pace_refresh = !wayland
        && !cfg!(any(target_os = "ios", target_os = "android"))
        && options.wgpu_options.surface.present_mode == eframe::egui_wgpu::wgpu::PresentMode::Mailbox;
    let app_handle = RefCell::new(None);
    let egui_ctx = RefCell::new(None);
    let initialized = Cell::new(false);
    #[cfg(target_os = "android")]
    let graphics_startup = {
        use eframe::egui_wgpu::{wgpu::Backends, WgpuSetup};
        match &mut options.wgpu_options.wgpu_setup {
            WgpuSetup::CreateNew(setup)
                if matches!(setup.instance_descriptor.backends, Backends::VULKAN | Backends::GL)
                    && Backends::from_env().is_none() =>
            {
                let pref = AndroidGraphicsPref::from_graphics_mode(crate::studio_settings::graphics_mode());
                let startup = GraphicsStartup::begin_with_pref(android_graphics_startup_path(), pref);
                setup.instance_descriptor.backends = if startup.gles { Backends::GL } else { Backends::VULKAN };
                Some(startup)
            }
            _ => None,
        }
    };
    let eframe = eframe::create_native(
        name,
        options,
        Box::new(|cc| {
            let app = create(cc)?;
            initialized.set(true);
            *egui_ctx.borrow_mut() = Some(cc.egui_ctx.clone());
            let app = Rc::new(RefCell::new(*app));
            *app_handle.borrow_mut() = Some(Rc::downgrade(&app));
            Ok(Box::new(SharedApp(app)))
        }),
        &event_loop,
    );
    event_loop.run_app(&mut NativeLoop {
        eframe,
        #[cfg(target_os = "android")]
        graphics_startup,
        #[cfg(target_os = "android")]
        awaiting_surface: true,
        app_handle: &app_handle,
        egui_ctx: &egui_ctx,
        initialized: &initialized,
        root_window: None,
        wheel_received: None,
        last_wheel: None,
        wayland,
        pace_refresh,
        refresh_mhz: None,
        pace_next: None,
        idle_since: None,
        redraw_wanted: None,
        modifiers: ModifiersState::empty(),
        frame_start: None,
        redraw_ms: VecDeque::with_capacity(rustudio_core::mech::PRESENT_CHAIN_SAMPLES),
        deferred_redraw: None,
        suspended: false,
    })?;
    // create_native logs its initialization error before exiting the loop.
    // Preserve a failing exit status even though it only exposes winit's result.
    if !initialized.get() {
        return Err(eframe::Error::AppCreation(
            "eframe failed to initialize the editor".into(),
        ));
    }
    Ok(())
}

struct NativeLoop<'a> {
    eframe: EframeWinitApplication<'a>,
    #[cfg(target_os = "android")]
    graphics_startup: Option<GraphicsStartup>,
    #[cfg(target_os = "android")]
    awaiting_surface: bool,
    app_handle: &'a RefCell<Option<Weak<RefCell<RustudioApp>>>>,
    /// The editor's egui context (eframe's pass count: which repaint requests it keeps).
    egui_ctx: &'a RefCell<Option<egui::Context>>,
    /// True once `eframe` has run `resumed()` and created the app.
    initialized: &'a Cell<bool>,
    root_window: Option<WindowId>,
    wheel_received: Option<Instant>,
    last_wheel: Option<Instant>,
    /// True on Wayland, where `wl_surface.frame` already paces redraws to the
    /// display's refresh rate.
    wayland: bool,
    /// Mailbox presentation on platforms without compositor frame callbacks
    /// (X11, Windows, macOS): Display refresh mode paces redraws to the
    /// display's refresh rate, as Studio's own frame cap does, so the GPU
    /// never runs unbounded by default (FIFO did this pacing by blocking the
    /// main thread). Explicit Unlimited skips this cap.
    pace_refresh: bool,
    /// (when read, mHz): the fastest connected display, re-read every 2 s.
    refresh_mhz: Option<(Instant, u32)>,
    /// Phase-locked next redraw deadline for software frame pacing (explicit
    /// 60/30 FPS cap, or Mailbox on non-Wayland platforms).
    pace_next: Option<Instant>,
    /// When the loop last went idle (--bench sleep accounting).
    idle_since: Option<Instant>,
    /// The earliest root redraw asked of winit and not yet drawn (hidden-window
    /// detection: app.rs tick_between_frames).
    redraw_wanted: Option<Instant>,
    /// Current keyboard modifiers, used to detect raw OS paste shortcuts
    /// (`Ctrl+V` / `Cmd+V` / `Ctrl+Shift+V`) before `egui-winit` drops them
    /// when the clipboard holds only custom binary MIME data.
    modifiers: ModifiersState,
    /// True between `suspended()` and `resumed()`. On iOS, submitting Metal
    /// command buffers while backgrounded terminates the app immediately.
    suspended: bool,
    /// When the last root redraw began, and how long the recent ones took
    /// (UI, paint and present): Wayland's vblank-locked frame starts.
    frame_start: Option<Instant>,
    redraw_ms: VecDeque<f32>,
    /// A root redraw that came before its refresh's frame start (input,
    /// resize): drawn at that start instead.
    deferred_redraw: Option<WindowId>,
}

/// Whether an iOS `KeyEvent` represents the virtual/hardware Return key
/// delivered as a character or text string (`\n`, `\r`, `\r\n`, or Apple's
/// ETX `\u{3}`).
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
fn is_ios_return_key(logical_key: &Key, text: Option<&str>) -> bool {
    let is_return_str = |s: &str| matches!(s, "\n" | "\r" | "\r\n" | "\u{3}");
    let logical_return = matches!(logical_key, Key::Character(c) if is_return_str(c.as_str()));
    let text_return = text.is_some_and(is_return_str);
    logical_return || text_return
}

/// winit 0.30's iOS `WinitView::handle_insert_text` turns the software
/// keyboard's Return key into `Key::Character("\n")` with `text: Some("\n")`,
/// which `egui-winit` drops as a non-printable control character. Map `\n`, `\r`,
/// `\r\n`, and Apple's ETX (`\u{3}`) to `NamedKey::Enter` so Return submits
/// chat, modals, and newlines.
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
fn normalize_ios_key_event(mut event: WindowEvent) -> WindowEvent {
    if let WindowEvent::KeyboardInput { event: ref mut key_ev, .. } = event {
        if is_ios_return_key(&key_ev.logical_key, key_ev.text.as_deref()) {
            key_ev.logical_key = Key::Named(NamedKey::Enter);
            key_ev.physical_key = PhysicalKey::Code(KeyCode::Enter);
            key_ev.text = None;
        }
    }
    event
}

/// How long an asked-for redraw may stay undrawn before the window counts as hidden.
const HIDDEN_AFTER: Duration = Duration::from_millis(250);

/// When eframe asks winit for the redraw a repaint request schedules: at
/// `when`, or at once for a time already past. None when eframe drops the
/// request as outdated (a later pass has been drawn since `request_pass`).
/// A request sent as a pass began (egui's outstanding repaint) carries that
/// pass's start, before its `ui` ran, yet asks for the frame after it: the
/// time it reaches the loop, after that pass, is when the redraw is asked.
fn redraw_asked(when: Instant, now: Instant, request_pass: u64, current_pass: Option<u64>) -> Option<Instant> {
    let current = current_pass.unwrap_or(request_pass);
    (current == request_pass || current == request_pass + 1).then(|| when.max(now))
}

/// The earliest redraw asked for and not drawn since (`last_ui_frame`).
fn earliest_unserved(wanted: Option<Instant>, asked: Instant, last_ui_frame: Option<Instant>) -> Instant {
    match wanted {
        Some(w) if last_ui_frame.is_none_or(|l| l < w) => w.min(asked),
        _ => asked,
    }
}

/// A redraw asked for that hasn't come within [`HIDDEN_AFTER`]: the compositor
/// stopped drawing the window (Wayland sends hidden surfaces no frame callbacks).
fn stalled(wanted: Option<Instant>, last_ui_frame: Option<Instant>, now: Instant) -> bool {
    wanted.is_some_and(|w| now >= w + HIDDEN_AFTER && last_ui_frame.is_none_or(|l| l < w))
}

impl ApplicationHandler<UserEvent> for NativeLoop<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        #[cfg(target_os = "android")]
        if self.suspended {
            if let Some(startup) = &self.graphics_startup {
                startup.resuming();
                self.awaiting_surface = true;
            }
        }
        self.suspended = false;
        self.pace_next = None;
        self.refresh_mhz = None;
        self.idle_since = None;
        self.redraw_wanted = None;
        self.frame_start = None;
        self.deferred_redraw = None;
        #[cfg(any(target_os = "ios", target_os = "android"))]
        {
            rustudio_account::quick_login::set_app_suspended(false);
            rustudio_core::android_telemetry::reset_perf_window();
            rustudio_core::android_telemetry::push("lifecycle", "resumed");
            rustudio_core::thermal::on_resumed();
            #[cfg(target_os = "android")]
            rustudio_core::android_ffi::refresh_window_metrics();
        }
        self.eframe.resumed(event_loop);
        if let Some(app) = self.app_handle.borrow().as_ref().and_then(Weak::upgrade) {
            if let Ok(mut app) = app.try_borrow_mut() {
                app.on_resumed();
            }
        }
    }

    fn suspended(&mut self, event_loop: &ActiveEventLoop) {
        // Wait for any in-flight background 3D render submission before eframe
        // destroys the native window surface (prevents Android/iOS GPU races).
        rustudio_render::render_thread::wait();
        self.suspended = true;
        self.pace_next = None;
        self.root_window = None;
        self.wheel_received = None;
        self.last_wheel = None;
        self.redraw_wanted = None;
        self.frame_start = None;
        self.deferred_redraw = None;
        #[cfg(any(target_os = "ios", target_os = "android"))]
        {
            rustudio_account::quick_login::set_app_suspended(true);
            if let Some(app) = self.app_handle.borrow().as_ref().and_then(Weak::upgrade) {
                if let Ok(mut app) = app.try_borrow_mut() {
                    app.ed.app_suspended = true;
                    app.ed.app_suspended_at = Some(rustudio_core::time::Instant::now());
                    app.ed.autosave_on_suspend();
                }
            }
        }
        rustudio_core::rustudio_settings::flush();
        crate::plugin_host::widgets_ui::on_exit();
        #[cfg(any(target_os = "android", target_os = "ios"))]
        {
            // On Android always trim caches on suspend; on iOS only trim on
            // low-RAM devices (<= 3 GB, e.g. iPhone 8/X/XR) or when under OS
            // memory pressure so 4 GB+ iPhones keep instant resume without
            // re-uploading textures.
            let should_trim = cfg!(target_os = "android")
                || rustudio_core::platform::ios_is_low_ram()
                || rustudio_core::platform::low_memory();
            if should_trim {
                if let Some(app) = self.app_handle.borrow().as_ref().and_then(Weak::upgrade) {
                    if let Ok(mut app) = app.try_borrow_mut() {
                        app.ed.game.assets.trim_memory();
                        app.ed.game.textures.evict_all_loose();
                    }
                }
                rustudio_core::assets::clear_mesh_triangles_cache();
                rustudio_core::mesh_bvh::clear_cache();
                rustudio_physics::physics::clear_caches();
                rustudio_engine::gui::clear_measured_cache();
                rustudio_engine::bytecode_cache::clear_memory();
                rustudio_core::core_scripts::clear_cache();
                rustudio_engine::runtime::domains::media::clear_pcm_cache();
                rustudio_core::heap::trim();
            }
        }
        #[cfg(any(target_os = "ios", target_os = "android"))]
        {
            rustudio_core::thermal::on_suspended();
            rustudio_core::android_telemetry::push("lifecycle", "suspended");
            rustudio_core::android_telemetry::flush_now();
        }
        self.eframe.suspended(event_loop);
    }

    fn exiting(&mut self, event_loop: &ActiveEventLoop) {
        self.eframe.exiting(event_loop);
    }

    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        // --bench: how long the loop slept, and how much of that was a
        // deadline it set itself (the frame limit) rather than events.
        if let Some(at) = self.idle_since.take() {
            let ms = at.elapsed().as_secs_f64() * 1000.0;
            rustudio_core::bench::add(
                if matches!(cause, StartCause::ResumeTimeReached { .. }) { "loop_sleep_deadline" } else { "loop_sleep_events" },
                ms,
                1,
            );
        }
        self.eframe.new_events(event_loop, cause);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        #[cfg(target_os = "ios")]
        let event = normalize_ios_key_event(event);
        match &event {
            WindowEvent::ModifiersChanged(m) => self.modifiers = m.state(),
            WindowEvent::Focused(true) => crate::os_clipboard::invalidate_probe_cache(),
            WindowEvent::KeyboardInput { event: key_ev, is_synthetic, .. }
                if !is_synthetic && key_ev.state == ElementState::Pressed =>
            {
                let command = if cfg!(any(target_os = "macos", target_os = "ios")) {
                    self.modifiers.super_key()
                } else {
                    self.modifiers.control_key()
                };
                let is_v = matches!(&key_ev.logical_key, Key::Character(c) if c.eq_ignore_ascii_case("v"))
                    || matches!(key_ev.physical_key, PhysicalKey::Code(KeyCode::KeyV));
                let is_paste = matches!(key_ev.logical_key, Key::Named(NamedKey::Paste))
                    || (command && !self.modifiers.alt_key() && is_v)
                    || (cfg!(target_os = "windows")
                        && self.modifiers.shift_key()
                        && matches!(key_ev.logical_key, Key::Named(NamedKey::Insert)));
                if is_paste {
                    crate::os_clipboard::note_paste_key(self.modifiers.shift_key());
                }
            }
            _ => {}
        }
        let redraw = matches!(event, WindowEvent::RedrawRequested);
        if !should_forward_window_event(
            self.initialized.get(),
            cfg!(any(target_os = "ios", target_os = "android")) && self.suspended,
            redraw,
        ) {
            #[cfg(target_os = "android")]
            if !self.initialized.get() {
                log::info!(
                    target: "rustudio::android",
                    "Ignoring pre-resumed WindowEvent before eframe initialization: {event:?}"
                );
            }
            return;
        }
        #[cfg(any(target_os = "android", target_os = "ios"))]
        if let Some(active) = android_hardware_mouse_signal(
            &event,
            crate::virtual_mouse::is_physical_mouse_active(),
            {
                #[cfg(target_os = "android")]
                {
                    winit::platform::android::last_motion_is_mouse()
                }
                #[cfg(target_os = "ios")]
                {
                    matches!(&event, WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. })
                }
            },
        ) {
            crate::virtual_mouse::on_hardware_mouse_detected(active);
        }
        if redraw && self.root_window.is_none() {
            self.root_window = Some(id);
        }
        let root = self.root_window == Some(id);
        // A redraw before this refresh's frame start (input, resize: paced
        // repaints already ask for it then) waits for that start, so one
        // frame begins each refresh.
        if root && redraw && self.vblank_slot(event_loop).is_some_and(|slot| slot > Instant::now() + slot_early()) {
            self.deferred_redraw = Some(id);
            return;
        }
        let wheel = root && matches!(event, WindowEvent::MouseWheel { .. });
        let trace_wheel = wheel && wheel_trace_enabled();
        let received = wheel.then(Instant::now);
        if trace_wheel {
            self.wheel_received = received;
        }
        // Wayland can defer request_redraw until a compositor callback.
        // Submit isolated wheel input now. Frequent wheel events use winit's
        // normal coalescing, and Play retains its simulation cadence.
        let idle_wheel = cfg!(target_os = "linux") && received.is_some_and(|now| {
            let isolated = self.last_wheel.replace(now).is_none_or(|last| now - last >= Duration::from_millis(60));
            isolated && self.app_handle.borrow().as_ref().and_then(Weak::upgrade).is_some_and(|app| {
                !app.borrow().ed.game.is_playing()
            })
        });
        if root && redraw {
            self.pace_next = self
                .pace_period(event_loop)
                .map(|period| next_paced_deadline(self.pace_next, Instant::now(), period));
            // The display frame starts with the redraw (UI, paint, present);
            // app.rs leaves the boundary to this loop when it runs.
            NATIVE_FRAMES.store(true, std::sync::atomic::Ordering::Relaxed);
            rustudio_core::profiler::frame(rustudio_core::profiler::FrameKind::Render);
        }
        let _redraw = rustudio_core::bench::scope(if redraw { "native_redraw" } else { "loop_window_event" });
        let started = (root && redraw).then(|| {
            crate::present_trace::redraw_begin();
            Instant::now()
        });
        self.eframe.window_event(event_loop, id, event);
        if let Some(started) = started {
            crate::present_trace::redraw_end();
            self.redrawn(started);
        }
        #[cfg(target_os = "android")]
        if root && redraw && self.awaiting_surface && !event_loop.exiting()
            && self.app_handle.borrow().as_ref().and_then(Weak::upgrade).is_some()
        {
            self.awaiting_surface = false;
            if let Some(startup) = &self.graphics_startup {
                startup.first_redraw();
            }
        }
        if idle_wheel && !event_loop.exiting() {
            self.eframe.window_event(event_loop, id, WindowEvent::RedrawRequested);
        }
        if root && (redraw || idle_wheel) {
            if let Some(received) = self.wheel_received.take() {
                eprintln!("[wheel] window event to present return {:.2} ms (immediate {idle_wheel})",
                    received.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    fn device_event(&mut self, event_loop: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        let _s = rustudio_core::bench::scope("loop_device_event");
        self.eframe.device_event(event_loop, id, event);
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, mut event: UserEvent) {
        let _s = rustudio_core::bench::scope("loop_user_event");
        #[allow(irrefutable_let_patterns)]
        if cfg!(any(target_os = "ios", target_os = "android"))
            && self.suspended
            && matches!(event, UserEvent::RequestRepaint { .. })
        {
            return;
        }
        // Schedule requested frames without sleeping in the UI thread. Winit
        // window input and resize can still trigger an immediate redraw.
        #[allow(irrefutable_let_patterns)]
        if let UserEvent::RequestRepaint { viewport_id, when, .. } = &mut event {
            if *viewport_id == egui::ViewportId::ROOT {
                if let Some(period) = self.pace_period(event_loop) {
                    let now = Instant::now();
                    let floor = self
                        .pace_next
                        .map(|due| due.min(now + period))
                        .or_else(|| self.last_ui_frame().map(|last| last + period));
                    if let Some(floor) = floor {
                        *when = (*when).max(floor);
                    }
                }
                if let Some(slot) = self.vblank_slot(event_loop) {
                    *when = (*when).max(slot);
                }
            }
        }
        #[allow(irrefutable_let_patterns)]
        if let UserEvent::RequestRepaint { viewport_id, when, cumulative_pass_nr } = &event {
            if *viewport_id == egui::ViewportId::ROOT {
                let current = self.egui_ctx.borrow().as_ref().map(|c| c.cumulative_pass_nr_for(*viewport_id));
                if let Some(asked) = redraw_asked(*when, Instant::now(), *cumulative_pass_nr, current) {
                    self.redraw_wanted = Some(earliest_unserved(self.redraw_wanted, asked, self.last_ui_frame()));
                }
            }
        }
        self.eframe.user_event(event_loop, event);
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if cfg!(any(target_os = "ios", target_os = "android")) && self.suspended {
            // While Android is backgrounded (ANativeWindow surface destroyed),
            // never call eframe/wgpu redraws, but keep CPU-only Team Create,
            // Playtest, and plugin ticks alive at a gentle cadence while our
            // foreground KeepAliveService holds the process out of the freezer.
            #[cfg(target_os = "android")]
            if let Some(app) = self.app_handle.borrow().as_ref().and_then(Weak::upgrade) {
                if let Ok(mut app) = app.try_borrow_mut() {
                    let now = Instant::now();
                    if let Some(deadline) = app.tick_between_frames(now, true) {
                        let min_floor = if app.ed.mcp.has_urgent_work() {
                            Duration::from_millis(25)
                        } else {
                            Duration::from_millis(100)
                        };
                        event_loop.set_control_flow(ControlFlow::WaitUntil(deadline.max(now + min_floor)));
                        return;
                    }
                }
            }
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        let s = rustudio_core::bench::scope("loop_about_to_wait");
        self.eframe.about_to_wait(event_loop);
        if event_loop.exiting() {
            return;
        }
        drop(s);
        // A root redraw deferred to its frame start: drawn once that comes.
        if let Some(id) = self.deferred_redraw {
            match self.vblank_slot(event_loop) {
                Some(slot) if slot > Instant::now() + slot_early() => {
                    event_loop.set_control_flow(with_plugin_deadline(event_loop.control_flow(), slot));
                }
                _ => {
                    self.deferred_redraw = None;
                    self.window_event(event_loop, id, WindowEvent::RedrawRequested);
                    if event_loop.exiting() {
                        return;
                    }
                }
            }
        }
        self.idle_since = Some(Instant::now());
        let _s = rustudio_core::bench::scope("loop_plugins_idle");
        // A redraw dispatched in this iteration has already ticked plugins.
        // If the compositor paused redraws, work from the deadline directly.
        let Some(app) = self.app_handle.borrow().as_ref().and_then(Weak::upgrade) else {
            return;
        };
        let now = Instant::now();
        // A redraw asked for that hasn't come: the compositor stopped
        // drawing the window (Wayland sends hidden surfaces no frame callbacks).
        let hidden = stalled(self.redraw_wanted, app.borrow().last_ui_frame, now);
        let deadline = app.borrow_mut().tick_between_frames(now, hidden);
        // (checks again once the stall is long enough to count as hidden)
        let deadline = match self.redraw_wanted.filter(|_| !hidden) {
            Some(w) if app.borrow().last_ui_frame.is_none_or(|l| l < w) => {
                Some(deadline.map_or(w + HIDDEN_AFTER, |d| d.min(w + HIDDEN_AFTER)))
            }
            _ => deadline,
        };
        if let Some(deadline) = deadline {
            event_loop.set_control_flow(with_plugin_deadline(event_loop.control_flow(), deadline));
        }
    }
}

impl NativeLoop<'_> {
    fn pace_period(&mut self, event_loop: &ActiveEventLoop) -> Option<Duration> {
        let limit = rustudio_core::rustudio_settings::fps_limit_mode();
        let unlimited = matches!(limit, rustudio_core::rustudio_settings::FpsLimit::Unlimited);
        let cap_mhz = match limit {
            rustudio_core::rustudio_settings::FpsLimit::Cap(f) => (f * 1000.0).round() as u32,
            _ => 0,
        };
        let (unlimited, cap_mhz) =
            apply_thermal_fps_cap(unlimited, cap_mhz, rustudio_core::thermal::fps_cap());
        let mailbox = eframe::egui_wgpu::winit::root_surface_uses_mailbox();
        let refresh = if self.wayland {
            crate::present_pacing::refresh_mhz().unwrap_or_else(|| self.refresh_mhz(event_loop))
        } else {
            0
        };
        if self.wayland {
            crate::present_pacing::set_bypass_frame_callback(
                wayland_bypass_frame_callback(self.wayland, mailbox, unlimited, cap_mhz, refresh),
            );
        }
        let mhz = if unlimited {
            return None;
        } else if cap_mhz > 0 {
            effective_cap_mhz(self.wayland, mailbox, cap_mhz, refresh)?
        } else if self.pace_refresh && mailbox {
            self.refresh_mhz(event_loop)
        } else {
            return None;
        };
        Some(frame_period(mhz))
    }

    fn refresh_mhz(&mut self, event_loop: &ActiveEventLoop) -> u32 {
        if let Some((at, mhz)) = self.refresh_mhz {
            if at.elapsed() < Duration::from_secs(2) {
                return mhz;
            }
        }
        let mhz = refresh_cap_mhz(event_loop.available_monitors().filter_map(|m| m.refresh_rate_millihertz()));
        self.refresh_mhz = Some((Instant::now(), mhz));
        mhz
    }

    fn last_ui_frame(&self) -> Option<Instant> {
        self.app_handle.borrow().as_ref().and_then(Weak::upgrade).and_then(|app| app.borrow().last_ui_frame)
    }

    /// Wayland, with the compositor's presentation clock and Display refresh
    /// pacing (not Unlimited or an active software cap): when the next root
    /// frame begins (maybe already past). One begins each refresh, timed by
    /// the recent redraws so it is ready mid-refresh (see present_pacing.rs).
    /// None elsewhere.
    fn vblank_slot(&mut self, event_loop: &ActiveEventLoop) -> Option<Instant> {
        if !self.wayland || self.pace_period(event_loop).is_some() || crate::present_pacing::bypass_frame_callback() {
            return None;
        }
        let (vblank, period) = crate::present_pacing::vblank()?;
        let redraw_ms = quantile(&self.redraw_ms, rustudio_core::mech::PRESENT_CHAIN_QUANTILE)?;
        let chain = Duration::from_secs_f32((redraw_ms + rustudio_core::mech::PRESENT_GPU_MARGIN_MS) / 1000.0);
        next_frame_start(vblank, period, chain, self.frame_start?, rustudio_core::mech::PRESENT_READY_PHASE)
    }

    /// A root redraw that began at `started` has returned.
    fn redrawn(&mut self, started: Instant) {
        self.frame_start = Some(started);
        self.deferred_redraw = None;
        if self.redraw_ms.len() >= rustudio_core::mech::PRESENT_CHAIN_SAMPLES {
            self.redraw_ms.pop_front();
        }
        self.redraw_ms.push_back(started.elapsed().as_secs_f32() * 1000.0);
    }
}

fn is_wayland(event_loop: &EventLoop<UserEvent>) -> bool {
    #[cfg(target_os = "linux")]
    {
        use winit::platform::wayland::EventLoopExtWayland;
        event_loop.is_wayland()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = event_loop;
        false
    }
}

/// Whether Wayland should bypass `wl_surface.frame` vblank throttling because
/// the user selected Unlimited or an explicit FPS cap strictly above the
/// display's refresh rate (+1 Hz tolerance) on a Mailbox surface.
fn wayland_bypass_frame_callback(
    wayland: bool,
    mailbox: bool,
    unlimited: bool,
    cap_mhz: u32,
    refresh_mhz: u32,
) -> bool {
    wayland
        && mailbox
        && (unlimited || (cap_mhz > 0 && (refresh_mhz == 0 || cap_mhz > refresh_mhz.saturating_add(1_000))))
}

/// On Wayland, `wl_surface.frame` (and `vblank_slot`) already pace frames to
/// the display's refresh rate. Skip the redundant software timer when:
/// - the explicit cap matches the refresh rate within 1 Hz (e.g. 144 FPS on a
///   143.912 Hz panel), so it cannot beat against vblank and halve FPS; or
/// - the surface is not Mailbox (e.g. FIFO vsync) and the cap is at or above
///   the refresh rate.
/// On a Mailbox surface, an explicit cap strictly above the refresh rate (e.g.
/// 240 or 360 FPS on a 144 Hz panel) keeps the software timer and bypasses
/// Wayland's `wl_surface.frame` throttle so it actually runs above refresh.
fn effective_cap_mhz(wayland: bool, mailbox: bool, cap_mhz: u32, refresh_mhz: u32) -> Option<u32> {
    if wayland && refresh_mhz > 0 {
        if mailbox {
            if cap_mhz.abs_diff(refresh_mhz) <= 1_000 {
                return None;
            }
        } else if cap_mhz.saturating_add(1_000) >= refresh_mhz {
            return None;
        }
    }
    Some(cap_mhz)
}

/// Applies an active thermal FPS ceiling (only set under `Severe`/`Critical`
/// thermal pressure on Android) on top of the user's FPS limit mode.
fn apply_thermal_fps_cap(
    unlimited: bool,
    cap_mhz: u32,
    thermal_fps_cap: Option<f32>,
) -> (bool, u32) {
    let Some(fps) = thermal_fps_cap.filter(|f| f.is_finite() && *f >= 15.0) else {
        return (unlimited, cap_mhz);
    };
    let thermal_mhz = (fps * 1000.0).round() as u32;
    let effective = if cap_mhz > 0 {
        cap_mhz.min(thermal_mhz)
    } else {
        thermal_mhz
    };
    (false, effective)
}

/// The redraw cap for mailbox presentation on non-Wayland platforms: the
/// fastest display's refresh rate in millihertz (a window can move to it),
/// 60 Hz when none reports one.
fn refresh_cap_mhz(millihertz: impl Iterator<Item = u32>) -> u32 {
    millihertz.filter(|m| *m >= 24_000).max().unwrap_or(60_000)
}

fn frame_period(millihertz: u32) -> Duration {
    Duration::from_nanos(1_000_000_000_000u64 / u64::from(millihertz.max(1)))
}

/// Phase-locked frame deadline so timer wakeup slack doesn't accumulate across
/// frames, while re-anchoring after an idle gap, early input redraw, or overrun
/// so no catch-up burst runs.
fn next_paced_deadline(prev: Option<Instant>, now: Instant, period: Duration) -> Instant {
    match prev {
        Some(due) if now >= due && now.saturating_duration_since(due) < period => due + period,
        _ => now + period,
    }
}

/// The start of the frame after one that began at `last`, paced to a display
/// whose vblanks fall on `vblank` + k × `period`: a frame taking `chain`
/// (CPU, then GPU) starts so it is ready `ready_phase` of a refresh after a
/// vblank, at the first such time half a refresh or more after `last` (one
/// a refresh; a late frame starts at once). When a frame takes a refresh or
/// longer there is no such time: the next starts a refresh after `last`
/// (at once after a longer one), never two in one refresh.
fn next_frame_start(vblank: Instant, period: Duration, chain: Duration, last: Instant, ready_phase: f32) -> Option<Instant> {
    if period.is_zero() {
        return None;
    }
    if chain >= period {
        return Some(last + period);
    }
    let p = period.as_secs_f64();
    let offset = (p * f64::from(ready_phase) - chain.as_secs_f64()).rem_euclid(p);
    let since = |t: Instant| match t.checked_duration_since(vblank) {
        Some(d) => d.as_secs_f64(),
        None => -vblank.duration_since(t).as_secs_f64(),
    };
    let at = offset + ((since(last) + p / 2.0 - offset) / p).ceil() * p;
    if at >= 0.0 {
        Some(vblank + Duration::from_secs_f64(at))
    } else {
        vblank.checked_sub(Duration::from_secs_f64(-at))
    }
}

/// How early a paced redraw may run before its frame start.
fn slot_early() -> Duration {
    Duration::from_secs_f32(rustudio_core::mech::PRESENT_SLOT_EARLY_MS / 1000.0)
}

fn quantile(samples: &VecDeque<f32>, q: f32) -> Option<f32> {
    let mut sorted: Vec<f32> = samples.iter().copied().collect();
    sorted.sort_by(f32::total_cmp);
    let last = sorted.len().checked_sub(1)?;
    Some(sorted[((last as f32 * q).round() as usize).min(last)])
}

fn wheel_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RUSTUDIO_INPUT_TRACE").is_some())
}

/// Whether `NativeLoop::window_event` should forward an event to `eframe`.
///
/// On Android, `winit` can emit `WindowEvent::Focused` or `ScaleFactorChanged`
/// from `NativeActivity` before `MainEvent::InitWindow` delivers `Event::Resumed`.
/// `eframe`'s `WgpuWinitApp::window_event` treats `self.running.is_none()` as
/// shutdown and returns `Ok(EventResult::Exit)`, terminating the event loop
/// without logging an error before the editor ever initializes.
fn should_forward_window_event(initialized: bool, mobile_suspended: bool, redraw: bool) -> bool {
    initialized && !(mobile_suspended && redraw)
}

/// On Android `NativeActivity`, hardware mouse `MotionEvent`s are consumed
/// directly by `AInputQueue` inside `winit` and never reach Java
/// `Activity.dispatchTouchEvent` / `dispatchGenericMotionEvent`, so the JNI
/// `nativeHardwareMouseDetected` hook never sees uncaptured mouse events (e.g.
/// Samsung DeX or USB/Bluetooth mice). Android also forwards scroll and
/// button events from other sources, so check the motion source before
/// enabling mouse mode. Focus loss can synthesize releases.
#[cfg(any(test, target_os = "android", target_os = "ios"))]
fn android_hardware_mouse_signal(
    event: &WindowEvent,
    physical_mouse_active: bool,
    last_motion_is_mouse: bool,
) -> Option<bool> {
    match event {
        WindowEvent::MouseInput { state: winit::event::ElementState::Pressed, .. }
        | WindowEvent::MouseWheel { .. } if last_motion_is_mouse => Some(true),
        WindowEvent::CursorMoved { .. } if last_motion_is_mouse && !physical_mouse_active => {
            Some(true)
        }
        WindowEvent::Touch(touch)
            if physical_mouse_active && touch.phase == winit::event::TouchPhase::Started =>
        {
            Some(false)
        }
        _ => None,
    }
}

fn with_plugin_deadline(flow: ControlFlow, deadline: Instant) -> ControlFlow {
    match flow {
        ControlFlow::Wait => ControlFlow::WaitUntil(deadline),
        ControlFlow::WaitUntil(repaint) => ControlFlow::WaitUntil(deadline.min(repaint)),
        ControlFlow::Poll => ControlFlow::Poll,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_resumed_window_events_are_not_forwarded_to_eframe() {
        assert!(!should_forward_window_event(false, false, false));
        assert!(!should_forward_window_event(false, false, true));
        assert!(!should_forward_window_event(false, true, false));
        assert!(should_forward_window_event(true, false, false));
        assert!(should_forward_window_event(true, false, true));
        assert!(should_forward_window_event(true, true, false));
        assert!(!should_forward_window_event(true, true, true));
    }

    #[test]
    fn android_recovers_from_interrupted_graphics_startup() {
        let path = std::env::temp_dir().join(format!("rustudio-graphics-{}.state", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let launch = || GraphicsStartup::begin(path.clone());
        let normal = launch();
        assert!(!normal.gles);
        normal.first_redraw();
        assert!(!path.exists());

        normal.resuming(); // Driver dies before the first frame after resume.
        let recovered = launch();
        assert!(recovered.gles);
        recovered.first_redraw();
        recovered.resuming();
        let normal = launch();
        assert!(!normal.gles);
        normal.first_redraw();
        assert!(!launch().gles); // Terminated before the first redraw.
        let retry = launch();
        assert!(retry.gles);
        retry.first_redraw();
        assert!(launch().gles); // Keep working GLES until it too is interrupted.
        let retry = launch();
        assert!(!retry.gles);
        retry.first_redraw();
        assert!(!path.exists());
    }

    #[test]
    fn android_opengl_pref_falls_back_to_vulkan_and_recovers() {
        use crate::studio_settings::{
            GRAPHICS_MODE_AUTOMATIC, GRAPHICS_MODE_DIRECT3D11, GRAPHICS_MODE_METAL,
            GRAPHICS_MODE_NO_GRAPHICS, GRAPHICS_MODE_OPENGL, GRAPHICS_MODE_VULKAN,
        };
        assert_eq!(AndroidGraphicsPref::from_graphics_mode(GRAPHICS_MODE_OPENGL), AndroidGraphicsPref::OpenGl);
        assert_eq!(AndroidGraphicsPref::from_graphics_mode(GRAPHICS_MODE_VULKAN), AndroidGraphicsPref::Vulkan);
        assert_eq!(AndroidGraphicsPref::from_graphics_mode(GRAPHICS_MODE_AUTOMATIC), AndroidGraphicsPref::Automatic);
        assert_eq!(AndroidGraphicsPref::from_graphics_mode(GRAPHICS_MODE_DIRECT3D11), AndroidGraphicsPref::Automatic);
        assert_eq!(AndroidGraphicsPref::from_graphics_mode(GRAPHICS_MODE_METAL), AndroidGraphicsPref::Automatic);
        assert_eq!(AndroidGraphicsPref::from_graphics_mode(GRAPHICS_MODE_NO_GRAPHICS), AndroidGraphicsPref::Automatic);

        let path = std::env::temp_dir().join(format!("rustudio-graphics-gl-{}.state", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let launch = |pref| GraphicsStartup::begin_with_pref(path.clone(), pref);

        // Normal OpenGL launch leaves no marker after first redraw.
        let normal = launch(AndroidGraphicsPref::OpenGl);
        assert!(normal.gles);
        assert!(!normal.fell_back);
        normal.first_redraw();
        assert!(!path.exists());

        // Switching back to Automatic immediately starts on Vulkan.
        let auto = launch(AndroidGraphicsPref::Automatic);
        assert!(!auto.gles);
        auto.first_redraw();
        assert!(!path.exists());

        // Interrupted OpenGL startup falls back to Vulkan and sticks on Vulkan once healthy.
        let crashed_gl = launch(AndroidGraphicsPref::OpenGl);
        assert!(crashed_gl.gles);
        let fallback_vk = launch(AndroidGraphicsPref::OpenGl);
        assert!(!fallback_vk.gles);
        assert!(fallback_vk.fell_back);
        fallback_vk.first_redraw();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "vulkan-ok");

        let sticky_vk = launch(AndroidGraphicsPref::OpenGl);
        assert!(!sticky_vk.gles);
        assert!(sticky_vk.fell_back);
        sticky_vk.first_redraw();

        // If the Vulkan fallback also dies during resume, retry OpenGL cleanly.
        sticky_vk.resuming();
        let retry_gl = launch(AndroidGraphicsPref::OpenGl);
        assert!(retry_gl.gles);
        assert!(!retry_gl.fell_back);
        retry_gl.first_redraw();
        assert!(!path.exists());

        // Explicit Vulkan pref recovers to GLES just like Automatic.
        let crashed_vk = launch(AndroidGraphicsPref::Vulkan);
        assert!(!crashed_vk.gles);
        let fallback_gl = launch(AndroidGraphicsPref::Vulkan);
        assert!(fallback_gl.gles);
        assert!(fallback_gl.fell_back);
        fallback_gl.first_redraw();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "gles-ok");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn wayland_fps_cap_honors_above_refresh_on_mailbox_and_avoids_vblank_beat() {
        // Matching refresh (within 1 Hz): skip redundant software timer so it
        // cannot beat against vblank and halve FPS.
        assert_eq!(effective_cap_mhz(true, true, 144_000, 143_912), None);
        assert_eq!(effective_cap_mhz(true, true, 144_000, 144_001), None);
        assert!(!wayland_bypass_frame_callback(true, true, false, 144_000, 143_912));
        assert!(!wayland_bypass_frame_callback(true, true, false, 144_000, 144_001));

        // Explicitly above refresh on Mailbox: honor the requested cap and
        // bypass Wayland's wl_surface.frame vblank throttling.
        assert_eq!(effective_cap_mhz(true, true, 240_000, 143_912), Some(240_000));
        assert_eq!(effective_cap_mhz(true, true, 360_000, 143_912), Some(360_000));
        assert!(wayland_bypass_frame_callback(true, true, false, 240_000, 143_912));
        assert!(wayland_bypass_frame_callback(true, true, false, 360_000, 143_912));
        assert!(wayland_bypass_frame_callback(true, true, false, 360_000, 0));

        // Explicit Unlimited on Mailbox: bypass Wayland's wl_surface.frame throttle.
        assert!(wayland_bypass_frame_callback(true, true, true, 0, 143_912));
        assert!(wayland_bypass_frame_callback(true, true, true, 0, 0));

        // FIFO vsync cannot exceed display refresh: skip redundant software timer
        // and never bypass frame callbacks.
        assert_eq!(effective_cap_mhz(true, false, 360_000, 143_912), None);
        assert!(!wayland_bypass_frame_callback(true, false, false, 360_000, 143_912));
        assert!(!wayland_bypass_frame_callback(true, false, true, 0, 143_912));

        // Display refresh (default: unlimited=false, cap=0) and caps below refresh
        // keep normal Wayland pacing.
        assert!(!wayland_bypass_frame_callback(true, true, false, 0, 143_912));
        assert_eq!(effective_cap_mhz(true, true, 60_000, 143_912), Some(60_000));
        assert!(!wayland_bypass_frame_callback(true, true, false, 60_000, 143_912));

        // Non-Wayland always uses the explicit cap directly.
        assert_eq!(effective_cap_mhz(false, true, 144_000, 143_912), Some(144_000));
        assert!(!wayland_bypass_frame_callback(false, true, false, 360_000, 143_912));
        assert!(!wayland_bypass_frame_callback(false, true, true, 0, 143_912));
    }

    #[test]
    fn a_repaint_sent_as_the_last_pass_began_still_wants_the_next_frame() {
        // While egui keeps repainting, its request for the next frame is sent as
        // pass 7 begins (`when` = that start), before the pass's ui runs; the loop
        // reads it once the pass is drawn. A window that then gets no redraw must
        // count as hidden, or Play, Team Create and MCP calls stop with it.
        let ms = Duration::from_millis;
        let begin = Instant::now();
        let ui = begin + ms(1);
        let read = begin + ms(20);
        let asked = redraw_asked(begin, read, 7, Some(8)).unwrap();
        let wanted = Some(earliest_unserved(Some(begin - ms(16)), asked, Some(ui)));
        assert!(!stalled(wanted, Some(ui), read + ms(100)));
        assert!(stalled(wanted, Some(ui), read + HIDDEN_AFTER));
        // a frame drawn after it serves it
        assert!(!stalled(wanted, Some(read + ms(5)), read + HIDDEN_AFTER));
    }

    #[test]
    fn outdated_repaints_ask_for_nothing_and_future_ones_keep_their_time() {
        let now = Instant::now();
        let later = now + Duration::from_millis(500);
        // eframe drops a request whose pass has been followed by another drawn one
        assert_eq!(redraw_asked(now, now, 3, Some(5)), None);
        assert_eq!(redraw_asked(later, now, 5, Some(5)), Some(later));
        assert_eq!(redraw_asked(now - Duration::from_millis(5), now, 5, None), Some(now));
    }

    #[test]
    fn the_earliest_unserved_redraw_is_kept() {
        let ms = Duration::from_millis;
        let t = Instant::now();
        assert_eq!(earliest_unserved(Some(t), t + ms(50), Some(t - ms(1))), t);
        assert_eq!(earliest_unserved(Some(t), t + ms(50), Some(t + ms(10))), t + ms(50));
        assert_eq!(earliest_unserved(None, t, None), t);
    }

    #[test]
    fn mailbox_redraws_are_capped_at_the_fastest_display() {
        assert_eq!(refresh_cap_mhz([59_951, 143_998].into_iter()), 143_998);
        assert_eq!(refresh_cap_mhz(std::iter::empty()), 60_000);
        assert_eq!(refresh_cap_mhz([0].into_iter()), 60_000);
        assert_eq!(frame_period(144_000), Duration::from_nanos(6_944_444));
        assert_eq!(frame_period(143_912), Duration::from_nanos(6_948_690));
    }

    #[test]
    fn paced_deadline_keeps_grid_without_catchup_burst() {
        let t0 = Instant::now();
        let period = frame_period(144_000);
        let d1 = next_paced_deadline(None, t0, period);
        assert_eq!(d1, t0 + period);
        // Slightly late wakeup stays on the grid instead of drifting forward.
        let d2 = next_paced_deadline(Some(d1), d1 + Duration::from_micros(300), period);
        assert_eq!(d2, t0 + period * 2);
        // Idle gap (> 1 period late) re-anchors instead of bursting.
        let after_idle = d2 + period * 3;
        assert_eq!(next_paced_deadline(Some(d2), after_idle, period), after_idle + period);
        // Early input-driven redraw re-anchors forward from now.
        let early = d2 - Duration::from_millis(2);
        assert_eq!(next_paced_deadline(Some(d2), early, period), early + period);
    }

    #[test]
    fn plugin_deadline_wakes_a_sleeping_event_loop_without_delaying_redraws() {
        let now = Instant::now();
        let deadline = now + Duration::from_millis(100);
        let later = deadline + Duration::from_millis(1);
        assert_eq!(
            with_plugin_deadline(ControlFlow::Wait, deadline),
            ControlFlow::WaitUntil(deadline)
        );
        assert_eq!(
            with_plugin_deadline(ControlFlow::WaitUntil(later), deadline),
            ControlFlow::WaitUntil(deadline)
        );
        assert_eq!(
            with_plugin_deadline(ControlFlow::WaitUntil(now), deadline),
            ControlFlow::WaitUntil(now)
        );
        assert_eq!(
            with_plugin_deadline(ControlFlow::Poll, deadline),
            ControlFlow::Poll
        );
    }

    #[test]
    fn paced_frames_start_once_a_refresh_ready_mid_refresh() {
        let ms = |m: f64| Duration::from_secs_f64(m / 1000.0);
        let vblank = Instant::now() + Duration::from_secs(1);
        let next = |last| next_frame_start(vblank, ms(6.0), ms(5.0), last, 0.5).unwrap();
        let at = |last, want: Instant| {
            let got: Instant = next(last);
            assert!(got.max(want) - got.min(want) < Duration::from_micros(1), "{:?} != {:?}", got - vblank, want - vblank);
        };
        // A 5 ms frame ready 3 ms into a refresh starts 4 ms after a vblank,
        // one a refresh.
        at(vblank + ms(4.0), vblank + ms(10.0));
        at(vblank + ms(10.0), vblank + ms(16.0));
        // The vblank reported can be after the last start.
        at(vblank - ms(2.0), vblank + ms(4.0));
        // An early redraw (input) moves the next start to the refresh after.
        at(vblank + ms(8.0), vblank + ms(16.0));
        // A late one doesn't begin a second frame in its refresh.
        at(vblank + ms(5.0), vblank + ms(10.0));
        // A frame of a refresh or more: the next a refresh after it at the earliest.
        assert_eq!(next_frame_start(vblank, ms(6.0), ms(6.0), vblank, 0.5), Some(vblank + ms(6.0)));
    }

    #[test]
    fn normalize_ios_key_event_maps_return_variants_to_enter() {
        use winit::keyboard::NativeKey;
        for ch in ["\n", "\r", "\r\n", "\u{3}"] {
            assert!(
                is_ios_return_key(&Key::Character(ch.into()), Some(ch)),
                "ch={ch:?} must normalize to Enter"
            );
            assert!(
                is_ios_return_key(&Key::Unidentified(NativeKey::Unidentified), Some(ch)),
                "unidentified key with text={ch:?} must normalize to Enter"
            );
        }
        assert!(!is_ios_return_key(&Key::Character("a".into()), Some("a")));
        assert!(!is_ios_return_key(&Key::Named(NamedKey::Space), Some(" ")));
    }

    #[test]
    fn android_hardware_mouse_signal_tracks_real_mouse_without_stylus_or_touch_false_positives() {
        let device_id = DeviceId::dummy();
        let mouse_press = WindowEvent::MouseInput {
            device_id,
            state: ElementState::Pressed,
            button: winit::event::MouseButton::Left,
        };
        let wheel = WindowEvent::MouseWheel {
            device_id,
            delta: winit::event::MouseScrollDelta::LineDelta(0.0, 1.0),
            phase: winit::event::TouchPhase::Moved,
        };
        let cursor_moved = WindowEvent::CursorMoved {
            device_id,
            position: winit::dpi::PhysicalPosition::new(120.0, 240.0),
        };
        let touch_start = WindowEvent::Touch(winit::event::Touch {
            device_id,
            phase: winit::event::TouchPhase::Started,
            location: winit::dpi::PhysicalPosition::new(120.0, 240.0),
            force: None,
            id: 1,
        });
        let touch_move = WindowEvent::Touch(winit::event::Touch {
            device_id,
            phase: winit::event::TouchPhase::Moved,
            location: winit::dpi::PhysicalPosition::new(125.0, 240.0),
            force: None,
            id: 1,
        });

        assert_eq!(android_hardware_mouse_signal(&mouse_press, false, true), Some(true));
        assert_eq!(android_hardware_mouse_signal(&wheel, false, true), Some(true));
        assert_eq!(android_hardware_mouse_signal(&wheel, false, false), None);
        assert_eq!(android_hardware_mouse_signal(&mouse_press, false, false), None);
        let release = WindowEvent::MouseInput {
            device_id,
            state: ElementState::Released,
            button: winit::event::MouseButton::Left,
        };
        assert_eq!(android_hardware_mouse_signal(&release, false, true), None);
        // Stylus hover emits CursorMoved with last_motion_is_mouse == false; never latch physical mouse.
        assert_eq!(android_hardware_mouse_signal(&cursor_moved, false, false), None);
        assert_eq!(android_hardware_mouse_signal(&cursor_moved, true, false), None);
        // Real hardware mouse hover (e.g. Samsung DeX) enables physical mouse once, before any click.
        assert_eq!(android_hardware_mouse_signal(&cursor_moved, false, true), Some(true));
        assert_eq!(android_hardware_mouse_signal(&cursor_moved, true, true), None);
        // Finger touch only clears physical mouse mode when it was actually active.
        assert_eq!(android_hardware_mouse_signal(&touch_start, false, false), None);
        assert_eq!(android_hardware_mouse_signal(&touch_start, true, false), Some(false));
        assert_eq!(android_hardware_mouse_signal(&touch_move, true, false), None);
    }

    #[test]
    fn thermal_fps_cap_overrides_unlimited_and_preserves_lower_user_cap() {
        assert_eq!(apply_thermal_fps_cap(true, 0, None), (true, 0));
        assert_eq!(apply_thermal_fps_cap(false, 60_000, None), (false, 60_000));
        assert_eq!(apply_thermal_fps_cap(true, 0, Some(30.0)), (false, 30_000));
        assert_eq!(apply_thermal_fps_cap(false, 0, Some(30.0)), (false, 30_000));
        assert_eq!(apply_thermal_fps_cap(false, 60_000, Some(30.0)), (false, 30_000));
        assert_eq!(apply_thermal_fps_cap(false, 24_000, Some(30.0)), (false, 24_000));
    }
}

/// Set once the windowed loop marks the display frames itself.
pub static NATIVE_FRAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
