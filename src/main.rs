// Hide the console window in release builds on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod models;
mod output;
mod transcribe;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui;
use output::Formats;

const AUDIO_EXTS: &[&str] = &[
    "mp3", "wav", "flac", "ogg", "oga", "m4a", "mp4", "aac", "mkv", "webm", "caf", "aif", "aiff",
    "mp2", "mp1",
];

enum Msg {
    Status(String),
    Progress(f32),
    Live(String),
    FileDone(Vec<PathBuf>),
    Finished(bool), // true = ok / false = stopped
    Error(String),
    DlProgress(f32, u64, u64),
    DlDone(PathBuf),
    DlError(String),
}

struct App {
    // inputs
    inputs: Vec<PathBuf>,
    path_text: String,
    // model
    models_dir: PathBuf,
    local_models: Vec<PathBuf>,
    selected_model: Option<PathBuf>,
    dl_choice: usize,
    dl_running: bool,
    dl_cancel: Arc<AtomicBool>,
    dl_progress: f32,
    dl_detail: String,
    // options
    languages: Vec<(String, String)>, // (code, display name)
    language_idx: usize,
    translate: bool,
    prompt: String,
    beam: i32,
    temperature: f32,
    no_speech: f32,
    condition_prev: bool,
    threads: i32,
    max_threads: i32,
    use_gpu: bool,
    max_chars: i32,
    // output
    formats: Formats,
    save_next_to_input: bool,
    out_dir_text: String,
    // run state
    running: bool,
    cancel: Arc<AtomicBool>,
    rx: Receiver<Msg>,
    tx: Sender<Msg>,
    status: String,
    progress: f32,
    log: String,
    written: Vec<PathBuf>,
}

fn build_languages() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = Vec::new();
    for id in 0..=whisper_rs::get_lang_max_id() {
        if let (Some(code), Some(full)) = (whisper_rs::get_lang_str(id), whisper_rs::get_lang_str_full(id)) {
            let mut name = full.to_string();
            if let Some(first) = name.get(0..1) {
                name = format!("{}{}", first.to_uppercase(), &name[1..]);
            }
            v.push((code.to_string(), name));
        }
    }
    v.sort_by(|a, b| a.1.cmp(&b.1));
    v.insert(0, ("auto".into(), "Auto-detect".into()));
    v
}

fn open_folder(path: &Path) {
    #[cfg(target_os = "windows")]
    let cmd = "explorer";
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let cmd = "xdg-open";
    let _ = std::process::Command::new(cmd).arg(path).spawn();
}

fn fmt_dur(secs: f64) -> String {
    let s = secs.round() as u64;
    if s >= 3600 {
        format!("{}h {:02}m {:02}s", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{}m {:02}s", s / 60, s % 60)
    }
}

impl App {
    fn new() -> Self {
        let (tx, rx) = channel();
        let models_dir = models::models_dir();
        let local_models = models::list_local_models(&models_dir);
        let max_threads = std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(4);
        let selected_model = local_models
            .iter()
            .find(|p| p.to_string_lossy().contains("large-v3-turbo"))
            .or_else(|| local_models.first())
            .cloned();
        Self {
            inputs: Vec::new(),
            path_text: String::new(),
            models_dir,
            local_models,
            selected_model,
            dl_choice: 0,
            dl_running: false,
            dl_cancel: Arc::new(AtomicBool::new(false)),
            dl_progress: 0.0,
            dl_detail: String::new(),
            languages: build_languages(),
            language_idx: 0,
            translate: false,
            prompt: String::new(),
            beam: 5,
            temperature: 0.0,
            no_speech: 0.6,
            condition_prev: false,
            threads: max_threads.min(8),
            max_threads,
            use_gpu: transcribe::gpu_compiled_in(),
            max_chars: 0,
            formats: Formats { txt: true, srt: true, vtt: false, tsv: false, json: false },
            save_next_to_input: true,
            out_dir_text: String::new(),
            running: false,
            cancel: Arc::new(AtomicBool::new(false)),
            rx,
            tx,
            status: "Ready.".into(),
            progress: 0.0,
            log: String::new(),
            written: Vec::new(),
        }
    }

    fn add_input(&mut self, p: PathBuf) {
        if !self.inputs.contains(&p) {
            self.inputs.push(p);
        }
    }

    fn refresh_models(&mut self) {
        self.local_models = models::list_local_models(&self.models_dir);
        if let Some(sel) = &self.selected_model {
            if !sel.exists() {
                self.selected_model = None;
            }
        }
        if self.selected_model.is_none() {
            self.selected_model = self.local_models.first().cloned();
        }
    }

    fn can_start(&self) -> bool {
        !self.running
            && !self.inputs.is_empty()
            && self.selected_model.is_some()
            && self.formats.any()
            && (self.save_next_to_input || !self.out_dir_text.trim().is_empty())
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(model) = self.selected_model.clone() else { return };
        let opts = transcribe::Options {
            model_path: model,
            language: self.languages[self.language_idx].0.clone(),
            translate_to_english: self.translate,
            initial_prompt: self.prompt.clone(),
            beam_size: self.beam,
            temperature: self.temperature,
            no_speech_threshold: self.no_speech,
            condition_on_previous_text: self.condition_prev,
            threads: self.threads,
            use_gpu: self.use_gpu,
            max_segment_chars: self.max_chars,
        };
        let out_dir = if self.save_next_to_input {
            None
        } else {
            Some(PathBuf::from(self.out_dir_text.trim()))
        };
        self.running = true;
        self.cancel.store(false, Ordering::Relaxed);
        self.progress = 0.0;
        self.log.clear();
        self.written.clear();
        self.status = "Starting...".into();

        let inputs = self.inputs.clone();
        let formats = self.formats;
        let cancel = self.cancel.clone();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || run_job(inputs, opts, formats, out_dir, cancel, tx, ctx));
    }

    fn start_download(&mut self, ctx: &egui::Context) {
        let idx = self.dl_choice;
        self.dl_running = true;
        self.dl_cancel.store(false, Ordering::Relaxed);
        self.dl_progress = 0.0;
        self.dl_detail = "Connecting...".into();
        let dir = self.models_dir.clone();
        let cancel = self.dl_cancel.clone();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let entry = &models::CATALOG[idx];
            let tx2 = tx.clone();
            let ctx2 = ctx.clone();
            let res = models::download(
                entry,
                &dir,
                &|| cancel.load(Ordering::Relaxed),
                &move |p, d, t| {
                    let _ = tx2.send(Msg::DlProgress(p, d, t));
                    ctx2.request_repaint();
                },
            );
            let _ = tx.send(match res {
                Ok(p) => Msg::DlDone(p),
                Err(e) => Msg::DlError(e),
            });
            ctx.request_repaint();
        });
    }

    fn drain_messages(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Status(s) => self.status = s,
                Msg::Progress(p) => self.progress = p.clamp(0.0, 1.0),
                Msg::Live(t) => {
                    self.log.push_str(&t);
                    self.log.push('\n');
                }
                Msg::FileDone(files) => self.written.extend(files),
                Msg::Finished(ok) => {
                    self.running = false;
                    if ok {
                        self.progress = 1.0;
                    } else {
                        self.status = "Stopped.".into();
                    }
                }
                Msg::Error(e) => {
                    self.running = false;
                    self.status = format!("Error: {e}");
                }
                Msg::DlProgress(p, d, t) => {
                    self.dl_progress = p;
                    self.dl_detail = if t > 0 {
                        format!("{:.0} / {:.0} MB", d as f64 / 1e6, t as f64 / 1e6)
                    } else {
                        format!("{:.0} MB", d as f64 / 1e6)
                    };
                }
                Msg::DlDone(p) => {
                    self.dl_running = false;
                    self.dl_detail = "Download complete.".into();
                    self.refresh_models();
                    self.selected_model = Some(p);
                }
                Msg::DlError(e) => {
                    self.dl_running = false;
                    self.dl_detail = e;
                }
            }
        }
    }
}

fn run_job(
    inputs: Vec<PathBuf>,
    opts: transcribe::Options,
    formats: Formats,
    out_dir: Option<PathBuf>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Msg>,
    ctx: egui::Context,
) {
    let send = {
        let tx = tx.clone();
        let ctx = ctx.clone();
        move |m: Msg| {
            let _ = tx.send(m);
            ctx.request_repaint();
        }
    };
    let status = |s: String| send(Msg::Status(s));

    status(format!("Loading model {} ...", opts.model_path.file_name().unwrap_or_default().to_string_lossy()));
    let wctx = match transcribe::load_context(&opts.model_path, opts.use_gpu, &status) {
        Ok(c) => c,
        Err(e) => return send(Msg::Error(e)),
    };

    let n = inputs.len();
    let is_cancelled = || cancel.load(Ordering::Relaxed);
    for (i, input) in inputs.iter().enumerate() {
        if is_cancelled() {
            return send(Msg::Finished(false));
        }
        let name = input.file_name().unwrap_or_default().to_string_lossy().to_string();
        let tag = if n > 1 { format!("[{}/{}] ", i + 1, n) } else { String::new() };
        status(format!("{tag}Reading audio: {name}"));
        let t0 = Instant::now();
        let audio = match audio::load_audio_16k_mono(input, &is_cancelled, &|_| {}) {
            Ok(a) => a,
            Err(e) if e == "Cancelled" => return send(Msg::Finished(false)),
            Err(e) => return send(Msg::Error(format!("{name}: {e}"))),
        };
        let audio_secs = audio.len() as f64 / audio::TARGET_RATE as f64;
        send(Msg::Live(format!("--- {name} ({}) ---", fmt_dur(audio_secs))));
        status(format!("{tag}Transcribing: {name}"));

        let (txp, ctxp) = (tx.clone(), ctx.clone());
        let (txs, ctxs) = (tx.clone(), ctx.clone());
        let (fi, fn_) = (i as f32, n as f32);
        let t1 = Instant::now();
        let res = transcribe::transcribe(
            &wctx,
            &audio,
            &opts,
            cancel.clone(),
            move |p| {
                let _ = txp.send(Msg::Progress((fi + p) / fn_));
                ctxp.request_repaint();
            },
            move |text| {
                let _ = txs.send(Msg::Live(text));
                ctxs.request_repaint();
            },
        );
        let res = match res {
            Ok(r) => r,
            Err(e) if e == "Cancelled" => return send(Msg::Finished(false)),
            Err(e) => return send(Msg::Error(format!("{name}: {e}"))),
        };

        let dir = out_dir
            .clone()
            .or_else(|| input.parent().map(|p| p.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = input.file_stem().unwrap_or_default().to_string_lossy().to_string();
        match output::write_all(formats, &dir, &stem, &res.segments, &res.language) {
            Ok(files) => send(Msg::FileDone(files)),
            Err(e) => return send(Msg::Error(e)),
        }
        status(format!(
            "{tag}Done: {name} (language: {}, audio {}, took {})",
            res.language,
            fmt_dur(audio_secs),
            fmt_dur(t1.elapsed().as_secs_f64() + (t1 - t0).as_secs_f64())
        ));
    }
    send(Msg::Finished(true));
    status(format!("All done. {} file(s) processed.", n));
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain_messages();

        // drag & drop
        let dropped: Vec<PathBuf> =
            ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        for p in dropped {
            self.add_input(p);
        }

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.heading("Whisper GUI");
                ui.label(format!("Engine: whisper.cpp  |  Backend: {}", transcribe::backend_name()));
                ui.add_space(6.0);

                // ---------------- inputs ----------------
                ui.group(|ui| {
                    ui.strong("1. Audio / video files");
                    ui.horizontal(|ui| {
                        if ui.button("Add files...").clicked() {
                            if let Some(files) = rfd::FileDialog::new()
                                .add_filter("Audio / video", AUDIO_EXTS)
                                .add_filter("All files", &["*"])
                                .pick_files()
                            {
                                for f in files {
                                    self.add_input(f);
                                }
                            }
                        }
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.path_text)
                                .hint_text(r"or paste a path, e.g. C:\Users\me\Desktop\audio.mp3")
                                .desired_width(ui.available_width() - 60.0),
                        );
                        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        if (ui.button("Add").clicked() || enter) && !self.path_text.trim().is_empty() {
                            let p = PathBuf::from(self.path_text.trim().trim_matches('"'));
                            self.add_input(p);
                            self.path_text.clear();
                        }
                    });
                    let mut remove = None;
                    for (i, p) in self.inputs.iter().enumerate() {
                        ui.horizontal(|ui| {
                            if ui.small_button("x").clicked() {
                                remove = Some(i);
                            }
                            let exists = p.exists();
                            let text = p.to_string_lossy().to_string();
                            if exists {
                                ui.label(text);
                            } else {
                                ui.colored_label(egui::Color32::LIGHT_RED, format!("{text}  (not found)"));
                            }
                        });
                    }
                    if let Some(i) = remove {
                        self.inputs.remove(i);
                    }
                    if self.inputs.is_empty() {
                        ui.weak("You can also drag & drop files onto this window.");
                    }
                });

                // ---------------- model ----------------
                ui.group(|ui| {
                    ui.strong("2. Model");
                    ui.horizontal(|ui| {
                        let current = self
                            .selected_model
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| "(no model found - download one below)".into());
                        egui::ComboBox::from_id_salt("model").selected_text(current).width(320.0).show_ui(ui, |ui| {
                            let list = self.local_models.clone();
                            for m in list {
                                let name = m.file_name().unwrap_or_default().to_string_lossy().to_string();
                                let sel = self.selected_model.as_ref() == Some(&m);
                                if ui.selectable_label(sel, name).clicked() {
                                    self.selected_model = Some(m);
                                }
                            }
                        });
                        if ui.button("Browse...").clicked() {
                            if let Some(f) = rfd::FileDialog::new().add_filter("Whisper model (.bin)", &["bin"]).pick_file() {
                                self.selected_model = Some(f);
                            }
                        }
                        if ui.button("Refresh").clicked() {
                            self.refresh_models();
                        }
                        if ui.button("Open models folder").clicked() {
                            let _ = std::fs::create_dir_all(&self.models_dir);
                            open_folder(&self.models_dir);
                        }
                    });
                    ui.horizontal(|ui| {
                        let cur = &models::CATALOG[self.dl_choice];
                        egui::ComboBox::from_id_salt("dl")
                            .selected_text(format!("{} (~{} MB)", cur.name, cur.approx_mb))
                            .width(320.0)
                            .show_ui(ui, |ui| {
                                for (i, e) in models::CATALOG.iter().enumerate() {
                                    let label = if e.note.is_empty() {
                                        format!("{} (~{} MB)", e.name, e.approx_mb)
                                    } else {
                                        format!("{} (~{} MB) - {}", e.name, e.approx_mb, e.note)
                                    };
                                    ui.selectable_value(&mut self.dl_choice, i, label);
                                }
                            });
                        if self.dl_running {
                            if ui.button("Cancel download").clicked() {
                                self.dl_cancel.store(true, Ordering::Relaxed);
                            }
                        } else if ui.button("Download").clicked() {
                            self.start_download(&ctx);
                        }
                    });
                    if self.dl_running {
                        ui.add(egui::ProgressBar::new(self.dl_progress).show_percentage());
                    }
                    if !self.dl_detail.is_empty() {
                        ui.weak(&self.dl_detail);
                    }
                    ui.weak(format!("Models are stored in: {}", self.models_dir.display()));
                });

                // ---------------- options ----------------
                ui.group(|ui| {
                    ui.strong("3. Options");
                    egui::Grid::new("opts").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                        ui.label("Language");
                        egui::ComboBox::from_id_salt("lang")
                            .selected_text(self.languages[self.language_idx].1.clone())
                            .show_ui(ui, |ui| {
                                for (i, (_, name)) in self.languages.iter().enumerate() {
                                    ui.selectable_value(&mut self.language_idx, i, name);
                                }
                            });
                        ui.end_row();

                        ui.label("Task");
                        ui.horizontal(|ui| {
                            ui.radio_value(&mut self.translate, false, "Transcribe");
                            ui.radio_value(&mut self.translate, true, "Translate to English");
                        });
                        ui.end_row();

                        ui.label("Initial prompt");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.prompt)
                                .hint_text("names, acronyms, technical terms to help recognition")
                                .desired_width(420.0),
                        );
                        ui.end_row();

                        ui.label("Use GPU");
                        ui.horizontal(|ui| {
                            ui.add_enabled(transcribe::gpu_compiled_in(), egui::Checkbox::new(&mut self.use_gpu, ""));
                            if !transcribe::gpu_compiled_in() {
                                ui.weak("(this build has no GPU support - CPU only)");
                            }
                        });
                        ui.end_row();

                        ui.label("CPU threads");
                        ui.add(egui::Slider::new(&mut self.threads, 1..=self.max_threads));
                        ui.end_row();
                    });
                    egui::CollapsingHeader::new("Advanced").show(ui, |ui| {
                        egui::Grid::new("adv").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                            ui.label("Beam size (1 = greedy)");
                            ui.add(egui::Slider::new(&mut self.beam, 1..=10));
                            ui.end_row();

                            ui.label("Temperature");
                            ui.add(egui::Slider::new(&mut self.temperature, 0.0..=1.0));
                            ui.end_row();

                            ui.label("No-speech threshold");
                            ui.add(egui::Slider::new(&mut self.no_speech, 0.0..=1.0));
                            ui.end_row();

                            ui.label("Condition on previous text");
                            ui.checkbox(&mut self.condition_prev, "(off reduces repetition loops on long audio)");
                            ui.end_row();

                            ui.label("Max characters per segment");
                            ui.add(egui::Slider::new(&mut self.max_chars, 0..=120));
                            ui.end_row();
                        });
                        ui.weak("Max characters: 0 = Whisper's natural segments; e.g. 42 gives short subtitle lines.");
                    });
                });

                // ---------------- output ----------------
                ui.group(|ui| {
                    ui.strong("4. Output");
                    ui.horizontal(|ui| {
                        ui.label("Formats:");
                        ui.checkbox(&mut self.formats.txt, "txt");
                        ui.checkbox(&mut self.formats.srt, "srt");
                        ui.checkbox(&mut self.formats.vtt, "vtt");
                        ui.checkbox(&mut self.formats.tsv, "tsv");
                        ui.checkbox(&mut self.formats.json, "json");
                        if ui.small_button("all").clicked() {
                            self.formats = Formats { txt: true, srt: true, vtt: true, tsv: true, json: true };
                        }
                    });
                    ui.checkbox(&mut self.save_next_to_input, "Save next to each audio file");
                    if !self.save_next_to_input {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.out_dir_text)
                                    .hint_text("output folder")
                                    .desired_width(ui.available_width() - 90.0),
                            );
                            if ui.button("Browse...").clicked() {
                                if let Some(d) = rfd::FileDialog::new().pick_folder() {
                                    self.out_dir_text = d.to_string_lossy().to_string();
                                }
                            }
                        });
                    }
                });

                // ---------------- run ----------------
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if self.running {
                        if ui.add(egui::Button::new("Stop")).clicked() {
                            self.cancel.store(true, Ordering::Relaxed);
                            self.status = "Stopping...".into();
                        }
                    } else if ui.add_enabled(self.can_start(), egui::Button::new("Start transcription")).clicked() {
                        self.start(&ctx);
                    }
                    if !self.formats.any() {
                        ui.weak("Select at least one output format.");
                    } else if self.selected_model.is_none() {
                        ui.weak("Select or download a model first.");
                    } else if self.inputs.is_empty() {
                        ui.weak("Add at least one audio file.");
                    }
                });
                ui.add(egui::ProgressBar::new(self.progress).show_percentage());
                ui.label(&self.status);

                if !self.written.is_empty() {
                    ui.add_space(4.0);
                    ui.strong("Files written:");
                    for p in &self.written {
                        ui.label(p.to_string_lossy().to_string());
                    }
                    if let Some(dir) = self.written.last().and_then(|p| p.parent()) {
                        if ui.button("Open output folder").clicked() {
                            open_folder(dir);
                        }
                    }
                }

                ui.add_space(6.0);
                ui.strong("Live transcript");
                egui::Frame::group(ui.style()).fill(ui.visuals().extreme_bg_color).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .id_salt("log")
                        .max_height(220.0)
                        .auto_shrink([false, false])
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            ui.set_min_height(200.0);
                            if self.log.is_empty() {
                                ui.weak("The transcript appears here while Whisper works.");
                            } else {
                                ui.add(egui::Label::new(self.log.as_str()).selectable(true));
                            }
                        });
                });
            });
        });

        if self.running || self.dl_running {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([820.0, 860.0])
            .with_min_inner_size([640.0, 520.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("Whisper GUI", options, Box::new(|_cc| Ok(Box::new(App::new()))))
}
