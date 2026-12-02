//! Serialized CPU synthesis scheduler with bounded queue, cooperative cancellation,
//! live progress tracking, and TTL/memory-bounded WAV cache (compatible with `umeko-tts-server`).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Notify;
use tracing::{error, info};
use uuid::Uuid;

use crate::audio::{encode_pcm16_wav, truncate_to_max_sec};
use crate::error::AppError;
use crate::inference::{InferenceBackend, SynthesisParams};
use crate::pack::ResolvedVoice;
use crate::runtime::{set_current_thread_low_priority, IdleController};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Cancelling,
    Cancelled,
    Completed,
    Failed,
    Expired,
}

impl JobState {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Cancelling => "cancelling",
            JobState::Cancelled => "cancelled",
            JobState::Completed => "completed",
            JobState::Failed => "failed",
            JobState::Expired => "expired",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            JobState::Cancelled | JobState::Completed | JobState::Failed | JobState::Expired
        )
    }
}

#[derive(Debug, Clone)]
pub struct JobSnapshot {
    pub id: String,
    pub voice: String,
    pub state: JobState,
    pub stage: String,
    pub queue_position: Option<usize>,
    pub segments_completed: usize,
    pub segments_total: usize,
    pub elapsed_seconds: f64,
    pub queue_seconds: f64,
    pub run_seconds: f64,
    pub inference_ms: u64,
    pub output_seconds: Option<f64>,
    pub truncated: bool,
    pub error: Option<String>,
    pub has_audio: bool,
}

struct JobRecord {
    id: String,
    voice: ResolvedVoice,
    params: SynthesisParams,
    state: JobState,
    stage: String,
    segments_completed: usize,
    segments_total: usize,
    created_at: Instant,
    started_at: Option<Instant>,
    finished_at: Option<Instant>,
    inference_ms: u64,
    output_seconds: Option<f64>,
    truncated: bool,
    error: Option<String>,
    wav: Option<Arc<Vec<u8>>>,
    cancel_flag: Arc<AtomicBool>,
    done_notify: Arc<Notify>,
}

struct SchedulerState {
    queue: VecDeque<String>,
    running: Option<String>,
    jobs: HashMap<String, JobRecord>,
    cached_wav_order: VecDeque<String>,
    cached_wav_bytes: usize,
}

pub struct SynthesisScheduler {
    backend: Arc<dyn InferenceBackend>,
    idle: Arc<IdleController>,
    max_queue: usize,
    result_ttl: Duration,
    result_max_bytes: usize,
    low_priority: bool,
    state: Arc<Mutex<SchedulerState>>,
    work_notify: Arc<Notify>,
}

impl SynthesisScheduler {
    pub fn new(
        backend: Arc<dyn InferenceBackend>,
        idle: Arc<IdleController>,
        max_queue: usize,
        result_ttl_secs: u64,
        result_max_mb: usize,
        low_priority: bool,
    ) -> Arc<Self> {
        let sched = Arc::new(Self {
            backend,
            idle,
            max_queue: max_queue.max(1),
            result_ttl: Duration::from_secs(result_ttl_secs.max(30)),
            result_max_bytes: result_max_mb.max(4) * 1024 * 1024,
            low_priority,
            state: Arc::new(Mutex::new(SchedulerState {
                queue: VecDeque::new(),
                running: None,
                jobs: HashMap::new(),
                cached_wav_order: VecDeque::new(),
                cached_wav_bytes: 0,
            })),
            work_notify: Arc::new(Notify::new()),
        });
        sched.spawn_worker();
        sched
    }

    pub fn backend(&self) -> &Arc<dyn InferenceBackend> {
        &self.backend
    }

    pub fn queue_counts(&self) -> (usize, usize) {
        let g = self.state.lock().unwrap();
        (g.running.is_some() as usize, g.queue.len())
    }

    pub fn submit(
        &self,
        voice: ResolvedVoice,
        params: SynthesisParams,
    ) -> Result<(String, Arc<Notify>), AppError> {
        self.idle.touch();
        let mut g = self.state.lock().unwrap();
        self.evict_expired_locked(&mut g);
        if g.queue.len() >= self.max_queue {
            return Err(AppError::TooManyRequests(format!(
                "排队任务已达上限 ({})，请稍后重试",
                self.max_queue
            )));
        }

        let id = Uuid::new_v4().simple().to_string();
        let notify = Arc::new(Notify::new());
        let record = JobRecord {
            id: id.clone(),
            voice,
            params,
            state: JobState::Queued,
            stage: "queued".to_string(),
            segments_completed: 0,
            segments_total: 0,
            created_at: Instant::now(),
            started_at: None,
            finished_at: None,
            inference_ms: 0,
            output_seconds: None,
            truncated: false,
            error: None,
            wav: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            done_notify: Arc::clone(&notify),
        };
        g.queue.push_back(id.clone());
        g.jobs.insert(id.clone(), record);
        drop(g);
        self.work_notify.notify_one();
        Ok((id, notify))
    }

    pub fn get_snapshot(&self, id: &str) -> Result<JobSnapshot, AppError> {
        let mut g = self.state.lock().unwrap();
        self.evict_expired_locked(&mut g);
        let q_pos = g.queue.iter().position(|x| x == id).map(|i| i + 1);
        let job = g
            .jobs
            .get(id)
            .ok_or_else(|| AppError::NotFound("任务不存在或结果已过期".to_string()))?;
        Ok(Self::snapshot_of(job, q_pos))
    }

    pub fn get_audio(&self, id: &str) -> Result<(Arc<Vec<u8>>, JobSnapshot), AppError> {
        let mut g = self.state.lock().unwrap();
        self.evict_expired_locked(&mut g);
        let job = g
            .jobs
            .get(id)
            .ok_or_else(|| AppError::NotFound("任务不存在或结果已过期".to_string()))?;
        if job.state != JobState::Completed {
            return Err(AppError::Conflict(
                job.error
                    .clone()
                    .unwrap_or_else(|| "任务尚未完成".to_string()),
            ));
        }
        let wav = job
            .wav
            .clone()
            .ok_or_else(|| AppError::Gone("音频结果已过期".to_string()))?;
        Ok((wav, Self::snapshot_of(job, None)))
    }

    pub fn cancel(&self, id: &str) -> Result<JobSnapshot, AppError> {
        let mut g = self.state.lock().unwrap();
        if let Some(pos) = g.queue.iter().position(|x| x == id) {
            g.queue.remove(pos);
            if let Some(job) = g.jobs.get_mut(id) {
                job.cancel_flag.store(true, Ordering::Relaxed);
                job.state = JobState::Cancelled;
                job.stage = "cancelled".to_string();
                job.finished_at = Some(Instant::now());
                job.done_notify.notify_waiters();
                return Ok(Self::snapshot_of(job, None));
            }
        }
        let job = g
            .jobs
            .get_mut(id)
            .ok_or_else(|| AppError::NotFound("任务不存在或结果已过期".to_string()))?;
        if !job.state.is_terminal() {
            job.cancel_flag.store(true, Ordering::Relaxed);
            job.state = JobState::Cancelling;
            job.stage = "cancelling".to_string();
        }
        Ok(Self::snapshot_of(job, None))
    }

    pub async fn wait_audio(
        &self,
        id: &str,
        done_notify: Arc<Notify>,
    ) -> Result<(Arc<Vec<u8>>, JobSnapshot), AppError> {
        loop {
            let snap = self.get_snapshot(id)?;
            match snap.state {
                JobState::Completed => return self.get_audio(id),
                JobState::Cancelled => {
                    return Err(AppError::ClientDisconnected("任务已取消".to_string()));
                }
                JobState::Failed => {
                    return Err(AppError::Internal(
                        snap.error
                            .unwrap_or_else(|| "语音合成失败".to_string()),
                    ));
                }
                JobState::Expired => {
                    return Err(AppError::Gone("音频结果已过期".to_string()));
                }
                _ => {
                    tokio::select! {
                        _ = done_notify.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis(150)) => {}
                    }
                }
            }
        }
    }

    fn snapshot_of(job: &JobRecord, queue_position: Option<usize>) -> JobSnapshot {
        let now = Instant::now();
        let end_time = job.finished_at.unwrap_or(now);
        let elapsed_seconds = end_time.duration_since(job.created_at).as_secs_f64();
        let queue_seconds = match job.started_at {
            Some(s) => s.duration_since(job.created_at).as_secs_f64(),
            None => elapsed_seconds,
        };
        let run_seconds = match job.started_at {
            Some(s) => end_time.duration_since(s).as_secs_f64(),
            None => 0.0,
        };
        JobSnapshot {
            id: job.id.clone(),
            voice: job.voice.meta.name.clone(),
            state: job.state,
            stage: job.stage.clone(),
            queue_position,
            segments_completed: job.segments_completed,
            segments_total: job.segments_total,
            elapsed_seconds,
            queue_seconds,
            run_seconds,
            inference_ms: job.inference_ms,
            output_seconds: job.output_seconds,
            truncated: job.truncated,
            error: job.error.clone(),
            has_audio: job.wav.is_some(),
        }
    }

    fn evict_expired_locked(&self, g: &mut SchedulerState) {
        let now = Instant::now();
        let mut to_clear = Vec::new();
        for (id, job) in &g.jobs {
            if let Some(fin) = job.finished_at {
                if now.duration_since(fin) >= self.result_ttl && job.wav.is_some() {
                    to_clear.push(id.clone());
                }
            }
        }
        for id in to_clear {
            if let Some(job) = g.jobs.get_mut(&id) {
                if let Some(wav) = job.wav.take() {
                    g.cached_wav_bytes = g.cached_wav_bytes.saturating_sub(wav.len());
                    if job.state == JobState::Completed {
                        job.state = JobState::Expired;
                        job.stage = "expired".to_string();
                    }
                }
            }
        }
        while g.cached_wav_bytes > self.result_max_bytes {
            let Some(oldest_id) = g.cached_wav_order.pop_front() else {
                break;
            };
            if let Some(job) = g.jobs.get_mut(&oldest_id) {
                if let Some(wav) = job.wav.take() {
                    g.cached_wav_bytes = g.cached_wav_bytes.saturating_sub(wav.len());
                    if job.state == JobState::Completed {
                        job.state = JobState::Expired;
                        job.stage = "expired".to_string();
                    }
                }
            }
        }
    }

    fn spawn_worker(self: &Arc<Self>) {
        let sched = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                let next_job = {
                    let mut g = sched.state.lock().unwrap();
                    if let Some(id) = g.queue.pop_front() {
                        let extracted = if let Some(job) = g.jobs.get_mut(&id) {
                            job.state = JobState::Running;
                            job.stage = "starting".to_string();
                            job.started_at = Some(Instant::now());
                            Some((
                                id.clone(),
                                job.voice.clone(),
                                job.params.clone(),
                                Arc::clone(&job.cancel_flag),
                                Arc::clone(&job.done_notify),
                            ))
                        } else {
                            None
                        };
                        if extracted.is_some() {
                            g.running = Some(id);
                        }
                        extracted
                    } else {
                        None
                    }
                };

                let Some((id, voice, params, cancel_flag, done_notify)) = next_job else {
                    sched.work_notify.notified().await;
                    continue;
                };

                sched.idle.begin_active();
                let backend = Arc::clone(&sched.backend);
                let state_ref = Arc::clone(&sched.state);
                let job_id_prog = id.clone();
                let low_prio = sched.low_priority;
                let max_sec = params.max_sec;
                let started = Instant::now();

                let outcome = tokio::task::spawn_blocking(move || {
                    if low_prio {
                        set_current_thread_low_priority();
                    }
                    let res = backend.synthesize(
                        &voice,
                        &params,
                        &cancel_flag,
                        Box::new(move |stage, completed, total| {
                            let mut g = state_ref.lock().unwrap();
                            if let Some(j) = g.jobs.get_mut(&job_id_prog) {
                                j.stage = stage.to_string();
                                j.segments_completed = completed;
                                j.segments_total = total;
                            }
                        }),
                    )?;
                    let (samples, truncated) = truncate_to_max_sec(res.samples, res.sample_rate, max_sec);
                    let duration_secs = samples.len() as f64 / res.sample_rate as f64;
                    let wav = encode_pcm16_wav(&samples, res.sample_rate)?;
                    Ok::<_, anyhow::Error>((
                        wav,
                        duration_secs,
                        truncated,
                        res.segments_completed,
                        res.segments_total,
                    ))
                })
                .await;

                let elapsed_ms = started.elapsed().as_millis() as u64;
                {
                    let mut g = sched.state.lock().unwrap();
                    g.running = None;
                    let cancelled = g
                        .jobs
                        .get(&id)
                        .map_or(false, |j| j.cancel_flag.load(Ordering::Relaxed));

                    if cancelled {
                        if let Some(j) = g.jobs.get_mut(&id) {
                            j.state = JobState::Cancelled;
                            j.stage = "cancelled".to_string();
                            j.finished_at = Some(Instant::now());
                        }
                    } else {
                        match outcome {
                            Ok(Ok((wav, dur_secs, truncated, seg_done, seg_total))) => {
                                let wav_len = wav.len();
                                if let Some(j) = g.jobs.get_mut(&id) {
                                    j.state = JobState::Completed;
                                    j.stage = "completed".to_string();
                                    j.segments_completed = seg_done;
                                    j.segments_total = seg_total;
                                    j.inference_ms = elapsed_ms;
                                    j.output_seconds = Some(dur_secs);
                                    j.truncated = truncated;
                                    j.finished_at = Some(Instant::now());
                                    j.wav = Some(Arc::new(wav));
                                    info!(
                                        "job {} completed: voice={:?}, {:.2}s audio in {} ms",
                                        id, j.voice.meta.name, dur_secs, elapsed_ms
                                    );
                                }
                                g.cached_wav_bytes += wav_len;
                                g.cached_wav_order.push_back(id.clone());
                                sched.evict_expired_locked(&mut g);
                            }
                            Ok(Err(e)) => {
                                error!("job {} failed: {e}", id);
                                if let Some(j) = g.jobs.get_mut(&id) {
                                    j.state = JobState::Failed;
                                    j.stage = "failed".to_string();
                                    j.inference_ms = elapsed_ms;
                                    j.finished_at = Some(Instant::now());
                                    j.error = Some(e.to_string());
                                }
                            }
                            Err(join_err) => {
                                error!("job {} worker panicked: {join_err}", id);
                                if let Some(j) = g.jobs.get_mut(&id) {
                                    j.state = JobState::Failed;
                                    j.stage = "failed".to_string();
                                    j.finished_at = Some(Instant::now());
                                    j.error = Some(format!("worker panic: {join_err}"));
                                }
                            }
                        }
                    }
                }
                sched.idle.end_active();
                done_notify.notify_waiters();
            }
        });
    }
}
