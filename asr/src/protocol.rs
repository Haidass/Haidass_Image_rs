use std::io::{self, BufRead, Read, Write};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sherpa_onnx::OnlineRecognizer;

use crate::asr::{MODEL_SAMPLE_RATE, Utterance};

const MAX_LINE_BYTES: usize = 128 * 1024;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Start {
        id: String,
        #[serde(default = "model_sample_rate")]
        sample_rate: u32,
    },
    Audio {
        id: String,
        samples: Vec<i16>,
    },
    Finish {
        id: String,
    },
    Cancel {
        id: String,
    },
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event<'a> {
    Ready {
        protocol: u32,
        load_ms: f64,
    },
    Started {
        id: &'a str,
    },
    Partial {
        id: &'a str,
        revision: u64,
        text: &'a str,
        stable_prefix: &'a str,
    },
    Final {
        id: &'a str,
        revision: u64,
        text: &'a str,
    },
    Cancelled {
        id: &'a str,
    },
    Error {
        id: Option<&'a str>,
        message: String,
    },
}

struct Active<'a> {
    id: String,
    utterance: Utterance<'a>,
    sample_rate: u32,
    revision: u64,
}

pub fn serve(recognizer: &OnlineRecognizer, load_ms: f64) -> Result<()> {
    let mut reader = io::stdin().lock();
    let mut writer = io::stdout().lock();
    let mut line = Vec::new();
    let mut active = None;
    emit(
        &mut writer,
        Event::Ready {
            protocol: 1,
            load_ms,
        },
    )?;

    loop {
        line.clear();
        if reader
            .by_ref()
            .take(MAX_LINE_BYTES as u64)
            .read_until(b'\n', &mut line)?
            == 0
        {
            return Ok(());
        }
        if line.len() == MAX_LINE_BYTES && !line.ends_with(b"\n") {
            reader.skip_until(b'\n')?;
            error(&mut writer, None, "request line exceeds 128 KiB".into())?;
            continue;
        }

        let request: Request = match serde_json::from_slice(&line) {
            Ok(request) => request,
            Err(err) => {
                error(&mut writer, None, format!("invalid request: {err}"))?;
                continue;
            }
        };
        let id = request.id().to_owned();
        if let Err(err) = handle(request, recognizer, &mut active, &mut writer) {
            if err.downcast_ref::<io::Error>().is_some() {
                return Err(err);
            }
            error(&mut writer, Some(&id), err.to_string())?;
        }
    }
}

impl Request {
    fn id(&self) -> &str {
        match self {
            Self::Start { id, .. }
            | Self::Audio { id, .. }
            | Self::Finish { id }
            | Self::Cancel { id } => id,
        }
    }
}

fn handle<'a>(
    request: Request,
    recognizer: &'a OnlineRecognizer,
    active: &mut Option<Active<'a>>,
    writer: &mut impl Write,
) -> Result<()> {
    if let Request::Start { id, sample_rate } = request {
        ensure!(
            active.is_none(),
            "finish or cancel the current utterance first"
        );
        ensure!(
            !id.trim().is_empty() && id.len() <= 128,
            "invalid utterance ID"
        );
        *active = Some(Active {
            id: id.clone(),
            sample_rate,
            utterance: Utterance::new(recognizer, sample_rate)?,
            revision: 0,
        });
        return emit(writer, Event::Started { id: &id });
    }

    let current = active.as_mut().context("start an utterance first")?;
    ensure!(request.id() == current.id, "utterance ID does not match");
    match request {
        Request::Audio { id, samples } => {
            ensure!(
                !samples.is_empty() && samples.len() <= (current.sample_rate / 5) as usize,
                "audio must contain between one sample and 200 ms of mono PCM"
            );
            let samples: Vec<_> = samples
                .into_iter()
                .map(|x| f32::from(x) / 32768.0)
                .collect();
            if current.utterance.push(&samples)? {
                current.revision += 1;
                emit(
                    writer,
                    Event::Partial {
                        id: &id,
                        revision: current.revision,
                        text: &current.utterance.text(),
                        stable_prefix: current.utterance.stable_prefix(),
                    },
                )?;
            }
        }
        Request::Finish { id } => {
            let current = active.take().expect("active utterance was validated");
            let text = current.utterance.finish()?;
            emit(
                writer,
                Event::Final {
                    id: &id,
                    revision: current.revision + 1,
                    text: &text,
                },
            )?;
        }
        Request::Cancel { id } => {
            *active = None;
            emit(writer, Event::Cancelled { id: &id })?;
        }
        Request::Start { .. } => unreachable!(),
    }
    Ok(())
}

fn model_sample_rate() -> u32 {
    MODEL_SAMPLE_RATE
}

fn emit(writer: &mut impl Write, event: Event<'_>) -> Result<()> {
    // Serialize first so a failure cannot leave a truncated event on stdout.
    let mut line = serde_json::to_vec(&event)?;
    line.push(b'\n');
    writer.write_all(&line)?;
    writer.flush()?;
    Ok(())
}

fn error(writer: &mut impl Write, id: Option<&str>, message: String) -> Result<()> {
    emit(writer, Event::Error { id, message })
}
