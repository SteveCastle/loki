//! Opt-in HTTP server. Metadata stays responsive while the CUDA thread
//! services a bounded queue of requests against its one resident model.
mod output;
mod request;
mod tools;

use anyhow::{anyhow, Result};
use loki_scribe::{
    decoder::Decoder,
    engine::{Engine, Params},
    info,
};
use serde_json::{json, Value};
use std::io::{self, Read};
use std::net::SocketAddr;
use std::sync::mpsc::{sync_channel, TrySendError};
use std::time::{SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server};

const MAX_BODY: u64 = 32 * 1024 * 1024;

fn timestamp() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn error(status: u16, msg: &str) -> Value {
    let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
    json!({"error":{"message":msg,"type":kind,"param":null,"code":status}})
}

fn json_response(req: Request, status: u16, body: Value) -> io::Result<()> {
    req.respond(
        Response::from_string(body.to_string())
            .with_status_code(status)
            .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
    )
}

fn reject(req: Request, status: u16, msg: &str) -> io::Result<()> {
    json_response(req, status, error(status, msg))
}

pub fn serve(eng: &Engine, model: &str, defaults: &Params, system: Option<&str>, addr: SocketAddr) -> Result<()> {
    let server = Server::http(addr).map_err(|e| anyhow!("listening on {addr}: {e}"))?;
    let auth = std::env::var("LOKI_SCRIBE_API_KEY").ok().filter(|k| !k.is_empty()).map(|k| format!("Bearer {k}"));
    let ctx = eng.model.max_ctx();
    let train = match &eng.model {
        Decoder::Gemma4(m) => m.cfg.ctx_train,
        Decoder::Qwen35(m) => m.cfg.ctx_train,
        Decoder::Qwen4(m) => m.cfg.ctx_train,
    };
    let vision = eng.vision.is_some();
    let modalities = if vision { vec!["text", "image"] } else { vec!["text"] };
    let models = json!({"object":"list","data":[{
        "id":model,"object":"model","created":timestamp(),"owned_by":"loki-scribe",
        "meta":{"n_ctx":ctx,"n_ctx_train":train},"architecture":{"input_modalities":modalities}
    }]});
    let s = &defaults.sampling;
    let props = json!({
        "modalities":{"vision":vision},
        "default_generation_settings":{"n_ctx":ctx,"params":{
            "temperature":s.temperature,"top_k":s.top_k,"top_p":s.top_p,
            "min_p":s.min_p,"repeat_penalty":s.repeat_penalty
        }}
    });
    info!("Serving {model} at http://{} (OpenAI-compatible, /v1)", server.server_addr());
    let (tx, rx) = sync_channel(8);
    std::thread::spawn(move || {
        for req in server.incoming_requests() {
            if let Some(expected) = &auth {
                if !req.headers().iter().any(|h| h.field.equiv("Authorization") && h.value.as_str() == expected) {
                    let _ = reject(req, 401, "invalid or missing API key");
                    continue;
                }
            }
            let path = req.url().split('?').next().unwrap_or("");
            match (req.method(), path) {
                (&Method::Get, "/v1/models") => {
                    let _ = json_response(req, 200, models.clone());
                }
                (&Method::Get, "/props") => {
                    let _ = json_response(req, 200, props.clone());
                }
                (&Method::Get, "/health") => {
                    let _ = json_response(req, 200, json!({"status":"ok"}));
                }
                (&Method::Post, "/v1/chat/completions" | "/v1/completions") => {
                    let chat = path == "/v1/chat/completions";
                    if let Err(TrySendError::Full((req, _))) = tx.try_send((req, chat)) {
                        let _ = reject(req, 503, "generation queue full");
                    }
                }
                _ => {
                    let _ = reject(req, 404, "unknown endpoint");
                }
            }
        }
    });
    for (req, chat) in rx {
        if let Err(e) = complete(req, chat, eng, model, defaults, system) {
            info!("HTTP connection: {e}");
        }
    }
    Err(anyhow!("HTTP listener stopped"))
}

fn complete(mut req: Request, chat: bool, eng: &Engine, model: &str, defaults: &Params, system: Option<&str>) -> io::Result<()> {
    let mut body = Vec::new();
    req.as_reader().take(MAX_BODY + 1).read_to_end(&mut body)?;
    if body.len() as u64 > MAX_BODY {
        return reject(req, 413, "request exceeds 32 MiB");
    }
    let mut options: request::Request = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return reject(req, 400, &format!("invalid request: {e}")),
    };
    drop(body);
    let input = match options.prepare(eng, model, defaults, system, chat) {
        Ok(i) => i,
        Err(e) => return reject(req, 400, &format!("{e:#}")),
    };
    let gen = match eng.start_generation(input.params, input.pieces, input.images) {
        Ok(g) => g,
        Err(e) => return reject(req, 500, &format!("{e:#}")),
    };
    output::respond(req, model, chat, &options, gen, &input.stops)
}
