//! serve --llama-ui (CRUCIBLE_LLAMA_UI): enough of the llama.cpp server's own contract for its Web UI (the llama-chat
//! bundle).
//!
//! The UI is OpenAI-compatible for the reply path and needs a few things that no OpenAI server has:
//!
//! - GET /props. Without it the UI shows "Server unavailable" and disables the composer. This answers the fields the
//!   UI reads (chat_template, total_slots, default_generation_settings, modalities, chat_template_caps, ui_settings)
//!   and nothing else.
//! - GET /tools and POST /v1/streams/lookup, which the UI calls on load: both answer an empty JSON array.
//! - CORS. Served by this server (the usual case) the page is same-origin and no CORS is involved, but a page served
//!   elsewhere comes from another origin, so OPTIONS answers the preflight and every reply to an allowed Origin
//!   carries the headers.
//! - Six llama.cpp-only fields on every chat request. [strip_fields] drops them, as none can change the tokens here,
//!   and drops the UI's max_tokens -1 ("no limit"), so the server default applies.
//! - The page itself: the build that `make webui` writes is embedded in the binary (build.rs), or served from
//!   `--llama-ui-static DIR`. The UI posts to the relative URL ./v1/chat/completions, so a page hosted elsewhere posts
//!   to its own origin: serving the page from this server is what makes it work with no proxy in front.
//!
//! The sampling defaults need nothing here: Flash-Next and Qwen4 already default to the vendor's recommended values
//! (cli/defaults.rs), which the UI then uses, as it sends no sampling field its user has not set.
//!
//! With the flag off (the default) ServiceOptions.llama_ui is None and the server keeps the routes and the 404 and 501
//! answers it has without this module.
use crate::api::{MaxDefault, EFFORT_WORDS};
use crate::conn::Headers;
use crate::dict;
use crate::service::Service;
use crucible_chat::{Dict, Value};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/webui.rs"));
}

pub const ENV: &str = "CRUCIBLE_LLAMA_UI";
pub const PROPS_PATH: &str = "/props";
pub const TOOLS_PATH: &str = "/tools";
pub const LOOKUP_PATH: &str = "/v1/streams/lookup";
/// The llama.cpp-only chat fields the UI adds to every request. None changes the tokens Crucible produces: what they
/// ask for (progress events, per-token timings, llama.cpp's own backend sampler and reasoning parser) is not part of
/// the OpenAI shape the UI reads here, so the honest answer is to ignore them, not to fail the request.
pub const DROPPED: [&str; 6] = [
    "backend_sampling",
    "return_progress",
    "sse_ping_interval",
    "timings_per_token",
    "reasoning_control",
    "reasoning_format",
];
/// The UI's max_tokens for "no limit" (its help text: "Use -1 for infinite").
pub const UNLIMITED: i64 = -1;
/// The UI's reasoning menu is its own "default" and "off" entries followed by /props reasoning_effort_levels, keyed by
/// the word: a level that repeats one of its own is a duplicate key, and Svelte fails the page with HTTP 500 when the
/// menu opens. "none" is not a word the UI knows. Both stay request words (api::EFFORT_WORDS).
const MENU_WORDS: [&str; 3] = ["default", "off", "none"];
/// The Origin hosts a local UI is served from. An https or site origin is never allowed by default: a key-less local
/// inference server that any web page could drive is not a safe default.
const LOCAL_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "::1"];
/// SvelteKit hashes the names under this prefix, so such a file never changes and a browser may keep it forever.
const IMMUTABLE_PREFIX: &str = "_app/immutable/";
const INDEX: &str = "index.html";

/// Where the page comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Page {
    /// The API only: --llama-ui-static off, or a binary built without `make webui`.
    None,
    /// The build embedded in this binary.
    Embedded,
    /// --llama-ui-static DIR
    Dir(PathBuf),
}

/// The settings of serve --llama-ui on.
#[derive(Clone, Debug)]
pub struct LlamaUi {
    /// The Origins the CORS headers allow (exact, ignoring case); empty: any http origin on a loopback host.
    pub origins: Vec<String>,
    pub page: Page,
    /// The checkpoint's Jinja chat template: the UI reads it to show its thinking and tool controls.
    pub chat_template: String,
}

/// The mode: the flag ("on" or "off") wins over CRUCIBLE_LLAMA_UI; unset or empty is off. The same shape as
/// lenient::resolve, so a launcher can turn the mode on through the environment of the unit it writes.
pub fn resolve(flag: Option<&str>, env: Option<&str>) -> Result<bool, String> {
    if let Some(flag) = flag {
        return Ok(flag == "on");
    }
    let value = env.unwrap_or("").trim().to_ascii_lowercase();
    match value.as_str() {
        "" => Ok(false),
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => Err(format!("{ENV} must be 1 or 0 (on, off, true, false).")),
    }
}

/// The --llama-ui-origin values: each flag may hold a comma-separated list.
pub fn origins(flags: &[String]) -> Vec<String> {
    flags.iter().flat_map(|f| f.split(',')).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

/// The page of --llama-ui-static: None (the flag unset) is the embedded build when there is one. A directory the
/// operator names must exist, because a typo would silently leave them with no page.
pub fn page(flag: Option<&str>) -> Result<Page, String> {
    match flag {
        Some("off") => Ok(Page::None),
        Some(dir) => {
            let path = Path::new(dir);
            let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
            if !path.is_dir() {
                return Err(format!("--llama-ui-static names no directory: {}", path.display()));
            }
            Ok(Page::Dir(path))
        }
        None if embedded_available() => Ok(Page::Embedded),
        None => Ok(Page::None),
    }
}

/// True when this binary was built with the Web UI in it.
pub fn embedded_available() -> bool {
    !embedded::FILES.is_empty()
}

/// The reasoning levels of /props: the server's effort words without the UI's own menu entries.
pub fn effort_levels() -> Vec<&'static str> {
    EFFORT_WORDS.iter().copied().filter(|w| !MENU_WORDS.contains(w)).collect()
}

/// The chat or completion body without the UI-only fields. Only the top level changes: messages and
/// chat_template_kwargs keep their strict checks (lenient.rs has the same rule).
pub fn strip_fields(body: Value) -> Value {
    let Value::Dict(mut d) = body else { return body };
    d.retain(|k, _| !DROPPED.contains(&k.as_str()));
    if matches!(d.get("max_tokens"), Some(Value::Int(n)) if *n == UNLIMITED) {
        d.shift_remove("max_tokens");
    }
    Value::Dict(d)
}

/// The slot list of /props: one idle slot per engine session. The UI shows the count and reads n_ctx from a slot.
fn slots(context: i64, sessions: i64) -> Value {
    Value::List(
        (0..sessions)
            .map(|i| {
                Value::Dict(dict! {"id" => i, "index" => i, "state" => "idle", "processing" => false,
                "speculative" => true, "n_ctx" => context})
            })
            .collect(),
    )
}

/// /props default_generation_settings.params: the server defaults, which the UI shows as its own and then leaves out
/// of each request. max_tokens is the UI's key (n_predict is llama.cpp's own); "max" is the UI's -1, "no limit".
fn default_params(service: &Service) -> Dict {
    let defaults = &service.opt.defaults;
    let defaults = match (&defaults.non_thinking, service.default_thinking()) {
        (Some(off), false) => off.as_ref(),
        _ => defaults,
    };
    let count = match defaults.max_tokens {
        MaxDefault::All => UNLIMITED,
        MaxDefault::Count(n) => n,
    };
    dict! {"temperature" => defaults.temperature, "top_k" => defaults.top_k, "top_p" => defaults.top_p,
    "min_p" => defaults.min_p, "max_tokens" => count, "n_predict" => count}
}

/// The /props body, in the shape the UI reads. A field the UI does not read is not here.
pub fn props(service: &Service, ui: &LlamaUi) -> Value {
    let context = service.context().unwrap_or(0).max(0);
    let sessions = match service.backend.session_counts() {
        Some(Value::List(l)) => match l.get(1) {
            Some(Value::Int(n)) => (*n).max(0),
            _ => 0,
        },
        _ => 0,
    };
    let version = crate::version::server_version();
    let model = service.opt.model.as_str();
    let levels: Vec<Value> = effort_levels().into_iter().map(Value::str).collect();
    let vision = service.opt.vision.is_some();
    Value::Dict(dict! {
        "model_path" => model, "model_filename" => model, "model_type" => "crucible",
        "model_description" => format!("Crucible {version}"), "model_author" => "crucible",
        // Not "router": the UI then uses the one model of this server and never calls /models.
        "role" => "model",
        "chat_template" => ui.chat_template.as_str(),
        "tokenizer.ggml.pre" => "crucible",
        "build_info" => Value::Dict(dict! {"build" => 0i64, "number" => 0i64, "runner" => "crucible",
            "version" => version.as_str(), "commit" => crate::version::server_commit()}),
        "total_slots" => sessions, "slots" => slots(context, sessions),
        "default_generation_settings" => Value::Dict(dict! {"n_ctx" => context,
            "params" => Value::Dict(default_params(service))}),
        "chat_template_caps" => Value::Dict(dict! {"reasoning_effort_levels" => levels}),
        "read_only_vocab" => true, "cors_proxy_enabled" => false,
        // The UI applies these on a first visit and on "Reset to Default"; its settings page still changes them.
        // excludeReasoningFromContext: earlier answers go back without their reasoning (the model card's
        // preserve_thinking false). In a chat the old reasoning soon fills most of the context, and a misreading in it
        // repeats on every later turn.
        "ui_settings" => Value::Dict(dict! {"excludeReasoningFromContext" => true}),
        "modalities" => Value::Dict(dict! {"vision" => vision, "audio" => false, "video" => false, "tts" => false,
            "stt" => false, "embedding" => false, "rerank" => false, "ocr" => false}),
        "capabilities" => Value::List(vec![]),
    })
}

/// The host of an http Origin ("http://host[:port]"), lowercased and without IPv6 brackets, or None for anything a
/// browser would not send as the Origin of an http page.
fn origin_host(origin: &str) -> Option<String> {
    if !origin.is_ascii() || origin.len() < 8 || !origin[..7].eq_ignore_ascii_case("http://") {
        return None;
    }
    let rest = origin[7..].strip_suffix('/').unwrap_or(&origin[7..]);
    if rest.is_empty() || rest.contains(['/', '?', '#', '@', ' ', '\\']) {
        return None;
    }
    let (host, port) = if let Some(v6) = rest.strip_prefix('[') {
        let (host, after) = v6.split_once(']')?;
        match after {
            "" => (host, None),
            _ => (host, Some(after.strip_prefix(':')?)),
        }
    } else {
        match rest.rsplit_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (rest, None),
        }
    };
    if let Some(port) = port {
        if port.is_empty()
            || port.len() > 5
            || !port.bytes().all(|b| b.is_ascii_digit())
            || port.parse::<u32>().ok()? > 65535
        {
            return None;
        }
    }
    if host.is_empty() || host.contains([':', '[', ']']) && !rest.starts_with('[') {
        return None;
    }
    Some(host.to_ascii_lowercase())
}

/// The Origin to echo back, or None. No --llama-ui-origin: any http origin on a loopback host, any port. With the
/// flag's list: an exact match of scheme, host and port (http://localhost:8080), ignoring case.
pub fn origin_allowed(origin: Option<&str>, origins: &[String]) -> Option<String> {
    let origin = origin.filter(|o| !o.is_empty())?;
    let host = origin_host(origin)?;
    let allowed = if origins.is_empty() {
        LOCAL_HOSTS.contains(&host.as_str())
    } else {
        origins.iter().any(|o| o.eq_ignore_ascii_case(origin))
    };
    allowed.then(|| origin.to_string())
}

/// The CORS headers of a request: none without an Origin this mode allows.
pub fn cors_headers(ui: &LlamaUi, headers: Option<&Headers>) -> Vec<(String, String)> {
    let Some(origin) = origin_allowed(headers.and_then(|h| h.get("Origin")), &ui.origins) else { return vec![] };
    [
        ("Access-Control-Allow-Origin", origin.as_str()),
        ("Vary", "Origin"),
        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
        ("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Requested-With"),
        ("Access-Control-Max-Age", "600"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

/// A file of the page, ready to send.
pub struct StaticFile {
    pub body: Cow<'static, [u8]>,
    pub content_type: &'static str,
    pub cache_control: &'static str,
}

/// The type of a file by its extension. A module script the browser will not run as JavaScript leaves a blank page,
/// so the types a SvelteKit build needs are named here.
fn content_type(name: &str) -> &'static str {
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "webmanifest" => "application/manifest+json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "wasm" => "application/wasm",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "txt" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// %XX decoding of a URL path; None for a bad escape or a result that is not UTF-8.
fn percent_decode(path: &str) -> Option<String> {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = path.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// The relative file name this URL path names ("" for the root, which names the page), or None. Nothing outside the
/// build is ever named: the decoded path holds no NUL, no backslash and no "..", and no segment starts with a dot.
fn relative_name(path: &str) -> Option<String> {
    let decoded = percent_decode(path)?;
    if decoded.contains(['\0', '\\']) {
        return None;
    }
    let parts: Vec<&str> = decoded.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if parts.iter().any(|p| p.starts_with('.')) {
        return None;
    }
    Some(parts.join("/"))
}

fn read(page: &Page, name: &str) -> Option<Cow<'static, [u8]>> {
    match page {
        Page::None => None,
        Page::Embedded => embedded::FILES.iter().find(|(n, _)| *n == name).map(|(_, b)| Cow::Borrowed(*b)),
        Page::Dir(root) => {
            // The real path must stay under the root, which refuses a symlink out of it too. A directory is no answer.
            let base = std::fs::canonicalize(root).ok()?;
            let target = std::fs::canonicalize(base.join(name)).ok()?;
            if !target.starts_with(&base) || !target.is_file() {
                return None;
            }
            std::fs::read(target).ok().map(Cow::Owned)
        }
    }
}

/// The file of the page that a GET of this path answers, or None. navigation: the request is a browser opening a page
/// (Accept names text/html), so a path with no file answers the page itself and a UI route survives a reload. An API
/// client asking for a route this server does not have still gets its 404, never an HTML page with a 200.
pub fn find(page: &Page, path: &str, navigation: bool) -> Option<StaticFile> {
    let name = relative_name(path)?;
    let name = if name.is_empty() { INDEX.to_string() } else { name };
    let (name, body) = match read(page, &name) {
        Some(body) => (name, body),
        None if navigation => (INDEX.to_string(), read(page, INDEX)?),
        None => return None,
    };
    let cache_control =
        if name.starts_with(IMMUTABLE_PREFIX) { "public, max-age=31536000, immutable" } else { "no-cache" };
    Some(StaticFile { body, content_type: content_type(&name), cache_control })
}

/// The start line, so the operator sees that a browser can drive this server.
pub fn startup_line(ui: &LlamaUi) -> String {
    let served = match &ui.page {
        Page::Embedded => format!(", serving the Web UI built into this binary ({} files)", embedded::FILES.len()),
        Page::Dir(dir) => format!(", serving the Web UI from {}", dir.display()),
        Page::None if embedded_available() => ", no page (--llama-ui-static off)".to_string(),
        Page::None => ", no page: this binary has no Web UI build (make webui, then make crucible)".to_string(),
    };
    format!("llama.cpp Web UI support: on (GET /props{served}; ignored request fields: {}).", DROPPED.join(", "))
}

#[cfg(test)]
mod tests;
