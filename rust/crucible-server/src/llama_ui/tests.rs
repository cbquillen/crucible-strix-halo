//! serve --llama-ui: the contract of the llama.cpp Web UI, through the handler without sockets or a model.
use super::*;
use crate::api::ServerDefaults;
use crate::conn::Conn;
use crate::error::{ApiError, Res};
use crate::handler::{Handler, Incoming};
use crate::request::Request;
use crate::service::{KeyGate, Log, ServiceOptions};
use crate::traits::{Backend, JobRef, StreamState, Tokenizer};
use crate::wire::Wire;
use crucible_chat::pyjson;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Reply {
    status: Vec<u16>,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    fn json(&self) -> Value {
        pyjson::loads(std::str::from_utf8(&self.body).unwrap()).unwrap()
    }
}

struct MemoryConn {
    reply: Arc<Mutex<Reply>>,
    body: Vec<u8>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        self.reply.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        self.reply.lock().unwrap().headers.push((name.into(), value.into()));
    }
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.reply.lock().unwrap().body.extend_from_slice(bytes);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        let n = n.min(self.body.len());
        Ok(self.body.drain(..n).collect())
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

struct NoLog;
impl Log for NoLog {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}

/// A backend of 4 sessions of 32768 tokens; nothing is ever submitted.
struct Engine;

impl Backend for Engine {
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        unreachable!("no request reaches the engine here")
    }
    fn context(&self) -> Value {
        Value::Int(32768)
    }
    fn session_counts(&self) -> Option<Value> {
        Some(Value::List(vec![Value::Int(0), Value::Int(4)]))
    }
}

impl Tokenizer for Engine {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, _: &str) -> bool {
        false
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        unreachable!()
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        unreachable!()
    }
    fn step(&self, _: &StreamState, _: i64) -> Res<String> {
        unreachable!()
    }
    fn decode(&self, _: &[i64]) -> Res<String> {
        unreachable!()
    }
}

struct Key;
impl KeyGate for Key {
    fn check(&self, headers: &Headers) -> Result<(), ApiError> {
        match headers.get("Authorization") {
            Some("Bearer secret") => Ok(()),
            _ => Err(ApiError::status("Send the API key.", 401)),
        }
    }
}

fn ui(page: Page) -> LlamaUi {
    LlamaUi { origins: vec![], page, chat_template: "{{ '<think>' }}{% if enable_thinking %}{% endif %}".into() }
}

fn service(ui: Option<LlamaUi>, key: bool) -> Service {
    let defaults =
        ServerDefaults { temperature: 1.0, top_k: 20, top_p: 0.95, max_tokens: MaxDefault::All, ..Default::default() };
    let opt = ServiceOptions {
        model: "flash-next".into(),
        defaults,
        default_thinking: true,
        max_body_mib: 1,
        llama_ui: ui.map(Arc::new),
        ..Default::default()
    };
    let engine = Arc::new(Engine);
    let gate: Option<Arc<dyn KeyGate>> = if key { Some(Arc::new(Key)) } else { None };
    Service::new(engine.clone(), engine, opt, gate, None, Arc::new(NoLog))
}

fn request(service: &Service, command: &str, path: &str, headers: &[(&str, &str)], body: &str) -> Reply {
    let reply = Arc::new(Mutex::new(Reply::default()));
    let mut items: Vec<(String, String)> = headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    if command == "POST" {
        items.push(("Content-Type".into(), "application/json".into()));
        items.push(("Content-Length".into(), body.len().to_string()));
    }
    let wire = Wire {
        conn: Box::new(MemoryConn { reply: reply.clone(), body: body.as_bytes().to_vec() }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(NoLog),
        canary: false,
        cors: vec![],
    };
    let incoming = Incoming { command: command.into(), path: path.into(), headers: Some(Headers::new(items)) };
    Handler::new(service, wire, incoming).dispatch();
    Arc::into_inner(reply).unwrap().into_inner().unwrap()
}

fn get(service: &Service, path: &str, headers: &[(&str, &str)]) -> Reply {
    request(service, "GET", path, headers, "")
}

/// A page build on disk: index.html, one hashed asset, a dot file, and a secret beside the root.
fn page_dir() -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!(
        "crucible-llama-ui-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("webui");
    std::fs::create_dir_all(root.join("_app/immutable")).unwrap();
    std::fs::write(root.join("index.html"), "<html>page</html>").unwrap();
    std::fs::write(root.join("_app/immutable/app.js"), "let x = 1;").unwrap();
    std::fs::write(root.join(".env"), "hidden").unwrap();
    std::fs::write(base.join("secret.txt"), "secret").unwrap();
    (base, root)
}

#[test]
fn the_flag_wins_over_the_environment_and_unset_is_off() {
    assert_eq!(resolve(None, None), Ok(false));
    assert_eq!(resolve(None, Some(" ")), Ok(false));
    assert_eq!(resolve(None, Some("1")), Ok(true));
    assert_eq!(resolve(None, Some("On")), Ok(true));
    assert_eq!(resolve(None, Some("0")), Ok(false));
    assert_eq!(resolve(Some("off"), Some("1")), Ok(false));
    assert_eq!(resolve(Some("on"), Some("0")), Ok(true));
    assert!(resolve(None, Some("maybe")).is_err());
}

#[test]
fn origins_split_on_commas() {
    let flags = vec!["http://a:1, http://b:2".to_string(), "http://c:3".to_string()];
    assert_eq!(origins(&flags), ["http://a:1", "http://b:2", "http://c:3"]);
}

#[test]
fn the_menu_levels_repeat_none_of_the_ui_words() {
    // The UI's menu: its own Default and Off entries, then these. A repeat is Svelte's each_key_duplicate (HTTP 500).
    let levels = effort_levels();
    assert_eq!(levels, ["minimal", "low", "medium", "high", "xhigh", "max"]);
    let mut menu = vec!["default", "off"];
    menu.extend(&levels);
    let mut unique = menu.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), menu.len());
}

#[test]
fn the_ui_fields_and_unlimited_max_tokens_are_dropped() {
    let body = pyjson::loads(
        r#"{"messages":[],"backend_sampling":false,"return_progress":true,"sse_ping_interval":30,
        "timings_per_token":true,"reasoning_control":"x","reasoning_format":"auto","max_tokens":-1,
        "reasoning_effort":"off","temperature":0.7}"#,
    )
    .unwrap();
    let out = strip_fields(body);
    let keys: Vec<&String> = out.as_dict().unwrap().keys().collect();
    assert_eq!(keys, ["messages", "reasoning_effort", "temperature"]);
    let kept =
        strip_fields(pyjson::loads(r#"{"max_tokens":100,"chat_template_kwargs":{"return_progress":1}}"#).unwrap());
    assert_eq!(pyjson::dumps(&kept), r#"{"max_tokens": 100, "chat_template_kwargs": {"return_progress": 1}}"#);
}

#[test]
fn the_request_body_drops_the_ui_fields_in_strict_mode_too() {
    let mut on = service(Some(ui(Page::None)), false);
    on.opt.lenient_fields = false;
    let body = pyjson::loads(r#"{"messages":[],"timings_per_token":true}"#).unwrap();
    let out = crate::lenient::request_body(&on, body.clone(), None).unwrap();
    assert!(out.get("timings_per_token").is_none());
    let mut off = service(None, false);
    off.opt.lenient_fields = false;
    let out = crate::lenient::request_body(&off, body, None).unwrap();
    assert!(out.get("timings_per_token").is_some());
}

#[test]
fn origins_are_loopback_http_by_default_or_exactly_the_flag_list() {
    for origin in ["http://localhost:5173", "http://127.0.0.1", "http://[::1]:8080", "HTTP://LocalHost:1/"] {
        assert_eq!(origin_allowed(Some(origin), &[]).as_deref(), Some(origin), "{origin}");
    }
    for origin in [
        "https://localhost:5173",
        "http://example.com",
        "http://localhost.example.com",
        "http://localhost:99999",
        "http://localhost:x",
        "http://user@localhost",
        "http://localhost/path",
        "http://[::1",
        "null",
        "",
    ] {
        assert_eq!(origin_allowed(Some(origin), &[]), None, "{origin}");
    }
    let list = vec!["http://ui.lan:8080".to_string()];
    assert!(origin_allowed(Some("http://UI.lan:8080"), &list).is_some());
    assert!(origin_allowed(Some("http://ui.lan:8081"), &list).is_none());
    assert!(origin_allowed(Some("http://localhost:8080"), &list).is_none());
}

#[test]
fn static_names_never_leave_the_build() {
    assert_eq!(relative_name("/").as_deref(), Some(""));
    assert_eq!(relative_name("/_app//./x.js").as_deref(), Some("_app/x.js"));
    assert_eq!(relative_name("/%5fapp/x.js").as_deref(), Some("_app/x.js"));
    for path in ["/../secret.txt", "/%2e%2e/secret.txt", "/.env", "/a/%00", "/a\\b", "/%zz", "/%ff"] {
        assert_eq!(relative_name(path), None, "{path}");
    }
    let (base, root) = page_dir();
    let page = Page::Dir(root.clone());
    assert!(find(&page, "/../secret.txt", true).is_none(), "a traversal gets no page either");
    assert!(find(&page, "/chat/x", true).is_some_and(|f| &*f.body == b"<html>page</html>"));
    assert!(find(&page, "/../secret.txt", false).is_none());
    assert!(find(&page, "/.env", false).is_none());
    assert!(find(&page, "/_app", false).is_none(), "a directory is no answer");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(base.join("secret.txt"), root.join("link.txt")).unwrap();
        assert!(find(&page, "/link.txt", false).is_none(), "a symlink out of the build");
    }
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn props_answers_what_the_ui_reads() {
    let s = service(Some(ui(Page::None)), false);
    let reply = get(&s, "/props", &[]);
    assert_eq!(reply.status, [200]);
    let props = reply.json();
    assert_eq!(props.get("role").and_then(Value::as_str), Some("model"));
    assert_eq!(js(props.get("total_slots")), 4.to_string());
    assert!(props.get("chat_template").and_then(Value::as_str).unwrap().contains("<think>"));
    let slots = props.get("slots").and_then(Value::as_list).unwrap();
    assert_eq!(slots.len(), 4);
    assert_eq!(js(slots[3].get("n_ctx")), 32768.to_string());
    assert_eq!(js(slots[0].get("speculative")), true.to_string());
    let settings = props.get("default_generation_settings").unwrap();
    assert_eq!(js(settings.get("n_ctx")), 32768.to_string());
    let params = settings.get("params").unwrap();
    assert_eq!(js(params.get("temperature")), "1.0");
    assert_eq!(js(params.get("top_k")), 20.to_string());
    assert_eq!(js(params.get("max_tokens")), UNLIMITED.to_string());
    let levels = props.get("chat_template_caps").and_then(|c| c.get("reasoning_effort_levels")).unwrap();
    assert_eq!(pyjson::dumps(levels), r#"["minimal", "low", "medium", "high", "xhigh", "max"]"#);
    let ui_settings = props.get("ui_settings").unwrap();
    assert_eq!(js(ui_settings.get("excludeReasoningFromContext")), true.to_string());
    assert_eq!(js(props.get("modalities").and_then(|m| m.get("vision"))), false.to_string());
}

#[test]
fn tools_and_lookup_answer_empty_arrays() {
    let s = service(Some(ui(Page::None)), false);
    let reply = get(&s, "/tools", &[]);
    assert_eq!((reply.status.as_slice(), reply.body.as_slice()), (&[200][..], &b"[]"[..]));
    let reply = request(&s, "POST", "/v1/streams/lookup", &[], r#"{"ids":["a"]}"#);
    assert_eq!((reply.status.as_slice(), reply.body.as_slice()), (&[200][..], &b"[]"[..]));
}

#[test]
fn off_keeps_the_routes_and_answers_of_the_api() {
    let s = service(None, false);
    assert_eq!(get(&s, "/props", &[]).status, [404]);
    assert_eq!(get(&s, "/tools", &[]).status, [404]);
    assert_eq!(get(&s, "/", &[("Accept", "text/html")]).status, [404]);
    assert_eq!(request(&s, "POST", "/v1/streams/lookup", &[], "{}").status, [404]);
    let reply = request(&s, "OPTIONS", "/v1/chat/completions", &[("Origin", "http://localhost:5173")], "");
    assert_eq!(reply.status, [501]);
    assert_eq!(reply.header("Access-Control-Allow-Origin"), None);
}

#[test]
fn the_preflight_and_every_reply_carry_cors_for_an_allowed_origin() {
    let s = service(Some(ui(Page::None)), false);
    let origin = [("Origin", "http://localhost:5173")];
    let reply = request(&s, "OPTIONS", "/v1/chat/completions", &origin, "");
    assert_eq!(reply.status, [204]);
    assert_eq!(reply.header("Access-Control-Allow-Origin"), Some("http://localhost:5173"));
    assert!(reply.header("Access-Control-Allow-Headers").unwrap().contains("Authorization"));
    assert!(reply.body.is_empty());
    let reply = get(&s, "/props", &origin);
    assert_eq!(reply.header("Access-Control-Allow-Origin"), Some("http://localhost:5173"));
    let reply = get(&s, "/v1/nothing", &origin);
    assert_eq!(reply.status, [404]);
    assert_eq!(reply.header("Vary"), Some("Origin"));
    let other = [("Origin", "http://evil.example")];
    assert_eq!(request(&s, "OPTIONS", "/v1/chat/completions", &other, "").status, [501]);
    assert_eq!(get(&s, "/props", &other).header("Access-Control-Allow-Origin"), None);
}

#[test]
fn the_page_answers_before_the_key_and_the_api_after_it() {
    let (base, root) = page_dir();
    let s = service(Some(ui(Page::Dir(root))), true);
    let html = [("Accept", "text/html,application/xhtml+xml")];
    let reply = get(&s, "/", &html);
    assert_eq!(reply.status, [200]);
    assert_eq!(reply.header("Content-Type"), Some("text/html; charset=utf-8"));
    assert_eq!(reply.header("Cache-Control"), Some("no-cache"));
    assert_eq!(reply.body, b"<html>page</html>");
    let reply = get(&s, "/_app/immutable/app.js", &[]);
    assert_eq!(reply.header("Content-Type"), Some("text/javascript; charset=utf-8"));
    assert_eq!(reply.header("Content-Length"), Some("10"));
    assert!(reply.header("Cache-Control").unwrap().contains("immutable"));
    // A UI route survives a reload; an API client gets its 404 (here the key check comes first: 401).
    assert_eq!(get(&s, "/chat/abc", &html).body, b"<html>page</html>");
    assert_eq!(get(&s, "/chat/abc", &[]).status, [401]);
    // An API route never answers the page, and the API keeps its key.
    assert_eq!(get(&s, "/v1/models", &html).status, [401]);
    assert_eq!(get(&s, "/v1/nothing/here", &html).status, [401]);
    assert_eq!(get(&s, "/props", &[]).status, [401]);
    assert_eq!(get(&s, "/props", &[("Authorization", "Bearer secret")]).status, [200]);
    assert_eq!(request(&s, "POST", "/v1/streams/lookup", &[], "{}").status, [401]);
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn the_start_line_names_the_page() {
    let line = startup_line(&ui(Page::Dir("/srv/webui".into())));
    assert!(line.contains("/srv/webui") && line.contains("timings_per_token"), "{line}");
    assert!(startup_line(&ui(Page::None)).contains("no page"));
}

#[test]
fn a_missing_static_directory_is_an_error() {
    assert!(page(Some("/nonexistent/crucible-webui")).unwrap_err().contains("names no directory"));
    assert_eq!(page(Some("off")), Ok(Page::None));
}

/// A value as its JSON text: `Value` has no `PartialEq`.
fn js(value: Option<&Value>) -> String {
    value.map(pyjson::dumps).unwrap_or_default()
}

#[test]
fn the_embedded_build_serves_its_page_when_there_is_one() {
    if !embedded_available() {
        assert_eq!(page(None), Ok(Page::None));
        assert!(find(&Page::Embedded, "/", true).is_none());
        return;
    }
    assert_eq!(page(None), Ok(Page::Embedded));
    let index = find(&Page::Embedded, "/", true).unwrap();
    assert!(std::str::from_utf8(&index.body).unwrap().contains("<html"));
    assert_eq!(index.content_type, "text/html; charset=utf-8");
    assert_eq!(&*find(&Page::Embedded, "/config.json", false).unwrap().body, b"{\"server\": \"\"}\n");
    assert!(find(&Page::Embedded, "/../index.html", true).is_none());
}
