"""serve --llama-ui (CRUCIBLE_LLAMA_UI): enough of the llama.cpp server's own contract for its Web UI (the llama-chat bundle).

The bundle is OpenAI-compatible for the reply path and needs three things that no OpenAI server has:

- GET /props. Without it the UI shows "Server unavailable" and disables the composer. This answers the fields the UI
  reads (chat_template, total_slots, default_generation_settings, modalities, chat_template_caps) and nothing else.
- CORS. The bundle is a static build; served by this server (the usual case) the page is same-origin and no CORS is
  involved, but a page built elsewhere comes from another origin, so OPTIONS answers the preflight and send_response
  adds the headers to every reply of an allowed Origin.
- Six llama.cpp-only fields on every chat request. strip_fields drops the ones that cannot change the tokens here and
  maps the one word the UI spells differently (reasoning_effort "off" is api.EFFORTS' "none").

The bundle is served from Config.static (server/webui, which make webui builds from llama.cpp's source): the UI asks
for its chat endpoint with the relative URL ./v1/chat/completions, so a page hosted anywhere else posts to its own
origin, not to this server.

Every path literal lives in this module on purpose: tests/test_api_key.py RouteTableTest reads the literals of
server/http.py, and these are not routes of the API. With the flag off (the default) service.llama_ui is None and
every entry point here is inert.
"""
import os
from urllib.parse import unquote, urlsplit
from .api import EFFORTS, MAX_ALL, ApiError
from .version import server_commit, server_version

PROPS_PATH = "/props"
TOOLS_PATH = "/tools"
LOOKUP_PATH = "/v1/streams/lookup"
# server/webui: the llama-chat static build that make webui (tools/build_webui.sh) writes; not in git. INDEX_FILE is the
# SPA entry point.
WEBUI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui")
INDEX_FILE = "index.html"
# The types a SvelteKit build needs named here rather than by mimetypes: .mjs and .webmanifest have no type on some
# hosts, and a module script the browser will not run as JavaScript leaves a blank page.
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".webmanifest": "application/manifest+json", ".map": "application/json",
    ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon",
    ".wasm": "application/wasm", ".woff": "font/woff", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8",
}
# SvelteKit hashes the names under this prefix, so a file never changes and a browser may keep it forever.
IMMUTABLE_PREFIX = "/_app/immutable/"
# The llama.cpp-only chat fields the UI adds to every request. None changes the tokens Crucible produces: what they
# would ask for (progress events, per-token timings, llama.cpp's own backend sampler) is not part of the OpenAI shape
# the UI reads here, so the honest answer is to ignore them, not to fail the request.
DROPPED = ("backend_sampling", "return_progress", "sse_ping_interval", "timings_per_token", "reasoning_control",
           "reasoning_format")
# A reasoning_effort word of the UI that api.EFFORTS spells differently. The UI's menu has "off"; the server's word
# for thinking off is "none".
EFFORT_WORDS = {"off": "none"}
# The server defaults with the flag on, for every one the operator did not set: the UI sends no sampling field until its
# user changes one, so these are what a chat in the browser gets. Qwen's recommended thinking-mode sampling (model card
# of Qwen3.8-Flash-Next, "Best Practices"; server/README.md), not greedy. A Qwen4 checkpoint keeps its own card values.
SAMPLING = dict(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, presence_penalty=0.0)
# The UI settings this server sets for a new browser, through /props ui_settings (llama.cpp's own way for a server to
# set them: the UI applies them on the first visit and on "Reset to Default", and its settings page still changes them).
# excludeReasoningFromContext: the UI sends the earlier answers without their reasoning, the effect of the model card's
# preserve_thinking=False (the card keeps it by default, for agents). In a chat the old reasoning soon fills most of the
# context (a 30K-token chat of six turns was three quarters reasoning), and a misreading in it repeats on every later
# turn. The API default (keep what the client sends) is not changed.
UI_SETTINGS = dict(excludeReasoningFromContext=True)
# The UI's max_tokens for "no limit" (its help text: "Use -1 for infinite"). The field is dropped, so the server default
# applies: all the context room, unless --default-max-tokens names a count.
UNLIMITED = -1
ENV = "CRUCIBLE_LLAMA_UI"
TRUE, FALSE = ("1", "on", "true", "yes"), ("0", "off", "false", "no")
DEFAULT = False  # no flag and no (or an empty) environment variable: off, as it is without this feature
# The Origin schemes and hosts a local UI build is served from. An https or site origin is never allowed by default:
# a key-less local inference server that any web page could drive is not a safe default.
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
# The UI's reasoning-effort menu is its own "default" and "off" entries followed by these levels, keyed by the word: a
# level that repeats one of its own (the server's "off") is a duplicate key, and Svelte fails the page with HTTP 500
# when the menu opens. "none" is not a word the UI knows. Both stay request words (EFFORT_WORDS, api.EFFORTS).
MENU_WORDS = ("default", "off")
EFFORT_LEVELS = tuple(word for word in EFFORTS if word != "none" and word not in MENU_WORDS)


class Config:
    """serve --llama-ui: the origins the UI may come from (empty: any loopback http origin) and the build it is
    served from (None: the API only, no page)."""

    def __init__(self, origins=(), static=None):
        self.origins = tuple(origins)
        self.static = static


def resolve(flag, environ):
    """The mode: the flag ("on" or "off") wins over CRUCIBLE_LLAMA_UI; unset or empty is DEFAULT (off). The same shape
    as lenient.resolve, so an operator who knows one knows the other, and the launcher (./crucible) can turn the mode
    on through the environment of the unit it writes: it saves only its own keys in .crucible/config.json and
    rewrites serve.sh and the unit file, so neither is a place to add a server flag by hand."""
    if flag is not None:
        return flag == "on"
    value = environ.get(ENV, "").strip().lower()
    if not value:
        return DEFAULT
    if value in TRUE or value in FALSE:
        return value in TRUE
    raise ValueError(f"{ENV} must be 1 or 0 (on, off, true, false).")


def strip_fields(body):
    """The chat or completion body without the UI-only fields, with the UI's effort word mapped. Only the top level
    changes: messages and chat_template_kwargs keep their strict checks (server/lenient.py has the same rule)."""
    if not isinstance(body, dict):
        return body
    out = {key: value for key, value in body.items() if key not in DROPPED}
    if out.get("max_tokens") == UNLIMITED and type(out["max_tokens"]) is int:
        del out["max_tokens"]
    word = out.get("reasoning_effort")
    if isinstance(word, str) and word in EFFORT_WORDS:
        out["reasoning_effort"] = EFFORT_WORDS[word]
    return out


def slots(context, sessions):
    """The slot list of /props: one idle slot per engine session. The UI shows the count and reads n_ctx from a slot."""
    return [dict(id=index, index=index, state="idle", processing=False, speculative=True, n_ctx=context)
            for index in range(sessions)]


def default_params(defaults):
    """The params of /props default_generation_settings: the server defaults, which the UI shows as its own and then
    leaves out of each request. max_tokens is the UI's key (n_predict is llama.cpp's own, kept for other readers);
    MAX_ALL is the UI's -1, "no limit"."""
    count = UNLIMITED if defaults.max_tokens == MAX_ALL else defaults.max_tokens
    return dict(temperature=defaults.temperature, top_k=defaults.top_k, top_p=defaults.top_p, min_p=defaults.min_p,
                max_tokens=count, n_predict=count)


def props(service):
    """The /props body of this server, in the shape the UI reads. A field the UI does not read is not here."""
    context = getattr(service.backend, "context", None)
    counts = getattr(service.backend, "session_counts", None)
    sessions = counts()[1] if callable(counts) else None
    context = context if type(context) is int else 0
    sessions = sessions if type(sessions) is int else 0
    template = getattr(getattr(service.tokenizer, "template", None), "source", "")
    return {
        "model_path": service.model, "model_filename": service.model, "model_type": "crucible",
        "model_description": f"Crucible {server_version()}", "model_author": "crucible",
        "role": "model",  # not "router": the UI then uses the one model of this server and never calls /models
        "chat_template": template,  # the UI reads it for thinking and tool support
        "tokenizer.ggml.pre": "crucible",
        "build_info": dict(build=0, number=0, runner="crucible", version=server_version(), commit=server_commit()),
        "total_slots": sessions, "slots": slots(context, sessions),
        "default_generation_settings": dict(n_ctx=context, params=default_params(service.defaults)),
        "chat_template_caps": dict(reasoning_effort_levels=list(EFFORT_LEVELS)),
        "read_only_vocab": True, "cors_proxy_enabled": False, "ui_settings": dict(UI_SETTINGS),
        "modalities": dict(vision=bool(service.vision), audio=False, video=False, tts=False, stt=False,
                           embedding=False, rerank=False, ocr=False),
        "capabilities": [],
    }


def origin_allowed(origin, config):
    """The Origin to echo back, or None. config.origins empty: any http origin on a loopback host, any port.
    With the flag's list, an exact match of scheme, host and port (http://localhost:8080) is required."""
    if not isinstance(origin, str) or not origin:
        return None
    try:
        parts = urlsplit(origin)
        port = parts.port  # a bad port raises: an Origin a browser would never send
    except ValueError:
        return None
    if parts.scheme != "http" or not parts.hostname or parts.path not in ("", "/"):
        return None
    if config.origins:
        return origin if origin.lower() in {value.lower() for value in config.origins} else None
    return origin if parts.hostname.strip("[]").lower() in LOCAL_HOSTS else None


def enabled(service):
    """True when serve --llama-ui is on. Every entry point here is inert without it, so the server keeps the route
    set (and the 404 and 501 answers) it has without the flag."""
    return getattr(service, "llama_ui", None) is not None


def cors_headers(handler, service):
    """The CORS headers of this request, or none when the flag is off or the Origin is not one it allows."""
    config = getattr(service, "llama_ui", None)
    if config is None:
        return {}
    origin = origin_allowed(handler.headers.get("Origin") if handler.headers else None, config)
    if origin is None:
        return {}
    return {"Access-Control-Allow-Origin": origin, "Vary": "Origin",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Requested-With",
            "Access-Control-Max-Age": "600"}


def handle_options(handler, service):
    """OPTIONS: the CORS preflight of the Web UI, which carries no body and no key. A disallowed Origin gets the 501
    that every other method gets."""
    if not enabled(service) or not cors_headers(handler, service):
        raise ApiError("This method is not supported. Use GET or POST.", status=501)
    handler.send_response(204)  # send_response adds the CORS headers; a 204 must carry no body
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True


def static_path(root, path):
    """The file under root that this URL path names, or None. Nothing outside root is ever named: the decoded path
    must hold no NUL and no "..", no segment may start with a dot, and the real path must stay under root, which
    refuses a symlink out of it the same way. A directory is not an answer: nothing here lists one. The root itself
    names the page."""
    decoded = unquote(path)
    if "\x00" in path or "\x00" in decoded or "\\" in path:  # realpath raises on an embedded NUL
        return None
    parts = [part for part in decoded.split("/") if part not in ("", ".")]
    if any(part == ".." or part.startswith(".") for part in parts):
        return None
    base = os.path.realpath(root)
    target = os.path.realpath(os.path.join(base, *parts)) if parts else os.path.join(base, INDEX_FILE)
    if target != base and not target.startswith(base + os.sep):
        return None
    return target if os.path.isfile(target) else None


def is_navigation(handler):
    """True when this GET is a browser opening a page, not a client calling the API. The SPA fallback (an unknown
    path answers index.html, so a UI route survives a reload) applies only to the first: an API client that asks for
    a route this server does not have still gets its 404, never an HTML page with a 200."""
    return "text/html" in (handler.headers.get("Accept") or "")


def serve_static(handler, service, path):
    """GET of the Web UI page or one of its files. True when this handler answered.

    The files carry no secret, so they answer before authorize(): a browser cannot put an Authorization header on a
    <script src>, and the UI would never load with --api-key set. The calls the page then makes to the API do carry
    the key (the UI has a field for it), so the gate stays on everything that reads the model.
    """
    root = getattr(getattr(service, "llama_ui", None), "static", None)
    if not root or not os.path.isdir(root):
        return False
    target = static_path(root, path)
    if target is None and is_navigation(handler):
        target = static_path(root, "/" + INDEX_FILE)
    if target is None:
        return False
    try:
        with open(target, "rb") as handle:
            body = handle.read()
    except OSError:
        return False
    handler.send_response(200)
    handler.send_header("Content-Type", CONTENT_TYPES.get(os.path.splitext(target)[1].lower(),
                                                          "application/octet-stream"))
    # The length is the bytes actually written: a reply whose length is only guessed leaves the client waiting for a
    # delimiter that never comes.
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "public, max-age=31536000, immutable"
                        if path.startswith(IMMUTABLE_PREFIX) else "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body)
    handler.close_connection = True
    return True


def handle_get(handler, service, path):
    """GET /props and /tools of the UI. True when this handler answered, so the caller falls through to its 404."""
    if not enabled(service):
        return False
    if path == PROPS_PATH:
        handler.send_json(200, props(service))
        return True
    if path == TOOLS_PATH:  # no server tools, as a JSON array: the UI maps the body itself, then offers only its own
        handler.send_json(200, [])
        return True
    return False


def handle_post(handler, service, path):
    """POST /v1/streams/lookup of the UI (the resumable streams of llama.cpp): there is none to resume, and the UI
    reads a JSON array. True when this handler answered."""
    if not enabled(service) or path != LOOKUP_PATH:
        return False
    handler.send_json(200, [])
    return True


def startup_line(static=None, unbuilt=False):
    """One start line, so the operator sees that a browser can drive this server. unbuilt: no --llama-ui-static was
    given and server/webui holds no build, so the line says how to make one."""
    served = f", serving the Web UI from {static}" if static else ", CORS for a local UI origin"
    if unbuilt:
        served += f", no page: {WEBUI_DIR} has no build, run make webui"
    return (f"llama.cpp Web UI support: on (GET /props{served}, "
            f"ignored request fields: {', '.join(DROPPED)}).")
