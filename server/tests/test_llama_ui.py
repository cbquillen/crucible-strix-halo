"""--llama-ui: the parts of the llama.cpp server contract its own Web UI needs (server/llama_ui.py).

The UI needs three things beyond the OpenAI API: GET /props (without it the composer stays disabled), the CORS
preflight for a page served from another origin, and six llama.cpp-only fields on every chat request. All three are
off by default; with the flag off every route here is the 404 or 501 it was, and the UI fields are refused as any
unknown field is.
"""
import json
import os

import pytest

from server import llama_ui
from server.llama_ui import DROPPED, Config, cors_headers, origin_allowed, props, resolve, static_path, strip_fields
from server.tests.serve_fixtures import PiecesTokenizer, ScriptBackend, chat, invoke, token_events

LOCAL = "http://127.0.0.1:8080"
UI = dict(llama_ui_config=Config())


class Handler:
    """The one part of the handler cors_headers reads."""

    def __init__(self, origin=LOCAL):
        self.headers = {} if origin is None else {"Origin": origin}


def ui_service():
    return type("Service", (), {"llama_ui": Config()})()

def no_ui_service():
    return type("Service", (), {"llama_ui": None})()


def served(payload, *, path="/v1/chat/completions", method="POST", headers=None, ui=True, static=llama_ui.WEBUI_DIR):
    """(response, backend) of one request against a ScriptBackend that answers with "ok". ui=False: no --llama-ui at
    all; static=None: the flag on with no page served."""
    backend = ScriptBackend(token_events(["ok"]))
    options = {} if not ui else {"llama_ui_config": Config(static=static)}
    response = invoke(backend, PiecesTokenizer(["ok"]), payload=payload, path=path, method=method, headers=headers,
                      service_options=options)
    return response, backend


def body_of(response):
    return json.loads(response.body.decode())


# --- GET /props -----------------------------------------------------------------------------------------------

def test_props_answers_the_fields_the_ui_reads():
    response, _ = served(None, path="/props", method="GET")
    assert response.statuses == [200]
    body = body_of(response)
    assert body["role"] == "model" and body["model_type"] == "crucible"
    assert body["read_only_vocab"] is True and "chat_template" in body
    assert body["total_slots"] == 0 and body["slots"] == []  # ScriptBackend reports no sessions
    assert body["default_generation_settings"]["params"]["temperature"] == 0
    assert body["modalities"]["vision"] is False


def test_props_reports_the_vision_tower_and_the_engine_slots():
    body = props_of(vision=object())
    assert body["modalities"]["vision"] is True


def test_props_is_absent_without_the_flag():
    assert served(None, path="/props", method="GET", ui=False)[0].statuses == [404]


def test_props_names_the_effort_words_the_ui_has_labels_for():
    """The UI drops a level it has no label for, and it has none for "none" (its menu already has "off")."""
    levels = props_of().get("chat_template_caps", {}).get("reasoning_effort_levels")
    assert levels == list(llama_ui.EFFORT_LEVELS) and "none" not in levels and "xhigh" in levels
    # The UI puts its own Default and Off first and keys the menu by the word: a repeat fails the page (each_key_duplicate).
    menu = ["default", "off", *levels]
    assert len(menu) == len(set(menu))


def test_props_reports_the_defaults_under_the_ui_key():
    """The UI reads max_tokens (not llama.cpp's n_predict) and spells "all the room" -1."""
    from server.api import ServerDefaults

    params = props_of(defaults=ServerDefaults(1.0, 20, 0.95, 0.0, "max"))["default_generation_settings"]["params"]
    assert params == dict(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, max_tokens=-1, n_predict=-1)
    assert props_of()["default_generation_settings"]["params"]["max_tokens"] == 128


def test_props_asks_a_new_browser_to_leave_old_reasoning_out_of_the_context():
    """ui_settings: the UI's own setting, so its settings page shows it and its user can turn it back."""
    assert props_of()["ui_settings"] == dict(excludeReasoningFromContext=True)


def props_of(**fields):
    """The /props body of a Service that reports nothing but what the test names."""
    from server.api import DEFAULTS

    service = type("Service", (), dict(model="crucible", backend=ScriptBackend([]), tokenizer=PiecesTokenizer([]),
                                       vision=None, defaults=DEFAULTS))()
    for name, value in fields.items():
        setattr(service, name, value)
    return props(service)


# --- GET /tools and POST /v1/streams/lookup ---------------------------------------------------------------------

def test_tools_and_stream_lookup_answer_only_with_the_flag():
    assert body_of(served(None, path="/tools", method="GET")[0]) == []  # the UI maps the body itself
    assert body_of(served({"conversation_ids": []}, path="/v1/streams/lookup")[0]) == []
    assert served(None, path="/tools", method="GET", ui=False)[0].statuses == [404]
    assert served({"conversation_ids": []}, path="/v1/streams/lookup", ui=False)[0].statuses == [404]


# --- CORS -------------------------------------------------------------------------------------------------------

def test_options_answers_the_preflight_of_a_local_origin():
    assert served(None, method="OPTIONS", headers=[("Origin", LOCAL)])[0].statuses == [204]


@pytest.mark.parametrize("origin", ["https://evil.example", "http://evil.example", "http://localhost:8080/../",
                                    "http://example.com:8080", "null"])
def test_options_refuses_an_origin_the_flag_does_not_allow(origin):
    assert served(None, method="OPTIONS", headers=[("Origin", origin)])[0].statuses == [501]


def test_options_refuses_without_the_flag():
    assert served(None, method="OPTIONS", headers=[("Origin", LOCAL)], ui=False)[0].statuses == [501]


@pytest.mark.parametrize("origin", [LOCAL, "http://localhost:3000", "http://[::1]:8080", "http://localhost"])
def test_a_loopback_http_origin_is_echoed(origin):
    assert origin_allowed(origin, Config()) == origin


@pytest.mark.parametrize("origin", ["https://localhost:8080", "http://evil.example", "http://127.0.0.1:8080/x",
                                    "http://127.0.0.1:99999", "", None, "not a url", "http://[::1"])
def test_any_other_origin_gets_no_cors(origin):
    assert origin_allowed(origin, Config()) is None


def test_an_explicit_origin_list_is_exact():
    config = Config(["http://localhost:8080"])
    assert origin_allowed("http://localhost:8080", config) == "http://localhost:8080"
    for origin in ("http://localhost:3000", "http://127.0.0.1:8080", "http://localhost:8080.evil.example"):
        assert origin_allowed(origin, config) is None, origin


def test_cors_headers_are_empty_when_the_flag_is_off():
    assert cors_headers(Handler(), no_ui_service()) == {} and cors_headers(Handler(), None) == {}


def test_cors_headers_are_empty_for_a_disallowed_origin():
    assert cors_headers(Handler("https://evil.example"), ui_service()) == {}
    assert cors_headers(Handler(None), ui_service()) == {}  # no Origin: a non-browser client


def test_cors_headers_name_the_methods_and_headers_the_ui_uses():
    headers = cors_headers(Handler(), ui_service())
    assert headers["Access-Control-Allow-Origin"] == LOCAL and headers["Vary"] == "Origin"
    assert "OPTIONS" in headers["Access-Control-Allow-Methods"]
    assert "Authorization" in headers["Access-Control-Allow-Headers"]


# --- turning it on -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flag,environ,expected", [
    (None, {}, False), (None, {"CRUCIBLE_LLAMA_UI": ""}, False), (None, {"CRUCIBLE_LLAMA_UI": "  ON "}, True),
    (None, {"CRUCIBLE_LLAMA_UI": "1"}, True), (None, {"CRUCIBLE_LLAMA_UI": "yes"}, True),
    (None, {"CRUCIBLE_LLAMA_UI": "0"}, False), ("on", {"CRUCIBLE_LLAMA_UI": "0"}, True),
    ("off", {"CRUCIBLE_LLAMA_UI": "1"}, False),
])
def test_the_flag_wins_over_the_environment(flag, environ, expected):
    """CRUCIBLE_LLAMA_UI is the way to turn the mode on from a launcher that writes its own start command (./crucible
    saves only its own keys and rewrites serve.sh and the unit file). Same shape as --lenient-fields."""
    assert resolve(flag, environ) is expected


def test_a_value_that_is_neither_on_nor_off_is_refused():
    with pytest.raises(ValueError):
        resolve(None, {"CRUCIBLE_LLAMA_UI": "maybe"})


# --- serving the bundle ---------------------------------------------------------------------------------------

@pytest.fixture
def webui(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>Llama Chat</title>")
    (tmp_path / "favicon.svg").write_text("<svg/>")
    asset = tmp_path / "_app" / "immutable" / "entry"
    asset.mkdir(parents=True)
    (asset / "start.abc123.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("not for the public")
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("outside the root")
    (tmp_path / "link.txt").symlink_to(outside)
    return str(tmp_path)


@pytest.mark.parametrize("path,expected", [
    ("/", "index.html"), ("/index.html", "index.html"), ("favicon.svg", "favicon.svg"),
    ("/_app/immutable/entry/start.abc123.js", "start.abc123.js"), ("//index.html", "index.html"),
    ("/./index.html", "index.html"), ("/%69ndex.html", "index.html"),
])
def test_a_ui_path_names_its_file(webui, path, expected):
    assert static_path(webui, path).endswith(expected)


def test_traversal_and_symlinks_name_nothing(webui):
    for path in ("/../outside.txt", "/..%2foutside.txt", "/%2e%2e/outside.txt", "/a/../../outside.txt",
                 "/link.txt", "/.git/config", "/x/%00.txt", "\\..\\outside.txt"):
        assert static_path(webui, path) is None, path


def test_a_directory_and_a_missing_file_name_nothing(webui):
    assert static_path(webui, "/_app") is None and static_path(webui, "/_app/") is None
    assert static_path(webui, "/nope.txt") is None and static_path(webui, "/index.html/x") is None


def test_the_page_and_its_assets_are_served(webui):
    page = served(None, path="/", method="GET", headers=[("Accept", "text/html")], static=webui)
    assert page[0].statuses == [200] and b"Llama Chat" in page[0].body
    assert page[0].headers["Content-Type"] == "text/html; charset=utf-8"
    assert page[0].headers["Content-Length"] == str(len(page[0].body))  # the client must know where the body ends
    assert page[0].headers["Cache-Control"] == "no-cache"

    asset = served(None, path="/_app/immutable/entry/start.abc123.js", method="GET",
                   headers=[("Accept", "*/*")], static=webui)
    assert asset[0].statuses == [200] and asset[0].headers["Content-Type"] == "text/javascript; charset=utf-8"
    assert asset[0].headers["Cache-Control"] == "public, max-age=31536000, immutable"


def test_a_ui_route_falls_back_to_the_page_but_an_api_client_still_gets_404(webui):
    """A reload of a UI route must not 404; a client that calls a route this server has not must not get HTML."""
    route = served(None, path="/c/abc123", method="GET", headers=[("Accept", "text/html")], static=webui)
    assert route[0].statuses == [200] and b"Llama Chat" in route[0].body
    assert served(None, path="/c/abc123", method="GET", static=webui)[0].statuses == [404]
    assert served(None, path="/v1/nope", method="GET", headers=[("Accept", "*/*")], static=webui)[0].statuses == [404]


def test_no_file_is_served_without_the_flag():
    assert served(None, path="/", method="GET", headers=[("Accept", "text/html")], ui=False)[0].statuses == [404]
    assert served(None, path="/", method="GET", headers=[("Accept", "text/html")], static=None)[0].statuses == [404]


@pytest.mark.skipif(not os.path.isdir(llama_ui.WEBUI_DIR), reason="no Web UI build: run make webui")
def test_the_make_webui_build_is_a_build():
    """The bundle make webui writes: an index.html and a hashed entry, and a config.json that stays same-origin."""
    assert static_path(llama_ui.WEBUI_DIR, "/").endswith("index.html")
    assert static_path(llama_ui.WEBUI_DIR, "/config.json") is not None
    assert json.loads(open(static_path(llama_ui.WEBUI_DIR, "/config.json")).read())["server"] == ""
    assert static_path(llama_ui.WEBUI_DIR, "/../server/http.py") is None
    # A new pin that renames a setting would leave its ui_settings default silently unused.
    bundle = "".join(open(os.path.join(folder, name), encoding="utf-8", errors="replace").read()
                     for folder, _, names in os.walk(llama_ui.WEBUI_DIR) for name in names if name.endswith(".js"))
    for key in llama_ui.UI_SETTINGS:
        assert key in bundle, key


# --- the request fields the UI adds -----------------------------------------------------------------------------

def test_the_ui_fields_never_reach_validation():
    response, backend = served(chat(**{name: True for name in DROPPED}))
    assert response.statuses == [200] and len(backend.submissions) == 1


def test_the_ui_fields_are_refused_without_the_flag():
    response, backend = served(chat(backend_sampling=False), ui=False)
    assert response.statuses == [400] and backend.submissions == []


def test_the_ui_word_for_thinking_off_maps_to_none():
    """The UI's menu says "off"; the server's word is "none". Another word stays refused: it is never guessed."""
    _, backend = served(chat(reasoning_effort="off"))
    assert backend.submissions and backend.submissions[0][1].enable_thinking is False
    assert served(chat(reasoning_effort="sometimes"))[0].statuses == [400]


def test_the_menu_off_entry_turns_thinking_off():
    """The menu's own Off entry (not a reported level) sends chat_template_kwargs.enable_thinking false, no effort."""
    _, backend = served(chat(chat_template_kwargs=dict(enable_thinking=False)))
    assert backend.submissions and backend.submissions[0][1].enable_thinking is False


def test_strip_fields_touches_only_the_top_level():
    kept = {"messages": [{"role": "user", "content": "hi", "backend_sampling": True}],
            "chat_template_kwargs": {"return_progress": True}}
    assert strip_fields(dict(kept, sse_ping_interval=1)) == kept
    assert strip_fields([1, 2]) == [1, 2] and strip_fields(None) is None


def test_the_ui_word_for_no_limit_leaves_the_count_to_the_server():
    assert strip_fields({"max_tokens": -1, "messages": []}) == {"messages": []}
    assert strip_fields({"max_tokens": 64}) == {"max_tokens": 64}
    assert strip_fields({"max_tokens": -1.0}) == {"max_tokens": -1.0}  # not the UI's word: validation refuses it
    response, backend = served(chat(max_tokens=-1))
    assert response.statuses == [200] and backend.submissions


def test_a_llama_cpp_field_that_changes_the_output_is_still_refused():
    """The UI fields are dropped, not made lenient: n_predict would change the tokens (server/lenient.py REFUSED)."""
    response, backend = served(chat(n_predict=8))
    assert response.statuses == [400] and backend.submissions == []


def test_the_startup_line_says_how_to_build_a_missing_page():
    assert "make webui" in llama_ui.startup_line(None, unbuilt=True)
    assert "make webui" not in llama_ui.startup_line(None) + llama_ui.startup_line("/srv/ui")


def test_the_startup_line_names_the_ignored_fields():
    line = llama_ui.startup_line()
    assert all(name in line for name in DROPPED)
