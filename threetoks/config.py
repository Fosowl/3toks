"""Central configuration for ThreeToks (stdlib ``configparser`` only).

One editable ``config.ini`` holds every runtime knob so the CLI and TUI stop
hard-coding defaults. Resolution order for the file:

    1. ``$THREETOKS_CONFIG`` if set (explicit override),
    2. ``./config.ini`` in the current working directory (dev convenience),
    3. the per-user config file (``~/.config/threetoks/config.ini`` on
       Linux/macOS honouring ``$XDG_CONFIG_HOME``, ``%APPDATA%\\threetoks``
       on Windows) — written by the first-run onboarding wizard,
    4. no file — every field falls back to the built-in default.

Parsing is defensive: a missing file, missing section, missing key, or an
unparseable value never raises; each field independently falls back to its
default. This keeps a hand-edited config from ever crashing the agent.
"""
import configparser
import math
import os
from dataclasses import dataclass

CONFIG_ENV_VAR = "THREETOKS_CONFIG"
DEFAULT_CONFIG_NAME = "config.ini"

# --- built-in defaults (mirrored, with comments, in config.ini) ----------
# The settled policy model (CLAUDE.md / DESIGN.md §11): every decision node
# runs qwen3.5:2b. The backend speaks ChatML and R1 templates
# only — a model outside those families (e.g. gemma3) gets a template it
# cannot parse, and while menus survive (one digit), every multi-line code
# generation fails to reconstruct (live failure: factorial fully stubbed).
DEFAULT_MODEL = "qwen3.5:2b"
DEFAULT_LLM_HOST = "http://localhost:11434"
DEFAULT_PROVIDER = "ollama"
DEFAULT_API_BASE = ""
DEFAULT_VOTE_K = 1
DEFAULT_SEND_SEED = True
DEFAULT_DISABLE_THINK = True
DEFAULT_VOICE_ENABLED = False
DEFAULT_VOICE_LANG = "en-us"
DEFAULT_STT_MODEL_PATH = ""
DEFAULT_TTS_MODEL_PATH = ""
DEFAULT_TTS_SPEAKER = -1  # -1 = the voice model's default speaker
DEFAULT_POST_SPEAK_DELAY_S = 0.8
DEFAULT_CAMERA_INDEX = 0
DEFAULT_RELAY_PIN = 17  # BCM numbering

# Keep in sync with threetoks.backend.providers.PROVIDERS (test-enforced).
PROVIDER_CHOICES = ("ollama", "anthropic", "openai", "openrouter",
                    "together", "deepseek", "google", "lm-studio", "custom")
DEFAULT_BROWSER_MODE = "http"
DEFAULT_BROWSER_VISIBLE = False
DEFAULT_SEARXNG_URL = "http://localhost:8080"
DEFAULT_MIN_INTERVAL_S = 5.0
DEFAULT_MAX_ROUNDS = 3
DEFAULT_MAX_STEPS = 25
DEFAULT_FILES_ROOT = "."
DEFAULT_MEMORY_PATH = "threetoks_memory.json"
DEFAULT_MEMORY_ENABLED = True
DEFAULT_CODE_RETRIEVAL = False
DEFAULT_SNIPPET_CACHE = "threetoks_snippets.json"
DEFAULT_IDLE_TIMEOUT_S = 3 * 60

BROWSER_MODES = ("http", "plain")
_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("0", "false", "no", "off")
_COMMENT_MARKS = ("#", ";")
# Least accepted value per number key; a lower value falls back to the
# default. The config screen and ``config set`` use the same table.
MINIMUMS = {("llm", "vote_k"): 1, ("search", "min_interval_s"): 0,
            ("research", "max_rounds"): 1, ("research", "max_steps"): 1,
            ("voice", "tts_speaker"): -1, ("voice", "post_speak_delay"): 0,
            ("camera", "index"): 0, ("relay", "pin"): 0,
            ("session", "idle_timeout_s"): 0}


@dataclass(frozen=True)
class LlmConfig:
    """Language-model settings: transport, model, where it lives, votes.

    ``provider`` picks the transport (ollama = local raw mode, the
    measured default; everything else is a chat API — supported, not
    recommended). ``api_base`` overrides the provider's default URL.
    ``send_seed`` = false stops chat requests from carrying a sampling
    seed, for OpenAI-shaped servers that reject the parameter.
    ``disable_think`` = true pre-closes raw-mode ChatML reasoning blocks
    and sends ``reasoning_effort: "none"`` to OpenAI-compatible servers.
    The chat parameter requires server and model support.
    """

    model: str = DEFAULT_MODEL
    host: str = DEFAULT_LLM_HOST
    provider: str = DEFAULT_PROVIDER
    api_base: str = DEFAULT_API_BASE
    vote_k: int = DEFAULT_VOTE_K
    send_seed: bool = DEFAULT_SEND_SEED
    disable_think: bool = DEFAULT_DISABLE_THINK


@dataclass(frozen=True)
class BrowserConfig:
    """Fetch backend: ``http`` (curl_cffi) or ``plain`` (real Chrome)."""

    mode: str = DEFAULT_BROWSER_MODE
    visible: bool = DEFAULT_BROWSER_VISIBLE


@dataclass(frozen=True)
class SearchConfig:
    """Search backend URL and the minimum spacing between outbound queries."""

    searxng_url: str = DEFAULT_SEARXNG_URL
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S


@dataclass(frozen=True)
class ResearchConfig:
    """Episode budgets: judged research rounds and per-episode step cap."""

    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_steps: int = DEFAULT_MAX_STEPS


@dataclass(frozen=True)
class FilesConfig:
    """Root directory the read-only file-explorer agent is sandboxed to."""

    root: str = DEFAULT_FILES_ROOT


@dataclass(frozen=True)
class MemoryConfig:
    """Where cross-session memory is stored, and whether it is used at all."""

    path: str = DEFAULT_MEMORY_PATH
    enabled: bool = DEFAULT_MEMORY_ENABLED


@dataclass(frozen=True)
class CodeConfig:
    """Coding-agent knobs: retrieval-as-repair (experimental, off by
    default — it executes and embeds code fetched from the internet)."""

    retrieval: bool = DEFAULT_CODE_RETRIEVAL
    snippet_cache: str = DEFAULT_SNIPPET_CACHE


@dataclass(frozen=True)
class VoiceConfig:
    """Voice mode: whether the TUI listens/speaks, and with which models.

    STT (vosk) auto-downloads by ``lang`` unless ``stt_model_path`` is
    set; TTS (piper) never auto-downloads — ``tts_model_path`` must name
    a local ``.onnx`` voice. ``tts_speaker`` of -1 means the voice's
    default speaker.
    """

    enabled: bool = DEFAULT_VOICE_ENABLED
    lang: str = DEFAULT_VOICE_LANG
    stt_model_path: str = DEFAULT_STT_MODEL_PATH
    tts_model_path: str = DEFAULT_TTS_MODEL_PATH
    tts_speaker: int = DEFAULT_TTS_SPEAKER
    post_speak_delay: float = DEFAULT_POST_SPEAK_DELAY_S


@dataclass(frozen=True)
class CameraConfig:
    """Which camera device the vision agent captures from."""

    index: int = DEFAULT_CAMERA_INDEX


@dataclass(frozen=True)
class RelayConfig:
    """GPIO pin (BCM) of the light relay on a Raspberry Pi."""

    pin: int = DEFAULT_RELAY_PIN


@dataclass(frozen=True)
class SessionConfig:
    """Idle time before keyboard or microphone input goes passive."""

    idle_timeout_s: int = DEFAULT_IDLE_TIMEOUT_S


@dataclass(frozen=True)
class ThreetoksConfig:
    """The whole configuration: one immutable section object per ``[section]``."""

    llm: LlmConfig = LlmConfig()
    browser: BrowserConfig = BrowserConfig()
    search: SearchConfig = SearchConfig()
    research: ResearchConfig = ResearchConfig()
    files: FilesConfig = FilesConfig()
    memory: MemoryConfig = MemoryConfig()
    code: CodeConfig = CodeConfig()
    voice: VoiceConfig = VoiceConfig()
    camera: CameraConfig = CameraConfig()
    relay: RelayConfig = RelayConfig()
    session: SessionConfig = SessionConfig()


def _get_str(parser: configparser.ConfigParser, section: str,
             key: str, default: str) -> str:
    """Read a one-line string; blank or multi-line text gives ``default``."""
    value = parser.get(section, key, fallback=default).strip()
    return value if value and "\n" not in value else default


def _get_path(parser: configparser.ConfigParser, section: str,
              key: str, default: str) -> str:
    """Read a path like :func:`_get_str`, with ``~`` expanded."""
    return os.path.expanduser(_get_str(parser, section, key, default))


def in_range(section: str, key: str, value) -> bool:
    """Say whether a number is finite and not below its key's minimum.

    The loader and the field registry call this for every number.

    Args:
        section (str), key (str): the INI place of the number.
        value (int or float): the parsed number.

    Returns:
        bool: True when the value can be used.
    """
    minimum = MINIMUMS.get((section, key))
    finite = isinstance(value, int) or math.isfinite(value)  # big ints too
    return finite and (minimum is None or value >= minimum)


def _new_parser() -> configparser.ConfigParser:
    """An empty parser: no interpolation, ``#``/``;`` inline comments.

    Interpolation is off, so a literal ``%`` in a value (URL escapes,
    ``%APPDATA%`` paths) is data. An inline comment needs a space before
    it, so ``vote_k = 3  # votes`` reads 3 and ``http://h/#a`` stays whole.
    """
    return configparser.ConfigParser(interpolation=None,
                                     inline_comment_prefixes=_COMMENT_MARKS)


def _get_int(parser: configparser.ConfigParser, section: str,
             key: str, default: int) -> int:
    """Read an int, falling back to ``default`` on absence or bad value."""
    try:
        value = parser.getint(section, key, fallback=default)
    except ValueError:
        return default
    return value if in_range(section, key, value) else default


def _get_float(parser: configparser.ConfigParser, section: str,
               key: str, default: float) -> float:
    """Read a float, falling back to ``default`` on absence or bad value."""
    try:
        value = parser.getfloat(section, key, fallback=default)
    except ValueError:
        return default
    return value if in_range(section, key, value) else default


def _get_bool(parser: configparser.ConfigParser, section: str,
              key: str, default: bool) -> bool:
    """Read a boolean by word list, tolerant of any casing or stray text."""
    raw = parser.get(section, key, fallback=None)
    if raw is None:
        return default
    word = raw.strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    return default


def _get_choice(parser: configparser.ConfigParser, section: str, key: str,
                default: str, choices: tuple) -> str:
    """Read a string constrained to ``choices``; bad values fall back."""
    value = _get_str(parser, section, key, default).lower()
    return value if value in choices else default


def _build_config(parser: configparser.ConfigParser) -> ThreetoksConfig:
    """Assemble a ``ThreetoksConfig`` from a (possibly empty) parser."""
    return ThreetoksConfig(
        llm=LlmConfig(
            model=_get_str(parser, "llm", "model", DEFAULT_MODEL),
            host=_get_str(parser, "llm", "host", DEFAULT_LLM_HOST),
            provider=_get_choice(parser, "llm", "provider",
                                 DEFAULT_PROVIDER, PROVIDER_CHOICES),
            api_base=_get_str(parser, "llm", "api_base",
                              DEFAULT_API_BASE),
            vote_k=_get_int(parser, "llm", "vote_k", DEFAULT_VOTE_K),
            send_seed=_get_bool(parser, "llm", "send_seed",
                                DEFAULT_SEND_SEED),
            disable_think=_get_bool(parser, "llm", "disable_think",
                                    DEFAULT_DISABLE_THINK)),
        browser=BrowserConfig(
            mode=_get_choice(parser, "browser", "mode",
                             DEFAULT_BROWSER_MODE, BROWSER_MODES),
            visible=_get_bool(parser, "browser", "visible",
                              DEFAULT_BROWSER_VISIBLE)),
        search=SearchConfig(
            searxng_url=_get_str(parser, "search", "searxng_url",
                                 DEFAULT_SEARXNG_URL),
            min_interval_s=_get_float(parser, "search", "min_interval_s",
                                      DEFAULT_MIN_INTERVAL_S)),
        research=ResearchConfig(
            max_rounds=_get_int(parser, "research", "max_rounds",
                                DEFAULT_MAX_ROUNDS),
            max_steps=_get_int(parser, "research", "max_steps",
                               DEFAULT_MAX_STEPS)),
        files=FilesConfig(
            root=_get_path(parser, "files", "root", DEFAULT_FILES_ROOT)),
        memory=MemoryConfig(
            path=_get_path(parser, "memory", "path", DEFAULT_MEMORY_PATH),
            enabled=_get_bool(parser, "memory", "enabled",
                              DEFAULT_MEMORY_ENABLED)),
        code=CodeConfig(
            retrieval=_get_bool(parser, "code", "retrieval",
                                DEFAULT_CODE_RETRIEVAL),
            snippet_cache=_get_path(parser, "code", "snippet_cache",
                                    DEFAULT_SNIPPET_CACHE)),
        voice=VoiceConfig(
            enabled=_get_bool(parser, "voice", "enabled",
                              DEFAULT_VOICE_ENABLED),
            lang=_get_str(parser, "voice", "lang", DEFAULT_VOICE_LANG),
            stt_model_path=_get_path(parser, "voice", "stt_model_path",
                                     DEFAULT_STT_MODEL_PATH),
            tts_model_path=_get_path(parser, "voice", "tts_model_path",
                                     DEFAULT_TTS_MODEL_PATH),
            tts_speaker=_get_int(parser, "voice", "tts_speaker",
                                 DEFAULT_TTS_SPEAKER),
            post_speak_delay=_get_float(parser, "voice", "post_speak_delay",
                                        DEFAULT_POST_SPEAK_DELAY_S)),
        camera=CameraConfig(
            index=_get_int(parser, "camera", "index",
                           DEFAULT_CAMERA_INDEX)),
        relay=RelayConfig(
            pin=_get_int(parser, "relay", "pin", DEFAULT_RELAY_PIN)),
        session=SessionConfig(
            idle_timeout_s=_get_int(parser, "session", "idle_timeout_s",
                                    DEFAULT_IDLE_TIMEOUT_S)))


def user_config_dir(platform: str = None) -> str:
    """Per-user threetoks config directory for this OS (never created here).

    Windows (``platform == "nt"``) uses ``%APPDATA%``; everything else
    follows XDG: ``$XDG_CONFIG_HOME``, defaulting to ``~/.config``.
    """
    system = platform or os.name
    if system == "nt":
        base = os.environ.get("APPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
            os.path.expanduser("~"), ".config")
    return os.path.join(base, "threetoks")


def user_config_path(platform: str = None) -> str:
    """Full path of the per-user config file."""
    return os.path.join(user_config_dir(platform), DEFAULT_CONFIG_NAME)


def find_config_path() -> str:
    """The config file that would actually be read, or ``None`` if none exists.

    Mirrors the load order ($THREETOKS_CONFIG, ./config.ini, user file); the
    TUI uses ``None`` to decide that first-run onboarding should run. A set
    but missing ``$THREETOKS_CONFIG`` returns ``None`` without falling
    through — the wizard then saves to that explicit path.
    """
    env_path = os.environ.get(CONFIG_ENV_VAR)
    if env_path:
        return env_path if os.path.isfile(env_path) else None
    for candidate in (DEFAULT_CONFIG_NAME, user_config_path()):
        if os.path.isfile(candidate):
            return candidate
    return None


def config_stamp() -> tuple:
    """Name the version of the config file the loader reads now.

    The TUI start and its live reload compare stamps to see a new save.
    The inode changes on every atomic save, so a same-size save inside
    one coarse mtime tick is still seen.

    Returns:
        tuple: (path, inode, mtime in ns, size) of the file, or () when
        no config file exists.
    """
    path = find_config_path()
    try:
        info = os.stat(path) if path else None
    except OSError:
        return ()
    return (path, info.st_ino, info.st_mtime_ns, info.st_size) if info else ()


def onboarding_target() -> str:
    """Where a wizard-produced config is saved: ``$THREETOKS_CONFIG`` or user file."""
    return os.environ.get(CONFIG_ENV_VAR) or user_config_path()


def resolve_path(path: str = None) -> str:
    """Pick the config path: explicit arg, else the found file, else where
    one would be written (a missing file reads as pure defaults)."""
    if path:
        return path
    return find_config_path() or onboarding_target()


_INI_TEMPLATE = """\
# ThreeToks configuration — written by the onboarding wizard, safe to edit.
# Load order: $THREETOKS_CONFIG > ./config.ini > this file > built-in defaults.
# Bad or missing values fall back to the built-in defaults (with a warning).
# A running chat applies a saved change before its next line.

[llm]
# Model used for every decision node, and the transport that serves it.
# provider: ollama (local raw mode — the measured default) or a chat API:
# anthropic | openai | openrouter | together | deepseek | google |
# lm-studio | custom. Chat providers read their API key from the
# environment (OPENAI_API_KEY, ANTHROPIC_API_KEY, ... / LLM_API_KEY for
# lm-studio and custom) and are supported, not recommended.
# api_base overrides the provider's default URL (required for custom).
# send_seed = false omits the sampling seed from chat requests, for
# OpenAI-shaped servers that reject the parameter (e.g. colibri).
# disable_think = true pre-closes raw-mode (ollama) ChatML reasoning blocks
# and sends reasoning_effort = "none" in OpenAI-compatible chat requests.
# Set false for chat servers or models that reject that parameter.
model = {model}
host = {host}
provider = {provider}
api_base = {api_base}
vote_k = {vote_k}
send_seed = {send_seed}
disable_think = {disable_think}

[browser]
# Page fetching: http (fast, no JavaScript) | plain (real Chrome).
mode = {mode}
visible = {visible}

[search]
# Local SearXNG base URL; preferred over the Bing/DDG HTML fallbacks.
searxng_url = {searxng_url}
min_interval_s = {min_interval_s}

[research]
# Judged research rounds per question / decision steps per research round.
max_rounds = {max_rounds}
max_steps = {max_steps}

[files]
# Root the file explorer reads and the code agent works in. The explorer
# only reads; code edits are written only after you confirm the diff.
root = {root}

[memory]
# Cross-session (query, answer) memory store.
path = {memory_path}
enabled = {enabled}

[code]
# EXPERIMENTAL: when a planned function with trusted anchor examples
# exhausts generation attempts, fetch a classic implementation from the
# public web instead of stubbing it. Executes internet code in a
# subprocess and embeds it (provenance-stamped, license unreviewed).
retrieval = {retrieval}
snippet_cache = {snippet_cache}

[voice]
# Optional voice mode (extras: '3toks[stt]' and/or '3toks[tts]').
# enabled starts the TUI listening/speaking; /voice toggles at runtime.
# STT auto-downloads a vosk model for lang unless stt_model_path is set.
# TTS needs a local piper .onnx voice at tts_model_path (never downloaded).
# tts_speaker -1 = the voice's default; post_speak_delay (s) lets room
# echo decay before the microphone unmutes.
enabled = {voice_enabled}
lang = {voice_lang}
stt_model_path = {stt_model_path}
tts_model_path = {tts_model_path}
tts_speaker = {tts_speaker}
post_speak_delay = {post_speak_delay}

[camera]
# Optional camera for vision-capable models (extra: '3toks[camera]').
index = {camera_index}

[relay]
# Optional GPIO light relay, Raspberry Pi only (extra: '3toks[relay]').
# BCM pin number driving the (active-low) relay board.
pin = {relay_pin}

[session]
# Seconds of keyboard or speech inactivity before passive mode. 0 disables it.
idle_timeout_s = {idle_timeout_s}
"""


def render_ini(config: ThreetoksConfig) -> str:
    """Render ``config`` as a commented INI string that parses back equal."""
    return _INI_TEMPLATE.format(
        model=config.llm.model, host=config.llm.host,
        provider=config.llm.provider, api_base=config.llm.api_base,
        vote_k=config.llm.vote_k,
        send_seed=str(config.llm.send_seed).lower(),
        disable_think=str(config.llm.disable_think).lower(),
        mode=config.browser.mode, visible=str(config.browser.visible).lower(),
        searxng_url=config.search.searxng_url,
        min_interval_s=config.search.min_interval_s,
        max_rounds=config.research.max_rounds,
        max_steps=config.research.max_steps,
        root=config.files.root, memory_path=config.memory.path,
        enabled=str(config.memory.enabled).lower(),
        retrieval=str(config.code.retrieval).lower(),
        snippet_cache=config.code.snippet_cache,
        voice_enabled=str(config.voice.enabled).lower(),
        voice_lang=config.voice.lang,
        stt_model_path=config.voice.stt_model_path,
        tts_model_path=config.voice.tts_model_path,
        tts_speaker=config.voice.tts_speaker,
        post_speak_delay=config.voice.post_speak_delay,
        camera_index=config.camera.index, relay_pin=config.relay.pin,
        idle_timeout_s=config.session.idle_timeout_s)


def save_config(config: ThreetoksConfig, path: str = None) -> str:
    """Write ``config`` as commented INI to ``path`` and return that path.

    ``path`` defaults to the onboarding target ($THREETOKS_CONFIG if set,
    else the per-user config file). Parent directories are created.
    """
    target = path or onboarding_target()
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(render_ini(config))
    return target


def read_parser(path: str = None) -> tuple:
    """Read the resolved config file into a parser, never raising.

    The loader, :func:`parse_error` and the field checks call this.
    A UTF-8 byte-order mark is accepted.

    Args:
        path (str or None): file to read; default the resolved file.

    Returns:
        tuple: (ConfigParser, error). The parser is empty and error is
        the reason on one line (str) when the file cannot be read,
        decoded or parsed; error is None otherwise, also for no file.
    """
    parser = _new_parser()
    resolved = resolve_path(path)
    if not os.path.isfile(resolved):
        return parser, None
    try:
        with open(resolved, encoding="utf-8-sig") as handle:
            parser.read_file(handle)
    except (OSError, UnicodeDecodeError, configparser.Error) as error:
        return _new_parser(), " ".join(str(error).split())
    return parser, None


def parse_error(path: str = None) -> str | None:
    """Why the resolved config file cannot be used, else None.

    :func:`config_problem` and the live reload of the TUI call this.

    Args:
        path (str or None): file to check; default the resolved file.

    Returns:
        str or None: the read, decode or parse error on one line, or
        None when the file is good or does not exist.
    """
    return read_parser(path)[1]


def config_problem(path: str = None) -> str | None:
    """Why the resolved config file was ignored wholesale, else None.

    ``load_config`` never raises: a malformed file degrades to the
    built-in defaults. That silence hides typos — one bad line (a comment
    that lost its ``#``) makes configparser reject the WHOLE file, so
    EVERY setting silently reverts. Callers show this message at startup
    so a broken edit is visible instead of mysterious. Returns None when
    the file parses or does not exist.
    """
    detail = parse_error(path)
    if detail is None:
        return None
    return (f"⚠ {resolve_path(path)} was ignored — every setting fell back "
            f"to its default. {detail}")


def load_config(path: str = None) -> ThreetoksConfig:
    """Load configuration from ``path`` / env / cwd, else pure defaults.

    A missing file is not an error: it yields the built-in defaults. An
    unreadable or malformed file also degrades to defaults rather than
    raising, so a broken edit never takes the agent down — but it is not
    silent: callers surface :func:`config_problem`, because a wholesale
    fallback is otherwise indistinguishable from a config that simply
    says the defaults.
    """
    return _build_config(read_parser(path)[0])


if __name__ == "__main__":
    defaults = load_config("/nonexistent/threetoks.ini")
    assert defaults.llm.model == DEFAULT_MODEL, defaults.llm
    assert defaults.browser.mode == "http", defaults.browser
    assert defaults.research.max_rounds == DEFAULT_MAX_ROUNDS
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False) as handle:
        handle.write("[browser]\nmode = plain\nvisible = yes\n"
                     "[llm]\nvote_k = not-a-number\n")
        temp_path = handle.name
    parsed = load_config(temp_path)
    assert parsed.browser.mode == "plain", parsed.browser
    assert parsed.browser.visible is True, parsed.browser
    assert parsed.llm.vote_k == DEFAULT_VOTE_K, parsed.llm  # bad -> default
    assert defaults.memory.path == DEFAULT_MEMORY_PATH, defaults.memory
    assert defaults.memory.enabled is True, defaults.memory
    assert defaults.code.retrieval is False, defaults.code   # off by default
    assert defaults.code.snippet_cache == DEFAULT_SNIPPET_CACHE
    assert defaults.llm.provider == "ollama", defaults.llm
    assert defaults.llm.api_base == "", defaults.llm
    assert defaults.voice.enabled is False, defaults.voice
    assert defaults.voice.tts_speaker == DEFAULT_TTS_SPEAKER
    assert defaults.camera.index == 0 and defaults.relay.pin == 17
    with tempfile.NamedTemporaryFile("w", suffix=".ini",
                                     delete=False) as handle:
        handle.write("[llm]\nprovider = anthropic\n"
                     "[voice]\nenabled = yes\npost_speak_delay = 1.5\n"
                     "[relay]\npin = 27\n")
        section_path = handle.name
    sections = load_config(section_path)
    assert sections.llm.provider == "anthropic", sections.llm
    assert sections.voice.enabled is True, sections.voice
    assert sections.voice.post_speak_delay == 1.5, sections.voice
    assert sections.relay.pin == 27, sections.relay
    bad = load_config("/nonexistent/threetoks.ini")
    assert bad.llm.provider == DEFAULT_PROVIDER  # bad/missing -> default
    assert config_problem(section_path) is None      # parses fine
    assert config_problem("/nonexistent/threetoks.ini") is None  # absent
    os.unlink(section_path)

    with tempfile.NamedTemporaryFile("w", suffix=".ini",
                                     delete=False) as handle:
        # a comment that lost its '#' — configparser rejects the file
        handle.write("g not a comment\n[llm]\nmodel = mine\n")
        broken_path = handle.name
    assert load_config(broken_path).llm.model == DEFAULT_MODEL  # silent...
    problem = config_problem(broken_path)                       # ...but seen
    assert problem and broken_path in problem, problem
    assert "\n" not in problem, problem  # one line: the TUI prints it raw
    os.unlink(broken_path)
    os.unlink(temp_path)
    assert user_config_path("nt").endswith(
        os.path.join("threetoks", "config.ini")), user_config_path("nt")
    assert user_config_path("posix").endswith(
        os.path.join("threetoks", "config.ini")), user_config_path("posix")
    with tempfile.TemporaryDirectory() as tmp:
        saved = save_config(parsed, os.path.join(tmp, "nested", "config.ini"))
        roundtrip = load_config(saved)
        assert roundtrip == parsed, roundtrip
    print("smoke OK")
