import React, { useCallback, useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import { Voice } from "./Voice";
import {
  Activity,
  Gauge,
  Box,
  Play,
  ArrowUpRight,
  Layers,
  Pause,
  Settings2,
  Terminal,
  Send,
  Copy,
  Download,
  Check,
  Trash2,
  Square,
  AudioLines,
  ChevronRight,
  Cpu,
  RotateCcw,
  HardDrive,
  AlertCircle,
  X,
} from "lucide-react";
import {
  request,
  tokens,
  gib,
  type State,
  type Model,
  type Config,
} from "./client";
import "./style.css";
import { Resources } from "./Resources";

const pages = [
  "Overview",
  "Models",
  "Playground",
  "Audio",
  "API",
  "Settings",
  "Resources",
];
const icons = [Activity, Layers, Terminal, AudioLines, Box, Settings2, Gauge];
const id = () =>
  Math.max(
    0,
    pages.findIndex((p) => p.toLowerCase() === location.hash.slice(1)),
  );
function App() {
  const [page, go] = useState(id),
    [s, set] = useState<State>(),
    [error, warn] = useState(""),
    [offline, down] = useState(false),
    [target, pick] = useState(""),
    [history, samples] = useState<number[]>([]);
  const load = useCallback(async () => {
    try {
      const data: State = await (await request("/admin/status")).json();
      set(data);
      down(false);
      samples((old) => [
        ...old.slice(-39),
        Number(data.hardware.gpu?.usage || data.hardware.cpu) || 0,
      ]);
    } catch {
      down(true);
    }
  }, []);
  useEffect(() => {
    load();
    const timer = setInterval(load, 2000);
    const jump = () => go(id());
    window.addEventListener("hashchange", jump);
    return () => {
      clearInterval(timer);
      window.removeEventListener("hashchange", jump);
    };
  }, [load]);
  async function action(path: string, data: unknown = {}) {
    warn("");
    try {
      await request("/admin/" + path, data);
      await load();
      return true;
    } catch (e) {
      warn(String(e));
      return false;
    }
  }
  function open(m: Model) {
    pick(m.id);
    location.hash = "playground";
  }
  if (!s)
    return (
      <div className="waiting">
        {offline
          ? "Start the server with inference start"
          : "Connecting to the engine…"}
      </div>
    );
  const h = s.hardware,
    g = h.gpu;
  const models = s.models.filter((m) => m.installed && m.kind === "chat");
  const ready = s.models.find((m) => m.id === s.active);
  const card = (m: Model) => {
    const d = s.downloads[m.id];
    const busy = s.workers.some(
      (w) => w.model === m.id && w.state === "loading",
    );
    const loaded = s.workers.some(
      (w) => w.model === m.id && w.state === "ready",
    );
    return (
      <div className="model" key={m.id}>
        <span className={"tile " + m.id}>
          <Box size={23} />
        </span>
        <div className="meta">
          <strong>{m.title}</strong>
          <small>
            {gib(m.size)} · {m.kind} · {m.fit}
          </small>
          {page === 1 && (
            <small>
              {m.repo ? (
                <a
                  href={"https://huggingface.co/" + m.repo}
                  target="_blank"
                  rel="noreferrer"
                >
                  {m.license} ↗
                </a>
              ) : (
                m.license
              )}{" "}
              · {m.filename}
            </small>
          )}
          {m.id === "neutrino" && (
            <small>Requires Fermion runtime · see API</small>
          )}
          {d?.error && <small className="error">{d.error}</small>}
        </div>
        {loaded && <span className="live">Loaded</span>}
        {busy ? (
          <span>Loading…</span>
        ) : d && !d.error ? (
          <div>
            <small>
              {d.stage} {d.progress}%
            </small>
            <progress max="100" value={d.progress} />
          </div>
        ) : m.installed ? (
          <div className="row">
            {m.kind === "chat" && (
              <button onClick={() => open(m)}>
                Chat <ChevronRight />
              </button>
            )}
            {m.kind !== "transcription" && !loaded && (
              <button onClick={() => action("models/load", { model: m.id })}>
                Load
              </button>
            )}
            {m.kind === "transcription" && <a href="#audio">Transcribe ↗</a>}
            {page === 1 && (
              <button
                className="minimal"
                title="Remove model"
                onClick={() =>
                  confirm(
                    m.downloadable
                      ? "Delete downloaded weights for " + m.title + "?"
                      : "Unregister this model and keep its file?",
                  ) && action("models/remove", { model: m.id })
                }
              >
                <Trash2 />
              </button>
            )}
          </div>
        ) : m.downloadable ? (
          <button
            disabled={m.size / 2 ** 30 + s.settings.reserve_disk > h.disk && !d}
            onClick={() => action("models/pull", { model: m.id })}
          >
            <Download /> {d ? "Retry" : "Install"}
          </button>
        ) : (
          <small>File missing</small>
        )}
      </div>
    );
  };
  const preferred = s.models.find((m) => m.id === "qwen")!;
  return (
    <div className="shell">
      <aside>
        <a className="brand" href="#overview">
          <span className="mark">
            <Layers />
          </span>
          <strong>
            Local
            <br />
            Inference
          </strong>
        </a>
        <nav>
          {pages.map((p, i) => {
            const Icon = icons[i];
            return (
              <a
                key={p}
                className={i === page ? "chosen" : ""}
                href={"#" + p.toLowerCase()}
              >
                <Icon size={18} />
                {p}
              </a>
            );
          })}
        </nav>
        <div className="foot">
          <span className="tag">{h.backend.toUpperCase()}</span>
          <p>{g?.name || h.system}</p>
          <small>Engine v0.2.0</small>
        </div>
      </aside>
      <main>
        <header>
          <h1>{pages[page]}</h1>
          <div className="row">
            <span className={"live " + (offline || s.paused ? "off" : "")}>
              {offline
                ? "Disconnected"
                : s.paused
                  ? "Paused"
                  : s.busy
                    ? "Working"
                    : "Online"}
            </span>
            <button
              disabled={offline}
              onClick={() => action(s.paused ? "resume" : "pause")}
            >
              {s.paused ? <Play /> : <Pause />}
              {s.paused ? "Resume" : "Pause"}
            </button>
          </div>
        </header>
        {page !== 6 && (
          <a className="modeLink" href="#resources">
            <Gauge size={16} />
            {s.settings.profile} ·{" "}
            {s.gpu_released
              ? "GPU released"
              : s.background_paused
                ? "Background paused"
                : s.workers.length + " workers"}
            {s.reasons.length > 0 ? " · " + s.reasons.join(", ") : ""}
            <ChevronRight size={15} />
          </a>
        )}
        {error && (
          <div className="error row">
            <AlertCircle />
            {error}
            <button onClick={() => warn("")}>
              <X />
            </button>
          </div>
        )}
        {page === 0 && (
          <>
            <section className="hero">
              <div>
                <div className="eyebrow">
                  {s.loading
                    ? "LOADING MODEL"
                    : ready
                      ? "ACTIVE MODEL"
                      : "LOCAL SERVER"}
                </div>
                <h2>
                  {s.loading ||
                    ready?.title ||
                    (models.length
                      ? "Ready for a prompt"
                      : "Run your first model")}
                </h2>
                <p>
                  {ready
                    ? ready.filename
                    : models.length
                      ? models.length +
                        " chat models installed. Your data stays on this machine."
                      : "Start with Qwen3 4B. Install the weights and runtime once, then work offline."}
                </p>
                <div className="row">
                  {models.length ? (
                    <button
                      className="primary"
                      onClick={() =>
                        open(ready?.kind === "chat" ? ready : models[0])
                      }
                    >
                      Open playground <ArrowUpRight />
                    </button>
                  ) : (
                    <a className="button primary" href="#models">
                      Browse models <ArrowUpRight />
                    </a>
                  )}
                  {ready && (
                    <button onClick={() => action("models/unload")}>
                      Unload
                    </button>
                  )}
                </div>
              </div>
              <div className="wave">
                <div className="between">
                  <small>{g ? "GPU" : "CPU"} utilization</small>
                  <b>{history.at(-1)}%</b>
                </div>
                <div className="bars">
                  {Array.from({ length: 40 }, (_, i) => (
                    <i
                      key={i}
                      style={{
                        height: (history[i + history.length - 40] || 2) + "%",
                        opacity: i < 40 - history.length ? 0.2 : 1,
                      }}
                    />
                  ))}
                </div>
                <small>Recent activity · 2s intervals</small>
              </div>
            </section>
            <div className="metrics">
              {[
                ["GPU memory", g ? g.total - g.free : 0, g?.total],
                ["System memory", h.ram - h.available, h.ram],
                ["Free storage", h.disk, 0],
              ].map(([name, v, total], i) => (
                <section key={name}>
                  <div className="between">
                    {name}
                    {i === 2 ? <HardDrive /> : <Cpu />}
                  </div>
                  <h3>
                    {total || i === 2 ? Number(v).toFixed(1) : "—"}{" "}
                    <small>
                      {total ? "/ " + Number(total).toFixed(1) : ""} GiB
                    </small>
                  </h3>
                  {total ? (
                    <progress max={Number(total)} value={Number(v)} />
                  ) : (
                    <small>
                      {i === 2
                        ? s.settings.reserve_disk + " GiB reserved"
                        : "Shared or unavailable"}
                    </small>
                  )}
                </section>
              ))}
            </div>
            <section className="strip">
              {[
                ["Waiting", s.queued],
                [
                  "Last load",
                  s.stats.load_seconds ? s.stats.load_seconds + "s" : "—",
                ],
                [
                  "Decode speed",
                  s.stats.tokens_per_second
                    ? s.stats.tokens_per_second.toFixed(1) + " tok/s"
                    : "—",
                ],
                ["GPU temp", g ? g.temp + " °C" : "—"],
              ].map(([k, v]) => (
                <div key={k}>
                  <small>{k}</small>
                  <strong>{v}</strong>
                </div>
              ))}
            </section>
            <div className="between">
              <h3>
                {models.length
                  ? "Installed chat models"
                  : "Recommended starter"}
              </h3>
              <a href="#models">All models →</a>
            </div>
            <section className="list">
              {(models.length ? models : [preferred]).map(card)}
            </section>
          </>
        )}
        {page === 1 && (
          <>
            <p>
              Estimates use current free memory. Unload the active model to
              reclaim memory. Check each model’s license before installation.
            </p>
            <section className="list">{s.models.map(card)}</section>
            <h3>Bring your own weights</h3>
            <pre>
              inference add my-model path/to/model.gguf{"\n"}inference add
              custom owner/repo --filename model.gguf
            </pre>
          </>
        )}
        <div hidden={page !== 2}>
          <Chat
            key={target}
            models={models}
            initial={target || models[0]?.id}
            warn={warn}
          />
        </div>
        {page === 3 && (
          <>
            <Voice warn={warn} />
            <Audio warn={warn} />
          </>
        )}
        {page === 4 && <Docs />}
        {page === 6 && <Resources s={s} action={action} />}
        {page === 5 && <Settings initial={s.settings} action={action} />}
      </main>
    </div>
  );
}

function Chat({
  models,
  initial,
  warn,
}: {
  models: Model[];
  initial: string;
  warn: (s: string) => void;
}) {
  const [model, set] = useState(initial),
    [input, edit] = useState(""),
    [system, role] = useState(""),
    [temp, heat] = useState(0.7),
    [log, show] = useState<{ role: string; content: string }[]>([]),
    [busy, wait] = useState(false);
  const abort = useRef<AbortController | null>(null),
    end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [log]);
  useEffect(() => () => abort.current?.abort(), []);
  if (!models.length) return <a href="#models">Install a chat model first →</a>;
  const current = models.find((m) => m.id === model)?.id || models[0].id;
  async function send() {
    if (!input.trim() || busy) return;
    const messages = [...log, { role: "user", content: input }];
    show(messages);
    edit("");
    wait(true);
    warn("");
    const c = (abort.current = new AbortController());
    try {
      const r = await request(
        "/v1/chat/completions",
        {
          model: current,
          priority: "interactive",
          client_id: "playground",
          messages: system
            ? [{ role: "system", content: system }, ...messages]
            : messages,
          temperature: temp,
          stream: true,
          max_tokens: 1024,
        },
        c.signal,
      );
      let text = "";
      for await (const bit of tokens(r.body!)) {
        text += bit;
        show([...messages, { role: "assistant", content: text }]);
      }
    } catch (e) {
      if (!c.signal.aborted) warn(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <div className="row">
        <select
          aria-label="Chat model"
          value={current}
          disabled={busy}
          onChange={(e) => set(e.target.value)}
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.title}
            </option>
          ))}
        </select>
        <label>
          Temperature {temp}{" "}
          <input
            type="range"
            min="0"
            max="2"
            step=".1"
            value={temp}
            onChange={(e) => heat(+e.target.value)}
          />
        </label>
        <button disabled={busy} onClick={() => show([])}>
          <RotateCcw />
          Clear
        </button>
      </div>
      <input
        placeholder="Optional system prompt"
        value={system}
        onChange={(e) => role(e.target.value)}
      />
      <section className="chat">
        {log.length === 0 && (
          <div className="empty">
            <Terminal />
            <h3>Start a conversation</h3>
            <p>
              Switch models to compare responses. This conversation stays in
              memory.
            </p>
          </div>
        )}
        {log.map((line, i) => (
          <article key={i}>
            <small>{line.role}</small>
            {line.content}
          </article>
        ))}
        {busy && <small>Generating…</small>}
        <div ref={end} />
      </section>
      <div className="compose">
        <textarea
          placeholder="Message your local model"
          value={input}
          onChange={(e) => edit(e.target.value)}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              send();
            }
          }}
        />
        {busy ? (
          <button onClick={() => abort.current?.abort()}>
            <Square />
            Stop
          </button>
        ) : (
          <button className="primary" onClick={send}>
            <Send />
            Send
          </button>
        )}
      </div>
    </>
  );
}

function Audio({ warn }: { warn: (s: string) => void }) {
  const [text, edit] = useState(""),
    [url, play] = useState(""),
    [busy, set] = useState(false);
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );
  async function run(file?: File) {
    set(true);
    warn("");
    try {
      if (file) {
        const body = new FormData();
        body.append("file", file);
        const r = await fetch("/v1/audio/transcriptions", {
          method: "POST",
          body,
        });
        const d = await r.json();
        if (!r.ok) throw Error(d.detail);
        edit(d.text);
      } else {
        const r = await request("/v1/audio/speech", { input: text });
        play(URL.createObjectURL(await r.blob()));
      }
    } catch (e) {
      warn(String(e));
    } finally {
      set(false);
    }
  }
  return (
    <section>
      <h3>Transcribe with Whisper</h3>
      <p>
        Choose a 16 kHz mono, 16-bit WAV file. Install Whisper from Models
        first.
      </p>
      <input
        type="file"
        accept=".wav"
        disabled={busy}
        onChange={(e) => e.target.files?.[0] && run(e.target.files[0])}
      />
      <h3>Speak with ZONOS3</h3>
      <p>Requires a registered ZONOS3 build or a local server on port 1919.</p>
      <textarea
        value={text}
        placeholder="Enter text or transcribe a recording"
        onChange={(e) => edit(e.target.value)}
      />
      <button disabled={!text || busy} onClick={() => run()}>
        <Play />
        {busy ? "Working…" : "Generate speech"}
      </button>
      {url && <audio controls src={url} />}
    </section>
  );
}

function Docs() {
  const [copied, copy] = useState(false);
  const code =
    'from openai import OpenAI\n\nclient = OpenAI(base_url="' +
    location.origin +
    '/v1", api_key="local")\nanswer = client.chat.completions.create(\n    model="fast",\n    messages=[{"role":"user", "content":"Hello!"}]\n)\nprint(answer.choices[0].message.content)';
  return (
    <>
      <section>
        <div className="between">
          <h3>OpenAI client</h3>
          <button
            onClick={async () => {
              await navigator.clipboard.writeText(code);
              copy(true);
            }}
          >
            {copied ? <Check /> : <Copy />}Copy
          </button>
        </div>
        <pre>{code}</pre>
        <a href="/v1/models" target="_blank">
          Inspect installed models ↗
        </a>
      </section>
      <h3>Optional Fermion runtime</h3>
      <p>
        Install separately, restart this server and download Neutrino-2 under
        Models. Check the runtime license first.
      </p>
      <pre>uv tool install "fermion-research[cuda]==0.3.46"</pre>
      <h3>Routes</h3>
      <pre>
        {[
          "GET   /v1/models",
          "POST  /v1/chat/completions",
          "POST  /v1/embeddings",
          "POST  /v1/audio/transcriptions",
          "POST  /v1/audio/speech",
          "WS    /v1/realtime",
          "GET   /admin/status",
          "GET   /admin/resources",
          "GET   /admin/workers",
          "GET   /admin/queue",
        ].join("\n")}
      </pre>
    </>
  );
}

function Settings({
  initial,
  action,
}: {
  initial: Config;
  action: (p: string, d: unknown) => Promise<boolean>;
}) {
  const [s, edit] = useState(initial),
    [saved, set] = useState(false);
  function change(v: Partial<Config>) {
    edit({ ...s, ...v });
    set(false);
  }
  return (
    <section>
      <h3>Runtime</h3>
      <p>
        Change profiles in <a href="#resources">Resources</a>. Saving unloads
        idle workers. Use −1 for automatic GPU placement or 0 for CPU only.
      </p>
      <div className="fields">
        {(
          [
            "context",
            "cpu_percent",
            "gpu_slots",
            "resident_models",
            "competing_gpu_percent",
            "background_delay_ms",
            "threads",
            "gpu_layers",
            "reserve_vram",
            "reserve_ram",
            "reserve_disk",
            "idle_seconds",
          ] as const
        ).map((key) => (
          <label key={key}>
            {key.replaceAll("_", " ")}
            {key.startsWith("reserve") ? " (GiB)" : ""}
            <input
              type="number"
              step={
                key === "cpu_percent"
                  ? 0.25
                  : key.startsWith("reserve")
                    ? 0.1
                    : 1
              }
              value={s[key]}
              onChange={(e) => change({ [key]: +e.target.value })}
            />
          </label>
        ))}
      </div>
      <h3>Model aliases</h3>
      <div className="fields">
        {Object.entries(s.aliases).map(([key, val]) => (
          <label key={key}>
            {key}
            <input
              value={val}
              onChange={(e) =>
                change({ aliases: { ...s.aliases, [key]: e.target.value } })
              }
            />
          </label>
        ))}
      </div>
      <button
        className="primary"
        onClick={async () => set(await action("settings", s))}
      >
        {saved ? "Saved" : "Save settings"}
      </button>
    </section>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
