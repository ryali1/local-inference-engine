import { useEffect, useState } from "react";
import {
  Pause,
  Play,
  X,
  Gamepad2,
  Monitor,
  Leaf,
  Gauge,
  Power,
} from "lucide-react";
import { request, type State } from "./client";

type Sample = {
  at: number;
  cpu: number;
  managed: number;
  gpu: number | null;
  other: number | null;
  ram: number;
  vram: number | null;
};
type Job = {
  id: string;
  client_id: string;
  model: string;
  priority: string;
  state: string;
  reason: string;
  seconds: number;
};
type Report = {
  cpu_control: string;
  telemetry_ok: boolean;
  manual_background: boolean;
  history: Sample[];
};

const profiles = [
  ["balanced", "Balanced", "Everyday work", Monitor],
  ["eco", "Eco", "Lower CPU use", Leaf],
  ["performance", "Performance", "Higher throughput", Gauge],
  ["gaming", "Gaming", "CPU only · no background", Gamepad2],
] as const;

function Plot({
  data,
  label,
  metric,
  detail,
  caption,
}: {
  data: Sample[];
  label: string;
  metric: "cpu" | "gpu";
  detail: "managed" | "other";
  caption: string;
}) {
  const last = data.at(-1);
  const pct = (v?: number | null) => (v == null ? "—" : Math.round(v) + "%");
  const line = (key: typeof metric | typeof detail, color: string) => (
    <polyline
      points={data
        .map((p, i) =>
          [(i * 400) / Math.max(1, data.length - 1), 100 - (p[key] ?? 0)].join(
            ",",
          ),
        )
        .join(" ")}
      fill="none"
      vectorEffect="non-scaling-stroke"
      strokeWidth="2"
      stroke={color}
    />
  );
  return (
    <section>
      <div className="between">
        <strong>{label}</strong>
        <strong>{pct(last?.[metric])}</strong>
      </div>
      <svg
        viewBox="0 0 400 100"
        className="trend"
        role="img"
        aria-label={label + " recent utilization"}
        preserveAspectRatio="none"
      >
        {line(metric, "var(--accent)")}
        {line(detail, "#92c8fc")}
      </svg>
      <div className="between">
        <small>Total utilization</small>
        <small style={{ color: "#92c8fc" }}>
          {caption} {pct(last?.[detail])}
        </small>
      </div>
    </section>
  );
}

export function Resources({
  s,
  action,
}: {
  s: State;
  action: (path: string, data?: unknown) => Promise<boolean>;
}) {
  const [report, set] = useState<Report>();
  const [jobs, queue] = useState<Job[]>([]);
  const [range, span] = useState(60);
  useEffect(() => {
    let live = true;
    async function refresh() {
      try {
        const [data, q] = await Promise.all(
          ["resources", "queue"].map(async (key) =>
            (await request("/admin/" + key)).json(),
          ),
        );
        if (live) {
          set(data);
          queue(q);
        }
      } catch {
        if (live) set(undefined);
      }
    }
    refresh();
    const timer = setInterval(refresh, 1500);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);
  const cfg = s.settings,
    gpu = s.hardware.gpu;
  const history = report?.history ?? [];
  const data = history.filter((p) => p.at >= (history.at(-1)?.at ?? 0) - range);
  const held = s.paused || s.gpu_released || report?.manual_background;
  const mode = cfg.profile === "low" ? "eco" : cfg.profile;
  return (
    <div className="resources">
      <div className="profiles">
        {profiles.map(([key, label, desc, Icon]) => (
          <button
            key={key}
            aria-pressed={mode === key}
            onClick={() => {
              if (
                key !== "gaming" ||
                (!s.busy && !s.queued) ||
                confirm("Switch to gaming and stop all active requests?")
              )
                action("profile", { profile: key });
            }}
          >
            <Icon />
            <strong>{label}</strong>
            <small>{desc}</small>
          </button>
        ))}
      </div>
      <section>
        <div className="between">
          <h3>
            {s.paused
              ? "Paused"
              : s.gpu_released
                ? "GPU released"
                : s.background_paused
                  ? "Background work paused"
                  : "Background work enabled"}
          </h3>
          <a href="#settings">Edit limits</a>
        </div>
        <p>
          {s.reasons.length > 0
            ? s.reasons.join(" · ") +
              ". Automatic recovery after 15 seconds of headroom. "
            : null}
          {!report
            ? "Waiting for telemetry. "
            : !report.telemetry_ok
              ? "GPU monitoring unavailable. "
              : null}
          {cfg.cpu_percent}% CPU target · {cfg.threads} threads ·{" "}
          {cfg.gpu_slots} GPU slots · {report?.cpu_control}
        </p>
        <div className="row">
          {held && (
            <button className="primary" onClick={() => action("resume")}>
              <Play />
              Resume
            </button>
          )}
          <button
            disabled={s.background_paused}
            onClick={() => action("pause?background=true")}
          >
            <Pause />
            Pause background
          </button>
          <button
            disabled={s.gpu_released || mode === "gaming"}
            onClick={() => {
              if (
                !s.busy ||
                confirm("Stop GPU requests immediately and release GPU memory?")
              )
                action("release");
            }}
          >
            <Power />
            Release GPU
          </button>
        </div>
      </section>
      <div className="between">
        <h3>Utilization</h3>
        <select
          aria-label="Chart range"
          value={range}
          onChange={(e) => span(Number(e.target.value))}
        >
          <option value={60}>Last minute</option>
          <option value={300}>5 minutes</option>
          <option value={900}>15 minutes</option>
        </select>
      </div>
      <div className="plots">
        <Plot
          data={data}
          metric="cpu"
          label="CPU"
          detail="managed"
          caption="Workers"
        />
        {gpu && (
          <Plot
            data={data}
            metric="gpu"
            label={"GPU · " + gpu.temp + " °C"}
            detail="other"
            caption="Other apps"
          />
        )}
      </div>
      <p>
        {s.hardware.available.toFixed(1)} GiB RAM available · {cfg.reserve_ram}{" "}
        reserved
        {gpu &&
          "  /  " +
            gpu.free.toFixed(1) +
            " GiB VRAM free · " +
            cfg.reserve_vram +
            " target"}
      </p>
      <div className="between">
        <h3>Workers</h3>
        <small>
          {s.workers.reduce((n, w) => n + w.active, 0)} active slots
        </small>
      </div>
      <section>
        {!s.workers.length && <small>No models loaded</small>}
        {s.workers.map((w) => (
          <div className="model" key={w.model}>
            <div className="meta">
              <strong>
                {w.model} · {w.placement}
              </strong>
              <small>
                {w.state} · {w.cpu}% CPU · {w.rss_gib} GiB RAM · {w.threads}{" "}
                {w.threads === 1 ? "thread" : "threads"}
              </small>
            </div>
            <span>
              {w.active} / {w.slots} slots
            </span>
          </div>
        ))}
      </section>
      <h3>Requests</h3>
      <section>
        {!jobs.length && <small>No running or queued requests</small>}
        {jobs.map((j) => (
          <div className="model" key={j.id}>
            <div className="meta">
              <strong>
                {j.model} · {j.client_id}
              </strong>
              <small>
                {j.priority} · {j.state} · {j.seconds}s{" "}
                {j.reason ? " · " + j.reason : ""}
              </small>
            </div>
            <button onClick={() => action("requests/" + j.id + "/cancel")}>
              <X /> Cancel
            </button>
          </div>
        ))}
      </section>
    </div>
  );
}
