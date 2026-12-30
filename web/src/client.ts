export type Model = {
  id: string;
  title: string;
  repo: string;
  size: number;
  license: string;
  installed: boolean;
  kind: string;
  fit: string;
  downloadable: boolean;
  filename: string;
};
export type Config = {
  profile: string;
  cpu_percent: number;
  gpu_slots: number;
  resident_models: number;
  competing_gpu_percent: number;
  background_delay_ms: number;
  context: number;
  threads: number;
  gpu_layers: number;
  reserve_vram: number;
  reserve_ram: number;
  reserve_disk: number;
  idle_seconds: number;
  aliases: Record<string, string>;
};
export type State = {
  hardware: {
    gpu?: {
      name: string;
      total: number;
      free: number;
      usage: string;
      temp: string;
    };
    ram: number;
    available: number;
    disk: number;
    cores: number;
    system: string;
    cpu: number;
    backend: string;
  };
  models: Model[];
  settings: Config;
  active?: string;
  loading?: string;
  busy: boolean;
  paused: boolean;
  background_paused: boolean;
  gpu_released: boolean;
  reasons: string[];
  workers: {
    model: string;
    placement: string;
    active: number;
    slots: number;
    state: string;
    cpu: number;
    rss_gib: number;
    threads: number;
  }[];
  queued: number;
  stats: {
    tokens_per_second?: number;
    load_seconds?: number;
    seconds?: number;
  };
  downloads: Record<
    string,
    { stage: string; progress: number; error?: string }
  >;
};

export async function request(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
) {
  const r = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json", "X-Inference": "1" },
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok) {
    const e = await r.json().catch(() => ({}));
    throw Error(
      typeof e.detail === "string"
        ? e.detail
        : e.detail?.[0]?.msg || "Request failed (" + r.status + ")",
    );
  }
  return r;
}

export async function* tokens(stream: ReadableStream<Uint8Array>) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop()!;
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") return;
        const msg = JSON.parse(data);
        if (msg.error) throw Error("Worker interrupted");
        const text = msg.choices?.[0]?.delta?.content;
        if (text) yield text as string;
      }
    }
    throw Error("Stream ended early");
  } finally {
    reader.releaseLock();
  }
}

export const gib = (bytes: number) => (bytes / 2 ** 30).toFixed(2) + " GiB";
