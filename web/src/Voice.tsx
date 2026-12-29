import { useEffect, useRef, useState } from "react";
import { Mic, Square } from "lucide-react";

export function wav(samples: Float32Array) {
  const bytes = new ArrayBuffer(44 + 2 * samples.length),
    v = new DataView(bytes);
  const write = (i: number, s: string) =>
    [...s].forEach((c, j) => v.setUint8(i + j, c.charCodeAt(0)));
  write(0, "RIFF");
  v.setUint32(4, bytes.byteLength - 8, true);
  write(8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true);
  v.setUint32(28, 32000, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  write(36, "data");
  v.setUint32(40, samples.length * 2, true);
  samples.forEach((x, i) =>
    v.setInt16(
      44 + i * 2,
      Math.round(32767 * Math.max(-1, Math.min(1, x))),
      true,
    ),
  );
  return bytes;
}

export function Voice({ warn }: { warn: (s: string) => void }) {
  const [status, set] = useState(""),
    [line, hear] = useState(""),
    [answer, show] = useState("");
  const cancel = useRef(() => {}),
    finish = useRef(() => {});
  useEffect(() => () => cancel.current(), []);
  async function start() {
    cancel.current();
    warn("");
    hear("");
    show("");
    set("Opening microphone");
    let ctx: AudioContext | undefined,
      socket: WebSocket | undefined,
      mic: MediaStream | undefined,
      timer = 0,
      stopped = false;
    function release() {
      clearInterval(timer);
      mic?.getTracks().forEach((t) => t.stop());
    }
    function stop() {
      stopped = true;
      release();
      socket?.close();
      void ctx?.close();
      set("");
    }
    cancel.current = stop;
    try {
      ctx = new AudioContext();
      await ctx.resume();
      mic = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true },
      });
      if (stopped) {
        release();
        return;
      }
      const analyser = ctx.createAnalyser();
      ctx.createMediaStreamSource(mic).connect(analyser);
      const buf = new Float32Array(analyser.fftSize);
      const rec = new MediaRecorder(mic),
        chunks: Blob[] = [];
      rec.ondataavailable = (e) => chunks.push(e.data);
      rec.start();
      const begin = performance.now();
      let spoke = 0;
      set("Listening");
      const audio = await new Promise<Blob>((resolve) => {
        rec.onstop = () => resolve(new Blob(chunks, { type: rec.mimeType }));
        finish.current = () => {
          if (rec.state === "recording") rec.stop();
        };
        timer = window.setInterval(() => {
          analyser.getFloatTimeDomainData(buf);
          const now = performance.now();
          if (
            Math.sqrt(buf.reduce((sum, v) => sum + v * v, 0) / buf.length) >
            0.025
          )
            spoke = now;
          if ((spoke && now - spoke > 1000) || now - begin > 30000)
            finish.current();
        }, 80);
      });
      release();
      if (stopped) return;
      set("Transcribing");
      const decoded = await ctx.decodeAudioData(await audio.arrayBuffer());
      const converted = new OfflineAudioContext(
        1,
        Math.ceil(decoded.duration * 16000),
        16000,
      );
      const input = converted.createBufferSource();
      input.buffer = decoded;
      input.connect(converted.destination);
      input.start();
      const data = wav((await converted.startRendering()).getChannelData(0));
      if (stopped) return;
      const ws = (socket = new WebSocket(
        "ws://" + location.host + "/v1/realtime",
      ));
      ws.binaryType = "arraybuffer";
      let next = 0,
        tail = new Uint8Array(),
        done = false;
      ws.onopen = () => ws.send(data);
      ws.onclose = () => {
        if (!stopped && !done) {
          warn("Voice connection closed");
          stop();
        }
      };
      ws.onmessage = ({ data }) => {
        if (stopped || !ctx) return;
        if (typeof data === "string") {
          const msg = JSON.parse(data);
          if (msg.type === "transcript") {
            hear(msg.text);
            set("Thinking");
          }
          if (msg.type === "reply") {
            show(msg.text);
            set("Synthesizing");
          }
          if (msg.type === "error") {
            warn(msg.detail);
            stop();
          }
          if (msg.type === "done") {
            done = true;
            timer = window.setTimeout(
              stop,
              Math.max(100, (next - ctx.currentTime) * 1000 + 100),
            );
          }
          return;
        }
        const bytes = new Uint8Array(tail.length + data.byteLength);
        bytes.set(tail);
        bytes.set(new Uint8Array(data), tail.length);
        const count = Math.floor(bytes.length / 4);
        tail = bytes.slice(4 * count);
        if (!count) return;
        const buffer = ctx.createBuffer(1, count, 44100);
        buffer.copyToChannel(new Float32Array(bytes.buffer, 0, count), 0);
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(ctx.destination);
        next = Math.max(next, ctx.currentTime + 0.04);
        source.start(next);
        next += buffer.duration;
        set("Speaking");
      };
    } catch (e) {
      if (!stopped) {
        warn(String(e));
        stop();
      }
    }
  }
  return (
    <section>
      <h3>Voice conversation</h3>
      <p>
        Ask a question aloud. A one-second pause ends recording. Requires
        Whisper, the fast chat model and ZONOS3. Each turn starts fresh.
      </p>
      <div className="row">
        {!status ? (
          <button className="primary" onClick={start}>
            <Mic />
            Start talking
          </button>
        ) : (
          <>
            <span className="live">{status}</span>
            {status === "Listening" ? (
              <button onClick={() => finish.current()}>Send now</button>
            ) : (
              <button onClick={start}>
                <Mic />
                Interrupt and speak
              </button>
            )}
            <button onClick={() => cancel.current()}>
              <Square />
              Cancel
            </button>
          </>
        )}
      </div>
      {line && <p>{line}</p>}
      {answer && <article>{answer}</article>}
    </section>
  );
}
