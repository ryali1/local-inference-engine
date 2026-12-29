import { it, expect } from "vitest";
import { tokens, gib } from "./client";
it("decodes split UTF-8 events and ignores keepalives", async () => {
  const bytes = new TextEncoder().encode(
    ': ping\r\ndata: {"choices":[{"delta":{"content":"Hi 😊"}}]}\r\n\r\ndata: [DONE]\n',
  );
  const s = new ReadableStream<Uint8Array>({
    start(c) {
      for (const b of bytes) c.enqueue(Uint8Array.of(b));
      c.close();
    },
  });
  let text = "";
  for await (const chunk of tokens(s)) text += chunk;
  expect(text).toBe("Hi 😊");
  expect(gib(2 ** 30)).toBe("1.00 GiB");
});
import { wav } from "./Voice";
it("encodes microphone samples as signed PCM16", () => {
  const b = new DataView(wav(new Float32Array([0, 1, -2])));
  expect(b.getUint32(24, true)).toBe(16000);
  expect(b.getUint32(40, true)).toBe(6);
  expect(b.getInt16(48, true)).toBe(-32767);
});
