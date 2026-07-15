/**
 * SSE 解析：把 ReadableStream 的原始字节切成事件帧。
 *
 * 不用 EventSource（只支持 GET）；/chat/stream 是 POST，用 fetch + ReadableStream（§3.4）。
 * 协议：每帧以 `data: {json}\n\n` 结尾（后端 _sse，main.py:479-485）。跨 chunk 读取会把一帧
 * 拆成多块——用 buffer 累积，只在完整帧（含 \n\n 终止符）时 yield，避免截断 JSON。
 */

/**
 * 把一个 Response（fetch 的 body）逐帧 yield 出事件对象。
 * @throws SyntaxError JSON 解析失败（脏帧）；调用方按 error 事件处理
 */
export async function* parseSseStream(
  response: Response,
): AsyncGenerator<Record<string, unknown>> {
  if (!response.body) {
    throw new Error("响应无 body（流式不可用）");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }); // stream:true 保留跨块的多字节字符
      // 按 \n\n 切帧；最后一段可能不完整（无 \n\n 终止），留在 buffer 等下次
      let sep: number;
      while ((sep = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        const evt = parseFrame(frame);
        if (evt) yield evt;
      }
    }
    // 流结束：flush TextDecoder（stream:true 模式可能缓存未完成的多字节序列）。
    // 后端 _sse 产出完整 UTF-8，正常无残留；此 flush 是 TextDecoder 标准收尾，防御边界。
    buffer += decoder.decode();
    // 流结束后 buffer 里若有残留完整 data 行（后端未以 \n\n 收尾的边界），也尝试解析一次
    if (buffer.trim()) {
      const evt = parseFrame(buffer);
      if (evt) yield evt;
    }
  } finally {
    reader.releaseLock();
  }
}

/** 解析单个 SSE 帧（可能多行，只取 data: 行拼）。 */
function parseFrame(frame: string): Record<string, unknown> | null {
  const dataLines = frame
    .split("\n")
    .filter((l) => l.startsWith("data:"))
    .map((l) => l.slice(5).trimStart()); // 去掉 "data:" 前缀（容许 "data: " 或 "data:"）
  if (dataLines.length === 0) return null;
  const payload = dataLines.join("\n");
  if (!payload) return null;
  return JSON.parse(payload) as Record<string, unknown>;
}
