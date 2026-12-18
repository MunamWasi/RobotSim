// Minimal JSON-RPC client for the RobotSim daemon (one request, one response).

type RpcFault = { code: number; message: string; data?: unknown };
type RpcResponse = { id: number; result?: unknown; error?: RpcFault };

/** The simulator refused a call. `data` carries what it can say about why (a scenario's problems, for one). */
export class RpcError extends Error {
  readonly code: number;
  readonly data: unknown;

  constructor(fault: RpcFault) {
    super(fault.message);
    this.name = "RpcError";
    this.code = fault.code;
    this.data = fault.data;
  }
}

type Pending = {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: number;
};

export class SimClient {
  private ws: WebSocket | null = null;
  private nextId = 1;
  private pending = new Map<number, Pending>();

  /** Called when an open socket closes (daemon stopped, network drop, or close()). */
  onClose: (() => void) | null = null;

  isConnected() {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  async connect(url: string) {
    if (this.isConnected()) return;
    // An attempt that never finished is given up for this one: there is one socket at a time.
    this.close();

    await new Promise<void>((resolve, reject) => {
      let opened = false;
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.onopen = () => {
        opened = true;
        resolve();
      };
      ws.onerror = () => {
        if (!opened) reject(new Error(`Could not reach the daemon at ${url}`));
      };

      ws.onmessage = (ev) => {
        let msg: RpcResponse;
        try {
          msg = JSON.parse(String(ev.data)) as RpcResponse;
        } catch {
          return;
        }
        if (typeof msg.id !== "number") return;

        const p = this.pending.get(msg.id);
        if (!p) return;
        this.pending.delete(msg.id);
        window.clearTimeout(p.timer);

        if (msg.error) p.reject(new RpcError(msg.error));
        else p.resolve(msg.result);
      };

      ws.onclose = () => {
        for (const p of this.pending.values()) {
          window.clearTimeout(p.timer);
          p.reject(new Error("Connection closed"));
        }
        this.pending.clear();
        if (this.ws === ws) this.ws = null;
        if (opened) this.onClose?.();
      };
    });
  }

  call<T = unknown>(method: string, params: Record<string, unknown> = {}, timeoutMs = 8000): Promise<T> {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("Not connected"));
    }

    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Timed out calling ${method}`));
      }, timeoutMs);

      this.pending.set(id, { resolve: (v) => resolve(v as T), reject, timer });
      ws.send(JSON.stringify({ id, method, params }));
    });
  }

  close() {
    const ws = this.ws;
    this.ws = null;
    if (ws) ws.close();
  }
}
