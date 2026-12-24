import type { ServerMessage } from "../types";

export type ConnectionState = "connecting" | "connected" | "reconnecting";

export interface WsClientHandlers {
  onMessage: (msg: ServerMessage) => void;
  onConnectionChange: (state: ConnectionState) => void;
}

export class SimWsClient {
  private ws: WebSocket | null = null;
  private reconnectAttempt = 0;
  private reconnectTimer: number | null = null;
  private closedByCaller = false;
  private readonly url: string;
  private readonly handlers: WsClientHandlers;

  constructor(handlers: WsClientHandlers, url?: string) {
    this.handlers = handlers;
    const isViteDev = Boolean(
      (import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV
    );
    if (url) {
      this.url = url;
    } else if (isViteDev || window.location.port === "5173") {
      // Connect via Vite dev proxy across any --frontend-port
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      this.url = `${proto}//${window.location.host}/ws`;
    } else {
      this.url = "ws://localhost:8000/ws";
    }
  }

  connect(): void {
    this.closedByCaller = false;
    this.openSocket();
  }

  private openSocket(): void {
    if (this.closedByCaller) return;
    this.handlers.onConnectionChange(
      this.reconnectAttempt === 0 ? "connecting" : "reconnecting"
    );

    const socket = new WebSocket(this.url);
    this.ws = socket;

    socket.onopen = () => {
      this.reconnectAttempt = 0;
      this.handlers.onConnectionChange("connected");
    };

    socket.onmessage = (event) => {
      try {
        const parsed = JSON.parse(String(event.data)) as ServerMessage;
        this.handlers.onMessage(parsed);
      } catch {
        // Ignore malformed server payload safely
      }
    };

    socket.onerror = () => {
      // Close triggers onclose reconnect flow
    };

    socket.onclose = () => {
      this.ws = null;
      if (this.closedByCaller) return;
      this.scheduleReconnect();
    };
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
    }
    const delayMs = Math.min(5000, 400 * Math.pow(1.5, this.reconnectAttempt));
    this.reconnectAttempt += 1;
    this.handlers.onConnectionChange("reconnecting");
    this.reconnectTimer = window.setTimeout(() => {
      this.openSocket();
    }, delayMs);
  }

  send(payload: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  dispose(): void {
    this.closedByCaller = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}
