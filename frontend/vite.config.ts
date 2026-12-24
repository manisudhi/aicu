import { defineConfig } from "vite";

const backendHttp = process.env.VITE_BACKEND_URL ?? "http://127.0.0.1:8000";
const backendWs = backendHttp.replace(/^http/, "ws");

export default defineConfig({
  server: {
    port: 5173,
    host: "127.0.0.1",
    proxy: {
      "/network": backendHttp,
      "/status": backendHttp,
      "/health": backendHttp,
      "/replay": backendHttp,
      "/evaluation": backendHttp,
      "/compare": backendHttp,
      "/ws/compare": {
        target: backendWs,
        ws: true
      },
      "/ws": {
        target: backendWs,
        ws: true
      }
    }
  }
});
