import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In the browser the UI talks to `sx ui` / `sx serve` over HTTP (proxied in dev).
// Inside Tauri it talks to a Python sidecar over stdin/stdout — no port at all.
export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 5173,
    strictPort: true,
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 2000 },
});
