import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, the API is proxied so the browser sees one origin (no CORS, no keys in the
// frontend). The backend URL is the only backend detail the frontend knows.
const backend = process.env.VITE_BACKEND_URL || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: backend, changeOrigin: true },
      "/health": { target: backend, changeOrigin: true },
    },
  },
  test: { environment: "jsdom" },
});
