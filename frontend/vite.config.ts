import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8001",
      "/documents": "http://localhost:8001",
      "/ingestion": "http://localhost:8001",
      "/health": "http://localhost:8001",
    },
  },
});
