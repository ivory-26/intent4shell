import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const DEFAULT_SITE_URL = "https://intent4shell.vercel.app/";

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    {
      name: "inject-site-url",
      transformIndexHtml(html) {
        const raw = process.env.VITE_SITE_URL?.trim();
        const siteUrl = raw ? `${raw.replace(/\/+$/, "")}/` : DEFAULT_SITE_URL;
        return html.replaceAll(DEFAULT_SITE_URL, siteUrl);
      },
    },
  ],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    strictPort: true,
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
