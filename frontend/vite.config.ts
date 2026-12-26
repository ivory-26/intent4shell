import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { assertDeployEnv, buildConnectSrcMeta } from "./deploy-env";

const DEFAULT_SITE_URL = "https://intent4shell.vercel.app/";
const CHARSET_META_RE = /<meta\s+charset=["']?utf-8["']?\s*\/?>/i;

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
    {
      name: "deploy-env-guard",
      apply: "build",
      configResolved() {
        assertDeployEnv(process.env);
      },
      transformIndexHtml(html) {
        const meta = buildConnectSrcMeta(process.env, true);
        if (!meta) return html;
        if (!CHARSET_META_RE.test(html)) {
          throw new Error(
            "deploy-env-guard: index.html is missing the UTF-8 charset meta tag",
          );
        }
        // Keep <meta charset> first, then the CSP meta before any script tag.
        return html.replace(CHARSET_META_RE, (match) => `${match}\n    ${meta}`);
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
