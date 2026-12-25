import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

export default defineConfig({
  // GitHub Pages project site: https://turing-biotech.github.io/canis-breed-classification/
  base: "/canis-breed-classification/",
  plugins: [solid()],
  server: {
    port: 3000,
    proxy: {
      // Forward /api to the local inference backend during development.
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: true,
  },
});
