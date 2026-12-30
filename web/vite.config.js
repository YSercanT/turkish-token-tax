import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // relative paths, so the build also works under github.io/turkish-token-tax/
  server: { fs: { allow: [".."] } }, // the page imports ../results/results.json
});
