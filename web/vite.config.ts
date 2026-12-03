import { defineConfig } from "vite";

// On GitHub Actions the repo is known, so "Open in Colab" can open the request notebook straight from GitHub
// (public repos only). Elsewhere the page offers the notebook as a download. Override with VITE_COLAB_URL.
const repo = process.env.GITHUB_REPOSITORY;
process.env.VITE_COLAB_URL ??= repo
  ? `https://colab.research.google.com/github/${repo}/blob/${process.env.GITHUB_REF_NAME || "main"}/precompute/notebooks/bridgeatlas_request.ipynb`
  : "";

// BASE lets the same build serve from a subpath (e.g. GitHub Pages /<repo>/).
export default defineConfig({
  base: process.env.BASE ?? "./",
  build: { target: "es2022", sourcemap: true },
  // public/data holds ~15k generated files; watching them pins a CPU core.
  server: { watch: { ignored: ["**/public/data/**"] } },
});
