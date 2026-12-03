import { defineConfig } from "vite";

// "Open in Colab" opens the request notebook straight from the public GitHub repo. The repo comes from the CI
// environment (GitHub Actions, Vercel) and defaults to the canonical one. Override with VITE_COLAB_URL.
const env = process.env;
const repo = env.GITHUB_REPOSITORY
  ?? (env.VERCEL_GIT_REPO_OWNER && env.VERCEL_GIT_REPO_SLUG ? `${env.VERCEL_GIT_REPO_OWNER}/${env.VERCEL_GIT_REPO_SLUG}` : "dhilipkumar99/bridgeatlas");
const ref = env.GITHUB_REF_NAME || env.VERCEL_GIT_COMMIT_REF || "main";
env.VITE_COLAB_URL ??= `https://colab.research.google.com/github/${repo}/blob/${ref}/precompute/notebooks/bridgeatlas_request.ipynb`;

// BASE lets the same build serve from a subpath (e.g. GitHub Pages /<repo>/).
export default defineConfig({
  base: process.env.BASE ?? "./",
  build: { target: "es2022", sourcemap: true },
  // public/data holds ~15k generated files; watching them pins a CPU core.
  server: { watch: { ignored: ["**/public/data/**"] } },
});
