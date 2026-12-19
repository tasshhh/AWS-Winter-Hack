import tailwind from "@tailwindcss/vite";
import { viteSingleFile } from "vite-plugin-singlefile";
import { loadEnv } from "vite";

export default ({ mode }) => {
  const config = {
    plugins: [tailwind(), viteSingleFile()],
    esbuild: { jsx: "automatic" },
  };
  if (["backend-fixture", "backend-live"].includes(mode)) {
    const env = loadEnv(mode, process.cwd());
    let url;
    try { url = new URL(env.VITE_API_BASE); } catch { /* Report the configuration error below. */ }
    if (!url || url.protocol !== "https:" || url.username || url.password || url.search || url.hash ||
        /^(localhost|127(?:\.\d+){3}|\[::1\])$/.test(url.hostname)) {
      throw new Error("Backend deployment builds require an explicit public HTTPS VITE_API_BASE (no credentials, query or fragment).");
    }
    config.define = {
      "import.meta.env.VITE_JOURNEY_MODE": JSON.stringify("backend"),
      "import.meta.env.VITE_BACKEND_MODE": JSON.stringify(mode === "backend-live" ? "live" : "fixture"),
      "import.meta.env.VITE_API_BASE": JSON.stringify(env.VITE_API_BASE),
    };
  }
  return config;
};
