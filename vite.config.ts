import { defineConfig, type Plugin } from "vite";

// In development, serve the API and share links from the same server as the app.
function api(): Plugin {
  return {
    name: "verifur-api",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        if (!req.url || !(/^\/api\//.test(req.url) || /^\/s\//.test(req.url))) return next();
        const mod = await server.ssrLoadModule("/server/api.ts");
        await mod.handleApi(req, res);
      });
    },
  };
}

export default defineConfig({
  plugins: [api()],
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  build: { target: "es2022" },
  server: { host: true },
});
