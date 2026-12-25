import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteStaticCopy } from "vite-plugin-static-copy";

// Cesium loads its workers and textures at run time from this folder
const cesium = "node_modules/cesium/Build/Cesium";

export default defineConfig({
  plugins: [
    react(),
    viteStaticCopy({
      targets: ["Workers", "ThirdParty", "Assets", "Widgets"].map((name) => ({
        src: `${cesium}/${name}`,
        dest: "cesium",
      })),
    }),
  ],
  define: { CESIUM_BASE_URL: JSON.stringify("/cesium") },
  // the Host header is left as it is, so that the service sees uploads and questions come from its own page
  server: {
    port: 5173,
    // set OCEANSCOPE_API when the service is not on port 8000
    proxy: { "/api": { target: process.env.OCEANSCOPE_API ?? "http://127.0.0.1:8000", changeOrigin: false } },
  },
  build: { chunkSizeWarningLimit: 4000 },
});
