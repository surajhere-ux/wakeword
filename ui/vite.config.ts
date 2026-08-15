import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { fileURLToPath, URL } from 'node:url'

// The build lands in dashboard/static/dist, which Flask serves directly and
// the collector executable bundles. `npm run dev` proxies API + websocket
// traffic to the Python server so the UI can hot-reload against real data.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  build: {
    outDir: '../dashboard/static/dist',
    emptyOutDir: true,
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks: (id) =>
          id.includes('node_modules/recharts') || id.includes('node_modules/d3')
            ? 'charts'
            : undefined,
      },
    },
  },
  server: {
    port: 5173,
    host: true,
    proxy: {
      '/api': { target: 'http://localhost:8765', changeOrigin: true },
      '/socket.io': { target: 'http://localhost:8765', ws: true, changeOrigin: true },
    },
  },
})
