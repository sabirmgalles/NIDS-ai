import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// En dev : `npm run dev` (port 5173) proxifie l'API et le WebSocket vers le backend (8420).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8420',
      '/datasets': 'http://127.0.0.1:8420',
      '/ws': { target: 'ws://127.0.0.1:8420', ws: true },
    },
  },
})
