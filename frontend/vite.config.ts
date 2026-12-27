import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': 'http://localhost:8501',
      '/results': 'http://localhost:8501',
      '/ws': {
        target: 'ws://localhost:8501',
        ws: true,
      },
    },
  },
})
