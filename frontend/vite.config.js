import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// dev 时把 /api 请求代理到 FastAPI 后端，免 CORS
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://localhost:8000',
    },
  },
})
