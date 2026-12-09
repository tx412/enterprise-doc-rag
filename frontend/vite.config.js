import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// dev 时把 /api 请求代理到 FastAPI 后端，免 CORS
// preview（npm run preview，服务 dist/）用同一份代理，目标可用 VITE_API_TARGET 覆盖
const target = process.env.VITE_API_TARGET || 'http://localhost:8000'
// 公开演示构建：RAG_DEMO_BUILD=1 时 publicDir 整个关掉 —— 课件 HTML（lesson-0*.html /
// rag-handout.html）只留在本地 dev 服务上，不进 dist_demo，公网也就拿不到。
const demoBuild = process.env.RAG_DEMO_BUILD === '1'

export default defineConfig({
  plugins: [react()],
  publicDir: demoBuild ? false : 'public',
  server: {
    proxy: {
      '/api': target,
    },
  },
  preview: {
    proxy: {
      '/api': target,
    },
    // vite 6 默认拒绝非本机 Host 头（否则任何人拿域名指过来都能白拿站点）。
    // 公网演示走的是 trycloudflare 随机子域，重启就会换名字，所以按后缀放行整段。
    allowedHosts: ['.trycloudflare.com'],
  },
})
