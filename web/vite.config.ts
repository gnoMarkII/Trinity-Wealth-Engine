import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    // The default 5 s suits an idle machine; page tests outlast it when other suites run alongside
    testTimeout: 20_000,
  },
  server: {
    proxy: {
      // ให้ /api/* และ /health ไหลไปที่ FastAPI (uvicorn api.main:app) แบบ same-origin
      // จาก browser — เลี่ยงต้องตั้ง CORS เพราะ auth ใช้ cookie
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/health': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
