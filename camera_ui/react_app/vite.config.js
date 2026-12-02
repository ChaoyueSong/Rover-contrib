import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const VISER_PORT   = parseInt(process.env.VISER_PORT)   || 9997
const FASTAPI_PORT = parseInt(process.env.FASTAPI_PORT) || 9998
const REACT_PORT   = parseInt(process.env.REACT_PORT)   || 9999

export default defineConfig({
  plugins: [react()],
  server: {
    host: '0.0.0.0',
    port: REACT_PORT,
    strictPort: true,
    allowedHosts: true,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${FASTAPI_PORT}`,
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: '0.0.0.0',
    port: REACT_PORT,
    strictPort: true,
    allowedHosts: true,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${FASTAPI_PORT}`,
        changeOrigin: true,
      },
    },
  },
  define: {
    __VISER_PORT__: VISER_PORT,
    __FASTAPI_PORT__: FASTAPI_PORT,
  },
})
