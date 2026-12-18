import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API this dashboard talks to when Vite serves it: `npm run dev`, and `vite preview` of the
// build, which is what `make run-server` runs (preview reuses `server.proxy` and
// `server.allowedHosts` below). When the API serves the build there is no proxy and no base
// URL at all: the server serves `dist/` itself, so every request below is same-origin. See
// server/src/routes/dashboard.py for why that is the deployment shape.
const SERVER = process.env.MS_SERVER ?? 'http://127.0.0.1:8000'

// Vite answers 403 to a request whose `Host` is a name it has not been told about -- "add it to
// server.allowedHosts" -- while a bare IP address is always allowed. So reaching this dev server
// at http://<ip>:5173 needs nothing here; reaching it at a DNS name needs the name:
//
//   MS_DASHBOARD_ALLOWED_HOSTS=dash.example.com npm run dev -- --host 0.0.0.0
//
// `vite preview` (`make run-server`) applies the same check and reads the same variable. A
// bundle served by the API (`make serve`) is static files, and the API has no such check.
const ALLOWED_HOSTS = (process.env.MS_DASHBOARD_ALLOWED_HOSTS ?? '')
  .split(',')
  .map((host) => host.trim())
  .filter(Boolean)

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    ...(ALLOWED_HOSTS.length ? { allowedHosts: ALLOWED_HOSTS } : {}),
    // Proxied rather than configured as an absolute API base, so the browser sees the same
    // origin in development as in production -- no CORS, no preflight, and no code path that
    // exists only in one of the two.
    proxy: {
      '/v1': { target: SERVER, changeOrigin: true, ws: true },
      '/healthz': { target: SERVER, changeOrigin: true },
    },
  },
  build: {
    // Matches MS_DASHBOARD_DIR in the README, and the `assets/` prefix the server caches
    // immutably (the filenames are content-hashed).
    outDir: 'dist',
    sourcemap: true,
  },
})
