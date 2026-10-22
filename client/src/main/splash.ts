/**
 * The splash window's page: the logo, the name and a spinner, shown from the moment the app
 * starts until the main window has its first screen (sign-in or the dashboard) to show.
 *
 * One self-contained page, loaded as a `data:` URL: no renderer bundle, no preload, no script,
 * so it paints in a few milliseconds while the main window is still loading the real thing.
 * Its colours and logo copy the app's own (`tailwind.config.js`, `Logo` in `ui.tsx`).
 */

export const SPLASH_WIDTH = 320
export const SPLASH_HEIGHT = 200

export const SPLASH_HTML = `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>meeting-support</title>
<style>
  html, body { margin: 0; height: 100%; }
  body {
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 14px;
    background: #09090b; color: #e4e4e7; user-select: none; cursor: default;
    font: 13px Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI Variable', 'Segoe UI', Roboto, sans-serif;
    border: 1px solid rgba(255, 255, 255, 0.08); box-sizing: border-box;
    -webkit-app-region: drag;
  }
  .logo {
    width: 44px; height: 44px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
    background: linear-gradient(to bottom right, #818cf8, #4f46e5); color: #fff;
  }
  .name { font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }
  .status { display: flex; align-items: center; gap: 8px; color: #a1a1aa; }
  .spinner {
    width: 12px; height: 12px; border-radius: 50%; box-sizing: border-box;
    border: 2px solid #3f3f46; border-top-color: #818cf8; animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
  <div class="logo">
    <svg viewBox="0 0 16 16" width="26" height="26" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
      <path d="M3 7v2M6 4.5v7M9 6v4M12 3.5v9"/>
    </svg>
  </div>
  <div class="name">meeting-support</div>
  <div class="status"><span class="spinner"></span>Starting…</div>
</body>
</html>`

/** The page as a URL to load. */
export function splashUrl(): string {
  return `data:text/html;charset=utf-8,${encodeURIComponent(SPLASH_HTML)}`
}
