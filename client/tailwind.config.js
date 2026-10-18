/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/renderer/index.html', './src/renderer/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        // One accent, used sparingly: primary actions, focus, the answer labels.
        accent: {
          300: '#a5b4fc',
          400: '#818cf8',
          500: '#6366f1',
          600: '#4f46e5',
        },
      },
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI Variable', 'Segoe UI', 'Roboto', 'sans-serif'],
        // An answer is read aloud off the screen, so it is prose and set as prose. The mono
        // face is for the things that are data: model ids, session ids, timings.
        mono: ['ui-monospace', 'SFMono-Regular', 'Cascadia Code', 'Menlo', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
}
