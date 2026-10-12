import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'

import App from './App'
import { ApiError } from './api/client'
import { AuthProvider } from './auth/session'
import './index.css'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      // Operator-facing data that changes underneath you: a live meeting's turn count, a key
      // that has just started cooling. Short and refetched on focus rather than polled.
      staleTime: 5_000,
      refetchOnWindowFocus: true,
      retry: (failureCount, error) => {
        // Nothing the server refused is worth asking again: a 401 has already ended the
        // session, and a 403/404/409/422 is an answer. A 503 means the database is not there,
        // which a retry does not change either.
        if (error instanceof ApiError) return false
        return failureCount < 2
      },
    },
  },
})

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      {/* BrowserRouter, not HashRouter: the server serves index.html for any unknown path, so
          real URLs work on a refresh. See routes/dashboard.py. */}
      <BrowserRouter>
        <AuthProvider>
          <App />
        </AuthProvider>
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
)
