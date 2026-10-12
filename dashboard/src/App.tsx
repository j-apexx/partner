import { Navigate, Route, Routes } from 'react-router-dom'

import { RequireAdmin } from './auth/session'
import Layout from './components/Layout'
import SessionDetailPage from './pages/SessionDetail'
import SessionsPage from './pages/Sessions'
import SettingsPage from './pages/Settings'
import SignInPage from './pages/SignIn'
import UsersPage from './pages/Users'

export default function App() {
  return (
    <Routes>
      <Route path="/signin" element={<SignInPage />} />
      <Route
        element={
          <RequireAdmin>
            <Layout />
          </RequireAdmin>
        }
      >
        <Route path="/" element={<Navigate to="/sessions" replace />} />
        <Route path="/users" element={<UsersPage />} />
        <Route path="/sessions" element={<SessionsPage />} />
        <Route path="/sessions/:id" element={<SessionDetailPage />} />
        <Route path="/settings" element={<SettingsPage />} />
      </Route>
      {/* The server answers every unknown path with index.html, so a typo arrives here rather
          than at a 404 page from the API. */}
      <Route path="*" element={<Navigate to="/sessions" replace />} />
    </Routes>
  )
}
