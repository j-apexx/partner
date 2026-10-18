/**
 * The renderer entry point, for both windows.
 *
 * One bundle, two routes, chosen by the hash the main process loaded the window with (`#/main`
 * or `#/session`). No router library: a window never navigates -- a window *swap* is how this
 * app changes screens, because the overlay is a different kind of window rather than a different
 * page, and the main process is what owns that transition.
 */

import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'

import './index.css'
import { Dashboard } from './pages/Dashboard'
import { Session } from './pages/Session'
import { SignIn } from './pages/SignIn'
import { Spinner, TitleBar } from './ui'
import type { Account } from '@shared/types'

function MainWindow() {
  // `undefined` while the stored session is being read, which is a different thing from "signed
  // out": rendering the sign-in form for a frame and then replacing it is a flash of the one
  // screen a returning user should never see.
  const [user, setUser] = useState<Account | null | undefined>(undefined)

  useEffect(() => {
    void window.ms.auth.current().then(setUser, () => setUser(null))
    // Any 401, anywhere, lands here: the token has already been dropped in the main process.
    return window.ms.onSignedOut(() => setUser(null))
  }, [])

  if (user === undefined) {
    return (
      <div className="flex h-full flex-col">
        <TitleBar />
        <div className="flex flex-1 items-center justify-center">
          <Spinner label="Starting up" />
        </div>
      </div>
    )
  }
  return user ? (
    <Dashboard user={user} onSignOut={() => setUser(null)} />
  ) : (
    <SignIn onSignedIn={setUser} />
  )
}

const root = document.getElementById('root')
if (!root) throw new Error('no #root in index.html')

createRoot(root).render(
  <StrictMode>{window.location.hash === '#/session' ? <Session /> : <MainWindow />}</StrictMode>,
)
