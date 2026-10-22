/**
 * The renderer entry point, for every window.
 *
 * One bundle, four routes, chosen by the hash the main process loaded the window with (`#/main`,
 * `#/session`, `#/captions` or `#/chat`). No router library: a window never navigates -- a window *swap* is how this
 * app changes screens, because the overlay is a different kind of window rather than a different
 * page, and the main process is what owns that transition.
 */

import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'

import './index.css'
import { Dashboard } from './pages/Dashboard'
import { Captions } from './pages/Captions'
import { Chat } from './pages/Chat'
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

  // Sign-in or the dashboard is on screen: the main process swaps the splash for this window.
  const starting = user === undefined
  useEffect(() => {
    if (!starting) requestAnimationFrame(() => window.ms.window.ready())
  }, [starting])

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
    <Dashboard user={user} onSignOut={() => setUser(null)} onUser={setUser} />
  ) : (
    <SignIn onSignedIn={setUser} />
  )
}

const route = window.location.hash
const isSession = route === '#/session'
const isCaptions = route === '#/captions'
const isChat = route === '#/chat'
// The overlay windows are see-through; this drops the page's opaque background to match.
if (isSession || isCaptions || isChat) document.documentElement.classList.add('overlay')

const root = document.getElementById('root')
if (!root) throw new Error('no #root in index.html')

createRoot(root).render(
  <StrictMode>
    {isSession ? <Session /> : isCaptions ? <Captions /> : isChat ? <Chat /> : <MainWindow />}
  </StrictMode>,
)
