/**
 * The screenshot each ask sends, so the answer can use what is on screen: a coding problem, a
 * shared slide, an error message.
 *
 * Taken of the display under the cursor. With the hotkey that is the screen being looked at,
 * which is where the interview is. This app's own windows are left out of it, for the moment it
 * is taken only (see `hiddenFromCapture` in `windows.ts`), so the overlay never covers what it is
 * asking about.
 *
 * Scaled so its long edge is at most 1920 pixels, which keeps code legible to the vision model,
 * and sent as a JPEG, a few hundred kilobytes, over the same socket as the audio.
 */

import { desktopCapturer, screen } from 'electron'

import { hiddenFromCapture } from './windows'

const MAX_EDGE = 1920
const JPEG_QUALITY = 80

/** A `data:image/jpeg;base64,...` URL of the screen under the cursor, or null. */
export async function captureScreen(): Promise<string | null> {
  const display = screen.getDisplayNearestPoint(screen.getCursorScreenPoint())
  const scale = display.scaleFactor || 1
  const width = Math.round(display.size.width * scale)
  const height = Math.round(display.size.height * scale)
  const shrink = Math.min(1, MAX_EDGE / Math.max(width, height))
  const sources = await hiddenFromCapture(() =>
    desktopCapturer.getSources({
      types: ['screen'],
      thumbnailSize: { width: Math.round(width * shrink), height: Math.round(height * shrink) },
      fetchWindowIcons: false,
    }),
  )
  // `display_id` can be empty on Linux, where the first screen is the best guess there is.
  const source = sources.find((candidate) => candidate.display_id === String(display.id)) ?? sources[0]
  if (!source || source.thumbnail.isEmpty()) return null
  return `data:image/jpeg;base64,${source.thumbnail.toJPEG(JPEG_QUALITY).toString('base64')}`
}
