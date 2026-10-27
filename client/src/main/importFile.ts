/**
 * Reading a profile or an interview transcript from a file the user picks, as plain text.
 *
 * Here rather than in the renderer because the renderer has no filesystem. Word and PDF are
 * read with `mammoth` and `unpdf`, loaded only when such a file is picked: both are large, and
 * most imports are text.
 */

import { readFile, stat } from 'node:fs/promises'
import { basename, extname } from 'node:path'

import { dialog } from 'electron'

import type { ImportedFile } from '@shared/types'

import { ApiError } from './api'

/** Larger than any transcript or profile; a file this big is not one. */
const MAX_FILE_BYTES = 20 * 1024 * 1024

const TEXT = ['txt', 'md', 'markdown', 'text', 'vtt', 'srt']
const EXTENSIONS = [...TEXT, 'docx', 'pdf']

/** Ask for a file and read it, or null when the dialog was cancelled. */
export async function pickAndRead(title: string): Promise<ImportedFile | null> {
  const result = await dialog.showOpenDialog({
    title,
    filters: [
      { name: 'Text, Word or PDF', extensions: EXTENSIONS },
      { name: 'All files', extensions: ['*'] },
    ],
    properties: ['openFile'],
  } as Electron.OpenDialogOptions)
  const path = result.canceled ? null : result.filePaths[0]
  return path ? readAsText(path) : null
}

export async function readAsText(path: string): Promise<ImportedFile> {
  const name = basename(path)
  const info = await stat(path)
  if (info.size > MAX_FILE_BYTES) {
    throw new ApiError(400, 'file_too_large', `${name} is larger than 20 MB; that is not a transcript`)
  }
  const ext = extname(path).slice(1).toLowerCase()
  let text: string
  if (ext === 'docx') {
    text = await readDocx(path)
  } else if (ext === 'pdf') {
    text = await readPdf(path)
  } else if (TEXT.includes(ext) || !ext) {
    text = (await readFile(path, 'utf8')).replace(/^﻿/, '')
  } else {
    throw new ApiError(400, 'unsupported_file', `${name}: pick a .txt, .md, .vtt, .srt, .docx or .pdf file`)
  }
  text = text.replace(/\r\n?/g, '\n').trim()
  if (!text) throw new ApiError(400, 'empty_file', `${name} has no text in it`)
  return { name, text }
}

async function readDocx(path: string): Promise<string> {
  const mod = await import('mammoth')
  // A CommonJS module: its functions are on the module or on `default`, depending on the bundle.
  const mammoth = ((mod as unknown as { default?: typeof mod }).default ?? mod) as typeof mod
  const result = await mammoth.extractRawText({ path })
  return result.value
}

async function readPdf(path: string): Promise<string> {
  const { extractText, getDocumentProxy } = await import('unpdf')
  const bytes = await readFile(path)
  const pdf = await getDocumentProxy(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength))
  const { text } = await extractText(pdf, { mergePages: false })
  return (Array.isArray(text) ? text : [text]).join('\n')
}
