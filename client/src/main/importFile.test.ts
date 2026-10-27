import { mkdtemp, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({ dialog: {} }))

const { readAsText } = await import('./importFile')

/** A one-page PDF with the given lines, written by hand: no PDF library needed to make one. */
function pdf(lines: string[]): string {
  const content = `BT /F1 12 Tf 72 720 Td ${lines.map((l) => `(${l}) Tj 0 -16 Td`).join(' ')} ET`
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>',
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ]
  let out = '%PDF-1.4\n'
  const offsets: number[] = []
  objects.forEach((body, i) => {
    offsets.push(out.length)
    out += `${i + 1} 0 obj\n${body}\nendobj\n`
  })
  const xref = out.length
  out += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`
  out += offsets.map((o) => `${String(o).padStart(10, '0')} 00000 n \n`).join('')
  out += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`
  return out
}

describe('readAsText', () => {
  it('reads a text file, without a BOM and with Unix line ends', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'ms-import-'))
    const path = join(dir, 'interview.txt')
    await writeFile(path, '﻿They: Hi.\r\nYou: Hello.\r\n')
    expect(await readAsText(path)).toEqual({ name: 'interview.txt', text: 'They: Hi.\nYou: Hello.' })
  })

  it('reads the text of a PDF', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'ms-import-'))
    const path = join(dir, 'interview.pdf')
    await writeFile(path, pdf(['They: How did you scale the ledger?', 'You: We partitioned by month.']), 'latin1')
    const { text } = await readAsText(path)
    expect(text).toContain('They: How did you scale the ledger?')
    expect(text).toContain('You: We partitioned by month.')
  })

  it('refuses a file it cannot read as text, and an empty one', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'ms-import-'))
    await writeFile(join(dir, 'photo.png'), 'x')
    await expect(readAsText(join(dir, 'photo.png'))).rejects.toThrow(/pick a .txt/)
    await writeFile(join(dir, 'empty.txt'), '  \n')
    await expect(readAsText(join(dir, 'empty.txt'))).rejects.toThrow(/no text/)
  })
})
