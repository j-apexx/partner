import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { Markdown } from './Markdown'

const html = (text: string) => renderToStaticMarkup(<Markdown text={text} />)

describe('Markdown', () => {
  it('shows a fenced block as code, with its language and a copy button', () => {
    const out = html('I will use a deque.\n\n```python\ndef bfs(graph):\n    pass\n```\n\nThat is O(V + E).')
    expect(out).toContain('<pre')
    expect(out).toContain('def bfs(graph):\n    pass</code>')
    expect(out).toContain('>python<')
    expect(out).toContain('>Copy</button>')
  })

  it('renders an unclosed fence as code while the answer is still streaming', () => {
    expect(html('Here it is.\n\n```python\ndef bfs(')).toContain('def bfs(</code>')
  })

  it('styles inline code and bold without a code block', () => {
    const out = html('I use a `deque` for **constant-time** pops.')
    expect(out).not.toContain('<pre')
    expect(out).toContain('font-mono')
    expect(out).toContain('<strong')
  })

  it('keeps a single line break, as the plain text did', () => {
    expect(html('First line\nsecond line')).toContain('<br/>')
  })

  it('opens links outside the overlay', () => {
    expect(html('[docs](https://example.com)')).toContain('target="_blank"')
  })
})
