/**
 * An answer's text, rendered as markdown.
 *
 * Answers are mostly plain sentences, but one that is asked for code carries it in a fenced
 * block, and that has to look like code: monospace, kept on its own lines, scrolled sideways
 * rather than wrapped, with a button to copy it (the overlay's text is not selectable, since a
 * press-and-drag on it moves the window).
 *
 * `remark-breaks` keeps a single line break a line break, as the plain-text rendering did.
 * Colour and size are inherited from the caller, so the pre-answer's dimmer text and an older
 * answer's greying still apply.
 */

import { type CSSProperties, type ReactNode, useState } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkBreaks from 'remark-breaks'
import remarkGfm from 'remark-gfm'

const plugins = [remarkGfm, remarkBreaks]

/** The text of a code block, from the `<code>` element react-markdown puts inside its `<pre>`. */
function codeOf(children: ReactNode): { language: string; text: string } {
  const child = Array.isArray(children) ? children[0] : children
  const props = (child as { props?: { className?: string; children?: ReactNode } } | null)?.props
  const language = /language-([\w+#.-]+)/.exec(props?.className ?? '')?.[1] ?? ''
  const text = String(props?.children ?? '').replace(/\n$/, '')
  return { language, text }
}

function CodeBlock({ language, text }: { language: string; text: string }) {
  const [copied, setCopied] = useState(false)
  const copy = () => {
    void navigator.clipboard.writeText(text).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }
  return (
    <div className="my-2 overflow-hidden rounded-lg border border-white/[0.08] bg-black/40">
      <div className="flex items-center justify-between border-b border-white/[0.06] px-2.5 py-1">
        <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">{language || 'code'}</span>
        <button
          type="button"
          onClick={copy}
          className="rounded px-1.5 py-0.5 text-[11px] text-zinc-400 transition-colors hover:bg-white/[0.08] hover:text-zinc-100"
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      {/* Relative, so code grows and shrinks with the answer's text size. */}
      <pre className="overflow-x-auto px-2.5 py-2 font-mono text-[0.9em] leading-snug">
        <code>{text}</code>
      </pre>
    </div>
  )
}

const components: Components = {
  p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
  ul: ({ children }) => <ul className="mb-2 list-disc space-y-0.5 pl-5 last:mb-0">{children}</ul>,
  ol: ({ children }) => <ol className="mb-2 list-decimal space-y-0.5 pl-5 last:mb-0">{children}</ol>,
  li: ({ children }) => <li className="pl-0.5">{children}</li>,
  h1: ({ children }) => <p className="mb-1 font-semibold">{children}</p>,
  h2: ({ children }) => <p className="mb-1 font-semibold">{children}</p>,
  h3: ({ children }) => <p className="mb-1 font-semibold">{children}</p>,
  h4: ({ children }) => <p className="mb-1 font-semibold">{children}</p>,
  strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
  blockquote: ({ children }) => <blockquote className="mb-2 border-l-2 border-white/15 pl-2.5">{children}</blockquote>,
  hr: () => <hr className="my-3 border-white/10" />,
  // A link opens in the browser (see `externalLinksOutside` in the main process), never in
  // place of the overlay.
  a: ({ children, href }) => (
    <a href={href} target="_blank" rel="noreferrer" className="underline decoration-white/30 underline-offset-2">
      {children}
    </a>
  ),
  table: ({ children }) => (
    <div className="mb-2 overflow-x-auto">
      <table className="border-collapse text-[0.95em]">{children}</table>
    </div>
  ),
  th: ({ children }) => <th className="border border-white/10 px-2 py-1 text-left font-semibold">{children}</th>,
  td: ({ children }) => <td className="border border-white/10 px-2 py-1">{children}</td>,
  pre: ({ children }) => <CodeBlock {...codeOf(children)} />,
  // Inline only: a fenced block never reaches this, because `pre` above renders its own.
  code: ({ children }) => (
    <code className="rounded bg-white/[0.08] px-1 py-px font-mono text-[0.9em]">{children}</code>
  ),
}

export function Markdown({
  text,
  className = '',
  style,
}: {
  text: string
  className?: string
  style?: CSSProperties
}) {
  return (
    <div className={className} style={style}>
      <ReactMarkdown remarkPlugins={plugins} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  )
}
