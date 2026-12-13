// Build-time math with KaTeX: HTML for display plus hidden MathML for screen readers.
//
// The book used to render math with MathJax SVG (markdown-it-mathjax3). That inlines the full glyph
// outlines of every symbol into every formula, so a math-heavy chapter shipped 1.5 to 2.5 MB of
// JavaScript and each click had to download and run it. KaTeX output is a few spans per symbol and
// uses one shared web font (self-hosted, bundled by Vite from katex/dist), which makes those pages
// about four times smaller after gzip.
//
// Parsing stays with markdown-it-mathjax3 (VitePress `math: true`), so `$...$` and `$$...$$` are
// recognised exactly as before. Only its two render rules are replaced here.
import katex from 'katex'
import type MarkdownIt from 'markdown-it'

export const katexOptions = {
  throwOnError: true,
  // Unicode letters and similar LaTeX-incompatible input render fine; do not warn about them.
  strict: 'ignore' as const,
  output: 'htmlAndMathml' as const,
}

/** Render one formula. Throws a KaTeX ParseError on bad input, so the build fails loudly. */
// MathML attributes that Vue's compiler does not know. One of them anywhere in a paragraph stops
// Vue from compiling that paragraph to a static string, and it emits a function call per element
// instead, which made page chunks several times larger. These only set spacing and minimum sizes in
// the hidden MathML copy (screen readers ignore them; the visible math is the HTML copy), so they
// are dropped. linethickness (binomials) is kept: it changes how a screen reader reads the formula.
const DROPPED_MATHML_ATTRS = / (?:rowspacing|columnalign|columnspacing|minsize|maxsize)="[^"]*"/g

export function renderMath(tex: string, displayMode: boolean): string {
  const html = katex
    .renderToString(tex, { ...katexOptions, displayMode })
    .replace(/<math[\s\S]*?<\/math>/, (m) => m.replace(DROPPED_MATHML_ATTRS, ''))
  // The MathML annotation repeats the TeX source. Vue would read a double opening brace in it as
  // template interpolation, so break every such pair up with an entity (renders the same).
  return html.replace(/\{\{/g, '{&#123;')
}

function where(env: any) {
  return env && env.relativePath ? ` in ${env.relativePath}` : ''
}

export interface KatexPluginOptions {
  /** Called instead of throwing, so a checker can list every bad formula (scripts/check_math.ts). */
  onError?: (message: string) => void
}

export function katexPlugin(md: MarkdownIt, opts: KatexPluginOptions = {}) {
  const fail = (e: any, env: any, shown: string) => {
    const message = `KaTeX error${where(env)}: ${e.message}\n  in ${shown}`
    if (!opts.onError) throw new Error(message)
    opts.onError(message)
    return ''
  }
  md.renderer.rules.math_inline = (tokens, idx, _opts, env) => {
    const tex = tokens[idx].content
    try {
      return renderMath(tex, false)
    } catch (e: any) {
      return fail(e, env, `$${tex}$`)
    }
  }
  md.renderer.rules.math_block = (tokens, idx, _opts, env) => {
    const tex = tokens[idx].content
    try {
      // tabindex lets keyboard users scroll a formula that is wider than the column.
      return renderMath(tex, true).replace(/^<span class="katex-display">/, '<span class="katex-display" tabindex="0">') + '\n'
    } catch (e: any) {
      return fail(e, env, `$$${tex}$$`)
    }
  }
}
