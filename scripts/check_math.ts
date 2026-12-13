// Render every page's math with the same KaTeX setup as the build and list any formula KaTeX cannot
// handle. Exits 1 on any error, so a bad formula is caught before a deploy.
//
//   node --experimental-strip-types scripts/check_math.ts        (or: npm run check:math)
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { createMarkdownRenderer } from 'vitepress'
import { katexPlugin } from '../docs/.vitepress/math.ts'

const srcDir = new URL('../docs', import.meta.url).pathname

function* pages(dir: string): Generator<string> {
  for (const name of readdirSync(dir)) {
    if (name.startsWith('.') || name === 'public' || name === 'node_modules') continue
    const p = join(dir, name)
    if (statSync(p).isDirectory()) yield* pages(p)
    else if (name.endsWith('.md')) yield p
  }
}

const errors: string[] = []
const md = await createMarkdownRenderer(srcDir, {
  math: true,
  languageAlias: { 'python-norun': 'python' },
  config: (m) => { m.use(katexPlugin, { onError: (msg: string) => errors.push(msg) }) },
}, '/textbook/')

let files = 0
let formulas = 0
for (const file of pages(srcDir)) {
  const relativePath = relative(srcDir, file)
  const src = readFileSync(file, 'utf8').replace(/^---\n[\s\S]*?\n---\n/, '')
  const html = md.render(src, { relativePath, path: file, cleanUrls: true })
  files++
  formulas += (html.match(/<span class="katex">/g) || []).length
  if (/class="katex-error"/.test(html)) errors.push(`KaTeX error markup in ${relativePath}`)
  if (/<mjx-container/.test(html)) errors.push(`MathJax output left in ${relativePath}`)
}

console.log(`${files} pages, ${formulas} formulas rendered, ${errors.length} errors`)
for (const e of errors) console.log(e)
process.exit(errors.length ? 1 : 0)
