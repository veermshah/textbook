// Hands build-time book data (book.ts) to the theme:
//   virtual:book-previews   title, description and headings of every chapter, for link hover cards
//   virtual:book-glossary   defined terms with their sentence rendered to HTML
//   virtual:book-changelog  commits that added or changed chapters
//   virtual:book-map        each part's chapters with the prerequisite links between them
//   virtual:book-sources    every chapter's further reading and other cited links
// Each is imported lazily by the one component that needs it, so none of it is in the main bundle.
import type { Plugin } from 'vite'
import { posix } from 'node:path'
import type MarkdownIt from 'markdown-it'
import { createMarkdownRenderer } from 'vitepress'
import { loadBook, glossary, changelog, prereqMap, sources } from './book'
import { katexPlugin } from './math'

const IDS = ['virtual:book-previews', 'virtual:book-glossary', 'virtual:book-changelog', 'virtual:book-map', 'virtual:book-sources']

export function bookPlugin(srcDir: string, base = '/'): Plugin {
  return {
    name: 'book-data',
    resolveId(id) {
      if (IDS.includes(id)) return '\0' + id
    },
    async load(id) {
      if (!id.startsWith('\0virtual:book-')) return
      const book = loadBook(srcDir)
      if (id.endsWith('previews')) {
        const out: Record<string, [string, string, Record<string, string>]> = {}
        for (const c of book.chapters.values()) out[c.path] = [c.title, c.description, Object.fromEntries(c.headings.map((h) => [h.id, h.text]))]
        return `export default ${JSON.stringify(out)}`
      }
      if (id.endsWith('glossary')) {
        const md = await createMarkdownRenderer(srcDir, { math: true, config: (m) => { m.use(katexPlugin, { onError: () => {} }) } }, '/')
        const terms = glossary(book).map((t) => ({
          term: t.term,
          // Links inside a definition would point relative to the source chapter; keep their text only.
          html: md.renderInline(t.text.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')),
          path: t.path, chapter: t.chapter, anchor: t.anchor,
        }))
        return `export default ${JSON.stringify(terms)}`
      }
      if (id.endsWith('sources')) {
        const md = await createMarkdownRenderer(srcDir, { math: true, config: (m) => { m.use(katexPlugin, { onError: () => {} }) } }, '/')
        const data = sources(book)
        // Links to other chapters are written relative to the chapter they sit in; on this page they must be site paths.
        const local = (path: string, item: string) => item.replace(/\[([^\]]+)\]\((\.{1,2}\/[^)\s]*)\)/g, (_, text, href) =>
          `<a href="${base}${posix.normalize(posix.join(posix.dirname(path), href)).replace(/\.md(?=#|$)/, '')}">${text}</a>`)
        const parts = data.parts.map((p) => ({ title: p.title, chapters: p.chapters.map((c) => ({ ...c, items: c.items.map((i) => md.renderInline(local(c.path, i))) })) }))
        return `export default ${JSON.stringify({ parts, urls: data.urls, entries: data.entries })}`
      }
      if (id.endsWith('map')) return `export default ${JSON.stringify(prereqMap(book))}`
      return `export default ${JSON.stringify(changelog(book, srcDir))}`
    },
  }
}

/** Puts <ChapterMeta /> right under the page's first heading. The component shows nothing on pages that are not chapters. */
export function chapterMetaPlugin(md: MarkdownIt) {
  md.core.ruler.push('chapter-meta', (state) => {
    const i = state.tokens.findIndex((t) => t.type === 'heading_close' && t.tag === 'h1')
    if (i < 0) return
    const token = new state.Token('html_block', '', 0)
    token.content = '<ChapterMeta />\n'
    state.tokens.splice(i + 1, 0, token)
  })
}
