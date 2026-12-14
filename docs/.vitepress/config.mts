import { defineConfig } from 'vitepress'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parts, partLabel, navTitle } from './chapters'
import { writeLlmsFiles } from './llms'
import { katexPlugin } from './math'
import { loadBook, pageMeta, statsSentence, writeFlashcards, changelog, writeFeed } from './book'
import { bookPlugin, chapterMetaPlugin } from './bookPlugin'
import { ORIGIN, BASE, TITLE, DESCRIPTION, pageUrl, jsonLd, ogImageUrl, writeOgImages, OG_WIDTH, OG_HEIGHT } from './seo'

// The book is served at https://www.veermickey.com/textbook (the apex domain redirects to www).
// Site constants, JSON-LD and social cards live in seo.ts.

const srcDir = fileURLToPath(new URL('..', import.meta.url))
const book = loadBook(srcDir)

const label = (title: string, status: string) =>
  status === 'complete' ? title : `${title} (${status === 'draft' ? 'Draft' : 'Outline'})`

export default defineConfig({
  lang: 'en-US',
  title: TITLE,
  titleTemplate: ":title | Veer's Field Guide",
  description: DESCRIPTION,
  base: BASE,
  outDir: '../dist/textbook',
  cleanUrls: true,
  // Git commit dates: shown on each page, used for dateModified in JSON-LD and lastmod in the sitemap.
  lastUpdated: true,
  markdown: {
    // `math: true` keeps markdown-it-mathjax3's $ and $$ parsing; math.ts swaps its renderer for KaTeX.
    math: true,
    config: (md) => { md.use(katexPlugin); md.use(chapterMetaPlugin) },
    languageAlias: { 'python-norun': 'python' },
    theme: { light: 'github-light', dark: 'github-dark' },
  },
  vite: { plugins: [bookPlugin(srcDir, BASE)] },
  sitemap: {
    hostname: ORIGIN + BASE,
    // Match the canonical URL of the home page (no trailing slash; Vercel redirects /textbook/ to /textbook).
    transformItems: (items) => items.map((item) => (item.url === '' || item.url === '/' ? { ...item, url: ORIGIN + BASE.replace(/\/$/, '') } : item)),
  },
  head: [
    ['meta', { name: 'author', content: 'Veer Mickey Shah' }],
    ['meta', { property: 'og:site_name', content: TITLE }],
    ['link', { rel: 'icon', href: BASE + 'favicon.svg', type: 'image/svg+xml' }],
    ['link', { rel: 'alternate', type: 'text/plain', href: BASE + 'llms.txt', title: 'llms.txt' }],
    ['link', { rel: 'alternate', type: 'application/rss+xml', href: BASE + 'feed.xml', title: "What's new in Veer's Field Guide" }],
  ],
  async buildEnd(siteConfig) {
    writeLlmsFiles(siteConfig.srcDir, siteConfig.outDir, ORIGIN, BASE, TITLE, DESCRIPTION)
    const cards = await writeOgImages(siteConfig.srcDir, siteConfig.outDir, siteConfig.pages)
    console.log(`  wrote ${cards} social card images`)
    // Flashcards for every chapter's practice questions, and the RSS feed of the changelog.
    const fresh = loadBook(siteConfig.srcDir, true)
    const url = (path: string) => ORIGIN + BASE + path
    const cardsOut = writeFlashcards(fresh, siteConfig.outDir, TITLE, url)
    console.log(`  wrote ${cardsOut.cards} flashcards in ${cardsOut.files + 1} files`)
    writeFeed(changelog(fresh, siteConfig.srcDir), siteConfig.outDir, TITLE, DESCRIPTION, url)
  },
  transformPageData(pageData, { siteConfig }) {
    if (pageData.isNotFound) return
    // seoTitle (optional frontmatter) is the <title> and og:title when the chapter title alone is too vague to search for.
    // It does not change the page heading, the sidebar or the slug.
    if (pageData.frontmatter.seoTitle) pageData.title = pageData.frontmatter.seoTitle
    const url = pageUrl(pageData.relativePath)
    const path = pageData.relativePath.replace(/\.md$/, '')
    const isHome = pageData.relativePath === 'index.md'
    // Sizes, prerequisites and what comes next, shown by ChapterMeta.vue and ChapterNext.vue.
    const meta = pageMeta(book, path)
    if (meta) pageData.frontmatter.book = meta
    const title = isHome ? pageData.title : `${pageData.title} | Veer's Field Guide`
    const description = pageData.description || DESCRIPTION
    const file = join(siteConfig.srcDir, pageData.relativePath)
    const image = ogImageUrl(path)
    pageData.frontmatter.head ??= []
    pageData.frontmatter.head.push(
      ['link', { rel: 'canonical', href: url }],
      ['meta', { property: 'og:url', content: url }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: description }],
      ['meta', { property: 'og:type', content: isHome ? 'website' : 'article' }],
      ['meta', { property: 'og:image', content: image }],
      ['meta', { property: 'og:image:width', content: String(OG_WIDTH) }],
      ['meta', { property: 'og:image:height', content: String(OG_HEIGHT) }],
      ['meta', { property: 'og:image:alt', content: isHome ? TITLE : `${pageData.frontmatter.title ?? pageData.title}, from ${TITLE}` }],
      ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
      ['meta', { name: 'twitter:title', content: title }],
      ['meta', { name: 'twitter:description', content: description }],
      ['meta', { name: 'twitter:image', content: image }],
      ...(pageData.lastUpdated ? [['meta', { property: 'article:modified_time', content: new Date(pageData.lastUpdated).toISOString() }] as any] : []),
      ['script', { type: 'application/ld+json' }, jsonLd({
        relativePath: pageData.relativePath,
        title,
        description,
        lastUpdated: pageData.lastUpdated,
        file,
        src: readFileSync(file, 'utf8'),
      })],
    )
  },
  themeConfig: {
    siteTitle: "Veer's Field Guide",
    // Read by BookStats.vue on the home page.
    // @ts-expect-error custom key
    bookStats: statsSentence(book),
    outline: { level: [2, 3], label: 'On this page' },
    search: { provider: 'local' },
    nav: [
      { text: 'Contents', link: '/' },
      { text: 'Learn with AI', link: '/learn-with-ai' },
      { text: 'veermickey.com', link: 'https://www.veermickey.com/' },
    ],
    sidebar: [
      { text: 'Introduction', items: [{ text: 'About this book', link: '/' }, { text: 'How to use this book', link: '/how-to-use' }, { text: 'Learn with AI', link: '/learn-with-ai' }] },
      { text: 'Reference', collapsed: false, items: [{ text: 'Your progress', link: '/progress' }, { text: 'Daily review', link: '/review' }, { text: 'Prerequisite map', link: '/map' }, { text: 'Glossary', link: '/glossary' }, { text: 'Notation', link: '/notation' }, { text: 'Sources', link: '/sources' }, { text: 'Downloads', link: '/downloads' }, { text: "What's new", link: '/changelog' }] },
      ...parts.map((p, i) => ({
        text: partLabel(p, i),
        collapsed: i > 2,
        items: p.chapters.map((c) => ({ text: label(navTitle(c), c.status), link: `/${p.dir}/${c.slug}` })),
      })),
    ],
    socialLinks: [{ icon: 'github', link: 'https://github.com/veermshah/textbook' }],
    editLink: {
      pattern: 'https://github.com/veermshah/textbook/edit/main/docs/:path',
      text: 'Suggest a fix on GitHub',
    },
    docFooter: { prev: 'Previous chapter', next: 'Next chapter' },
    footer: { message: 'Written by Veer Mickey Shah. Free to read and reuse: text under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, code under the <a href="https://github.com/veermshah/textbook/blob/main/LICENSE">MIT License</a>.' },
  },
})
