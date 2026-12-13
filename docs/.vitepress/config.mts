import { defineConfig } from 'vitepress'
import { parts, partLabel } from './chapters'
import { writeLlmsFiles } from './llms'

// The book is served at https://www.veermickey.com/textbook (the apex domain redirects to www).
const ORIGIN = 'https://www.veermickey.com'
const BASE = '/textbook/'
const TITLE = "Veer's Field Guide to CS, ML and AI"
const DESCRIPTION =
  'A free online textbook by Veer Mickey Shah: math, algorithms, ML, LLMs, agents and system design, from the ground up.'

const label = (title: string, status: string) =>
  status === 'complete' ? title : `${title} (${status === 'draft' ? 'Draft' : 'Outline'})`

const pageUrl = (relativePath: string) =>
  (ORIGIN + BASE + relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')).replace(/\/$/, '')

export default defineConfig({
  lang: 'en-US',
  title: TITLE,
  titleTemplate: ":title | Veer's Field Guide",
  description: DESCRIPTION,
  base: BASE,
  outDir: '../dist/textbook',
  cleanUrls: true,
  lastUpdated: false,
  markdown: { math: true, languageAlias: { 'python-norun': 'python' }, theme: { light: 'github-light', dark: 'github-dark' } },
  sitemap: { hostname: ORIGIN + BASE },
  head: [
    ['meta', { name: 'author', content: 'Veer Mickey Shah' }],
    ['meta', { property: 'og:site_name', content: TITLE }],
    ['meta', { name: 'twitter:card', content: 'summary' }],
    ['link', { rel: 'icon', href: BASE + 'favicon.svg', type: 'image/svg+xml' }],
    ['link', { rel: 'alternate', type: 'text/plain', href: BASE + 'llms.txt', title: 'llms.txt' }],
  ],
  buildEnd(siteConfig) {
    writeLlmsFiles(siteConfig.srcDir, siteConfig.outDir, ORIGIN, BASE, TITLE, DESCRIPTION)
  },
  transformPageData(pageData) {
    if (pageData.isNotFound) return
    const url = pageUrl(pageData.relativePath)
    const title = pageData.relativePath === 'index.md' ? TITLE : `${pageData.title} | Veer's Field Guide`
    pageData.frontmatter.head ??= []
    pageData.frontmatter.head.push(
      ['link', { rel: 'canonical', href: url }],
      ['meta', { property: 'og:url', content: url }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: pageData.description || DESCRIPTION }],
      ['meta', { property: 'og:type', content: pageData.relativePath === 'index.md' ? 'website' : 'article' }],
    )
  },
  themeConfig: {
    siteTitle: "Veer's Field Guide",
    outline: { level: [2, 3], label: 'On this page' },
    search: { provider: 'local' },
    nav: [
      { text: 'Contents', link: '/' },
      { text: 'Learn with AI', link: '/learn-with-ai' },
      { text: 'veermickey.com', link: 'https://www.veermickey.com/' },
    ],
    sidebar: [
      { text: 'Introduction', items: [{ text: 'About this book', link: '/' }, { text: 'How to use this book', link: '/how-to-use' }, { text: 'Learn with AI', link: '/learn-with-ai' }] },
      ...parts.map((p, i) => ({
        text: partLabel(p, i),
        collapsed: i > 2,
        items: p.chapters.map((c) => ({ text: label(c.title, c.status), link: `/${p.dir}/${c.slug}` })),
      })),
    ],
    socialLinks: [{ icon: 'github', link: 'https://github.com/veermshah/textbook' }],
    editLink: {
      pattern: 'https://github.com/veermshah/textbook/edit/main/docs/:path',
      text: 'Suggest a fix on GitHub',
    },
    docFooter: { prev: 'Previous chapter', next: 'Next chapter' },
    footer: { message: 'Written by Veer Mickey Shah. Free to read.' },
  },
})
