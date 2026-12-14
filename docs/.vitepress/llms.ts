// Writes the AI-readable copies of the book after the HTML build:
//   llms.txt        index of every page with a one-line summary
//   llms-full.txt   every page's Markdown, concatenated
//   <page>.md       a plain-Markdown copy of each page next to its HTML
//   downloads/SKILL.md   the tutor skill, readable in a browser
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { parts, partLabel } from './chapters'
import { loadBook, statsSentence } from './book'

const statusText = { draft: 'Draft: correct but still short.', outline: 'Outline: planned topics only; not written yet.' }

function frontmatter(src: string) {
  const m = src.match(/^---\n([\s\S]*?)\n---\n/)
  const get = (key: string) => m?.[1].match(new RegExp(`^${key}:\\s*"?(.*?)"?\\s*$`, 'm'))?.[1] ?? ''
  return { title: get('title'), description: get('description'), body: m ? src.slice(m[0].length) : src }
}

export function writeLlmsFiles(srcDir: string, outDir: string, origin: string, base: string, title: string, description: string) {
  const url = (path: string) => origin + base + path
  const toc = parts
    .map((p, i) => `### ${partLabel(p, i)}\n\n` + p.chapters.map((c) => `- [${c.title}](${url(`${p.dir}/${c.slug}.md`)})`).join('\n'))
    .join('\n\n')

  const plain = (body: string) =>
    body
      .replace(/<StatusBadge status="(draft|outline)"\s*\/>/g, (_, s: 'draft' | 'outline') => `> **${statusText[s]}**`)
      .replace(/<TableOfContents\s*\/>/g, toc)
      .replace(/<BookStats\s*\/>/g, () => statsSentence(loadBook(srcDir)))
      .replace(/^<<< @\/\.\.\/skill\/textbook-tutor\/SKILL\.md.*$/m, () => '```markdown\n' + readFileSync(join(srcDir, '..', 'skill', 'textbook-tutor', 'SKILL.md'), 'utf8') + '```')
      .trim() + '\n'

  const pages: { path: string; title: string; description: string; status?: string; group: string }[] = [
    { path: 'index', title: 'About this book', description: '', group: 'Introduction' },
    { path: 'how-to-use', title: 'How to use this book', description: '', group: 'Introduction' },
    { path: 'learn-with-ai', title: 'Learn with AI', description: '', group: 'Introduction' },
    ...parts.flatMap((p, i) =>
      p.chapters.map((c) => ({ path: `${p.dir}/${c.slug}`, title: c.title, description: '', status: c.status, group: partLabel(p, i) })),
    ),
  ]

  const full: string[] = [`# ${title}\n\n${description}\n\nSource: ${url('')}\n`]
  const index: string[] = [
    `# ${title}`,
    '',
    `> ${description}`,
    '',
    `Every page is also available as plain Markdown by adding .md to its URL. The whole book in one file: ${url('llms-full.txt')}. Source repository: https://github.com/veermshah/textbook`,
    '',
    'Chapters marked (Outline) list planned topics only. Chapters marked (Draft) are correct but short.',
  ]
  let group = ''
  for (const page of pages) {
    const file = join(srcDir, page.path + '.md')
    if (!existsSync(file)) continue
    const fm = frontmatter(readFileSync(file, 'utf8'))
    const body = plain(fm.body)
    const out = join(outDir, page.path + '.md')
    mkdirSync(dirname(out), { recursive: true })
    writeFileSync(out, body)
    if (page.group !== group) {
      group = page.group
      index.push('', `## ${group}`, '')
    }
    const mark = page.status === 'outline' ? ' (Outline)' : page.status === 'draft' ? ' (Draft)' : ''
    index.push(`- [${page.title}${mark}](${url(page.path + '.md')})${fm.description ? ': ' + fm.description : ''}`)
    if (page.status !== 'outline') full.push(`\n\n---\n\n<!-- ${url(page.path === 'index' ? '' : page.path)} -->\n\n${body}`)
  }
  writeFileSync(join(outDir, 'llms.txt'), index.join('\n') + '\n')
  writeFileSync(join(outDir, 'llms-full.txt'), full.join(''))
  mkdirSync(join(outDir, 'downloads'), { recursive: true })
  writeFileSync(join(outDir, 'downloads', 'SKILL.md'), readFileSync(join(srcDir, '..', 'skill', 'textbook-tutor', 'SKILL.md'), 'utf8'))
}
