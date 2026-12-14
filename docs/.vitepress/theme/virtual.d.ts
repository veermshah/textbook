declare module 'virtual:book-previews' {
  const previews: Record<string, [title: string, description: string, headings: Record<string, string>]>
  export default previews
}
declare module 'virtual:book-glossary' {
  const terms: { term: string; html: string; path: string; chapter: string; anchor: string }[]
  export default terms
}
declare module 'virtual:book-changelog' {
  const changes: { hash: string; date: string; subject: string; added: { path: string; title: string }[]; changed: number }[]
  export default changes
}
declare module 'virtual:book-map' {
  type Ref = { path: string; title: string }
  const parts: { id: string; title: string; nodes: (Ref & { depth: number })[]; edges: [number, number][]; outside: (Ref & { needs: Ref[] })[]; unanchored: Ref[] }[]
  export default parts
}
declare module 'virtual:book-sources' {
  const data: { parts: { title: string; chapters: { path: string; title: string; items: string[]; cited: { text: string; url: string }[] }[] }[]; urls: number; entries: number }
  export default data
}
