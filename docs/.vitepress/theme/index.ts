import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import StatusBadge from './StatusBadge.vue'
import TableOfContents from './TableOfContents.vue'
import ChapterMeta from './ChapterMeta.vue'
import BookStats from './BookStats.vue'
import { defineAsyncComponent } from 'vue'
// Imported for its side effect too: its click guard must be registered before the router's.
import { trackNavigation } from './navigation'
import 'katex/dist/katex.min.css'
import './custom.css'
import './progress.css'
import './extras.css'

export default {
  extends: DefaultTheme,
  // Layout adds reading progress (browser-only) on top of the default layout.
  Layout,
  enhanceApp({ app, router }) {
    trackNavigation(router)
    app.component('StatusBadge', StatusBadge)
    app.component('TableOfContents', TableOfContents)
    app.component('ChapterMeta', ChapterMeta)
    app.component('BookStats', BookStats)
    // Reference pages: loaded only on the page that uses them, with their build-time data.
    app.component('Glossary', defineAsyncComponent(() => import('./Glossary.vue')))
    app.component('Changelog', defineAsyncComponent(() => import('./Changelog.vue')))
    app.component('PartDownloads', defineAsyncComponent(() => import('./PartDownloads.vue')))
    app.component('PrereqMap', defineAsyncComponent(() => import('./PrereqMap.vue')))
    app.component('Sources', defineAsyncComponent(() => import('./Sources.vue')))
    app.component('ProgressPanel', defineAsyncComponent(() => import('./ProgressPanel.vue')))
    app.component('ReviewMissed', defineAsyncComponent(() => import('./ReviewMissed.vue')))
  },
}
