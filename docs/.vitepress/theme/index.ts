import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import StatusBadge from './StatusBadge.vue'
import TableOfContents from './TableOfContents.vue'
// Imported for its side effect too: its click guard must be registered before the router's.
import { trackNavigation } from './navigation'
import 'katex/dist/katex.min.css'
import './custom.css'
import './progress.css'

export default {
  extends: DefaultTheme,
  // Layout adds reading progress (browser-only) on top of the default layout.
  Layout,
  enhanceApp({ app, router }) {
    trackNavigation(router)
    app.component('StatusBadge', StatusBadge)
    app.component('TableOfContents', TableOfContents)
  },
}
