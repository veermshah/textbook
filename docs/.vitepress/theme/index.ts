import DefaultTheme from 'vitepress/theme'
import Layout from './Layout.vue'
import StatusBadge from './StatusBadge.vue'
import TableOfContents from './TableOfContents.vue'
import './custom.css'
import './progress.css'

export default {
  extends: DefaultTheme,
  // Layout adds reading progress (browser-only) on top of the default layout.
  Layout,
  enhanceApp({ app }) {
    app.component('StatusBadge', StatusBadge)
    app.component('TableOfContents', TableOfContents)
  },
}
