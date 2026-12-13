import DefaultTheme from 'vitepress/theme'
import StatusBadge from './StatusBadge.vue'
import TableOfContents from './TableOfContents.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('StatusBadge', StatusBadge)
    app.component('TableOfContents', TableOfContents)
  },
}
