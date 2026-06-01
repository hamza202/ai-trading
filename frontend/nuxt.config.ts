// Nuxt config — bilingual (ar/en, RTL) trade-intelligence UI.
export default defineNuxtConfig({
  ssr: true,
  compatibilityDate: '2024-11-01',
  devtools: { enabled: false },
  modules: ['@nuxtjs/i18n'],
  css: ['~/assets/css/main.css'],
  runtimeConfig: {
    public: {
      // Backend base URL + ws URL (override with NUXT_PUBLIC_API_BASE / _WS_BASE).
      apiBase: 'http://127.0.0.1:8000',
      wsBase: 'ws://127.0.0.1:8000',
    },
  },
  i18n: {
    strategy: 'no_prefix',
    defaultLocale: 'en',
    locales: [
      { code: 'en', name: 'English', dir: 'ltr', file: 'en.json' },
      { code: 'ar', name: 'العربية', dir: 'rtl', file: 'ar.json' },
    ],
    langDir: 'locales',
    detectBrowserLanguage: {
      useCookie: true,
      cookieKey: 'xau_lang',
      redirectOn: 'root',
      alwaysRedirect: false,
    },
  },
  app: {
    head: {
      title: 'XAU Trade Intelligence',
      meta: [{ name: 'viewport', content: 'width=device-width, initial-scale=1' }],
    },
  },
})
