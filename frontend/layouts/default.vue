<script setup lang="ts">
const { t } = useI18n()
const localePath = useLocalePath()
</script>

<template>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        {{ t('app.title') }}<small>{{ t('app.subtitle') }}</small>
      </div>
      <nav class="nav">
        <NuxtLink :to="localePath('/')">{{ t('nav.chart') }}</NuxtLink>
        <NuxtLink :to="localePath('/replay')">{{ t('nav.replay') }}</NuxtLink>
        <NuxtLink :to="localePath('/performance')">{{ t('nav.performance') }}</NuxtLink>
        <LanguageSwitcher />
      </nav>
    </header>
    <slot />
  </div>
</template>
