<script setup lang="ts">
const { locale, locales, setLocale } = useI18n()
</script>

<template>
  <div class="lang">
    <button
      v-for="l in (locales as any[])"
      :key="l.code"
      :class="{ active: l.code === locale }"
      @click="setLocale(l.code)"
    >
      {{ l.name }}
    </button>
  </div>
</template>
