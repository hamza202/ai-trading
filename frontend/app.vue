<script setup lang="ts">
// Drive <html dir/lang> from the active locale (Arabic = RTL).
const { locale, locales } = useI18n()
const dir = computed(() => {
  const l = (locales.value as any[]).find((x) => x.code === locale.value)
  return l?.dir || 'ltr'
})
useHead({ htmlAttrs: { lang: locale, dir } })
</script>

<template>
  <NuxtLayout>
    <NuxtPage />
  </NuxtLayout>
</template>
