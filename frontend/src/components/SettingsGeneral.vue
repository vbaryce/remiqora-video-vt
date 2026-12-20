<script setup lang="ts">
// #/settings/general «Общие» card of the settings page (views/SettingsView.vue): the engine's switch, the folders and tools, the writer's
// defaults, the interface language. Every value is a key of app/settings.py (data/settings.json), the same ones the model
// cards save; this card only gathers the ones that belong to no single model. Saved at once; the page re-reads every 10 s
// unless a field is being typed in.
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import Icon from './Icon.vue'
import FolderList from './FolderList.vue'
import HelpQ from './HelpQ.vue'
import { api, post } from '../lib/api'
import { S, banner, keep, loadLlms, reloadWords } from '../lib/store'
import { currentLocale, setLocale, type LocaleCode } from '../i18n'
import { setTextLang as setTL } from '../lib/textLang'

const { t, locale } = useI18n()
const snap = ref<Record<string, any> | null>(null)
const err = ref('')
const page = ref<HTMLElement | null>(null)
const val = (e: Event) => (e.target as HTMLInputElement).value

// 15 s at most, then one retry: a slow or lost answer shows an error with «Retry», not «Reading the settings…» forever
async function load() {
  try { snap.value = await api('/api/app-settings', { timeoutMs: 15000 }); err.value = '' }
  catch {
    try { snap.value = await api('/api/app-settings', { timeoutMs: 15000 }); err.value = '' }
    catch (e) { err.value = (e as Error).message || t('settings.readFailed') }
  }
}
// one place saves: the server answers with the page's view again
async function setting(values: Record<string, unknown>) {
  try { snap.value = await post('/api/app-settings', { values }); err.value = '' } catch (e) { err.value = (e as Error).message }
}
const open = (path: string) => post('/api/models/open', { path }).catch((e) => banner(e.message))
async function pickPath(kind: string, start?: string) {
  try { return (await post('/api/models/pick', { kind: kind === 'folder' ? 'folder' : 'file', start })).path as string | null }
  catch (e) { banner((e as Error).message); return null }
}
async function addFolder(f: Record<string, any>) {
  const got = await pickPath('folder', f.dirs[f.dirs.length - 1]?.dir)
  if (got && !f.dirs.some((d: any) => d.dir.toLowerCase() === got.toLowerCase())) setting({ [f.key]: [...f.dirs.map((d: any) => d.dir), got] })
}
async function pick(tl: Record<string, any>) {
  const got = await pickPath(tl.kind, tl.path)
  if (got) setting({ [tl.key]: got })
}
// the writer's model: the default for every job, and the one the app uses now
const llmDefault = (name: string) => setting({ LLM_MODEL: name }).then(loadLlms).then(() => { if (S.llms?.default) { S.llm = S.llms.default; keep() } })
const attention = computed(() => (snap.value?.engine.params || []).find((p: any) => p.key === 'COMFY_ATTENTION'))
const pause = computed(() => snap.value?.pause)
// the memory profile (plan P1): what this computer has, how the worker and the writer use it
const mem = computed(() => snap.value?.memory)
const fmtGb = (v?: number | null) => (v ? `${v} ${t('common.gb')}` : '—')
const detectedText = computed(() => {
  const d = mem.value?.detected
  if (!d) return ''
  const parts = [`${t('settings.memoryVram')}: ${fmtGb(d.vram_gb)}`, `${t('settings.memoryRam')}: ${fmtGb(d.ram_gb)}`]
  if (d.commit) parts.push(`${t('settings.memoryCommit')}: ${fmtGb(d.commit.limit)} (${t('settings.memoryPagefile')} ${fmtGb(d.commit.pagefile)})`)
  return parts.join(' · ')
})
// Windows: with the old loader a 21 GB model asks for twice its size of commit at the first open (h3worker.py). Plan P7:
// in low and cpu the weights are mapped read-only and assigned (ro_mmap): no copy, no 2x, so the warning stays only for
// the old loader (WEIGHTS_MMAP=off)
const pagefileLow = computed(() => {
  const m = mem.value, c = m?.detected?.commit
  return !!(m && c && m.profile.offload !== 'high' && !m.profile.ro_mmap && c.pagefile < 24)
})
// 0 = no pause; otherwise «45 s», «1 min 30 s», «20 min»
function fmtPause(s: number) {
  if (!s) return t('settings.pauseOff')
  const m = Math.floor(s / 60), r = s % 60
  if (!m) return `${r} ${t('common.s')}`
  return r ? `${m} ${t('common.min')} ${r} ${t('common.s')}` : `${m} ${t('common.min')}`
}
// LLM_KEEP_ALIVE: 0 = the writer stops after its job, else «1 min», «5 min» …
function fmtKeep(s: number) {
  if (!s) return t('settings.keepAliveOff')
  return `${Math.round(s / 60)} ${t('common.min')}`
}
const away = computed(() => snap.value?.engine.mode && snap.value.engine.mode !== 'local')
const gbs = (v?: number | null) => (v ? `${v.toFixed(1)} ${t('common.gb')}` : '')

// the texts' language (app/i18n.py): ideas, scene texts, the translator's both ways
const textLang = ref<{ text: string; langs: { code: string; name: string; en?: string }[] } | null>(null)
async function loadLang() { try { textLang.value = await api('/api/lang') } catch { /* the page works without it */ } }
async function setTextLang(code: string) {
  try { textLang.value = await api('/api/lang', { method: 'PUT', body: { text: code } }); setTL(code); banner(t('textlang.saved', { v: textLang.value!.langs.find((x) => x.code === code)?.name || code }), 'info') }
  catch (e) { banner((e as Error).message) }
}
// the interface language: the same switch as the header's (kept in this browser)
function pickLocale(next: LocaleCode) {
  if (locale.value === next) return
  setLocale(next)
  locale.value = next
  reloadWords()
  load()
}

const typing = () => { const a = document.activeElement as HTMLInputElement | null; return !!(a && page.value?.contains(a) && /^(INPUT|TEXTAREA)$/.test(a.tagName)) }
let timer: ReturnType<typeof setTimeout> | undefined
function schedule() { clearTimeout(timer); timer = setTimeout(async () => { if (!typing()) await load(); schedule() }, 10000) }
onMounted(async () => { loadLang(); await load(); schedule() })
onUnmounted(() => clearTimeout(timer))
</script>

<template>
  <div ref="page" class="settings-general">
    <p v-if="!snap && !err" class="muted">{{ t('settings.loading') }}</p>
    <div v-if="err" class="warn-line" role="alert"><Icon name="warn" :size="14" />{{ err || t('settings.readFailed') }}
      <button type="button" class="btn" @click="load">{{ t('common.retry') }}</button></div>
    <template v-if="snap">
      <!-- Движок -->
      <section class="m-card" aria-labelledby="set-engine">
        <div class="m-title"><h2 id="set-engine">{{ t('settings.engine') }}</h2></div>
        <p class="muted">{{ t('settings.engineSub') }}</p>
        <div v-if="attention" class="m-sec">
          <label class="set-field"><span class="lbl">{{ attention.title }} <HelpQ id="settings" term="Быстрое внимание" :title="attention.title" /></span>
            <span class="row-inline"><input type="checkbox" :aria-label="attention.title" :checked="attention.value" @change="setting({ [attention.key]: ($event.target as HTMLInputElement).checked })">
              <span class="muted small">{{ attention.value ? t('models.switchOn') : t('models.switchOff') }}</span>
              <button v-if="attention.own" type="button" class="ghost" :title="t('models.switchDefault', { v: attention.default ? t('models.switchOn') : t('models.switchOff') })" @click="setting({ [attention.key]: '' })">{{ t('models.reset') }}</button></span>
            <span class="muted small">{{ attention.text }}</span></label>
          <p class="muted small">{{ t('settings.attentionNote') }}</p>
          <p v-if="away" class="warn-line"><Icon name="cloud" :size="14" />{{ t('settings.cloudNow') }}</p>
        </div>
        <div class="set-field"><span class="lbl">{{ t('settings.extraArgs') }} <HelpQ id="settings" term="Свои параметры ComfyUI" :title="t('settings.extraArgs')" /></span>
          <code class="mono">{{ snap.engine.extra_args || t('settings.extraArgsNone') }}</code>
          <span class="muted small">{{ t('settings.extraArgsNote') }}</span></div>
      </section>

      <!-- Профиль памяти -->
      <section v-if="mem" class="m-card" aria-labelledby="set-memory">
        <div class="m-title"><h2 id="set-memory">{{ t('settings.memory') }}</h2></div>
        <p class="muted">{{ t('settings.memorySub') }}</p>
        <div class="set-field"><span class="lbl">{{ t('settings.memoryDetected') }}</span>
          <code class="mono">{{ detectedText }}</code>
          <span class="muted small">{{ t('settings.memoryNow', { mode: t(`settings.offloadMode.${mem.profile.offload}`), writer: t(`settings.writerMode.${mem.profile.writer_device}`) }) }}</span></div>
        <div class="row2">
          <label class="stack"><span class="lbl">{{ t('settings.offload') }} <HelpQ id="settings" :term="t('settings.offload')" :title="t('settings.offload')" :text="t('settings.offloadNote')" /></span>
            <select class="field-in" :value="mem.values.OFFLOAD_MODE" @change="setting({ OFFLOAD_MODE: val($event) })">
              <option v-for="m in mem.offload_modes" :key="m" :value="m">{{ t(`settings.offloadMode.${m}`) }}</option></select>
            <span class="muted small">{{ t('settings.offloadNote') }}</span></label>
          <label class="stack"><span class="lbl">{{ t('settings.writerDevice') }} <HelpQ id="settings" :term="t('settings.writerDevice')" :title="t('settings.writerDevice')" :text="t('settings.writerNote')" /></span>
            <select class="field-in" :value="mem.values.WRITER_DEVICE" @change="setting({ WRITER_DEVICE: val($event) })">
              <option v-for="m in mem.writer_modes" :key="m" :value="m">{{ t(`settings.writerMode.${m}`) }}</option>
              <option v-if="/^split:\d+$/.test(mem.values.WRITER_DEVICE)" :value="mem.values.WRITER_DEVICE">{{ mem.values.WRITER_DEVICE }}</option></select>
            <span class="muted small">{{ t('settings.writerNote') }}</span></label>
          <label class="stack"><span class="lbl">{{ t('settings.textEncoder') }} <HelpQ id="settings" :term="t('settings.textEncoder')" :title="t('settings.textEncoder')" :text="t('settings.textEncoderNote')" /></span>
            <select class="field-in" :value="mem.values.TEXT_ENCODER_DEVICE" @change="setting({ TEXT_ENCODER_DEVICE: val($event) })">
              <option v-for="m in mem.text_encoder_modes" :key="m" :value="m">{{ t(`settings.textEncoderMode.${m}`) }}</option></select>
            <span class="muted small">{{ t('settings.textEncoderNote') }}</span></label>
          <label class="stack"><span class="lbl">{{ t('settings.vramBudget') }}</span>
            <input class="field-in" type="number" min="0" max="256" step="0.5" :value="mem.values.VRAM_BUDGET_GB" @change="setting({ VRAM_BUDGET_GB: +val($event) })">
            <span class="muted small">{{ t('settings.vramBudgetNote') }}</span></label>
        </div>
        <div class="set-field"><span class="lbl">{{ t('settings.workerArgs') }}</span>
          <code class="mono">{{ (mem.worker_args || []).join(' ') || t('settings.workerArgsNone') }}</code>
          <span class="muted small">{{ t('settings.memoryNote') }}</span></div>
        <p v-if="pagefileLow" class="warn-line"><Icon name="warn" :size="14" />{{ t('settings.pagefileWarn', { gb: mem.detected.commit.pagefile }) }}</p>
      </section>

      <!-- Пауза между генерациями -->
      <section class="m-card" aria-labelledby="set-pause">
        <div class="m-title"><h2 id="set-pause">{{ t('settings.pause') }}</h2></div>
        <p class="muted">{{ t('settings.pauseSub') }}</p>
        <div v-if="pause" class="set-field">
          <label class="stack"><span class="lbl">{{ t('settings.pauseValue') }} <HelpQ id="settings" :term="t('settings.pause')" :title="t('settings.pause')" :text="t('settings.pauseNote')" /></span>
            <select class="field-in" :value="pause.value" @change="setting({ GEN_PAUSE: +val($event) })">
              <option v-for="s in pause.choices" :key="s" :value="s">{{ fmtPause(s) }}</option></select></label>
          <span class="muted small">{{ t('settings.pauseNote') }}</span>
        </div>
        <div v-if="pause" class="row2">
          <label class="stack"><span class="lbl">{{ t('settings.quietFrom') }}</span>
            <input class="field-in" type="text" inputmode="numeric" maxlength="5" placeholder="23:00" :value="pause.from" @change="setting({ PAUSE_FROM: val($event) })"></label>
          <label class="stack"><span class="lbl">{{ t('settings.quietTo') }}</span>
            <input class="field-in" type="text" inputmode="numeric" maxlength="5" placeholder="07:00" :value="pause.to" @change="setting({ PAUSE_TO: val($event) })"></label>
        </div>
        <p v-if="pause" class="muted small">{{ t('settings.quietNote') }}</p>
      </section>

      <!-- Папки и инструменты -->
      <section class="m-card" aria-labelledby="set-folders">
        <div class="m-title"><h2 id="set-folders">{{ t('settings.folders') }}</h2></div>
        <p class="muted">{{ t('settings.foldersSub') }}</p>
        <h3 class="set-h">{{ t('settings.toolsTitle') }}</h3>
        <div v-for="tl in snap.tools" :key="tl.key" class="w-row path-row">
          <div class="w-main"><b><i class="m-dot" :class="tl.ok ? 'ok' : 'bad'" :title="tl.ok ? t('models.found') : t('models.notFound')" /> {{ tl.name }}
              <HelpQ id="settings" term="Инструменты" :title="tl.name" :text="tl.text" /></b>
            <span v-if="!tl.ok" class="w-meta">{{ t('models.notFound') }}</span>
            <input class="field-in mono" :value="tl.path" spellcheck="false" :aria-label="t('models.pathAria', { name: tl.name })" @change="setting({ [tl.key]: val($event) })">
            <span v-if="tl.own" class="w-meta">{{ t('models.ownHere', { v: tl.default }) }}</span></div>
          <div class="w-acts"><button type="button" class="btn" @click="pick(tl)">{{ t('models.choose') }}</button>
            <button v-if="tl.own" type="button" class="ghost" :title="t('models.asEnvTitle')" @click="setting({ [tl.key]: '' })">{{ t('models.asEnv') }}</button>
            <button v-if="!(tl.kind === 'command' && !/[\\/]/.test(tl.path))" type="button" class="ghost" :title="t('common.openFolder')" :aria-label="t('common.openFolder')" @click="open(tl.path)"><Icon name="folder" /></button></div></div>
        <h3 class="set-h">{{ t('settings.foldersTitle') }}</h3>
        <details v-for="f in snap.folders" :key="f.key" class="m-fold">
          <summary>{{ f.title }} · {{ t('settings.dirsCount', { n: f.dirs.length }, f.dirs.length) }}
            <HelpQ id="settings" term="Папки" :title="f.title" :text="f.text || undefined" /></summary>
          <FolderList :rows="f.dirs.map((d: any) => ({ dir: d.dir, missing: !d.exists, meta: d.exists ? '' : t('models.noFolder') }))" :label="f.title"
            @save="(l) => setting({ [f.key]: l })" @add="addFolder(f)" @open="open" />
          <span v-if="f.own" class="w-meta">{{ t('models.ownHere', { v: '.env' }) }}
            <button type="button" class="ghost" :title="t('models.asEnvTitle')" @click="setting({ [f.key]: '' })">{{ t('models.asEnv') }}</button></span>
        </details>
      </section>

      <!-- Сценарист -->
      <section class="m-card" aria-labelledby="set-writer">
        <div class="m-title"><h2 id="set-writer">{{ t('settings.writer') }}</h2></div>
        <p class="muted">{{ t('settings.writerSub') }}</p>
        <div class="row2">
          <label class="stack"><span class="lbl">{{ t('settings.model') }} <HelpQ id="settings" term="Модель по умолчанию" :title="t('settings.model')" /></span>
            <select class="field-in" :value="snap.writer.default || ''" :disabled="!snap.writer.models.length" @change="llmDefault(val($event))">
              <option v-if="!snap.writer.models.length" value="">{{ t('settings.noModels') }}</option>
              <option v-for="m in snap.writer.models" :key="m.name" :value="m.name">{{ m.name.replace(/-GGUF$|\.gguf$/i, '') }}{{ m.gb ? ` · ${gbs(m.gb)}` : '' }}</option></select></label>
          <label class="stack"><span class="lbl">{{ t('settings.context') }} <HelpQ id="settings" term="Контекст" :title="t('settings.context')" /></span>
            <select class="field-in" :value="snap.writer.ctx" @change="setting({ LLM_CTX: +val($event) })">
              <option v-for="c in snap.writer.contexts" :key="c" :value="c">{{ t('models.tokens', { n: c.toLocaleString(currentLocale() === 'ru' ? 'ru-RU' : 'en-US') }) }}</option></select></label>
          <label class="stack"><span class="lbl">{{ t('settings.keepAlive') }} <HelpQ id="settings" :term="t('settings.keepAlive')" :title="t('settings.keepAlive')" :text="t('settings.keepAliveNote')" /></span>
            <select class="field-in" :value="snap.writer.keep_alive" @change="setting({ LLM_KEEP_ALIVE: +val($event) })">
              <option v-for="s in snap.writer.keep_alive_choices" :key="s" :value="s">{{ fmtKeep(s) }}</option></select>
            <span class="muted small">{{ t('settings.keepAliveNote') }}</span></label>
          <label v-if="textLang" class="stack"><span class="lbl">{{ t('settings.textLang') }} <HelpQ id="settings" term="Язык текстов" :title="t('settings.textLang')" /></span>
            <select class="field-in" :value="textLang.text" @change="setTextLang(val($event))">
              <option v-for="l in textLang.langs" :key="l.code" :value="l.code">{{ currentLocale() === 'en' ? l.en || l.name : l.name }}</option></select></label>
        </div>
      </section>

      <!-- Интерфейс -->
      <section class="m-card" aria-labelledby="set-ui">
        <div class="m-title"><h2 id="set-ui">{{ t('settings.ui') }}</h2></div>
        <p class="muted">{{ t('settings.uiSub') }}</p>
        <div class="set-field"><span class="lbl">{{ t('settings.uiLang') }} <HelpQ id="settings" term="Язык интерфейса" :title="t('settings.uiLang')" /></span>
          <div class="lang-seg" role="group" :aria-label="t('header.language')">
            <button type="button" :class="{ on: locale === 'ru' }" :aria-pressed="locale === 'ru'" lang="ru" @click="pickLocale('ru')">RU</button>
            <button type="button" :class="{ on: locale === 'en' }" :aria-pressed="locale === 'en'" lang="en" @click="pickLocale('en')">EN</button></div></div>
      </section>
    </template>
  </div>
</template>
