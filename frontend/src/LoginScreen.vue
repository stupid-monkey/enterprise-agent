<script setup lang="ts">
import { ArrowRight, ArrowUpRight, Eye, EyeOff, LockKeyhole, UserRound } from 'lucide-vue-next'

defineProps<{ loading: boolean; busy: boolean; error: string }>()
const emit = defineEmits<{ submit: []; demo: [] }>()
const username = defineModel<string>('username', { required: true })
const password = defineModel<string>('password', { required: true })
const showPassword = defineModel<boolean>('showPassword', { required: true })
</script>

<template>
  <main class="auth-screen">
    <section class="auth-story" aria-label="知序企业知识工作台">
      <div class="auth-brand">
        <div class="brand-icon" aria-hidden="true">知</div>
        <div><strong>知序</strong><span>企业知识工作台</span></div>
      </div>

      <div class="auth-story-content">
        <span class="auth-kicker">INTELLIGENT WORKSPACE</span>
        <h2>让知识流动，<br />让工作更智能。</h2>
        <p>连接企业知识、智能问答与协同办公，<br class="auth-copy-break" />构建高效的企业智能工作空间。</p>
      </div>

      <svg class="auth-network" viewBox="0 0 600 340" fill="none" aria-hidden="true" focusable="false">
        <g stroke="currentColor" stroke-width="1.1">
          <path d="M16 232 110 166 217 216 330 121 459 181 578 75" />
          <path d="M110 166 160 51 330 121 392 280 459 181" />
          <path d="M16 232 161 304 217 216 392 280 578 75" />
          <path d="M160 51 269 21 330 121 459 181 526 300" />
          <path d="M16 232C102 55 328 4 459 181S561 318 600 294" opacity=".58" />
          <path d="M35 322C112 265 182 100 310 78S505 50 590 14" opacity=".5" />
        </g>
        <g fill="currentColor">
          <circle cx="16" cy="232" r="4" /><circle cx="110" cy="166" r="5" />
          <circle cx="160" cy="51" r="4" /><circle cx="217" cy="216" r="4" />
          <circle cx="269" cy="21" r="3" /><circle cx="330" cy="121" r="9" />
          <circle cx="392" cy="280" r="4" /><circle cx="459" cy="181" r="5" />
          <circle cx="526" cy="300" r="3" /><circle cx="578" cy="75" r="4" />
          <circle cx="161" cy="304" r="3" />
        </g>
      </svg>
      <span class="auth-signature">ZHIXU <span>·</span> Enterprise AI Workspace</span>
    </section>

    <section class="auth-panel" aria-label="登录知序">
      <div class="auth-mobile-brand auth-brand">
        <div class="brand-icon" aria-hidden="true">知</div>
        <div><strong>知序</strong><span>企业知识工作台</span></div>
      </div>

      <form v-if="!loading" class="auth-form" :aria-busy="busy" @submit.prevent="emit('submit')">
        <div class="auth-heading">
          <h1>欢迎回来</h1>
          <p>登录知序，开启智能工作体验。</p>
        </div>

        <label class="field-label">
          <span>账号</span>
          <span class="auth-input-wrap"><UserRound :size="18" aria-hidden="true" /><input v-model="username" name="username" type="text" placeholder="请输入账号" autocomplete="username" required /></span>
        </label>

        <label class="field-label">
          <span>密码</span>
          <span class="auth-input-wrap password-field">
            <LockKeyhole :size="18" aria-hidden="true" />
            <input v-model="password" name="password" :type="showPassword ? 'text' : 'password'" placeholder="请输入密码" autocomplete="current-password" required />
            <button type="button" :aria-label="showPassword ? '隐藏密码' : '显示密码'" :aria-pressed="showPassword" :title="showPassword ? '隐藏密码' : '显示密码'" @click="showPassword = !showPassword"><EyeOff v-if="showPassword" :size="18" /><Eye v-else :size="18" /></button>
          </span>
        </label>

        <div v-if="error" class="auth-error" role="alert">{{ error }}</div>
        <button class="auth-submit" type="submit" :disabled="busy">
          <span v-if="busy" class="auth-spinner" aria-hidden="true"></span>
          {{ busy ? '正在登录…' : '登录工作台' }}
          <ArrowRight v-if="!busy" :size="17" aria-hidden="true" />
        </button>
        <button class="auth-demo" type="button" @click="emit('demo')">查看产品演示 <ArrowUpRight :size="15" aria-hidden="true" /></button>
      </form>
      <div v-else class="auth-loading" role="status"><span class="auth-spinner" aria-hidden="true"></span>正在检查会话…</div>
    </section>
  </main>
</template>
