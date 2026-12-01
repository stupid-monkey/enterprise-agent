<script setup lang="ts">
import { ArrowRight, FileText } from 'lucide-vue-next'
import ListPager from './ListPager.vue'
import type { WorkTask } from './data'

defineProps<{
  tasks: WorkTask[]
  visibleTasks: WorkTask[]
  pagedTasks: WorkTask[]
  demo: boolean
  pageSize: number
}>()
const taskFilter = defineModel<'全部' | WorkTask['status']>('taskFilter', { required: true })
const taskPage = defineModel<number>('taskPage', { required: true })
const emit = defineEmits<{ open: [task: WorkTask] }>()
</script>

<template>
  <section class="page standard-page tasks-page">
    <div class="tabs"><button v-for="filter in ['全部', '已完成', '处理中', '待核对'] as const" :key="filter" :class="{ active: taskFilter === filter }" @click="taskFilter = filter">{{ filter }} <span>{{ filter === '全部' ? tasks.length : tasks.filter(task => task.status === filter).length }}</span></button></div>
    <div class="data-surface">
      <table><thead><tr><th>任务名称</th><th>类型</th><th>资料</th><th>更新时间</th><th>状态</th><th></th></tr></thead><tbody><tr v-for="task in pagedTasks" :key="task.id"><td data-label="任务名称"><div class="file-cell"><span class="file-tile"><FileText :size="18" /></span><span><strong>{{ task.title }}</strong><small>{{ demo ? '界面演示' : '当前账号创建' }}</small></span></div></td><td data-label="类型">{{ task.type }}</td><td data-label="资料">{{ task.sources }} 份</td><td data-label="更新时间">{{ task.updated }}</td><td data-label="状态"><span class="task-status" :class="task.status === '处理中' ? 'processing' : task.status === '待核对' ? 'review' : ''">{{ task.status }}</span></td><td data-label="操作"><button class="link-button" @click="emit('open', task)">查看 <ArrowRight :size="14" /></button></td></tr></tbody></table>
      <div v-if="visibleTasks.length === 0" class="table-empty">当前没有任务</div>
      <ListPager :page="taskPage" :total="visibleTasks.length" :page-size="pageSize" @change="taskPage = $event" />
    </div>
  </section>
</template>
